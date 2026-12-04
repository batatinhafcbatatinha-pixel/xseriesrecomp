//! The measurement (see the crate notes).

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, bail};
use victory_shader::emit::{self, HostShader, host::Host};
use victory_shader::gfx10::Fields;
use victory_shader::native::{HwStage, RootType};
use victory_shader::resource::{self, Source};
use victory_shader::{Container, FourCC, native_programs, spill, structure};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// The host's view heap as the runtime makes it on this card (1,000,000 views, the last the
/// null slot every index is clamped to).
const VIEWS: u32 = 1_000_000;
/// Where the bench puts the title-memory copies' views (`USER_MEMORY_BASE`): the slot reads
/// zeros, the one after it is the copy.
const MEMORY_BASE: u32 = 999_000;
/// Heap slots each descriptor table starts at, table k at `TABLE_STRIDE * (k + 1)`.
const TABLE_STRIDE: u32 = 4096;

const HELP: &str = "shaderbench FILE.cdxil [options]
  --dxil FILE        time this DXIL container instead of the translation (bindings still from FILE.cdxil)
  --dump FILE        write the DXIL container that is timed
  --groups X,Y,Z     thread groups (default: enough to cover --cover)
  --cover W,H        threads to cover when --groups is not given (default 1280,720)
  --reps N           timed dispatches per round (default 40), after a 2 s warm-up
  --rounds N         rounds; each times every program once, in rotating order (default 5)
  --ud N             value of every root-constant user-data dword (default 16)
  --fill KIND        buffer and texture contents: mix (default), zero, small, float
  --no-barrier       no UAV barrier between repetitions (default: one, as the runtime does)
  --name TEXT        label in the output
  --stagger          for a GPU Trace: no warm-up loop; program i of n runs 4^(n-i) times the
                     first one's card time (keep n at 5 or below) (dispatch counts from its own measured cost), so a profiler's PC
                     sample counts tell the programs apart
  --check            make every pipeline, print which the device takes, and stop
  --emit-only        translate, write --dump, print the bindings' hash, and stop (no card)
  --variants A,B,..  also time these DXIL containers (same bindings) in this process, one line each
Translator switches come from the environment (VICTORY_SHADER_PIPE, VICTORY_GPU_MEM, ...).
Host settings as the runtime uses them on this card: 32-lane waves, view heap of 1,000,000.";

struct Args {
    file: PathBuf,
    dxil: Option<PathBuf>,
    dump: Option<PathBuf>,
    groups: Option<[u32; 3]>,
    cover: [u32; 2],
    reps: u32,
    ud: u32,
    fill: String,
    barrier: bool,
    name: String,
    rounds: u32,
    stagger: bool,
    check: bool,
    emit_only: bool,
    variants: Vec<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        file: PathBuf::new(),
        dxil: None,
        dump: None,
        groups: None,
        cover: [1280, 720],
        reps: 40,
        ud: 16,
        fill: "mix".into(),
        barrier: true,
        name: String::new(),
        rounds: 5,
        stagger: false,
        check: false,
        emit_only: false,
        variants: Vec::new(),
    };
    let nums = |s: String| -> Result<Vec<u32>> {
        s.split(',').map(|v| v.trim().parse::<u32>().map_err(Into::into)).collect()
    };
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow!("{x} needs a value"));
        match x.as_str() {
            "--help" | "-h" => {
                println!("{HELP}");
                std::process::exit(0);
            }
            "--dxil" => a.dxil = Some(val()?.into()),
            "--dump" => a.dump = Some(val()?.into()),
            "--groups" => {
                let v = nums(val()?)?;
                a.groups = Some([v[0], *v.get(1).unwrap_or(&1), *v.get(2).unwrap_or(&1)]);
            }
            "--cover" => {
                let v = nums(val()?)?;
                a.cover = [v[0], *v.get(1).unwrap_or(&1)];
            }
            "--reps" => a.reps = val()?.parse()?,
            "--rounds" => a.rounds = val()?.parse()?,
            "--ud" => a.ud = val()?.parse()?,
            "--fill" => a.fill = val()?,
            "--no-barrier" => a.barrier = false,
            "--name" => a.name = val()?,
            "--emit-only" => a.emit_only = true,
            "--stagger" => a.stagger = true,
            "--check" => a.check = true,
            "--variants" => a.variants = val()?.split(',').filter(|v| !v.is_empty()).map(PathBuf::from).collect(),
            f if !f.starts_with("--") => a.file = f.into(),
            f => bail!("unknown option {f}\n{HELP}"),
        }
    }
    if a.file.as_os_str().is_empty() {
        bail!("{HELP}");
    }
    Ok(a)
}

/// What the bench puts at a heap slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Kind {
    /// gfx10 image dimension (0 1D, 1 2D, 2 3D, 4 1D array, 5 2D array), UAV.
    Texture(u8, bool),
    /// Typed RGBA32F buffer, UAV.
    Typed(bool),
    /// Raw buffer, UAV.
    Raw(bool),
}

/// Heap slots the program reads descriptors from, by what the console instruction that uses
/// each descriptor does with it (the translator's own resource tracking).
fn slot_kinds(container: &[u8]) -> Result<(BTreeMap<u32, Kind>, BTreeMap<u8, u32>, String)> {
    let c = Container::parse(container)?;
    let part = c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)).ok_or_else(|| anyhow!("no DXIL part"))?;
    let native = native_programs(part.data)?
        .into_iter()
        .find(|p| p.stage == HwStage::Cs)
        .ok_or_else(|| anyhow!("no compute program"))?;
    let p = spill::build(&native)?;
    let st = structure::structure(&p);
    let res = resource::track(&p, &native.layout, native.stage, st.as_ref().ok())?;
    // The console program's static instruction count by class (the whole program, every
    // block copy the loop structuring made included), to set beside the host's.
    let mut console = [0u32; 8];
    for inst in p.blocks.iter().flat_map(|b| &b.insts) {
        console[0] += 1;
        console[match &inst.fields {
            Fields::Valu(_) => 1,
            Fields::Sop { .. } | Fields::Sopp { .. } => 2,
            Fields::Smem { .. } => 3,
            Fields::Buffer { .. } | Fields::Flat { .. } => 4,
            Fields::Image { .. } => 5,
            Fields::Ds { .. } => 6,
            _ => 7,
        }] += 1;
    }
    let console = ["c_total", "c_valu", "c_scalar", "c_smem", "c_buffer", "c_image", "c_lds", "c_other"]
        .iter()
        .zip(console)
        .map(|(k, n)| format!(",\"{k}\":{n}"))
        .collect::<String>()
        + &format!(",\"c_wave64\":{}", u8::from(native.wave64));
    // Table root parameter slot -> first heap slot.
    let mut tables = BTreeMap::new();
    for (k, rp) in native.layout.iter().filter(|rp| rp.root == RootType::Table).enumerate() {
        tables.insert(rp.slot, TABLE_STRIDE * (k as u32 + 1));
    }
    let mut kinds = BTreeMap::new();
    for d in &res.descriptors {
        if d.role != resource::Role::Resource {
            continue;
        }
        let inst = &p.blocks[d.site.0].insts[d.site.1];
        let name = inst.name();
        let uav = name.contains("store") || name.contains("atomic");
        let kind = match &inst.fields {
            Fields::Image { dim, .. } if !name.starts_with("image_bvh") => Kind::Texture(*dim, uav),
            Fields::Buffer { .. } if name.starts_with("buffer_load_format") || name.starts_with("buffer_store_format") => {
                Kind::Typed(uav)
            }
            _ => Kind::Raw(uav),
        };
        for leaf in d.source.leaves() {
            let Source::Loaded { load, first } = leaf else { continue };
            let Some((_, addr)) = res.scalar.iter().find(|(s, _)| s == load) else { continue };
            let Some(rp) = native.layout.get(addr.param) else { continue };
            let Some(&base) = tables.get(&rp.slot) else { continue };
            let slot = base + (addr.offset + u32::from(*first) * 4) / 32;
            // A computed index: the next slots get the same kind.
            let n = if addr.dynamic.is_some() { 256 } else { 1 };
            for s in slot..slot + n {
                kinds.entry(s).or_insert(kind);
            }
        }
    }
    Ok((kinds, tables, console))
}

/// The thread-group size the container declares (PSV0 runtime info, version 2).
fn numthreads(dxil: &[u8]) -> Result<[u32; 3]> {
    let c = Container::parse(dxil)?;
    let psv = c.part(FourCC::PSV0).ok_or_else(|| anyhow!("no PSV0"))?.data;
    let at = |k: usize| u32::from_le_bytes(psv[4 + 36 + 4 * k..8 + 36 + 4 * k].try_into().unwrap());
    Ok([at(0), at(1), at(2)])
}

fn fill_words(kind: &str, n: usize, seed: u32) -> Vec<u32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9) | 1;
    (0..n)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let small = x % 64;
            let float = (0.0625 + (x % 1000) as f32 / 1000.0).to_bits();
            match kind {
                "zero" => 0,
                "small" => small,
                "float" => float,
                _ => {
                    if i % 2 == 0 {
                        small
                    } else {
                        float
                    }
                }
            }
        })
        .collect()
}

fn err(e: windows::core::Error) -> anyhow::Error {
    anyhow!("{e}")
}

struct Gpu {
    dev: ID3D12Device,
    queue: ID3D12CommandQueue,
    alloc: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    value: u64,
    keep: Vec<ID3D12Resource>,
}

impl Gpu {
    fn new(dev: ID3D12Device) -> Result<Self> {
        // SAFETY: plain D3D12 object creation.
        unsafe {
            let queue: ID3D12CommandQueue = dev
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                .map_err(err)?;
            let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
            let list: ID3D12GraphicsCommandList =
                dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).map_err(err)?;
            let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
            Ok(Gpu { dev, queue, alloc, list, fence, value: 0, keep: Vec::new() })
        }
    }

    fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        }
    }

    fn make(&self, heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: valid descriptions and out pointer.
        unsafe {
            self.dev
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    desc,
                    state,
                    None,
                    &mut r,
                )
                .map_err(err)?;
        }
        r.ok_or_else(|| anyhow!("no resource"))
    }

    /// A resource in the default heap with every subresource filled with words of `fill`,
    /// left in `state`.
    fn filled(&mut self, desc: &D3D12_RESOURCE_DESC, fill: &str, seed: u32, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
        let r = self.make(D3D12_HEAP_TYPE_DEFAULT, desc, D3D12_RESOURCE_STATE_COMMON)?;
        // SAFETY: footprints sized by the device; the upload buffer is kept until the list ran.
        unsafe {
            let subs = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                1
            } else if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                u32::from(desc.MipLevels)
            } else {
                u32::from(desc.MipLevels) * u32::from(desc.DepthOrArraySize)
            };
            let mut prints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); subs as usize];
            let mut total = 0u64;
            self.dev.GetCopyableFootprints(desc, 0, subs, 0, Some(prints.as_mut_ptr()), None, None, Some(&mut total));
            let up = self.make(D3D12_HEAP_TYPE_UPLOAD, &Self::buffer_desc(total, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let mut p = std::ptr::null_mut();
            up.Map(0, None, Some(&mut p)).map_err(err)?;
            let words = fill_words(fill, (total / 4) as usize, seed);
            // Texture contents as half floats when the format is 16-bit float.
            let half = desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT;
            if half {
                let halves: Vec<u16> = (0..total as usize / 2)
                    .map(|i| if fill == "zero" { 0 } else { 0x2c00 + (words[i / 2] as u16 & 0x0fff) })
                    .collect();
                std::ptr::copy_nonoverlapping(halves.as_ptr(), p.cast::<u16>(), halves.len());
            } else {
                std::ptr::copy_nonoverlapping(words.as_ptr(), p.cast::<u32>(), words.len());
            }
            up.Unmap(0, None);
            if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
                self.list.CopyBufferRegion(&r, 0, &up, 0, desc.Width);
            } else {
                for (i, fp) in prints.iter().enumerate() {
                    let dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&r),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
                    };
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&up),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *fp },
                    };
                    self.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                }
            }
            self.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: std::mem::transmute_copy(&r),
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_DEST,
                        StateAfter: state,
                    }),
                },
            }]);
            self.keep.push(up);
        }
        Ok(r)
    }

    /// Closes, runs and waits for the list, then opens it again.
    fn run(&mut self) -> Result<()> {
        // SAFETY: the list is recorded; the event outlives the wait.
        unsafe {
            self.list.Close().map_err(err)?;
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().map_err(err)?)]);
            self.value += 1;
            self.queue.Signal(&self.fence, self.value).map_err(err)?;
            // (No event: the call returns once the fence reaches the value.)
            self.fence.SetEventOnCompletion(self.value, HANDLE::default()).map_err(err)?;
            if let Err(e) = self.dev.GetDeviceRemovedReason() {
                bail!("device removed: {e}");
            }
            self.alloc.Reset().map_err(err)?;
            self.list.Reset(&self.alloc, None).map_err(err)?;
        }
        Ok(())
    }
}

use windows::core::Interface;

fn tex_desc(dim: u8, uav: bool) -> D3D12_RESOURCE_DESC {
    let flags = if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE };
    let (dimension, w, h, d) = match dim {
        0 => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 4096, 1, 1),
        4 => (D3D12_RESOURCE_DIMENSION_TEXTURE1D, 4096, 1, 8),
        2 => (D3D12_RESOURCE_DIMENSION_TEXTURE3D, 160, 90, 64),
        5 => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 640, 360, 8),
        _ => (D3D12_RESOURCE_DIMENSION_TEXTURE2D, 1280, 720, 1),
    };
    D3D12_RESOURCE_DESC {
        Dimension: dimension,
        Width: w,
        Height: h,
        DepthOrArraySize: d,
        MipLevels: 1,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: flags,
        ..Default::default()
    }
}

pub fn main() -> Result<()> {
    let a = parse_args()?;
    let bytes = std::fs::read(&a.file).with_context(|| format!("{}", a.file.display()))?;
    emit::set_host_max_wave(32);
    emit::set_view_heap_limit(VIEWS - 1);
    let started = std::time::Instant::now();
    let mut shader: HostShader = emit::translate(&bytes).map_err(|e| anyhow!("translate: {e}"))?;
    let translate_ms = started.elapsed().as_secs_f64() * 1e3;
    if shader.stage != HwStage::Cs {
        bail!("not a compute program ({:?})", shader.stage);
    }
    let census = emit::census::take(&shader.dxil);
    if let Some(path) = &a.dxil {
        shader.dxil = std::fs::read(path)?;
    }
    if let Some(path) = &a.dump {
        std::fs::write(path, &shader.dxil)?;
    }
    let (kinds, tables, console) = slot_kinds(&bytes)?;
    // What the host binds, without the code: variants of one program must agree on it.
    let binding_hash = {
        use std::hash::{Hash, Hasher};
        let mut bare = shader.clone();
        bare.dxil.clear();
        bare.wave_form.clear();
        bare.wave_pairs = false;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        format!("{bare:?}").hash(&mut h);
        h.finish()
    };
    if a.emit_only {
        let mut c = String::new();
        if let Some(census) = &census {
            for (k, n) in emit::census::KINDS.iter().zip(census.counts) {
                c.push_str(&format!(",\"{k}\":{n}"));
            }
        }
        println!("{{\"name\":\"{}\",\"bindings\":\"{binding_hash:016x}\",\"dxil_bytes\":{}{c}{console}}}", a.name, shader.dxil.len());
        return Ok(());
    }
    let threads = numthreads(&shader.dxil)?;
    let groups = a.groups.unwrap_or([
        a.cover[0].div_ceil(threads[0].max(1)),
        a.cover[1].div_ceil(threads[1].max(1)),
        1,
    ]);

    let host = Host::new(false).map_err(|e| anyhow!("{e}"))?;
    let root = host
        .root_signature_for(&[(&shader, D3D12_SHADER_VISIBILITY_ALL)])
        .map_err(|e| anyhow!("{e}"))?;
    // (label, DXIL) of every program timed: the translation (or --dxil), then the variants.
    let mut programs: Vec<(String, Vec<u8>)> = vec![(String::new(), shader.dxil.clone())];
    for v in &a.variants {
        programs.push((v.display().to_string().replace('\\', "/"), std::fs::read(v)?));
    }
    let mut g = Gpu::new(host.device.clone())?;
    let dev = g.dev.clone();

    // SAFETY: D3D12 calls with descriptions that outlive them; every resource is kept until the
    // last list ran.
    unsafe {
        let views: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(err)?;
        let samplers: ID3D12DescriptorHeap = dev
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 2048,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(err)?;
        let vsize = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let ssize = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
        let vat = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: views.GetCPUDescriptorHandleForHeapStart().ptr + i as usize * vsize };
        for i in 0..2048 {
            let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: samplers.GetCPUDescriptorHandleForHeapStart().ptr + i * ssize };
            dev.CreateSampler(
                &D3D12_SAMPLER_DESC {
                    Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
                    MaxAnisotropy: 1,
                    MaxLOD: f32::MAX,
                    ..Default::default()
                },
                at,
            );
        }
        let raw_srv = |n: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        let raw_uav = |n: u32| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: n, StructureByteStride: 0, CounterOffsetInBytes: 0, Flags: D3D12_BUFFER_UAV_FLAG_RAW },
            },
        };
        // Null views everywhere first (a 2D texture SRV), then the slots the program reads.
        let null2d = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
        };
        for i in 0..VIEWS {
            dev.CreateShaderResourceView(None, Some(&null2d), vat(i));
        }
        const BUF: u64 = 64 << 20;
        let srv_state = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let uav_state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let buf_srv = g.filled(&Gpu::buffer_desc(BUF, D3D12_RESOURCE_FLAG_NONE), &a.fill, 1, srv_state)?;
        let buf_uav = g.filled(&Gpu::buffer_desc(BUF, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), &a.fill, 2, uav_state)?;
        let mut textures: BTreeMap<(u8, bool), ID3D12Resource> = BTreeMap::new();
        let mut counts: BTreeMap<String, u32> = BTreeMap::new();
        for (&slot, &kind) in &kinds {
            if slot >= VIEWS - 1 {
                continue;
            }
            *counts.entry(format!("{kind:?}")).or_default() += 1;
            match kind {
                Kind::Raw(false) => dev.CreateShaderResourceView(&buf_srv, Some(&raw_srv((BUF / 4) as u32)), vat(slot)),
                Kind::Raw(true) => dev.CreateUnorderedAccessView(&buf_uav, None, Some(&raw_uav((BUF / 4) as u32)), vat(slot)),
                Kind::Typed(uav) => {
                    let n = (BUF / 16) as u32;
                    if uav {
                        let d = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { NumElements: n, ..Default::default() } },
                        };
                        dev.CreateUnorderedAccessView(&buf_uav, None, Some(&d), vat(slot));
                    } else {
                        let d = D3D12_SHADER_RESOURCE_VIEW_DESC {
                            Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
                            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { NumElements: n, ..Default::default() } },
                        };
                        dev.CreateShaderResourceView(&buf_srv, Some(&d), vat(slot));
                    }
                }
                Kind::Texture(dim, uav) => {
                    let key = (dim, uav);
                    if !textures.contains_key(&key) {
                        let t = g.filled(&tex_desc(dim, uav), &a.fill, 3 + u32::from(dim), if uav { uav_state } else { srv_state })?;
                        textures.insert(key, t);
                    }
                    let t = &textures[&key];
                    if uav {
                        dev.CreateUnorderedAccessView(t, None, None, vat(slot));
                    } else {
                        dev.CreateShaderResourceView(t, None, vat(slot));
                    }
                }
            }
        }
        // Title memory by address: slot MEMORY_BASE reads zeros, the next one is a 256 MiB copy
        // every directory page maps into.
        const MEM: u64 = 256 << 20;
        let zeros = g.make(D3D12_HEAP_TYPE_DEFAULT, &Gpu::buffer_desc(1 << 16, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), uav_state)?;
        dev.CreateUnorderedAccessView(&zeros, None, Some(&raw_uav(1 << 14)), vat(MEMORY_BASE));
        let mem = g.filled(&Gpu::buffer_desc(MEM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), &a.fill, 9, uav_state)?;
        dev.CreateUnorderedAccessView(&mem, None, Some(&raw_uav((MEM / 4) as u32)), vat(MEMORY_BASE + 1));

        // Root views, in the root signature's order: by slot, then CBV, SRV, UAV.
        let mut rviews: Vec<(u8, u8)> = shader
            .root_cbvs
            .iter()
            .map(|&r| (r, 0))
            .chain(shader.root_srvs.iter().map(|&r| (r, 1)))
            .chain(shader.root_uavs.iter().map(|&r| (r, 2)))
            .collect();
        rviews.sort_unstable();
        rviews.dedup();
        let mut root_addr = Vec::new();
        for &(slot, kind) in &rviews {
            let r = match (slot, kind) {
                (emit::SLOT_STRIDES | emit::SLOT_TABLE_STRIDES, _) => {
                    let mut w = vec![0u32; emit::SLOT_STRIDES_COUNT as usize];
                    for (&s, &k) in &kinds {
                        if (s as usize) < w.len() {
                            w[s as usize] = match k {
                                Kind::Raw(_) => 1,
                                Kind::Typed(_) => 16,
                                Kind::Texture(..) => 0,
                            };
                        }
                    }
                    let b = g.make(D3D12_HEAP_TYPE_UPLOAD, &Gpu::buffer_desc((w.len() * 4) as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ)?;
                    let mut p = std::ptr::null_mut();
                    b.Map(0, None, Some(&mut p)).map_err(err)?;
                    std::ptr::copy_nonoverlapping(w.as_ptr(), p.cast::<u32>(), w.len());
                    b.Unmap(0, None);
                    b
                }
                (emit::SLOT_MEMORY, _) => {
                    let mut w = vec![0u32; 2 * emit::MEMORY_PAGES as usize];
                    for page in 0..emit::MEMORY_PAGES as usize {
                        w[2 * page] = 1;
                        w[2 * page + 1] = ((page % (MEM as usize >> 16)) << 16) as u32;
                    }
                    let b = g.make(D3D12_HEAP_TYPE_UPLOAD, &Gpu::buffer_desc((w.len() * 4) as u64, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_GENERIC_READ)?;
                    let mut p = std::ptr::null_mut();
                    b.Map(0, None, Some(&mut p)).map_err(err)?;
                    std::ptr::copy_nonoverlapping(w.as_ptr(), p.cast::<u32>(), w.len());
                    b.Unmap(0, None);
                    b
                }
                (_, 0) => g.filled(&Gpu::buffer_desc(64 << 10, D3D12_RESOURCE_FLAG_NONE), &a.fill, 20 + u32::from(slot), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER)?,
                (_, 1) => buf_srv.clone(),
                _ => buf_uav.clone(),
            };
            root_addr.push(r.GetGPUVirtualAddress());
            g.keep.push(r);
        }
        let ts_heap: ID3D12QueryHeap = {
            let mut q: Option<ID3D12QueryHeap> = None;
            dev.CreateQueryHeap(
                &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: a.reps.max(4) + 1, NodeMask: 0 },
                &mut q,
            )
            .map_err(err)?;
            q.ok_or_else(|| anyhow!("no query heap"))?
        };
        let readback = g.make(D3D12_HEAP_TYPE_READBACK, &Gpu::buffer_desc(u64::from(a.reps.max(4) + 1) * 8, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST)?;
        g.run()?;

        // User data: root constants per the shader's list.
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            let v = match u.root {
                RootType::Constants => a.ud,
                RootType::Table => tables.get(&u.slot).copied().unwrap_or(TABLE_STRIDE * 64) * 32,
                RootType::Other(code) if code == emit::USER_MEMORY_BASE => MEMORY_BASE,
                _ => 0,
            };
            ud[u.index as usize] = v;
        }
        // A variant whose group is k times the base's runs k console groups a host group
        // (`VICTORY_SASS_ABLATE=merge<k>`): 1/k of the groups in x.
        let base_threads: u32 = threads.iter().product();
        let mut grids = Vec::new();
        for (_, dxil) in &programs {
            let t: u32 = numthreads(dxil)?.iter().product();
            let k = (t / base_threads.max(1)).max(1);
            grids.push([groups[0].div_ceil(k), groups[1], groups[2]]);
        }
        // A variant the device refuses is reported and left out (the base must be made).
        let mut psos = Vec::new();
        let mut kept = Vec::new();
        for (i, (variant, dxil)) in programs.iter().enumerate() {
            let t = std::time::Instant::now();
            match host.compute_pipeline_with(&root, dxil) {
                Ok(pso) => {
                    psos.push((pso, t.elapsed().as_secs_f64() * 1e3));
                    kept.push(i);
                }
                Err(e) if i > 0 => {
                    println!("{{\"name\":\"{}\",\"variant\":\"{variant}\",\"error\":\"{}\"}}", a.name, e.replace(['"', '\\'], "'"));
                }
                Err(e) => bail!("pipeline: {e}"),
            }
        }
        let programs: Vec<(String, Vec<u8>)> = kept.iter().map(|&i| programs[i].clone()).collect();
        let grids: Vec<[u32; 3]> = kept.iter().map(|&i| grids[i]).collect();
        if a.check {
            for (variant, _) in &programs {
                println!("{{\"name\":\"{}\",\"variant\":\"{variant}\",\"ok\":true}}", a.name);
            }
            return Ok(());
        }
        let record = |g: &mut Gpu, (pso, groups): (&ID3D12PipelineState, [u32; 3]), reps: u32, stamps: bool| {
            let l = &g.list;
            l.SetDescriptorHeaps(&[Some(views.clone()), Some(samplers.clone())]);
            l.SetComputeRootSignature(&root);
            l.SetPipelineState(pso);
            l.SetComputeRoot32BitConstants(0, ud.len() as u32, ud.as_ptr().cast(), 0);
            for (k, (&(_, kind), &va)) in rviews.iter().zip(&root_addr).enumerate() {
                let p = 1 + k as u32;
                match kind {
                    0 => l.SetComputeRootConstantBufferView(p, va),
                    1 => l.SetComputeRootShaderResourceView(p, va),
                    _ => l.SetComputeRootUnorderedAccessView(p, va),
                }
            }
            if stamps {
                l.EndQuery(&ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            }
            for r in 0..reps {
                l.Dispatch(groups[0], groups[1], groups[2]);
                if a.barrier {
                    l.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
                        },
                    }]);
                }
                if stamps {
                    l.EndQuery(&ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, r + 1);
                }
            }
            if stamps {
                l.ResolveQueryData(&ts_heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, reps + 1, &readback, 0);
            }
        };
        // Warm-up: the card of a laptop idles at a low clock and climbs within a second of
        // work (times of one program differed 4x without it). Every program at least once.
        let t = std::time::Instant::now();
        let mut one_ms = 0f64;
        for (i, (pso, _)) in psos.iter().enumerate() {
            let t1 = std::time::Instant::now();
            record(&mut g, (pso, grids[i]), 3, false);
            g.run()?;
            one_ms = one_ms.max(t1.elapsed().as_secs_f64() * 1e3 / 3.0);
        }
        while !a.stagger && t.elapsed().as_secs_f64() < 2.0 {
            record(&mut g, (&psos[0].0, grids[0]), 20, false);
            g.run()?;
        }
        let reps = if one_ms > 50.0 { a.reps.min(8) } else { a.reps };
        let freq = g.queue.GetTimestampFrequency().map_err(err)? as f64;
        // Rounds: every program in turn, the first one rotating, samples pooled per program.
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); psos.len()];
        if a.stagger {
            // Each program's card time first (timestamps, 4 dispatches), so that program i of n
            // gets 4^(n-i) times the first one's card time, whatever its own cost: its share of
            // the PC samples then names it even where variants differ several times in cost
            // (a factor of 2 was not enough: the first and the last lists come out short).
            let mut cost = Vec::new();
            for (i, (pso, _)) in psos.iter().enumerate() {
                record(&mut g, (pso, grids[i]), 4, true);
                g.run()?;
                let mut p = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut p)).map_err(err)?;
                let st = std::slice::from_raw_parts(p.cast::<u64>(), 5).to_vec();
                readback.Unmap(0, None);
                let mut d: Vec<f64> = st.windows(2).map(|w| w[1].wrapping_sub(w[0]) as f64).collect();
                d.sort_by(f64::total_cmp);
                cost.push(d[2].max(1.0));
            }
            let mut counts = Vec::new();
            for (i, (pso, _)) in psos.iter().enumerate() {
                // (Program 0 the most: the first list of a trace came out short of samples.)
                let n = ((4.0 * 4f64.powi((psos.len() - 1 - i) as i32) * cost[0] / cost[i]).round() as u32).max(1);
                counts.push(n);
                for _ in 0..n {
                    record(&mut g, (pso, grids[i]), 1, false);
                }
                g.run()?;
            }
            println!("{{\"stagger\":{},\"dispatches\":{counts:?}}}", psos.len());
            return Ok(());
        }
        for round in 0..a.rounds {
            for k in 0..psos.len() {
                let i = (k + round as usize) % psos.len();
                record(&mut g, (&psos[i].0, grids[i]), reps, true);
                g.run()?;
                let mut p = std::ptr::null_mut();
                readback.Map(0, None, Some(&mut p)).map_err(err)?;
                let stamps = std::slice::from_raw_parts(p.cast::<u64>(), reps as usize + 1).to_vec();
                readback.Unmap(0, None);
                samples[i].extend(stamps.windows(2).map(|w| (w[1].wrapping_sub(w[0])) as f64 * 1e3 / freq));
            }
        }
        let switches: Vec<String> = std::env::vars()
            .filter(|(k, _)| k.starts_with("VICTORY_"))
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        for (i, (variant, dxil)) in programs.iter().enumerate() {
            let ms = &mut samples[i];
            ms.sort_by(f64::total_cmp);
            let med = ms[ms.len() / 2];
            let min = ms[0];
            let p90 = ms[(ms.len() * 9 / 10).min(ms.len() - 1)];
            let mut census_txt = String::new();
            if let (true, Some(c)) = (variant.is_empty(), &census) {
                for (k, n) in emit::census::KINDS.iter().zip(c.counts) {
                    census_txt.push_str(&format!(",\"{k}\":{n}"));
                }
                census_txt.push_str(&console);
            }
            let kinds_txt: Vec<String> = counts.iter().map(|(k, n)| format!("\"{k}\":{n}")).collect();
            println!(
                "{{\"name\":\"{}\",\"variant\":\"{variant}\",\"bindings\":\"{binding_hash:016x}\",\"file\":\"{}\",\"switches\":\"{}\",\"dxil_bytes\":{},\"threads\":[{},{},{}],\"groups\":[{},{},{}],\"reps\":{},\"samples\":{},\"ms_median\":{:.4},\"ms_min\":{:.4},\"ms_p90\":{:.4},\"translate_ms\":{:.1},\"pso_ms\":{:.1},\"wave\":\"{}\",\"slots\":{{{}}}{}}}",
                a.name,
                a.file.display().to_string().replace('\\', "/"),
                switches.join(" "),
                dxil.len(),
                threads[0], threads[1], threads[2],
                grids[i][0], grids[i][1], grids[i][2],
                reps,
                ms.len(),
                med, min, p90,
                translate_ms,
                psos[i].1,
                shader.wave_form,
                kinds_txt.join(","),
                census_txt
            );
        }
    }
    Ok(())
}
