//! `VICTORY_GPU_MEM` (`memplan.rs`): title memory by address reached through the plan gives
//! what one lookup per access gives. Console programs of `global_*` accesses at offsets of one
//! address pair are lowered both ways and run on the host GPU (WARP when there is no hardware
//! device) over a directory of a few pages: the same results in every lane, the same bytes
//! in every copy after the stores, the same pages noted for the host. Pages: one copy over two
//! pages, a page in another copy, a page with no copy, a read-only page; addresses whose
//! offsets cross into the next page, below the address, a store between two loads of one
//! dword, lanes masked off.

use super::host::{Dispatch, Host, Root, View};
use super::{HostShader, lower, validator};
use crate::native::{ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use crate::{io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;

/// A wave32 compute program of 64 threads (thread index in v0) with root constants in s0..s3
/// and a raw UAV's descriptor in s[8:11], then `body`.
fn native(body: &[u32]) -> NativeProgram {
    let mut words = vec![
        0x3D << 26 | 0x02 << 18 | 8 << 6 | 2,
        125 << 25, // s_load_dwordx4 s[8:11], s[4:5], 0
    ];
    words.extend_from_slice(body);
    let uav = UsedResource {
        kind: ResourceType::Uav,
        root: RootType::Table,
        table_offset_dwords: 0,
        lower_bound: 0,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    native_with(&words, vec![uav])
}

/// [`native`] with the table's resources `used` and no loads of their descriptors.
fn native_with(body: &[u32], used: Vec<UsedResource>) -> NativeProgram {
    let mut words = vec![
        0xBE85_0380, // s_mov_b32 s5, 0
    ];
    words.extend_from_slice(body);
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam { root: RootType::Constants, table_offset_dwords: 0, sgprs: 4, base_register: 0, user_data: 0, slot: 0 },
            RootParam { root: RootType::Table, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data: 4, slot: 1 },
        ],
        used,
        io: StageIo::Cs(ComputeIo { rsrc2: 5 << 1, threads: [64, 1, 1] }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn lowered(native: &NativeProgram, plan: bool) -> HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let wave = lower::TEST_HOST_WAVE.replace(Some(32));
    let was = lower::TEST_GPU_MEM.replace(Some(plan));
    let lowered = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    lower::TEST_GPU_MEM.set(was);
    lower::TEST_HOST_WAVE.set(wave);
    let lowered = lowered.expect("lower");
    let shader = HostShader {
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        raw_constants: lowered.raw_constants,
        root_uavs: lowered.root_uavs,
        root_indexed_views: res.root_indexed_views,
        wave_pairs: false,
        wave_form: String::new(),
        group: Default::default(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        let mut copy = shader.dxil.clone();
        v.validate(&mut copy).expect("DXIL validation failed");
    }
    shader
}

/// `global_load_dword*` (`op` 0x0c one dword, 0x0e four) of `v[2:3]` plus `offset` into `vdst`.
fn global_load(op: u32, vdst: u32, offset: i32) -> [u32; 2] {
    [0xDC00_8000 | op << 18 | (offset as u32 & 0xFFF), 0x007D_0002 | vdst << 24]
}

/// `global_store_dword v[2:3], vdata, off offset:offset`.
fn global_store(vdata: u32, offset: i32) -> [u32; 2] {
    [0xDC00_8000 | 0x1c << 18 | (offset as u32 & 0xFFF), 0x007D_0002 | vdata << 8]
}

/// `buffer_store_dword vdata, v20, s[8:11], 0 offen offset:offset` (the lane's results).
fn out(vdata: u32, offset: u32) -> [u32; 2] {
    [0x38 << 26 | 0x1C << 18 | 1 << 12 | offset, 0x80 << 24 | 2 << 16 | vdata << 8 | 20]
}

/// The page of the test's addresses (title address `0x1_2345_0000`).
const PAGE: u32 = 0x1_2345;

/// Each lane's address is `s1:s0 + 64 * lane`; lanes below s2 run the accesses. Loads at +0,
/// +4, +2044, -8, four dwords at +16, a store of the first at +4, the load at +4 again.
fn program() -> NativeProgram {
    let mut w = vec![
        0x3408_0086, // v_lshlrev_b32 v4, 6, v0
        0x4A04_0800, // v_add_nc_u32 v2, s0, v4
        0x7E06_0201, // v_mov_b32 v3, s1
        0x3428_0086, // v_lshlrev_b32 v20, 6, v0
        0x7D88_0002, // v_cmp_gt_u32 vcc, s2, v0
        0xBE8C_3C6A, // s_and_saveexec_b32 s12, vcc_lo
    ];
    w.extend(global_load(0x0c, 5, 0));
    w.extend(global_load(0x0c, 6, 4));
    w.extend(global_load(0x0c, 7, 2044));
    w.extend(global_load(0x0c, 8, -8));
    w.extend(global_load(0x0e, 10, 16));
    w.extend(global_store(5, 4));
    w.extend(global_load(0x0c, 14, 4));
    w.push(0xBEFE_030C); // s_mov_b32 exec_lo, s12
    for (n, r) in [5, 6, 7, 8, 10, 11, 12, 13, 14].into_iter().enumerate() {
        w.extend(out(r, 4 * n as u32));
    }
    native(&w)
}

/// The title memory the program reaches: per page (from `PAGE - 1` on) the copy and the
/// byte in it; copies by number (1 on), each a pattern of its own.
fn memory() -> (Vec<u32>, Vec<Vec<u32>>) {
    use super::shader::MEMORY_READ_ONLY;
    let copies: Vec<Vec<u32>> = [0x2_0000usize, 0x1_0100, 0x1_0000]
        .iter()
        .enumerate()
        .map(|(n, &bytes)| (0..bytes as u32 / 4).map(|i| (n as u32 + 1) << 24 | i).collect())
        .collect();
    let mut dir = vec![0u32; 2 * (PAGE as usize + 8)];
    let mut set = |page: u32, number: u32, start: u32| {
        dir[2 * page as usize] = number;
        dir[2 * page as usize + 1] = start;
    };
    set(PAGE - 1, 3 | MEMORY_READ_ONLY, 0);
    set(PAGE, 1, 0);
    set(PAGE + 1, 1, 0x1_0000);
    set(PAGE + 2, 2, 0x100);
    // PAGE + 3: no copy
    (dir, copies)
}

/// Every UAV after `shader` ran with root constants `s` (the lanes' results, the null view,
/// the copies, the notes for the host); none without a device that takes it.
fn run(shader: &HostShader, s: [u32; 4]) -> Option<Vec<Vec<u32>>> {
    use super::shader::{SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let host = Host::new(false).or_else(|_| Host::new(true)).ok()?;
    let (root, pso) = match host.compute_pipeline(shader) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("the device does not take this program: {e}; not run");
            return None;
        }
    };
    let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
    for u in &shader.user_data {
        match u.root {
            RootType::Constants => ud[u.index as usize] = s[u.dword as usize],
            RootType::Other(USER_MEMORY_BASE) => ud[u.index as usize] = 1,
            _ => {}
        }
    }
    let (dir, copies) = memory();
    let mut views = vec![View::RawUav(64 * 16), View::RawUav(64)];
    views.extend(copies.iter().map(|c| View::RawUavData(c)));
    // Root views after the user data, by slot then kind (as `root_signature_for` lays them).
    let mut slots: Vec<(u8, u8)> = shader.root_srvs.iter().map(|&r| (r, 1)).chain(shader.root_uavs.iter().map(|&r| (r, 2))).collect();
    slots.sort_unstable();
    let mut roots = vec![(0, Root::Constants(ud))];
    for (n, &(slot, _)) in slots.iter().enumerate() {
        let param = 1 + n as u32;
        match slot {
            SLOT_MEMORY => roots.push((param, Root::View { srv: true, data: dir.clone() })),
            SLOT_FAULTS => roots.push((param, Root::Uav(super::shader::MEMORY_FAULTS))),
            _ => panic!("a root view the test does not make: {slot}"),
        }
    }
    let out = host
        .dispatch(&root, &pso, &Dispatch { roots, views: &views, samplers: &[], groups: [1, 1, 1] })
        .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
    Some(out)
}

#[test]
fn accesses_through_the_plan_reach_what_one_lookup_each_reaches() {
    let native = program();
    let (old, new) = (lowered(&native, false), lowered(&native, true));
    let base = 0x2345_0000u32;
    let cases = [
        (base, 64),             // the page's start; -8 of lane 0 is the page below (read-only)
        (base + 0xF800, 64),    // +2044 and the lanes past the page end cross into the next page
        (base + 0x1_FC00, 64),  // into another copy
        (base + 0x2_FC00, 64),  // into a page without a copy
        (base - 0x200, 64),     // stores into the read-only page are dropped
        (base + 0xF800, 17),    // lanes 17 on do nothing
        (base + 0x2_FC00, 5),   // and note nothing
        (base + 0x2_FC00, 0),
        (0x2347_FFFC, 64),      // every offset but 0 in the page without a copy
    ];
    for (lo, lanes) in cases {
        let s = [lo, 1, lanes, 0];
        let Some(a) = run(&old, s) else {
            return;
        };
        let b = run(&new, s).expect("the new form on the device that ran the old one");
        let len = a.len();
        assert_eq!(a[..len - 1], b[..len - 1], "results and copies, address {lo:#x}, {lanes} lanes");
        // (the plan's notes not to be made go to the notes' first dword, which nothing reads)
        assert_eq!(a[len - 1][1..], b[len - 1][1..], "pages noted, address {lo:#x}, {lanes} lanes");
        assert!(a[0].iter().any(|&x| x != 0) || lanes == 0, "the program read something");
        let noted = a[len - 1][1..].iter().filter(|&&x| x != 0).count();
        eprintln!("address {lo:#x}, {lanes} lanes: the same results, copies and {noted} pages noted");
    }
}

/// One directory read for the program's seven accesses at offsets of one address pair (the
/// one at -8 has a lookup of its own); each access a lookup before.
#[test]
fn offsets_of_one_address_share_one_directory_read() {
    let native = program();
    let census = |plan: bool| {
        let _ = super::census::take(&[]);
        let s = lowered(&native, plan);
        super::census::take(&s.dxil).expect("census")
    };
    let k = |c: &super::census::Census, kind: &str| c.counts[super::census::KINDS.iter().position(|x| *x == kind).unwrap()];
    let (old, new) = (census(false), census(true));
    assert_eq!(k(&old, "dir_lookup"), 7);
    assert_eq!(k(&new, "dir_lookup"), 2);
    assert!(k(&new, "load_chain") <= k(&old, "load_chain"));
    assert!(k(&new, "blocks") < k(&old, "blocks"), "one branch for the notes: {} -> {}", k(&old, "blocks"), k(&new, "blocks"));
}

/// `s_buffer_load_dwordx8` and `x4` from a raw SRV at a byte from a root constant (and at a
/// constant byte): with `VICTORY_GPU_MEM` one read of four dwords for each four (one
/// console load), the same dwords as one read each, inside the view, across its end and past
/// it; at an offset whose dwords pass 2^32 the console's (none wraps), where one read a
/// dword wrapped.
#[test]
fn scalar_buffer_loads_read_four_dwords_at_once_and_the_same_dwords() {
    let table = |kind, offset| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords: offset,
        lower_bound: offset / 8,
        stride: 0,
        dwords: 4,
        user_data: 4,
        slot: 1,
    };
    let s_load = |dst: u32, byte: u32| [0x3D << 26 | 0x02 << 18 | dst << 6 | 2, 125 << 25 | byte];
    // s_buffer_load_dword{x8, x4} sdata, s[8:11], soffset offset:k
    let s_buffer = |op: u32, sdata: u32, soffset: u32, k: u32| [0x3D << 26 | op << 18 | sdata << 6 | 4, soffset << 25 | k];
    let mut w = Vec::new();
    w.extend(s_load(8, 0)); // the SRV
    w.extend(s_load(12, 32)); // the UAV
    w.extend(s_buffer(0x0B, 16, 0, 0)); // x8 at s0
    w.extend(s_buffer(0x0A, 24, 125, 48)); // x4 at 48
    w.extend(s_buffer(0x0A, 28, 1, 4)); // x4 at s1 + 4
    for n in 0..16u32 {
        w.push(0x7E00_0200 | (2 + n % 8) << 17 | (16 + n)); // v_mov_b32 v(2 + n % 8), s(16 + n)
        // buffer_store_dword v(2 + n % 8), off, s[12:15], 0 offset:4n
        w.extend([0x38 << 26 | 0x1C << 18 | 4 * n, 0x80 << 24 | 3 << 16 | (2 + n % 8) << 8]);
    }
    let native = native_with(&w, vec![table(ResourceType::Srv, 0), table(ResourceType::Uav, 8)]);
    let (old, new) = (lowered(&native, false), lowered(&native, true));
    let data: Vec<u32> = (0..64).map(|i| 0x5100_0000 | i).collect();
    for (s0, s1) in [(0u32, 0u32), (4, 8), (12, 200), (200, 236), (236, 248), (252, 256), (256, 0xFFFF_FFF8), (0xFFFF_FFF8, 0xFFFF_FFFC)] {
        let run = |shader: &HostShader| -> Option<Vec<u32>> {
            let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
            let host = Host::new(false).or_else(|_| Host::new(true)).ok()?;
            let (root, pso) = host.compute_pipeline(shader).ok()?;
            let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
            for u in &shader.user_data {
                if u.root == RootType::Constants {
                    ud[u.index as usize] = [s0, s1, 0, 0][u.dword as usize];
                }
            }
            let views = [View::Buffer { data: &data, stride: super::host::Stride::Raw }, View::RawUav(16)];
            let out = host
                .dispatch(&root, &pso, &Dispatch { roots: vec![(0, Root::Constants(ud))], views: &views, samplers: &[], groups: [1, 1, 1] })
                .unwrap_or_else(|e| panic!("dispatch failed: {e}"));
            Some(out[0].clone())
        };
        let Some(a) = run(&old) else {
            eprintln!("no device takes the program; not run");
            return;
        };
        let b = run(&new).expect("the new form on the device that ran the old one");
        eprintln!("bytes {s0:#x} and {s1:#x}: {:x?} / {:x?}", &a[..], &b[..]);
        // Dwords past 2^32 (a byte of the view plus 4, 8, ...): the console adds without
        // wrapping and reads 0 there, as one read of four does; one read a dword wrapped to
        // the view's start. Only those dwords differ.
        let past = |base: u32, k: u32| u64::from(base) + u64::from(k) >= 1 << 32;
        let mut want = a.clone();
        for k in 0..8 {
            if past(s0, 4 * k) {
                want[k as usize] = 0;
            }
        }
        for k in 0..4 {
            if past(s1.wrapping_add(4), 4 * k) {
                want[12 + k as usize] = 0;
            }
        }
        assert_eq!(b, want, "bytes {s0:#x} and {s1:#x}");
        if want != a {
            continue;
        }
        assert_eq!(a, b, "bytes {s0:#x} and {s1:#x}");
    }
}
