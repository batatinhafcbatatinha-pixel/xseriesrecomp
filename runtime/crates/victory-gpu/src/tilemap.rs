//! Tile mappings of reserved buffers onto opened section heaps
//! (`VICTORY_ZERO_COPY=3`, see `crate::zerocopy`): a window over scattered
//! 64 KiB pages is one reserved buffer whose tiles are mapped, run by run,
//! onto the heaps of the sections the title's pages are in.
//!
//! `crate::inplace` records that tile mappings into this kind of heap
//! removed the device on one driver. So the level asks the card first
//! ([`probe`]): on a device of its own made on the same adapter (a removal
//! there leaves the host's device alone), one tile is mapped, a copy reads
//! it back, and both devices' removed reasons are checked. Only a clean
//! answer turns tiles on; any other leaves the level at 2 for good.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows_sys::Win32::System::Memory as mem;

use crate::zerocopy::Run;

/// The tile of a buffer, and the unit the title's pages are cut on.
pub(crate) const TILE: usize = 64 << 10;

/// One run of tiles to map: `tiles` tiles of the reserved buffer from tile
/// `first` show the heap's tiles from `heap_tile` on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileRun {
    pub(crate) first: u64,
    pub(crate) tiles: u64,
    pub(crate) section: usize,
    pub(crate) heap_tile: u64,
}

/// The runs of a window `[at, end)` (runs as `crate::zerocopy::runs_in`
/// gives them, clipped to it) as tile runs, or `None` if one does not lie on
/// whole tiles (title pages are 64 KiB, so that does not happen; a view of
/// anything else is left as a copy).
pub(crate) fn tile_runs(runs: &[Run], at: usize) -> Option<Vec<TileRun>> {
    runs.iter()
        .map(|r| {
            let aligned = r.at % TILE == 0 && r.len % TILE == 0 && r.offset % TILE as u64 == 0 && r.at >= at;
            aligned.then(|| TileRun {
                first: ((r.at - at) / TILE) as u64,
                tiles: (r.len / TILE) as u64,
                section: r.section,
                heap_tile: r.offset / TILE as u64,
            })
        })
        .collect()
}

/// Whether `runs` hold every byte of `[from, to)` (no hole inside it).
pub(crate) fn covers(runs: &[Run], from: usize, to: usize) -> bool {
    let mut at = from;
    for r in runs {
        if r.at > at {
            return false;
        }
        at = at.max(r.at + r.len);
        if at >= to {
            return true;
        }
    }
    at >= to
}

// -- the mapping queue ------------------------------------------------------------

/// A direct queue and a fence of the mapper's own: a mapping is made there
/// and waited for on the CPU (the queue is idle, so it is quick), and what
/// is submitted afterwards, on any queue, sees it.
struct Queue {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    done: u64,
    event: HANDLE,
}

// SAFETY: the interfaces are free-threaded and the event is only waited for
// under the mutex that owns the struct.
unsafe impl Send for Queue {}

impl Drop for Queue {
    fn drop(&mut self) {
        // SAFETY: our event.
        unsafe {
            let _ = windows::Win32::Foundation::CloseHandle(self.event);
        }
    }
}

impl Queue {
    fn new(device: &ID3D12Device) -> windows::core::Result<Queue> {
        // SAFETY: plain creation of objects of our own.
        unsafe {
            let queue: ID3D12CommandQueue =
                device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let event = CreateEventW(None, false, false, None)?;
            Ok(Queue { queue, fence, done: 0, event })
        }
    }

    fn map(&mut self, resource: &ID3D12Resource, maps: &[(TileRun, ID3D12Heap)]) -> windows::core::Result<()> {
        for (m, heap) in maps {
            let start = D3D12_TILED_RESOURCE_COORDINATE { X: m.first as u32, Y: 0, Z: 0, Subresource: 0 };
            let size = D3D12_TILE_REGION_SIZE { NumTiles: m.tiles as u32, UseBox: false.into(), Width: 0, Height: 0, Depth: 0 };
            let flags = D3D12_TILE_RANGE_FLAG_NONE;
            let (heap_start, count) = (m.heap_tile as u32, m.tiles as u32);
            // SAFETY: a live reserved buffer and heap; the arrays hold one
            // region and one range.
            unsafe {
                self.queue.UpdateTileMappings(resource, 1, Some(&start), Some(&size), heap, 1, Some(&flags), Some(&heap_start), Some(&count), D3D12_TILE_MAPPING_FLAG_NONE)
            };
        }
        self.done += 1;
        // SAFETY: our queue, fence and event.
        unsafe {
            self.queue.Signal(&self.fence, self.done)?;
            self.fence.SetEventOnCompletion(self.done, self.event)?;
            if WaitForSingleObject(self.event, 10_000).0 != 0 {
                return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL));
            }
        }
        Ok(())
    }
}

static HOST_QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

/// A reserved buffer of `bytes` (rounded up to tiles), nothing mapped.
pub(crate) fn reserve(device: &ID3D12Device, bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> windows::core::Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes.next_multiple_of(TILE as u64).max(TILE as u64),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
    buffer.ok_or_else(windows::core::Error::empty)
}

/// Maps `maps` into `resource` on the mapper's queue of the host's
/// `device` and waits for it.
pub(crate) fn map(device: &ID3D12Device, resource: &ID3D12Resource, maps: &[(TileRun, ID3D12Heap)]) -> windows::core::Result<()> {
    let mut queue = HOST_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    if queue.is_none() {
        *queue = Some(Queue::new(device)?);
    }
    queue.as_mut().expect("made above").map(resource, maps)
}

// -- the check at startup ---------------------------------------------------------

/// The resource flags that worked in the probe, `0`: not probed, `u32::MAX`:
/// failed (the level stays at 2).
static FLAGS: OnceLock<Result<i32, String>> = OnceLock::new();
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether tile mappings may be used (probed once; the first call needs the
/// host's device). The flags the reserved buffers are made with.
pub(crate) fn usable(device: &ID3D12Device) -> Option<D3D12_RESOURCE_FLAGS> {
    let r = FLAGS.get_or_init(|| {
        let r = probe(device);
        match &r {
            Ok(flags) => tracing::info!(flags = *flags, "zero copy: tile mappings onto section heaps probed on a device of their own: a tile mapped, a copy read it, no device removed (VICTORY_ZERO_COPY=3 on)"),
            Err(why) => tracing::warn!(why = %why, "zero copy: tile mappings onto section heaps refused or unsafe here: level 3 stays at 2 (VICTORY_ZERO_COPY=3)"),
        }
        STATE.store(if r.is_ok() { 1 } else { 2 }, Ordering::Release);
        r
    });
    r.as_ref().ok().map(|f| D3D12_RESOURCE_FLAGS(*f))
}

/// Whether the probe ran and failed.
pub(crate) fn failed() -> bool {
    STATE.load(Ordering::Acquire) == 2
}

/// The device of the adapter `luid` names.
fn device_of(luid: windows::Win32::Foundation::LUID) -> Result<ID3D12Device, String> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Dxgi::*;
    // SAFETY: plain DXGI queries and device creation.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(|e| format!("no factory: {e}"))?;
        let adapter: IDXGIAdapter = factory.EnumAdapterByLuid(luid).map_err(|e| format!("no adapter: {e}"))?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(|e| format!("no device: {e}"))?;
        device.ok_or_else(|| "no device".to_owned())
    }
}

/// The probe runs in a process of its own: Direct3D hands the same device
/// object to every creation on one adapter in a process, so a device
/// removed by the mapping would be the host's. The child is this program
/// started with this variable, `luid_low:luid_high:flags`, and does nothing
/// else.
const CHILD: &str = "VICTORY_TILE_PROBE_CHILD";
const SAYS: &str = "TILE-PROBE ";

/// For `main`, early: when this process is the probe's child, runs the
/// check for the flags it was given, says the result on its output and
/// returns true (the caller then exits).
pub fn probe_child() -> bool {
    let Some(arg) = std::env::var_os(CHILD) else { return false };
    let answer = parse_child(&arg.to_string_lossy())
        .and_then(|(luid, flags)| {
            let device = device_of(luid)?;
            try_flags(&device, &device, D3D12_RESOURCE_FLAGS(flags))
        })
        .map(|f| format!("{SAYS}OK {f}"))
        .unwrap_or_else(|why| format!("{SAYS}FAIL {}", why.replace(['\r', '\n'], " ")));
    println!("{answer}");
    true
}

fn child_arg(luid: windows::Win32::Foundation::LUID, flags: i32) -> String {
    format!("{}:{}:{flags}", luid.LowPart, luid.HighPart)
}

fn parse_child(arg: &str) -> Result<(windows::Win32::Foundation::LUID, i32), String> {
    let mut parts = arg.trim().split(':');
    let mut next = || parts.next().and_then(|p| p.parse::<i64>().ok()).ok_or_else(|| format!("bad probe argument {arg:?}"));
    let (low, high, flags) = (next()?, next()?, next()?);
    Ok((windows::Win32::Foundation::LUID { LowPart: low as u32, HighPart: high as i32 }, flags as i32))
}

/// What a child's output says: `Ok(flags)` or the reason.
fn parse_answer(output: &str) -> Result<i32, String> {
    for line in output.lines() {
        if let Some(rest) = line.strip_prefix(SAYS) {
            if let Some(f) = rest.strip_prefix("OK ") {
                return f.trim().parse().map_err(|_| format!("unreadable answer {line:?}"));
            }
            return Err(rest.strip_prefix("FAIL ").unwrap_or(rest).to_owned());
        }
    }
    Err("the probe's process said nothing (it crashed or was cut off)".to_owned())
}

/// Runs the check for `flags` in a child process, waiting 20 seconds.
fn run_child(luid: windows::Win32::Foundation::LUID, flags: i32) -> Result<i32, String> {
    use std::io::Read;
    use std::process::{Command, Stdio};
    let exe = std::env::current_exe().map_err(|e| format!("no program to start: {e}"))?;
    let mut child = Command::new(exe)
        .env(CHILD, child_arg(luid, flags))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("the probe's process did not start: {e}"))?;
    let mut out = child.stdout.take();
    let reader = std::thread::spawn(move || {
        let mut text = String::new();
        if let Some(out) = out.as_mut() {
            let _ = out.read_to_string(&mut text);
        }
        text
    });
    let started = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if started.elapsed() < std::time::Duration::from_secs(20) => std::thread::sleep(std::time::Duration::from_millis(10)),
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("the probe's process did not finish in 20 s".to_owned());
            }
        }
    }
    parse_answer(&reader.join().unwrap_or_default())
}

/// Asks the card, in a process of its own for each candidate flag set, if
/// one tile (and a second, out of order) of a reserved buffer maps onto a
/// committed section's heap, a copy reads both back, and no device is
/// removed. The flags that worked.
pub(crate) fn probe(host: &ID3D12Device) -> Result<i32, String> {
    // SAFETY: a plain query.
    let luid = unsafe { host.GetAdapterLuid() };
    let mut why = String::new();
    for flags in candidates() {
        match run_child(luid, flags.0) {
            Ok(f) => return Ok(f),
            Err(e) => why = format!("{why}{}{e}", if why.is_empty() { "" } else { "; " }),
        }
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.GetDeviceRemovedReason() } {
            return Err(format!("{why}; the host's device was removed ({e})"));
        }
    }
    Err(why)
}

/// The resource flags to try, in order: a reserved buffer and the heaps of
/// sections may disagree about cross-adapter sharing.
fn candidates() -> [D3D12_RESOURCE_FLAGS; 3] {
    [
        D3D12_RESOURCE_FLAG_ALLOW_CROSS_ADAPTER | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_FLAG_NONE,
    ]
}

fn try_flags(device: &ID3D12Device, host: &ID3D12Device, flags: D3D12_RESOURCE_FLAGS) -> Result<i32, String> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query that fills our structure.
    unsafe { device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32) }
        .map_err(|e| format!("no options: {e}"))?;
    if options.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
        return Err(format!("tiled resources tier {} (2 needed: unmapped tiles read as zeros)", options.TiledResourcesTier.0));
    }
    const SIZE: usize = 4 * TILE;
    // SAFETY: the section and the view are made here and closed at the end;
    // every address used lies inside them.
    unsafe {
        let invalid = windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        let handle = mem::CreateFileMappingW(invalid, std::ptr::null(), mem::PAGE_READWRITE | mem::SEC_COMMIT, 0, SIZE as u32, std::ptr::null());
        if handle.is_null() {
            return Err("no section made".to_owned());
        }
        let view = mem::MapViewOfFile(handle, mem::FILE_MAP_ALL_ACCESS, 0, 0, SIZE);
        if view.Value.is_null() {
            windows_sys::Win32::Foundation::CloseHandle(handle);
            return Err("no view made".to_owned());
        }
        let base = view.Value.cast::<u8>();
        for i in 0..SIZE {
            base.add(i).write((i as u8).wrapping_mul(31).wrapping_add((i >> 16) as u8 * 7 + 3));
        }
        let result = (|| {
            let heap = crate::inplace::open(device, crate::inplace::From::Section(handle as usize)).map_err(|e| format!("the section's heap was refused: {e}"))?;
            let mut rig = crate::inplace::Rig::new(device).map_err(|e| format!("no queue of its own: {e}"))?;
            let mut queue = Queue::new(device).map_err(|e| format!("no mapping queue of its own: {e}"))?;
            let attempt = (|| {
                let resource = reserve(device, 2 * TILE as u64, flags).map_err(|e| format!("no reserved buffer with flags {}: {e}", flags.0))?;
                let maps = [
                    (TileRun { first: 0, tiles: 1, section: 0, heap_tile: 3 }, heap.clone()),
                    (TileRun { first: 1, tiles: 1, section: 0, heap_tile: 1 }, heap.clone()),
                ];
                queue.map(&resource, &maps).map_err(|e| format!("mapping failed with flags {}: {e}", flags.0))?;
                let got = rig.fetch(&resource, 0, 2 * TILE).map_err(|e| format!("reading the mapped tiles failed with flags {}: {e}", flags.0))?;
                let want: Vec<u8> = std::slice::from_raw_parts(base.add(3 * TILE), TILE)
                    .iter()
                    .chain(std::slice::from_raw_parts(base.add(TILE), TILE))
                    .copied()
                    .collect();
                if got != want {
                    return Err(format!("the mapped tiles showed other bytes with flags {}", flags.0));
                }
                Ok(flags.0)
            })();
            // A removed device ends the probe, whichever answer it gave.
            if let Err(e) = device.GetDeviceRemovedReason() {
                return Err(format!("the probe's device was removed with flags {} ({e}); {}", flags.0, attempt.err().unwrap_or_default()));
            }
            if let Err(e) = host.GetDeviceRemovedReason() {
                return Err(format!("the host's device was removed with flags {} ({e})", flags.0));
            }
            attempt
        })();
        mem::UnmapViewOfFile(view);
        windows_sys::Win32::Foundation::CloseHandle(handle);
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const K: usize = TILE;

    fn run(at: usize, len: usize, section: usize, offset: u64) -> Run {
        Run { at, len, section, offset }
    }

    #[test]
    fn runs_become_tile_runs_from_the_window_start() {
        let base = 0x40_0000;
        let runs = [run(base, 2 * K, 3, 5 * K as u64), run(base + 3 * K, K, 4, 0)];
        assert_eq!(
            tile_runs(&runs, base),
            Some(vec![
                TileRun { first: 0, tiles: 2, section: 3, heap_tile: 5 },
                TileRun { first: 3, tiles: 1, section: 4, heap_tile: 0 },
            ])
        );
        // Off the tile lines: left as a copy.
        assert_eq!(tile_runs(&[run(base + 16, K, 3, 0)], base), None);
        assert_eq!(tile_runs(&[run(base, K, 3, 16)], base), None);
        assert_eq!(tile_runs(&[run(base, K + 16, 3, 0)], base), None);
    }

    #[test]
    fn an_ask_must_lie_over_whole_runs_without_a_hole() {
        let base = 0x40_0000;
        let runs = [run(base, 2 * K, 3, 0), run(base + 2 * K, K, 5, 0), run(base + 4 * K, K, 5, 9 * K as u64)];
        assert!(covers(&runs, base + 100, base + 3 * K));
        assert!(!covers(&runs, base + 100, base + 3 * K + 1));
        assert!(!covers(&runs, base + 3 * K, base + 4 * K + 8));
        assert!(covers(&runs, base + 4 * K, base + 5 * K));
        assert!(!covers(&[], base, base + 1));
    }

    #[test]
    fn the_childs_arguments_and_answers_round_trip() {
        let luid = windows::Win32::Foundation::LUID { LowPart: 0xdead_beef, HighPart: -2 };
        let (back, flags) = parse_child(&child_arg(luid, 20)).unwrap();
        assert_eq!((back.LowPart, back.HighPart, flags), (0xdead_beef, -2, 20));
        assert!(parse_child("1:2").is_err() && parse_child("x:1:2").is_err());
        // Other lines of the child's output (the program's own) are passed over.
        assert_eq!(parse_answer("a line\nTILE-PROBE OK 4\n"), Ok(4));
        assert_eq!(parse_answer("TILE-PROBE FAIL removed (0x887a0005)\n"), Err("removed (0x887a0005)".to_owned()));
        assert!(parse_answer("").unwrap_err().contains("said nothing"));
    }

    #[test]
    fn a_refusal_keeps_the_level_at_two() {
        // Not probed: nothing says it failed.
        assert!(!failed() || FLAGS.get().is_some_and(|r| r.is_err()));
    }
}
