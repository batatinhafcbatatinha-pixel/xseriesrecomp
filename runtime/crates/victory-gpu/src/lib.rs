//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

#[cfg(windows)]
mod ahead;
#[cfg(windows)]
mod adapt;
mod gpu_ro;
pub mod access;
pub use access::{title_memory_declared, title_memory_joined, title_memory_split, title_memory_undeclared};
pub use gpu_ro::set_range as title_memory_gpu_readonly;
#[cfg(windows)]
mod scoped;
#[cfg(windows)]
mod barriers;
#[cfg(windows)]
mod ambient;
#[cfg(all(windows, feature = "diagnostics"))]
mod capture;
#[cfg(windows)]
mod compose;
pub mod console;
#[cfg(all(windows, feature = "diagnostics"))]
mod copystat;
#[cfg(windows)]
mod mem_census;
#[cfg(all(windows, feature = "diagnostics"))]
mod faultbook;
#[cfg(windows)]
mod cores;
pub mod descriptor;
pub mod device;
#[cfg(windows)]
mod draw;
mod lean;
pub mod dxgi;
#[cfg(windows)]
mod external;
pub mod fence;
pub mod frame;
#[cfg(all(windows, feature = "diagnostics"))]
mod book;
#[cfg(windows)]
mod heap_marks;
#[cfg(windows)]
mod host;
/// The F1 settings menu is shown (`host/menu.rs`): the title gets no keyboard meanwhile
/// (read by the input module).
pub static SETTINGS_MENU_OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(windows)]
mod indirect;
#[cfg(windows)]
mod inplace;
#[cfg(windows)]
mod port;
#[cfg(windows)]
pub mod port_descriptors;
#[cfg(windows)]
mod land;
pub mod list;
pub mod object;
pub mod pipeline;
#[cfg(windows)]
mod picked;
#[cfg(windows)]
mod pool;
#[cfg(all(windows, feature = "diagnostics"))]
mod popwatch;
#[cfg(windows)]
mod primitive;
// xseriesrecomp: how far host lists got on the card, kept past a lost device (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
mod progress;
pub mod query;
pub mod title_clock;
pub mod queue;
#[cfg(all(windows, feature = "diagnostics"))]
pub mod replay;
#[cfg(all(windows, feature = "diagnostics"))]
mod readcensus;
#[cfg(windows)]
mod feedback;
mod coherence;
mod frametimes;
#[cfg(test)]
mod test_serial;
#[cfg(windows)]
mod residency;
#[cfg(windows)]
mod budget;
#[cfg(windows)]
mod cardlife;
#[cfg(windows)]
mod usage;
mod dirty;
pub mod resource;
pub mod save_share;
pub mod root;
#[cfg(windows)]
mod plaincopy;
#[cfg(windows)]
mod safecopy;
#[cfg(windows)]
mod sampler;
#[cfg(windows)]
pub mod shader_cache;
#[cfg(windows)]
mod memory;
#[cfg(windows)]
mod ram;
/// `VICTORY_RAM_LAZY` (`ram::lazy`), for the title's memory calls: whether
/// title commits of [`TITLE_LAZY_MIN`] or more are only reserved; the
/// range then reserved; the title's frees; commits before the kernel writes
/// or the title protects; the title's view of a reserved region.
#[cfg(windows)]
pub fn title_commit_lazily() -> bool {
    ram::lazy::on()
}
#[cfg(windows)]
pub const TITLE_LAZY_MIN: usize = ram::lazy::LAZY_MIN;
/// The runtime mapped `[at, at + len)` as a view of its own of the title's
/// physical-page `section` from byte `offset` on (the memory census counts
/// the pages it shares with the title's views once).
#[cfg(windows)]
pub fn ram_runtime_view(at: usize, len: usize, section: usize, offset: u64) {
    ram::owners::note_view(at, len, ram::owners::Owner::RuntimeViews, section, offset);
}
/// `VICTORY_RAM=2`: the structural cuts are on (the HLE's views of its
/// sections lie above the title's range and let go of parked pages,
/// `ram::parked`).
#[cfg(windows)]
pub fn ram_structural() -> bool {
    ram::structural()
}
#[cfg(windows)]
pub use ram::parked::{Event as RamParked, event as ram_parked, register as ram_parked_pass};
/// The view [`ram_runtime_view`] told of at `at` is unmapped.
#[cfg(windows)]
pub fn ram_runtime_view_gone(at: usize) {
    ram::owners::forget(at);
}
#[cfg(windows)]
pub use ram::lazy::{commit as title_lazy_commit, forget as title_lazy_forget, query_fix as title_lazy_query_fix, reserved as title_lazy_reserved};
#[cfg(windows)]
mod shadow;
#[cfg(windows)]
mod tiles;
mod tilemap;
pub mod signature;
#[cfg(windows)]
pub mod streamline;
mod switch;
#[cfg(all(windows, feature = "diagnostics"))]
mod ab;
#[cfg(windows)]
mod tdr;
#[cfg(windows)]
mod texture;
pub mod timeline;
#[cfg(windows)]
pub mod titlewrite;
/// The card's work per frame, the title's and the layer's (`VICTORY_GPU_WORK`).
mod work;
#[cfg(windows)]
mod upload;
#[cfg(windows)]
mod watch;
#[cfg(windows)]
mod zerocopy;
#[cfg(windows)]
mod texback;

#[cfg(windows)]
pub use host::on_failure;

/// Starts making the host device on a thread of its own, before the title runs
/// (`VICTORY_HOST_EARLY=0`: not; the title's first device call makes it then).
/// `D3D12CreateDevice` takes 0.4 s on some starts and 18-25 s on others (the
/// driver's own time); made in the title's device call, the long ones count
/// against the title's start-up watchdog, which ends the process when its main
/// thread shows no progress for 30 s (a write to address 0). The title's call
/// then waits only for what is left.
#[cfg(windows)]
pub fn make_host_early() {
    if std::env::var_os("VICTORY_HOST_EARLY").is_some_and(|v| v == "0") {
        return;
    }
    let started = std::time::Instant::now();
    let spawned = std::thread::Builder::new().name("host device".into()).spawn(move || {
        let made = host::host().is_some();
        tracing::info!(made, ms = started.elapsed().as_millis() as u64, "host device made ahead of the title (VICTORY_HOST_EARLY)");
    });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "host device not made ahead: no thread for it");
    }
}
/// Reserves the address space for memory shaders read by address; call it
/// first thing, before the process's other allocations can fill [4 GiB, 2^37).
#[cfg(windows)]
pub use upload::reserve_space as reserve_upload_space;

/// Whether `switch` is on now, if it is one of those `VICTORY_AB` turns on and
/// off while the title runs (`ab`).
#[cfg(all(windows, feature = "diagnostics"))]
pub fn switched(switch: &str) -> Option<bool> {
    ab::pick(switch)
}

/// What the frame is at (`copystat::phase`), for the sampling profiler.
#[cfg(all(windows, feature = "diagnostics"))]
pub fn frame_phase() -> u32 {
    // 0x100: a kernel write-watch asking has waited half a millisecond or more.
    copystat::phase() | if watch::asking_long() { 0x100 } else { 0 }
}

/// Frames the title has begun (its frame waits that ended), for logs.
pub fn frames_begun() -> u64 {
    frame::current()
}
#[cfg(windows)]
pub use inplace::{title_memory_freeing, title_memory_section, title_memory_section_gone, title_memory_view};
#[cfg(windows)]
pub use tilemap::probe_child as tile_probe_child;
pub use zerocopy::level as zero_copy_level;
pub use zerocopy::section_bytes as zero_copy_section_bytes;
pub use zerocopy::split_pages as zero_copy_split;
#[cfg(windows)]
pub use shadow::title_memory_write_combined;
#[cfg(windows)]
pub use watch::{
    SoftViews, kernel_writing, soft_view_guards, title_memory_allocated, title_memory_freed, title_memory_made_real,
    title_memory_protecting, title_memory_reading, title_memory_remapped, title_memory_remapping, title_memory_splitting,
    title_memory_unmapping,
    title_memory_written, use_lazy_views, use_soft_views, writing as kernel_will_write,
};
