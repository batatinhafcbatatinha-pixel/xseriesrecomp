//! The card's work per frame: what the title asked for and what the layer
//! adds to it (`VICTORY_GPU_WORK`, read once; xseriesrecomp
//! RUNTIME-SWITCHES style).
//!
//! - unset or `0`: today's path, bit for bit; nothing is counted.
//! - `1`: counted only. One line per frame-rate line: the title's direct
//!   dispatches (groups, threads the title asked for, threads the host
//!   launches, lanes of 32-wide host waves and of 64-wide console waves),
//!   the title's indirect executions (draws: the frame-rate line); the
//!   layer's own dispatches by site (argument clamps, batched clamps,
//!   compares of card copies, others); barrier calls by what they do
//!   (waits for every earlier shader write, waits on one resource,
//!   transitions between two read-only states, other transitions,
//!   aliasing) and how many of them the layer recorded at its own sites.
//! - `2`: counted, and the layer's reductions that cannot change a result:
//!   a texture that a list only reads, moved between the pixel-shader read
//!   and the non-pixel read state (draws and dispatches taking turns at it),
//!   is moved once to both together and stays there while it is only read,
//!   instead of a transition at each change of reader (`list::ensure_state`
//!   and `ensure_states`, the layer's own moves of title textures; the
//!   title's own barriers and the copies' moves are as before). D3D12 lets a
//!   resource be in several read-only states at once, and reads see the
//!   same bytes in any of them; a later write still gets its transition
//!   (from the combined state). Nothing the title records is dropped.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The switch's level: 0 off, 1 counted, 2 counted and reduced.
pub(crate) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| parse(std::env::var("VICTORY_GPU_WORK").ok().as_deref()))
}

fn parse(v: Option<&str>) -> u8 {
    match v.map(str::trim) {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    }
}

/// Whether anything is counted.
#[inline]
pub(crate) fn counting() -> bool {
    level() >= 1
}

/// Whether the reductions are on.
#[inline]
pub(crate) fn reducing() -> bool {
    level() >= 2
}

/// The counters, since the last line.
#[derive(Clone, Copy)]
#[repr(usize)]
pub(crate) enum C {
    /// The title's direct dispatches recorded on the host.
    TitleDispatches,
    /// Their thread groups.
    TitleGroups,
    /// Threads the title asked for (groups x the console program's group size).
    TitleThreads,
    /// Threads the host launches for them (groups x the host program's group size).
    HostThreads,
    /// Lanes of the host's 32-wide waves they occupy (a partial wave counts whole).
    HostLanes,
    /// Lanes of the console's 64-wide waves the same groups occupy there.
    ConsoleLanes,
    /// The title's indirect executions (draws, mesh and compute dispatches).
    TitleIndirect,
    /// The layer's dispatches: argument clamps, one execution each.
    LayerClamp,
    /// Batched argument clamps.
    LayerBatchClamp,
    /// Compares of copies in the card's memory after submissions.
    LayerCompare,
    /// Other passes of the layer's own (hashes of what was sent up, sends,
    /// checks, stand-ins).
    LayerOther,
    /// Barrier calls (`ResourceBarrier`) at the counted sites.
    BarrierCalls,
    /// Barriers that wait for every earlier shader write (a UAV barrier
    /// naming no resource).
    WaitAll,
    /// UAV barriers on one resource.
    WaitOne,
    /// Transitions between two read-only states.
    ReadToRead,
    /// Other transitions (a write state on one side).
    Transitions,
    /// Aliasing barriers.
    Aliasing,
    /// Barrier calls that are the title's own barriers (its barrier groups
    /// and legacy barriers), a subset of `BarrierCalls`; the rest are the
    /// layer's (texture moves, clamps, compares, preludes, budgets, sends).
    TitleBarrierCalls,
    /// Transitions left out by level 2 (the texture already in a combined
    /// read state that covers the wanted one).
    ReadMerged,
    /// Transitions turned by level 2 into one to a combined read state.
    ReadWidened,
}

const N: usize = C::ReadWidened as usize + 1;
static COUNTS: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

/// Adds `n` to a counter (when counting).
#[inline]
pub(crate) fn add(c: C, n: u64) {
    if counting() {
        COUNTS[c as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// A direct dispatch of the title: `groups` thread groups of a program whose
/// console group has `console` threads (`[x, y, z]`) and whose host group has
/// `host` threads.
pub(crate) fn title_dispatch(groups: [u32; 3], console: Option<[u32; 3]>, host: Option<u32>) {
    if !counting() {
        return;
    }
    let groups = groups.iter().map(|&g| u64::from(g)).product::<u64>();
    let console = console.map_or(0, |t| t.iter().map(|&n| u64::from(n)).product::<u64>());
    let host = host.map_or(console, u64::from);
    let [title_threads, host_threads, host_lanes, console_lanes] = lanes(groups, console, host);
    add(C::TitleDispatches, 1);
    add(C::TitleGroups, groups);
    add(C::TitleThreads, title_threads);
    add(C::HostThreads, host_threads);
    add(C::HostLanes, host_lanes);
    add(C::ConsoleLanes, console_lanes);
}

/// Threads asked, threads launched, host lanes (waves of 32), console lanes
/// (waves of 64), of `groups` groups of `console` threads run as groups of
/// `host` threads.
fn lanes(groups: u64, console: u64, host: u64) -> [u64; 4] {
    [
        groups * console,
        groups * host,
        groups * host.div_ceil(32) * 32,
        groups * console.div_ceil(64) * 64,
    ]
}

/// Host threads in a group of the program with console group `threads`
/// (`paired`: one host wave of 32 for each console wave of 64).
pub(crate) fn host_group(threads: Option<[u32; 3]>, paired: bool) -> Option<u32> {
    let n = threads?.iter().product::<u32>();
    Some(if paired { 32 * n.div_ceil(64) } else { n })
}

/// Barriers about to be recorded in one call.
#[cfg(windows)]
pub(crate) fn barriers(all: &[windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER]) {
    use windows::Win32::Graphics::Direct3D12::*;
    if !counting() || all.is_empty() {
        return;
    }
    add(C::BarrierCalls, 1);
    for b in all {
        match b.Type {
            D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                // SAFETY: the union member the type names.
                let named = unsafe { b.Anonymous.UAV.pResource.is_some() };
                add(if named { C::WaitOne } else { C::WaitAll }, 1);
            }
            D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                // SAFETY: as above.
                let t = unsafe { &b.Anonymous.Transition };
                let (before, after) = (t.StateBefore.0 as u32, t.StateAfter.0 as u32);
                add(if read_only(before) && read_only(after) { C::ReadToRead } else { C::Transitions }, 1);
            }
            _ => add(C::Aliasing, 1),
        }
    }
}

/// The read-only states a texture can hold together: vertex and constant
/// buffer, index buffer, depth read, non-pixel and pixel shader read,
/// indirect argument, copy source, resolve source.
pub(crate) const READ_ONLY: u32 = 0x1 | 0x2 | 0x20 | 0x40 | 0x80 | 0x200 | 0x800 | 0x2000;

/// Whether `state` is one or more read-only states (and not common, 0).
pub(crate) fn read_only(state: u32) -> bool {
    state != 0 && state & !READ_ONLY == 0
}

/// The texture-reading states level 2 combines: non-pixel and pixel shader
/// read. (Copy source stays apart: `texture.rs` takes a change of state into
/// it as a sign the texture was used since its last copy.)
const MERGED: u32 = 0x40 | 0x80;

/// Level 2: where a texture in state `before` is wanted in `wanted` within
/// one list, the state to track and whether a barrier is needed
/// (`Some(state)`: move from `before` to `state`; `None`: stay in `before`).
/// Only changes between the read states of [`MERGED`] are combined; any
/// other change is `Some(wanted)`, as without the switch. `legal` strips the
/// states the texture's flags forbid.
pub(crate) fn merged_read(before: u32, wanted: u32, legal: impl Fn(u32) -> u32) -> Option<u32> {
    if before == wanted {
        return None;
    }
    let mergeable = |s: u32| s != 0 && s & !MERGED == 0;
    if !mergeable(before) || !mergeable(wanted) {
        return Some(wanted);
    }
    if before & wanted == wanted {
        add(C::ReadMerged, 1);
        return None;
    }
    let both = legal(before | wanted);
    if both == wanted || both & wanted != wanted || !mergeable(both) {
        return Some(wanted);
    }
    add(C::ReadWidened, 1);
    Some(both)
}

/// The line, with the frame-rate line (`frames` frames since the last).
pub(crate) fn line(frames: f64) {
    if !counting() || frames <= 0.0 {
        return;
    }
    let v: Vec<f64> = COUNTS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    let g = |c: C| v[c as usize];
    let m = |c: C| g(c) / 1e6;
    let layer = g(C::LayerClamp) + g(C::LayerBatchClamp) + g(C::LayerCompare) + g(C::LayerOther);
    tracing::info!(
        "the card's work per frame (VICTORY_GPU_WORK={}): title {:.0} dispatches ({:.0} groups; threads asked {:.3} M, \
         launched on the host {:.3} M, host wave lanes {:.3} M, console wave lanes {:.3} M), {:.0} indirect executions (draws: the frame-rate line); \
         layer {layer:.0} dispatches ({:.0} clamps, {:.0} batched clamps, {:.0} compares, {:.0} other); barrier calls {:.0} \
         ({:.0} the title's, the rest the layer's): {:.0} waits for every shader write, {:.0} waits on one resource, {:.0} read-to-read \
         transitions, {:.0} other transitions, {:.0} aliasing; read states combined: {:.0} transitions left out, {:.0} widened",
        level(),
        g(C::TitleDispatches),
        g(C::TitleGroups),
        m(C::TitleThreads),
        m(C::HostThreads),
        m(C::HostLanes),
        m(C::ConsoleLanes),
        g(C::TitleIndirect),
        g(C::LayerClamp),
        g(C::LayerBatchClamp),
        g(C::LayerCompare),
        g(C::LayerOther),
        g(C::BarrierCalls),
        g(C::TitleBarrierCalls),
        g(C::WaitAll),
        g(C::WaitOne),
        g(C::ReadToRead),
        g(C::Transitions),
        g(C::Aliasing),
        g(C::ReadMerged),
        g(C::ReadWidened),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_levels() {
        assert_eq!(parse(None), 0);
        assert_eq!(parse(Some("0")), 0);
        assert_eq!(parse(Some("1")), 1);
        assert_eq!(parse(Some(" 2 ")), 2);
        assert_eq!(parse(Some("yes")), 0);
    }

    #[test]
    fn lanes_of_groups() {
        // 10 groups of 64 threads: the same lanes on both, nothing added.
        assert_eq!(lanes(10, 64, 64), [640, 640, 640, 640]);
        // Groups of 8 threads: a host wave of 32 each, a console wave of 64.
        assert_eq!(lanes(10, 8, 8), [80, 80, 320, 640]);
        // Paired form: 256 console threads run as 128 host threads.
        assert_eq!(lanes(1, 256, 128), [256, 128, 128, 256]);
    }

    #[test]
    fn host_group_sizes() {
        assert_eq!(host_group(Some([8, 8, 1]), false), Some(64));
        assert_eq!(host_group(Some([256, 1, 1]), true), Some(128));
        assert_eq!(host_group(Some([8, 1, 1]), true), Some(32));
        assert_eq!(host_group(None, false), None);
    }

    #[test]
    fn read_only_states() {
        assert!(read_only(0x40));
        assert!(read_only(0x40 | 0x80 | 0x800));
        assert!(!read_only(0));
        assert!(!read_only(0x8));
        assert!(!read_only(0x80 | 0x8));
        assert!(!read_only(0x400));
    }

    #[test]
    fn merged_reads() {
        let all = |s: u32| s;
        // Same state: nothing.
        assert_eq!(merged_read(0x80, 0x80, all), None);
        // Pixel read to non-pixel read: both together.
        assert_eq!(merged_read(0x80, 0x40, all), Some(0xc0));
        // Already in both: nothing to record.
        assert_eq!(merged_read(0xc0, 0x40, all), None);
        assert_eq!(merged_read(0xc0, 0x80, all), None);
        // Copy source and depth read stay apart.
        assert_eq!(merged_read(0xc0, 0x800, all), Some(0x800));
        assert_eq!(merged_read(0x800, 0x40, all), Some(0x40));
        assert_eq!(merged_read(0x20, 0x40, all), Some(0x40));
        // A write on either side: the plain transition.
        assert_eq!(merged_read(0xc0, 0x8, all), Some(0x8));
        assert_eq!(merged_read(0x8, 0x40, all), Some(0x40));
        assert_eq!(merged_read(0x400, 0x800, all), Some(0x800));
        // Render target to read: plain.
        assert_eq!(merged_read(0x4, 0x80, all), Some(0x80));
        // Common is not a read state here.
        assert_eq!(merged_read(0, 0x40, all), Some(0x40));
        // Indirect argument is read-only but not a texture read: plain.
        assert_eq!(merged_read(0x40, 0x200, all), Some(0x200));
        // A state the texture's flags forbid is never added.
        let no_pixel = |s: u32| s & !0x80;
        assert_eq!(merged_read(0x80, 0x40, no_pixel), Some(0x40));
    }
}
