//! Less work per draw and dispatch (`VICTORY_DRAW_LEAN`).
//!
//! `VICTORY_DRAW_LEAN=0` (the default): nothing changes and nothing is
//! counted. `=1`: a bind skips the root constants and root views the host
//! list already holds (same root signature since they were set, same
//! values or address), and the transitions a draw needs are recorded in one
//! barrier call; the steps of a bind are counted and timed, and shown in
//! the 5-second statistics with the recording counters.
//! `=2`: the steps are counted and timed only, the work stays as it is (to
//! measure before and after).
//!
//! What the cache holds is dropped whenever the host list's root signature
//! is set again (a new signature, a new list, after an indirect execution or
//! any pass of ours that records root arguments): see
//! [`RootCache::forget`]. A root view's address is the address in the card's
//! copy; the refresh of that copy (what makes it current) is not skipped,
//! only the call that binds the same address again.

use std::sync::atomic::{AtomicU64, Ordering};

/// The switch's level, read once.
pub(crate) fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("VICTORY_DRAW_LEAN")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// Whether the cache and the batching work.
pub(crate) fn on() -> bool {
    level() == 1
}

/// Whether the steps are counted.
pub(crate) fn counting() -> bool {
    level() >= 1
}

/// What a bind does, per step.
#[derive(Clone, Copy)]
pub(crate) enum Step {
    /// Whole `bind` calls.
    Bind,
    /// Descriptor tables resolved (`State::tables`), per stage.
    Tables,
    /// Root constants set / skipped as the same.
    Constants,
    SkippedConstants,
    /// Root views resolved and set / skipped as the same address.
    Views,
    SkippedViews,
    /// Root signature set / pipeline set / heaps set.
    RootSignatures,
    Pipelines,
    Heaps,
    /// Transitions recorded for a draw's targets / barrier calls they took.
    Transitions,
    BarrierCalls,
}

const STEPS: usize = Step::BarrierCalls as usize + 1;
const NAMES: [&str; STEPS] = [
    "binds",
    "stage tables",
    "root constants set",
    "root constants skipped",
    "root views set",
    "root views skipped",
    "root signatures set",
    "pipelines set",
    "heap sets",
    "transitions",
    "barrier calls",
];

static COUNTS: [AtomicU64; STEPS] = [const { AtomicU64::new(0) }; STEPS];
static NANOS: [AtomicU64; STEPS] = [const { AtomicU64::new(0) }; STEPS];

pub(crate) fn count(step: Step, n: u64) {
    if counting() {
        COUNTS[step as usize].fetch_add(n, Ordering::Relaxed);
    }
}

/// `f`'s result; its time added to `step` (when counting), and one count.
pub(crate) fn timed<T>(step: Step, f: impl FnOnce() -> T) -> T {
    if !counting() {
        return f();
    }
    let started = std::time::Instant::now();
    let out = f();
    NANOS[step as usize].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    COUNTS[step as usize].fetch_add(1, Ordering::Relaxed);
    out
}

/// The counters as one line per frame, and back to zero.
pub(crate) fn take_line(frames: f64) -> Option<String> {
    if !counting() {
        return None;
    }
    let frames = frames.max(1.0);
    let mut text = format!("draw lean (VICTORY_DRAW_LEAN={}) per frame:", level());
    for i in 0..STEPS {
        let n = COUNTS[i].swap(0, Ordering::Relaxed);
        let ns = NANOS[i].swap(0, Ordering::Relaxed);
        if ns > 0 {
            text.push_str(&format!(" {} {:.0} ({:.1} ms);", NAMES[i], n as f64 / frames, ns as f64 / 1e6 / frames));
        } else {
            text.push_str(&format!(" {} {:.0};", NAMES[i], n as f64 / frames));
        }
    }
    Some(text)
}

/// What the host list holds in one root parameter, if this layer set it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Held {
    /// A view's GPU address.
    View(u64),
    /// Root constants: dwords, and a digest of them.
    Constants(u32, u64),
}

/// The root arguments set since the root signature was, graphics and compute.
#[derive(Default)]
pub(crate) struct RootCache {
    held: [Vec<Option<Held>>; 2],
}

fn digest(values: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in values {
        h = (h ^ u64::from(v)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn constants_key(values: &[u32]) -> Held {
    Held::Constants(values.len() as u32, digest(values))
}

impl RootCache {
    /// The root signature of `compute` was set (or may have been): its
    /// arguments are undefined from here.
    pub(crate) fn forget(&mut self, compute: bool) {
        self.held[usize::from(compute)].clear();
    }

    /// One parameter was set by someone else.
    pub(crate) fn forget_param(&mut self, compute: bool, param: u32) {
        if let Some(h) = self.held[usize::from(compute)].get_mut(param as usize) {
            *h = None;
        }
    }

    fn swap(&mut self, compute: bool, param: u32, now: Held) -> bool {
        let held = &mut self.held[usize::from(compute)];
        let at = param as usize;
        if held.len() <= at {
            held.resize(at + 1, None);
        }
        let same = held[at] == Some(now);
        held[at] = Some(now);
        same
    }

    /// Whether root constants at `param` are what the list holds already.
    /// Always false (and nothing kept) with the switch off.
    pub(crate) fn same_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> bool {
        on() && self.swap(compute, param, constants_key(values))
    }

    /// Whether the root view at `param` is at `gpu` in the list already.
    pub(crate) fn same_view(&mut self, compute: bool, param: u32, gpu: u64) -> bool {
        on() && self.swap(compute, param, Held::View(gpu))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // `on()` reads the environment once, so the keys are tested through `swap`.
    #[test]
    fn same_value_is_found_again() {
        let mut c = RootCache::default();
        assert!(!c.swap(false, 3, Held::View(0x1000)));
        assert!(c.swap(false, 3, Held::View(0x1000)));
        assert!(!c.swap(false, 3, Held::View(0x2000)));
        assert!(c.swap(false, 3, Held::View(0x2000)));
    }

    #[test]
    fn constants_differ_by_value_and_length() {
        let mut c = RootCache::default();
        assert!(!c.swap(true, 0, constants_key(&[1, 2, 3])));
        assert!(c.swap(true, 0, constants_key(&[1, 2, 3])));
        assert!(!c.swap(true, 0, constants_key(&[1, 2, 4])));
        assert!(!c.swap(true, 0, constants_key(&[1, 2, 4, 0])));
    }

    #[test]
    fn a_view_never_equals_constants() {
        let mut c = RootCache::default();
        c.swap(false, 0, Held::View(5));
        assert!(!c.swap(false, 0, constants_key(&[5])));
    }

    #[test]
    fn graphics_and_compute_are_apart() {
        let mut c = RootCache::default();
        assert!(!c.swap(false, 1, Held::View(8)));
        assert!(!c.swap(true, 1, Held::View(8)));
    }

    #[test]
    fn a_new_root_signature_forgets() {
        let mut c = RootCache::default();
        c.swap(false, 2, Held::View(8));
        c.swap(true, 2, Held::View(8));
        c.forget(false);
        assert!(!c.swap(false, 2, Held::View(8)));
        assert!(c.swap(true, 2, Held::View(8)));
    }

    #[test]
    fn a_param_set_elsewhere_is_forgotten() {
        let mut c = RootCache::default();
        c.swap(true, 5, constants_key(&[7]));
        c.forget_param(true, 5);
        assert!(!c.swap(true, 5, constants_key(&[7])));
        c.forget_param(true, 99);
    }
}
