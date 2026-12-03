//! The title's performance counter, which nearly stands still while the
//! runtime holds the title for work of its own.
//!
//! The frame recorder (`replay`) stops the title for as long as it copies the
//! card's memory out and writes the capture: on a PC with 16 GB of memory a
//! full frame took ~90 s (run 777, 02/12). The title's watchdog reads
//! `QueryPerformanceCounter` once a second, sees no progress of its main
//! thread for 30 s and ends the process on purpose. While a [`Hold`] lives,
//! the counter the title reads (`victory-hle`, module `clock`) runs [`SLOW`]
//! times slower than the host's; when the last hold ends it goes on at the
//! host's pace from where it was, the time held left out for good. So the
//! title never sees the time go back, and a held minute looks like 0.6 s.
//!
//! Slower rather than stopped: the title has waits that spin on this counter
//! (its frame pacing, timed polls); a stopped counter would keep them waiting
//! for ever while the recorder waits for the title.
//!
//! The frame recorder holds the clock for the whole capture
//! (`replay::snap::Capture` owns a hold from the frame it picks until it is
//! written). Only `QueryPerformanceCounter` is held: the title's other clocks
//! (`GetTickCount64`, the time of day, `rdtsc`) go on.
//!
//! Change here when another of our long stalls must be hidden from the title:
//! take a [`hold`] around it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering, fence};

/// How many times slower the title's counter runs while held.
pub const SLOW: i64 = 100;

/// Odd while the values below change (a sequence lock: readers never wait on
/// the writers' mutex).
static GEN: AtomicU64 = AtomicU64::new(0);
/// The title's counter when the hold began, -1 when not held.
static AT_TITLE: AtomicI64 = AtomicI64::new(-1);
/// The host's counter when the hold began.
static AT_HOST: AtomicI64 = AtomicI64::new(0);
/// Ticks left out of the title's counter: what all holds so far hid.
static OFFSET: AtomicI64 = AtomicI64::new(0);
/// Holds alive (writers only).
static HOLDS: Mutex<u32> = Mutex::new(0);

/// The counter the title sees, given the host's.
pub fn title_ticks(host: i64) -> i64 {
    loop {
        let g1 = GEN.load(Ordering::Acquire);
        if g1 & 1 == 1 {
            std::hint::spin_loop();
            continue;
        }
        let at_title = AT_TITLE.load(Ordering::Relaxed);
        let at_host = AT_HOST.load(Ordering::Relaxed);
        let offset = OFFSET.load(Ordering::Relaxed);
        fence(Ordering::Acquire);
        if GEN.load(Ordering::Relaxed) != g1 {
            continue;
        }
        return if at_title >= 0 {
            at_title + (host - at_host).max(0) / SLOW
        } else {
            host - offset
        };
    }
}

/// Ticks left out so far (for the log).
pub fn held_ticks() -> i64 {
    OFFSET.load(Ordering::Acquire)
}

/// While this lives, the title's counter runs [`SLOW`] times slower.
#[must_use]
pub struct Hold(());

/// Slows the title's counter until what this returns is dropped. Holds nest.
pub fn hold() -> Hold {
    hold_at(host_ticks())
}

/// Changes the shared values under the sequence lock (`holds` held).
fn publish(f: impl FnOnce()) {
    let g = GEN.load(Ordering::Relaxed);
    GEN.store(g + 1, Ordering::Relaxed);
    fence(Ordering::Release);
    f();
    GEN.store(g + 2, Ordering::Release);
}

fn hold_at(host: i64) -> Hold {
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    if *holds == 0 {
        let title = host - OFFSET.load(Ordering::Relaxed);
        publish(|| {
            AT_HOST.store(host, Ordering::Relaxed);
            AT_TITLE.store(title.max(0), Ordering::Relaxed);
        });
    }
    *holds += 1;
    Hold(())
}

fn release_at(host: i64) {
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    *holds = holds.saturating_sub(1);
    if *holds == 0 {
        let held = (host - AT_HOST.load(Ordering::Relaxed)).max(0);
        let hidden = held - held / SLOW;
        tracing::info!(
            seconds = held as f64 / host_frequency() as f64,
            "the title's clock ran {SLOW}x slower while we held the title"
        );
        publish(|| {
            OFFSET.fetch_add(hidden, Ordering::Relaxed);
            AT_TITLE.store(-1, Ordering::Relaxed);
        });
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        release_at(host_ticks());
    }
}

#[cfg(windows)]
fn host_ticks() -> i64 {
    let mut t = 0i64;
    // SAFETY: writes one i64.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut t) };
    t
}

#[cfg(windows)]
fn host_frequency() -> i64 {
    let mut f = 0i64;
    // SAFETY: writes one i64.
    unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut f) };
    f.max(1)
}

#[cfg(not(windows))]
fn host_ticks() -> i64 {
    use std::sync::LazyLock;
    static START: LazyLock<std::time::Instant> = LazyLock::new(std::time::Instant::now);
    START.elapsed().as_nanos() as i64
}

#[cfg(not(windows))]
fn host_frequency() -> i64 {
    1_000_000_000
}

#[cfg(test)]
mod tests {
    use super::*;

    // One test: the state is the process's.
    #[test]
    fn a_hold_slows_the_title_counter_and_leaves_its_time_out() {
        let base = OFFSET.load(Ordering::Acquire);
        assert_eq!(title_ticks(100_000), 100_000 - base);
        let outer = hold_at(100_000);
        // Slowed, whatever the host says, and holds nest.
        assert_eq!(title_ticks(150_000), 100_000 - base + 50_000 / SLOW);
        let inner = hold_at(120_000);
        std::mem::forget(inner);
        release_at(130_000);
        assert_eq!(title_ticks(160_000), 100_000 - base + 60_000 / SLOW);
        std::mem::forget(outer);
        release_at(200_000);
        // Goes on at the host's pace from where it was: 100_000 ticks held,
        // 1_000 of them seen.
        assert_eq!(title_ticks(200_000), 100_000 - base + 1_000);
        assert_eq!(title_ticks(200_500), 100_000 - base + 1_500);
        assert_eq!(held_ticks(), base + 99_000);
    }
}
