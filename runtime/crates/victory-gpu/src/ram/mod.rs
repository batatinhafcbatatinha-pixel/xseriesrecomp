//! Physical memory of the process and of the driver (`VICTORY_RAM`).
//!
//! RUNTIME SWITCH `VICTORY_RAM`: unset or `0` leaves every path as before.
//! `1` turns on `VICTORY_RAM_LAZY` (set to `0` keeps it off). `2` is `1` and the structural cuts: the title's
//! physical-page sections are never mapped whole a second time (the HLE
//! maps the part in use, [`spans`]). The other parts turn on by their own
//! switch only:
//! measured alone and together (runs 680-686), none saved a measurable byte
//! and together they added about 0.5 GB.
//!
//! - `VICTORY_RAM_WINDOWS`: one window per byte of title memory where it
//!   costs nothing: `VICTORY_WINDOW_UNIFY` is 3 unless it is set, without
//!   unions (`shadow::window_unions`). An ask takes the window alive that
//!   holds it instead of making its own, and the sweep lets go of a window
//!   another alive holds once no slot or list holds it. No window is made
//!   that would not have been, so the windows' memory (the PC's shared with
//!   the card, and the card's) only goes down. (Placing overlapping windows
//!   in one heap was tried and gone: with asks taking the window that holds
//!   them, a heap was one window's in nearly every case, run 677.)
//! - `VICTORY_RAM_IDLE` ([`idle`]): copies in the card's memory are made
//!   without a CPU side (`VICTORY_WINDOW_NO_CPU`, `VICTORY_BUFFER_NO_CPU`:
//!   their CPU side would only mirror title memory), and the CPU side of a copy in the card's
//!   memory that shaders have not been declared to write for a while is
//!   decommitted; the copy goes back to having no CPU side (refreshes and
//!   sends read title memory) and gets its side again, rebuilt from title
//!   memory, at the next declared write.
//! - `VICTORY_RAM_LAZY` ([`lazy`]): title memory committed on first touch
//!   (commits of 1 MiB and more): the commit charge of what the title
//!   never touches goes.
//! - `VICTORY_RAM_CENSUS` ([`census`], its own switch or
//!   `VICTORY_MEM_CENSUS=1` only: a pass walks the whole address space,
//!   about 1.5 s with 200 000 regions, and frames stall behind it, so it is
//!   a measuring tool and no part of `VICTORY_RAM`): a line every five seconds putting
//!   every region of the address space in one owner ([`owners`]) with its
//!   reserved, committed, resident private and resident shared bytes, the
//!   working set with each section page counted once, the PC's memory, hard
//!   faults, the card's memory groups ([`sys`]); and a line of peaks.
//! - `VICTORY_RAM_GIVE` ([`give`], its own switch only): our views of the
//!   title's sections out of the working set, the heaps' free memory given
//!   back, every 30 s while the PC is short of memory (a trim).
//! - `VICTORY_RAM_TRIM`: the trims that already existed behind their own
//!   switches: empty staging blocks (`VICTORY_STAGING_TRIM`), the pool of
//!   reset lists and their scratch (`VICTORY_LIST_POOL_BOUND`), old command
//!   allocators (`VICTORY_ALLOCATOR_TRIM`), the commit of retired CPU sides
//!   (`VICTORY_CPU_DECOMMIT`) and the pages of CPU sides let go
//!   (`VICTORY_CPU_DISCARD`).
//!
//! One line every five seconds says what each category holds and what came
//! back ([`tick`]).

pub(crate) mod census;
pub(crate) mod give;
pub(crate) mod idle;
pub(crate) mod lazy;
pub(crate) mod owners;
pub(crate) mod parked;
pub(crate) mod sys;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

/// The value of a switch: `None` unset, else whether it is on (not `0`).
fn switch(name: &str) -> Option<bool> {
    std::env::var_os(name).map(|v| v != "0" && !v.is_empty())
}

/// `VICTORY_RAM`: whether the safe set is on.
pub(crate) fn on() -> bool {
    level() >= 1
}

/// `VICTORY_RAM`'s level: 0 unset or `0`, 2 for `2` and up, else 1.
pub(crate) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| level_of(std::env::var_os("VICTORY_RAM").as_deref().and_then(|v| v.to_str())))
}

/// A value's level (pure, tested).
fn level_of(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        None | Some("" | "0") => 0,
        Some(v) => v.parse::<u8>().map_or(1, |n| n.clamp(1, 2)),
    }
}

/// `VICTORY_RAM_GIVE` ([`give`]): its own variable only (a working-set
/// trim, not a structural cut: `VICTORY_RAM=2` leaves it off).
pub(crate) fn give_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    alone("VICTORY_RAM_GIVE", &ON)
}

/// `VICTORY_RAM=2`: the structural cuts ([`parked`], the snapshot pool's decay).
pub(crate) fn structural() -> bool {
    level() >= 2
}

/// A part's switch: its own variable if set, else [`on`].
fn part(name: &'static str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| switch(name).unwrap_or_else(on))
}

/// A part `VICTORY_RAM=1` leaves off (measured with no gain: runs 684-686
/// against 680/682): only its own variable turns it on.
fn alone(name: &'static str, cell: &'static OnceLock<bool>) -> bool {
    *cell.get_or_init(|| switch(name).unwrap_or(false))
}

/// `VICTORY_RAM_WINDOWS`: asks take the window that holds them, and the
/// sweep lets go of windows held by another (no unions).
pub(crate) fn windows_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    alone("VICTORY_RAM_WINDOWS", &ON)
}

/// `VICTORY_RAM_LAZY` ([`lazy`]): title commits of 1 MiB and more are
/// reserved and committed on first touch.
pub(crate) fn lazy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    part("VICTORY_RAM_LAZY", &ON)
}

/// `VICTORY_RAM_CENSUS` ([`census`]): the private bytes by owner. Its own
/// variable, or `VICTORY_MEM_CENSUS=1`; never by `VICTORY_RAM` alone (each
/// pass holds frames back for its whole walk).
pub(crate) fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        switch("VICTORY_RAM_CENSUS").unwrap_or_else(|| std::env::var_os("VICTORY_MEM_CENSUS").is_some_and(|v| v == "1"))
    })
}

/// `VICTORY_RAM_IDLE`: idle CPU sides are decommitted and rebuilt on demand.
pub(crate) fn idle_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    alone("VICTORY_RAM_IDLE", &ON)
}

/// `VICTORY_RAM_TRIM`: the older trims, all at once.
pub(crate) fn trim_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    alone("VICTORY_RAM_TRIM", &ON)
}

/// Whether one of the older trim switches is on: its own variable is `1`,
/// or [`trim_on`] (unless the variable says `0`).
pub(crate) fn trim(name: &str) -> bool {
    named(name, trim_on)
}

/// Whether a switch that was there before is on: its own variable is `1`,
/// or, unless it says `0`, `group` (the part of `VICTORY_RAM` it belongs to).
pub(crate) fn named(name: &str, group: fn() -> bool) -> bool {
    match std::env::var_os(name) {
        Some(v) if v == "1" => true,
        Some(v) if v == "0" => false,
        _ => group(),
    }
}

/// Rebuilds of decommitted CPU sides since the start: count, bytes,
/// microseconds.
pub(crate) static REBUILT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Notes one rebuild of `bytes` that took `us`.
pub(crate) fn rebuilt(bytes: u64, us: u64) {
    REBUILT[0].fetch_add(1, Ordering::Relaxed);
    REBUILT[1].fetch_add(bytes, Ordering::Relaxed);
    REBUILT[2].fetch_add(us, Ordering::Relaxed);
}

/// What the line reads from the rest of the runtime, in bytes.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub(crate) struct Census {
    pub(crate) windows: u64,
    pub(crate) window_count: u64,
    /// Since the start: asks that took a window alive that holds them; and
    /// windows let go for another that holds them, and their bytes.
    pub(crate) unify: [u64; 3],
    pub(crate) window_cover: u64,
    pub(crate) cpu_sides: u64,
    pub(crate) staging: u64,
    pub(crate) list_scratch: u64,
    pub(crate) list_spare: u64,
    /// Committed bytes now: the process's private bytes, the PC's memory
    /// the system shares with the card in use by the process, the card's
    /// own; and the same at the first line (for the change since).
    pub(crate) committed: [u64; 3],
    pub(crate) first: [u64; 3],
    /// Of the idle pass: CPU sides kept by reason, and copies looked at.
    pub(crate) kept: [u64; 7],
}

/// The line's text, from the census and the parts' books (pure, tested).
pub(crate) fn line(c: &Census, decommitted: [u64; 3], rebuilt: [u64; 3]) -> String {
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let delta = |i: usize| (c.committed[i] as f64 - c.first[i] as f64) / (1u64 << 20) as f64;
    format!(
        "memory by category (VICTORY_RAM windows={} idle={} trim={}): process private {:.0} MB ({:+.0} since the first line), PC memory shared with the card {:.0} MB ({:+.0}), the card's own {:.0} MB ({:+.0}); window buffers {} of {:.0} MB over {:.0} MB of title memory ({:.0} MB in more than one); since the start {} asks took a window that holds them, {} windows {:.0} MB let go for one that holds them; CPU sides {:.0} MB, decommitted now {:.0} MB in {} sides ({:.0} MB since the start); \
         staging {:.0} MB; list scratch {:.0} MB, of it pooled {:.0} MB; rebuilt on demand {} sides {:.0} MB in {:.1} ms; of {} copies in the card's memory, CPU sides kept: {} used lately, {} busy, {} with ranges declared written, {} with bytes to send, {} with card bytes newer than title memory, {} holding more than a mirror",
        u8::from(windows_on()),
        u8::from(idle_on()),
        u8::from(trim_on()),
        mb(c.committed[0]),
        delta(0),
        mb(c.committed[1]),
        delta(1),
        mb(c.committed[2]),
        delta(2),
        c.window_count,
        mb(c.windows),
        mb(c.window_cover),
        mb(c.windows.saturating_sub(c.window_cover)),
        c.unify[0],
        c.unify[1],
        mb(c.unify[2]),
        mb(c.cpu_sides),
        mb(decommitted[0]),
        decommitted[1],
        mb(decommitted[2]),
        mb(c.staging),
        mb(c.list_scratch),
        mb(c.list_spare),
        rebuilt[0],
        mb(rebuilt[1]),
        rebuilt[2] as f64 / 1000.0,
        c.kept[6],
        c.kept[0],
        c.kept[1],
        c.kept[2],
        c.kept[3],
        c.kept[4],
        c.kept[5],
    )
}

/// The process's private (committed) bytes.
#[cfg(windows)]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a plain structure, zeroed.
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: our own process, a counters structure of the size given.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    c.PrivateUsage as u64
}

/// Every five seconds, from the sweep, with any part on: the line.
#[cfg(windows)]
pub(crate) fn tick() {
    sys::warn_commit_once();
    census::start();
    if !(windows_on() || idle_on() || trim_on()) {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 5_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let m = crate::shadow::memory();
    let video = crate::host::host().and_then(|h| h.video_memory()).unwrap_or_default();
    let committed = [private_bytes(), video[3], video[1]];
    static FIRST: std::sync::OnceLock<[u64; 3]> = std::sync::OnceLock::new();
    let first = *FIRST.get_or_init(|| committed);
    let census = Census {
        committed,
        first,
        kept: idle::kept_counts(),
        windows: m[3],
        window_count: m[2],
        unify: {
            let u = crate::shadow::unified_counts();
            [u[0], u[6], u[7]]
        },
        window_cover: crate::shadow::window_cover(),
        cpu_sides: crate::shadow::PLAIN_BYTES[0].load(Ordering::Relaxed),
        staging: crate::pool::memory()[1] << 20,
        list_scratch: crate::host::ALIVE[2].load(Ordering::Relaxed),
        list_spare: crate::host::ALIVE[4].load(Ordering::Relaxed),
    };
    let rebuilt = REBUILT.each_ref().map(|n| n.load(Ordering::Relaxed));
    tracing::info!("{}", line(&census, idle::decommitted(), rebuilt));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_says_what_was_saved() {
        let c = Census {
            windows: 300 << 20,
            window_count: 7,
            unify: [5, 2, 3 << 20],
            window_cover: 200 << 20,
            cpu_sides: 10 << 20,
            committed: [1000 << 20, 50 << 20, 0],
            first: [1200 << 20, 40 << 20, 0],
            kept: [1, 2, 3, 4, 5, 6, 30],
            ..Default::default()
        };
        let text = line(&c, [4 << 20, 2, 6 << 20], [3, 3 << 20, 1500]);
        assert!(text.contains("window buffers 7 of 300 MB over 200 MB of title memory (100 MB in more than one)"), "{text}");
        assert!(text.contains("5 asks took a window that holds them, 2 windows 3 MB let go"), "{text}");
        assert!(text.contains("decommitted now 4 MB in 2 sides (6 MB since the start)"), "{text}");
        assert!(text.contains("rebuilt on demand 3 sides 3 MB in 1.5 ms"), "{text}");
        assert!(text.contains("process private 1000 MB (-200 since the first line), PC memory shared with the card 50 MB (+10)"), "{text}");
        assert!(text.contains("of 30 copies in the card's memory, CPU sides kept: 1 used lately, 2 busy, 3 with ranges"), "{text}");
    }

    #[test]
    fn levels_read_from_the_value() {
        assert_eq!(level_of(None), 0);
        assert_eq!(level_of(Some("0")), 0);
        assert_eq!(level_of(Some("")), 0);
        assert_eq!(level_of(Some("1")), 1);
        assert_eq!(level_of(Some("2")), 2);
        assert_eq!(level_of(Some("7")), 2);
        assert_eq!(level_of(Some("yes")), 1);
    }

    #[test]
    fn trim_names_its_own_variable_first() {
        // An unset variable follows the group; these names are not used by
        // anything else.
        assert!(!trim("VICTORY_RAM_TEST_NEVER_SET") || trim_on());
    }
}
