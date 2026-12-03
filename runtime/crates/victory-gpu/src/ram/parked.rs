//! `VICTORY_RAM=2`: pages of the title's physical-page sections that no
//! view of the title's shows any more (parked) leave the working set.
//!
//! The HLE keeps one view of ours of each section (`Section::window`: the
//! DirectStorage destination, the reads of views kept in the books alone).
//! Every page it ever touched stayed in memory through it, shown by the
//! title or not. With `VICTORY_RAM=2` the HLE notes the pages that stop
//! being shown, and its pass (called from the memory thread every few
//! seconds, [`pass`]) takes those still unshown after ten seconds out of
//! the working set through our view; a page the title shows again counts as
//! come back (what letting it go cost: a soft fault, or a read from the page
//! file if the system reused the memory).
//!
//! What this replaced (run 747): views of 8 MiB stretches mapped on demand,
//! 21,146 maps that took 933 s in all (44 ms each, under the process's
//! address-space lock while the title maps ~1,000 views a second), the
//! arrival in the world stuttering for minutes; and the views in the books
//! alone hold their pages anyway (they are live title memory).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// What the HLE tells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// Pages noted parked.
    Noted = 0,
    /// Pages taken out of the working set.
    LetGo,
    /// Pages let go that a view of the title's showed again.
    CameBack,
    /// A pass, its microseconds.
    PassUs,
}

/// Counts by [`Event`]; for `PassUs`: [3] passes, [4] microseconds.
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Notes `n` of `event` (microseconds for [`Event::PassUs`]).
pub fn event(event: Event, n: u64) {
    if event == Event::PassUs {
        COUNTS[3].fetch_add(1, Ordering::Relaxed);
        COUNTS[4].fetch_add(n, Ordering::Relaxed);
    } else {
        COUNTS[event as usize].fetch_add(n, Ordering::Relaxed);
    }
}

pub(crate) fn counts() -> [u64; 5] {
    COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed))
}

static PASS: OnceLock<fn()> = OnceLock::new();

/// The HLE's pass over its parked pages.
pub fn register(pass: fn()) {
    let _ = PASS.set(pass);
}

/// Runs the HLE's pass, if it gave one.
pub(crate) fn pass() {
    if let Some(pass) = PASS.get() {
        pass();
    }
}

/// For the census line (pure, tested); 64 KiB pages.
pub(crate) fn say(c: [u64; 5]) -> String {
    let mb = |pages: u64| pages * 64 / 1024;
    format!(
        "{} MB parked, {} MB let go in {} passes of {:.1} ms in all, {} MB came back",
        mb(c[0]),
        mb(c[1]),
        c[3],
        c[4] as f64 / 1000.0,
        mb(c[2])
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_books_read_out() {
        assert_eq!(say([32, 16, 8, 3, 2500]), "2 MB parked, 1 MB let go in 3 passes of 2.5 ms in all, 0 MB came back");
    }
}
