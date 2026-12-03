//! `VICTORY_FRAME_TIMES=<file>`: one text line per presented frame so that
//! percentiles over a whole run are real and not the medians of the
//! per-second lines. Columns: `frame_ms prep_ms card_ms` (the interval since
//! the previous present; the time the submitting thread spent preparing
//! submissions during it; the time it waited for the card). A `#` line names
//! the columns. The file is written through a buffer and flushed once a
//! second by the frame-rate line, never per frame. Off (no cost beyond one
//! `Option` test per frame) unless the variable names a file.

use std::io::{BufWriter, Write};

pub(crate) struct FrameTimes<W: Write = std::fs::File> {
    out: BufWriter<W>,
    /// The submission totals (microseconds) as of the previous frame.
    seen: [u64; 2],
}

impl FrameTimes {
    /// Opens the file the switch names, if it is set.
    pub(crate) fn from_env() -> Option<Self> {
        let path = std::env::var_os("VICTORY_FRAME_TIMES").filter(|p| !p.is_empty())?;
        match std::fs::File::create(&path) {
            Ok(file) => {
                tracing::info!(file = %std::path::Path::new(&path).display(), "one line per presented frame: frame, preparing and card-wait ms (VICTORY_FRAME_TIMES)");
                Some(Self::new(file))
            }
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_FRAME_TIMES: the file cannot be made");
                None
            }
        }
    }
}

impl<W: Write> FrameTimes<W> {
    pub(crate) fn new(out: W) -> Self {
        let mut out = BufWriter::with_capacity(1 << 16, out);
        let _ = writeln!(out, "# frame_ms prep_ms card_ms");
        Self { out, seen: [0, 0] }
    }

    /// A presented frame: `interval_ms` since the previous one, and the
    /// running totals `[preparing, waiting for the card]` in microseconds.
    pub(crate) fn frame(&mut self, interval_ms: f32, totals: [u64; 2]) {
        let [prep, card] = [0, 1].map(|i| totals[i].saturating_sub(self.seen[i]) as f32 / 1000.0);
        self.seen = totals;
        let _ = writeln!(self.out, "{interval_ms:.2} {prep:.2} {card:.2}");
    }

    /// At the frame-rate line, which also zeroes the totals: flushes the
    /// buffer and starts the next differences from zero.
    pub(crate) fn line(&mut self) {
        let _ = self.out.flush();
        self.seen = [0, 0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_differences_of_the_totals_and_flush_only_on_the_line() {
        let mut sink = Vec::new();
        {
            let mut t = FrameTimes::new(&mut sink);
            t.frame(100.0, [60_000, 20_000]);
            t.frame(120.5, [130_000, 45_000]);
            t.line();
            // The totals were zeroed by the line; the next frame counts from 0.
            t.frame(99.0, [50_000, 10_000]);
            t.line();
        }
        let text = String::from_utf8(sink).unwrap();
        assert_eq!(text, "# frame_ms prep_ms card_ms\n100.00 60.00 20.00\n120.50 70.00 25.00\n99.00 50.00 10.00\n");
    }

    #[test]
    fn nothing_reaches_the_file_before_a_flush() {
        let mut sink = Vec::new();
        let mut t = FrameTimes::new(&mut sink);
        t.frame(10.0, [1000, 0]);
        assert!(t.out.get_ref().is_empty());
    }
}
