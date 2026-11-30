//! Which subresources of a title texture a write changed (`VICTORY_TEXTURES=2`).
//!
//! The write watch tells which pages of title memory were written since a
//! texture's staging buffer was last filled. A texture's memory is laid out
//! by slice (one mip chain after another) and, inside a slice, the console
//! way: the block of the smallest levels (the tail) first, then the other
//! levels from the smallest up, level 0 last. So the bytes of each
//! subresource (level and slice) are one run, and the pages written map to
//! the subresources whose run they touch. Only those are detiled and
//! uploaded; the rest of the staging buffer keeps what it holds.
//!
//! The functions here are plain arithmetic on offsets, so they are tested
//! without a device.

/// Pages are as the write watch counts them.
pub(crate) const PAGE: usize = crate::watch::PAGE;

/// Every part dirty (also the answer when a texture has more parts than a
/// mask holds, or a layout the runs are not known for).
pub(crate) const ALL: u64 = u64::MAX;

/// Most parts a mask holds.
pub(crate) const MAX_PARTS: usize = 63;

/// The byte run `[start, end)` of each part of a texture, in the order of
/// the staging buffer's parts, from the texture's first byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Runs {
    runs: Vec<(u64, u64)>,
}

/// What of a layout the runs come from.
pub(crate) struct Shape<'a> {
    /// Byte offset of each level's first block in a slice, level 0 first.
    pub(crate) offsets: &'a [u64],
    pub(crate) slice_size: u64,
    pub(crate) alignment: u64,
    /// The first level in the tail; `offsets.len()` without one.
    pub(crate) first_tail: usize,
    /// Array slices (2D arrays; anything else is passed as `plain` false).
    pub(crate) slices: u32,
    /// A plain 2D texture or array: runs are known. Else every write
    /// dirties everything.
    pub(crate) plain: bool,
    /// Total bytes.
    pub(crate) size: u64,
}

impl Runs {
    /// The runs of parts `first_level..levels` of each slice (the staging
    /// buffer's order: level fastest, then slice). Unknown layouts give one
    /// run over the whole texture for each part, so any write dirties all.
    pub(crate) fn of(shape: &Shape, first_level: u32, levels: u32) -> Runs {
        let n = levels.saturating_sub(first_level) as usize * shape.slices as usize;
        let whole = (0..n).map(|_| (0, shape.size)).collect();
        if !shape.plain || shape.offsets.is_empty() || shape.offsets.len() > 32 {
            return Runs { runs: whole };
        }
        let tail = shape.first_tail.min(shape.offsets.len());
        let mut runs = Vec::with_capacity(n);
        for slice in 0..shape.slices {
            let base = u64::from(slice) * shape.slice_size;
            for level in first_level as usize..levels as usize {
                let run = if level >= tail {
                    (0, shape.alignment.min(shape.slice_size))
                } else {
                    let end = if level == 0 { shape.slice_size } else { shape.offsets[level - 1] };
                    (shape.offsets[level], end)
                };
                if run.1 <= run.0 {
                    return Runs { runs: whole };
                }
                runs.push((base + run.0, base + run.1));
            }
        }
        Runs { runs }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.runs.len()
    }

    #[cfg(test)]
    pub(crate) fn run(&self, part: usize) -> (u64, u64) {
        self.runs[part]
    }

    /// The parts a write to `pages` (sorted, as page numbers of the process)
    /// touched, for a texture whose memory begins at `start` and is `read`
    /// bytes long. More parts than a mask holds: [`ALL`].
    pub(crate) fn dirty(&self, pages: &[usize], start: usize, read: usize) -> u64 {
        if self.runs.len() > MAX_PARTS {
            return ALL;
        }
        let mut mask = 0u64;
        for (part, &(from, to)) in self.runs.iter().enumerate() {
            let (a, b) = (start + from as usize, (start + to as usize).min(start + read));
            if b <= a {
                continue;
            }
            // Pages `[a / PAGE, (b - 1) / PAGE]`.
            let first = pages.partition_point(|&p| p < a / PAGE);
            if pages.get(first).is_some_and(|&p| p <= (b - 1) / PAGE) {
                mask |= 1 << part;
            }
        }
        mask
    }

    /// The byte ranges to read from title memory for the parts of `mask`,
    /// joined (offsets from the texture's first byte).
    pub(crate) fn ranges(&self, mask: u64) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        let mut runs: Vec<(u64, u64)> = self
            .runs
            .iter()
            .enumerate()
            .filter(|&(part, _)| wanted(mask, part))
            .map(|(_, &r)| r)
            .collect();
        runs.sort_unstable();
        for (from, to) in runs {
            match out.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => out.push((from, to)),
            }
        }
        out
    }
}

/// Whether part `i` is in `mask`.
pub(crate) fn wanted(mask: u64, i: usize) -> bool {
    mask == ALL || i < MAX_PARTS && mask & (1 << i) != 0
}

/// The pages of `written` (page, when) newer than `asked`, sorted.
pub(crate) fn newer_pages(written: &[(usize, u64)], asked: u64) -> Vec<usize> {
    let mut pages: Vec<usize> = written.iter().filter(|&&(_, w)| w > asked).map(|&(p, _)| p).collect();
    pages.sort_unstable();
    pages.dedup();
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4 levels, the console order: tail block first (levels 2 and 3), then
    /// level 1, then level 0 last. Slice of 5 pages.
    fn shape(slices: u32) -> Shape<'static> {
        static OFFSETS: [u64; 4] = [4 * PAGE as u64, PAGE as u64, 0, 0];
        Shape { offsets: &OFFSETS, slice_size: 5 * PAGE as u64, alignment: PAGE as u64, first_tail: 2, slices, plain: true, size: 0 }
    }

    #[test]
    fn runs_follow_the_console_order() {
        let s = shape(1);
        let r = Runs::of(&s, 0, 4);
        let p = PAGE as u64;
        assert_eq!(r.run(0), (4 * p, 5 * p));
        assert_eq!(r.run(1), (p, 4 * p));
        assert_eq!(r.run(2), (0, p));
        assert_eq!(r.run(3), (0, p));
    }

    #[test]
    fn a_page_in_level_zero_dirties_level_zero_only() {
        let s = shape(1);
        let r = Runs::of(&s, 0, 4);
        // The texture starts at page 100.
        assert_eq!(r.dirty(&[104], 100 * PAGE, 5 * PAGE), 0b0001);
        assert_eq!(r.dirty(&[102], 100 * PAGE, 5 * PAGE), 0b0010);
        // The tail block holds both small levels.
        assert_eq!(r.dirty(&[100], 100 * PAGE, 5 * PAGE), 0b1100);
        assert_eq!(r.dirty(&[100, 104], 100 * PAGE, 5 * PAGE), 0b1101);
        assert_eq!(r.dirty(&[99, 105], 100 * PAGE, 5 * PAGE), 0);
    }

    #[test]
    fn slices_follow_each_other() {
        let s = shape(2);
        let r = Runs::of(&s, 0, 4);
        assert_eq!(r.len(), 8);
        // Page 5 of the texture is the second slice's tail block.
        assert_eq!(r.dirty(&[105], 100 * PAGE, 10 * PAGE), 0b1100_0000);
        assert_eq!(r.dirty(&[109], 100 * PAGE, 10 * PAGE), 0b0001_0000);
    }

    #[test]
    fn levels_not_read_are_not_parts() {
        let s = shape(1);
        // Held from level 1 on: three parts.
        let r = Runs::of(&s, 1, 4);
        assert_eq!(r.len(), 3);
        assert_eq!(r.dirty(&[104], 100 * PAGE, 5 * PAGE), 0);
        assert_eq!(r.dirty(&[101], 100 * PAGE, 5 * PAGE), 0b001);
    }

    #[test]
    fn an_unknown_layout_is_dirty_whole() {
        let mut s = shape(1);
        s.plain = false;
        s.size = 5 * PAGE as u64;
        let r = Runs::of(&s, 0, 4);
        assert_eq!(r.dirty(&[104], 100 * PAGE, 5 * PAGE), 0b1111);
    }

    #[test]
    fn too_many_parts_are_all() {
        let mut s = shape(64);
        s.size = 64 * 5 * PAGE as u64;
        let r = Runs::of(&s, 0, 4);
        assert_eq!(r.dirty(&[100], 100 * PAGE, 64 * 5 * PAGE), ALL);
    }

    #[test]
    fn the_bytes_to_read_are_the_dirty_runs_joined() {
        let s = shape(1);
        let r = Runs::of(&s, 0, 4);
        let p = PAGE as u64;
        assert_eq!(r.ranges(0b0001), vec![(4 * p, 5 * p)]);
        // Both tail levels share one run.
        assert_eq!(r.ranges(0b1100), vec![(0, p)]);
        assert_eq!(r.ranges(0b0111), vec![(0, 5 * p)]);
        assert_eq!(r.ranges(ALL), vec![(0, 5 * p)]);
        assert!(r.ranges(0).is_empty());
    }

    #[test]
    fn only_pages_written_after_the_last_look_count() {
        let written = [(7, 3), (9, 5), (8, 6), (9, 6)];
        assert_eq!(newer_pages(&written, 4), vec![8, 9]);
        assert!(newer_pages(&written, 6).is_empty());
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;

    #[test]
    fn a_mask_names_parts_and_all_names_every_one() {
        assert!(wanted(0b101, 0));
        assert!(!wanted(0b101, 1));
        assert!(wanted(0b101, 2));
        assert!(wanted(ALL, 70));
        assert!(!wanted(0, 0));
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

    /// The run of each part is all of the memory its detiling reads: with
    /// every other byte of the texture poisoned, each part detiles as it
    /// does from the whole memory.
    #[test]
    fn a_real_layouts_parts_read_only_inside_their_runs() {
        for (width, height, mips, slices, swizzle) in [
            (512u32, 256u32, 10u32, 1u32, Swizzle::SW_64KB_S),
            (256, 256, 9, 3, Swizzle::SW_64KB_S),
            (300, 100, 7, 2, Swizzle::SW_4KB_S),
        ] {
            let layout = Layout::new(&Desc {
                dimension: Dimension::Tex2d,
                width,
                height,
                depth: slices,
                mips,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle,
            })
            .expect("a layout");
            let offsets: Vec<u64> = layout.mips.iter().map(|m| m.offset).collect();
            let shape = Shape {
                offsets: &offsets,
                slice_size: layout.slice_size,
                alignment: layout.alignment,
                first_tail: layout.first_tail_mip as usize,
                slices: layout.slices,
                plain: true,
                size: layout.size,
            };
            let runs = Runs::of(&shape, 0, mips);
            assert_eq!(runs.len(), (mips * slices) as usize);
            let size = layout.size as usize;
            let tiled: Vec<u8> = (0..size).map(|i| (i * 31 + i / 97) as u8).collect();
            for part in 0..runs.len() {
                let (mip, slice) = (part as u32 % mips, part as u32 / mips);
                let m = &layout.mips[mip as usize];
                let pitch = (m.width as usize * 4).next_multiple_of(256);
                let bytes = pitch * m.height as usize;
                let mut whole = vec![0u8; bytes];
                layout.detile(&tiled, mip, slice, &mut whole, pitch, bytes).expect("detiled");
                let (from, to) = runs.run(part);
                let mut poisoned = vec![0xA5u8; size];
                poisoned[from as usize..to as usize].copy_from_slice(&tiled[from as usize..to as usize]);
                let mut again = vec![0u8; bytes];
                layout.detile(&poisoned, mip, slice, &mut again, pitch, bytes).expect("detiled");
                assert_eq!(whole, again, "{width}x{height} mip {mip} slice {slice} reads outside its run {from}..{to}");
            }
        }
    }
}
