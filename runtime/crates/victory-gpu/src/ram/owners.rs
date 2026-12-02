//! Who owns which address range, for the census ([`super::census`]).
//!
//! The census walks the address space and puts every region in exactly one
//! owner. Most owners follow from what the system says of a region (its
//! type, protection, address, the file behind it); the rest are told here
//! by the parts of the runtime that allocate them: CPU sides of copies, our
//! own views of the title's physical-page sections at host addresses (one
//! per section: `Section::window` in the HLE's memory module). The title's
//! views at console addresses and our "beside" views of whole sections come
//! from `crate::inplace`'s books.
//!
//! A view noted with its section and the offset it starts at lets the
//! census count a physical page that several views show once.
//!
//! Noting costs one lock and one map insert, and is done only while the
//! census is on (`VICTORY_RAM_CENSUS`): never on a per-frame path.

use std::collections::BTreeMap;
use std::sync::Mutex;

/// The owners, in the census line's order.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
pub(crate) enum Owner {
    /// Private memory at console addresses (the title's allocations).
    TitleMemory = 0,
    /// Views of the title's physical-page sections at console addresses
    /// (aliases included).
    TitleViews,
    /// Our own views of the title's sections at host addresses.
    RuntimeViews,
    /// The process heaps (Rust allocations under the heap's large-block
    /// threshold).
    Heap,
    /// CPU sides of copies of title memory (`crate::shadow`).
    CpuSides,
    /// Our pools: the staging blocks of textures (`crate::pool`, upload
    /// memory the driver maps for us; unnoted upload memory is
    /// [`Owner::Driver`]'s), and the large buffers of the snapshot pool
    /// (`crate::shadow`, allocations the heap made for them).
    Pools,
    /// Mapped files that are shader or pipeline caches (ours, the driver's).
    ShaderCaches,
    /// Other mapped files, by file.
    Files,
    /// Write-combined private memory: the driver's user-mode graphics
    /// allocations (upload heaps, buffers the card reads from the PC's
    /// memory, staging blocks).
    Driver,
    /// Sections mapped at host addresses with no file and not ours.
    Sections,
    /// Thread stacks.
    Stacks,
    /// Program images.
    Images,
    /// Other private memory: heap blocks large enough to be allocations of
    /// their own, and allocations nobody noted.
    Other,
}

pub(crate) const OWNERS: usize = 13;

impl Owner {
    pub(crate) const ALL: [Owner; OWNERS] = [
        Owner::TitleMemory,
        Owner::TitleViews,
        Owner::RuntimeViews,
        Owner::Heap,
        Owner::CpuSides,
        Owner::Pools,
        Owner::ShaderCaches,
        Owner::Files,
        Owner::Driver,
        Owner::Sections,
        Owner::Stacks,
        Owner::Images,
        Owner::Other,
    ];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Owner::TitleMemory => "title memory",
            Owner::TitleViews => "title views and aliases",
            Owner::RuntimeViews => "runtime views of title sections",
            Owner::Heap => "runtime heaps",
            Owner::CpuSides => "CPU sides of copies",
            Owner::Pools => "runtime pools (staging, snapshots)",
            Owner::ShaderCaches => "shader caches",
            Owner::Files => "file mappings",
            Owner::Driver => "driver graphics (write-combined)",
            Owner::Sections => "other sections",
            Owner::Stacks => "stacks",
            Owner::Images => "images",
            Owner::Other => "other private",
        }
    }
}

/// A noted range: its bytes, owner, and for a view of a section, the
/// section (its handle; 0: none) and the byte offset the view starts at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Known {
    pub(crate) len: usize,
    pub(crate) owner: Owner,
    pub(crate) section: usize,
    pub(crate) offset: u64,
}

static KNOWN: Mutex<BTreeMap<usize, Known>> = Mutex::new(BTreeMap::new());

fn known() -> std::sync::MutexGuard<'static, BTreeMap<usize, Known>> {
    KNOWN.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether anything is noted (the census is on).
fn noting() -> bool {
    super::census_on()
}

/// `[at, at + len)` belongs to `owner`.
pub(crate) fn note(at: usize, len: usize, owner: Owner) {
    if noting() && at != 0 {
        known().insert(at, Known { len, owner, section: 0, offset: 0 });
    }
}

/// `[at, at + len)` is a view of `section` from `offset` on, of `owner`.
pub(crate) fn note_view(at: usize, len: usize, owner: Owner, section: usize, offset: u64) {
    if noting() && at != 0 {
        known().insert(at, Known { len, owner, section, offset });
    }
}

/// The range noted at `at` is gone.
pub(crate) fn forget(at: usize) {
    if noting() {
        known().remove(&at);
    }
}

/// What is noted now, in address order (a copy: the walk holds no lock).
pub(crate) fn snapshot() -> Vec<(usize, Known)> {
    known().iter().map(|(&at, &k)| (at, k)).collect()
}

/// The noted ranges of `owner`.
pub(crate) fn of(owner: Owner) -> Vec<(usize, usize)> {
    known().iter().filter(|(_, k)| k.owner == owner).map(|(&at, k)| (at, k.len)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owners_are_listed_in_order() {
        for (i, o) in Owner::ALL.iter().enumerate() {
            assert_eq!(*o as usize, i);
        }
    }

    #[test]
    fn noted_ranges_come_and_go() {
        if !noting() {
            return;
        }
        // An address no allocation has: only this test uses it.
        let at = 0x7ead_0000_0000;
        note_view(at, 1 << 20, Owner::RuntimeViews, 77, 4096);
        assert!(snapshot().iter().any(|&(a, k)| a == at && k.section == 77 && k.offset == 4096));
        forget(at);
        assert!(!snapshot().iter().any(|&(a, _)| a == at));
    }
}
