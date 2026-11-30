//! The title's descriptor record stores, patched at load to tell the runtime
//! which slots they wrote (`VICTORY_PORT_DESCRIPTORS=1`, read in
//! `victory-gpu`'s `port_descriptors`; off by default).
//!
//! Adapted from the public GPL-3.0 project mandy (its `descriptor_sites.rs`)
//! (GPL-3.0, same licence as this project), which credits
//! Belobug/VIctory-Belobug-AMD d3cf70dc `crates/victory-loader/src/descriptor_sites.rs`
//! (GPL-3.0). The runtime's half is `victory_gpu::port_descriptors`.
//!
//! The title's frame allocator hands out the draws' and dispatches'
//! descriptor tables from the memory of its placed shader-visible view heap,
//! and fills them one 32-byte record at a time in two functions, with six
//! stores in all. Each store becomes a jump to code of ours that computes the
//! address as the store did, stores the same record, then, if that address
//! lies in the heap `victory-gpu` names in [`MARKS_LEN`] bytes of cells, sets
//! the slot's byte in a map of slots and its 4 KiB chunk's byte in a map of
//! chunks, and jumps back. The store is rebuilt from the two address registers
//! and a plain `vmovups` of the same source register; the flags the stub
//! clobbers are set by the `movzx` and `cmp` that follow every site before any
//! use. All registers the site uses are put back.
//!
//! A site's window of original bytes is checked by length and BLAKE3 hash
//! before anything is written, the same way `frame_rate` checks its sites:
//! no bytes of the title are kept here. If any window fails, nothing at all
//! is patched and the resource is off, with a line in the log.

/// The cells the stubs read, `#[repr(C)]` in `victory-gpu`: the heap's first
/// byte, its length in bytes (0: none, nothing is marked), the map of slots
/// (a byte each), the map of chunks (a byte for 128 slots).
pub const MARKS_LEN: usize = 32;

/// A store of the title's to hook: where it is and how long it is, the window
/// whose bytes are checked before writing, the two registers whose sum is
/// the stored address (as numbered by the encoding), and the BLAKE3 hash of
/// that window in hex.
#[derive(Debug, Clone, Copy)]
pub struct Site {
    pub at: usize,
    pub len: usize,
    pub check: usize,
    pub check_len: usize,
    pub hash: &'static str,
    pub base: u8,
    pub index: u8,
}

/// The six record stores of the table fillers (image offsets).
pub const SITES: [Site; 6] = [
    Site { at: 0x4d9f059, len: 5, check: 0x4d9f04f, check_len: 21, hash: "41d6f591bbddaa240c363597217bb308c4a78c11702cb1feae67ab75522b0022", base: 1, index: 6 },
    Site { at: 0x4d9f117, len: 5, check: 0x4d9f10d, check_len: 22, hash: "44979624e469c401e59142bfe004705bdb758b7de1b1b35e8827b118bdb3ea28", base: 1, index: 6 },
    Site { at: 0x4d9f1a8, len: 6, check: 0x4d9f19c, check_len: 26, hash: "30f1290e6342125d1e77a5123bf44d7a9e41eb4570753424b837ae9b29ffeb40", base: 9, index: 6 },
    Site { at: 0x4eec968, len: 6, check: 0x4eec95d, check_len: 23, hash: "4c0037f090c87348366d5da32062983376c379110554def803612a47731739f5", base: 9, index: 8 },
    Site { at: 0x4eeca12, len: 6, check: 0x4eeca08, check_len: 22, hash: "4eda30400962fedabccdca122aa54ecd2588729c040a159d273d1c4203eafdd6", base: 7, index: 8 },
    Site { at: 0x4eeca8d, len: 6, check: 0x4eeca82, check_len: 24, hash: "b1f5b86c9b4bfecce05d12878074a1e5b2d0c7b303f3dd08d957353fe08f3a04", base: 10, index: 8 },
];

/// `lea rax, [base+index]` for a store's address (scale 1, no displacement),
/// `None` for a register numbering that cannot be encoded here.
fn address(base: u8, index: u8) -> Option<[u8; 4]> {
    if base > 15 || index > 15 || base & 7 == 4 || index & 7 == 4 {
        return None;
    }
    let rex = 0x48 | u8::from(base & 8 != 0) | u8::from(index & 8 != 0) << 1;
    let sib = (base & 7) | (index & 7) << 3;
    Some([rex, 0x8d, 0x04, sib])
}

/// The code at `to` for the store `site` at `at`: the same record, the marks,
/// back to `at + site.len`.
fn stub(site: &Site, at: usize, to: usize, marks: usize) -> Option<Vec<u8>> {
    let lea = address(site.base, site.index)?;
    let mut out = Vec::with_capacity(64);
    out.push(0x50); // push rax
    out.extend(lea); // lea rax, [base+index]
    out.extend([0xc5, 0xfc, 0x11, 0x00]); // vmovups [rax], ymm0
    out.extend([0x52, 0x51]); // push rdx ; push rcx
    out.extend([0x48, 0xba]); // mov rdx, marks
    out.extend((marks as u64).to_le_bytes());
    out.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]
    out.extend([0x48, 0x3b, 0x42, 0x08]); // cmp rax, [rdx+8]
    out.extend([0x73, 0x18]); // jae past the marks
    out.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5: the slot
    out.extend([0x48, 0x8b, 0x4a, 0x10]); // mov rcx, [rdx+16]
    out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
    out.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7: the chunk
    out.extend([0x48, 0x8b, 0x4a, 0x18]); // mov rcx, [rdx+24]
    out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
    out.extend([0x59, 0x5a, 0x58]); // pop rcx ; pop rdx ; pop rax
    out.extend(crate::console_insn::jump(to + out.len(), at + site.len)?);
    Some(out)
}

/// What became of a site's window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Hooked {
    Done,
    /// Its bytes are not the ones expected: nothing is patched.
    Differs,
    /// Outside the image, no room for code near it, or Windows refused.
    Failed(&'static str),
}

/// The window of original bytes at a site, without writing anything.
fn check(base: usize, size: usize, site: &Site) -> Hooked {
    if site.len < 5
        || site.at.checked_add(site.len).is_none_or(|end| end > size)
        || site.check.checked_add(site.check_len).is_none_or(|end| end > size)
        || site.check > site.at
        || site.at + site.len > site.check + site.check_len
    {
        return Hooked::Failed("outside the image");
    }
    // SAFETY: inside the mapped image (checked above).
    let there = unsafe { std::slice::from_raw_parts((base + site.check) as *const u8, site.check_len) };
    if blake3::hash(there).to_hex().as_str() != site.hash {
        return Hooked::Differs;
    }
    if address(site.base, site.index).is_none() {
        return Hooked::Failed("not a store of the expected form");
    }
    Hooked::Done
}

/// Hooks `sites` in the image of `size` bytes at `base`; the stubs read the
/// cells at `marks` ([`MARKS_LEN`] bytes). Every window is checked first: if
/// one differs or is unusable, no byte of the image is written and 0 is
/// returned. On success the number of stores patched is returned (also said
/// in the log).
///
/// # Safety
/// The image stays mapped and no thread runs its code yet; `marks` stays
/// valid for as long as the image runs.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize, marks: usize, sites: &[Site]) -> usize {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    // Look at all the windows before changing any of them.
    let mut checked = Vec::with_capacity(sites.len());
    for site in sites {
        let done = check(base, size, site);
        match done {
            Hooked::Done => {}
            Hooked::Differs => tracing::warn!(
                site = format_args!("{:#x}", site.at),
                "renderer port 2 (VICTORY_PORT_DESCRIPTORS): not patched, the title's bytes there are not the ones expected (another build?)"
            ),
            Hooked::Failed(why) => tracing::warn!(site = format_args!("{:#x}", site.at), why, "renderer port 2 (VICTORY_PORT_DESCRIPTORS): not patched"),
        }
        checked.push(done);
    }
    if checked.iter().any(|done| *done != Hooked::Done) {
        tracing::warn!("renderer port 2 (VICTORY_PORT_DESCRIPTORS): disabled, no record store of the title's was patched");
        return 0;
    }

    // Make all the code first: one failure here leaves the image untouched.
    let mut room: Option<(usize, usize)> = None;
    let mut bodies: Vec<(usize, usize, usize, Vec<u8>, [u8; 5])> = Vec::with_capacity(sites.len());
    for site in sites {
        let at = base + site.at;
        if room.is_none() {
            room = crate::console_insn::near(at).map(|place| (place, 0));
        }
        let Some((place, used)) = room.as_mut() else {
            tracing::warn!("renderer port 2 (VICTORY_PORT_DESCRIPTORS): disabled, no room for code near the title's");
            return 0;
        };
        let to = *place + *used;
        let (Some(body), Some(jump)) = (stub(site, at, to, marks), crate::console_insn::jump(at, to)) else {
            tracing::warn!(site = format_args!("{:#x}", site.at), "renderer port 2 (VICTORY_PORT_DESCRIPTORS): disabled, a store is not of the expected form or out of reach");
            return 0;
        };
        if *used + body.len() > crate::console_insn::STUBS_LEN {
            tracing::warn!("renderer port 2 (VICTORY_PORT_DESCRIPTORS): disabled, no room for code near the title's");
            return 0;
        }
        *used += body.len().next_multiple_of(16);
        bodies.push((at, site.len, to, body, jump));
    }

    // Make every page writable before writing any of them, so a refusal
    // leaves either all the stores patched or none of them.
    let mut protected: Vec<(usize, usize, u32)> = Vec::with_capacity(bodies.len());
    for &(at, len, _, _, _) in &bodies {
        let mut old = 0;
        // SAFETY: inside the image; nothing runs these bytes yet.
        if unsafe { VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            let mut ignored = 0;
            for &(at, len, old) in &protected {
                // SAFETY: the pages made writable just above.
                unsafe { VirtualProtect(at as *const _, len, old, &mut ignored) };
            }
            tracing::warn!("renderer port 2 (VICTORY_PORT_DESCRIPTORS): disabled, Windows would not make the title's code writable");
            return 0;
        }
        protected.push((at, len, old));
    }
    for (at, len, to, body, jump) in &bodies {
        // SAFETY: our own code memory; then the title's store, made writable
        // above and not running yet.
        unsafe {
            std::ptr::copy_nonoverlapping(body.as_ptr(), *to as *mut u8, body.len());
            std::ptr::write_bytes(*at as *mut u8, 0x90, *len);
            std::ptr::copy_nonoverlapping(jump.as_ptr(), *at as *mut u8, jump.len());
        }
    }
    for &(at, len, _, _, _) in &bodies {
        // SAFETY: the image's bytes just written.
        unsafe { FlushInstructionCache(GetCurrentProcess(), at as *const _, len) };
    }
    let mut ignored = 0;
    for (at, len, old) in protected {
        // SAFETY: the pages made writable above.
        unsafe { VirtualProtect(at as *const _, len, old, &mut ignored) };
    }
    for site in sites {
        tracing::info!(site = format_args!("{:#x}", site.at), "renderer port 2: the title's record store patched to tell the layer its slot (VICTORY_PORT_DESCRIPTORS)");
    }
    sites.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sites_are_hashes_of_checked_windows() {
        for site in &SITES {
            assert!(site.hash.len() == 64 && site.hash.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(site.len >= 5 && site.check <= site.at && site.at + site.len <= site.check + site.check_len);
            assert!(address(site.base, site.index).is_some());
        }
        assert!(address(4, 6).is_none(), "the stack pointer is not an index here");
    }

    /// A store in code of a test's, patched and run: the same record is
    /// stored, the registers and flags the window leaves are the same, and
    /// its slot is marked only when the table lies in the heap.
    #[test]
    fn a_patched_store_stores_and_marks() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        #[repr(C)]
        struct Marks {
            start: u64,
            len: u64,
            slots: *mut u8,
            chunks: *mut u8,
        }
        // mov rsi, rdx (the table) ; vmovups ymm0, [r8] (the record) ;
        // the five bytes patched ; vzeroupper ; ret
        let code: [u8; 17] = [
            0x48, 0x89, 0xd6, 0xc4, 0xc1, 0x7c, 0x10, 0x00, 0x90, 0x90, 0x90, 0x90, 0x90, 0xc5, 0xf8, 0x77, 0xc3,
        ];
        type F = unsafe extern "system" fn(u64, *mut u8, *const u8);
        // SAFETY: fresh memory for code and for the heap, one copy patched
        // before it runs.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(place, 0);
            std::ptr::copy_nonoverlapping(code.as_ptr(), place as *mut u8, code.len());
            let heap = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as *mut u8;
            assert!(!heap.is_null());
            let hash = blake3::hash(&[0x90u8; 5]).to_hex().to_string().into_boxed_str();
            let site = Site { at: 8, len: 5, check: 8, check_len: 5, hash: Box::leak(hash), base: 1, index: 6 };
            let mut slots = vec![0u8; 0x8000 / 32];
            let mut chunks = vec![0u8; 0x8000 / 32 / 128];
            let marks = Box::new(Marks {
                start: heap as u64 + 0x2000,
                len: 0x8000,
                slots: slots.as_mut_ptr(),
                chunks: chunks.as_mut_ptr(),
            });
            assert_eq!(apply(place, 0x10000, &raw const *marks as usize, &[site]), 1);
            assert_eq!(std::ptr::read((place + 8) as *const u8), 0xe9);
            let run: F = std::mem::transmute(place);
            let record: [u8; 32] = std::array::from_fn(|k| k as u8 ^ 0x5a);
            let table = heap.add(0x2000 + 0x40 * 32);
            run(0, table, record.as_ptr());
            assert_eq!(std::slice::from_raw_parts(table, 32), &record);
            assert_eq!(slots[0x40], 1);
            assert_eq!(chunks[0x40 / 128], 1);
            // Outside the heap: stored as before, nothing marked.
            slots.fill(0);
            chunks.fill(0);
            let outside = heap.add(0x1000);
            run(0, outside, record.as_ptr());
            assert_eq!(std::slice::from_raw_parts(outside, 32), &record);
            assert!(slots.iter().chain(&chunks).all(|&byte| byte == 0));
        }
    }

    /// One window that differs is enough to leave every store as it was.
    #[test]
    fn no_store_is_written_if_any_window_differs() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc};
        // SAFETY: fresh memory for code, never run.
        unsafe {
            let place = VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(place, 0);
            let nops = [0x90u8; 10];
            std::ptr::copy_nonoverlapping(nops.as_ptr(), place as *mut u8, nops.len());
            let hash = blake3::hash(&nops[..5]).to_hex().to_string().into_boxed_str();
            let good = Site { at: 0, len: 5, check: 0, check_len: 5, hash: Box::leak(hash), base: 1, index: 6 };
            let bad = Site { at: 5, len: 5, check: 5, check_len: 5, hash: "0000000000000000000000000000000000000000000000000000000000000000", base: 1, index: 6 };
            assert_eq!(apply(place, 0x10000, 0, &[good, bad]), 0);
            assert_eq!(std::slice::from_raw_parts(place as *const u8, nops.len()), &nops);
        }
    }
}
