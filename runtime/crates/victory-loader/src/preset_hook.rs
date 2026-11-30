//! The title's settings-preset lookup, hooked in memory
//! (`VICTORY_PRESET_HOOK=1`, off by default; nothing of the title's files is
//! touched, and with the switch off no byte of the image changes).
//!
//! The function takes the settings manager in `rcx`, a preset's name hash in
//! `edx` and the caller's settings block in `r8` (a field every 0x10 bytes
//! with a descriptor pointer beside it); it finds the preset in the manager's
//! hash map and, if found (`al` != 0), fills the block, which the caller then
//! commits to the manager. It runs at start-up (the preset of the platform is
//! looked up there), unlike the function that applies a preset on a change of
//! settings, which does not run before the world. A jump at its entry goes to
//! code of ours that
//!
//! 1. stores the manager, the hash, the block and the caller's return address
//!    in [`Cells`], then puts the address of our epilogue in the return slot
//!    (`r10`/`r11` are scratch at a function's entry);
//! 2. runs the instructions the jump overwrote (relocated, see
//!    [`relocate`]) and jumps to the rest of the function;
//! 3. when the function returns it comes to our epilogue, which saves the
//!    volatile registers, calls [`after_apply`] with the manager, the block
//!    and the answer, puts them back and jumps to the real return address.
//!
//! The return slot is a single cell: the lookup is assumed not to run on two
//! threads at once (it is a leaf, called a few times at start-up).
//!
//! Switches (all read once, at load):
//! - `VICTORY_PRESET_HOOK=1`: the hook, and one log line per lookup (the first 16); with `VICTORY_PRESET_DUMP` the caller's block of the first 4 lookups that found a preset is also written to `<file>.lookup<n>`, as the lookup filled it.
//! - `VICTORY_PRESET_DUMP=<file>`: after the hook fired and
//!   `VICTORY_PRESET_DUMP_SECS` seconds (default 60) the manager's block
//!   (`mgr+0x848`) is written to the file, one field per line: `offset value64 descriptor64` in hex, the
//!   offset relative to the block.
//! - `VICTORY_PRESET_SET=<offset>=<u32>,...`: after every lookup that finds a
//!   preset those 32-bit values are written into the caller's block, before it
//!   is committed (offsets relative to the block,
//!   multiples of 4, decimal or `0x` hex). Reversible: unset the switch.
//!
//! - `VICTORY_PRESET_HASH=<hash>`: the lookup the start-up makes (only the
//!   call whose return address is [`INIT_CALLER_RET`]; not the apply's nor the
//!   settings screen's) asks for this preset hash instead of its own.
//! - `VICTORY_PRESET_DUMP_ALL=<folder>`: at the first lookup that finds a
//!   preset, the lookup is run again, unhooked, on the same manager for every
//!   hash of the title's table ([`table_hashes`]), into a temporary block that
//!   is dropped, and `<folder>/<hash>.txt` is written for each. Nothing is
//!   applied.
//!
//! A line of a dump: the offset in the block, then its two 8-byte words. A
//! word that points into the image is shown as `img+0x<offset>` (the field's
//! descriptor, the table of functions of the field's type, the same for
//! every field of that type); any other as `<low32> <high32>` in hex.
//!
//! The window of original bytes is checked by length and BLAKE3 hash before
//! anything is written; if it differs nothing is patched.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The lookup (image offset), and the window checked at its entry.
pub const FUNCTION: usize = 0x1d704f0;
pub const WINDOW_LEN: usize = 12;
pub const WINDOW_HASH: &str = "fd54308433a166acbbc12ac1fca511bbcc43bd11290ebe357083d83d70fe5627";
/// Bytes the entry jump overwrites (whole instructions of the window).
pub const OVERWRITE: usize = 5;
/// The settings block inside the manager.
pub const BLOCK_AT: usize = 0x848;
pub const BLOCK_LEN: usize = 0x6f8;

/// What the entry code stores, read by the rest.
#[repr(C)]
pub struct Cells {
    pub manager: AtomicU64,
    pub hash: AtomicU64,
    pub ret: AtomicU64,
    /// The caller's output block (`r8`) of the lookup.
    pub block: AtomicU64,
}

pub static CELLS: Cells = Cells { manager: AtomicU64::new(0), hash: AtomicU64::new(0), ret: AtomicU64::new(0), block: AtomicU64::new(0) };

/// The values of `VICTORY_PRESET_SET`: `(offset in the block, value)`.
pub fn parse_set(text: &str) -> Result<Vec<(usize, u32)>, String> {
    fn number(s: &str) -> Option<u64> {
        let s = s.trim();
        match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            Some(hex) => u64::from_str_radix(hex, 16).ok(),
            None => s.parse().ok(),
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::new();
    for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (at, value) = part.split_once('=').ok_or_else(|| format!("`{part}`: expected <offset>=<value>"))?;
        let at = number(at).and_then(|a| usize::try_from(a).ok()).ok_or_else(|| format!("`{part}`: bad offset"))?;
        let value = number(value).and_then(|v| u32::try_from(v).ok()).ok_or_else(|| format!("`{part}`: bad 32-bit value"))?;
        if at % 4 != 0 || at + 4 > BLOCK_LEN {
            return Err(format!("`{part}`: offset must be a multiple of 4 below {BLOCK_LEN:#x}"));
        }
        out.retain(|(o, _)| *o != at);
        out.push((at, value));
    }
    Ok(out)
}

/// `VICTORY_PRESET_HASH`: a 32-bit number, decimal or `0x` hex.
pub fn parse_hash(text: &str) -> Option<u32> {
    let t = text.trim();
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => t.parse().ok(),
    }
}

/// The overwritten instructions as code for another address, for a window of
/// `push` forms (`50+r`, `41 50+r`) only, which are position independent
/// (no rip-relative operand), so they are copied. `None` for any other byte,
/// or a window that cuts an instruction in two.
pub fn relocate(window: &[u8]) -> Option<Vec<u8>> {
    let mut at = 0;
    while at < window.len() {
        at += match window[at] {
            0x50..=0x57 => 1,
            0x41 if window.get(at + 1).is_some_and(|b| (0x50..=0x57).contains(b)) => 2,
            _ => return None,
        };
    }
    (at == window.len()).then(|| window.to_vec())
}

/// The code at `to` for the function at `at`: entry (stores, relocated bytes,
/// jump to `at + OVERWRITE`), then the epilogue; `after` is the address of
/// [`after_apply`].
///
/// `swap` is `(return address, hash)`: when the caller's return address is that
/// one, `edx` is replaced by the hash before the lookup runs (and what is
/// stored in the cells is the replaced one). Also made, after the epilogue, is
/// an entry that runs the lookup unhooked; its offset is returned with the code.
pub fn stub(window: &[u8], at: usize, to: usize, cells: usize, after: usize, swap: Option<(usize, u32)>) -> Option<(Vec<u8>, usize)> {
    let moved = relocate(window.get(..OVERWRITE)?)?;
    let mut o: Vec<u8> = Vec::with_capacity(160);
    o.extend([0x49, 0xbb]); // mov r11, cells
    o.extend((cells as u64).to_le_bytes());
    o.extend([0x49, 0x89, 0x0b]); // mov [r11], rcx
    o.extend([0x4c, 0x8b, 0x14, 0x24]); // mov r10, [rsp]
    if let Some((ret, hash)) = swap {
        o.extend([0x49, 0xb9]); // mov r9, ret (r9 is scratch for the lookup)
        o.extend((ret as u64).to_le_bytes());
        o.extend([0x4d, 0x39, 0xca]); // cmp r10, r9
        o.extend([0x75, 0x05]); // jne past the next instruction
        o.push(0xba); // mov edx, hash
        o.extend(hash.to_le_bytes());
    }
    o.extend([0x49, 0x89, 0x53, 0x08]); // mov [r11+8], rdx
    o.extend([0x4d, 0x89, 0x53, 0x10]); // mov [r11+16], r10
    o.extend([0x4d, 0x89, 0x43, 0x18]); // mov [r11+24], r8
    o.extend([0x49, 0xba]); // mov r10, epilogue (filled below)
    let at_epilogue = o.len();
    o.extend([0; 8]);
    o.extend([0x4c, 0x89, 0x14, 0x24]); // mov [rsp], r10
    o.extend(&moved);
    o.extend(crate::console_insn::jump(to + o.len(), at + OVERWRITE)?);
    let epilogue = to + o.len();
    o[at_epilogue..at_epilogue + 8].copy_from_slice(&(epilogue as u64).to_le_bytes());
    o.extend([0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51]); // push rax, rcx, rdx, r8, r9
    o.extend([0x48, 0x83, 0xec, 0x38]); // sub rsp, 0x38 (shadow space, xmm0, alignment)
    o.extend([0x0f, 0x11, 0x44, 0x24, 0x20]); // movups [rsp+0x20], xmm0
    o.extend([0x49, 0xbb]); // mov r11, cells
    o.extend((cells as u64).to_le_bytes());
    o.extend([0x49, 0x8b, 0x0b]); // mov rcx, [r11]
    o.extend([0x49, 0x8b, 0x53, 0x18]); // mov rdx, [r11+24]
    o.extend([0x44, 0x0f, 0xb6, 0xc0]); // movzx r8d, al: the lookup's answer
    o.extend([0x48, 0xb8]); // mov rax, after
    o.extend((after as u64).to_le_bytes());
    o.extend([0xff, 0xd0]); // call rax
    o.extend([0x0f, 0x10, 0x44, 0x24, 0x20]); // movups xmm0, [rsp+0x20]
    o.extend([0x48, 0x83, 0xc4, 0x38]); // add rsp, 0x38
    o.extend([0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58]); // pop r9, r8, rdx, rcx, rax
    o.extend([0x49, 0xbb]); // mov r11, &cells.ret
    o.extend((cells as u64 + 16).to_le_bytes());
    o.extend([0x41, 0xff, 0x23]); // jmp [r11]
    // The unhooked entry: the relocated bytes and the rest of the lookup.
    while o.len() % 16 != 0 {
        o.push(0xcc);
    }
    let plain = o.len();
    o.extend(&moved);
    o.extend(crate::console_insn::jump(to + o.len(), at + OVERWRITE)?);
    Some((o, plain))
}

static SET: OnceLock<Vec<(usize, u32)>> = OnceLock::new();
/// The table of preset hashes (image offset) and the most it is read for.
pub const TABLE: usize = 0x6556c50;
pub const TABLE_LEN: usize = 12 * 32;
/// The lookup's return address in the start-up caller (image offset): the
/// instruction after its `call`, where `VICTORY_PRESET_HASH` is swapped in.
pub const INIT_CALLER_RET: usize = 0x5b56b2a;

static CALLS: AtomicU64 = AtomicU64::new(0);
static FOUND: AtomicBool = AtomicBool::new(false);

/// How many calls of the lookup are logged (it is called few times at start-up).
const LOGGED_CALLS: u64 = 16;

/// Called by the epilogue after every lookup: the manager, the caller's
/// output block and the lookup's answer (non-zero: the preset was found and
/// the block filled).
extern "system" fn after_apply(manager: u64, block: u64, found: u64) {
    let found = found & 0xff != 0;
    let n = CALLS.fetch_add(1, Ordering::Relaxed);
    if n < LOGGED_CALLS {
        let hash = CELLS.hash.load(Ordering::Relaxed) as u32;
        let line = format!("preset applied: manager {manager:#x}, preset hash {hash:#x} (found: {found}, block {block:#x})");
        tracing::info!("{line}");
        println!("{line}");
    }
    if found {
        FOUND.store(true, Ordering::Relaxed);
        // The block as the lookup filled it, before our values and before the
        // caller commits it: `<dump file>.lookup<n>` for the first few calls.
        if let (Ok(path), true, true) = (std::env::var("VICTORY_PRESET_DUMP"), n < 4, block != 0) {
            // SAFETY: the caller's block, a settings block of BLOCK_LEN bytes.
            let bytes = unsafe { std::slice::from_raw_parts(block as *const u8, BLOCK_LEN) };
            let _ = std::fs::write(format!("{path}.lookup{n}"), format_block(bytes, IMAGE.get().copied()));
        }
        if let Ok(folder) = std::env::var("VICTORY_PRESET_DUMP_ALL") {
            dump_all(&folder, manager, block);
        }
        if let (Some(set), true) = (SET.get(), block != 0) {
            for &(at, value) in set {
                // SAFETY: inside the caller's settings block, which the
                // lookup that just returned filled.
                unsafe { ((block as usize + at) as *mut u32).write_unaligned(value) };
            }
        }
    }
}

/// The block as text, one line per 16 bytes: the offset in the block, then
/// each 8-byte word, separated by `|`. A word that points into the title's
/// image (a field's descriptor, the table of functions of the field's type)
/// is written `img+0x<offset in the image>`, which does not change from run to
/// run; any other word as its two 32-bit halves `<low> <high>`, in hex.
pub fn format_block(block: &[u8], image: Option<(usize, usize)>) -> String {
    let mut out = String::new();
    for (i, line) in block.chunks_exact(16).enumerate() {
        out.push_str(&format!("{:#05x}", i * 16));
        for (n, word) in line.chunks_exact(8).enumerate() {
            let value = u64::from_le_bytes(word.try_into().unwrap());
            out.push_str(if n == 0 { "  " } else { " | " });
            match image {
                Some((base, size)) if value as usize >= base && (value as usize) < base + size => out.push_str(&format!("img+{:#x}", value as usize - base)),
                _ => out.push_str(&format!("{:08x} {:08x}", value as u32, (value >> 32) as u32)),
            }
        }
        out.push('\n');
    }
    out
}

/// The title's image: where it is and how long, set by [`apply`].
static IMAGE: OnceLock<(usize, usize)> = OnceLock::new();
/// The unhooked entry of the lookup (0: not made yet).
static PLAIN: AtomicU64 = AtomicU64::new(0);
static ALL_DONE: AtomicBool = AtomicBool::new(false);

/// The hashes of the table at [`TABLE`]: entries of three 32-bit words
/// `{a, b, 0}` until `a` is 0; both `a` and `b` are looked up.
pub fn table_hashes(table: &[u8]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for entry in table.chunks_exact(12) {
        let a = u32::from_le_bytes(entry[..4].try_into().unwrap());
        let b = u32::from_le_bytes(entry[4..8].try_into().unwrap());
        if a == 0 {
            break;
        }
        for h in [a, b] {
            if h != 0 && !out.contains(&h) {
                out.push(h);
            }
        }
    }
    out
}

/// `VICTORY_PRESET_DUMP_ALL=<folder>`: runs the lookup, unhooked, on the same
/// manager for every hash of the table, into a temporary block (a copy of the
/// caller's, so its descriptors are there), and writes `<hash>.txt` for each.
/// Nothing is applied: the block is dropped. Runs on the title's own thread,
/// from the first lookup's epilogue (the lookup uses the thread's state).
fn dump_all(folder: &str, manager: u64, block: u64) {
    let (Some(&(base, size)), plain) = (IMAGE.get(), PLAIN.load(Ordering::Relaxed)) else { return };
    if plain == 0 || block == 0 || ALL_DONE.swap(true, Ordering::Relaxed) {
        return;
    }
    // SAFETY: the table lies in the mapped image; the caller's block is a
    // settings block of BLOCK_LEN bytes.
    let table = unsafe { std::slice::from_raw_parts((base + TABLE) as *const u8, TABLE_LEN.min(size - TABLE)) };
    let template = unsafe { std::slice::from_raw_parts(block as *const u8, BLOCK_LEN) }.to_vec();
    if let Err(e) = std::fs::create_dir_all(folder) {
        println!("preset dump all: {folder}: {e}");
        return;
    }
    // SAFETY: `plain` is our code for the lookup's own entry.
    let lookup: extern "system" fn(u64, u32, *mut u8) -> u8 = unsafe { std::mem::transmute(plain as usize) };
    for hash in table_hashes(table) {
        // 16-byte aligned, as the lookup's caller's block is.
        let mut temp = vec![0u128; BLOCK_LEN.div_ceil(16) + 1];
        let ptr = temp.as_mut_ptr().cast::<u8>();
        // SAFETY: room for BLOCK_LEN bytes.
        unsafe { std::ptr::copy_nonoverlapping(template.as_ptr(), ptr, BLOCK_LEN) };
        let found = lookup(manager, hash, ptr) != 0;
        // SAFETY: the block just written.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, BLOCK_LEN) };
        let text = format!("# preset hash {hash:#010x}, found: {found}\n{}", format_block(bytes, Some((base, size))));
        let path = format!("{folder}/{hash:08x}.txt");
        match std::fs::write(&path, text) {
            Ok(()) => println!("preset dump all: {hash:#010x} found: {found} -> {path}"),
            Err(e) => println!("preset dump all: {path}: {e}"),
        }
    }
}

fn spawn_dump(path: String, secs: u64) {
    std::thread::spawn(move || {
        // Only once the hook fired and found a preset.
        while !FOUND.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
        std::thread::sleep(std::time::Duration::from_secs(secs));
        let manager = CELLS.manager.load(Ordering::Relaxed) as usize;
        // SAFETY: the manager the title gave its apply function; its block
        // stays mapped while the title runs.
        let block = unsafe { std::slice::from_raw_parts((manager + BLOCK_AT) as *const u8, BLOCK_LEN) }.to_vec();
        match std::fs::write(&path, format_block(&block, IMAGE.get().copied())) {
            Ok(()) => println!("preset dump: {BLOCK_LEN:#x} bytes of manager {manager:#x} written to {path}"),
            Err(e) => println!("preset dump: {path}: {e}"),
        }
    });
}

/// Hooks the function in the image of `size` bytes at `base` when
/// `VICTORY_PRESET_HOOK=1`. Returns whether it did.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply(base: usize, size: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if std::env::var("VICTORY_PRESET_HOOK").as_deref() != Ok("1") {
        return false;
    }
    if FUNCTION + WINDOW_LEN > size {
        println!("preset hook: off, outside the image");
        return false;
    }
    // SAFETY: inside the mapped image (checked above).
    let window = unsafe { std::slice::from_raw_parts((base + FUNCTION) as *const u8, WINDOW_LEN) }.to_vec();
    if blake3::hash(&window).to_hex().as_str() != WINDOW_HASH {
        println!("preset hook: off, the title's bytes at the lookup are not the ones expected (another build?)");
        return false;
    }
    if let Ok(text) = std::env::var("VICTORY_PRESET_SET") {
        match parse_set(&text) {
            Ok(set) => {
                println!("preset hook: {} value(s) written after every apply", set.len());
                let _ = SET.set(set);
            }
            Err(e) => {
                println!("preset hook: off, VICTORY_PRESET_SET: {e}");
                return false;
            }
        }
    }
    let swap = match std::env::var("VICTORY_PRESET_HASH") {
        Ok(text) => match parse_hash(&text) {
            Some(hash) => {
                println!("preset hook: the start-up lookup asks for preset hash {hash:#x} instead of its own");
                Some((base + INIT_CALLER_RET, hash))
            }
            None => {
                println!("preset hook: off, VICTORY_PRESET_HASH: `{text}` is not a 32-bit number");
                return false;
            }
        },
        Err(_) => None,
    };
    let at = base + FUNCTION;
    let Some(to) = crate::console_insn::near(at) else {
        println!("preset hook: off, no room for code near the title's");
        return false;
    };
    let cells = &CELLS as *const Cells as usize;
    let (Some(body), Some(jump)) = (stub(&window, at, to, cells, after_apply as *const () as usize, swap), crate::console_insn::jump(at, to)) else {
        println!("preset hook: off, the entry is not of the expected form");
        return false;
    };
    let (body, plain) = body;
    let _ = IMAGE.set((base, size));
    PLAIN.store((to + plain) as u64, Ordering::Relaxed);
    let mut old = 0;
    // SAFETY: inside the image; nothing runs these bytes yet.
    if unsafe { VirtualProtect(at as *const _, OVERWRITE, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        println!("preset hook: off, Windows would not make the title's code writable");
        return false;
    }
    // SAFETY: our code memory, then the entry bytes made writable above.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), to as *mut u8, body.len());
        std::ptr::write_bytes(at as *mut u8, 0x90, OVERWRITE);
        std::ptr::copy_nonoverlapping(jump.as_ptr(), at as *mut u8, jump.len());
        FlushInstructionCache(GetCurrentProcess(), at as *const _, OVERWRITE);
        let mut ignored = 0;
        VirtualProtect(at as *const _, OVERWRITE, old, &mut ignored);
    }
    if let Ok(path) = std::env::var("VICTORY_PRESET_DUMP") {
        let secs = std::env::var("VICTORY_PRESET_DUMP_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(60);
        spawn_dump(path, secs);
    }
    println!("preset hook: the title's preset lookup patched");
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENTRY: [u8; 12] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x48];

    #[test]
    fn the_window_hash_is_the_entry_of_the_function() {
        assert_eq!(blake3::hash(&ENTRY).to_hex().as_str(), WINDOW_HASH);
        assert_eq!(ENTRY.len(), WINDOW_LEN);
    }

    #[test]
    fn relocation_copies_whole_push_instructions_and_refuses_the_rest() {
        assert_eq!(relocate(&ENTRY[..5]).unwrap(), ENTRY[..5]);
        assert!(relocate(&ENTRY[..4]).is_some());
        assert!(relocate(&[0x41]).is_none(), "an instruction cut in two");
        assert!(relocate(&[0x48, 0x8d, 0x05, 0, 0, 0, 0]).is_none(), "rip-relative");
    }

    #[test]
    fn the_stub_encodes_entry_relocation_jump_and_epilogue() {
        let (at, to, cells, after) = (0x1_41d7_04f0usize, 0x1_41f0_0000usize, 0x7ff6_0000_1000usize, 0x7ff6_0000_2000usize);
        let (code, plain) = stub(&ENTRY, at, to, cells, after, None).unwrap();
        assert_eq!(&code[..2], [0x49, 0xbb]);
        assert_eq!(u64::from_le_bytes(code[2..10].try_into().unwrap()), cells as u64);
        // The overwritten bytes come after the return-slot swap...
        let moved = code.windows(5).position(|w| w == &ENTRY[..5]).unwrap();
        assert!(moved < plain);
        // ...and a jump to the instruction after them follows.
        let j = moved + 5;
        assert_eq!(code[j], 0xe9);
        let rel = i32::from_le_bytes(code[j + 1..j + 5].try_into().unwrap());
        assert_eq!((to + j + 5).wrapping_add_signed(rel as isize), at + OVERWRITE);
        // The epilogue address stored at the entry is where the epilogue starts.
        let slot = code.windows(2).position(|w| w == [0x49, 0xba]).unwrap() + 2;
        let epilogue = u64::from_le_bytes(code[slot..slot + 8].try_into().unwrap()) as usize;
        assert_eq!(epilogue, to + j + 5);
        assert_eq!(code[j + 5], 0x50, "push rax first");
        // It calls `after` and ends with the jump through the return cell,
        // before the padding that leads to the unhooked entry.
        assert!(code[..plain].windows(8).any(|w| w == (after as u64).to_le_bytes()));
        let end = code[..plain].iter().rposition(|b| *b != 0xcc).unwrap() + 1;
        assert_eq!(&code[end - 3..end], [0x41, 0xff, 0x23]);
        assert_eq!(u64::from_le_bytes(code[end - 11..end - 3].try_into().unwrap()), cells as u64 + 16);
        // The unhooked entry: the same bytes, then a jump to the rest.
        assert_eq!(plain % 16, 0);
        assert_eq!(&code[plain..plain + 5], &ENTRY[..5]);
        assert_eq!(code[plain + 5], 0xe9);
        let rel = i32::from_le_bytes(code[plain + 6..plain + 10].try_into().unwrap());
        assert_eq!((to + plain + 10).wrapping_add_signed(rel as isize), at + OVERWRITE);
        assert_eq!(code.len(), plain + 10);
    }

    #[test]
    fn the_swap_compares_the_return_address_and_replaces_edx() {
        let (at, to, cells, after) = (0x1_41d7_04f0usize, 0x1_41f0_0000usize, 0x7ff6_0000_1000usize, 0x7ff6_0000_2000usize);
        let ret = 0x1_45b5_6b2ausize;
        let (code, _) = stub(&ENTRY, at, to, cells, after, Some((ret, 0x7c3f7b63))).unwrap();
        // mov r9, ret ; cmp r10, r9 ; jne +5 ; mov edx, hash
        let m = code.windows(2).position(|w| w == [0x49, 0xb9]).unwrap();
        assert_eq!(u64::from_le_bytes(code[m + 2..m + 10].try_into().unwrap()), ret as u64);
        assert_eq!(&code[m + 10..m + 15], [0x4d, 0x39, 0xca, 0x75, 0x05]);
        assert_eq!(code[m + 15], 0xba);
        assert_eq!(u32::from_le_bytes(code[m + 16..m + 20].try_into().unwrap()), 0x7c3f7b63);
        // The hash is stored in the cells after the swap.
        assert_eq!(&code[m + 20..m + 24], [0x49, 0x89, 0x53, 0x08]);
        // r10 is loaded with the return address before the compare.
        assert!(code[..m].windows(4).any(|w| w == [0x4c, 0x8b, 0x14, 0x24]));
        // No swap, no compare.
        let (plain_code, _) = stub(&ENTRY, at, to, cells, after, None).unwrap();
        assert!(!plain_code.windows(3).any(|w| w == [0x4d, 0x39, 0xca]));
    }

    #[test]
    fn hash_and_table_parsers() {
        assert_eq!(parse_hash("0x7c3f7b63"), Some(0x7c3f7b63));
        assert_eq!(parse_hash(" 12 "), Some(12));
        assert_eq!(parse_hash("0x1ffffffff"), None);
        assert_eq!(parse_hash("deadbeef"), None);
        let mut t = Vec::new();
        for w in [1u32, 0xdeadbeef, 0, 2, 0xdeadbeef, 0, 0, 0xffff_ffff, 0, 9, 9, 0] {
            t.extend(w.to_le_bytes());
        }
        assert_eq!(table_hashes(&t), vec![1, 0xdeadbeef, 2], "unique, stops at a zero first word");
    }

    #[test]
    fn set_parses_decimal_and_hex_and_refuses_bad_offsets() {
        assert_eq!(parse_set("0x10=2, 32=0xff").unwrap(), vec![(0x10, 2), (32, 0xff)]);
        assert_eq!(parse_set("16=1,16=3").unwrap(), vec![(16, 3)], "the last one wins");
        assert_eq!(parse_set("").unwrap(), vec![]);
        assert!(parse_set("3=1").is_err(), "not a multiple of 4");
        assert!(parse_set("0x6f8=1").is_err(), "past the block");
        assert!(parse_set("0x6f4=1").is_ok());
        assert!(parse_set("4").is_err());
        assert!(parse_set("4=0x1ffffffff").is_err());
        assert!(parse_set("x=1").is_err());
    }

    #[test]
    fn the_dump_has_a_line_per_16_bytes_and_image_pointers_are_relative() {
        let mut block = vec![0u8; 32];
        block[0] = 2;
        block[4] = 7;
        block[8..16].copy_from_slice(&0x7ff0_0000_1234u64.to_le_bytes());
        let text = format_block(&block, Some((0x7ff0_0000_0000, 0x10_0000_0000)));
        assert_eq!(text.lines().count(), 2);
        assert_eq!(text.lines().next().unwrap(), "0x000  00000002 00000007 | img+0x1234");
        let text = format_block(&block, None);
        assert_eq!(text.lines().next().unwrap(), "0x000  00000002 00000007 | 00001234 00007ff0");
    }
}
