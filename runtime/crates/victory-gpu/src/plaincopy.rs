//! Copies of title memory made in place, by this process, with a way back
//! when a page is not there (`VICTORY_COPY_PLAIN=1`; off by default).
//!
//! Every copy of title memory into a host buffer goes through the kernel
//! (`ReadProcessMemory` on our own process, `crate::host::copy_mapped`):
//! the title unmaps and remaps its memory while we read it, a read in
//! place of a page that is gone is an access violation, and the kernel's
//! copy fails instead. It costs what a system call that locks and probes
//! every page costs: run 225's profile has the submitting thread 35 ms a
//! frame inside `ZwReadVirtualMemory` for about 100 MB (3 GB a second),
//! where the processor's own copy moves that much in a third of the time.
//!
//! Here the copy is one `rep movsb` in a function of ours that uses no
//! stack. An exception handler, first in the line, looks at every access
//! violation: one that is a READ and happened at exactly that instruction
//! continues at the function's other exit, which returns 0, and the
//! caller falls back to the kernel's copy as before (it says which page
//! is gone and fills in zeros). A write that faults is not ours to take:
//! the destination is host memory, which is always there; such a fault
//! goes on to the handlers after this one.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(target_arch = "x86_64")]
core::arch::global_asm!(
    ".globl victory_copy_guarded",
    ".globl victory_copy_guarded_at",
    ".globl victory_copy_guarded_fault",
    "victory_copy_guarded:",
    // rcx: to, rdx: from, r8: bytes. rsi and rdi are the caller's: kept in
    // r9 and r10, which are ours to use, so nothing is on the stack.
    "    mov r9, rsi",
    "    mov r10, rdi",
    "    mov rdi, rcx",
    "    mov rsi, rdx",
    "    mov rcx, r8",
    "victory_copy_guarded_at:",
    "    rep movsb",
    "    mov rsi, r9",
    "    mov rdi, r10",
    "    mov eax, 1",
    "    ret",
    "victory_copy_guarded_fault:",
    "    mov rsi, r9",
    "    mov rdi, r10",
    "    xor eax, eax",
    "    ret",
    // The middle of a large copy into write-combined memory: 32 bytes at a
    // time, with stores that do not ask the processor to fetch the line.
    // `rcx` is a multiple of 32, `rdi` is 32-byte aligned. Only a read of the
    // source can fault here; the destination is mapped and ours to write.
    ".globl victory_copy_stream_mid",
    ".globl victory_copy_stream_mid_start",
    ".globl victory_copy_stream_mid_end",
    ".globl victory_copy_stream_mid_fault",
    "victory_copy_stream_mid:",
    "    mov r9, rsi",
    "    mov r10, rdi",
    "    mov rdi, rcx",
    "    mov rsi, rdx",
    "    mov rcx, r8",
    "victory_copy_stream_mid_start:",
    "victory_copy_stream_mid_loop:",
    "    vmovdqu ymm0, [rsi]",
    "    vmovntdq [rdi], ymm0",
    "    add rsi, 32",
    "    add rdi, 32",
    "    sub rcx, 32",
    "    jnz victory_copy_stream_mid_loop",
    "victory_copy_stream_mid_end:",
    "    sfence",
    "    vzeroupper",
    "    mov rsi, r9",
    "    mov rdi, r10",
    "    mov eax, 1",
    "    ret",
    "victory_copy_stream_mid_fault:",
    "    vzeroupper",
    "    mov rsi, r9",
    "    mov rdi, r10",
    "    xor eax, eax",
    "    ret",
);

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    fn victory_copy_guarded(to: *mut u8, from: *const u8, len: usize) -> u32;
    static victory_copy_guarded_at: u8;
    static victory_copy_guarded_fault: u8;
    fn victory_copy_stream_mid(to: *mut u8, from: *const u8, len: usize) -> u32;
    static victory_copy_stream_mid_start: u8;
    static victory_copy_stream_mid_end: u8;
    static victory_copy_stream_mid_fault: u8;
}

/// Whether copies of title memory into host memory are made in place
/// (`VICTORY_COPY_PLAIN=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(target_arch = "x86_64") && std::env::var_os("VICTORY_COPY_PLAIN").is_some_and(|v| v == "1");
        if on {
            install();
            tracing::info!(
                "copies of title memory into host buffers are made in place, with the kernel's copy behind them for a \
                 page that is not there (VICTORY_COPY_PLAIN=1)"
            );
        }
        on
    })
}

/// Whether large fills of write-combined memory use stores that do not fetch
/// the destination's cache line (`VICTORY_WC_STREAM=1`; off by default). The
/// upload heap the card reads through the processor's mapping is such memory:
/// a normal store first reads the line over the bus, and a copy of tens of
/// megabytes a frame pays for every line. Small runs are left to the plain
/// `rep movsb` copy (or the kernel's when `VICTORY_COPY_PLAIN` is off), which
/// starts faster than setting up a streaming loop. An `sfence` after the loop
/// makes the bytes visible before the card's command reads them.
///
/// How a picture could break: a store that faults is turned into the kernel's
/// copy, which fills in zeros for a page that is not there, so a hole in the
/// title's source stays a hole as before; but the loop writes whole 32-byte
/// blocks, so bytes beside a changed one in a block go up too. Where a shader
/// wrote one of those bytes and the title's copy did not, that write is lost
/// exactly as it is with the page-wide copies this narrows. Nothing reads the
/// write-combined destination back: a read there crosses the bus in small
/// pieces and would undo the gain.
pub(crate) fn stream_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = cfg!(target_arch = "x86_64") && std::env::var_os("VICTORY_WC_STREAM").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "large fills of write-combined memory use non-temporal stores, small ones the plain copy (VICTORY_WC_STREAM=1)"
            );
        }
        on
    })
}

/// The fewest bytes a streaming copy takes. Below this a loop and its fence
/// cost more than the lines it saves; the plain copy handles those.
const STREAM_LEAST: usize = 4 << 10;

/// Copies made in place, their bytes, the copies that met a page that was
/// not there (and went to the kernel's copy), and the copies not tried in
/// place because their source faulted lately ([`RECENT`]) or they were
/// under [`LEAST`] bytes, since the last line.
static COUNT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// Streaming copies, the bytes put there with non-temporal stores, the bytes
/// copied at their ends with `rep movsb`, and the copies that met a page that
/// was not there (the caller then copies the whole run through the kernel),
/// since the last line.
static STREAMED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The fewest bytes copied in place. A read of a byte or a word is how the
/// layer ASKS whether a page is there (a texture's first page, a record):
/// it is expected to fail, and a failed kernel read costs a microsecond
/// where a fault and its handler cost tens (run 230: 1,000 to 1,300 faults
/// a frame, nearly all of them such askings, took back most of what the
/// copies in place had won).
pub(crate) const LEAST: usize = 256;

/// Whether refreshes and fills under [`LEAST`] bytes into host memory are
/// tried with the guarded inline copy too (`VICTORY_COPY_SMALL=1`; off by
/// default, and only with `VICTORY_COPY_PLAIN=1`).
///
/// What it does: the kernel's read is a system call that probes the pages
/// even for 12 bytes. A title's small writes are to memory already known to
/// be there (write-watched or committed); the same vectored handler that a
/// large in-place copy uses turns a rare missing page into the kernel's copy
/// with zeros, exactly as before. A source block that faulted lately is left
/// to the kernel until it has been mapped for two seconds.
///
/// How a picture could break: a read in place that faults where the kernel
/// would have filled zeros now finishes through the handler at the fault
/// label and falls back, so a hole is still a hole. A store that faults is
/// not intercepted and still goes to the handlers after ours. The copies
/// that are expected to fault (texture's first page, a record) are not made
/// through this path: it is used only for title memory copied into a host
/// destination by a refresh or a fill.
pub(crate) fn small_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_COPY_SMALL") && on())
}

/// Since the last frame-rate line with [`small_on`]: copies under [`LEAST`],
/// their bytes, those that faulted and went to the kernel, and the time the
/// kernel's copy took for them.
pub(crate) static SMALL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`copy`] for a refresh or a fill into host memory: the small ones take the
/// guarded inline path with [`small_on`], all others as before. The caller
/// must only use it for a host destination of memory that is expected to be
/// there.
pub(crate) fn copy_host(to: *mut u8, from: *const u8, len: usize) -> bool {
    if !on() {
        return false;
    }
    if len >= LEAST {
        return copy(to, from, len);
    }
    if !small_on() {
        return false;
    }
    if faulted_lately(from as usize, len) {
        SMALL[2].fetch_add(1, Relaxed);
        return false;
    }
    let whole = guarded(to, from, len);
    if whole {
        SMALL[0].fetch_add(1, Relaxed);
        SMALL[1].fetch_add(len as u64, Relaxed);
    } else {
        SMALL[2].fetch_add(1, Relaxed);
        note_fault(from as usize, len);
    }
    whole
}

/// The 64 KiB blocks of title memory a copy in place faulted in lately:
/// their copies go straight to the kernel's, which reads round the hole.
/// By the block's number, in the place its low bits name (a later block
/// with the same low bits takes the place). Forgotten every two seconds:
/// the title maps the memory in the end.
static RECENT: [std::sync::atomic::AtomicUsize; 1024] = [const { std::sync::atomic::AtomicUsize::new(0) }; 1024];
/// When [`RECENT`] was last emptied (milliseconds of [`now_ms`]).
static EMPTIED: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// The numbers of the first and last 64 KiB block of `[from, from + len)`,
/// never 0 (0 is an empty place).
fn blocks(from: usize, len: usize) -> (usize, usize) {
    ((from >> 16) | 1 << 63, ((from + len.max(1) - 1) >> 16) | 1 << 63)
}

/// Whether a copy from there faulted lately.
fn faulted_lately(from: usize, len: usize) -> bool {
    let now = now_ms();
    let emptied = EMPTIED.load(Relaxed);
    if now.saturating_sub(emptied) >= 2_000 && EMPTIED.compare_exchange(emptied, now, Relaxed, Relaxed).is_ok() {
        for place in &RECENT {
            place.store(0, Relaxed);
        }
        return false;
    }
    let (first, last) = blocks(from, len);
    RECENT[first & 1023].load(Relaxed) == first || RECENT[last & 1023].load(Relaxed) == last
}

/// A copy from there faulted.
fn note_fault(from: usize, len: usize) {
    let (first, last) = blocks(from, len);
    RECENT[first & 1023].store(first, Relaxed);
    RECENT[last & 1023].store(last, Relaxed);
}

/// The handler that turns a read fault inside [`guarded`] into its return
/// of false; put first in the line, once.
#[cfg(target_arch = "x86_64")]
fn install() {
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_GUARD_PAGE, EXCEPTION_IN_PAGE_ERROR,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // context it will continue with.
        let (r, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
        const READ: usize = 0;
        let read = r.NumberParameters >= 1 && r.ExceptionInformation[0] == READ;
        let gone = (r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION || r.ExceptionCode == EXCEPTION_IN_PAGE_ERROR) && read;
        let fault = if context.Rip == (&raw const victory_copy_guarded_at) as u64 {
            (&raw const victory_copy_guarded_fault) as u64
        } else {
            // The streaming loop's two instructions: a read of the source or
            // a store to a destination that must be ours to write.
            let start = (&raw const victory_copy_stream_mid_start) as u64;
            let end = (&raw const victory_copy_stream_mid_end) as u64;
            if context.Rip >= start && context.Rip < end {
                (&raw const victory_copy_stream_mid_fault) as u64
            } else {
                return EXCEPTION_CONTINUE_SEARCH;
            }
        };
        if gone || r.ExceptionCode == EXCEPTION_GUARD_PAGE {
            context.Rip = fault;
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        EXCEPTION_CONTINUE_SEARCH
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: a handler that reads the record it is given and nothing else.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_fault));
    });
}

#[cfg(not(target_arch = "x86_64"))]
fn install() {}

/// Copies `len` bytes from `from` to `to` in place; false if a page of the
/// source was not there (then some of `to` may have been written).
///
/// `to` must be writable memory of `len` bytes that is ours (host memory);
/// `from` may be anything.
#[cfg(target_arch = "x86_64")]
fn guarded(to: *mut u8, from: *const u8, len: usize) -> bool {
    install();
    // SAFETY: the destination is the caller's to write; a source page that
    // is not there ends the copy with 0 instead of a fault ([`install`]).
    unsafe { victory_copy_guarded(to, from, len) != 0 }
}

#[cfg(not(target_arch = "x86_64"))]
fn guarded(_: *mut u8, _: *const u8, _: usize) -> bool {
    false
}

/// The head, the 32-byte-aligned middle and the tail of `len` bytes starting
/// at `to`: the middle goes up with non-temporal stores, the ends with the
/// plain copy so that every streaming store is aligned.
fn stream_parts(to: usize, len: usize) -> (usize, usize, usize) {
    let head = (32 - (to & 31)) & 31;
    let head = head.min(len);
    let middle = (len - head) & !31;
    (head, middle, len - head - middle)
}

/// Copies the aligned middle in 32-byte blocks without fetching the lines;
/// false if a page of the source was not there (some of `to` was written).
#[cfg(target_arch = "x86_64")]
fn stream_middle(to: *mut u8, from: *const u8, len: usize) -> bool {
    install();
    // SAFETY: the destination is the caller's to write; a read fault inside
    // the loop ends it at the fault label ([`install`]).
    unsafe { victory_copy_stream_mid(to, from, len) != 0 }
}

#[cfg(not(target_arch = "x86_64"))]
fn stream_middle(_: *mut u8, _: *const u8, _: usize) -> bool {
    false
}

/// With [`stream_on`]: copies a large run into write-combined memory with
/// non-temporal stores in the middle and the plain copy at its ends; false if
/// it is off, too small, or a source page was not there (the caller then
/// falls back to the kernel's copy, as with [`copy`]).
pub(crate) fn copy_stream(to: *mut u8, from: *const u8, len: usize) -> bool {
    if !stream_on()
        || len < STREAM_LEAST
        || !cfg!(target_arch = "x86_64")
        || !std::arch::is_x86_feature_detected!("avx")
    {
        return false;
    }
    if faulted_lately(from as usize, len) {
        return false;
    }
    let (head, middle, tail) = stream_parts(to as usize, len);
    if head != 0 && !guarded(to, from, head) {
        STREAMED[3].fetch_add(1, Relaxed);
        note_fault(from as usize, len);
        return false;
    }
    if middle != 0 && !stream_middle(unsafe { to.add(head) }, unsafe { from.add(head) }, middle) {
        STREAMED[3].fetch_add(1, Relaxed);
        note_fault(from as usize, len);
        return false;
    }
    if tail != 0 && !guarded(unsafe { to.add(head + middle) }, unsafe { from.add(head + middle) }, tail) {
        STREAMED[3].fetch_add(1, Relaxed);
        note_fault(from as usize, len);
        return false;
    }
    STREAMED[0].fetch_add(1, Relaxed);
    STREAMED[1].fetch_add(middle as u64, Relaxed);
    STREAMED[2].fetch_add((head + tail) as u64, Relaxed);
    true
}

/// With [`on`]: copies title memory at `from` into host memory at `to`;
/// false if it is off or a source page was not there (the caller then
/// copies through the kernel, as before).
pub(crate) fn copy(to: *mut u8, from: *const u8, len: usize) -> bool {
    if !on() {
        return false;
    }
    if len < LEAST {
        COUNT[4].fetch_add(1, Relaxed);
        return false;
    }
    if faulted_lately(from as usize, len) {
        COUNT[3].fetch_add(1, Relaxed);
        return false;
    }
    let whole = guarded(to, from, len);
    if whole {
        COUNT[0].fetch_add(1, Relaxed);
        COUNT[1].fetch_add(len as u64, Relaxed);
    } else {
        COUNT[2].fetch_add(1, Relaxed);
        note_fault(from as usize, len);
    }
    whole
}

/// With the frame line: what [`copy`] did per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() && !stream_on() {
        return;
    }
    let [copies, bytes, gone, lately, small] = [0, 1, 2, 3, 4].map(|i| COUNT[i].swap(0, Relaxed) as f64 / frames);
    if on() {
        tracing::info!(
            "copies of title memory made in place per frame (VICTORY_COPY_PLAIN=1): {copies:.0}, {:.1} MB; {gone:.1} met a page \
             that was not there and went through the kernel's copy; left to the kernel's copy untried: {lately:.0} whose source \
             faulted in the last two seconds, {small:.0} of under {LEAST} bytes",
            bytes / 1e6
        );
    }
    if small_on() {
        let [n, b, kernel, us] = [0, 1, 2, 3].map(|i| SMALL[i].swap(0, Relaxed) as f64 / frames);
        tracing::info!(
            "small copies into host memory made in place per frame (VICTORY_COPY_SMALL=1): {n:.0} under {LEAST} bytes, {:.2} \
             MB; {kernel:.0} left to the kernel's copy (a fault, or a source that faulted lately), which took {:.1} ms",
            b / 1e6,
            us / 1e6
        );
    }
    let [number, wide, ends, gone] = [0, 1, 2, 3].map(|i| STREAMED[i].swap(0, Relaxed) as f64 / frames);
    if stream_on() {
        tracing::info!(
            "fills of write-combined memory per frame with non-temporal stores (VICTORY_WC_STREAM=1): {number:.0} runs, \
             {:.1} MB stored without fetching lines, {:.1} MB copied at their ends; {gone:.1} met a page that was not there \
             and went through the kernel's copy",
            wide / 1e6,
            ends / 1e6
        );
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    const PAGE: usize = 4096;

    /// A destination aligned as the streaming stores require. The caller of
    /// `copy_stream` gets this alignment by copying a head first.
    #[repr(align(32))]
    struct Aligned([u8; 8 * PAGE]);

    #[test]
    fn a_streaming_copy_splits_at_aligned_blocks() {
        assert_eq!(stream_parts(0, 100), (0, 96, 4));
        assert_eq!(stream_parts(8, 100), (24, 64, 12));
        assert_eq!(stream_parts(32, 32), (0, 32, 0));
        assert_eq!(stream_parts(1, 16), (16, 0, 0));
        assert_eq!(stream_parts(0, 0), (0, 0, 0));
        for at in 0..64 {
            for len in [0, 1, 31, 32, 33, 4095, 4096] {
                let (head, middle, tail) = stream_parts(at, len);
                assert_eq!(head + middle + tail, len);
                if middle > 0 {
                    assert_eq!((at + head) & 31, 0);
                }
                assert_eq!(middle & 31, 0);
                assert!(head < 32);
            }
        }
    }

    #[test]
    fn a_streaming_middle_copies_its_bytes_and_keeps_the_registers() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        let from: Vec<u8> = (0..8 * PAGE).map(|i| (i * 11 + 5) as u8).collect();
        let mut to = Box::new(Aligned([0; 8 * PAGE]));
        let to = to.0.as_mut_ptr();
        assert!(stream_middle(to, from.as_ptr(), 8 * PAGE));
        assert_eq!(unsafe { std::slice::from_raw_parts(to, from.len()) }, from);
        assert!(stream_middle(to, from.as_ptr(), 32));
        assert_eq!(unsafe { std::slice::from_raw_parts(to, from.len()) }, from);
    }

    #[test]
    fn a_streaming_middle_ends_without_a_fault_at_a_hole() {
        if !std::arch::is_x86_feature_detected!("avx") {
            return;
        }
        // SAFETY: memory of the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as *mut u8;
        assert!(!base.is_null());
        // SAFETY: the first page of that reservation.
        assert!(!unsafe { VirtualAlloc(base.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        // SAFETY: committed and writable.
        unsafe { std::slice::from_raw_parts_mut(base, PAGE) }.fill(0xC7);
        let mut to = Box::new(Aligned([0; 8 * PAGE]));
        let to = to.0.as_mut_ptr();
        assert!(!stream_middle(to, base, 2 * PAGE));
        let written = unsafe { std::slice::from_raw_parts(to, 2 * PAGE) };
        assert!(written[..PAGE].iter().all(|&b| b == 0xC7));
        assert!(written[PAGE..].iter().all(|&b| b == 0));
        // The caller's registers came back: this still works.
        assert!(guarded(to, base, PAGE));
        // SAFETY: the test's reservation.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    #[test]
    fn memory_that_is_there_is_copied() {
        let from: Vec<u8> = (0..100_000u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut to = vec![0u8; from.len()];
        assert!(guarded(to.as_mut_ptr(), from.as_ptr(), from.len()));
        assert_eq!(to, from);
        // Nothing to copy is a copy.
        assert!(guarded(to.as_mut_ptr(), from.as_ptr(), 0));
    }

    /// Three pages reserved, the first committed: a copy that stays in the
    /// first page is whole; one that runs into the second ends with false,
    /// the bytes before the hole copied, and the thread goes on.
    #[test]
    fn a_page_that_is_not_there_ends_the_copy_without_a_fault() {
        // SAFETY: memory of the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as *mut u8;
        assert!(!base.is_null());
        // SAFETY: the first page of that reservation.
        assert!(!unsafe { VirtualAlloc(base.cast(), PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        // SAFETY: committed and writable.
        unsafe { std::slice::from_raw_parts_mut(base, PAGE) }.fill(0xAB);
        let mut to = vec![0u8; 2 * PAGE];
        assert!(guarded(to.as_mut_ptr(), base, PAGE));
        assert!(to[..PAGE].iter().all(|&b| b == 0xAB));
        to.fill(0);
        assert!(!guarded(to.as_mut_ptr(), base.wrapping_add(PAGE / 2), PAGE));
        assert!(to[..PAGE / 2].iter().all(|&b| b == 0xAB), "the bytes before the hole");
        assert!(to[PAGE / 2..].iter().all(|&b| b == 0), "nothing after it");
        // A source that is not there at all.
        assert!(!guarded(to.as_mut_ptr(), base.wrapping_add(PAGE), PAGE));
        // Committed but closed to reads.
        // SAFETY: the third page of the reservation.
        assert!(!unsafe { VirtualAlloc(base.wrapping_add(2 * PAGE).cast(), PAGE, MEM_COMMIT, PAGE_NOACCESS) }.is_null());
        assert!(!guarded(to.as_mut_ptr(), base.wrapping_add(2 * PAGE), 16));
        // And the registers the caller owns came back: this still works.
        assert!(guarded(to.as_mut_ptr(), base, PAGE));
        assert!(to[..PAGE].iter().all(|&b| b == 0xAB));
        // SAFETY: the test's reservation.
        unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
    }

    /// A source that faulted is remembered by its 64 KiB blocks, and only
    /// those.
    #[test]
    fn a_source_that_faulted_is_remembered_by_its_blocks() {
        // (Addresses no other test uses; the table is shared.)
        let at = 0x7654_3210_0000usize;
        assert!(!faulted_lately(at, 4096));
        note_fault(at + 100, 4096);
        assert!(faulted_lately(at, 16));
        assert!(faulted_lately(at + 0xffff, 1));
        // A copy that ends in the block, and one that begins in it.
        assert!(faulted_lately(at - 4096, 8192));
        // The blocks beside it are not remembered.
        assert!(!faulted_lately(at + 0x10000, 4096));
        assert!(!faulted_lately(at - 0x10000, 4096));
        assert_eq!(blocks(0, 0), (1 << 63, 1 << 63));
    }

    /// Many threads at once, half of them faulting: each gets its own answer.
    #[test]
    fn threads_fault_and_copy_side_by_side() {
        // SAFETY: memory of the test's own.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(base, 0);
        // SAFETY: the first page of that reservation.
        assert!(!unsafe { VirtualAlloc(base as *const _, PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        let threads: Vec<_> = (0..8)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut to = vec![0u8; PAGE];
                    for _ in 0..2_000 {
                        let from = (base + if t % 2 == 0 { 0 } else { PAGE }) as *const u8;
                        assert_eq!(guarded(to.as_mut_ptr(), from, PAGE), t % 2 == 0);
                    }
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        // SAFETY: the test's reservation.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
    }
}
