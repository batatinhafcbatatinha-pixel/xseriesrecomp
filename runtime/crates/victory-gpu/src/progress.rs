//! xseriesrecomp: how far each host list got on the card, readable after
//! the device is lost (`VICTORY_GPU_PROGRESS`, diagnostics builds).
//!
//! Without the driver's device-removed data (which, switched on, has kept
//! the card in every run so far) a lost device says nothing of which
//! command stopped the card: the marker texts of `VICTORY_NOTE_MARKERS=1`
//! are only the commands the lists in the air recorded, not how far the
//! card got. Here each host list has a slot of two words in memory the
//! process allocates itself and opens as a heap for the card, so the
//! words stay readable when the device is gone. Before each noted command
//! the list writes the command's number into the slot with
//! `WriteBufferImmediate`:
//! - the first word in marker-in mode: written once every command before
//!   it has started on the card;
//! - with `VICTORY_GPU_PROGRESS=2` also the second word in marker-out mode:
//!   written once every command before it has finished.
//!
//! Closing the list writes [`END`] into both. After a loss the report
//! names, per list in the air, the commands between the last finished and
//! the last started: one of them held the card. Marker-out writes make the
//! card finish each command before the next one's write, which may change
//! the timing that loses the card; mode 1 does not wait for anything.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;
use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};

/// A list without a slot.
pub(crate) const NONE: u32 = u32::MAX;
/// A word not written since the list was opened.
pub(crate) const UNSET: u32 = u32::MAX;
/// The list's closing write: every command started (first word) or
/// finished (second word).
pub(crate) const END: u32 = u32::MAX - 1;

/// Slots, 16 bytes each (1 MiB in all). Lists made past them have none.
const SLOTS: u32 = 1 << 16;

/// `VICTORY_GPU_PROGRESS`: 0 off (unset), 1 marker-in writes, 2 marker-in
/// and marker-out writes.
pub(crate) fn mode() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VICTORY_GPU_PROGRESS")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("1") => 1,
            Some("2") => 2,
            _ => 0,
        }
    })
}

struct Board {
    /// Keeps the heap opened on `base` alive.
    _heap: ID3D12Heap,
    /// The buffer placed over the whole heap; kept alive with it.
    _buffer: ID3D12Resource,
    gpu: u64,
    /// The process's own memory under the heap (`VirtualAlloc`), never
    /// freed.
    base: usize,
}

/// Slots handed out so far.
static NEXT: AtomicU32 = AtomicU32::new(0);

static BOARD: OnceLock<Option<Board>> = OnceLock::new();

/// The slots, once a list was made with them.
fn board() -> Option<&'static Board> {
    BOARD.get()?.as_ref()
}

/// The slots, made on `device` at the first call (the device is handed in:
/// lists may be made while the host itself is still being made).
fn ensure(device: &ID3D12Device) -> Option<&'static Board> {
    BOARD
        .get_or_init(|| {
            let bytes = SLOTS as usize * 16;
            // SAFETY: a fresh private allocation of our own.
            let base = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if base.is_null() {
                tracing::warn!("VICTORY_GPU_PROGRESS: no memory for the progress slots");
                return None;
            }
            victory_core::memory_census::note_commit(3, bytes as u64, true);
            // SAFETY: committed, ours, `bytes` long.
            unsafe { std::ptr::write_bytes(base.cast::<u8>(), 0xff, bytes) };
            let made = crate::inplace::open(device, crate::inplace::From::Region(base as usize))
                .and_then(|heap| crate::inplace::place(device, &heap, 0, bytes as u64).map(|buffer| (heap, buffer)));
            match made {
                Ok((heap, buffer)) => {
                    // SAFETY: a live buffer.
                    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                    tracing::info!(
                        mode = mode(),
                        slots = SLOTS,
                        "VICTORY_GPU_PROGRESS: host lists write how far the card got into memory that outlives the device"
                    );
                    Some(Board { _heap: heap, _buffer: buffer, gpu, base: base as usize })
                }
                Err(e) => {
                    tracing::warn!(error = %e, "VICTORY_GPU_PROGRESS: the progress slots could not be opened for the card");
                    None
                }
            }
        })
        .as_ref()
}

/// A slot for a new host list, or [`NONE`] (switch off, no board, slots
/// used up).
pub(crate) fn slot(device: &ID3D12Device) -> u32 {
    if mode() == 0 || ensure(device).is_none() {
        return NONE;
    }
    let s = NEXT.fetch_add(1, Ordering::Relaxed);
    if s >= SLOTS { NONE } else { s }
}

fn words(slot: u32) -> Option<*mut u32> {
    if slot == NONE {
        return None;
    }
    let b = board()?;
    Some((b.base + slot as usize * 16) as *mut u32)
}

/// The list of `slot` is opened for recording (made or reset: none of its
/// runs is on the card): both words back to [`UNSET`].
pub(crate) fn opened(slot: u32) {
    if let Some(p) = words(slot) {
        // SAFETY: the slot's two words, which the card is not writing now.
        unsafe {
            std::ptr::write_volatile(p, UNSET);
            std::ptr::write_volatile(p.add(1), UNSET);
        }
    }
}

/// Records into `list` the writes of `value` (a command's number, or
/// [`END`]) into the slot's words.
pub(crate) fn mark(list: &ID3D12GraphicsCommandList, slot: u32, value: u32) {
    if slot == NONE {
        return;
    }
    let Some(b) = board() else {
        return;
    };
    let Ok(list2) = list.cast::<ID3D12GraphicsCommandList2>() else {
        return;
    };
    let at = b.gpu + u64::from(slot) * 16;
    let params = [
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at,
            Value: value,
        },
        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + 4,
            Value: value,
        },
    ];
    let modes = [
        D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_IN,
        D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT,
    ];
    let count = if mode() == 2 { 2 } else { 1 };
    // SAFETY: an open list; the buffer lives for the process and starts
    // each submission in the common state, from which a buffer is promoted
    // to the copy destination this write needs.
    unsafe { list2.WriteBufferImmediate(count, params.as_ptr(), Some(modes.as_ptr())) };
}

/// The slot's (started, finished) words as the card left them.
pub(crate) fn read(slot: u32) -> Option<(u32, u32)> {
    let p = words(slot)?;
    // SAFETY: the slot's two words in our own memory.
    Some(unsafe {
        (
            std::ptr::read_volatile(p),
            std::ptr::read_volatile(p.add(1)),
        )
    })
}

/// Slots handed out whose list the card is still in, by their words:
/// started and not closed (mode 1), or not finished (mode 2).
pub(crate) fn busy_anywhere() -> usize {
    let n = NEXT.load(Ordering::Relaxed).min(SLOTS);
    (0..n)
        .filter_map(read)
        .filter(|&(s, f)| s != UNSET && if mode() == 2 { f != END } else { s != END })
        .count()
}
