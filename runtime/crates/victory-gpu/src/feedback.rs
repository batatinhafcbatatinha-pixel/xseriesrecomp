//! Which view heap slots the GPU really reaches (`VICTORY_TEXTURE_USE`).
//!
//! With the switch on, every shader translated stores a 1 (never an atomic) in a root UAV
//! (`victory_shader::emit::SLOT_TEXTURES`) for each resource slot it creates a
//! handle for, after the heap bound is applied (see `Shader::heap_handle_at`
//! there). The marks are a sighting, not a proof of use: a handle made in a
//! branch no lane takes still counts, so the answer errs toward "seen".
//!
//! Levels (the switch's value): 1 observes: the marks are read back once a
//! frame and counted in the line logged once a second. 2 lets residency use
//! them: each slot's last sighting is kept per view heap
//! (`HostHeap::note_gpu_seen`), and `crate::budget` (`VICTORY_TEXTURES=2`)
//! treats a texture no slot of which was seen for the grace window
//! ([`window`]: frames AND milliseconds) and that no draw's table showed
//! lately as idle, even if only shaders pick it by index (lowest residency
//! priority; a candidate to be evicted while the card is over its budget).
//! The grace window is fixed here; nothing is dropped from a draw at either
//! level.
//!
//! Buffers: three, in card memory (in PC memory every lane's store crossed
//! PCIe and a frame took 300-1800 ms): draws of frame `f` write buffer
//! `f % 3`; when frame `f` begins, the one written in frame `f - 2` is copied
//! to a read-back buffer by a list of our own on the host's queue and cleared
//! there from a buffer of zeros, and the copy that landed before is read (one
//! in the air at a time). A mark made while it is copied is lost or kept;
//! either way the slot is seen again in the next frames.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use victory_shader::emit::TEXTURE_SEEN_DWORDS;

/// Frames and milliseconds a slot unseen counts as idle after.
const GRACE_FRAMES: u64 = 120;
const GRACE_MS: u64 = 1500;

/// The grace window: (frames, milliseconds), both.
pub(crate) fn window() -> (u64, u64) {
    (GRACE_FRAMES, GRACE_MS)
}

/// Whether residency uses the sightings (the switch is 2).
pub(crate) fn residency_uses_it() -> bool {
    let level = victory_shader::emit::texture_use();
    level >= 2 || (level >= 1 && crate::usage::on())
}

static BEGAN: AtomicU64 = AtomicU64::new(0);

/// The moment ([`crate::host::moment`]) of the first read-back (0: none).
pub(crate) fn began() -> u64 {
    BEGAN.load(Relaxed)
}

/// Whether read-backs are going on (so an absent sighting means something
/// once the window has passed since [`began`]).
pub(crate) fn observing() -> bool {
    began() != 0
}

/// Everything on the card's side: the buffers shaders write, the zeros that
/// clear them, the read-back buffer the host reads and the list that moves
/// one to the other.
struct Card {
    /// Three buffers, in the unordered access state between our lists.
    vram: Vec<ID3D12Resource>,
    gpu: [u64; 3],
    zeros: ID3D12Resource,
    back: ID3D12Resource,
    data: *const u32,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
    /// The fence value of the copy in the air (0: none) and the last made.
    pending: u64,
    made: u64,
    /// Whether the buffers were brought to their state yet.
    primed: bool,
}

// SAFETY: D3D12 objects are free-threaded; the mapping of the read-back
// buffer lives as long as the buffer, and only this module's lock reads it.
unsafe impl Send for Card {}

struct State {
    card: Card,
    /// The frame `address` last rotated for.
    frame: u64,
    /// Since the last line.
    said: u64,
    reads: u64,
    slots: u64,
    most: u64,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// The frame and GPU address of the buffer draws write now (address 0: none).
static NOW: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];

fn make_card(host: &crate::host::Host) -> Option<Card> {
    let bytes = u64::from(TEXTURE_SEEN_DWORDS) * 4;
    let mut vram = Vec::new();
    let mut gpu = [0u64; 3];
    for (n, at) in gpu.iter_mut().enumerate() {
        let b = host.uav_buffer(bytes)?;
        crate::host::name(&b, || format!("texture use: slots seen by the GPU {n}"));
        // SAFETY: a live buffer.
        *at = unsafe { b.GetGPUVirtualAddress() };
        vram.push(b);
    }
    let zeros = host.uav_buffer(bytes)?;
    crate::host::name(&zeros, || "texture use: zeros".into());
    let back = host.read_back_buffer(bytes)?;
    crate::host::name(&back, || "texture use: read back".into());
    let mut mapped = std::ptr::null_mut();
    // SAFETY: a read-back buffer is mapped for reading, and stays so.
    unsafe { back.Map(0, None, Some(&mut mapped)) }.ok()?;
    // SAFETY: plain creation of our own list, allocator and fence.
    let (allocator, list, fence) = unsafe {
        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
        let list: ID3D12GraphicsCommandList =
            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
        list.Close().ok()?;
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
        (allocator, list, fence)
    };
    Some(Card { vram, gpu, zeros, back, data: mapped as *const u32, allocator, list, fence, pending: 0, made: 0, primed: false })
}

impl Card {
    /// Whether the copy in the air has landed.
    fn landed(&self) -> bool {
        // SAFETY: a plain query.
        let done = unsafe { self.fence.GetCompletedValue() };
        done >= self.pending
    }

    /// Records and runs on the host's queue (in order with the lists before
    /// it): buffer `n` goes to the read-back buffer, then is cleared from the
    /// zeros; it ends in the state shaders write it in.
    fn send(&mut self, host: &crate::host::Host, n: usize) -> windows::core::Result<()> {
        use crate::host::transition;
        const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let bytes = u64::from(TEXTURE_SEEN_DWORDS) * 4;
        // SAFETY: the last list of ours has run (`landed`): allocator and list are free.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            if !self.primed {
                let all: Vec<_> = self.vram.iter().map(|b| transition(b, D3D12_RESOURCE_STATE_COMMON, UAV)).collect();
                self.list.ResourceBarrier(&all);
                self.primed = true;
            }
            let b = &self.vram[n];
            self.list.ResourceBarrier(&[transition(b, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            self.list.CopyBufferRegion(&self.back, 0, b, 0, bytes);
            self.list.ResourceBarrier(&[transition(b, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
            self.list.CopyBufferRegion(b, 0, &self.zeros, 0, bytes);
            self.list.ResourceBarrier(&[transition(b, D3D12_RESOURCE_STATE_COPY_DEST, UAV)]);
            self.list.Close()?;
            host.queue().ExecuteCommandLists(&[Some(self.list.cast::<ID3D12CommandList>()?)]);
            self.made += 1;
            host.queue().Signal(&self.fence, self.made)?;
        }
        self.pending = self.made;
        Ok(())
    }
}

/// The GPU address of the buffer a draw recorded now binds (`SLOT_TEXTURES`),
/// rotating when the frame is new: the copy that landed is read, and the
/// buffer written in frame `f - 2` goes to the next copy.
pub(crate) fn address() -> Option<u64> {
    let frame = crate::frame::current();
    if NOW[0].load(Relaxed) == frame {
        return Some(NOW[1].load(Relaxed)).filter(|&a| a != 0);
    }
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let host = crate::host::host()?;
        let card = make_card(host)?;
        tracing::info!(
            "texture use (VICTORY_TEXTURE_USE={}): shaders note the view heap slots they reach in card memory, copied to the host once a frame; residency {} it",
            victory_shader::emit::texture_use(),
            if residency_uses_it() { "uses" } else { "does not use" }
        );
        *guard = Some(State { card, frame: u64::MAX, said: crate::host::coarse_ms(), reads: 0, slots: 0, most: 0 });
    }
    let s = guard.as_mut()?;
    if s.frame != frame {
        s.frame = frame;
        let host = crate::host::host()?;
        if s.card.pending != 0 && s.card.landed() {
            // SAFETY: the read-back mapping holds `TEXTURE_SEEN_DWORDS` dwords for good.
            let seen = unsafe { marked(s.card.data, TEXTURE_SEEN_DWORDS as usize) };
            s.card.pending = 0;
            if BEGAN.load(Relaxed) == 0 {
                BEGAN.store(crate::host::moment().max(1), Relaxed);
            }
            s.reads += 1;
            s.slots += seen.len() as u64;
            s.most = s.most.max(seen.len() as u64);
            if !seen.is_empty() {
                crate::descriptor::note_gpu_seen(&seen, crate::host::moment());
            }
            // `VICTORY_RESIDENCY=1`: counted per slot, for each resource's uses.
            crate::usage::note_seen_slots(&seen);
        }
        if s.card.pending == 0 {
            // (Draws of frame `f - 2` have gone to the queue; this buffer is next written at `f + 1`.)
            if let Err(e) = s.card.send(host, ((frame + 1) % 3) as usize) {
                tracing::warn!(error = %e, "texture use: no copy of the marks");
                s.card.pending = 0;
            }
        }
        let now = crate::host::coarse_ms();
        if now.saturating_sub(s.said) >= 1000 {
            s.said = now;
            line(s);
        }
    }
    let gpu = s.card.gpu[(frame % 3) as usize];
    NOW[1].store(gpu, Relaxed);
    NOW[0].store(frame, Relaxed);
    Some(gpu)
}

/// The slots marked in `len` dwords at `data` (a dword per slot, nonzero:
/// seen), in order. Read in pairs: most of the table is zeros.
///
/// # Safety
/// `data` must be valid for reads of `len` dwords.
unsafe fn marked(data: *const u32, len: usize) -> Vec<u32> {
    let mut out = Vec::new();
    for i in 0..len / 2 {
        // SAFETY: inside the `len` dwords, by the caller.
        let pair = unsafe { data.add(i * 2).cast::<u64>().read_unaligned() };
        if pair != 0 {
            for k in [i * 2, i * 2 + 1] {
                // SAFETY: as above.
                if unsafe { data.add(k).read() } != 0 {
                    out.push(k as u32);
                }
            }
        }
    }
    if len % 2 == 1 {
        // SAFETY: as above.
        if unsafe { data.add(len - 1).read() } != 0 {
            out.push(len as u32 - 1);
        }
    }
    out
}

fn line(s: &mut State) {
    let frames = s.reads.max(1) as f64;
    tracing::info!(
        "texture use (VICTORY_TEXTURE_USE={}): view heap slots seen by the GPU per frame {:.0} (the most {}), over {} frames",
        victory_shader::emit::texture_use(),
        s.slots as f64 / frames,
        s.most,
        s.reads,
    );
    s.reads = 0;
    s.slots = 0;
    s.most = 0;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marked_lists_nonzero_slots_in_order() {
        let mut words = vec![0u32; 9];
        words[0] = 1;
        words[3] = 1;
        words[4] = 7;
        words[8] = 1;
        // SAFETY: a vector of 9 dwords.
        assert_eq!(unsafe { marked(words.as_ptr(), words.len()) }, [0, 3, 4, 8]);
        words.fill(0);
        // SAFETY: as above.
        assert!(unsafe { marked(words.as_ptr(), words.len()) }.is_empty());
    }

    #[test]
    fn buffer_covers_the_whole_heap_index_range() {
        // A dword per slot, and the shader clamps its index to the table: no
        // store lands outside the buffer.
        assert_eq!(TEXTURE_SEEN_DWORDS, victory_shader::emit::SLOT_STRIDES_COUNT);
    }
}
