//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes of `buffer`, once asked.
    width: std::sync::OnceLock<u64>,
    pub(crate) buffer: ID3D12Resource,
    /// Where the CPU's side is; null while a copy with a card side has none
    /// ([`window_no_cpu`], [`buffer_no_cpu`]) until [`Shadow::give_cpu_side`].
    data: std::sync::atomic::AtomicPtr<u8>,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never).
    copied: Mutex<Vec<u64>>,
    // xseriesrecomp: VICTORY_PARTIAL_STAMP: per page that refreshes covered
    // only in part, which byte ranges are current and as of which asking.
    partial: Mutex<std::collections::HashMap<usize, Covered>>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Locked inside
    /// `copied`'s lock.
    ranged: Mutex<[(usize, usize, u64); 2]>,
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Counts the changes of `copied`, `ranged` and `pending`, which an
    /// answer of [`Shadow::nothing_new`] leans on (`VICTORY_REFRESH_STAMP`).
    changes: AtomicU64,
    /// The last yes of `nothing_new`: where, as of which epochs
    /// ([`crate::watch::stamp_epochs`]) and generation, and whether the blocks'
    /// bits alone gave it.
    stamp: Mutex<Stamp>,
    /// With `VICTORY_NOTHING_FAST`: the same, read without a lock.
    stamp_fast: FastStamp,
    /// The last yes of `nothing_new` under the global token
    /// ([`crate::watch::global_stamp_epochs`]): with `VICTORY_REFRESH_GLOBAL`
    /// a repeat can stop before the page-epoch scan, the journal and this
    /// copy's locks. The token names every write and landing, not just this
    /// copy's pages, so an unrelated one only makes the answer miss (and the
    /// old range check run); it never lets a stale yes through.
    stamp_global: FastStamp,
    /// `VICTORY_ADAPTIVE`: per 64 KiB block of title memory the copy holds
    /// (from its first), what the last proofs that the copy's bytes there
    /// are current leaned on: 1 + the block's change counter
    /// (`crate::watch::block_counter`) read before them, shifted up 16, and
    /// a bit per 4 KiB part they held whole. 0: nothing proved. A range is
    /// current while each of its blocks has its counter and its parts
    /// ([`Self::quiet_check`]): any range, with no walk, and a walk takes
    /// only the blocks that moved. Empty with the switch off.
    quiet_blocks: Box<[AtomicU64]>,
    /// Moved before entries of `quiet_blocks` are cleared (shader ranges
    /// declared, copy-back done, landings, the card's merged changes), so
    /// that a proof begun before puts nothing back ([`Self::quiet_store`]).
    quiet_clears: AtomicU64,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// The copy's bytes before the submission ran, for the ranges its
    /// shaders write (`pending`), each at its offset in the copy: what the
    /// GPU wrote differs. Room for the whole copy; only those ranges' bytes
    /// are set (and read).
    before: Mutex<Option<Vec<u8>>>,
    /// Held shared while pieces of the copy are landed (`crate::land`), each
    /// its own bytes of it on several threads, and alone while title bytes
    /// go in under shader writes ([`Shadow::merge_under_writes`]), which
    /// takes `before`'s lock too. Taken ahead of that one.
    merging: RwLock<()>,
    /// With snapshots kept ([`keeps`]): which 64 KiB pieces of the snapshot
    /// hold the copy's bytes as they are now, and whether the snapshot is
    /// counted in [`KEPT_BYTES`].
    kept: Mutex<(Vec<bool>, bool)>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not known yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// With `crate::inplace`: not a copy at all. `buffer` is placed in a
    /// heap opened on the title memory itself, so shaders read and write
    /// the title's own bytes and nothing is copied either way. The heap,
    /// and the bytes from the buffer's first byte to `start` (the heap
    /// begins on a 64 KiB line; a title buffer need not).
    place: Option<(Vec<windows::Win32::Graphics::Direct3D12::ID3D12Heap>, u64)>,
    /// With [`window_heat`]: the frames a window was asked for in since the
    /// last sweep, and its score (those frames, decayed by a quarter at each
    /// sweep); with `VICTORY_GPU_MEM` ([`gpu_mem_rank`]) the asks (binds)
    /// since the last sweep and their score, decayed the same way.
    heat: [AtomicU64; 4],
    /// A window whose card side is in the card's own memory.
    in_vram: bool,
    /// A window whose card side's bytes were taken off the room's count when
    /// it was let go for a hotter one ([`window_heat`]), not when it drops.
    card_given: std::sync::atomic::AtomicBool,
    /// With `crate::cardlife`: the first refresh takes the whole copy from
    /// title memory (a buffer reused from the free list holds another's
    /// bytes; a copy made again after a drop had them all).
    whole_first: std::sync::atomic::AtomicBool,
    /// What the bind census keeps of it (`crate::readcensus`).
    #[cfg(feature = "diagnostics")]
    census: crate::readcensus::Seen,
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU's side, in the PC's memory: what `data` maps. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    /// `None` with [`plain_cpu_side`]: then `plain` holds the bytes.
    staging: Option<ID3D12Resource>,
    /// With [`plain_cpu_side`]: the CPU's side as ordinary process memory,
    /// which no host buffer backs and `data` points into.
    #[allow(dead_code)] // held for what its drop lets go
    plain: std::sync::OnceLock<Plain>,
    /// The card side's bytes as they were when the submission's shaders
    /// started, in the card's memory too: made when shader writes are
    /// first declared for the copy, and compared with the card's side, on
    /// the card, after each submission that declares some.
    before: Mutex<Option<ID3D12Resource>>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// With `VICTORY_HASH_WRITTEN_ONLY`: bytes went up while no hash was
    /// recorded for them, so the hashes of `before` do not describe the card
    /// side. A compare must hash the whole copy before it trusts them.
    hash_stale: std::sync::atomic::AtomicBool,
    /// The copy itself, set once it is in an `Arc` ([`carded`]): put on
    /// [`TOUCHED`] when `touched` is set.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// With `crate::cardlife`: when it was last bound, and its priority.
    life: Life,
}

/// What `crate::cardlife` keeps of a card side: the frame it was last bound
/// in ([`Shadow::bound`]) and the residency tier it was last given (0: none
/// yet).
#[derive(Default)]
struct Life {
    bound: AtomicU64,
    tier: AtomicU8,
    /// Frames it was bound in since `crate::usage` last took them.
    frames: AtomicU64,
    /// With `crate::ram::idle`: when the CPU side was last needed (a
    /// `crate::host::moment`; 0: never), and how often it was taken and
    /// rebuilt.
    cpu_used: AtomicU64,
    cpu_returns: AtomicU8,
}

/// Whether the CPU's side of a copy that has two sides is ordinary process
/// memory instead of a buffer in the memory shared with the card
/// (`VICTORY_CARD_CPU_PLAIN=1`; off by default).
///
/// The CPU's side of a copy in the card's memory was a `shared_buffer`
/// (heap type custom, pool L0): every byte of it is PC memory pinned for the
/// card, besides the copy's bytes in the card's own memory, and with the
/// title's heaps and windows it stood at 4.8-5.8 GB while the PC had under
/// 1 GB free. Nothing on the card reads that side when the sends are taken
/// out of it by the CPU into memory of the submission's own
/// (`crate::host::send`, `VICTORY_SEND_OWN`), so it can be committed pages
/// the system may page out. The copy then has no `Card::staging`.
///
/// It assumes `VICTORY_SEND_OWN` is not 0 and the upload check
/// (`VICTORY_UPCOPY_CHECK`) is off: both read the buffer; with either the
/// switch does nothing. What can go wrong: the pages are committed on first
/// touch, so the commit charge of the process stays what it was while the
/// pinned part goes; a refresh that was fast over write-back mapped memory
/// is as fast over these pages; a failed allocation falls back to the
/// shared buffer.
pub(crate) fn plain_cpu_side() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_CARD_CPU_PLAIN").is_some_and(|v| v == "1")
            && crate::host::sends_own()
            && !crate::host::upcheck::on()
    })
}

/// Bytes alive of CPU sides that are ordinary memory ([`plain_cpu_side`]),
/// and how many there are.
pub(crate) static PLAIN_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Committed, zeroed process memory of `len` bytes, let go when dropped:
/// where it is, its bytes, whether its pages are committed now, and whether
/// they were decommitted while the copy lived (`crate::ram::idle`).
struct Plain(*mut u8, u64, std::sync::atomic::AtomicBool, std::sync::atomic::AtomicBool);

// SAFETY: plain memory with one owner; its users take turns as with a mapping.
unsafe impl Send for Plain {}
// SAFETY: as above.
unsafe impl Sync for Plain {}

impl Plain {
    /// Gives the pages back to the system, keeping the reservation so the
    /// final drop releases it once. No pointer into it may be read until
    /// [`Plain::recommit`]: the caller has the only use of it (a retired
    /// owner, or a live copy whose `data` it took first, at the sweep).
    fn decommit(&self) -> bool {
        if !self.2.load(Ordering::Acquire) {
            return true;
        }
        use windows_sys::Win32::System::Memory::{MEM_DECOMMIT, VirtualFree};
        // SAFETY: the caller has the only use of this allocation.
        if unsafe { VirtualFree(self.0.cast(), self.1.max(1) as usize, MEM_DECOMMIT) } == 0 {
            return false;
        }
        self.2.store(false, Ordering::Release);
        PLAIN_BYTES[0].fetch_sub(self.1, Ordering::Relaxed);
        victory_core::memory_census::note_commit(2, self.1, false);
        crate::mem_census::DECOMMITTED.fetch_add(self.1, Ordering::Relaxed);
        true
    }

    /// Commits the pages [`Plain::decommit`] gave back again, zeroed, at the
    /// same addresses.
    fn recommit(&self) -> bool {
        if self.2.load(Ordering::Acquire) {
            return true;
        }
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: our own reservation, whole.
        let at = unsafe { VirtualAlloc(self.0.cast(), self.1.max(1) as usize, MEM_COMMIT, PAGE_READWRITE) };
        if at.is_null() {
            return false;
        }
        self.2.store(true, Ordering::Release);
        PLAIN_BYTES[0].fetch_add(self.1, Ordering::Relaxed);
        victory_core::memory_census::note_commit(2, self.1, true);
        true
    }

    fn committed(&self) -> bool {
        self.2.load(Ordering::Acquire)
    }

    fn new(len: u64) -> Option<Plain> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: a plain allocation of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len.max(1) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        if at.is_null() {
            return None;
        }
        PLAIN_BYTES[0].fetch_add(len, Ordering::Relaxed);
        PLAIN_BYTES[1].fetch_add(1, Ordering::Relaxed);
        victory_core::memory_census::note_commit(2, len, true);
        crate::ram::owners::note(at as usize, len as usize, crate::ram::owners::Owner::CpuSides);
        Some(Plain(at.cast(), len, true.into(), false.into()))
    }
}

impl Drop for Plain {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        if self.committed() {
            PLAIN_BYTES[0].fetch_sub(self.1, Ordering::Relaxed);
            victory_core::memory_census::note_commit(2, self.1, false);
        } else if self.3.load(Ordering::Relaxed) {
            crate::ram::idle::back(self.1);
        }
        PLAIN_BYTES[1].fetch_sub(1, Ordering::Relaxed);
        crate::ram::owners::forget(self.0 as usize);
        // SAFETY: the allocation `new` made, whole.
        unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
    }
}

/// The CPU's side for a copy of `size` bytes that has two sides: its memory
/// and the buffer that backs it, if there is one. With [`plain_cpu_side`]
/// ordinary memory; else, or when that cannot be had, a shared buffer.
fn cpu_side(size: u64) -> Option<(*mut u8, Option<ID3D12Resource>, Option<Plain>)> {
    if plain_cpu_side()
        && let Some(plain) = Plain::new(size)
    {
        return Some((plain.0, None, Some(plain)));
    }
    let (buffer, data) = host()?.shared_buffer(size)?;
    Some((data, Some(buffer), None))
}

fn plain_cell(plain: Option<Plain>) -> std::sync::OnceLock<Plain> {
    let cell = std::sync::OnceLock::new();
    if let Some(plain) = plain {
        let _ = cell.set(plain);
    }
    cell
}

/// Whether a window of title memory with a card side keeps no CPU side at
/// all (`VICTORY_WINDOW_NO_CPU=1`; off unless exactly 1).
///
/// A window with a card side kept a second copy of its bytes as ordinary
/// memory (`VICTORY_CARD_CPU_PLAIN`), only to find what the title changed
/// since the last refresh (a dword compare against it) and to be the source
/// of the sends: about 1 GB committed and touched for the windows alone.
/// Shaders write none of them, so nothing is compared or fetched from it.
/// With the switch such a window has no CPU side: a refresh notes the pages
/// the write watch says the title wrote (4 KiB parts of the 64 KiB pages it
/// took before) as changed whole, a first fill all of what is asked, and
/// the sends read those ranges straight from title memory into the memory
/// of the submission (`host::send::take`), through the kernel's copy as
/// every read of title memory (a page that is not there reads as zeros).
///
/// What it assumes: `VICTORY_SEND_OWN` is not 0 and the upload check
/// (`VICTORY_UPCOPY_CHECK`) is off (with either the switch does nothing),
/// and a page the watch calls written has changed: the dword compare that
/// dropped bytes the title wrote with the same value is gone, so such
/// pages go up too. If shaders are declared to write the window after all
/// ([`Shadow::give_cpu_side`]), it gets its CPU side then, whole, from title
/// memory, and every byte goes up once more. What can go wrong: more bytes
/// up where the title writes a page and changes few dwords of it; a read of
/// title memory racing a title write sends a mix of old and new bytes of a
/// page, which the watch makes the next refresh send again; the pages the
/// title never wrote since its first copy are never sent again.
fn window_no_cpu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        (crate::ram::named("VICTORY_WINDOW_NO_CPU", crate::ram::idle_on) || crate::zerocopy::level() >= 2)
            && crate::host::sends_own()
            && !crate::host::upcheck::on()
    })
}

/// Whether a title buffer with a card side keeps no CPU side until shaders
/// are declared to write it (`VICTORY_BUFFER_NO_CPU=1`; off unless exactly 1).
///
/// As [`window_no_cpu`], for the copies of title buffers: most of the 1.5 GB
/// of their CPU sides belong to buffers shaders only read. The first
/// declaration of a shader write ([`Shadow::writing`], or a look at it for
/// the compare, [`Shadow::card_make_before`]) makes the CPU side
/// ([`Shadow::give_cpu_side`]): ordinary memory of the buffer's size,
/// filled whole from title memory on the submitting thread (the one
/// hitch: some 30 ms for 170 MB), and every byte goes up to the card once
/// more, as the compare needs the card side and the CPU side equal.
///
/// What it assumes is what [`window_no_cpu`] assumes. What can go wrong: a
/// buffer shaders write every frame pays the hitch once, and holds the
/// memory it would have held anyway; a failed allocation leaves the buffer
/// without CPU side and its declared writes are not compared (they stay on
/// the card, the title does not see them), said in the log once.
fn buffer_no_cpu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        (crate::ram::named("VICTORY_BUFFER_NO_CPU", crate::ram::idle_on) || crate::zerocopy::level() >= 2)
            && crate::host::sends_own()
            && !crate::host::upcheck::on()
    })
}

/// Whether the CPU's side of a window let go is given back to the system at
/// once (`VICTORY_CPU_DISCARD=1`; off unless exactly 1), not when the copy
/// is dropped, which waits for the submissions that may use it
/// (`VICTORY_BURY_LAG`, 16 to 64 of them). The pages are discarded
/// (`DiscardVirtualMemory`), which keeps the addresses valid: a thread that
/// still writes or reads a copy let go (the sends of a title copy,
/// [`send_copied`]) finds zeros or writes into fresh pages, and the memory
/// is freed with the copy later. The commit charge stays until then; the
/// RAM is free now.
fn cpu_discard() -> bool {
    crate::asked_for!("VICTORY_CPU_DISCARD") || crate::ram::trim("VICTORY_CPU_DISCARD")
}

/// Bytes sent up from title memory without a CPU side, and the ranges, and
/// the copies that were given a CPU side after all.
pub(crate) static NO_CPU: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP): `(16, 512)` MiB.
/// - `<= 12 GiB` (8–12 GB cards, whose WDDM budget is below 12 GiB): 16 MiB,
///   and 18% of the budget between 512 and 2048 MiB. At 512 an RTX 4070
///   SUPER (budget 11,229 MB) kept 592 MB of copies on the card and 5.7 GB in
///   the PC's memory, which its shaders read over the bus: the opening
///   cutscene's six heaviest compute passes took 42, 32, 27, 22, 19 and 19 ms
///   and the card was 97% busy at 3 fps; at 2048 (1,979 MB on the card) the
///   three heaviest took 0.19, 0.25 and 0.41 ms, all of the title's commands
///   27-44 ms a frame, and the release build ran gameplay at 21-25 fps
///   (2026-11-26, logs coolfox-20261126-134258 / -140021 / -140546).
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(4, 2048)` MiB.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so "before" twins (up to 2x)
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        (16, (budget_mb * 18 / 100).clamp(512, 2048))
    } else if budget_mb < TWENTY_GIB_MB {
        (4, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    let min_bytes = min_mb_override.unwrap_or(default_min_mb).saturating_mul(MIB).max(MIB);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 4 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        if card_all() {
            min_bytes = 0;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// The copies in the card's memory whose `touched` was set since
/// [`card_dirty`] last took them (a copy may be on it twice). Before, each
/// submission looked at every copy (some 3,900 in the first gameplay area,
/// about 28 submissions a frame) to find the few dozen with changes.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// `shadow`, just made with a card side, is noted among the copies in the
/// card's memory; the copies let go are dropped from the list once it has
/// doubled since that was last done.
fn carded(shadow: &Arc<Shadow>) {
    static KEPT: AtomicUsize = AtomicUsize::new(0);
    let Some(card) = &shadow.card else {
        return;
    };
    let _ = card.me.set(Arc::downgrade(shadow));
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.push(Arc::downgrade(shadow));
    if carded.len() >= 2 * KEPT.load(Ordering::Relaxed).max(1024) {
        carded.retain(|weak| weak.strong_count() > 0);
        KEPT.store(carded.len(), Ordering::Relaxed);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// For `crate::budget`: the card sides of buffers and of windows, bytes and
/// what can be given up. Windows go the coldest first. Buffer copies only
/// stop growing, unless `crate::cardlife` is on: then the free list and
/// the copies [`crate::cardlife::droppable`] can be given up
/// ([`card_life_pass`]).
pub(crate) fn budget_books() -> [crate::budget::State; 2] {
    let mut buffers = CARD_BYTES[0].load(Ordering::Relaxed) + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    let mut yieldable = 0;
    if crate::cardlife::on() {
        let free = free_list().bytes();
        let (frame, idle) = (crate::frame::current(), crate::budget::idle_frames());
        let cold: u64 = card_looks().iter().filter(|(l, _)| crate::cardlife::droppable(l, frame, idle)).map(|(l, _)| l.bytes).sum();
        buffers += free;
        yieldable = free + cold;
    }
    let windows = WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    [
        crate::budget::State { bytes: buffers, yieldable, uses: 0 },
        crate::budget::State { bytes: windows, yieldable: windows, uses: 0 },
    ]
}

/// With `crate::cardlife`: what its rules look at of each copy of a title
/// buffer with a card side in the card's memory, with the copy. Held here
/// too, so a copy only the table holds counts two.
fn card_looks() -> Vec<(crate::cardlife::Look, Arc<Shadow>)> {
    let carded: Vec<Arc<Shadow>> =
        CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect();
    carded
        .into_iter()
        .filter(|s| !s.window && !s.mapped && s.place.is_none())
        .filter_map(|s| {
            let card = s.card.as_ref()?;
            let look = crate::cardlife::Look {
                bound: card.life.bound.load(Ordering::Relaxed),
                bytes: card.size.max(s.width()),
                only_table: Arc::strong_count(&s) == 2,
                no_slot: crate::host::references(&s.buffer) == 1,
                writes_pending: s.writes_pending(),
                card_newer: crate::host::lazy_land::held_over(s.start as usize, s.len as usize),
            };
            Some((look, s))
        })
        .collect()
}

/// With `crate::cardlife`, once a second after `crate::budget::pass`, by
/// the thread that submits: what the budget asks buffers to give up comes
/// first from the free list, then from the coldest copies that hold
/// nothing title memory lacks (taken out of the table: the next use makes
/// the copy again); the free list is trimmed; card sides get the residency
/// priority of their use.
pub(crate) fn card_life_pass() {
    use crate::cardlife::{Tier, count};
    use windows::Win32::Graphics::Direct3D12::*;
    if !crate::cardlife::on() {
        return;
    }
    let (frame, idle) = (crate::frame::current(), crate::budget::idle_frames());
    let mut want = crate::budget::shed(crate::budget::Class::Buffer);
    let now_ms = crate::host::now_us() / 1000;
    let released = {
        let mut free = free_list();
        let (mut out, got) = if want > 0 { free.release(want) } else { (Vec::new(), 0) };
        want = want.saturating_sub(got);
        out.extend(free.trim(crate::cardlife::FREE_MOST, crate::cardlife::FREE_IDLE_MS, now_ms));
        out
    };
    count(crate::cardlife::RELEASED, released.len() as u64);
    for Freed(buffer, _) in released {
        // (Its last submissions may still run.)
        crate::host::retire_resource(buffer);
    }
    let looks = card_looks();
    let mut tiers = [0u64; 3];
    let mut change: [Vec<ID3D12Resource>; 3] = Default::default();
    for (l, s) in &looks {
        let Some(card) = &s.card else { continue };
        let t = crate::cardlife::tier(l.bound, frame, idle, !(l.only_table && l.no_slot));
        tiers[t as usize - 1] += l.bytes;
        let was = card.life.tier.swap(t as u8, Ordering::Relaxed);
        if was != t as u8 && !(was == 0 && t == Tier::Normal) {
            change[t as usize - 1].push(s.buffer.clone());
        }
    }
    let picked: Vec<(u64, usize)> = if want > 0 {
        let keyed: Vec<(crate::cardlife::Look, usize)> = looks.iter().enumerate().map(|(i, (l, _))| (*l, i)).collect();
        crate::cardlife::coldest(&keyed, frame, idle, want)
            .into_iter()
            .map(|i| (looks[i].1.start, Arc::as_ptr(&looks[i].1) as usize))
            .collect()
    } else {
        Vec::new()
    };
    drop(looks);
    // `VICTORY_RESIDENCY=1` gives the card sides their priorities itself
    // (`crate::usage`, by use per byte among all card resources).
    if !crate::usage::on() {
        for (set, priority) in change.iter().zip([D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_NORMAL, D3D12_RESIDENCY_PRIORITY_LOW]) {
            set_priority(&set.iter().collect::<Vec<_>>(), priority);
        }
    }
    let (lowered, free_bytes) = {
        let mut free = free_list();
        let mut lowered = Vec::new();
        free.each(|f| {
            if !f.1 {
                f.1 = true;
                lowered.push(f.0.clone());
            }
        });
        (lowered, free.bytes())
    };
    set_priority(&lowered.iter().collect::<Vec<_>>(), D3D12_RESIDENCY_PRIORITY_MINIMUM);
    for (i, b) in tiers.iter().enumerate() {
        crate::cardlife::TIER_BYTES[i].store(*b, Ordering::Relaxed);
    }
    crate::cardlife::TIER_BYTES[3].store(free_bytes, Ordering::Relaxed);
    // Builds without diagnostics have no memory line: the counts every ten seconds.
    #[cfg(not(feature = "diagnostics"))]
    {
        static LAST: AtomicU64 = AtomicU64::new(0);
        if now_ms >= LAST.load(Ordering::Relaxed) + 10_000 {
            LAST.store(now_ms, Ordering::Relaxed);
            tracing::info!("{}", crate::cardlife::line(card_free()));
        }
    }
    if picked.is_empty() {
        return;
    }
    // Looked at again under the table's lock: held by the table alone (a
    // list, a landing piece or a compare holds its own), viewed by no slot.
    // `found` hands out none taken here (the lock counts as a change).
    let gone: Vec<Arc<Shadow>> = {
        let mut map = buffers();
        let mut gone = Vec::new();
        for (start, ptr) in picked {
            for (_, entry) in map.range_mut(..=(start, usize::MAX)).rev().take(256) {
                let Some(s) = &entry.shadow else { continue };
                if Arc::as_ptr(s) as usize != ptr {
                    continue;
                }
                if Arc::strong_count(s) == 1 && crate::host::references(&s.buffer) == 1 {
                    gone.extend(entry.shadow.take());
                    entry.dropped = true;
                }
                break;
            }
        }
        gone
    };
    let bytes: u64 = gone.iter().map(|s| s.card.as_ref().map_or(0, |c| c.size.max(s.width()))).sum();
    count(crate::cardlife::DROPPED, gone.len() as u64);
    count(crate::cardlife::DROPPED_BYTES, bytes);
    if !gone.is_empty() {
        let n = gone.len();
        crate::host::trail(|| format!("sweep: {n} card copies of title buffers let go ({} KiB) for the VRAM budget", bytes >> 10));
    }
    for shadow in gone {
        crate::host::retire(shadow);
    }
}

/// For `crate::usage` (`VICTORY_RESIDENCY=1`): every card side of a title
/// buffer's copy with the frames it was bound in since the last pass (its
/// uses; each a use of all its bytes). Card sides only lose priority: a
/// submission prepared later copies into them without a list of the title's
/// naming them, so none is evicted.
pub(crate) fn residency_scan() -> Vec<crate::usage::Seen> {
    use windows::core::Interface;
    card_looks()
        .into_iter()
        .filter_map(|(l, s)| {
            let card = s.card.as_ref()?;
            let uses = card.life.frames.swap(0, Ordering::Relaxed);
            Some(crate::usage::Seen {
                key: s.buffer.as_raw() as usize,
                serial: 0,
                size: l.bytes,
                uses,
                bytes: uses.saturating_mul(l.bytes),
                last: l.bound,
                hold: crate::usage::Hold { held: true, last_use: l.bound, heap: false },
                pageable: s.buffer.cast().ok(),
            })
        })
        .collect()
}

/// For the memory line (`crate::cardlife`): the free list's buffers and bytes.
pub(crate) fn card_free() -> (usize, u64) {
    let free = free_list();
    (free.len(), free.bytes())
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed);
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// A buffer of `size` bytes in the card's memory for a title buffer's
/// copy, if the copy is to be there: [`cards`] is on, the size is within
/// [`card_limits`] and below 1 GiB (the compare counts in 32 bits), and the
/// host has what it takes (`Host::card_ready`).
fn card_for(size: u64) -> Option<ID3D12Resource> {
    let there = card_room_for(size);
    if there.is_some() || !card_all() || size >= 1 << 30 {
        return there;
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    CARD_BYTES[0].fetch_add(size, Ordering::Relaxed);
    Some(buffer)
}

/// Whether every title buffer's copy has two sides, however small
/// (`VICTORY_CARD_ALL=1`; off by default).
///
/// A copy with one side, in the PC's memory, is what the card reads while
/// our refreshes write it: a submission that is prepared changes it under
/// the ones in the air ahead of it. The title's CPU does not write what they
/// still read, but its own buffer copies are done by us at preparing
/// (`crate::host::send` has the order of those right for copies with two
/// sides), and so are the bytes put in beside shaders' writes.
fn card_all() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ALL").is_some_and(|v| v == "1"))
}

/// [`card_for`] in the card's own memory.
fn card_room_for(size: u64) -> Option<ID3D12Resource> {
    if !cards() {
        return None;
    }
    let (least, most) = card_limits();
    if size < least || size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    crate::ahead::want_card();
    // Only while the card has room: with this copy on it, a fifth of the
    // budget the system gives us must still be free. Copies are made when
    // the world loads, before the textures fill the card; the texture
    // queue's own rule (`resource::room`: nine tenths of the budget) counts
    // them, so the card's use stays where it was and the textures' share
    // shrinks by the copies' bytes, at most `card_limits`' second number.
    // (With `card_room_kept_on` the texture queue kept this copy's room
    // free, and the copy may go up to the queue's own line.)
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    if let Some([budget, used, ..]) = host.video_memory()
        && if crate::budget::on() {
            !crate::budget::admits(crate::budget::Class::Buffer, size)
        } else {
            used + size > budget / 100 * hundredths
        }
    {
        // Said, with the numbers it was decided by: run 193 made 31 copies
        // of 95 and no line named the others. The first 64, then every
        // 32nd.
        let n = CARD_REFUSED[0].fetch_add(1, Ordering::Relaxed) + 1;
        let bytes = CARD_REFUSED[1].fetch_add(size, Ordering::Relaxed) + size;
        if n <= 64 || n.is_multiple_of(32) {
            tracing::info!(
                "no card copy for a title buffer of {} KiB: the card has {} MB in use of a budget of {} MB and a copy is made up to \
                 {} MB; the copies made hold {} MB of at most {} MB; {} buffers turned down so far ({} MB), frame {}",
                size >> 10,
                used >> 20,
                budget >> 20,
                (budget / 100 * hundredths) >> 20,
                CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
                most >> 20,
                n,
                bytes >> 20,
                crate::frame::current()
            );
        }
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    // With `crate::cardlife`: one let go by another copy, if one fits.
    if let Some(buffer) = card_reused(size) {
        return Some(buffer);
    }
    // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
    let ahead = if size == crate::ahead::SIZE { crate::ahead::card() } else { None };
    let buffer = ahead.or_else(|| host.uav_buffer(size));
    if buffer.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// A card buffer let go by a copy, kept for the next of its size class
/// (`crate::cardlife`), and whether it was given the lowest priority.
struct Freed(ID3D12Resource, bool);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Freed {}

/// The free list of card buffers (`crate::cardlife`).
static FREE: Mutex<crate::cardlife::FreeList<Freed>> = Mutex::new(crate::cardlife::FreeList::new());

fn free_list() -> std::sync::MutexGuard<'static, crate::cardlife::FreeList<Freed>> {
    FREE.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// Whether the card buffer [`card_room_for`] gave last on this thread
    /// came from the free list ([`card_reused`]): read by [`lookup`].
    static REUSED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// With `crate::cardlife`: a card buffer of the free list for a copy of
/// `size` bytes (whose bytes the caller counted already; the slack of a
/// bigger one is counted here too), at the normal priority again.
fn card_reused(size: u64) -> Option<ID3D12Resource> {
    if !crate::cardlife::on() {
        return None;
    }
    let finished = crate::host::submissions().1;
    let got = free_list().take(size, finished);
    let Some((Freed(buffer, lowered), bytes)) = got else {
        crate::cardlife::count(crate::cardlife::MISSES, 1);
        return None;
    };
    crate::cardlife::count(crate::cardlife::HITS, 1);
    if bytes > size {
        CARD_BYTES[0].fetch_add(bytes - size, Ordering::Relaxed);
    }
    if lowered {
        set_priority(&[&buffer], windows::Win32::Graphics::Direct3D12::D3D12_RESIDENCY_PRIORITY_NORMAL);
    }
    REUSED.with(|r| r.set(true));
    Some(buffer)
}

/// `buffers` get residency priority `priority`.
fn set_priority(buffers: &[&ID3D12Resource], priority: windows::Win32::Graphics::Direct3D12::D3D12_RESIDENCY_PRIORITY) {
    use windows::Win32::Graphics::Direct3D12::{ID3D12Device1, ID3D12Pageable};
    use windows::core::Interface;
    if buffers.is_empty() {
        return;
    }
    let Some(device) = host().and_then(|h| h.device.cast::<ID3D12Device1>().ok()) else {
        return;
    };
    let set: Vec<Option<ID3D12Pageable>> = buffers.iter().map(|b| b.cast::<ID3D12Pageable>().ok()).filter(Option::is_some).collect();
    let priorities = vec![priority; set.len()];
    // SAFETY: live pageables and as many priorities.
    if let Err(e) = unsafe { device.SetResidencyPriority(set.len() as u32, set.as_ptr(), priorities.as_ptr()) } {
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| tracing::warn!(error = %e, "card copy residency priorities refused"));
    }
}

/// A copy with a card side goes (`Drop`): with `crate::cardlife`, its card
/// buffer of `width` bytes is kept in the free list if nothing else holds
/// it and it is in the card's own memory (not a side `card_all` put in the
/// PC's), until the submissions sent so far have finished.
fn pool_card(buffer: &ID3D12Resource, width: u64) {
    use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT};
    if crate::host::references(buffer) != 1 || width == 0 || width >= 1 << 30 {
        return;
    }
    // While buffers give up bytes for the budget, what goes is released.
    if crate::budget::shed(crate::budget::Class::Buffer) > 0 {
        return;
    }
    let mut props = D3D12_HEAP_PROPERTIES::default();
    let mut flags = D3D12_HEAP_FLAGS::default();
    // SAFETY: a plain query of a live buffer.
    if unsafe { buffer.GetHeapProperties(Some(&mut props), Some(&mut flags)) }.is_err() || props.Type != D3D12_HEAP_TYPE_DEFAULT {
        return;
    }
    let after = crate::host::sent_so_far();
    let put = free_list().put(Freed(buffer.clone(), false), width, after, crate::host::now_us() / 1000, crate::cardlife::FREE_MOST);
    match put {
        Ok(()) => crate::cardlife::count(crate::cardlife::PUT, 1),
        Err(freed) => {
            crate::cardlife::count(crate::cardlife::RELEASED, 1);
            drop(freed);
        }
    }
}

/// Whether [`card_room_for`] would give a copy of `size` bytes a buffer
/// in the card's memory now (asked without taking it).
fn card_has_room(size: u64) -> bool {
    if !cards() {
        return false;
    }
    let (least, most) = card_limits();
    let Some(host) = host() else { return false };
    let hundredths = if card_room_kept_on() { 97 } else { 80 };
    (least..1 << 30).contains(&size)
        && host.card_ready()
        && host.video_memory().is_none_or(|[budget, used, ..]| used + size <= budget / 100 * hundredths)
        && CARD_BYTES[0].load(Ordering::Relaxed) + size <= most
}

/// Whether [`window_room_for`] would give a window of `size` bytes at
/// `start` a buffer in the card's memory now (asked without taking it).
fn window_card_room(start: u64, size: u64) -> bool {
    let most = window_card_most();
    if most == 0 || !cards() {
        return false;
    }
    let used = WINDOW_CARD_BYTES.load(Ordering::Relaxed);
    if window_heat() && used + size > most / 4 * 3 && !hot_memory(start, size) {
        return false;
    }
    let Some(host) = host() else { return false };
    host.card_ready()
        && (windows_over_full() || host.video_memory().is_none_or(|[budget, used, ..]| used + size <= budget / 10 * 8))
        && used + size <= most
}

/// The most bytes of windows outside buffers whose copies go to the card's
/// memory (`VICTORY_CARD_WINDOWS_MB`; 0, the default, none).
///
/// Windows are two thirds of the PC memory the card shares (run 104: 861
/// windows, 3,552 MB of 5,400), and every draw that takes vertices, indices
/// or constants from the title's own allocator reads them over the bus.
/// Shaders write none of them (run 91: "0.0 MB compared in 0 ranges of
/// windows"), so a window on the card needs only what a card copy has
/// already: the CPU's side takes title memory as before, and what changed
/// in it goes up before each submission. No hashes, no compare, no fetch,
/// unless a shader does declare a write to it one day.
///
/// A window goes to the card while there is room under this number and
/// while a fifth of the card's budget is free, as title buffers do
/// (`card_for`): textures keep their room, and once they have filled the
/// card later windows stay where they are. The CPU's side stays in the PC's
/// memory, so the memory shared with the card does not shrink by this
/// alone; what moves is what shaders read.
///
/// Unset, it follows the card's budget ([`default_window_card_mb`]).
fn window_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let asked = std::env::var("VICTORY_CARD_WINDOWS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let budget = || crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let size = || crate::host::host().and_then(|h| h.card_size());
        let mb = asked.unwrap_or_else(|| default_window_card_mb(budget(), size()));
        tracing::info!(window_card_mb = mb, asked = asked.is_some(), "card room for windows");
        mb << 20
    })
}

/// The default of [`window_card_most`], in MiB, from the card's budget in
/// bytes: none when it is not known; 9% of it, at most 1024 MiB, from 8 GiB
/// on. 1024 on an RTX 4070 SUPER (budget 11,229 MB), with the copies of title
/// buffers at 2048 ([`default_card_limits_mb`]), moved the reads of the
/// title's allocator off the bus: the release build's gameplay went from
/// 3 to 21-25 fps (2026-11-26, log coolfox-20261126-140546).
///
/// Whether the card counts as one of 8 GB or more is read from its size, not
/// its budget: the system always keeps part of the card for the desktop and
/// other programs, so an 8 GB card's budget is about 7.1 GB and the budget
/// alone took every 8 GB card for a smaller one (2026-11-28).
fn default_window_card_mb(local_vram_budget: Option<u64>, card_size: Option<u64>) -> u64 {
    let big = card_size.map_or(local_vram_budget.is_some_and(|b| b >> 20 >= 8 * 1024), |s| s >> 20 >= 7 * 1024 + 512);
    match local_vram_budget.map(|b| b >> 20) {
        Some(mb) if big => (mb * 9 / 100).min(1024),
        _ => 0,
    }
}

/// Whether windows go to the card's memory up to [`window_card_most`] even
/// when the card is over four fifths of its budget (`VICTORY_CARD_WINDOWS_FULL=1`;
/// off by default). On a card whose budget the title's textures fill (an
/// 8 GB card, 2026-11-28) no window ever got there: the windows shaders read
/// by address stayed in the PC's memory, read across the bus every frame
/// (runs 431-432: ~1.2 GB of windows bound a frame, 3.7 GB/s over PCIe).
/// With it the system's memory manager decides what of the card's memory
/// moves to the PC's when the budget is passed, which it does by recent use.
fn windows_over_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_WINDOWS_FULL").is_some_and(|v| v == "1"))
}

/// Bytes alive of windows' card sides ([`window_card_most`]).
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer in the card's memory for a window of `size` bytes, if it is to
/// be there ([`window_card_most`]).
/// The buffer, and whether it is in the card's own memory.
fn window_card_for(start: u64, size: u64) -> Option<(ID3D12Resource, bool)> {
    let there = window_room_for(start, size);
    if there.is_some() || !windows_own() || !cards() {
        return there.map(|buffer| (buffer, true));
    }
    // Two sides all the same, the card's in the PC's memory.
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    let (buffer, _) = host.shared_buffer(size)?;
    WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed);
    Some((buffer, false))
}

/// The most bytes of windows outside buffers that lie in the card's memory
/// and are filled by the CPU through the bus (`VICTORY_WINDOWS_BAR_MB`; 0, the
/// default, none): one buffer (`D3D12_HEAP_TYPE_GPU_UPLOAD`), no CPU's side, no
/// copy to send and no list of changes, unlike [`window_card_most`]. The CPU
/// only writes them, as no shader is declared to write a window; if one were,
/// its snapshot and compare would read through the bus, right but slow. In a
/// captured frame the lists take 26 ms of the card instead of 29, the frame 32
/// instead of 36; filling them costs the CPU what it did.
///
/// Windows go there while a fifth of the card's budget is free, as with
/// [`window_room_for`], which this comes before.
fn window_mapped_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_WINDOWS_BAR_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) << 20
    })
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

/// A buffer for a window of `size` bytes in card memory the CPU maps, if it is
/// to be there ([`window_mapped_most`]).
fn window_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let most = window_mapped_most();
    if most == 0 {
        return None;
    }
    let host = host()?;
    if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_MAPPED_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        WINDOW_MAPPED_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether windows outside buffers have two sides too, so that submissions
/// in the air read the bytes they were prepared with (`VICTORY_WINDOWS_OWN=1`;
/// off by default: it takes the windows' bytes again, 3.3 GB in capture
/// replay2, and what changes in them under submissions in the air is what the
/// title's CPU writes, which it does not while they read it).
fn windows_own() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOWS_OWN").is_some_and(|v| v == "1"))
}

/// [`window_card_for`] in the card's own memory.
fn window_room_for(start: u64, size: u64) -> Option<ID3D12Resource> {
    let most = window_card_most();
    if most == 0 || !cards() {
        return None;
    }
    // With `window_heat`: the last quarter of the room is for windows of
    // memory that draws have asked for often.
    if window_heat()
        && WINDOW_CARD_BYTES.load(Ordering::Relaxed) + size > most / 4 * 3
        && !hot_memory(start, size)
    {
        return None;
    }
    let host = host()?;
    if !host.card_ready() {
        return None;
    }
    if crate::budget::on() {
        if !crate::budget::admits(crate::budget::Class::Window, size) {
            return None;
        }
    } else if !windows_over_full()
        && let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if WINDOW_CARD_BYTES.fetch_add(size, Ordering::Relaxed) + size > most {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let buffer = host.uav_buffer(size);
    if buffer.is_none() {
        WINDOW_CARD_BYTES.fetch_sub(size, Ordering::Relaxed);
    }
    buffer
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, Vec<(usize, usize)>)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, joined(ranges));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => *all = joined([std::mem::take(all), ranges].concat()),
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, Vec<(usize, usize)>)> {
    let mut out: Vec<(Arc<Shadow>, Vec<(usize, usize)>)> = Vec::new();
    let mut touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    touched.sort_unstable_by_key(|weak| weak.as_ptr() as usize);
    touched.dedup_by(|a, b| a.ptr_eq(b));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = joined(std::mem::take(&mut *dirty));
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, ranges.clone());
                }
                ranges
            })
            .unwrap_or_default();
        if !ranges.is_empty() {
            out.push((shadow, ranges));
        }
    }
    out
}

/// Diagnostics (`crate::host::upcheck`, nothing in the air): copies whose
/// pages the write watch and the guards hold for unchanged since they were
/// taken, compared with title memory, `most` bytes a call in turn. `say` gets
/// the copy, the title address of a page that is not the same, the words that
/// differ and the first of them (its address, the copy's value, title
/// memory's). Returns the bytes compared.
pub(crate) fn stale_pages(most: usize, say: &mut dyn FnMut(&Shadow, usize, usize, (usize, u32, u32))) -> usize {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut all: Vec<Arc<Shadow>> = buffers_read().values().filter_map(|e| e.shadow.clone()).collect();
    all.extend(LOOSE.write().unwrap_or_else(|e| e.into_inner()).values().cloned());
    all.retain(|s| s.place.is_none() && !s.cpu_less() && s.watched.load(Ordering::Relaxed) == 1);
    all.sort_by_key(|s| s.id);
    let next = NEXT.load(Ordering::Relaxed);
    let turn = all.partition_point(|s| s.id < next);
    let mut done = 0;
    let mut title = vec![0u8; PAGE];
    for shadow in all[turn..].iter().chain(&all[..turn]) {
        if done >= most {
            NEXT.store(shadow.id, Ordering::Relaxed);
            break;
        }
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        // (What it finds written stays noted for the next refresh.)
        let Some((_, written)) = crate::watch::writes(start, end, true) else {
            continue;
        };
        let written: std::collections::HashMap<usize, u64> = written.into_iter().collect();
        let copied = shadow.copied.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for (i, &at) in copied.iter().enumerate() {
            let page = start / PAGE + i;
            if at == 0 || written.get(&page).is_some_and(|&w| w > at) {
                continue;
            }
            let (lo, hi) = ((page * PAGE).max(start), ((page + 1) * PAGE).min(end));
            let title = &mut title[..hi - lo];
            if !crate::host::read_into(lo as *const u8, title) {
                continue;
            }
            done += hi - lo;
            // SAFETY: inside the mapping; nothing is in the air and the
            // submission lock is held.
            let held = unsafe { std::slice::from_raw_parts(shadow.cpu().add(lo - start).cast_const(), hi - lo) };
            if held == title {
                continue;
            }
            let word = |b: &[u8], k: usize| u32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            let differ: Vec<usize> = (0..(hi - lo) & !3).step_by(4).filter(|&k| word(held, k) != word(title, k)).collect();
            // Written meanwhile: not stale, and the next refresh sees it.
            let again = crate::watch::writes(lo, hi, true).is_none_or(|(_, w)| w.iter().any(|&(p, w)| p == page && w > at));
            if let Some(&k) = differ.first()
                && !again
            {
                say(shadow, lo, differ.len(), (lo + k, word(held, k), word(title, k)));
            }
        }
    }
    done
}

/// Copies of memory (from, to, bytes: apart), on several threads if they are
/// many.
pub(crate) fn copy_all(copies: Vec<(usize, usize, usize)>) {
    let bytes: usize = copies.iter().map(|c| c.2).sum();
    if bytes > 4 << 20 {
        wide(copy_jobs(copies));
        return;
    }
    for (src, dst, len) in copies {
        // SAFETY: the caller's ranges.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
    }
}

/// [`copy_all`] without the byte threshold (`VICTORY_SEND_WIDE=1`): a
/// submission's send ranges are few enough, and many enough across
/// submissions, that one below 4 MiB would otherwise keep the submitting
/// thread copying while other threads are free. [`wide`] runs job sets of
/// fewer than two on this thread, so no helpers wake for a small send. It
/// assumes the ranges do not overlap: they are pieces of the mapped
/// submission memory, written once each. If two ranges did overlap, two
/// threads could write one byte at once and the card would see a mix.
pub(crate) fn copy_wide_runs(copies: Vec<(usize, usize, usize)>) {
    wide(copy_jobs(copies));
}

/// A title buffer copy was done on the CPU into `[dst, dst + len)`: all of it
/// goes up to the copies in the card's memory that hold it, whether their
/// CPU side held the same before or not. Left out is what shaders in the air
/// may be writing (such a copy waits for them, or is done on the card).
pub(crate) fn send_copied(dst: usize, len: usize) {
    for shadow in carded_copies() {
        let (start, end) = (shadow.start as usize, (shadow.start + shadow.len) as usize);
        let (from, to) = (dst.max(start), (dst + len).min(end));
        if from >= to {
            continue;
        }
        let busy: Vec<(usize, usize)> =
            shadow.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, b)| a < to && b > from).collect();
        for (a, b) in outside(from, to, busy) {
            shadow.copy(a, b);
        }
    }
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Whether [`joined`] may leave ranges that already stand in order alone
/// instead of sorting them (`VICTORY_CARD_DIRTY_ORDERED=1`; off: sort).
///
/// A copy's dirty ranges are recorded in the order its refreshes come, tens
/// of thousands in a few stretches one behind another. This checks that the
/// starts do not go backwards (a walk of the ranges) and sorts only when
/// they do. It assumes that a start that never goes backwards needs no
/// sort: the joiner merges by the last range's end, so ends out of order
/// still join correctly. If a reflection of a page were ever recorded with
/// its start before the previous one's but after it in address order, it
/// would be left in the wrong place: ranges would come out of order and a
/// send of them could miss bytes or write an older byte over a newer one.
#[inline(never)]
fn card_dirty_ordered() -> bool {
    crate::asked_for!("VICTORY_CARD_DIRTY_ORDERED")
}

/// Whether the starts of `ranges` never go backwards, so that a sort would
/// only walk them (`VICTORY_CARD_DIRTY_ORDERED`).
fn ordered(ranges: &[(usize, usize)]) -> bool {
    ranges.windows(2).all(|w| w[0].0 <= w[1].0)
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    if !card_dirty_ordered() || !ordered(&ranges) {
        ranges.sort();
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (from, to) in ranges {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// Runs of pieces to hash again (`Host::card_before`), those that overlap
/// or touch as one, in order: every piece of `runs` is in the result once
/// and no other piece is. Ranges sent up lie close together (514 a frame
/// for 87 MB in run 102), and each had a pass of its own over its pieces,
/// so a piece that held several ranges was hashed once for each.
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_span_of, joined, joined_piece_runs, ordered};

    /// A walk that finds ordered dirty ranges need not sort them; ends out
    /// of order still join by the starts, and starts out of order still sort.
    #[test]
    fn ordered_dirty_ranges_need_no_sort() {
        assert!(ordered(&[(0, 4), (4, 6), (10, 20)]));
        assert!(!ordered(&[(4, 6), (0, 4)]));
        assert_eq!(joined(vec![(0, 4), (4, 6), (10, 20)]), [(0, 6), (10, 20)]);
        assert_eq!(joined(vec![(0, 100), (10, 20), (200, 300)]), [(0, 100), (200, 300)]);
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20)]), [(0, 6), (8, 20)]);
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; off by default; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2") && !keeps())
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, merge_piece, outside};

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

/// `VICTORY_CPU_DECOMMIT=1` releases commit of exclusively owned retired
/// loose copies immediately, instead of retaining CPU pages until burial.
/// OFF by default. Live copies are never touched. A stale pointer outside
/// the ownership contract would fault; a card-side copy stays retired normally.
fn cpu_decommit() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::ram::trim("VICTORY_CPU_DECOMMIT"))
}

/// `VICTORY_SNAPSHOT_CAP=1` limits unused snapshot storage to 128 MiB,
/// including the largest buffer (normally exempt from the 512 MiB cap).
/// OFF by default. Only returned scratch is freed; every later snapshot
/// is populated again. No picture change is expected; allocation churn
/// can slow frames or expose allocation failure under pressure.
fn snapshot_cap() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SNAPSHOT_CAP").is_some_and(|v| v == "1"))
}

fn cap_snapshots(pool: &mut Vec<Vec<u8>>, limit: usize) -> Vec<Vec<u8>> {
    let mut total = 0usize;
    let mut gone = Vec::new();
    let mut i = 0;
    while i < pool.len() {
        let bytes = pool[i].capacity();
        if bytes > limit.saturating_sub(total) {
            gone.push(pool.remove(i));
        } else {
            total += bytes;
            i += 1;
        }
    }
    gone
}

/// Snapshot memory kept for reuse (already touched, so no page faults).
static POOL: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

/// An empty buffer with room for `n` bytes, from the pool if it has one
/// of about that size: a small copy's snapshot took the 174 MB buffer kept
/// for the big heap's, which then got another, until eight of them were
/// reserved (1.4 GB in run 24).
fn pooled(n: usize) -> Vec<u8> {
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    let most = n.saturating_mul(4).max(1 << 20);
    let fit = pool
        .iter()
        .enumerate()
        .filter(|(_, v)| v.capacity() >= n && v.capacity() <= most)
        .min_by_key(|(_, v)| v.capacity())
        .map(|(i, _)| i);
    let mut v = match fit {
        Some(i) => pool.swap_remove(i),
        None => {
            if crate::ram::structural() {
                SNAPSHOT_DECAY[2].fetch_add(1, Ordering::Relaxed);
                SNAPSHOT_DECAY[3].fetch_add(n as u64, Ordering::Relaxed);
            }
            Vec::with_capacity(n)
        }
    };
    if crate::ram::structural() {
        // Taken: not idle (`snapshot_decay`).
        let at = v.as_ptr() as usize;
        IDLE.lock().unwrap_or_else(|e| e.into_inner()).retain(|m| m.0 != at);
    }
    v.clear();
    v
}

/// `VICTORY_RAM=2`: snapshot buffers the pool held through
/// [`SNAPSHOT_IDLE_PASSES`] decay passes without anyone taking them, by
/// address, with the passes seen. Locked after `POOL`.
static IDLE: Mutex<Vec<(usize, u8)>> = Mutex::new(Vec::new());
/// Decay passes a buffer must sit through untaken before it goes (each
/// some 5 s apart, from the memory census thread).
const SNAPSHOT_IDLE_PASSES: u8 = 2;
/// Snapshot pool decay: passes, bytes given back, snapshots made fresh
/// since (no buffer in the pool fit: what a decay can cost), their bytes.
pub(crate) static SNAPSHOT_DECAY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The buffers of `pool` that sat in it through `passes` passes untaken
/// (pure, tested): taken out; `marked` follows what is left.
fn idle_out(pool: &mut Vec<Vec<u8>>, marked: &mut Vec<(usize, u8)>, passes: u8) -> Vec<Vec<u8>> {
    let seen = |at: usize, marked: &[(usize, u8)]| marked.iter().find(|m| m.0 == at).map_or(0, |m| m.1);
    let mut next: Vec<(usize, u8)> = Vec::with_capacity(pool.len());
    let mut gone = Vec::new();
    let mut i = 0;
    while i < pool.len() {
        let at = pool[i].as_ptr() as usize;
        let n = seen(at, marked) + 1;
        if n >= passes {
            gone.push(pool.remove(i));
        } else {
            next.push((at, n));
            i += 1;
        }
    }
    *marked = next;
    gone
}

/// `VICTORY_RAM=2`, from the census thread: snapshot buffers idle in the
/// pool for [`SNAPSHOT_IDLE_PASSES`] passes go back to the kernel (the pool
/// keeps up to 512 MiB and 1024 buffers, sized by the busiest moment, and
/// never let them go). The bytes given back.
pub(crate) fn snapshot_decay() -> u64 {
    let gone = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut marked = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        idle_out(&mut pool, &mut marked, SNAPSHOT_IDLE_PASSES)
    };
    let bytes: u64 = gone.iter().map(|v| v.capacity() as u64).sum();
    SNAPSHOT_DECAY[0].fetch_add(1, Ordering::Relaxed);
    SNAPSHOT_DECAY[1].fetch_add(bytes, Ordering::Relaxed);
    // (Given back without the locks.)
    drop(gone);
    bytes
}

/// The snapshot pool's buffers (address, capacity), for the census.
pub(crate) fn snapshot_buffers() -> Vec<(usize, usize)> {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|v| (v.as_ptr() as usize, v.capacity())).collect()
}

/// The snapshot pool's bytes now.
pub(crate) fn snapshot_pool_bytes() -> u64 {
    POOL.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|v| v.capacity() as u64).sum()
}

/// How many snapshot buffers are kept (`VICTORY_SNAPSHOT_POOL`; `8`: as
/// before).
///
/// A frame gives some 330 ranges of copies in the PC's memory to shaders, and
/// most are of copies of their own; with two or three frames in the air eight
/// buffers were the eight largest, and every other snapshot was memory fresh
/// from the kernel and given back to it: 11 % of the submitting thread in the
/// opening (profile cpu-1: `NtAllocateVirtualMemory` under
/// [`Shadow::writing`]), and the page faults of filling it.
fn snapshots_kept() -> usize {
    static MOST: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| std::env::var("VICTORY_SNAPSHOT_POOL").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(1024))
}

/// Returns a snapshot buffer to the pool: at most [`snapshots_kept`] kept,
/// the largest, and of those the largest one and the next ones up to `KEPT`
/// bytes in all.
fn give_back(v: Vec<u8>) {
    const KEPT: usize = 512 << 20;
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    pool.sort_by_key(|v| std::cmp::Reverse(v.capacity()));
    let (mut kept, mut total) = (0, 0usize);
    for v in pool.iter().take(snapshots_kept()) {
        total = total.saturating_add(v.capacity());
        if kept > 0 && total > KEPT {
            break;
        }
        kept += 1;
    }
    // (Given back to the kernel without the lock: milliseconds.)
    let mut gone = pool.split_off(kept);
    if snapshot_cap() {
        let extra = cap_snapshots(&mut pool, 128 << 20);
        crate::mem_census::SNAPSHOT_FREED.fetch_add(extra.iter().map(|v| v.capacity() as u64).sum(), Ordering::Relaxed);
        gone.extend(extra);
    }
    drop(pool);
    drop(gone);
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Cut backwards to a piece boundary inside the span being scanned. The
/// first cut of a span that does not start on a piece is the span's start:
/// subtracting its offset into the piece would run below it (and wrap).
fn scan_boundary(start: usize, from: usize, at: usize) -> usize {
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, first_difference, last_difference, scan_boundary};

    #[test]
    fn unaligned_parallel_scan_covers_the_first_piece() {
        let span = 48 << 20;
        for start in [0, 1, 31, PIECE - 1] {
            for from in [0, 1, 31, PIECE - 1, PIECE + 3] {
                let end = from + span;
                let cuts = [
                    scan_boundary(start, from, from),
                    scan_boundary(start, from, from + span / 3),
                    scan_boundary(start, from, from + 2 * span / 3),
                    end,
                ];
                assert_eq!(cuts[0], from);
                assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!((start + cuts[1]) % PIECE, 0);
                assert_eq!((start + cuts[2]) % PIECE, 0);
            }
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

/// Whether the snapshots of a submission's shader-written ranges, and the
/// compare that finds what the shaders wrote, run on several threads
/// across ranges (`VICTORY_WIDE_BACK=1`; off by default).
///
/// Both ran range by range on the submitting thread, a range on several
/// threads only if it was 16 MiB or more. The ranges left on the CPU's side
/// since the big buffers went to the card are small and many: in run 86,
/// 7,024 declared ranges a frame, 375 MB of them compared after the card
/// ran in 563 pieces of work, none of 16 MiB: 51 ms a frame of snapshots
/// and 35 ms of comparing, one thread, bound by one core's memory speed.
///
/// With the switch a submission's snapshots are noted as it is prepared
/// and taken together when its refreshes are done, just before it goes to
/// the card ([`take_snapshots`]), and the compares of everything declared
/// run together after the card ([`find_all`]), both cut into pieces of
/// work of about 1 MiB for a few threads that are kept ([`wide`]). The
/// bytes taken and the bytes compared are the same ones: a range's bytes
/// cannot change between the moment it is declared and the end of the
/// preparing (a declared range is left alone by every refresh, the title's
/// own copies write title memory and not the copy, and the card runs the
/// lists only afterwards).
pub(crate) fn wide_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default; `VICTORY_WIDE_BACK=0` turns it off.
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_BACK").is_none_or(|v| v != "0"))
}

type Job = Box<dyn FnOnce() + Send>;

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    jobs: Mutex<std::collections::VecDeque<Job>>,
    more: std::sync::Condvar,
    /// How many jobs there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    /// How many [`Hot`] stand: while one does, an idle helper waits awake
    /// ([`passes_hot_us`]).
    hot: AtomicUsize,
    /// [`now_us`] of the last job begun or ended, or of the last [`hot`].
    busy_at: AtomicU64,
}

/// Microseconds since the first call (for [`Workers::busy_at`]).
fn now_us() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

static HOT_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// `VICTORY_PASSES_HOT` (read here; microseconds, `0` by default: off, as
/// before): while a submission is prepared ([`hot`], from its start to its
/// end) the helpers are woken at its start, and an idle one waits awake for
/// the next pass instead of sleeping, up to this long after the last work
/// or the start, giving way to other threads of its core now and then
/// (`yield_now`). A pass then finds them awake, and the waking at the start
/// overlaps the submission's asking and planning. Only when work starts
/// changes, not what is done nor by whom it may be done.
///
/// Measured in the title with `1` (the helpers woken at each submission's
/// start, back asleep soon after; RTX 4090, Ryzen 9 7950X3D, DLSS Quality,
/// the walking route through the first boat mission at the 30 fps cap): the
/// longest frame walking went from 525 to 145 ms, 29.1 to 29.3 fps. Longer
/// values keep cores spinning: in `wide_tests::pass_overhead` 2000 (with the
/// submitting thread also waiting awake at the join) cut a pass's cost
/// beyond its work from 18 to 3 us on an idle machine, but with more
/// threads busy than cores (40 on 32) it grew from 28 to 119 us, the
/// spinning helpers taking the cores the submitting thread and the title
/// need.
pub(crate) fn passes_hot_us() -> u64 {
    let v = HOT_US.load(Ordering::Relaxed);
    if v != u64::MAX {
        return v;
    }
    let v = std::env::var("VICTORY_PASSES_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    HOT_US.store(v, Ordering::Relaxed);
    v
}

/// Tests and benchmarks: [`passes_hot_us`] (`None`: as the environment
/// says).
#[cfg(test)]
pub(crate) fn set_passes_hot(hot: Option<u64>) {
    HOT_US.store(hot.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// While held, the helpers of [`wide`] are kept awake ([`passes_hot_us`]).
pub(crate) struct Hot(bool);

/// Keeps the helpers awake for a while ([`passes_hot_us`]): taken where a
/// submission's preparing begins, dropped where it ends.
pub(crate) fn hot() -> Hot {
    if passes_hot_us() == 0 {
        return Hot(false);
    }
    let workers = workers();
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    if workers.hot.fetch_add(1, Ordering::AcqRel) == 0 {
        // Woken now, they are awake when the first pass comes.
        let _queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        workers.more.notify_all();
    }
    Hot(true)
}

impl Drop for Hot {
    fn drop(&mut self) {
        if self.0 {
            workers().hot.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// With [`hot`]: whether an idle helper is to stay awake.
fn stay_awake(workers: &Workers) -> bool {
    let most = passes_hot_us();
    most != 0
        && workers.hot.load(Ordering::Acquire) > 0
        && now_us().saturating_sub(workers.busy_at.load(Ordering::Relaxed)) < most
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    let most = SPIN_OVERRIDE.with(|s| s.get());
    if most != 0 {
        let began = std::time::Instant::now();
        while !there() && (began.elapsed().as_micros() as u64) < most {
            std::hint::spin_loop();
        }
        return;
    }
    spin_env(there)
}

thread_local! {
    /// Microseconds the next [`wide`] call on this thread spins for the
    /// helpers (0: as `VICTORY_WIDE_SPIN` says).
    static SPIN_OVERRIDE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// [`wide_each`] where the caller waits for the helpers by spinning up to
/// `spin_us` microseconds before it sleeps (short flushes: a sleep and
/// wake-up costs more than the work). Used by `VICTORY_LEAN_FLUSH`.
pub(crate) fn wide_each_spinning(n: usize, spin_us: u64, work: impl Fn(usize) + Send + Sync + 'static) {
    SPIN_OVERRIDE.with(|s| s.set(spin_us));
    wide_each(n, work);
    SPIN_OVERRIDE.with(|s| s.set(0));
}

fn spin_env(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// How many threads are kept for [`wide`]: three eighths of the logical processors, 2 to 8
/// (`VICTORY_WIDE_THREADS=<n>`, 1 to 32, in its place). A quarter of them, 2 to 6, until
/// 2026-11-27: on 16 logical processors 4 threads; with 8, the opening's cutscenes had 13
/// seconds of 256 at 40 ms a frame or more in place of 28, and the stretch in which a scene
/// streams in 38.9 ms a frame in place of 41.6 (runs v5q, v6q; gameplay not measured, the
/// title's own threads want processors there, hence 6 of 16).
fn wide_threads() -> usize {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        let n = std::env::var("VICTORY_WIDE_THREADS").ok()?.trim().parse::<usize>().ok()?.clamp(1, 32);
        tracing::info!(n, "threads kept for refreshes on several threads (VICTORY_WIDE_THREADS)");
        Some(n)
    });
    asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() * 3 / 8).clamp(2, 8))
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        jobs: Mutex::new(std::collections::VecDeque::new()),
        more: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
        hot: AtomicUsize::new(0),
        busy_at: AtomicU64::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                loop {
                    priority.keep();
                    let job = 'found: loop {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0);
                        // While a submission is prepared: awake until work
                        // comes (`passes_hot_us`).
                        let mut turns = 0u32;
                        while workers.there.load(Ordering::Acquire) == 0 && stay_awake(workers) {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            turns = turns.wrapping_add(1);
                            if turns % 16 == 0 {
                                std::thread::yield_now();
                            }
                        }
                        let mut jobs = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
                        if let Some(job) = jobs.pop_front() {
                            workers.there.fetch_sub(1, Ordering::AcqRel);
                            break 'found job;
                        }
                        if stay_awake(workers) {
                            continue;
                        }
                        jobs = workers.more.wait(jobs).unwrap_or_else(|e| e.into_inner());
                        if let Some(job) = jobs.pop_front() {
                            workers.there.fetch_sub(1, Ordering::AcqRel);
                            break 'found job;
                        }
                        // (Woken by `hot`, or for a job another took.)
                    };
                    workers.busy_at.store(now_us(), Ordering::Relaxed);
                    let _working = crate::timeline::span("a job for another thread");
                    job();
                    workers.busy_at.store(now_us(), Ordering::Relaxed);
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // Helpers woken: one for each job beyond the one this thread takes
    // first, at most all of them. All were woken for every call (4 for 2
    // jobs), and those that found nothing went back to sleep; a helper busy
    // meanwhile looks at the queue before it sleeps again, and this thread
    // takes what nobody took.
    let wake = (jobs.len() - 1).min(wide_threads());
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    // This call's jobs stay in a list of its own; the shared queue gets one
    // entry per job that runs the next of them. This thread helps only with
    // its own list: a caller that took any queued job could take one of
    // another call's that needs a lock the caller itself holds (a refresh
    // that splits a long copy here while holding that copy's lock, and
    // another refresh of the same copy waiting in the queue: the thread
    // waited for itself).
    let mine: Arc<Mutex<std::collections::VecDeque<Job>>> = Arc::new(Mutex::new(jobs.into_iter().collect()));
    let run_one = {
        let (mine, left) = (mine.clone(), left.clone());
        move || -> bool {
            let Some(job) = mine.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else {
                return false;
            };
            job();
            let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
            *n -= 1;
            if *n == 0 {
                left.1.notify_all();
            }
            true
        }
    };
    let run_one = Arc::new(run_one);
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        let count = mine.lock().unwrap_or_else(|e| e.into_inner()).len();
        for _ in 0..count {
            let run_one = run_one.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(Box::new(move || {
                run_one();
            }));
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    while run_one() {}
    let waiting = crate::host::accounting_flush().then(std::time::Instant::now);
    let blocked = std::time::Instant::now();
    spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
    let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
    while *n > 0 {
        n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
    }
    WAITED_NS.with(|w| w.set(w.get() + blocked.elapsed().as_nanos() as u64));
    if let Some(start) = waiting {
        crate::host::account_worker_wait(start.elapsed().as_nanos() as u64);
    }
}

thread_local! {
    /// Nanoseconds this thread spent waiting in [`wide`] for helpers, with
    /// nothing of its own call left to take.
    static WAITED_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Nanoseconds this thread has waited so far in [`wide`] calls for the kept
/// threads to finish (with no job of its own call left to take): the
/// difference of two readings is the waiting in between.
pub(crate) fn waited_ns() -> u64 {
    WAITED_NS.with(|w| w.get())
}

/// How many threads are kept for [`wide`].
pub(crate) fn helpers() -> usize {
    wide_threads()
}

/// Hands `jobs` to the kept threads and returns at once: nobody waits for
/// them here, the caller knows when its work is done (`crate::host`'s late
/// join). A job never takes another call's work, and none of them takes a
/// lock the caller may hold while it waits.
pub(crate) fn wide_spawn(jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    let workers = workers();
    let count = jobs.len();
    {
        let mut queue = workers.jobs.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            workers.there.fetch_add(1, Ordering::AcqRel);
            queue.push_back(job);
        }
    }
    if count >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..count).for_each(|_| workers.more.notify_one());
    }
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    work(i);
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// With [`wide_back`]: the snapshots noted while a submission is prepared
/// (from, to, bytes), taken by [`take_snapshots`].
static SNAPS: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// With [`wide_back`], when a submission's refreshes are done and before
/// its lists go to the card: takes the snapshots [`Shadow::writing`] noted.
/// Nothing to do without the switch.
pub(crate) fn take_snapshots() {
    let snaps = std::mem::take(&mut *SNAPS.lock().unwrap_or_else(|e| e.into_inner()));
    if snaps.is_empty() {
        return;
    }
    wide(copy_jobs(snaps));
}

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
/// [`copy_wide_runs`] of runs whose source is title memory: read through the
/// kernel's copy ([`crate::host::copy_mapped`]), pieces of about [`WIDE_JOB`]
/// bytes on the kept threads. A page of the source that is not there reads
/// as zeros.
/// `VICTORY_COPY_DIFF=1` (off by default; a measurement): before each copy of
/// title memory into a host copy's CPU side (`copy_title_runs`), the two are
/// compared and the bytes in blocks that differ counted at 64 B, 256 B and
/// 4 KiB, with the time the comparing took; one line a second. It says how
/// much of what the page-grained refresh copies the title really changed.
fn copy_diff_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COPY_DIFF").is_some_and(|v| v == "1"))
}

/// Copied bytes, bytes in differing 64 B, 256 B and 4 KiB blocks, compare ns.
static COPY_DIFF: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static COPY_DIFF_LINE: AtomicU64 = AtomicU64::new(0);

fn copy_diff_count(src: usize, dst: usize, len: usize) {
    let started = std::time::Instant::now();
    // Pages of title memory that are not there read as zeros for the copy;
    // the compare reads through the same guard.
    let mut title = vec![0u8; len];
    crate::host::copy_mapped(title.as_mut_ptr(), src as *const u8, len, false);
    // SAFETY: the destination is a host copy's mapped CPU side of `len` bytes.
    let host = unsafe { std::slice::from_raw_parts(dst as *const u8, len) };
    let mut diff = [0u64; 3];
    for (k, block) in [64usize, 256, 4096].into_iter().enumerate() {
        let mut at = 0;
        while at < len {
            let end = (at + block).min(len);
            if title[at..end] != host[at..end] {
                diff[k] += (end - at) as u64;
            }
            at = end;
        }
    }
    COPY_DIFF[0].fetch_add(len as u64, Ordering::Relaxed);
    for k in 0..3 {
        COPY_DIFF[k + 1].fetch_add(diff[k], Ordering::Relaxed);
    }
    COPY_DIFF[4].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let now = crate::host::now_ms();
    let last = COPY_DIFF_LINE.load(Ordering::Relaxed);
    if now >= last + 1000 && COPY_DIFF_LINE.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let v = COPY_DIFF.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
        let frames = crate::frame::current();
        static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
        let f = frames.saturating_sub(LAST_FRAME.swap(frames, Ordering::Relaxed)).max(1) as f64;
        tracing::info!(
            "title copies into host copies per frame (VICTORY_COPY_DIFF): {:.1} MB copied; of it in blocks that differ: {:.1} MB at 64 B, {:.1} MB at 256 B, {:.1} MB at 4 KiB; comparing {:.1} ms (all threads)",
            v[0] as f64 / f / 1e6,
            v[1] as f64 / f / 1e6,
            v[2] as f64 / f / 1e6,
            v[3] as f64 / f / 1e6,
            v[4] as f64 / f / 1e6
        );
    }
}

pub(crate) fn copy_title_runs(copies: Vec<(usize, usize, usize)>) {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    if copy_diff_on() {
                        copy_diff_count(src, dst, len);
                    }
                    crate::host::copy_mapped(dst as *mut u8, src as *const u8, len, false);
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
}

fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller's ranges: a host copy's mapping and
                    // its snapshot, which do not overlap.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

/// With [`wide_back`]: for each of `work` (a copy not in the card's memory
/// and a range `[address, end)` its shaders may have written, declared and
/// not yet done), the 64 KiB pieces that differ from the snapshot, as
/// [`Shadow::copy_back_with`] takes them; found on several threads.
pub(crate) fn find_all(work: &[(Arc<Shadow>, usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let scans = work
        .iter()
        .map(|(shadow, address, end)| {
            let (from, to) = shadow.inside(*address, end.saturating_sub(*address));
            // The snapshot's memory stays until the range is done with
            // (`copy_back_done`), which comes after this.
            match shadow.before.lock().unwrap_or_else(|e| e.into_inner()).as_ref().filter(|_| !shadow.cpu_less()) {
                Some(before) => (shadow.cpu() as usize, before.as_ptr() as usize, shadow.start as usize, from, to),
                None => (0, 0, 0, 0, 0),
            }
        })
        .collect();
    find_pieces(scans)
}

/// For each of `scans` (where a copy's bytes are, where its snapshot's
/// are, the title address the copy starts at, offsets from and to): the
/// 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
/// [`Shadow::differing`] cuts them) of `[from, to)` whose bytes differ, as
/// (offset, bytes) in order. On several threads ([`wide`]), in pieces of
/// work of about [`WIDE_JOB`] bytes that hold whole pieces.
fn find_pieces(scans: Vec<(usize, usize, usize, usize, usize)>) -> Vec<Vec<(usize, usize)>> {
    // What a job finds: (which scan, its place among that scan's jobs, the
    // pieces).
    type Found = Vec<(usize, usize, Vec<(usize, usize)>)>;
    // A job's part of a scan: the scan, then which and place.
    type Part = (usize, usize, usize, usize, usize, usize, usize);
    let found: Arc<Mutex<Found>> = Arc::default();
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<Part> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<Part>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if group.is_empty() {
            return;
        }
        let found = found.clone();
        jobs.push(Box::new(move || {
            let mut mine: Found = Vec::with_capacity(group.len());
            for (data, before, start, from, to, which, place) in group {
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    // SAFETY: inside the copy's mapping and its snapshot
                    // (which holds the copy's bytes at the copy's offsets);
                    // nothing writes either while a submission's results
                    // are compared.
                    let (now, old) = unsafe {
                        (
                            std::slice::from_raw_parts((data + at) as *const u8, n),
                            std::slice::from_raw_parts((before + at) as *const u8, n),
                        )
                    };
                    if now != old {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                mine.push((which, place, pieces));
            }
            found.lock().unwrap_or_else(|e| e.into_inner()).extend(mine);
        }));
    };
    let count = scans.len();
    for (which, (data, before, start, from, to)) in scans.into_iter().enumerate() {
        let (mut at, mut place) = (from, 0);
        while at < to {
            // Cut where pieces end, so that every job sees whole pieces.
            let room = (WIDE_JOB - bytes).max(PIECE);
            let mut next = (at + room).min(to);
            if next < to {
                next -= (start + next) % PIECE;
                if next <= at {
                    next = (at + PIECE - (start + at) % PIECE).min(to);
                }
            }
            group.push((data, before, start, at, next, which, place));
            bytes += next - at;
            place += 1;
            at = next;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    wide(jobs);
    let mut found = std::mem::take(&mut *found.lock().unwrap_or_else(|e| e.into_inner()));
    found.sort_unstable_by_key(|f| (f.0, f.1));
    let mut out = vec![Vec::new(); count];
    for (which, _, pieces) in found {
        out[which].extend(pieces);
    }
    out
}

/// Since the last frame-rate line, of the shader-written ranges looked for
/// on the CPU (copies not in the card's memory): bytes snapshotted in
/// windows outside buffers and in title buffers' copies; bytes compared in
/// windows, in buffers' copies, and of those in copies of 1 MiB or more;
/// ranges compared in windows and in buffers' copies.
static BACK_CLASS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// For the frame-rate line: where the CPU's search for shader writes goes
/// (per frame). A copy of a title buffer can go to the card's memory,
/// where the card does the search (`VICTORY_CARD_BUFFERS_MIN_MB`); a
/// window outside buffers cannot as the code stands.
pub(crate) fn back_line(frames: f64) {
    let c: Vec<f64> = BACK_CLASS.iter().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    if c.iter().all(|&v| v == 0.0) {
        return;
    }
    let mb = |v: f64| v / (1 << 20) as f64;
    tracing::info!(
        "shader writes looked for on the CPU per frame: {:.1} MB compared in {:.0} ranges of windows outside buffers ({:.1} MB \
         snapshotted), {:.1} MB in {:.0} ranges of title buffers' copies ({:.1} MB snapshotted), of them {:.1} MB in copies \
         of 1 MiB or more (VICTORY_CARD_BUFFERS_MIN_MB=1 would have the card look there)",
        mb(c[2]),
        c[5],
        mb(c[0]),
        mb(c[3]),
        c[6],
        mb(c[1]),
        mb(c[4]),
    );
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, PIECE, WIDE_JOB, copy_jobs, find_pieces, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Waits awake `us` microseconds.
    fn busy(us: u64) {
        let began = std::time::Instant::now();
        while (began.elapsed().as_micros() as u64) < us {
            std::hint::spin_loop();
        }
    }

    /// What a pass costs beyond its work (`VICTORY_PASSES_HOT`): passes of
    /// as many pieces as there are threads, each 20 us of work, with 300 us
    /// of the submitting thread's own work between them (as between a
    /// submission's passes), as before (the helpers asleep between passes)
    /// and with the helpers kept awake. Run with `cargo test --release -p
    /// victory-gpu -- --ignored --nocapture pass_overhead`.
    #[test]
    #[ignore = "benchmark"]
    fn pass_overhead() {
        const WORK: u64 = 20;
        const PASSES: usize = 400;
        let pieces = super::wide_threads() + 1;
        // `VICTORY_BENCH_LOAD=n`: n threads busy beside, as the title's are.
        let load: usize = std::env::var("VICTORY_BENCH_LOAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy_threads: Vec<_> = (0..load)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for i in 0..10_000u64 {
                            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
                        }
                    }
                })
            })
            .collect();
        for (name, hot) in [("as before", 0), ("helpers hot", 2000)] {
            super::set_passes_hot(Some(hot));
            let _hot = super::hot();
            let mut took: Vec<f64> = Vec::with_capacity(PASSES);
            for _ in 0..PASSES {
                busy(300);
                let began = std::time::Instant::now();
                super::wide_each(pieces, |_| busy(WORK));
                took.push(began.elapsed().as_secs_f64() * 1e6 - WORK as f64);
            }
            took.sort_by(f64::total_cmp);
            let mean = took.iter().sum::<f64>() / PASSES as f64;
            println!(
                "{name} ({load} threads busy beside): {pieces} pieces of {WORK} us on {} threads and this one: beyond the work \
                 {mean:.1} us a pass in the mean, median {:.1}, p90 {:.1}; for 24 passes {:.2} ms",
                super::wide_threads(),
                took[PASSES / 2],
                took[PASSES * 9 / 10],
                mean * 24.0 / 1000.0
            );
        }
        super::set_passes_hot(None);
        stop.store(true, Ordering::Relaxed);
        busy_threads.into_iter().for_each(|t| t.join().unwrap());
    }

    /// With the helpers kept awake ([`super::hot`]), every job still runs
    /// once, and `wide` returns only when all have.
    #[test]
    fn hot_helpers_run_every_job() {
        super::set_passes_hot(Some(2000));
        let hot = super::hot();
        for n in [2usize, 3, 7, 40, 1000] {
            let done = Arc::new(AtomicUsize::new(0));
            let seen = done.clone();
            super::wide_each(n, move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(done.load(Ordering::Relaxed), n);
        }
        drop(hot);
        super::set_passes_hot(None);
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }

    /// A send below the byte threshold still copies every range when sent
    /// wide (`VICTORY_SEND_WIDE`).
    #[test]
    fn small_sends_copy_every_range_wide() {
        let src: Vec<u8> = (0..4096).map(|i| (i * 17) as u8).collect();
        let mut dst = src.clone();
        let copies = [(0, 0, 16), (16, 16, 32), (4096 - 64, 4096 - 64, 64)];
        for &(_, to, n) in &copies {
            dst[to..to + n].fill(0);
        }
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        super::copy_wide_runs(copies.into_iter().map(|(a, b, n)| (s + a, d + b, n)).collect());
        assert!(src == dst);
    }

    /// The pieces found on several threads are the ones a walk piece by
    /// piece finds, for copies that start anywhere in a 64 KiB piece of
    /// title memory and ranges that start and end anywhere.
    #[test]
    fn pieces_found_wide_are_those_found_one_by_one() {
        let len = 5 * WIDE_JOB / 2 + 777;
        let old: Vec<u8> = (0..len).map(|i| (i * 7 + i / 513) as u8).collect();
        let mut now = old.clone();
        // Changes: single bytes at piece edges, a run across two pieces,
        // the last byte, and nothing in between.
        for at in [0usize, 1, PIECE - 1, PIECE, 3 * PIECE + 5, WIDE_JOB - 1, WIDE_JOB, WIDE_JOB + PIECE / 2, 2 * WIDE_JOB + 9, len - 1] {
            now[at] ^= 0x5a;
        }
        for byte in &mut now[9 * PIECE - 40..9 * PIECE + 40] {
            *byte ^= 0x01;
        }
        let (data, before) = (now.as_ptr() as usize, old.as_ptr() as usize);
        let mut scans = Vec::new();
        let mut wanted = Vec::new();
        for start in [0usize, 4096, PIECE - 16, 0xd_b790_df00] {
            for (from, to) in [(0, len), (0, 1), (1, 2), (PIECE - 1, PIECE + 1), (3 * PIECE, 3 * PIECE), (12345, len - 1), (WIDE_JOB - 3, 2 * WIDE_JOB + 10)] {
                scans.push((data, before, start, from, to));
                let mut pieces = Vec::new();
                let mut at = from;
                while at < to {
                    let n = (PIECE - (start + at) % PIECE).min(to - at);
                    if now[at..at + n] != old[at..at + n] {
                        pieces.push((at, n));
                    }
                    at += n;
                }
                wanted.push(pieces);
            }
        }
        // A scan of nothing (a range whose snapshot is gone).
        scans.push((0, 0, 0, 0, 0));
        wanted.push(Vec::new());
        assert_eq!(find_pieces(scans), wanted);
    }
}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// `runs` (in order) with those a gap of `gap` bytes or fewer apart made
/// one run, the gap's bytes included.
fn joined_over(runs: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if gap == 0 || runs.len() < 2 {
        return runs;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (at, n) in runs {
        match out.last_mut() {
            Some(last) if at - (last.0 + last.1) <= gap => last.1 = at + n - last.0,
            _ => out.push((at, n)),
        }
    }
    out
}

/// The gap, in bytes, over which the title bytes put into a copy in the
/// card's memory under flights' shader writes are joined into one run
/// (`VICTORY_MERGE_GAP`, 0 to 64; 0 by default: only the bytes the title
/// changed go up). A gap byte is equal in title memory and in the
/// reference, and goes up with its run; a shader store of a flight in the
/// air on exactly such a byte would be overwritten, so exact is the default.
fn merge_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_MERGE_GAP").ok().and_then(|v| v.trim().parse::<usize>().ok()).map_or(0, |n| n.min(64)))
}

/// Whether a refresh of a copy with no card side compares title memory with
/// the copy's own bytes and replaces only the dwords that differ, instead of
/// copying the whole written page run (`VICTORY_REFRESH_SPARSE=1`; off by
/// default). The compare is the AVX2 one already used for copies in the card's
/// memory, and [`merge_gap`] joins nearby runs, so a page whose one dword
/// changed sends that dword rather than 4 KiB.
///
/// How a picture could break: the copy's bytes are the ones the card reads,
/// so leaving a byte that title memory and the copy agree on untouched cannot
/// change what the card sees. What can change is a byte a shader wrote into
/// the copy through a view nobody declared and title memory then wrote back
/// to its old value: the whole-page copy once overwrote the shader's byte,
/// this leaves it. Dwords are the unit, as elsewhere: the title writing one
/// byte of a dword writes the three beside it too. A page the runtime cannot
/// read is copied whole, as before, so a hole still becomes zeros.
pub(crate) fn refresh_sparse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_SPARSE").is_some_and(|v| v == "1"))
}

/// Whether a refresh of a copy that has a CPU side compares every dirty
/// 4 KiB page of it with those bytes with AVX2 and puts in only the differing
/// runs (`VICTORY_REFRESH_BYTES=1`; off by default). [`refresh_sparse`] does
/// the same for a copy without a card side, in 64 KiB pages; this reaches
/// both sides of a carded copy and narrows the unit to the kernel's page.
///
/// How a picture could break: bytes title memory and the copy agree on are
/// left as they are, so what the card reads does not change. What can change
/// is a byte a shader wrote into the copy without a declaration and title
/// memory then wrote back to its old value: the whole-page copy used to
/// overwrite the shader's byte, this leaves it. Dwords are the unit, as in
/// [`refresh_sparse`], and a page of title memory that cannot be read is
/// copied whole, so a hole still becomes zeros.
/// Also enables main-path CPU-side equality/store accounting. The legacy
/// BYTES counters below cover only the existing changed-send path; use the
/// "refresh byte account" line for the main stamped copy path.
pub(crate) fn refresh_bytes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_BYTES").is_some_and(|v| v == "1"))
}

/// Compare stamped refresh ranges and omit equal 64-byte CPU stores
/// (`VICTORY_REFRESH_LEAN=1`, off by default, read once). Adjacent changed
/// blocks share one copy call. Card uploads and stamps are unchanged.
/// Also batches already queued refreshes before shader-write declarations.
/// Risk: comparing write-combined CPU mappings may be slower; incorrectly
/// excluding concurrent landing would lose bytes, so existing locks remain.
pub(crate) fn refresh_lean() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_LEAN"))
}

/// Since the last frame-rate line, of [`Shadow::nothing_new`] (all
/// threads): answered by a stamp, said "nothing" otherwise, said "ask";
/// for each the calls, nanoseconds (from every sixteenth call), and 64 KiB
/// pages of the ranges asked about.
pub(crate) static DECIDE: [[AtomicU64; 3]; 3] = [const { [const { AtomicU64::new(0) }; 3] }; 3];

thread_local! {
    static DECIDE_TURN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static STAMP_HIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Since the last frame-rate line, of [`Shadow::copy_stale`] on all threads,
/// nanoseconds: walking the range's pages to find the stale ones (with the
/// copy's locks taken), looking up which 4 KiB parts of them were written,
/// and from the copy on to the end (the copy itself among it, which is also
/// `REFRESH_T[4]`).
pub(crate) static STALE_SPLIT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A range to refresh: `[from, to)` of the copy `[start, end)`, whose
/// first 64 KiB page is `base`.
#[derive(Clone, Copy)]
struct Span {
    from: usize,
    to: usize,
    start: usize,
    end: usize,
    base: usize,
}

/// The runs of pages of `span` written after this copy last took them
/// ([`Shadow::copy_stale`]'s walk): into `out.0` as (from, to, taken
/// before), and into `out.1` the pages taken before and written since with
/// when; `copied` and `partial` noted as taken by asking `now`. Returns the
/// bytes a partial stamp saved. With `jump` it goes from written page to
/// written page where the range was taken whole, instead of looking at
/// every page between: the result is the same (a test holds the two to it).
#[allow(clippy::too_many_arguments)]
fn plan_stale(
    span: Span,
    copied: &mut [u64],
    ranged: u64,
    now: u64,
    written: &[(usize, u64)],
    mut partial: Option<&mut std::collections::HashMap<usize, Covered>>,
    out: (&mut Vec<(usize, usize, bool)>, &mut Vec<(usize, u64)>),
    jump: bool,
) -> u64 {
    let Span { from, to, start, end, base } = span;
    let (runs, again_at) = out;
    let mut writes = written.iter().peekable();
    let mut saved = 0u64;
    let mut run = None::<(usize, bool)>;
    // (`again_at`: pages taken before and written since, in the order of
    // their runs.)
    let last = (to - 1) / PAGE;
    let mut page = from / PAGE;
    while page <= last {
        // With the range taken whole after some asking (`ranged`), a
        // page no write is noted for is current: with no run open it
        // does nothing, so the walk goes on at the next written page.
        if jump && ranged != 0 && run.is_none() {
            let next = writes.peek().map_or(last + 1, |&&(p, _)| p.max(page));
            if next > page {
                page = next;
                continue;
            }
        }
        let write = match writes.peek() {
            Some(&&(p, w)) if p == page => {
                writes.next();
                w
            }
            _ => 0,
        };
        let at = &mut copied[page - base];
        // xseriesrecomp: a page this range covers only in part, whose
        // bytes in the range were taken after the page's last write.
        let whole = (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to;
        let (plo, phi) = (
            (page * PAGE).max(from) - page * PAGE,
            ((page + 1) * PAGE).min(to) - page * PAGE,
        );
        let taken = (*at).max(ranged);
        let stale = taken == 0 || write > taken;
        let mut skip = false;
        if stale
            && !whole
            && let Some(map) = partial.as_mut()
            && map.get(&page).is_some_and(|c| c.current(write) && c.covers(plo as u32, phi as u32))
        {
            skip = true;
            saved += (phi - plo) as u64;
        }
        if stale && !skip {
            // xseriesrecomp: zero stamps also describe earlier partial copies.
            // A page only partly in the range is copied in part: it
            // stays stale for the rest.
            if whole {
                *at = now;
                if let Some(map) = partial.as_mut()
                    && !map.is_empty()
                {
                    map.remove(&page);
                }
            } else if let Some(map) = partial.as_mut() {
                map.entry(page).or_default().note(plo as u32, phi as u32, write, now);
            }
            // Cut where pages taken before meet pages never taken.
            let again = taken != 0;
            if again {
                again_at.push((page, taken));
            }
            if let Some((first, known)) = run
                && known != again
            {
                runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
                run = None;
            }
            run.get_or_insert((page, again));
        } else if let Some((first, known)) = run.take() {
            // A page already current, or one a partial copy covered:
            // end the run before it.
            runs.push(((first * PAGE).max(from), (page * PAGE).min(to), known));
        }
        page += 1;
    }
    // Cut to the range: next to it shaders may be writing the copy.
    if let Some((first, known)) = run {
        runs.push(((first * PAGE).max(from), ((last + 1) * PAGE).min(to), known));
    }
    saved
}

/// Of the refreshes' work on all threads, since the last frame-rate line:
/// nanoseconds waited for a copy's own locks held by another thread, and
/// how many waits ([`waited`]).
pub(crate) static LOCK_WAITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `mutex`, locked; the time it was held by another thread is counted in
/// [`LOCK_WAITS`] (nothing is timed when it is free).
fn waited<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            let began = std::time::Instant::now();
            let guard = mutex.lock().unwrap_or_else(|e| e.into_inner());
            LOCK_WAITS[0].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
            LOCK_WAITS[1].fetch_add(1, Ordering::Relaxed);
            guard
        }
    }
}

/// Whether a whole copy into a CPU side goes through [`Shadow::copy_accounted`]
/// (title memory read into a buffer, compared with the side, then copied):
/// only for [`refresh_lean`], which leaves out the equal blocks.
///
/// `VICTORY_REFRESH_BYTES=1` and `VICTORY_REFRESH_ACCOUNT=1` used to send
/// every whole copy that way for the statistic alone: run 633 had 46 MB a
/// frame compared in 31.8 ms on all threads, one read of title memory into
/// a buffer and a second copy into the side besides. The bytes the side
/// ends with and the ranges sent up are the same either way (a test below
/// holds the two paths to that); the "refresh byte account" line's
/// "compared" and "exactly equal" leave out whole copies now, which it
/// counts as stored.
fn whole_accounted() -> bool {
    refresh_lean()
}

/// Compared, exactly equal, stored bytes, calls, calls merged, compare ns,
/// bytes without a CPU side. Counts actual stores separately from stamp bytes.
pub(crate) static LEAN_ACCOUNT: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// How many bytes of `a` and `b` (their common length) are equal, as the
/// byte-by-byte count `a.iter().zip(b).filter(|(x, y)| x == y).count()`
/// gives it, eight bytes at a time and a whole slice or 64 bytes at once
/// where they agree (most of what a refresh compares does). Only the
/// accounting lines read it; the bytes copied and sent do not depend on it.
pub(crate) fn equal_bytes(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    if a == b {
        return n;
    }
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let mut equal = 0;
    let (mut x, mut y) = (a.chunks_exact(64), b.chunks_exact(64));
    for (p, q) in (&mut x).zip(&mut y) {
        if p == q {
            equal += 64;
            continue;
        }
        for k in 0..8 {
            let w = u64::from_ne_bytes(p[8 * k..8 * k + 8].try_into().unwrap())
                ^ u64::from_ne_bytes(q[8 * k..8 * k + 8].try_into().unwrap());
            // The high bit of each byte that is zero in `w`, exactly.
            let zero = !(((w & LOW) + LOW) | w | LOW);
            equal += zero.count_ones() as usize;
        }
    }
    equal + x.remainder().iter().zip(y.remainder()).filter(|(p, q)| p == q).count()
}

fn lean_runs(held: &[u8], title: &[u8]) -> (usize, Vec<(usize, usize)>, usize) {
    assert_eq!(held.len(), title.len());
    let mut equal = 0;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut blocks = 0;
    for a in (0..held.len()).step_by(64) {
        let b = (a + 64).min(held.len());
        let same = equal_bytes(&held[a..b], &title[a..b]);
        equal += same;
        if same != b - a {
            blocks += 1;
            match runs.last_mut() {
                Some(last) if last.1 == a => last.1 = b,
                _ => runs.push((a, b)),
            }
        }
    }
    (equal, runs, blocks)
}

#[cfg(test)]
mod refresh_lean_tests {
    use super::lean_runs;
    #[test]
    fn refresh_lean_accounted_copy_keeps_card_upload_even_when_equal() {
        let title = vec![9u8; 257];
        let mut side = vec![0u8; title.len()];
        let from = title.as_ptr() as usize;
        let copy = super::Shadow::unbacked(from as u64, side.as_mut_ptr(), side.len() as u64, true);
        assert_eq!(copy.copy_accounted(from, from + title.len()), title.len());
        assert_eq!(side, title);
        assert_eq!(copy.take_dirty(), [(0, title.len())]);
        copy.copy_accounted(from, from + title.len());
        assert_eq!(copy.take_dirty(), [(0, title.len())]);
    }

    #[test]
    fn whole_copy_direct_and_accounted_leave_the_same_side_and_dirt() {
        let title: Vec<u8> = (0..300_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        let from = title.as_ptr() as usize;
        for (a, b) in [(0usize, title.len()), (5, 70_001), (4096, 4096 * 3)] {
            // The side holds part of the bytes already, part not.
            let mut first: Vec<u8> = title.iter().enumerate().map(|(i, &v)| if i % 3 == 0 { v } else { 0 }).collect();
            let mut second = first.clone();
            let accounted = super::Shadow::unbacked(from as u64, first.as_mut_ptr(), first.len() as u64, true);
            let direct = super::Shadow::unbacked(from as u64, second.as_mut_ptr(), second.len() as u64, true);
            assert_eq!(accounted.copy_accounted(from + a, from + b), b - a);
            assert!(!super::whole_accounted());
            assert_eq!(direct.copy_whole(from + a, from + b), b - a);
            assert_eq!(first, second);
            assert_eq!(&first[a..b], &title[a..b]);
            assert_eq!(accounted.take_dirty(), direct.take_dirty());
        }
    }
    #[test]
    fn a_lock_held_elsewhere_is_waited_for_and_counted() {
        use std::sync::atomic::Ordering;
        let m = std::sync::Arc::new(std::sync::Mutex::new(1u32));
        *super::waited(&m) += 1;
        let before = super::LOCK_WAITS[1].load(Ordering::Relaxed);
        let held = m.lock().unwrap();
        let (m2, go) = (m.clone(), std::sync::Arc::new(std::sync::Barrier::new(2)));
        let go2 = go.clone();
        let t = std::thread::spawn(move || {
            go2.wait();
            *super::waited(&m2) += 1;
        });
        go.wait();
        std::thread::sleep(std::time::Duration::from_millis(20));
        drop(held);
        t.join().unwrap();
        assert_eq!(*m.lock().unwrap(), 3);
        assert!(super::LOCK_WAITS[1].load(Ordering::Relaxed) > before);
    }
    #[test]
    fn the_walk_that_skips_unwritten_pages_plans_the_same() {
        use super::{PAGE, Span, plan_stale};
        let mut seed = 0x1234_5678_9abc_def1u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..3000 {
            let base = 100 + (next() % 5) as usize;
            let pages = 1 + (next() % 40) as usize;
            let start = base * PAGE + (next() % 3) as usize * 4096;
            let end = (base + pages) * PAGE - (next() % 3) as usize * 4096;
            let from = start + (next() % ((end - start) as u64 / 2)) as usize;
            let to = (from + 1 + (next() % (end - from) as u64) as usize).min(end);
            let now = 1000 + round as u64;
            let copied: Vec<u64> = (0..pages + 1).map(|_| if next() % 4 == 0 { 0 } else { next() % 900 }).collect();
            let ranged = if next() % 3 == 0 { 0 } else { next() % 900 };
            let mut written: Vec<(usize, u64)> = Vec::new();
            for p in from / PAGE..=(to - 1) / PAGE {
                if next() % 3 == 0 {
                    written.push((p, 1 + next() % 999));
                }
            }
            let mut partial: std::collections::HashMap<usize, super::Covered> = Default::default();
            for &(p, w) in &written {
                if next() % 2 == 0 {
                    partial.entry(p).or_default().note(0, (next() % 65536) as u32, w, w + next() % 3);
                }
            }
            let plan = |jump: bool| {
                let (mut copied, mut partial) = (copied.clone(), partial.clone());
                let (mut runs, mut again) = (Vec::new(), Vec::new());
                let saved = plan_stale(
                    Span { from, to, start, end, base },
                    &mut copied,
                    ranged,
                    now,
                    &written,
                    Some(&mut partial),
                    (&mut runs, &mut again),
                    jump,
                );
                let mut partial: Vec<_> = partial.into_iter().map(|(k, c)| (k, format!("{c:?}"))).collect();
                partial.sort();
                (saved, copied, partial, runs, again)
            };
            assert_eq!(plan(true), plan(false), "round {round}");
        }
    }
    #[test]
    fn equal_bytes_is_the_byte_count() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for len in [0usize, 1, 7, 8, 63, 64, 65, 127, 128, 200, 4096, 4099] {
            for density in [0u64, 1, 8, 64, 255, 256] {
                let a: Vec<u8> = (0..len).map(|_| next() as u8).collect();
                let mut b = a.clone();
                for byte in b.iter_mut() {
                    if density > 0 && next() % 256 < density {
                        // Some differing bytes, some 0x80/0x7f/0x01 apart
                        // (the carries of the zero-byte trick).
                        *byte ^= [0x80u8, 0x7f, 0x01, 0xff, 0x10][(next() % 5) as usize];
                    }
                }
                let slow = a.iter().zip(&b).filter(|(x, y)| x == y).count();
                assert_eq!(super::equal_bytes(&a, &b), slow, "len {len} density {density}");
                assert_eq!(super::equal_bytes(&b, &a), slow);
            }
        }
        assert_eq!(super::equal_bytes(&[1, 2, 3], &[1, 2]), 2);
    }
    #[test]
    fn refresh_lean_equal_empty_and_tail() {
        assert_eq!(lean_runs(&[], &[]), (0, vec![], 0));
        assert_eq!(lean_runs(&[7; 130], &[7; 130]), (130, vec![], 0));
        let mut title = [7; 130];
        title[129] = 9;
        assert_eq!(lean_runs(&[7; 130], &title), (129, vec![(128, 130)], 1));
    }
    #[test]
    fn refresh_lean_merges_only_adjacent_changed_blocks() {
        let held = [0; 257];
        let mut title = held;
        for at in [0, 65, 200, 256] { title[at] = 1; }
        let (equal, runs, blocks) = lean_runs(&held, &title);
        assert_eq!((equal, blocks), (253, 4));
        assert_eq!(runs, [(0, 128), (192, 257)]);
        let mut result = held;
        for (a, b) in runs { result[a..b].copy_from_slice(&title[a..b]); }
        assert_eq!(result, title);
    }
}

/// Since the last frame-rate line with [`refresh_bytes`]: 4 KiB pages
/// compared, bytes compared, of those bytes found equal to the copy's own,
/// and runs that differed. The equal bytes are the part of the refresh that
/// was read and compared but not copied or sent.
pub(crate) static BYTES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`BYTES`], taken.
/// Since the last frame-rate line, what the refreshes took: bytes of pages
/// never taken before, bytes of pages taken before and written since; pages
/// written since whose write is known only whole (a guard's answer), and
/// pages known by their 4 KiB parts.
static TAKE_WHY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) fn take_why_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| TAKE_WHY[i].swap(0, Ordering::Relaxed))
}

pub(crate) fn bytes_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| BYTES[i].swap(0, Ordering::Relaxed))
}

/// Since the last frame-rate line: pages compared by [`refresh_sparse`],
/// bytes read and compared, bytes put into copies, runs put in, bytes added
/// by joining runs over gaps, and pages copied whole after a read failed.
static SPARSE: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// [`SPARSE`], taken.
pub(crate) fn sparse_stats() -> [u64; 6] {
    [0, 1, 2, 3, 4, 5].map(|i| SPARSE[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether [`Shadow::copy_differing`] compares title memory with the CPU's
/// side in one pass where it lies (`VICTORY_UNWATCHED_ONEPASS`, on unless
/// `0`; read once), instead of reading it into a buffer through
/// `crate::host::copy_mapped` and comparing that: the 21 MB block compared
/// twice a frame took some 6 ms of the submitting thread (run 807, 5.4%).
/// The same bytes differ and are taken either way. Not while held pieces are
/// guarded (`crate::host::lazy_land::guards_on`): their reads go through
/// `copy_mapped`'s fetches.
fn unwatched_one_pass() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_UNWATCHED_ONEPASS").is_none_or(|v| v != "0"))
}

/// Whether a refresh of unwatched memory leaves out the blocks the copy's card side owns
/// (`VICTORY_OWNED_REFRESH_SKIP`, on unless `0`; acts only with `VICTORY_GPU_RESIDENT`).
fn owned_refresh_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_OWNED_REFRESH_SKIP").is_none_or(|v| v != "0"))
}

/// `VICTORY_UNWATCHED_DIFF=1`: a copy in the card's memory whose title memory
/// nobody tells us about (no write watch, no guards: the host heap's blocks
/// the title asks for, above 2^40) is not copied in and sent up whole at each
/// refresh: it is compared 4 KiB at a time with the CPU's side and only the
/// pages that differ are taken and sent. A landing puts the same bytes in
/// both, so what the card wrote does not go back up; a title write differs
/// and goes up. Run 777: 21 MB copied whole twice a frame and sent up, the
/// card fetching it back every frame. Watching that memory instead
/// (`VICTORY_ALLOC_WATCH`) made the submitting thread wait for the card
/// (run 784, +30 ms). Off by default.
pub(crate) fn unwatched_diff() -> bool {
    crate::asked_for!("VICTORY_UNWATCHED_DIFF")
}

/// Since the last frame-rate line: bytes [`unwatched_diff`] compared, and
/// bytes of them that differed and went up.
pub(crate) static UNWATCHED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `VICTORY_LAND_ECHO_CARD=1`: [`land_echo`] for copies with no CPU side
/// ([`Shadow::cpu_less`]), which have nothing to compare a landing with. When
/// what shaders wrote is put into title memory, each whole 4 KiB page put
/// there is noted with a 128-bit hash of what it then holds; when a refresh
/// later finds the page written, the page is hashed again and, where it is
/// the same, it is what the card already holds and nothing of it goes up.
/// A page the title wrote since differs and goes up as before, as does every
/// page in part, or not noted. Run 777: one copy of 21 MB went down and all
/// of it back up every frame (322 pieces both ways, ~7 ms of the CPU's
/// copies, 3.3 ms on the card).
pub(crate) fn land_echo_card() -> bool {
    crate::asked_for!("VICTORY_LAND_ECHO_CARD")
}

/// Hashes of pages a landing put into title memory, by copy (its id, let go
/// with it) and page (title address / 4 KiB): [`land_echo_card`].
static LANDED: std::sync::LazyLock<Mutex<std::collections::HashMap<u64, std::collections::HashMap<u64, [u64; 2]>>>> =
    std::sync::LazyLock::new(Mutex::default);

/// 128 bits of a 4 KiB page: two lanes of multiply-xorshift over its
/// eight-byte words, each lane with its own constant and order.
fn page_hash(page: &[u8]) -> [u64; 2] {
    let (mut a, mut b) = (0x9E37_79B9_7F4A_7C15u64, 0xC2B2_AE3D_27D4_EB4Fu64);
    for (i, w) in page.chunks_exact(8).enumerate() {
        let w = u64::from_le_bytes(w.try_into().unwrap_or_default());
        a = (a ^ w).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(29);
        b = b.wrapping_add(w ^ (i as u64)).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        b ^= b >> 31;
    }
    [a ^ (a >> 33), b ^ (b >> 29)]
}

/// Since the last frame-rate line: bytes [`land_echo_card`] left on the card,
/// and bytes it hashed that went up after all.
pub(crate) static ECHO_CARD: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it (reads of such memory are uncached on the
/// console, the GDK's read-back memory is cacheable).
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, (at + len) as u64));
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|&(from, to)| {
        if len == 0 {
            from != at
        } else {
            to <= at || from >= end
        }
    });
}

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (in one region the title asked for so: regions are hundreds of MB to GB).
fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter()
        .any(|&(from, to)| from <= start && start + len <= to)
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory stays on the card and is not compared,
/// fetched and merged into title memory (`VICTORY_WC_NO_BACK=1`; off by
/// default: an experiment).
///
/// The write-back of shader writes (`Shadow::gpu_writes`: hashes after
/// sends, compare passes after the lists, fetches of the pieces that differ
/// and their merge into title memory) keeps title memory the newest for the
/// title's CPU. Of what the gameplay frame compared (log
/// coolfox-20261126-184458), seven of the eight largest ranges, about 360 of
/// 730 MB a frame, lie in the title's write-combined memory (protection
/// 0x2404: 2.2 and 3.2 GB), and 36 MB a frame of it came back.
///
/// What it risks, and why it may hold:
/// - The title's CPU reading what shaders wrote there reads older bytes.
///   Write-combined memory is what the CPU writes and the GPU reads; read
///   back it is uncached on the console too, and results the CPU reads go
///   to cacheable memory.
/// - A page the CPU writes goes up whole from title memory (as before) and
///   so takes back what shaders wrote in the same 4 KiB page since: mixed
///   pages lose the shaders' bytes (with the write-back they were in title
///   memory). Not the dwords alone (`send_changed`): the title writing a
///   value it wrote before (a counter set to 0 again) would not go up.
/// - Another host copy of the same bytes (a texture placed there) does not
///   see what shaders wrote through title memory.
fn wc_no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VICTORY_WC_NO_BACK_MIN_KB`, 0 unset: all). With every copy
/// left, the 4070 SUPER's cutscenes went near black (run xd-wcnoback,
/// 2026-11-26: small results the title reads back, such as exposure, came
/// back stale) while most of the saving is in a few ranges of hundreds of MB.
fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) * 1024
    })
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a title buffer in write-combined memory gets one copy, in card
/// memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, this
/// PC's 4070 SUPER has a 16 GiB one) instead of two sides
/// (`VICTORY_WC_BAR=1`; off by default: an experiment).
///
/// Refreshes write title memory into the mapping through the bus (as they
/// write a CPU's side now); shaders read and write the card's memory; there
/// is no CPU's side, no send of what changed (a copy on the card before each
/// submission), no hashes and no compare, and what shaders write stays
/// there as with [`wc_no_back`], whose risks it takes: the CPU reading the
/// mapping would cross the bus a few bytes at a time, so nothing of ours
/// reads it for shader writes. A refresh writes whole pages, so a page the
/// title writes takes back what shaders wrote in it.
///
/// What it costs: the same card memory as the card's side of a copy with
/// two sides, counted with them ([`card_limits`]) and made only while a
/// fifth of the budget is free; the PC's memory of the CPU's side is saved.
/// Copies already made, or turned down for room, keep their two sides or
/// stay in the PC's memory.
fn wc_bar() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_BAR").is_some_and(|v| v == "1"))
}

/// A buffer of `size` bytes in card memory the CPU maps, for [`wc_bar`],
/// counted with the card sides of copies ([`card_limits`]).
fn wc_mapped_for(size: u64) -> Option<(ID3D12Resource, *mut u8)> {
    let (_, most) = card_limits();
    if size >= 1 << 30 {
        return None;
    }
    let host = host()?;
    if crate::budget::on() {
        if !crate::budget::admits(crate::budget::Class::Buffer, size) {
            return None;
        }
    } else if let Some([budget, used, ..]) = host.video_memory()
        && used + size > budget / 10 * 8
    {
        return None;
    }
    if CARD_BYTES[0].fetch_add(size, Ordering::Relaxed) + size > most {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
        return None;
    }
    let made = host.mapped_card_buffer(size, true);
    if made.is_none() {
        CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
    }
    made
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => runs.push((from, len)),
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// The runs where `held` differs from `title`, as [`dword_runs`] would give
/// them: with `wide` the AVX2 compare, and with `gap` bytes between nearby
/// runs joined in (the gap's bytes go with them). Both choices are only ever
/// made by a switch read once, so this stays a pure function of its bytes.
fn refresh_runs(at: usize, title: &[u8], held: &[u8], wide: bool, gap: usize) -> Vec<(usize, usize)> {
    let runs = if wide {
        word_runs(at, title, held)
    } else {
        dword_runs(at, title, held, 0)
    };
    if gap == 0 { runs } else { joined_over(runs, gap) }
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = dword_runs(at, title, merged, 0);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, joined_over, put_changed, refresh_runs, word_runs};

    /// The refresh compare takes the same dwords by either route, and a
    /// switch's gap joins only the runs that lie close enough.
    #[test]
    fn refresh_runs_take_the_changed_dwords_and_join_over_gaps() {
        let mut held = vec![0u8; 512];
        let mut title = held.clone();
        for at in [8, 9, 64, 200, 204] {
            title[at] = 0x77;
        }
        let wanted = dword_runs(0x1000, &held, &title, 0);
        assert_eq!(refresh_runs(0x1000, &held, &title, false, 0), wanted);
        assert_eq!(refresh_runs(0x1000, &held, &title, true, 0), word_runs(0x1000, &held, &title));
        assert_eq!(refresh_runs(0x1000, &held, &title, true, 0), wanted);
        assert_eq!(refresh_runs(0x1000, &held, &title, true, 64), joined_over(wanted.clone(), 64));
        assert!(refresh_runs(0x1000, &held, &title, false, 0).iter().all(|r| r.1 % 4 == 0));
        held.fill(1);
        assert_eq!(refresh_runs(0x1000, &held, &held, true, 64), Vec::<(usize, usize)>::new());
    }

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        let _watch = crate::test_serial::watch();
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            crate::zerocopy::dropped(self.id, self.window, self.len);
            return;
        }
        // A copy going away asks the landing thread to bring any guarded
        // piece down first. A piece holds this copy alive, so normally there
        // is none left to find here; the call is the safety net.
        crate::host::lazy_land::gone(self.id());
        if land_echo_card() {
            LANDED.lock().unwrap_or_else(|e| e.into_inner()).remove(&(self.id() as u64));
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        if self.kept.get_mut().unwrap_or_else(|e| e.into_inner()).1 {
            KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        }
        let window = self.window;
        if self.mapped && window {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        } else if self.mapped {
            // A write-combined buffer's (`wc_bar`), counted with card sides.
            CARD_BYTES[0].fetch_sub(self.width(), Ordering::Relaxed);
        }
        // A card side reused from the free list may be bigger than the copy
        // (`card_reused` counted the slack).
        let width = if self.card.is_some() && !window && !self.mapped { self.width() } else { 0 };
        if let Some(card) = &mut self.card {
            if window {
                if !self.card_given.load(Ordering::Relaxed) {
                    WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
                }
            } else {
                CARD_BYTES[0].fetch_sub(card.size.max(width), Ordering::Relaxed);
            }
            if card.before.get_mut().unwrap_or_else(|e| e.into_inner()).is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
        if width > 0 && crate::cardlife::on() {
            pool_card(&self.buffer, width);
        }
    }
}

/// Whether a copy's snapshot is kept from one submission to the next and
/// only the pieces that changed in between are taken again
/// (`VICTORY_KEEP_SNAPSHOTS=1`; off by default).
///
/// A snapshot is the copy's bytes before a submission, to find what its
/// shaders wrote. Taken anew for every submission it is 1,050 MB of copying
/// a frame (72-86 ms in gameplay, runs 61 and 62) for buffers of which
/// 100 MB changed. Kept, a piece of it is taken again only after something
/// changed the copy there: a refresh from title memory ([`Shadow::copy`]),
/// shader writes found after a submission, or the bytes put back then
/// ([`Shadow::copy_back`]).
///
/// What it assumes, and why it is not on by default: that nothing else
/// writes a copy. A shader that writes a buffer through a view we did not
/// declare as written (we declare the unordered-access views of shaders
/// that can store) changes the copy unseen; with a fresh snapshot that
/// write is simply never put back, with a kept one it would be taken for a
/// write of a later submission and put back then, over whatever the title
/// wrote there since.
fn keeps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_SNAPSHOTS").is_some_and(|v| v == "1"))
}

/// Bytes of the snapshots kept, and the most that may be.
static KEPT_BYTES: AtomicU64 = AtomicU64::new(0);
/// `VICTORY_KEEP_SNAPSHOTS_MB`, 256 unless set (it was 768: run 80, with
/// kept snapshots beside copies in the card's memory, ran the PC out of
/// memory in 27 s; kept snapshots are the PC's memory, all of it resident).
fn kept_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_KEEP_SNAPSHOTS_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(256) << 20
    })
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

// xseriesrecomp: with `VICTORY_PARTIAL_STAMP=1` a refresh that covers only
// part of a 64 KiB page remembers which bytes of the page it made current.
// Without it such a page stays "never taken" and every later refresh of any
// part of it copies that part again, although nothing in it was written.
/// What [`Shadow::nothing_new`] last answered yes to.
#[derive(Default)]
struct Stamp {
    from: usize,
    to: usize,
    epoch: u64,
    ahead: u64,
    changes: u64,
    /// The bits alone gave the answer: the asked ranges do not matter.
    known: bool,
    valid: bool,
}

thread_local! {
    /// The vectors of runs and of pages taken before that [`Shadow::copy_stale`]
    /// fills, kept by the thread between updates (`VICTORY_UPDATE_SCRATCH`).
    static SCRATCH: std::cell::RefCell<(Vec<(usize, usize, bool)>, Vec<(usize, u64)>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Whether an update keeps its vectors of runs and pages in the thread's
/// scratch, locks `ranged` once and does not look up the written parts of
/// pages when none was taken before (`VICTORY_UPDATE_SCRATCH=1`; off unless
/// exactly `1`, read once).
///
/// All threads' updates spent 11 ms a frame outside the copying and the
/// write-watch asking, in some 20,000 updates: two vectors made and dropped
/// in each, `ranged` locked twice, the journal locked to look up parts for
/// an empty list of pages. What could break: a vector kept by a thread that
/// panicked in an update is dropped with it (the scratch is taken out for
/// the update and put back at its end, so a panic loses it, nothing else);
/// `ranged`'s lock is held across the copying of the bytes of one update,
/// where `copied`'s lock, always taken first, was held already.
fn update_scratch() -> bool {
    crate::asked_for!("VICTORY_UPDATE_SCRATCH")
}

/// [`Stamp`] without a lock (`VICTORY_NOTHING_FAST=1`): a sequence number
/// that is odd while a writer changes the fields, so that a reader that sees
/// the same even number before and after its reads has a whole stamp. A
/// writer that finds another writing leaves its stamp unstored (the next
/// question works the answer out again).
#[derive(Default)]
struct FastStamp {
    seq: AtomicU64,
    from: AtomicUsize,
    to: AtomicUsize,
    epoch: AtomicU64,
    ahead: AtomicU64,
    changes: AtomicU64,
    /// Bit 0: `known`; bit 1: `valid`.
    flags: AtomicU8,
}

impl FastStamp {
    /// Whether the stamp holds a yes that covers `[from, to)` as of these
    /// epochs.
    fn holds(&self, from: usize, to: usize, epoch: u64, ahead: u64, changes: u64) -> bool {
        let before = self.seq.load(Ordering::Acquire);
        if before & 1 == 1 {
            return false;
        }
        let flags = self.flags.load(Ordering::Relaxed);
        let (f, t) = (self.from.load(Ordering::Relaxed), self.to.load(Ordering::Relaxed));
        let (e, a, c) = (self.epoch.load(Ordering::Relaxed), self.ahead.load(Ordering::Relaxed), self.changes.load(Ordering::Relaxed));
        std::sync::atomic::fence(Ordering::Acquire);
        if self.seq.load(Ordering::Relaxed) != before {
            return false;
        }
        flags & 2 != 0 && c == changes && e == epoch && (flags & 1 != 0 || a == ahead) && f <= from && to <= t
    }

    fn store(&self, stamp: &Stamp) {
        let before = self.seq.load(Ordering::Relaxed);
        if before & 1 == 1 || self.seq.compare_exchange(before, before + 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
            return;
        }
        self.from.store(stamp.from, Ordering::Relaxed);
        self.to.store(stamp.to, Ordering::Relaxed);
        self.epoch.store(stamp.epoch, Ordering::Relaxed);
        self.ahead.store(stamp.ahead, Ordering::Relaxed);
        self.changes.store(stamp.changes, Ordering::Relaxed);
        self.flags.store(u8::from(stamp.known) | (u8::from(stamp.valid) << 1), Ordering::Relaxed);
        self.seq.store(before + 2, Ordering::Release);
    }
}

/// Whether a copy's stamp is read and written without a lock
/// (`VICTORY_NOTHING_FAST=1`; off unless exactly `1`, read once; needs
/// `VICTORY_REFRESH_STAMP=1`). The stamp's mutex was locked and unlocked by
/// every question of the pass that tells copies copying nothing (9,000 to
/// 21,000 a frame) and the threads asking the same copy waited for each
/// other. What it assumes beyond the stamp's own rules: the sequence
/// number's reads and writes order the fields (acquire/release as in a
/// seqlock). A reader that races a writer answers no and works the answer
/// out, never yes from half a stamp.
fn nothing_fast() -> bool {
    crate::asked_for!("VICTORY_NOTHING_FAST")
}

/// Whether a refresh first asks a constant-size token of all writes and
/// landings instead of scanning the epochs of its pages and taking the
/// journal and copy locks (`VICTORY_REFRESH_GLOBAL=1`; off unless exactly `1`,
/// read once). A frame asked thousands of copies twice or more, and a single
/// copy just before shaders write it; the second and later questions of a
/// copy could all be answered from a token that names every invalidation.
///
/// A hit reuses only an answer that was proved to copy nothing while the same
/// watch epoch, asking epoch and copy generation stood. Those change on every
/// write-watch note, landing, asking change and update of this copy's notes,
/// so an unrelated write only makes the answer miss and fall back to the
/// range check; it cannot make a stale yes pass. What could break the picture:
/// a write or landing that reaches title memory without going through those
/// notes (as a write through another view of its pages would) would leave a
/// yes standing, and the card would read bytes older than the title's. The
/// existing range stamp leans on the very same notes.
pub(crate) fn refresh_global() -> bool {
    crate::asked_for!("VICTORY_REFRESH_GLOBAL")
}

/// Since the last frame line: refreshes answered by the global token instead
/// of the page-epoch scan and the journal and copy locks ([`refresh_global`]).
pub(crate) static GLOBAL_HITS: AtomicU64 = AtomicU64::new(0);

impl Stamp {
    /// Whether this yes still answers a question about `[from, to)` at the
    /// epochs and generation given. With the range switch the epoch is the
    /// sum of the pages of the stamped range, so a write outside it does not
    /// end the answer.
    fn hits(&self, from: usize, to: usize, epoch: u64, ahead: u64, changes: u64) -> bool {
        self.valid
            && self.changes == changes
            && self.epoch == epoch
            && (self.known || self.ahead == ahead)
            && self.from <= from
            && to <= self.to
    }
}

#[cfg(test)]
mod land_echo_card_tests {
    #[test]
    fn a_page_hash_sees_one_changed_byte_and_word_order() {
        let mut page = vec![0u8; super::KERNEL_PAGE];
        for (i, b) in page.iter_mut().enumerate() {
            *b = (i * 7) as u8;
        }
        let was = super::page_hash(&page);
        assert_eq!(was, super::page_hash(&page));
        for at in [0, 9, 2047, 4095] {
            let mut other = page.clone();
            other[at] ^= 1;
            assert_ne!(was, super::page_hash(&other), "byte {at}");
        }
        let mut swapped = page.clone();
        swapped.copy_within(0..8, 8);
        swapped[..8].copy_from_slice(&page[8..16]);
        assert_ne!(was, super::page_hash(&swapped));
    }
}

#[cfg(test)]
mod hash_stale_tests {
    use super::*;

    /// A hash skipped because no shader wrote the copy is remembered on the
    /// copy, until the whole side is hashed again before a compare.
    #[test]
    fn a_skipped_hash_is_not_forgotten_before_the_next_compare() {
        let side = [0u8; 4096];
        // SAFETY: `side` lives through the copy, which is never let go.
        let copy = Shadow::unbacked(0x1000, side.as_ptr().cast_mut(), side.len() as u64, true);
        assert!(!copy.card_hash_stale());
        copy.card_note_hash_skipped();
        assert!(copy.card_hash_stale());
        copy.card_hash_restored();
        assert!(!copy.card_hash_stale());
        let without = Shadow::unbacked(0x2000, side.as_ptr().cast_mut(), side.len() as u64, false);
        without.card_note_hash_skipped();
        assert!(!without.card_hash_stale());
    }
}

#[cfg(test)]
mod stamp_tests {
    use super::Stamp;

    #[test]
    fn global_refresh_stamp_requires_all_invalidators_and_coverage() {
        let cache = super::FastStamp::default();
        assert!(!cache.holds(100, 200, 7, 3, 1));
        cache.store(&Stamp {
            from: 100,
            to: 200,
            epoch: 7,
            ahead: 3,
            changes: 1,
            known: false,
            valid: true,
        });
        assert!(cache.holds(100, 200, 7, 3, 1));
        assert!(cache.holds(120, 180, 7, 3, 1));
        for (from, to, epoch, ahead, changes) in [
            (99, 200, 7, 3, 1),
            (100, 201, 7, 3, 1),
            (100, 200, 8, 3, 1),
            (100, 200, 7, 4, 1),
            (100, 200, 7, 3, 2),
        ] {
            assert!(!cache.holds(from, to, epoch, ahead, changes));
        }
        cache.seq.store(3, std::sync::atomic::Ordering::Release);
        assert!(!cache.holds(100, 200, 7, 3, 1));
    }

    #[test]
    fn a_stamp_ends_only_with_a_change_of_what_it_leaned_on() {
        let stamp = Stamp {
            from: 100,
            to: 200,
            epoch: 7,
            ahead: 3,
            changes: 1,
            known: false,
            valid: true,
        };
        assert!(stamp.hits(120, 180, 7, 3, 1));
        assert!(!stamp.hits(90, 180, 7, 3, 1));
        assert!(!stamp.hits(120, 210, 7, 3, 1));
        assert!(!stamp.hits(120, 180, 8, 3, 1));
        assert!(!stamp.hits(120, 180, 7, 4, 1));
        assert!(!stamp.hits(120, 180, 7, 3, 2));
        let known = Stamp { known: true, ..stamp };
        assert!(known.hits(120, 180, 7, 4, 1));
        assert!(!known.hits(120, 180, 8, 3, 1));
        assert!(!Stamp { valid: false, ..stamp }.hits(120, 180, 7, 3, 1));
    }
}

/// Whether a copy remembers its last "nothing new" and answers the same
/// question again with one compare while no write was noted and nothing of
/// the copy changed (`VICTORY_REFRESH_STAMP=1`; off by default).
///
/// 7,810 of 8,775 refreshes a frame found nothing to copy and each still
/// locked three tables of the copy and walked the journal. What it assumes:
/// every change that can turn the answer into a no ends in a bump of the
/// write-watch epoch (a page noted written, a bit of the blocks' tables
/// changed), of the asked-ranges epoch (the submission's asking set or
/// ended), or of the copy's own generation (what was copied, which ranges
/// were taken whole, which ranges shaders may be writing). What can go
/// wrong: a change that bumps none of them (a new place that clears a block's
/// bit or notes a page without going through the table functions) leaves a
/// copy believed current while the title wrote it: stale bytes for shaders.
/// `VICTORY_REFRESH_STAMP_RANGE=1` makes the epoch in the stamp the sum of
/// the pages it covers, so a write to a page elsewhere no longer ends every
/// copy's answer at once; it does not change what the yes means.
fn refresh_stamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_STAMP").is_some_and(|v| v == "1"))
}

fn partial_stamp() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PARTIAL_STAMP").is_some_and(|v| v == "1"))
}

/// Byte ranges (offsets in one page, `lo < hi`) of a page that were copied
/// as of one write-watch asking (`stamp`). They are current while the
/// page's last reported write is not after `stamp`: the watch reports
/// writes of the whole page, wherever in it they fall.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Covered {
    stamp: u64,
    n: usize,
    ranges: [(u32, u32); Covered::MAX],
}

impl Covered {
    /// Ranges kept per page; when a fifth would come, the smallest goes.
    const MAX: usize = 4;

    /// Whether the ranges are still true given the page's last write.
    fn current(&self, write: u64) -> bool {
        self.stamp != 0 && write <= self.stamp
    }

    /// Whether `[lo, hi)` lies inside one range.
    fn covers(&self, lo: u32, hi: u32) -> bool {
        self.ranges[..self.n].iter().any(|&(a, e)| a <= lo && hi <= e)
    }

    /// `[lo, hi)` was copied at asking `now`, and the page's last write
    /// was `write`. If the earlier ranges are current they stay (nothing
    /// was written since they were taken, so they hold at `now` too) and
    /// the new one is joined to those it touches; else they are dropped.
    fn note(&mut self, lo: u32, hi: u32, write: u64, now: u64) {
        if !self.current(write) {
            self.n = 0;
        }
        self.stamp = now;
        let (mut lo, mut hi) = (lo, hi);
        let mut kept = [(0u32, 0u32); Covered::MAX + 1];
        let mut k = 0;
        for &(a, e) in &self.ranges[..self.n] {
            if a <= hi && lo <= e {
                (lo, hi) = (lo.min(a), hi.max(e));
            } else {
                kept[k] = (a, e);
                k += 1;
            }
        }
        kept[k] = (lo, hi);
        k += 1;
        if k > Covered::MAX {
            let smallest = (0..k).min_by_key(|&i| kept[i].1 - kept[i].0).unwrap_or(0);
            kept[smallest] = kept[k - 1];
            k -= 1;
        }
        self.ranges[..k].copy_from_slice(&kept[..k]);
        self.n = k;
    }
}

#[cfg(test)]
mod partial_tests {
    use super::*;

    #[test]
    fn covered_ranges_join_and_expire() {
        let mut c = Covered::default();
        assert!(!c.current(0));
        c.note(100, 200, 0, 5);
        assert!(c.current(5) && !c.current(6));
        assert!(c.covers(100, 200) && c.covers(120, 130) && !c.covers(90, 130) && !c.covers(150, 250));
        // A touching range joins, still current: both hold at asking 7.
        c.note(200, 300, 5, 7);
        assert!(c.covers(100, 300) && c.current(7) && !c.current(8));
        // A separate one is kept beside them.
        c.note(1000, 1100, 7, 9);
        assert!(c.covers(100, 300) && c.covers(1000, 1100) && !c.covers(300, 1000));
        // A range bridging both joins all.
        c.note(250, 1000, 9, 10);
        assert!(c.covers(100, 1100) && c.n == 1);
        // A write after the stamp drops what was held.
        c.note(5000, 5100, 11, 12);
        assert!(!c.covers(100, 300) && c.covers(5000, 5100) && c.n == 1 && c.current(12));
    }

    #[test]
    fn covered_drops_the_smallest_when_full() {
        let _watch = crate::test_serial::watch();
        let mut c = Covered::default();
        for i in 0..4u32 {
            c.note(i * 1000, i * 1000 + 100 * (i + 1), 0, 3);
        }
        assert_eq!(c.n, 4);
        c.note(9000, 9500, 3, 4);
        assert_eq!(c.n, 4);
        assert!(!c.covers(0, 100) && c.covers(3000, 3400) && c.covers(9000, 9500));
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base) {
            None => false,
            Some(0) => true,
            Some(&at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for k in (0..16).filter(|k| parts >> k & 1 != 0) {
                let (a, b) = ((page * PAGE + k * PART).max(from), (page * PAGE + (k + 1) * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod landing_tests {
    use super::{KERNEL_PAGE, Shadow};

    /// A page that only a landing wrote is not sent up again; one the title
    /// wrote too is, and so is every page no landing was noted in.
    #[test]
    fn what_a_landing_wrote_is_not_sent_up_again() {
        const PAGES: usize = 6;
        let room = vec![7u8; (PAGES + 1) * KERNEL_PAGE];
        let title = room.as_ptr() as usize;
        let title = title.next_multiple_of(KERNEL_PAGE);
        let mut side = vec![7u8; PAGES * KERNEL_PAGE];
        let copy = Shadow::unbacked(title as u64, side.as_mut_ptr(), side.len() as u64, true);
        let write = |page: usize| {
            // SAFETY: in `room`.
            unsafe { ((title + page * KERNEL_PAGE + 9) as *mut u8).write_volatile(8) }
        };
        let page = |from: usize, to: usize| (title + from * KERNEL_PAGE, title + to * KERNEL_PAGE);
        copy.note_landing(KERNEL_PAGE, 4 * KERNEL_PAGE);
        // Page 2: the title's too.
        write(2);
        let (from, to) = page(0, 6);
        copy.take_landed(from, to);
        let mut dirty = copy.take_dirty();
        dirty.sort_unstable();
        let part = |a: usize, b: usize| (a * KERNEL_PAGE, b * KERNEL_PAGE);
        assert_eq!(super::joined(dirty), [part(0, 1), part(2, 3), part(4, 6)]);
        assert_eq!(side[2 * KERNEL_PAGE + 9], 8);
        // Looked at: from here on as any other.
        let (from, to) = page(1, 2);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), [part(1, 2)]);
        // In part: looked at again when the rest is.
        copy.note_landing(3 * KERNEL_PAGE, 3 * KERNEL_PAGE + 1);
        let (from, to) = page(3, 4);
        copy.take_landed(from, from + 100);
        copy.take_landed(from, to);
        assert_eq!(copy.take_dirty(), []);
        drop(room);
    }
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

#[cfg(test)]
mod stale_tests {
    use super::*;

    #[test]
    fn pages_never_taken_are_stale_written_or_not() {
        let base = 0x100;
        let copied = [5, 0, 5, 5];
        let at = |page: usize| page * PAGE;
        // Page 0x101 was never taken; page 0x102 was written after it was
        // taken, page 0x103 before.
        let written = [(0x102, 6), (0x103, 4)];
        assert_eq!(stale_pages_in(base, &copied, at(0x100), at(0x104), &written), [0x101, 0x102]);
        // Part of a page counts as the page; pages outside the copy do not.
        assert_eq!(stale_pages_in(base, &copied, at(0x101) + 8, at(0x101) + 16, &[]), [0x101]);
        assert!(stale_pages_in(base, &copied, at(0x104), at(0x106), &[(0x104, 9)]).is_empty());
    }
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. With [`window_unify`] at 3 a window also goes, idle or not, when
/// nothing holds it ([`free_window`]) and another window alive holds its
/// memory whole: its names then take that one. Called before a submission
/// starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    #[allow(clippy::type_complexity)]
    let (gone, moved, heated): (Vec<Arc<Shadow>>, Vec<Arc<Shadow>>, Vec<Arc<Shadow>>) = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                    && crate::host::references(&s.buffer) == 1
            })
            .map(|(key, _)| *key)
            .collect();
        let gone: Vec<Arc<Shadow>> = idle.into_iter().filter_map(|key| map.remove(&key)).collect();
        // Copies of memory a window in place holds whole are not needed
        // (its asks find that window first): from level 2 on.
        let in_place: Vec<Arc<Shadow>> = if window_unify() >= 2 && crate::zerocopy::level() > 0 {
            let keys: Vec<(u64, u64)> = map.iter().filter(|(key, s)| free_window(s) && held_in_place(**key)).map(|(key, _)| *key).collect();
            keys.into_iter().filter_map(|key| map.remove(&key)).collect()
        } else {
            Vec::new()
        };
        let mut moved: Vec<Arc<Shadow>> = if window_unify() >= 3 {
            let held: Vec<(u64, u64)> = map
                .iter()
                .filter(|(key, s)| free_window(s) && held_elsewhere(&map, **key))
                .map(|(key, _)| *key)
                .collect();
            // (Looked at again as they go: the one that held it may be one.)
            held.into_iter()
                .filter_map(|key| if held_elsewhere(&map, key) { map.remove(&key) } else { None })
                .collect()
        } else {
            Vec::new()
        };
        moved.extend(in_place);
        let heated = if window_heat() { swap_heat(&mut map) } else { Vec::new() };
        if window_unify() > 0 {
            // Names of windows gone take another on their next ask.
            NAMES
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|_, (span, weak)| map.get(span).is_some_and(|s| std::ptr::eq(Arc::as_ptr(s), weak.as_ptr())));
        }
        (gone, moved, heated)
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    if !moved.is_empty() {
        let (went, bytes) = (moved.len(), moved.iter().map(|s| s.len).sum::<u64>());
        UNIFIED[6].fetch_add(went as u64, Ordering::Relaxed);
        UNIFIED[7].fetch_add(bytes, Ordering::Relaxed);
        crate::host::trail(|| {
            format!("sweep: {went} windows of title memory ({} KiB) let go for others that hold them", bytes >> 10)
        });
    }
    for shadow in gone.into_iter().chain(moved).chain(heated) {
        retire_window(shadow);
    }
}

/// Whether another window of `map` than the one at `key` holds all of its
/// memory, and holds it for an ask without a length too: a window that ends
/// where its 4 MiB cell ends goes only for one that ends there as well, so
/// that a root view reads no further than it did.
fn held_elsewhere(map: &BTreeMap<(u64, u64), Arc<Shadow>>, key: (u64, u64)) -> bool {
    holds_elsewhere(overlapping(map, key.0, key.0 + key.1).map(|(span, _)| *span), key) || held_in_place(key)
}

/// Whether a window of `crate::zerocopy` (the title's own pages, no copy)
/// holds all of `key`'s memory, with the same rule for the cell's end:
/// the copy of it is no longer needed (its asks find the window in place
/// first, [`crate::zerocopy::found`]).
fn held_in_place(key: (u64, u64)) -> bool {
    let end = key.0 + key.1;
    let (cell, cells) = window_of(key.0, end, WINDOW);
    crate::zerocopy::holds(key.0, end, end == cell + cells)
}

/// [`held_elsewhere`] of the windows `spans` (start, bytes).
fn holds_elsewhere(mut spans: impl Iterator<Item = (u64, u64)>, key: (u64, u64)) -> bool {
    let end = key.0 + key.1;
    let (cell, cells) = window_of(key.0, end, WINDOW);
    let tail = end == cell + cells;
    spans.any(|(start, bytes)| (start, bytes) != key && start <= key.0 && start + bytes >= end && (!tail || start + bytes == end))
}

/// Lets go of a window taken out of [`LOOSE`] (under its write lock, with
/// nothing holding it): its CPU side is decommitted or discarded if asked
/// for, and the rest goes when submissions in the air have run
/// (`crate::host::retire`).
fn retire_window(shadow: Arc<Shadow>) {
    LET_GO[0].fetch_add(1, Ordering::Relaxed);
    LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
    if cpu_decommit() {
        // Removal was under the table's write lock. Unwrapping atomically
        // excludes strong readers and prevents the card registry's weak
        // references from being upgraded. Arc::get_mut would never work
        // for a copy that still has one of those weak registrations.
        match Arc::try_unwrap(shadow) {
            Ok(mut unique) => {
                unique.decommit_retired_cpu();
                crate::host::retire(unique);
            }
            Err(shared) => {
                // Still shared: keep the existing discard behaviour when
                // it was asked for; decommit needs exclusive ownership.
                if cpu_discard() { shared.discard_cpu_side(); }
                crate::host::retire(shared);
            }
        }
    } else {
        if cpu_discard() { shadow.discard_cpu_side(); }
        // The normal retirement still protects card-side references.
        crate::host::retire(shadow);
    }
}

/// For the memory line: host copies alive and their bytes, of them the
/// windows of memory outside buffers and their bytes, and the snapshot
/// buffers kept for reuse and the bytes they reserve.
pub(crate) fn memory() -> [u64; 6] {
    let (windows, window_bytes) = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    let (kept, kept_bytes) = {
        let pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        (pool.len() as u64, pool.iter().map(|v| v.capacity() as u64).sum::<u64>())
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
        kept,
        kept_bytes,
    ]
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}


thread_local! {
    /// `VICTORY_ADAPTIVE`: why this thread's last stamp check missed, for
    /// the walk that follows it ([`Shadow::note_walked`]); and its turn, for
    /// timing every sixteenth.
    static QUIET_MISS: std::cell::Cell<Option<crate::adapt::Miss>> = const { std::cell::Cell::new(None) };
    static QUIET_TURN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// What a proof of a range leans on (`Shadow::quiet_snapshot`): the copy's
/// clears so far, the first block, each block's change counter.
struct QuietSnapshot {
    clears: u64,
    first: usize,
    counters: Vec<u64>,
}

/// Kernel pages (4 KiB) of a 64 KiB block.
const PART: usize = PAGE / 16;

/// The 4 KiB parts of `block` that `[from, to)` touches, a bit each.
fn parts_touched(block: usize, from: usize, to: usize) -> u16 {
    let (lo, hi) = ((block * PAGE).max(from), ((block + 1) * PAGE).min(to));
    if lo >= hi {
        return 0;
    }
    let (a, b) = ((lo - block * PAGE) / PART, (hi - block * PAGE).div_ceil(PART));
    (((1u32 << b) - (1u32 << a)) & 0xffff) as u16
}

/// The 4 KiB parts of `block` whose bytes in the copy (`[start, end)`) all
/// lie in `[from, to)`: those the range holds whole, and those the copy has
/// nothing of.
fn parts_held(block: usize, from: usize, to: usize, start: usize, end: usize) -> u16 {
    let mut parts = 0u16;
    for k in 0..16 {
        let (a, b) = ((block * PAGE + k * PART).max(start), (block * PAGE + (k + 1) * PART).min(end));
        if a >= b || (from <= a && b <= to) {
            parts |= 1 << k;
        }
    }
    parts
}

/// A refresh walked `[from, to)` (it trusted the watch, the guards or the
/// journal): the census's "checked", and `VICTORY_ADAPTIVE`'s count of it.
/// What the blocks' counters answer (`Shadow::quiet_check`) is not walked
/// and not counted here.
fn census_checked(from: usize, to: usize) {
    crate::access::census::count(crate::access::census::Looked::Checked, from, to - from, 0);
    crate::adapt::checked(to - from);
}

/// Blocks of quiet memory between two stale runs of one refresh that are
/// walked with them, so that the runs are one asking and one walk
/// (`VICTORY_STALE_GAP=<blocks>`; 0, each run its own, unless set; read once).
///
/// The title's big heap is refreshed whole some ten times a frame and, of
/// its 2,800 blocks, a few moved each time: 95 walks a frame (6.6 ms, 70
/// microseconds each, 347 MB walked, of which the asking of the write
/// watch or the guards is most) where the stale runs lie some blocks
/// apart. A walk of a run is an asking and a pass over its pages; the
/// blocks in a gap are proved current, so a walk over them finds nothing
/// newer than the copy holds and copies nothing: the walk of the whole
/// range, which is what a refresh did before the blocks' counters, is the
/// limit. What changes: fewer askings, each over a longer range (some
/// 50 nanoseconds a block more). With 32 blocks, if a refresh's runs fall
/// from about 9 to 3, 2 to 4 ms a frame of the threads' time.
fn stale_gap() -> usize {
    static GAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *GAP.get_or_init(|| std::env::var("VICTORY_STALE_GAP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `runs` (byte ranges, in order, apart) with those at most `gap` blocks
/// apart joined.
fn merge_stale_runs(runs: Vec<(usize, usize)>, gap: usize) -> Vec<(usize, usize)> {
    if gap == 0 || runs.len() < 2 {
        return runs;
    }
    let mut out: Vec<(usize, usize)> = Vec::with_capacity(runs.len());
    for (a, b) in runs {
        match out.last_mut() {
            Some(last) if a - last.1 <= gap * PAGE => last.1 = b,
            _ => out.push((a, b)),
        }
    }
    out
}

#[cfg(test)]
mod stale_gap_tests {
    use super::{PAGE, merge_stale_runs};

    #[test]
    fn stale_runs_a_few_blocks_apart_are_one_walk() {
        let runs = vec![(0, PAGE), (3 * PAGE, 4 * PAGE), (40 * PAGE, 41 * PAGE)];
        assert_eq!(merge_stale_runs(runs.clone(), 0), runs);
        assert_eq!(merge_stale_runs(runs.clone(), 2), vec![(0, 4 * PAGE), (40 * PAGE, 41 * PAGE)]);
        assert_eq!(merge_stale_runs(runs, 100), vec![(0, 41 * PAGE)]);
        assert!(merge_stale_runs(Vec::new(), 4).is_empty());
    }
}

impl Shadow {
    /// The host GPU address of a title address inside the buffer."""
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + (address - self.start)
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        address.checked_sub(self.start).filter(|&at| at < self.len)
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        (self.start + self.len).saturating_sub(address)
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.start + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Title memory `[start, start + len)` in place: `placed` is a buffer
    /// over it in a heap opened on it. Shaped as a copy so that everything
    /// that binds, views or keeps a copy works on it unchanged; what
    /// copies does nothing ([`Shadow::update`], [`Shadow::gpu_writes`]).
    pub(crate) fn placed(placed: crate::inplace::Placed, start: u64, len: u64, window: bool) -> Shadow {
        crate::host::name(&placed.buffer, || format!("title memory {start:#x}+{len:#x} in place"));
        let mut shadow = Shadow::new(placed.buffer, start as *mut u8, placed.gpu, start, len);
        // Not a copy: not counted with them, and nothing asks what the
        // title wrote there.
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(len, Ordering::Relaxed);
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.window = window;
        shadow.place = Some((placed.heaps, placed.bias));
        shadow
    }

    /// Brings `len` bytes at `address` up to date when `list` is submitted,
    /// and keeps the copy alive until the list is reset.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        self.bound();
        let len = len.min(self.start + self.len - address);
        list.defer_refresh(self, address as usize, len as usize);
    }

    /// With `crate::cardlife`: a title buffer's card side is bound now (by
    /// a view a draw names, or a refresh a list asks for).
    pub(crate) fn bound(&self) {
        if let Some(card) = &self.card
            && !self.window
            && crate::cardlife::on()
        {
            let frame = crate::frame::current();
            if card.life.bound.load(Ordering::Relaxed) != frame {
                card.life.bound.store(frame, Ordering::Relaxed);
                card.life.frames.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        // SAFETY: a live buffer.
        *self.width.get_or_init(|| unsafe { self.buffer.GetDesc() }.Width)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        let pages = (start + len).div_ceil(PAGE as u64) - start / PAGE as u64;
        LIVE[0].fetch_add(1, Ordering::Relaxed);
        LIVE[1].fetch_add(len, Ordering::Relaxed);
        Shadow {
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            buffer,
            data: std::sync::atomic::AtomicPtr::new(data),
            gpu,
            start,
            len,
            copied: Mutex::new(vec![0; pages as usize]),
            partial: Mutex::default(),
            ranged: Mutex::default(),
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            changes: AtomicU64::new(0),
            stamp: Mutex::default(),
            stamp_fast: FastStamp::default(),
            stamp_global: FastStamp::default(),
            quiet_blocks: if crate::adapt::on() {
                let first = start as usize / PAGE;
                let last = (start + len) as usize;
                (first..last.div_ceil(PAGE)).map(|_| AtomicU64::new(0)).collect()
            } else {
                Box::default()
            },
            quiet_clears: AtomicU64::new(0),
            flights: Mutex::default(),
            before: Mutex::default(),
            merging: RwLock::default(),
            kept: Mutex::default(),
            used: AtomicU64::new(crate::host::moment()),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            wc: AtomicU8::new(0),
            mapped: false,
            place: None,
            heat: [AtomicU64::new(1), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
            in_vram: false,
            card_given: Default::default(),
            whole_first: Default::default(),
            #[cfg(feature = "diagnostics")]
            census: Default::default(),
        }
    }

    /// What the bind census keeps of it (`crate::readcensus`).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn census(&self) -> &crate::readcensus::Seen {
        &self.census
    }

    /// Whether it is a window of title memory outside buffers.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn is_window(&self) -> bool {
        self.window
    }

    /// Where the CPU's side is (null: none, see [`Shadow::cpu_less`]).
    fn cpu(&self) -> *mut u8 {
        self.data.load(Ordering::Acquire)
    }

    /// A copy of the CPU side's bytes `[at, at + n)` (offsets), if the copy
    /// has one and holds them. For `VICTORY_GPU_RESIDENT_WHO`: what the
    /// card wrote is what differs from it before a merge. Under the CPU
    /// side's lock, as a merge reads it.
    pub(crate) fn cpu_side_bytes(&self, at: usize, n: usize) -> Option<Vec<u8>> {
        self.card.as_ref()?;
        if self.cpu_less() || at.checked_add(n)? > self.len as usize {
            return None;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let cpu = self.cpu();
        if cpu.is_null() {
            return None;
        }
        // SAFETY: inside the mapping of the CPU side (checked above), read
        // under the lock its merges take.
        Some(unsafe { std::slice::from_raw_parts(cpu.add(at), n) }.to_vec())
    }

    /// Whether this copy is title memory placed in a host buffer instead of
    /// a copy of it: there is no fetch of its own to make.
    pub(crate) fn is_placed(&self) -> bool {
        self.place.is_some()
    }

    /// Whether the copy's memory is known to be write-watched or guarded:
    /// a CPU write to it is seen by the next refresh, whatever came first.
    pub(crate) fn watch_known(&self) -> bool {
        matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
    }

    /// The copy's own `Arc`, once it has a card side ([`carded`]).
    pub(crate) fn arc(&self) -> Option<Arc<Shadow>> {
        self.card.as_ref()?.me.get()?.upgrade()
    }

    /// The ranges (title addresses) shaders of submissions not yet copied
    /// back may be writing, of those meeting `[from, to)`.
    pub(crate) fn pending_over(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().copied().filter(|&(a, e)| a < to && e > from).collect()
    }

    /// Copies `[from, to)` (title addresses) from title memory into the CPU
    /// side whatever the write watch says, outside what shaders may be
    /// writing, and sends it to the card side with the next submission, as
    /// [`send_copied`] does for one copy. Returns the bytes copied.
    pub(crate) fn recopy(&self, from: usize, to: usize) -> usize {
        if self.place.is_some() || self.cpu().is_null() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        let busy = self.pending_over(from, to);
        outside(from, to, busy).into_iter().map(|(a, b)| self.copy(a, b)).sum()
    }

    /// Whether this copy has a card side and no CPU side (yet).
    pub(crate) fn cpu_less(&self) -> bool {
        self.card.is_some() && self.cpu().is_null()
    }

    /// Of a copy with a card side and no CPU side: makes the side, as
    /// ordinary memory, from title memory as it is now, and sends all of it
    /// up again (the compare of shader writes needs the two sides equal, and
    /// what the title wrote since the last refresh is only in title memory).
    /// Returns whether the copy has a CPU side now. Called on the submitting
    /// thread, before the submission takes what changed.
    fn give_cpu_side(&self) -> bool {
        let Some(card) = &self.card else {
            return true;
        };
        if !self.cpu().is_null() {
            return true;
        }
        card.life.cpu_used.store(crate::host::moment(), Ordering::Relaxed);
        // Taken by `crate::ram::idle`: the same pages again, rebuilt from
        // title memory.
        if let Some(plain) = card.plain.get() {
            let began = std::time::Instant::now();
            if !plain.recommit() {
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| tracing::warn!(len = self.len, "no memory to rebuild a CPU side asked for by a shader write; the write stays on the card"));
                return false;
            }
            plain.3.store(false, Ordering::Relaxed);
            crate::ram::idle::back(self.len);
            crate::host::copy_mapped(plain.0, self.start as *const u8, self.len as usize, false);
            self.data.store(plain.0, Ordering::Release);
            card.life.cpu_returns.fetch_add(1, Ordering::Relaxed);
            self.card_changed(0, self.len as usize);
            crate::ram::rebuilt(self.len, began.elapsed().as_micros() as u64);
            return true;
        }
        let Some(plain) = Plain::new(self.len) else {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(len = self.len, "no memory for a CPU side asked for by a shader write; the write stays on the card"));
            return false;
        };
        let at = plain.0;
        let _ = card.plain.set(plain);
        crate::host::copy_mapped(at, self.start as *const u8, self.len as usize, false);
        self.data.store(at, Ordering::Release);
        NO_CPU[2].fetch_add(1, Ordering::Relaxed);
        NO_CPU[3].fetch_add(self.len, Ordering::Relaxed);
        self.card_changed(0, self.len as usize);
        true
    }

    fn decommit_retired_cpu(&mut self) {
        if let Some(plain) = self.card.as_mut().and_then(|c| c.plain.get_mut()) {
            if plain.decommit() {
                self.data.store(std::ptr::null_mut(), Ordering::Release);
            }
        }
    }

    /// `VICTORY_RAM_IDLE` (`crate::ram::idle`), from the sweep with nothing
    /// in the air: if the CPU side (ordinary memory) was not needed by
    /// `rule` as of `now`, and nothing outstanding names it, the copy goes
    /// back to having no CPU side and the pages are decommitted. Returns
    /// the bytes given back. [`Shadow::give_cpu_side`] rebuilds the side
    /// from title memory at the next declared write.
    pub(crate) fn drop_idle_cpu_side(&self, now: u64, rule: crate::ram::idle::IdleRule) -> u64 {
        fn empty<T>(lock: &Mutex<T>, empty: impl FnOnce(&T) -> bool) -> bool {
            match lock.try_lock() {
                Ok(held) => empty(&held),
                Err(std::sync::TryLockError::Poisoned(e)) => empty(&e.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => false,
            }
        }
        let Some(card) = &self.card else { return 0 };
        let Some(plain) = card.plain.get() else { return 0 };
        if self.place.is_some() || self.cpu_less() || !plain.committed() {
            return 0;
        }
        if self.changes_only.load(Ordering::Relaxed) || self.wc.load(Ordering::Relaxed) == 2 {
            return crate::ram::idle::kept(crate::ram::idle::Kept::MoreThanMirror);
        }
        let rule = rule.after(card.life.cpu_returns.load(Ordering::Relaxed));
        if !crate::ram::idle::idle(card.life.cpu_used.load(Ordering::Relaxed), now, rule) {
            return crate::ram::idle::kept(crate::ram::idle::Kept::Used);
        }
        // Nothing that reads or writes the side may be under way: the
        // merges and landings take this shared.
        use crate::ram::idle::Kept;
        let Ok(_alone) = self.merging.try_write() else { return crate::ram::idle::kept(Kept::Busy) };
        if !(empty(&self.pending, Vec::is_empty) && empty(&self.flights, |f| f.0.is_empty())) {
            return crate::ram::idle::kept(Kept::Writing);
        }
        if !(empty(&self.before, Option::is_none) && empty(&card.dirty, Vec::is_empty)) {
            return crate::ram::idle::kept(Kept::ToSend);
        }
        // Notes of what went up are for merges of fetches made before a
        // send; with nothing in the air (the caller's word) and no range
        // declared, none is to come for this copy. (Landings noted since
        // the last refresh need no CPU side: without one a refresh reads
        // title memory, which holds them.)
        match card.sent.try_lock() {
            Ok(mut sent) => sent.0.clear(),
            Err(_) => return crate::ram::idle::kept(Kept::Busy),
        }
        let (start, len) = (self.start as usize, self.len as usize);
        // Card bytes newer than title memory (held by the lazy landing,
        // owned by the card) are merged through the CPU side: keep it.
        if crate::host::lazy_land::held_over(start, len)
            || crate::host::lazy_land::owes(self.id, start, len)
            || crate::host::gpu_owned::any() && crate::host::gpu_owned::cut(self, &[(start, start + len)]).is_some()
        {
            return crate::ram::idle::kept(crate::ram::idle::Kept::CardAhead);
        }
        let at = self.data.swap(std::ptr::null_mut(), Ordering::AcqRel);
        if !plain.decommit() {
            self.data.store(at, Ordering::Release);
            return 0;
        }
        plain.3.store(true, Ordering::Relaxed);
        crate::ram::idle::taken(self.len);
        self.len
    }

    /// Of a window or buffer let go: its CPU side's pages go back to the
    /// system now ([`cpu_discard`]).
    pub(crate) fn discard_cpu_side(&self) {
        if let Some(plain) = self.card.as_ref().and_then(|c| c.plain.get()).filter(|p| p.committed()) {
            use windows_sys::Win32::System::Memory::DiscardVirtualMemory;
            // SAFETY: the allocation `Plain::new` made, still owned by the
            // copy; its addresses stay valid.
            unsafe { DiscardVirtualMemory(plain.0.cast(), (plain.1 as usize).next_multiple_of(4096)) };
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        // Memory shaders write is never read in place from now on
        // (`crate::zerocopy`).
        crate::zerocopy::shader_writes(address, len.min(self.left(address)));
        // In place the shaders write title memory itself: no snapshot, no
        // compare, nothing to copy back, and no wait on its account.
        // shortcut: another host copy of the same bytes (a title buffer
        // inside this one with a copy of its own, a texture in it) is not
        // told: the card's writes are not seen by write watching.
        if self.place.is_some() {
            return;
        }
        // Write-combined title memory, which the title's CPU does not read
        // (`VICTORY_WC_NO_BACK`, and always for `VICTORY_WC_BAR`'s copies,
        // which the CPU would read through the bus): what shaders write stays
        // on the card.
        if (self.card.is_some() && wc_no_back() && self.len >= wc_no_back_min() || self.mapped && !self.window)
            && self.write_combined()
        {
            self.written.store(true, Ordering::Relaxed);
            WC_LEFT.fetch_add(len.min(self.left(address)), Ordering::Relaxed);
            return;
        }
        let len = len.min(self.left(address));
        // Title memory the console gives no GPU-write bit (`VICTORY_GPU_READONLY_SPLIT`)
        // is never written by shaders: only the rest is copied back.
        if crate::gpu_ro::enabled() {
            let from = address as usize;
            let to = from.saturating_add(len as usize);
            if crate::gpu_ro::overlaps(from, to) {
                for (a, b) in crate::gpu_ro::writable_parts(from, to) {
                    self.written.store(true, Ordering::Relaxed);
                    list.defer_gpu_write(self, a, b - a);
                }
                return;
            }
        }
        self.written.store(true, Ordering::Relaxed);
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); found once.
    fn write_combined(&self) -> bool {
        // 0 unknown, 1 no, 2 yes.
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.place.is_some() {
            return;
        }
        if self.cpu_less() && !self.give_cpu_side() {
            return;
        }
        if let Some(card) = &self.card {
            card.life.cpu_used.store(crate::host::moment(), Ordering::Relaxed);
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.changes.fetch_add(1, Ordering::SeqCst);
        self.quiet_clear(range.0, range.1);
        // With the copy-back on its own thread: counted for this submission
        // (once), whether or not an earlier one still holds the range.
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times.
        if pending.contains(&range) {
            return;
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        let total = self.len as usize;
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let snapshot = before.get_or_insert_with(|| pooled(total));
        if keeps() {
            // Piece by piece, and only the pieces not known current. A
            // piece the part holds whole is current from now on; of a
            // piece it holds partly only the part's bytes are taken, as
            // without the switch, and it is taken again next time (the
            // rest of it may belong to a range declared earlier, whose
            // bytes stay as they were taken).
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if kept.0.is_empty() {
                kept.0 = vec![false; self.pieces(0, total.max(1)).end];
            }
            for (from, to) in parts {
                if from >= to {
                    continue;
                }
                for piece in self.pieces(from, to) {
                    if kept.0[piece] {
                        continue;
                    }
                    let (lo, hi) = self.piece(piece);
                    let whole = from <= lo && hi <= to;
                    let (lo, hi) = (lo.max(from), hi.min(to));
                    // SAFETY: as below; `hi <= total`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(self.cpu().add(lo), snapshot.as_mut_ptr().add(lo), hi - lo);
                    }
                    kept.0[piece] = whole;
                }
            }
            return;
        }
        if wide_back() {
            // Noted, and taken with the submission's other snapshots when
            // its refreshes are done (`take_snapshots`): the range is
            // declared from here on, so nothing changes its bytes before
            // then. The snapshot's memory stays where it is until the
            // range is done with (`copy_back_done`).
            let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
            let (data, snapshot) = (self.cpu() as usize, snapshot.as_mut_ptr() as usize);
            snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, snapshot + from, to - from)));
            return;
        }
        for (from, to) in parts {
            if from < to {
                // SAFETY: the copy's mapping and the snapshot's allocation
                // (`pooled`) both hold `total` bytes, and `to <= total`.
                unsafe {
                    copy_wide(self.cpu().add(from), snapshot.as_mut_ptr().add(from), to - from);
                }
            }
        }
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`].
    pub(crate) fn copy_back(&self, address: usize, len: usize) -> usize {
        self.copy_back_with(address, len, None)
    }

    /// [`Shadow::copy_back`]; `found`, if given, is the pieces of the range
    /// that differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Option<Vec<(usize, usize)>>) -> usize {
        if self.place.is_some() {
            return 0;
        }
        // A held piece's card copy is newer than title memory. Bring it down
        // before taking the reference lock: the landing thread needs that
        // same lock to merge it, so waiting for it here would wait on us.
        crate::host::lazy_land::ensure(address, len);
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: the copy compared with its bytes before the
            // submission (on several threads: gigabytes a frame, bound by
            // memory speed), title memory read only where the GPU wrote.
            #[cfg(feature = "diagnostics")]
            let scanning = std::time::Instant::now();
            let differing = match found {
                Some(found) => found,
                None => self.differing(from, to, before),
            };
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackScanUs, scanning.elapsed().as_micros() as u64);
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // Where the copy changes (the GPU wrote, and below the title's
            // bytes come in), a kept snapshot is no longer current.
            for &(at, n) in &differing {
                self.changed(at, at + n);
            }
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some((first, n)) = back_piece(host, old, &mut title, &mut mask, &mut runs, read) else {
                    continue;
                };
                // Title memory as read, beside it with the card's bytes put
                // in: only the dwords that differ are written.
                let was: Vec<u8> = title.iter().zip(&mask).map(|(now, changed)| now ^ changed).collect();
                if !runs.is_empty() {
                    written += put_changed(start + at + first, &was[..n], &title[..n]);
                }
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// [`relay`]: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// [`relay`], for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, from
    /// the first to the last such byte, and into the snapshot, so that the
    /// next flight's merge finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        // Resolve held aliases before taking the snapshot lock. Fetching
        // may merge a card copy at the same title address and acquire locks
        // that a concurrent snapshot update also needs.
        crate::host::lazy_land::ensure(start + at, n);
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            return 0;
        };
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.cpu().add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            return 0;
        }
        let was = title.clone();
        if !merge_piece(now, held, title) {
            return 0;
        }
        put_changed(start + at, &was, title)
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory) of
    /// `[from, to)` of the copy that differ from `before` (the bytes from
    /// `from` on), as (offset, bytes) in order; compared on several threads
    /// when the range is big.
    fn differing(&self, from: usize, to: usize, before: &[u8]) -> Vec<(usize, usize)> {
        let (start, data) = (self.start as usize, self.cpu() as usize);
        let scan = |a: usize, b: usize| -> Vec<(usize, usize)> {
            let mut found = Vec::new();
            let mut at = a;
            while at < b {
                let n = (PIECE - (start + at) % PIECE).min(b - at);
                // SAFETY: inside the mapping, which nothing writes while a
                // submission's results are compared.
                let host = unsafe { std::slice::from_raw_parts((data + at) as *const u8, n) };
                if host != &before[at - from..at - from + n] {
                    found.push((at, n));
                }
                at += n;
            }
            found
        };
        const PER_THREAD: usize = 16 << 20;
        let threads = ((to - from) / PER_THREAD).clamp(1, 8);
        if threads == 1 {
            return scan(from, to);
        }
        // Cut on piece boundaries, so that every thread sees whole pieces.
        let cut = |i: usize| {
            if i == threads {
                return to;
            }
            let at = from + (to - from) / threads * i;
            scan_boundary(start, from, at)
        };
        let scan = &scan;
        std::thread::scope(|s| {
            let parts: Vec<_> = (0..threads)
                .map(|i| {
                    let (a, b) = (cut(i), cut(i + 1));
                    s.spawn(move || scan(a, b))
                })
                .collect();
            parts
                .into_iter()
                .flat_map(|part| match part.join() {
                    Ok(found) => found,
                    Err(panic) => std::panic::resume_unwind(panic),
                })
                .collect()
        })
    }

    /// After [`Shadow::copy_back`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// With [`relay`] several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.changes.fetch_add(1, Ordering::SeqCst);
        for &(a, e) in ranges {
            self.quiet_clear(a, e);
        }
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        if keeps() {
            // Kept for the next submission, if it is worth it (a megabyte
            // or more) and there is room.
            let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
            if !kept.1 && self.len >= 1 << 20 {
                if KEPT_BYTES.fetch_add(self.len, Ordering::Relaxed) + self.len <= kept_most() {
                    kept.1 = true;
                } else {
                    KEPT_BYTES.fetch_sub(self.len, Ordering::Relaxed);
                }
            }
            if kept.1 {
                return;
            }
            // Given back: nothing of it is current next time. (The lock
            // on the pieces ends here: `copy_back` takes it while it holds
            // the snapshot's.)
            kept.0.clear();
        }
        if let Some(bytes) = self.before.lock().unwrap_or_else(|e| e.into_inner()).take() {
            give_back(bytes);
        }
    }

    /// The 64 KiB pieces (cut at multiples of 64 KiB of title memory, as
    /// [`Shadow::differing`] cuts them) that hold offsets `[from, to)` of
    /// the copy; `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// The copy's bytes at offsets `[from, to)` change: a kept snapshot is
    /// not current there any more.
    fn changed(&self, from: usize, to: usize) {
        if !keeps() || from >= to {
            return;
        }
        let mut kept = self.kept.lock().unwrap_or_else(|e| e.into_inner());
        if kept.0.is_empty() {
            return;
        }
        for piece in self.pieces(from, to) {
            kept.0[piece] = false;
        }
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind: a range shaders may be writing holds a page the
    /// title wrote since the copy last took it. The answer comes from the
    /// write-watch journal alone, as the submission's one asking left it
    /// (`crate::watch::asked`); where the journal cannot say (memory not
    /// write-watched, a range not asked about) it is yes. A page the copy
    /// never took whole counts as written if the title ever wrote it.
    ///
    /// For submissions sent to the card without a wait
    /// (`crate::host::late`): the ranges are those of flights in the air,
    /// which are then settled before this refresh.
    pub(crate) fn stale_under_writes(&self, address: usize, len: usize) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return true;
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().any(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => !stale_pages_in(base, &copied, a, e, &written).is_empty(),
            None => true,
        })
    }

    /// Where [`Shadow::stale_under_writes`] says yes: puts the bytes the
    /// title changed into the copy, in the ranges shaders may be writing,
    /// and only those bytes, so that what the shaders write beside them
    /// stays (`crate::host::late_exact`). For each page of such a range
    /// that the title wrote since the copy last took it, title memory as
    /// it is now is compared with what the copy held when the range was
    /// given to the shaders: the copy's CPU side for a copy in the card's
    /// memory (the changed runs go up before the next submission, each a
    /// copy of its own bytes, `runs_left` of them at most), the snapshot
    /// for the others (the changed bytes go into the copy and into the
    /// snapshot, so the compare after the card ran takes them for the
    /// title's and not the shaders').
    ///
    /// Whether the caller must still settle the flights: the journal
    /// cannot say what was written, a snapshot is missing, or `runs_left`
    /// ran out. Pages done before that stay done.
    pub(crate) fn merge_under_writes(&self, address: usize, len: usize, runs_left: &mut usize) -> bool {
        let left = std::sync::atomic::AtomicI64::new(*runs_left as i64);
        let merged = self.merge_under_writes_atomic(address, len, &left);
        *runs_left = left.load(Ordering::Relaxed).max(0) as usize;
        merged
    }

    /// [`merge_under_writes`] with a budget shared by other merges
    /// (`VICTORY_UNDER_SPAN=1`): the pages' workers take from `left`, and
    /// what remains in it after the call is what the others may still take.
    /// The caller holds the only other writer of the budget.
    pub(crate) fn merge_under_writes_shared(&self, address: usize, len: usize, left: &std::sync::atomic::AtomicI64) -> bool {
        self.merge_under_writes_atomic(address, len, left)
    }

    fn merge_under_writes_atomic(&self, address: usize, len: usize, left: &std::sync::atomic::AtomicI64) -> bool {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return false;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return false;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            note_stale(0);
            return true;
        }
        // The declared ranges overlap (views of the title's whole heap from
        // dozens of offsets): as one range each page is asked about and
        // compared once. Every byte of it is in a declared range, and of a
        // copy in the PC's memory in the snapshot.
        let busy = if crate::watch::light() { joined(busy) } else { busy };
        let base = start / PAGE;
        for (a, e) in busy {
            // As the refresh itself asks (`update_free`): the journal if
            // the submission's asking covered the range, else the kernel,
            // else the guards. The journal alone said nothing for copies
            // of view memory, which is guarded and not write-watched, and
            // those were all of run 99's cases: the flights were settled
            // 4-5 times a frame for "0 pages looked at".
            let Some((now, written)) = crate::watch::writes(a, e, true) else {
                note_stale(1);
                return true;
            };
            let stale: Vec<usize> = {
                let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
                stale_pages_in(base, &copied, a, e, &written)
            };
            if stale.is_empty() {
                continue;
            }
            // A held piece under this range is newer in the card's copy.
            // Bring it down before taking the reference lock below: the
            // landing thread needs that lock for its own merge, so a wait
            // made under it here would wait for the thread we ask.
            crate::host::lazy_land::ensure(a, e - a);
            // The lock of the copy's reference (the snapshot, or the
            // CPU's side of a copy in the card's memory), from before
            // title memory is read until the title's bytes are in: with
            // the copy-back on its own thread ([`relay`]) that thread
            // puts what the card wrote into title memory and into the
            // reference under the same lock, and a page read before
            // such a merge and compared after it would take the card's
            // bytes for the title's.
            let merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
            let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
            let held = if self.card.is_some() {
                self.cpu() as usize
            } else {
                before.as_mut().map_or(0, |snapshot| snapshot.as_mut_ptr() as usize)
            };
            if held == 0 {
                note_stale(3);
                return true;
            }
            // A page's part in the range, compared and put in: the runs it
            // changed; none for a page that is not there (left as it is, and
            // looked at again next time) or that had too many.
            type Done = Option<Vec<(usize, usize)>>;
            let over = std::sync::atomic::AtomicBool::new(false);
            let done: Vec<Mutex<Done>> = stale.iter().map(|_| Mutex::new(None)).collect();
            let page_of = |i: usize| -> (usize, usize) { ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e)) };
            let one = |i: usize| {
                let (lo, hi) = page_of(i);
                if lo < hi && !over.load(Ordering::Relaxed) {
                    // SAFETY: the reference holds the copy's bytes at the
                    // copy's offsets, and these are in a declared range; the
                    // locks held above keep out what else writes them, and
                    // no two pages are the same.
                    let runs = unsafe { self.merge_page_under_writes(lo, hi - lo, held as *mut u8, &left) };
                    match runs {
                        Ok(runs) => *done[i].lock().unwrap_or_else(|e| e.into_inner()) = runs,
                        Err(()) => over.store(true, Ordering::Relaxed),
                    }
                }
            };
            // (Not on the threads of `wide`: the thread that waits there
            // takes whatever work comes, and a landing's takes the lock.)
            if stale.len() > 2 && under_wide() {
                crate::land::each_under(stale.len(), &one);
            } else {
                (0..stale.len()).for_each(one);
            }
            let mut taken = Vec::new();
            for (i, runs) in done.into_iter().enumerate() {
                let Some(runs) = runs.into_inner().unwrap_or_else(|e| e.into_inner()) else {
                    continue;
                };
                let (lo, hi) = ((stale[i] * PAGE).max(a), ((stale[i] + 1) * PAGE).min(e));
                MERGED[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
                MERGED[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                self.card_changed_runs(runs.into_iter().map(|(r, m)| (lo - start + r, lo - start + r + m)));
                // Taken, if the range holds all of the page that is in the
                // copy; else the rest of it is the refresh's, which notes
                // only whole pages, and the page is looked at again.
                if lo < hi && (stale[i] * PAGE).max(start) >= a && ((stale[i] + 1) * PAGE).min(end) <= e {
                    taken.push(stale[i]);
                }
            }
            drop(before);
            drop(merging);
            {
                let mut copied = waited(&self.copied);
                self.changes.fetch_add(1, Ordering::SeqCst);
                self.quiet_clear(a, e);
                for page in taken {
                    if let Some(at) = copied.get_mut(page - base) {
                        *at = now;
                    }
                }
            }
            if over.into_inner() {
                note_stale(2);
                return true;
            }
        }
        false
    }

    /// Of [`Shadow::merge_under_writes`]: title memory `[lo, lo + n)`, in one
    /// page, compared with the reference, which begins at `held`, and put in.
    /// The runs that changed, none if it cannot be read, and an error if
    /// there were more to copy one by one than `left`.
    ///
    /// # Safety
    /// The reference holds the copy's length, and nothing else writes these
    /// bytes of it during the call.
    unsafe fn merge_page_under_writes(
        &self,
        lo: usize,
        n: usize,
        held: *mut u8,
        left: &std::sync::atomic::AtomicI64,
    ) -> Result<Option<Vec<(usize, usize)>>, ()> {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let title = &mut title[..n];
            // Under the copy's `merging` and `before` locks: no lazy fetch
            // here (its merge takes those locks; run 472 stopped on it). A
            // page a held piece lies over is left for the next look.
            let _no_fetch = crate::host::lazy_land::NoFetch::enter();
            if crate::host::lazy_land::held_over(lo, n) || !crate::host::read_into(lo as *const u8, title) || crate::host::lazy_land::held_over(lo, n) {
                return Ok(None);
            }
            MERGED[0].fetch_add(1, Ordering::Relaxed);
            let at = lo - self.start as usize;
            // SAFETY: the caller's.
            let held = unsafe { std::slice::from_raw_parts_mut(held.add(at), n) };
            if self.card.is_some() {
                // Whole words go up as pairs, all of them in one
                // dispatch: only what is a copy of its own counts.
                let runs = if crate::host::words_under() { word_runs(lo, title, held) } else { joined_over(changed_runs(title, held), merge_gap()) };
                let own = |&&(r, m): &&(usize, usize)| !crate::host::words_under() || !crate::host::goes_as_words(at + r, m);
                let copies = runs.iter().filter(own).count() as i64;
                if copies > 0 && left.fetch_sub(copies, Ordering::Relaxed) < copies {
                    return Err(());
                }
                let was = (!runs.is_empty() && crate::host::upcheck::on()).then(|| held.to_vec());
                for &(r, m) in &runs {
                    held[r..r + m].copy_from_slice(&title[r..r + m]);
                }
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at, &was, held);
                }
                return Ok(Some(runs));
            }
            let runs = changed_runs(title, held);
            for &(r, m) in &runs {
                // SAFETY: inside the copy's mapping. The card may be
                // writing the copy beside these bytes; they are
                // written here and nothing around them.
                unsafe { std::ptr::copy_nonoverlapping(title.as_ptr().add(r), self.cpu().add(at + r), m) };
                held[r..r + m].copy_from_slice(&title[r..r + m]);
            }
            Ok(Some(runs))
        })
    }

    /// At submission: copies what changed of `[address, address + len)`
    /// since it was last copied (all of it if the memory is not
    /// write-watched). Returns the bytes copied.
    pub(crate) fn update(&self, address: usize, len: usize) -> usize {
        // In place: the card reads title memory itself.
        if self.place.is_some() {
            return 0;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (mut from, mut to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return 0;
        }
        // With `crate::cardlife`: a reused or remade card side, whole once.
        if self.whole_first.load(Ordering::Relaxed) && self.whole_first.swap(false, Ordering::Relaxed) {
            (from, to) = (start, end);
        }
        // `VICTORY_ADAPTIVE`: whole 4 KiB parts (the write watch's unit), so
        // that what an update proves is held by the blocks' counters for
        // any range of those parts (`quiet_blocks`); shader ranges are still
        // left out below.
        if !self.quiet_blocks.is_empty() {
            (from, to) = ((from / PART * PART).max(start), (to.div_ceil(PART) * PART).min(end));
        }
        // `VICTORY_LAND_LAZY=3`: bytes newer in a card side are not read
        // from title memory (they come card to card, or are this copy's own).
        if let Some(parts) = crate::host::lazy_land::alias_split(self, from, to) {
            return parts.into_iter().map(|(a, b)| self.update_parts(a, b)).sum();
        }
        self.update_parts(from, to)
    }

    /// [`Shadow::update`] of `[from, to)`, inside the copy.
    fn update_parts(&self, from: usize, to: usize) -> usize {
        let mut busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .copied()
            .filter(|&(a, e)| a < to && e > from)
            .collect();
        if !busy.is_empty() {
            // Around ranges shaders are writing: the gaps, each as below
            // (in the world most submissions have such ranges; copying the
            // gaps whole cost ~1 s per frame).
            busy.sort_unstable();
            let (mut at, mut bytes) = (from, 0);
            for (a, e) in busy {
                if a > at {
                    bytes += self.update_free(at, a);
                }
                at = at.max(e);
            }
            if at < to {
                bytes += self.update_free(at, to);
            }
            return bytes;
        }
        self.update_free(from, to)
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would copy
    /// nothing, and knows it without asking anything
    /// (`crate::watch::nothing_new`). `false` if it would have to ask.
    pub(crate) fn nothing_new(&self, address: usize, len: usize) -> bool {
        // Every sixteenth call is timed (and counted sixteen times): the
        // calls are ~25,000 a frame, and a clock read each would be a
        // part of what is measured.
        let n = DECIDE_TURN.with(|t| {
            let n = t.get().wrapping_add(1);
            t.set(n);
            n
        });
        STAMP_HIT.with(|h| h.set(false));
        let began = n.is_multiple_of(16).then(std::time::Instant::now);
        let nothing = self.nothing_new_by(address, len);
        if nothing && crate::coherence::take() {
            self.coherence_sample(address, len);
        }
        let k = if STAMP_HIT.with(|h| h.get()) { 0 } else if nothing { 1 } else { 2 };
        DECIDE[k][0].fetch_add(1, Ordering::Relaxed);
        DECIDE[k][2].fetch_add((len as u64).div_ceil(PAGE as u64), Ordering::Relaxed);
        if let Some(began) = began {
            let ns = 16 * began.elapsed().as_nanos() as u64;
            DECIDE[k][1].fetch_add(ns, Ordering::Relaxed);
            if k != 0 && crate::adapt::on() {
                crate::adapt::add_time(crate::adapt::Part::Prove, ns, 16);
            }
        }
        nothing
    }

    /// `VICTORY_COHERENCE_CHECK`: [`Shadow::nothing_new`] just said `[address,
    /// address + len)` holds nothing new; compares the first bytes of one
    /// 64 KiB block of it (the one the checked round picks) with title
    /// memory, and notes the answer by owner (`crate::coherence`).
    fn coherence_sample(&self, address: usize, len: usize) {
        const SAMPLE: usize = 256;
        if self.place.is_some() || self.cpu_less() || self.whole_first.load(Ordering::Relaxed) {
            return;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to || !self.pending_over(from, to).is_empty() {
            return;
        }
        let blocks = (to - 1) / PAGE - from / PAGE + 1;
        let block = from / PAGE + self.id as usize % blocks;
        let at = (block * PAGE).max(from);
        let n = SAMPLE.min(to - at);
        let mut title = [0u8; SAMPLE];
        if !crate::host::read_into(at as *const u8, &mut title[..n]) {
            return;
        }
        // SAFETY: `[at, at + n)` lies inside the copy's range, which its CPU side maps.
        let copy = unsafe { std::slice::from_raw_parts(self.cpu().add(at - start).cast_const(), n) };
        let owner = format!(
            "copy {} {:#x}+{:#x} ({})",
            self.id,
            start,
            self.len,
            if self.window { "window" } else if self.card.is_some() { "card" } else { "plain" }
        );
        crate::coherence::note(&owner, (self.id, block * PAGE), copy == &title[..n]);
    }

    fn nothing_new_by(&self, address: usize, len: usize) -> bool {
        if self.place.is_some() {
            return true;
        }
        if self.whole_first.load(Ordering::Relaxed) {
            return false;
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return true;
        }
        if !matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED) {
            return false;
        }
        // `VICTORY_LAND_LAZY=3`: newer bytes in another copy's card side do
        // not change title memory, so the watch cannot say this copy is due.
        if crate::host::lazy_land::owes(self.id, from, to - from) {
            return false;
        }
        // `VICTORY_ADAPTIVE`: the blocks' counters, and on a miss what the
        // proof below leans on, read before it, as the tokens below.
        if self.quiet_current(from, to) {
            STAMP_HIT.with(|h| h.set(true));
            return true;
        }
        let quiet = self.quiet_snapshot(from, to);
        // Capture before proving the answer, never after: a concurrent write
        // during the check must invalidate this token on the next refresh.
        let global = refresh_global().then(|| {
            let (epoch, ahead) = crate::watch::global_stamp_epochs();
            (epoch, ahead, self.changes.load(Ordering::SeqCst))
        });
        if let Some((epoch, ahead, changes)) = global {
            if self.stamp_global.holds(from, to, epoch, ahead, changes) {
                GLOBAL_HITS.fetch_add(1, Ordering::Relaxed);
                STAMP_HIT.with(|h| h.set(true));
                return true;
            }
        }
        let remember = || {
            if let Some((epoch, ahead, changes)) = global {
                self.stamp_global.store(&Stamp { from, to, epoch, ahead, changes, known: false, valid: true });
            }
        };
        let stamped = refresh_stamp();
        let fast = stamped && nothing_fast();
        let (epoch, ahead, changes) = if stamped {
            let (e, a) = crate::watch::stamp_epochs(from / PAGE, to.div_ceil(PAGE));
            let g = self.changes.load(Ordering::SeqCst);
            if fast {
                if self.stamp_fast.holds(from, to, e, a, g) {
                    remember();
                    crate::host::REFRESH_T[7].fetch_add(1, Ordering::Relaxed);
                    STAMP_HIT.with(|h| h.set(true));
                    return true;
                }
            } else {
                let s = waited(&self.stamp);
                if s.hits(from, to, e, a, g) {
                    remember();
                    crate::host::REFRESH_T[7].fetch_add(1, Ordering::Relaxed);
                    STAMP_HIT.with(|h| h.set(true));
                    return true;
                }
            }
            (e, a, g)
        } else {
            (0, 0, 0)
        };
        let known = stamped && crate::watch::known_by_bits(from, to);
        // Around ranges shaders are writing the refresh asks gap by gap.
        if waited(&self.pending).iter().any(|&(a, e)| a < to && e > from) {
            return false;
        }
        let copied = waited(&self.copied);
        let same = crate::watch::nothing_new(from, to, start / PAGE, &copied, self.ranged(from, to));
        if stamped {
            drop(copied);
            let stamp = Stamp { from, to, epoch, ahead, changes, known, valid: same };
            if fast {
                self.stamp_fast.store(&stamp);
            } else {
                *waited(&self.stamp) = stamp;
            }
        }
        if same {
            remember();
            self.quiet_store(from, to, quiet.as_ref());
        }
        if same {
            census_checked(from, to);
            self.note_walked(from, to, 0);
        }
        #[cfg(feature = "diagnostics")]
        if same {
            use crate::copystat::{C, add};
            add(C::Checked, (to - from) as u64);
            add(C::Unchanged, (to - from) as u64);
        }
        same
    }

    /// `VICTORY_ADAPTIVE`: whether `[from, to)` is current by its blocks'
    /// counters alone ([`Self::quiet_check`]), timed (every sixteenth call,
    /// counted sixteen times) and counted. Why it is not is kept for the walk
    /// that follows ([`Self::note_walked`]).
    fn quiet_current(&self, from: usize, to: usize) -> bool {
        if self.quiet_blocks.is_empty() {
            return false;
        }
        let n = QUIET_TURN.with(|t| {
            let n = t.get().wrapping_add(1);
            t.set(n);
            n
        });
        let began = (n.is_multiple_of(16) && crate::adapt::timing()).then(std::time::Instant::now);
        let miss = self.quiet_check(from, to);
        if let Some(began) = began {
            crate::adapt::add_time(crate::adapt::Part::StampCheck, 16 * began.elapsed().as_nanos() as u64, 16);
        }
        QUIET_MISS.with(|m| m.set(miss));
        if miss.is_some() {
            return false;
        }
        crate::adapt::quiet_hit(to - from);
        crate::access::census::count(crate::access::census::Looked::Stamped, from, to - from, 0);
        true
    }

    /// Why `[from, to)` is not current by its blocks' counters (`None`: it
    /// is): every block of it holds its counter as now and the 4 KiB parts
    /// the range touches, and what of it the bits do not know lies in the
    /// asking that stands.
    fn quiet_check(&self, from: usize, to: usize) -> Option<crate::adapt::Miss> {
        use crate::adapt::Miss;
        if from >= to {
            return Some(Miss::NoStamp);
        }
        for block in from / PAGE..to.div_ceil(PAGE) {
            match self.quiet_block(block, from, to) {
                None => {}
                miss => return miss,
            }
        }
        (!crate::watch::known_or_covered(from / PAGE, to.div_ceil(PAGE))).then_some(Miss::Uncovered)
    }

    /// Why `block`'s part of `[from, to)` is not current by its counter
    /// (`None`: it is).
    fn quiet_block(&self, block: usize, from: usize, to: usize) -> Option<crate::adapt::Miss> {
        use crate::adapt::Miss;
        let base = self.start as usize / PAGE;
        let Some(cell) = block.checked_sub(base).and_then(|k| self.quiet_blocks.get(k)) else {
            return Some(Miss::NoStamp);
        };
        let entry = cell.load(Ordering::Acquire);
        if entry == 0 {
            return Some(Miss::NoStamp);
        }
        if entry >> 16 != crate::watch::block_counter(block) + 1 {
            return Some(Miss::Counter);
        }
        let need = parts_touched(block, from, to);
        (entry as u16 & need != need).then_some(Miss::NoStamp)
    }

    /// What a proof of `[from, to)` leans on, read before it: the clears so
    /// far and each block's counter.
    fn quiet_snapshot(&self, from: usize, to: usize) -> Option<QuietSnapshot> {
        if self.quiet_blocks.is_empty() || from >= to {
            return None;
        }
        let clears = self.quiet_clears.load(Ordering::SeqCst);
        let (first, last) = (from / PAGE, to.div_ceil(PAGE));
        // Counters made first: a block's change after this read moves it.
        crate::watch::make_counters(first, last);
        Some(QuietSnapshot { clears, first, counters: (first..last).map(crate::watch::block_counter).collect() })
    }

    /// `[from, to)` was proved current as of `snapshot`: each block's 4 KiB
    /// parts the range holds whole (those of the block outside the copy
    /// too) go into its entry, joined with what is there under the same
    /// counter. A clear since the snapshot takes them out again.
    fn quiet_store(&self, from: usize, to: usize, snapshot: Option<&QuietSnapshot>) {
        let Some(snapshot) = snapshot else { return };
        let base = self.start as usize / PAGE;
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let mut stored = Vec::new();
        for (k, &counter) in snapshot.counters.iter().enumerate() {
            let block = snapshot.first + k;
            let Some(cell) = block.checked_sub(base).and_then(|k| self.quiet_blocks.get(k)) else { continue };
            let parts = parts_held(block, from, to, start, end);
            if parts == 0 {
                continue;
            }
            let tag = (counter + 1) << 16;
            let _ = cell.fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                Some(if old >> 16 == counter + 1 { old | u64::from(parts) } else { tag | u64::from(parts) })
            });
            stored.push(cell);
        }
        if self.quiet_clears.load(Ordering::SeqCst) != snapshot.clears {
            stored.iter().for_each(|cell| cell.store(0, Ordering::SeqCst));
        }
    }

    /// `VICTORY_ADAPTIVE`: what was proved of `[from, to)` goes (the copy's
    /// bytes there may be other than title memory's, or due).
    fn quiet_clear(&self, from: usize, to: usize) {
        if self.quiet_blocks.is_empty() || from >= to {
            return;
        }
        self.quiet_clears.fetch_add(1, Ordering::SeqCst);
        let base = self.start as usize / PAGE;
        for block in from / PAGE..to.div_ceil(PAGE) {
            if let Some(cell) = block.checked_sub(base).and_then(|k| self.quiet_blocks.get(k)) {
                cell.store(0, Ordering::SeqCst);
            }
        }
    }

    /// The runs of `[from, to)` whose blocks are not current by their
    /// counters, or not known by their bits and outside the asking that
    /// stands, in order.
    fn quiet_stale_runs(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for block in from / PAGE..to.div_ceil(PAGE) {
            if self.quiet_block(block, from, to).is_none() && crate::watch::known_or_covered(block, block + 1) {
                continue;
            }
            let (a, b) = ((block * PAGE).max(from), ((block + 1) * PAGE).min(to));
            match runs.last_mut() {
                Some(r) if r.1 == a => r.1 = b,
                _ => runs.push((a, b)),
            }
        }
        runs
    }

    /// `VICTORY_ADAPTIVE`: `[from, to)` was walked (`ns`: the update's time,
    /// 0 for a proof) after this thread's last check missed.
    fn note_walked(&self, from: usize, to: usize, ns: u64) {
        if let Some(miss) = QUIET_MISS.with(|m| m.take()) {
            crate::adapt::walked(self.id, self.start, self.len, to - from, ns, miss);
        }
    }

    /// The pages of `[from, to)` this copy has never taken, clipped to the
    /// range: a first use is due even when the write watch found no dirty
    /// page there. Pages taken only in part stay in this list, as in
    /// [`Self::copy_stale`]. Used once per copy when a submission maps its
    /// dirty pages, not on every refresh step.
    pub(crate) fn never_taken(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return Vec::new();
        }
        let base = start / PAGE;
        let copied = waited(&self.copied);
        let mut out = Vec::new();
        for page in from / PAGE..to.div_ceil(PAGE) {
            if copied.get(page - base).copied().unwrap_or(0) != 0 {
                continue;
            }
            let (a, b) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
            match out.last_mut() {
                Some((_, end)) if *end == a => *end = b,
                _ => out.push((a, b)),
            }
        }
        out
    }

    /// The latest asking after which a range that holds `[from, to)` was
    /// taken whole (0: none is known). The caller holds `copied`'s lock.
    fn ranged(&self, from: usize, to: usize) -> u64 {
        let ranged = waited(&self.ranged);
        ranged.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0)
    }

    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    fn update_free(&self, from: usize, to: usize) -> usize {
        // `VICTORY_ADAPTIVE`: refreshes that come here without asking
        // `nothing_new` first (most of them for view memory) are answered by
        // the blocks' counters too, and only the blocks that moved are
        // walked.
        if !self.quiet_blocks.is_empty()
            && matches!(self.watched.load(Ordering::Relaxed), 1 | GUARDED)
            && !crate::host::lazy_land::owes(self.id, from, to - from)
        {
            if self.quiet_current(from, to) {
                return 0;
            }
            let runs = merge_stale_runs(self.quiet_stale_runs(from, to), stale_gap());
            if !runs.is_empty() && runs != [(from, to)] {
                let miss = QUIET_MISS.with(|m| m.get());
                let mut bytes = 0;
                for (a, b) in runs {
                    QUIET_MISS.with(|m| m.set(miss));
                    bytes += self.update_walk(a, b);
                }
                return bytes;
            }
        }
        self.update_walk(from, to)
    }

    /// [`Self::update_free`] of `[from, to)` past the blocks' counters: the
    /// watch or the guards asked, the stale pages copied.
    fn update_walk(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            let asking = std::time::Instant::now();
            let quiet = self.quiet_snapshot(from, to);
            let walk = quiet.as_ref().and_then(|_| crate::adapt::clock());
            let asked = crate::watch::writes(from, to, true);
            crate::adapt::timed(crate::adapt::Part::UpdateAsk, walk);
            crate::host::REFRESH_T[10].fetch_add(asking.elapsed().as_nanos() as u64, Ordering::Relaxed);
            if let Some((now, written)) = asked {
                // (A range whose blocks rest after a write has no guard now.)
                let guarded = crate::watch::guarded(from, to) || self.watched.load(Ordering::Relaxed) == GUARDED;
                self.watched.store(if guarded { GUARDED } else { 1 }, Ordering::Relaxed);
                let copying = walk.map(|_| std::time::Instant::now());
                let copied = self.copy_stale(from, to, now, &written);
                self.quiet_store(from, to, quiet.as_ref());
                if let (Some(walk), Some(copying)) = (walk, copying) {
                    crate::adapt::timed(crate::adapt::Part::UpdateCopy, Some(copying));
                    self.note_walked(from, to, walk.elapsed().as_nanos() as u64);
                } else if quiet.is_some() {
                    self.note_walked(from, to, 0);
                }
                self.refresh_check(from, to);
                census_checked(from, to);
                crate::access::census::uploaded(from, to - from, copied);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        if unwatched_diff() && self.card.is_some() && !self.cpu().is_null() && !crate::host::upcheck::on() {
            // Blocks this copy's card side owns (`VICTORY_GPU_RESIDENT`) are left out: their
            // title memory is guarded no-access, so the CPU cannot have written it since they
            // were taken (a write faults and fetches first), and the card side holds the newest
            // bytes. Reading them here only to find no difference fetched every one of them
            // (the census's largest runtime reader). `VICTORY_OWNED_REFRESH_SKIP=0`: read them.
            let copied = match crate::host::gpu_owned::cut(self, &[(from, to)]).filter(|_| owned_refresh_skip()) {
                Some(parts) => parts.into_iter().map(|(a, b)| self.copy_differing(a, b)).sum(),
                None => self.copy_differing(from, to),
            };
            #[cfg(feature = "diagnostics")]
            crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
            return copied;
        }
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Diagnostic (`VICTORY_REFRESH_CHECK=1`; off by default): after a
    /// refresh of `[from, to)` that trusted the write watch or the guards,
    /// the first 256 bytes of every 64 KiB block of it are read from title
    /// memory and compared with the copy. A block that differs on three
    /// refreshes in a row was changed with nothing to tell of it (a write
    /// through another view of its pages, as DirectStorage's page
    /// destinations make) and the card reads old bytes there: said with
    /// the copy and the address. One that differs once is a write of the
    /// title's that arrived between the refresh and the look.
    fn refresh_check(&self, from: usize, to: usize) {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_CHECK").is_some_and(|v| v == "1")) {
            return;
        }
        if self.cpu_less() {
            return;
        }
        const SAMPLE: usize = 256;
        // Blocks found differing: how many refreshes in a row.
        static DIFFERING: Mutex<Option<std::collections::HashMap<usize, u32>>> = Mutex::new(None);
        static SAID: AtomicU64 = AtomicU64::new(0);
        let start = self.start as usize;
        let mut title = [0u8; SAMPLE];
        let mut at = from;
        while at < to {
            let n = SAMPLE.min(to - at);
            if crate::host::read_into(at as *const u8, &mut title[..n]) {
                // SAFETY: `[from, to)` lies inside the buffer (`update`),
                // so these bytes are inside the copy's mapping.
                let copy = unsafe { std::slice::from_raw_parts(self.cpu().add(at - start).cast_const(), n) };
                let mut map = DIFFERING.lock().unwrap_or_else(|e| e.into_inner());
                let map = map.get_or_insert_with(Default::default);
                if copy == &title[..n] {
                    map.remove(&at);
                } else {
                    let times = map.entry(at).or_insert(0);
                    *times += 1;
                    if *times == 3 {
                        let said = SAID.fetch_add(1, Ordering::Relaxed) + 1;
                        if said <= 64 || said.is_power_of_two() {
                            tracing::warn!(
                                said,
                                copy = self.id,
                                copy_start = format_args!("{start:#x}"),
                                copy_bytes = self.len,
                                address = format_args!("{at:#x}"),
                                refreshed = format_args!("{from:#x}..{to:#x}"),
                                on_the_card = self.card.is_some(),
                                window = self.window,
                                "a host copy of title memory is stale after its refresh, three times in a row:                                  the memory changed with nothing to tell of it (VICTORY_REFRESH_CHECK=1)"
                            );
                        }
                    }
                }
            }
            // The first bytes of the next 64 KiB block.
            at = (at / PAGE + 1) * PAGE;
        }
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let walking = std::time::Instant::now();
        let base = self.start as usize / PAGE;
        let mut copied = waited(&self.copied);
        self.changes.fetch_add(1, Ordering::SeqCst);
        // xseriesrecomp: ranges of partly covered pages found current.
        let mut partial = partial_stamp().then(|| waited(&self.partial));
        // Pages the range holds in part are never noted in `copied`, and
        // were copied again at every refresh of the range, written or not:
        // of the heap's buffer views alone two ends for each of 4,400
        // copies, every frame. A range that was taken whole, and not written
        // since, is as it was.
        let scratch = update_scratch();
        // With `VICTORY_UPDATE_SCRATCH`: `ranged` is locked once, for the
        // reading here and the writing at the end (inside `copied`'s lock,
        // as before).
        let mut ranged_held = (scratch && crate::watch::light()).then(|| waited(&self.ranged));
        let ranged = match &ranged_held {
            Some(held) => held.iter().filter(|r| r.0 <= from && to <= r.1).map(|r| r.2).max().unwrap_or(0),
            None if crate::watch::light() => self.ranged(from, to),
            None => 0,
        };
        let (mut runs, mut again_at): (Vec<(usize, usize, bool)>, Vec<(usize, u64)>) =
            if scratch { SCRATCH.with(|s| std::mem::take(&mut *s.borrow_mut())) } else { Default::default() };
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let found = plan_stale(
            Span { from, to, start, end, base },
            &mut copied[..],
            ranged,
            now,
            written,
            partial.as_deref_mut(),
            (&mut runs, &mut again_at),
            true,
        );
        #[cfg(feature = "diagnostics")]
        let saved = found;
        #[cfg(not(feature = "diagnostics"))]
        let _ = found;
        // Nothing taken before: no part to look up (and no journal lock).
        let looking = std::time::Instant::now();
        STALE_SPLIT[0].fetch_add((looking - walking).as_nanos() as u64, Ordering::Relaxed);
        let runs = if scratch && again_at.is_empty() {
            runs
        } else {
            let parts = crate::watch::parts_written(&again_at);
            for &p in &parts {
                TAKE_WHY[if p == u16::MAX { 2 } else { 3 }].fetch_add(1, Ordering::Relaxed);
            }
            by_parts(runs, &again_at, &parts)
        };
        for &(a, b, known) in &runs {
            TAKE_WHY[usize::from(known)].fetch_add((b - a) as u64, Ordering::Relaxed);
        }
        let taking = std::time::Instant::now();
        STALE_SPLIT[1].fetch_add((taking - looking).as_nanos() as u64, Ordering::Relaxed);
        let bytes = self.take_all(&runs);
        crate::host::REFRESH_T[4].fetch_add(taking.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if scratch {
            let (mut runs, mut again_at) = (runs, again_at);
            runs.clear();
            again_at.clear();
            SCRATCH.with(|s| *s.borrow_mut() = (runs, again_at));
        }
        if crate::watch::light() {
            // All of the range is in the copy as of this asking.
            let mut taken = ranged_held.take();
            let ranged = match &mut taken {
                Some(held) => &mut **held,
                None => &mut *waited(&self.ranged),
            };
            self.changes.fetch_add(1, Ordering::SeqCst);
            ranged[0] = (from, to, now);
            if to - from >= ranged[1].1 - ranged[1].0 {
                ranged[1] = (from, to, now);
            }
        }
        drop(copied);
        drop(partial);
        // xseriesrecomp: partial and copy-back overlap are secondary, nonexclusive causes.
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::PartialSaved, saved);
        STALE_SPLIT[2].fetch_add(taking.elapsed().as_nanos() as u64, Ordering::Relaxed);
        bytes
    }

    /// [`Shadow::take`] of `runs` (from, to, known), on several threads if
    /// they are long: the big heap's copy has some 4 MB of them in each of
    /// 14 refreshes a frame, on one thread while the others had nothing.
    fn take_all(&self, runs: &[(usize, usize, bool)]) -> usize {
        const LONG: usize = 1 << 20;
        const PART: usize = 256 << 10;
        let bytes = runs.iter().map(|r| r.1 - r.0).sum();
        if bytes < LONG || !crate::watch::light() {
            for &(from, to, known) in runs {
                self.take(from, to, known);
            }
            return bytes;
        }
        let mut parts = Vec::with_capacity(bytes / PART + runs.len());
        for &(from, to, known) in runs {
            let mut at = from;
            while at < to {
                // Whole pages to a part.
                let next = ((at / PAGE) * PAGE + PART).min(to);
                parts.push((at, next, known));
                at = next;
            }
        }
        let this = std::ptr::from_ref(self) as usize;
        wide_each(parts.len(), move |i| {
            // SAFETY: `wide_each` returns when every part is done, before
            // the borrow of `self` ends. The parts lie apart.
            let this = unsafe { &*(this as *const Shadow) };
            let (from, to, known) = parts[i];
            this.take(from, to, known);
        });
        bytes
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = waited(&self.landings);
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// are, and nothing of them is sent ([`land_echo`]).
    fn take_landed(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let first = start / KERNEL_PAGE;
        // Runs of pages noted, and not noted (any more).
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        {
            let mut bits = waited(&self.landings);
            let mut at = from;
            while at < to {
                let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                let page = at / KERNEL_PAGE - first;
                let noted = bits.get(page / 64).is_some_and(|word| word >> (page % 64) & 1 != 0);
                // (A page looked at in part is looked at again.)
                if noted && next - at == KERNEL_PAGE {
                    bits[page / 64] &= !(1 << (page % 64));
                }
                match runs.last_mut() {
                    Some(last) if last.2 == noted && next - last.0 <= PAGE => last.1 = next,
                    _ => runs.push((at, next, noted)),
                }
                at = next;
            }
        }
        TITLE.with_borrow_mut(|title| {
            for (from, to, noted) in runs {
                if !noted {
                    self.copy(from, to);
                    continue;
                }
                title.resize(to - from, 0);
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), from as *const u8, to - from, false);
                let mut at = from;
                while at < to {
                    let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
                    let title = &title[at - from..next - from];
                    // SAFETY: inside the mapping of the copy's CPU side, which
                    // nothing else reads or writes there: no shader's range
                    // holds it, and the parts of a refresh lie apart.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(at - start), next - at) };
                    if crate::host::refresh_account() || refresh_lean() || refresh_bytes() {
                        let began = std::time::Instant::now();
                        let equal = equal_bytes(held, title);
                        LEAN_ACCOUNT[0].fetch_add(title.len() as u64, Ordering::Relaxed);
                        LEAN_ACCOUNT[1].fetch_add(equal as u64, Ordering::Relaxed);
                        LEAN_ACCOUNT[5].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        if equal != title.len() {
                            LEAN_ACCOUNT[2].fetch_add(title.len() as u64, Ordering::Relaxed);
                            LEAN_ACCOUNT[3].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    if title == held {
                        ECHO[0].fetch_add((next - at) as u64, Ordering::Relaxed);
                    } else {
                        ECHO[1].fetch_add((next - at) as u64, Ordering::Relaxed);
                        held.copy_from_slice(title);
                        self.changed(at - start, next - start);
                        self.card_changed(at - start, next - start);
                    }
                    at = next;
                }
            }
        });
        to - from
    }

    /// Copies title memory `[from, to)` (inside the buffer) into the copy;
    /// `known`: the copy held it before ([`send_changed`]).
    fn take(&self, from: usize, to: usize, known: bool) -> usize {
        crate::host::note_path(crate::host::CopyPath::Card);
        thread_local! {
            /// A page of title memory, as read.
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        if self.cpu_less() {
            return self.note_without_cpu(from, to);
        }
        let Some(card) = self.card.as_ref().filter(|_| self.changes_only.load(Ordering::Relaxed) || send_changed()) else {
            if known && self.card.is_some() && self.landing.load(Ordering::Acquire) && land_echo() && !crate::host::upcheck::on() {
                // GPU-read-only title memory holds no landings: plain copy there.
                if crate::gpu_ro::enabled() && crate::gpu_ro::overlaps(from, to) {
                    let mut total = 0;
                    for (a, b, readonly) in crate::gpu_ro::split_runs(from, to) {
                        total += if readonly {
                            crate::gpu_ro::note_skipped(b - a);
                            self.copy(a, b)
                        } else {
                            self.take_landed(a, b)
                        };
                    }
                    return total;
                }
                return self.take_landed(from, to);
            }
            return self.copy(from, to);
        };
        let whole = !known && waited(&card.before).is_none();
        let start = self.start as usize;
        let gap = merge_gap();
        let bytes = refresh_bytes();
        let unit = if bytes { KERNEL_PAGE } else { PAGE };
        TITLE.with_borrow_mut(|title| {
            title.resize(unit, 0);
            let mut at = from;
            while at < to {
                let n = (unit - at % unit).min(to - at);
                let title = &mut title[..n];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: inside the mapping of the copy's CPU side, which
                // nothing else reads or writes there (the card copies from
                // it): no shader's range holds it, and the parts of a
                // refresh lie apart.
                let held = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(at - start), n) };
                if crate::host::refresh_account() || refresh_lean() || refresh_bytes() {
                    let began = std::time::Instant::now();
                    let equal = equal_bytes(held, title);
                    LEAN_ACCOUNT[0].fetch_add(n as u64, Ordering::Relaxed);
                    LEAN_ACCOUNT[1].fetch_add(equal as u64, Ordering::Relaxed);
                    LEAN_ACCOUNT[5].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
                let was = crate::host::upcheck::on().then(|| held.to_vec());
                // [VICTORY_MERGE_GAP] joins nearby dwords here too, with the
                // same risk it already has under flights' writes: a gap byte
                // that a flight's shader writes goes up with its run.
                // The dword runs before the gap joins them: compared once,
                // for the runs and for the statistic below (they were two
                // passes over the page with a gap).
                let words = if whole { Vec::new() } else { word_runs(at, held, title) };
                let changed_words: u64 = words.iter().map(|r| r.1 as u64).sum();
                let runs = if whole { vec![(0, n)] } else { joined_over(words, gap) };
                if bytes && !whole {
                    BYTES[0].fetch_add(1, Ordering::Relaxed);
                    BYTES[1].fetch_add(n as u64, Ordering::Relaxed);
                    // With a gap its equal bytes go up too, but they were
                    // compared and found equal: the statistic says how much
                    // of the copy was read without needing to move.
                    let changed = changed_words;
                    BYTES[2].fetch_add((n as u64).saturating_sub(changed), Ordering::Relaxed);
                    BYTES[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                }
                if crate::host::refresh_account() || refresh_lean() || refresh_bytes() {
                    LEAN_ACCOUNT[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                    LEAN_ACCOUNT[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                }
                for &(a, len) in &runs {
                    held[a..a + len].copy_from_slice(&title[a..a + len]);
                    self.changed(at - start + a, at - start + a + len);
                }
                self.card_changed_runs(runs.iter().map(|&(a, len)| (at - start + a, at - start + a + len)));
                if let Some(was) = was {
                    crate::host::upcheck::note(self.id, at - start, &was, held);
                }
                SEND[0].fetch_add(n as u64, Ordering::Relaxed);
                if runs.is_empty() {
                    SEND[1].fetch_add(n as u64, Ordering::Relaxed);
                }
                SEND[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                SEND[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                at += n;
            }
        });
        to - from
    }

    /// Of a copy with no CPU side: title memory `[from, to)` changed (or is
    /// new), so it goes up whole before the next submission, read from title
    /// memory then.
    fn note_without_cpu(&self, from: usize, to: usize) -> usize {
        if crate::host::refresh_account() || refresh_lean() || refresh_bytes() {
            LEAN_ACCOUNT[6].fetch_add(to.saturating_sub(from) as u64, Ordering::Relaxed);
        }
        crate::host::note_path(crate::host::CopyPath::Card);
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        if land_echo_card() && self.landing.load(Ordering::Acquire) && !crate::host::upcheck::on() {
            for (a, b) in self.not_landed_alone(from, to) {
                self.changed(a - start, b - start);
                self.card_changed(a - start, b - start);
            }
            NO_CPU[0].fetch_add((to - from) as u64, Ordering::Relaxed);
            NO_CPU[1].fetch_add(1, Ordering::Relaxed);
            return to - from;
        }
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        NO_CPU[0].fetch_add((to - from) as u64, Ordering::Relaxed);
        NO_CPU[1].fetch_add(1, Ordering::Relaxed);
        to - from
    }

    /// [`land_echo_card`]: the hashes of the whole 4 KiB pages a landing put
    /// into title memory: of the bytes fetched (`fetched`, from offset `lo`),
    /// not of title memory, so a write of the title's during the landing makes
    /// the page differ and go up. `parts`: what was put, relative to `lo`; a
    /// page not wholly inside one part is not noted.
    fn hash_landed(&self, lo: usize, fetched: &[u8], parts: &[(usize, usize)]) {
        let base = self.start as usize + lo;
        let mut found = Vec::new();
        for &(a, b) in parts {
            let first = (base + a).div_ceil(KERNEL_PAGE);
            let end = (base + b) / KERNEL_PAGE;
            for p in first..end {
                let at = p * KERNEL_PAGE - base;
                if let Some(bytes) = fetched.get(at..at + KERNEL_PAGE) {
                    found.push((p as u64, page_hash(bytes)));
                }
            }
        }
        if found.is_empty() {
            return;
        }
        let mut all = LANDED.lock().unwrap_or_else(|e| e.into_inner());
        all.entry(self.id() as u64).or_default().extend(found);
    }

    /// [`land_echo_card`]: of title memory `[from, to)`, the runs that are
    /// not pages a landing left as they are (those go up); pages found the
    /// same are taken out of the notes and stay as the card has them.
    fn not_landed_alone(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = Vec::new();
        let mut push = |a: usize, b: usize, out: &mut Vec<(usize, usize)>| match out.last_mut() {
            Some(last) if last.1 == a => last.1 = b,
            _ => out.push((a, b)),
        };
        let mut all = LANDED.lock().unwrap_or_else(|e| e.into_inner());
        let Some(mine) = all.get_mut(&(self.id() as u64)).filter(|m| !m.is_empty()) else {
            return vec![(from, to)];
        };
        let mut page = [0u8; KERNEL_PAGE];
        let (mut left, mut sent) = (0u64, 0u64);
        let mut at = from;
        while at < to {
            let next = ((at / KERNEL_PAGE + 1) * KERNEL_PAGE).min(to);
            let whole = next - at == KERNEL_PAGE;
            let noted = if whole { mine.remove(&((at / KERNEL_PAGE) as u64)) } else { None };
            match noted {
                Some(was) if crate::host::read_into(at as *const u8, &mut page) && page_hash(&page) == was => {
                    left += KERNEL_PAGE as u64;
                }
                Some(_) => {
                    sent += KERNEL_PAGE as u64;
                    push(at, next, &mut out);
                }
                None => push(at, next, &mut out),
            }
            at = next;
        }
        ECHO_CARD[0].fetch_add(left, Ordering::Relaxed);
        ECHO_CARD[1].fetch_add(sent, Ordering::Relaxed);
        out
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    /// With [`refresh_sparse`], a copy that has no card side takes only the
    /// dwords that differ; a source page that is not there makes that piece
    /// fall back to the whole copy.
    fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if refresh_sparse() && !self.cpu_less() && self.card.is_none() && !crate::host::upcheck::on() && from < to {
            return self.copy_sparse(from, to);
        }
        self.copy_whole(from, to)
    }

    /// The copy of `[from, to)` that puts in only the runs that differ from
    /// what the copy already holds. Returns the bytes actually written, not
    /// the bytes looked at: the frame line's "copies" counts what moved.
    fn copy_sparse(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let start = self.start as usize;
        let gap = merge_gap();
        let mut copied = 0usize;
        TITLE.with_borrow_mut(|title| {
            title.resize(PAGE, 0);
            let mut at = from;
            while at < to {
                let n = (PAGE - at % PAGE).min(to - at);
                let title = &mut title[..n];
                if !crate::host::read_into(at as *const u8, title) {
                    // A page that is not there reads as zeros; the kernel's
                    // copy is the only way to get that without a fault.
                    // SAFETY: `[at, at + n)` lies inside the copy's mapping.
                    crate::host::copy_mapped(unsafe { self.cpu().add(at - start) }, at as *const u8, n, false);
                    self.changed(at - start, at - start + n);
                    self.card_changed(at - start, at - start + n);
                    copied += n;
                    SPARSE[5].fetch_add(n as u64, Ordering::Relaxed);
                } else {
                    // SAFETY: inside the mapping, which nothing else writes
                    // during a refresh (shaders' ranges lie apart).
                    let held = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(at - start), n) };
                    let measured = crate::host::refresh_account() || refresh_lean() || refresh_bytes();
                    if measured {
                        let began = std::time::Instant::now();
                        let equal = equal_bytes(held, title);
                        LEAN_ACCOUNT[0].fetch_add(n as u64, Ordering::Relaxed);
                        LEAN_ACCOUNT[1].fetch_add(equal as u64, Ordering::Relaxed);
                        LEAN_ACCOUNT[5].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    }
                    let runs = refresh_runs(at, held, title, true, gap);
                    if measured {
                        LEAN_ACCOUNT[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                        LEAN_ACCOUNT[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                    }
                    SPARSE[0].fetch_add(1, Ordering::Relaxed);
                    SPARSE[1].fetch_add(n as u64, Ordering::Relaxed);
                    SPARSE[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                    if gap > 0 {
                        let change = dword_runs(at, held, title, 0).iter().map(|r| r.1 as u64).sum::<u64>();
                        SPARSE[4].fetch_add(runs.iter().map(|r| r.1 as u64).sum::<u64>().saturating_sub(change), Ordering::Relaxed);
                    }
                    for &(a, len) in &runs {
                        held[a..a + len].copy_from_slice(&title[a..a + len]);
                        self.changed(at - start + a, at - start + a + len);
                        self.card_changed(at - start + a, at - start + a + len);
                        copied += len;
                    }
                    SPARSE[2].fetch_add(runs.iter().map(|r| r.1 as u64).sum(), Ordering::Relaxed);
                }
                at += n;
            }
        });
        copied
    }

    /// Compare only ranges already selected by the existing page/part stamps.
    /// Card dirty ranges remain whole even when CPU stores are omitted: equality
    /// with the CPU side does not prove that the card side is current.
    fn copy_accounted(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut moved = 0;
        TITLE.with_borrow_mut(|title| {
            let mut at = from;
            while at < to {
                let n = (to - at).min(256 << 10);
                title.resize(n, 0);
                crate::host::copy_mapped(title.as_mut_ptr(), at as *const u8, n, false);
                // SAFETY: same exclusive refresh range as copy_whole; landing
                // is excluded by update's merging lock, shader ranges by update.
                let held = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(at - self.start as usize), n) };
                let began = std::time::Instant::now();
                let (equal, runs, blocks) = lean_runs(held, title);
                LEAN_ACCOUNT[5].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
                LEAN_ACCOUNT[0].fetch_add(n as u64, Ordering::Relaxed);
                LEAN_ACCOUNT[1].fetch_add(equal as u64, Ordering::Relaxed);
                if refresh_lean() {
                    // Only byte-equal blocks are skipped. Adjacent changed
                    // blocks become one store without widening the stamp range.
                    LEAN_ACCOUNT[4].fetch_add(blocks.saturating_sub(runs.len()) as u64, Ordering::Relaxed);
                    LEAN_ACCOUNT[3].fetch_add(runs.len() as u64, Ordering::Relaxed);
                    for (a, b) in runs {
                        held[a..b].copy_from_slice(&title[a..b]);
                        moved += b - a;
                    }
                } else {
                    held.copy_from_slice(title);
                    moved += n;
                    LEAN_ACCOUNT[3].fetch_add(1, Ordering::Relaxed);
                }
                at += n;
            }
        });
        LEAN_ACCOUNT[2].fetch_add(moved as u64, Ordering::Relaxed);
        self.changed(from - self.start as usize, to - self.start as usize);
        self.card_changed(from - self.start as usize, to - self.start as usize);
        to - from
    }

    /// Copies the whole of `[from, to)`, cut to the buffer, into the copy.
    /// [`unwatched_diff`]: of memory nobody tells us about, `[from, to)` is
    /// read 4 KiB at a time and compared with the CPU's side; only pages that
    /// differ are copied in and go up. Returns the bytes that differed.
    fn copy_differing(&self, from: usize, to: usize) -> usize {
        thread_local! {
            static TITLE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from >= to {
            return 0;
        }
        let timed = std::time::Instant::now();
        // Read in pieces of 256 KiB (a copy that small would go through the
        // kernel 4 KiB at a time), compared page by page.
        const PIECE: usize = 256 << 10;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        // One pass (`VICTORY_UNWATCHED_ONEPASS`): title memory compared with
        // the CPU's side where it lies, 32 bytes at a time, the differing
        // records put over the CPU's side (`crate::safecopy::changed_wide`),
        // with no copy of it into a buffer first.
        // With `VICTORY_GPU_RESIDENT` alone the only guards here are owned blocks, and the
        // refresh cuts this copy's out before it comes here ([`owned_refresh_skip`]); a page
        // still guarded (another copy's block) cannot be read and takes the old way below.
        let guards = if owned_refresh_skip() { crate::host::lazy_land::fault_on() } else { crate::host::lazy_land::guards_on() };
        let one_pass = unwatched_one_pass() && crate::safecopy::on() && !guards;
        TITLE.with_borrow_mut(|title| {
            title.resize(PIECE, 0);
            let mut at = from;
            while at < to {
                let end = ((at / PIECE + 1) * PIECE).min(to);
                if one_pass {
                    let records = (end - at) / 32;
                    let mut bits = vec![0u64; records.div_ceil(64)];
                    // SAFETY: the CPU's side holds `[at, end)` at its offset, and
                    // the parts of a refresh lie apart (as below); title memory
                    // faults leave through the failing exit.
                    let (whole, _) = unsafe { crate::safecopy::changed_wide(at as *const u8, self.cpu().add(at - start), records, &mut bits) };
                    for (w, &word) in bits.iter().enumerate() {
                        let mut word = word;
                        while word != 0 {
                            let r = w * 64 + word.trailing_zeros() as usize;
                            word &= word - 1;
                            let (lo, hi) = (at + r * 32, at + r * 32 + 32);
                            let page_lo = (lo / KERNEL_PAGE * KERNEL_PAGE).max(at);
                            let page_hi = ((hi - 1) / KERNEL_PAGE * KERNEL_PAGE + KERNEL_PAGE).min(end);
                            match runs.last_mut() {
                                Some(last) if last.1 >= page_lo => last.1 = last.1.max(page_hi),
                                _ => runs.push((page_lo, page_hi)),
                            }
                        }
                    }
                    if whole && (end - at) % 32 == 0 {
                        at = end;
                        continue;
                    }
                    // A page could not be read, or bytes past the last
                    // record: the piece the old way too (what was put in
                    // already now compares equal).
                }
                let piece = &mut title[..end - at];
                // (Pages that are not there read as zeros.)
                crate::host::copy_mapped(piece.as_mut_ptr(), at as *const u8, end - at, false);
                let mut page = at;
                while page < end {
                    let next = ((page / KERNEL_PAGE + 1) * KERNEL_PAGE).min(end);
                    let now = &piece[page - at..next - at];
                    // SAFETY: inside the mapping of the CPU side; the parts of a
                    // refresh lie apart, as in `take`.
                    let held = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(page - start), next - page) };
                    if held != now {
                        held.copy_from_slice(now);
                        match runs.last_mut() {
                            Some(last) if last.1 >= page => last.1 = last.1.max(next),
                            _ => runs.push((page, next)),
                        }
                    }
                    page = next;
                }
                at = end;
            }
        });
        let mut copied = 0;
        for (a, b) in runs {
            self.changed(a - start, b - start);
            self.card_changed(a - start, b - start);
            copied += b - a;
        }
        UNWATCHED[0].fetch_add((to - from) as u64, Ordering::Relaxed);
        UNWATCHED[1].fetch_add(copied as u64, Ordering::Relaxed);
        UNWATCHED[2].fetch_add(timed.elapsed().as_nanos() as u64, Ordering::Relaxed);
        copied
    }

    fn copy_whole(&self, from: usize, to: usize) -> usize {
        if self.cpu_less() {
            return self.note_without_cpu(from, to);
        }
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        if from < to && !crate::host::upcheck::on() && whole_accounted() {
            return self.copy_accounted(from, to);
        }
        if from < to && (crate::host::refresh_account() || refresh_bytes()) {
            // Counted as stored, not compared ([`whole_accounted`]).
            LEAN_ACCOUNT[2].fetch_add((to - from) as u64, Ordering::Relaxed);
            LEAN_ACCOUNT[3].fetch_add(1, Ordering::Relaxed);
        }
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.cpu().add(from - start) };
        if self.card.is_some() && from < to && crate::host::upcheck::on() {
            for_pieces_of(from - start, to - start, |a, b| {
                let was = self.card_held(a, b - a);
                // SAFETY: inside the mapping, as above.
                crate::host::copy_mapped(unsafe { self.cpu().add(a) }, (start + a) as *const u8, b - a, false);
                crate::host::upcheck::note(self.id, a, &was, &self.card_held(a, b - a));
            });
        } else {
            crate::host::copy_mapped(at, from as *const u8, to - from, false);
        }
        // After the bytes are in: a snapshot taken meanwhile is not current.
        self.changed(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = waited(&card.dirty);
        for (from, to) in runs {
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
            crate::budget::note_use(crate::budget::Class::Buffer, 1);
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.place.is_some() || self.cpu_less() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        if self.card.is_some() {
            // SAFETY: inside the mapping of the CPU's side, in a range no
            // refresh writes; the lock keeps the landing out.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.cpu().add(from), bytes.len()) };
        } else if let Some(snapshot) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            // SAFETY: the snapshot's allocation holds the copy's length.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), snapshot.as_mut_ptr().add(from), bytes.len()) };
        }
        self.changed(from, to);
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.cpu().cast_const()
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to || self.cpu_less() {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.cpu().add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((card.staging.as_ref(), before, card.size))
    }

    /// With `VICTORY_HASH_WRITTEN_ONLY`: bytes went up without a hash being
    /// recorded for them (no shader declared this submission). The next
    /// compare must hash the whole copy first, or it would call those bytes
    /// shader-written.
    pub(crate) fn card_hash_stale(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.hash_stale.load(Ordering::Relaxed))
    }

    /// Note such bytes (`Host::card_before` skipped the hash for this copy).
    pub(crate) fn card_note_hash_skipped(&self) {
        if let Some(card) = &self.card {
            card.hash_stale.store(true, Ordering::Relaxed);
        }
    }

    /// The whole copy was hashed again before a compare: its baseline is
    /// current again.
    pub(crate) fn card_hash_restored(&self) {
        if let Some(card) = &self.card {
            card.hash_stale.store(false, Ordering::Relaxed);
        }
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        if self.cpu_less() && !self.give_cpu_side() {
            return false;
        }
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || self.cpu_less() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if self.cpu_less() || at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.cpu().add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        put_changed(start + at, &was, title)
    }
}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: Some(none()),
                plain: Default::default(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
                me: std::sync::OnceLock::new(),
                size: len.next_multiple_of(PIECE as u64),
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let near: Vec<(usize, usize)> = skip.iter().copied().filter(|&(a, b)| a < hi && b > lo).collect();
            let parts: Vec<(usize, usize)> = outside(lo, hi, near).into_iter().map(|(a, b)| (a - lo, b - lo)).collect();
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.cpu().add(lo), &parts, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.note_landing(lo, hi);
                if self.cpu_less() && land_echo_card() {
                    // SAFETY: the caller's: `now` holds `[lo, hi)` as fetched.
                    let fetched = unsafe { std::slice::from_raw_parts(now as *const u8, hi - lo) };
                    self.hash_landed(lo, fetched, &parts);
                }
            }
            put += merged;
        }
        put
    }

    /// [`Shadow::relay_merge`] of a piece `[at, at + n)` (within one 64 KiB
    /// block of title memory) of a copy in the PC's memory; on any thread,
    /// as [`Shadow::land_card`]. The copy is read once and never written.
    /// Returns the bytes put into title memory.
    pub(crate) fn land_back(&self, at: usize, n: usize, notes: &mut crate::land::Notes) -> u64 {
        if self.card.is_some() || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        // The snapshot's memory stays where it is until the range is done
        // with (`copy_back_done`), which comes after this.
        let Some(held) = self.before.lock().unwrap_or_else(|e| e.into_inner()).as_mut().map(Vec::as_mut_ptr) else {
            return 0;
        };
        // SAFETY: inside the copy's mapping (checked above), which only the
        // card writes there, and inside the snapshot's allocation, which
        // holds the copy's length (`writing`): these offsets are in a range
        // declared and not done with, whose bytes it holds, and the lock
        // keeps out what else writes them. Title memory that is not there
        // is looked at again when the next flight that declared the range
        // lands.
        unsafe { crate::land::piece(self.start as usize + at, self.cpu().add(at), held.add(at), &[(0, n)], false, notes, self) }
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        self.changes.fetch_add(1, Ordering::SeqCst);
        self.quiet_clear(block * PAGE, (block + 1) * PAGE);
        let Some(at) = copied.get_mut(page) else {
            return false;
        };
        let held = *at != 0 && *at >= before && crate::watch::block_published(block);
        if held {
            *at = (*at).max(now);
        }
        held
    }
}

#[cfg(test)]
mod no_cpu_tests {
    use super::Shadow;

    #[test]
    fn a_copy_without_cpu_side_notes_ranges_and_gets_its_side_whole_on_a_shader_write() {
        let title: Vec<u8> = (0..(256 << 10)).map(|i| (i * 7 + 1) as u8).collect();
        let at = title.as_ptr() as usize;
        let shadow = Shadow::unbacked(at as u64, std::ptr::null_mut(), title.len() as u64, true);
        assert!(shadow.cpu_less());
        assert_eq!(shadow.copy(at + 4096, at + 8192), 4096);
        assert_eq!(shadow.take(at + 8192, at + 16384, true), 8192);
        assert_eq!(shadow.take_dirty(), [(4096, 16384)], "joined, whole, nothing read");
        assert!(shadow.give_cpu_side());
        assert!(!shadow.cpu_less());
        assert_eq!(shadow.take_dirty(), [(0, title.len())], "all of it goes up again");
        // SAFETY: the copy's own memory, `len` bytes.
        let held = unsafe { std::slice::from_raw_parts(shadow.cpu().cast_const(), title.len()) };
        assert!(held == &title[..], "the CPU's side holds title memory as it was");
        // With a side it takes the dwords that differ, as before.
        shadow.keep_stores();
        assert_eq!(shadow.take(at, at + 4096, true), 4096);
        assert!(shadow.take_dirty().is_empty(), "nothing differs");
    }
}

#[cfg(test)]
mod ram_idle_tests {
    use super::Shadow;
    use crate::ram::idle::IdleRule;

    /// `VICTORY_RAM_IDLE`: a CPU side decommitted at the sweep, title memory
    /// written in part meanwhile (refreshed with no side, from title memory),
    /// then a declared write over a part of it: the side comes back whole,
    /// from title memory as it is now, and all of it goes up again.
    #[test]
    fn an_idle_side_is_decommitted_and_rebuilt_whole_on_a_partial_write() {
        let mut title: Vec<u8> = (0..(256 << 10)).map(|i| (i * 13 + 5) as u8).collect();
        let at = title.as_ptr() as usize;
        let len = title.len();
        let shadow = Shadow::unbacked(at as u64, std::ptr::null_mut(), len as u64, true);
        assert!(shadow.give_cpu_side());
        shadow.take_dirty();
        let now = crate::host::moment() + (1 << 32);
        let rule = IdleRule { ms: 0, frames: 0 };
        let rebuilt = crate::ram::REBUILT[0].load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(shadow.drop_idle_cpu_side(now, rule), len as u64);
        assert!(shadow.cpu_less(), "no CPU side: refreshes read title memory");
        assert!(!shadow.card.as_ref().unwrap().plain.get().unwrap().committed(), "the pages went back");
        assert_eq!(shadow.drop_idle_cpu_side(now, rule), 0, "once");
        // The title writes part of it; a refresh with no side notes it to
        // go up from title memory (a read of the decommitted pages would
        // fault here).
        title[8192..12288].fill(0xa5);
        assert_eq!(shadow.take(at + 8192, at + 12288, true), 4096);
        assert_eq!(shadow.take_dirty(), [(8192, 12288)]);
        // A shader write declared over part of it: the side is rebuilt.
        shadow.writing(at + 4096, 100);
        assert!(!shadow.cpu_less());
        // SAFETY: the copy's own memory, `len` bytes, committed again.
        let held = unsafe { std::slice::from_raw_parts(shadow.cpu().cast_const(), len) };
        assert!(held == &title[..], "rebuilt from title memory as it is now");
        assert_eq!(shadow.take_dirty(), [(0, len)], "all of it goes up again");
        assert!(crate::ram::REBUILT[0].load(std::sync::atomic::Ordering::Relaxed) > rebuilt);
        // A range declared written keeps the side.
        assert_eq!(shadow.drop_idle_cpu_side(now + (1 << 32), rule), 0);
    }

    /// Notes of an old send and landings noted since the last refresh do
    /// not keep an idle side (with nothing in the air no merge is to come);
    /// a range declared written does.
    #[test]
    fn old_send_notes_and_landings_do_not_keep_an_idle_side() {
        let title: Vec<u8> = vec![9; 128 << 10];
        let at = title.as_ptr() as usize;
        let shadow = Shadow::unbacked(at as u64, std::ptr::null_mut(), title.len() as u64, true);
        assert!(shadow.give_cpu_side());
        shadow.take_dirty();
        shadow.card.as_ref().unwrap().sent.lock().unwrap().note(3, vec![(0, 4096)]);
        shadow.landing.store(true, std::sync::atomic::Ordering::Relaxed);
        let now = crate::host::moment() + (1 << 32);
        let rule = IdleRule { ms: 0, frames: 0 };
        shadow.pending.lock().unwrap().push((at, at + 64));
        assert_eq!(shadow.drop_idle_cpu_side(now, rule), 0, "declared written");
        shadow.pending.lock().unwrap().clear();
        assert_eq!(shadow.drop_idle_cpu_side(now, rule), title.len() as u64);
        assert!(shadow.card.as_ref().unwrap().sent.lock().unwrap().0.is_empty());
    }

    /// A copy that changes only the dwords the title changed (found by
    /// address) never gives its side up: what shaders wrote there lives on
    /// the card only.
    #[test]
    fn a_side_that_holds_more_than_a_mirror_is_kept() {
        let title: Vec<u8> = vec![3; 64 << 10];
        let shadow = Shadow::unbacked(title.as_ptr() as u64, std::ptr::null_mut(), title.len() as u64, true);
        assert!(shadow.give_cpu_side());
        shadow.changes_only.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(shadow.drop_idle_cpu_side(crate::host::moment() + (1 << 32), IdleRule { ms: 0, frames: 0 }), 0);
        assert!(!shadow.cpu_less());
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: Some(buffer),
            plain: Default::default(),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
                touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
                me: std::sync::OnceLock::new(),
            size: len as u64,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    /// Unwatched memory compared before it is taken: the pages with a
    /// changed byte (one at a page's end, one record across two pages) are
    /// taken whole and nothing else; the CPU's side then equals title memory,
    /// and a second compare takes nothing.
    #[test]
    fn unwatched_memory_takes_the_pages_that_differ() {
        use super::KERNEL_PAGE;
        assert!(crate::safecopy::on());
        const LEN: usize = 64 * KERNEL_PAGE + 100;
        let title = memory(LEN.next_multiple_of(KERNEL_PAGE), false);
        // SAFETY: committed memory of ours.
        let bytes = unsafe { std::slice::from_raw_parts_mut(title as *mut u8, LEN) };
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = (i * 7 % 251) as u8;
        }
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        // The CPU's side starts as zeros: everything differs.
        assert_eq!(shadow.copy_differing(title, title + LEN), LEN);
        assert_eq!(shadow.copy_differing(title, title + LEN), 0);
        bytes[3 * KERNEL_PAGE - 1] ^= 0xff;
        bytes[10 * KERNEL_PAGE - 2] ^= 0x55;
        bytes[10 * KERNEL_PAGE + 3] ^= 0x55;
        bytes[LEN - 1] ^= 1;
        let taken = shadow.copy_differing(title, title + LEN);
        assert_eq!(taken, 3 * KERNEL_PAGE + 100, "pages 2, 9, 10 and the last part");
        // SAFETY: the CPU's side, LEN bytes.
        let cpu = unsafe { std::slice::from_raw_parts(shadow.cpu(), LEN) };
        assert!(cpu == &bytes[..], "the CPU's side holds the title's bytes");
        assert_eq!(shadow.copy_differing(title + 5, title + LEN - 3), 0);
    }

    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        let _watch = crate::test_serial::watch();
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.cpu() as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.cpu() as usize) == bytes(many.cpu() as usize), "the CPU's side, round {round}");
            }
        }
    }

    /// Landings of one copy on several threads, the title writing dwords of
    /// the same blocks, and the title's bytes put into the CPU's side under
    /// the shaders' writes ([`Shadow::merge_under_writes`]), all at once. The
    /// card has never received the title's bytes: what is fetched holds older
    /// ones there, which must not be taken for shaders' writes.
    #[test]
    fn landings_and_title_bytes_going_in_keep_each_others_bytes() {
        assert!(crate::safecopy::on());
        const BLOCKS: usize = 16;
        const LEN: usize = BLOCKS * PIECE;
        let title = memory(LEN, true);
        let Some(shadow) = copy_of(title, LEN) else {
            return; // no host GPU
        };
        shadow.pending.lock().unwrap().push((title, title + LEN));
        // SAFETY: committed, aligned; touched as atomics or by the landing's
        // stores of whole dwords.
        let dword = |i: usize| unsafe { &*((title + i * 4) as *const AtomicU32) };
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            let writer = s.spawn(|| {
                let mut value = 1u32;
                while !stop.load(Ordering::Relaxed) {
                    for i in (1..LEN / 4).step_by(4 * 331) {
                        assert_eq!(dword(i).swap(value, Ordering::Relaxed), value - 1, "dword {i}: undone");
                    }
                    value += 1;
                    std::thread::sleep(std::time::Duration::from_micros(200));
                }
                value - 1
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let mut runs = usize::MAX;
                    assert!(!shadow.merge_under_writes(title, LEN, &mut runs));
                    // Sent up, as the preparing of a submission would: noted
                    // with a number behind the fetches'.
                    let card = shadow.card.as_ref().expect("made with one");
                    let mut dirty = card.dirty.lock().unwrap();
                    let mut sent = card.sent.lock().unwrap();
                    sent.note(9, std::mem::take(&mut *dirty));
                }
            });
            let mut now = vec![0u8; LEN];
            for round in 1..200u32 {
                for block in (0..BLOCKS).filter(|b| !(*b as u32 * 5 + round).is_multiple_of(3)) {
                    for i in (block * PIECE / 4 + 3..(block + 1) * PIECE / 4).step_by(4) {
                        now[i * 4..i * 4 + 4].copy_from_slice(&(round << 20 | i as u32).to_le_bytes());
                    }
                }
                let at = now.as_ptr() as usize;
                crate::land::each(BLOCKS, &|b| {
                    let mut notes = crate::land::Notes::default();
                    let (lo, hi) = (b * PIECE, (b + 1) * PIECE);
                    // SAFETY: the fetched bytes are `now`'s; each block once.
                    unsafe { shadow.land_card(&[(lo, hi, at + lo)], 8, &mut notes) };
                    notes.flush();
                });
                for i in (3..LEN / 4).step_by(4 * 53) {
                    let expect = u32::from_le_bytes(now[i * 4..i * 4 + 4].try_into().expect("four"));
                    assert_eq!(dword(i).load(Ordering::Relaxed), expect, "round {round} dword {i}");
                }
            }
            stop.store(true, Ordering::Relaxed);
            let last = writer.join().expect("nothing undone");
            assert!((1..LEN / 4).step_by(4 * 331).all(|i| dword(i).load(Ordering::Relaxed) == last));
        });
    }
}

struct Entry {
    end: u64,
    shadow: Option<Arc<Shadow>>,
    /// With `crate::cardlife`: its copy was dropped, and is not made again yet.
    dropped: bool,
}

/// Title buffers by (start address, resource), with their copy once made.
///
/// Read by every view a draw names, on all recording threads at once, and
/// written when a buffer comes, goes or gets its copy: readers share it.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), Entry>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), Entry>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    // What threads remember of it ([`FOUND`]) is of before.
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Answers a thread remembers.
const FOUND_MOST: usize = 1024;

/// An ask (address, bytes), the count of changes it was answered at, and the
/// answer.
type Found = (u64, u64, u64, std::sync::Weak<Shadow>);

thread_local! {
    /// The last answers of [`lookup`] out of [`BUFFERS`], by a hash of the
    /// ask: the same buffers are asked about draw after draw, from five
    /// threads, each time through the map's lock and a dozen of its nodes
    /// (7 % of the recording threads' time, profile waits-1).
    static FOUND: std::cell::RefCell<Vec<Found>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether [`FOUND`] is kept (`VICTORY_QUICK_FIND=0`: not).
fn quick_find() -> bool {
    crate::toggled!("VICTORY_QUICK_FIND")
}

fn found_at(address: u64, len: u64) -> usize {
    let h = (address ^ len.rotate_left(32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (h >> 54) as usize % FOUND_MOST
}

/// What this thread remembers of an ask, if nothing changed since.
fn found(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let changed = BUFFERS_CHANGED.load(Ordering::SeqCst);
    let shadow = FOUND.with(|f| {
        let f = f.borrow();
        let (a, n, at, shadow) = f.get(found_at(address, len))?;
        ((*a, *n, *at) == (address, len, changed)).then(|| shadow.upgrade()).flatten()
    })?;
    // Whoever takes the map to let a copy go that nobody holds finds it held
    // now, or had counted before: then it is not handed out.
    std::sync::atomic::fence(Ordering::SeqCst);
    (BUFFERS_CHANGED.load(Ordering::SeqCst) == changed).then_some(shadow)
}

/// Remembers an answer given while `changed` was the count.
fn remember(address: u64, len: u64, changed: u64, shadow: &Arc<Shadow>) {
    FOUND.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_empty() {
            f.resize_with(FOUND_MOST, || (0, 0, 0, std::sync::Weak::new()));
        }
        f[found_at(address, len)] = (address, len, changed, Arc::downgrade(shadow));
    });
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), Entry>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    buffers().insert(
        (start, resource),
        Entry {
            end: start + len,
            shadow: None,
            dropped: false,
        },
    );
}

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end > address)
        .map(|(k, e)| (k.0, e.end - k.0))
}

/// Title memory `[at, at + len)` is about to show something else or be
/// given up: what is in place there (`crate::inplace`) is taken out of the
/// tables, so that the next ask makes a copy or opens the memory anew, and
/// goes when no list and no slot holds it any more. Returns how many.
pub(crate) fn in_place_let_go(at: u64, len: u64) -> u64 {
    let end = at.saturating_add(len);
    let mut gone: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        let keys: Vec<(u64, u64)> = map
            .range((at.saturating_sub(WINDOW), 0)..(end, 0))
            .filter(|(key, shadow)| shadow.place.is_some() && key.0 + key.1 > at)
            .map(|(key, _)| *key)
            .collect();
        gone.extend(keys.into_iter().filter_map(|key| map.remove(&key)));
    }
    {
        // As `lookup` finds a buffer: among the 256 that start below.
        let mut map = buffers();
        for (_, entry) in map.range_mut(..(end, 0)).rev().take(256) {
            if entry.end > at && entry.shadow.as_ref().is_some_and(|s| s.place.is_some()) {
                gone.extend(entry.shadow.take());
            }
        }
    }
    let n = gone.len() as u64;
    for shadow in gone {
        crate::host::retire(shadow);
    }
    n
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, entry)| (key.0, entry.end - key.0, false)).collect();
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    lookup(address, len, false)
}

/// As [`find`], for an ask that is done with the copy when its list has
/// run (a draw's vertex and index buffers, indirect arguments): outside
/// buffer objects it takes a window that is there already and holds the
/// range ([`holder`]), and makes one of its own only if none does.
///
/// [`find`] names a window by the ask alone, which a descriptor slot needs
/// (the slot shows the window its view found when it was made, and the
/// pass that brings it up to date must find the same one). A draw needs no
/// such thing: it binds the copy it found and brings that copy up to date.
/// Named by the ask alone, every draw's range was a window of its own
/// wherever the windows are cut finer than 4 MiB: draws that bind
/// different ranges of the same memory then each copied their range, and
/// windows nothing asked for again for ten seconds were let go and made
/// (and copied) anew. Run 71, on a 256 KiB grid: 350 MB copied per frame
/// against 120 MB, 7,087 write-watch askings against 2,600, and 5,263
/// windows (4.5 GB) let go in two minutes against 393 in a whole run.
pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    // With whole windows (the default) there is one window to a cell and
    // nothing to choose: exactly `find`.
    if !fine() {
        return find(address, len);
    }
    lookup(address, len, true)
}

/// The copy [`find`] gives for a range inside a title buffer, if it was made.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    let end = address.checked_add(len.max(1))?;
    buffers_read().range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end).and_then(|(_, e)| e.shadow.clone())
}

fn lookup(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let shadow = lookup_made(address, len, any)?;
    shadow.bound();
    Some(shadow)
}

/// [`lookup`], before the copy found is noted as bound.
fn lookup_made(address: u64, len: u64, any: bool) -> Option<Arc<Shadow>> {
    let quick = quick_find();
    if quick && let Some(shadow) = found(address, len) {
        return Some(shadow);
    }
    let end = address.checked_add(len.max(1))?;
    {
        let map = buffers_read();
        match map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end) {
            // The copy is made already (nearly always).
            Some((_, Entry { shadow: Some(shadow), .. })) => {
                if quick {
                    // (Nobody changes the map while this lock is held.)
                    remember(address, len, BUFFERS_CHANGED.load(Ordering::SeqCst), shadow);
                }
                return Some(shadow.clone());
            }
            Some(_) => {}
            None => {
                drop(map);
                return loose(address, end, len <= 1, any);
            }
        }
    }
    let mut map = buffers();
    let key = map
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, e)| e.end >= end)
        .map(|(k, _)| *k);
    let Some(key) = key else {
        drop(map);
        return loose(address, end, len <= 1, any);
    };
    let entry = map.get_mut(&key)?;
    if entry.shadow.is_none() {
        let len = entry.end - key.0;
        // With `crate::cardlife`: made again after a drop.
        let remade = std::mem::take(&mut entry.dropped);
        if remade {
            crate::cardlife::count(crate::cardlife::REMADE, 1);
        }
        REUSED.with(|r| r.set(false));
        // Rounded up so that views ending in the buffer's last 256 bytes fit.
        // Shaders write some buffers (unordered access), so not upload memory.
        let size = len.next_multiple_of(1 << 16);
        // In place, if asked for and the memory can be opened
        // (`crate::inplace::place_for`): the buffer is the title's own
        // memory. Not the big ones `cards` puts in the card's memory: those
        // are read too often to stay in the PC's.
        let big = cards() && (size >= card_limits().0 || card_all());
        // Renderer port 1 (`crate::port`, `VICTORY_PORT_CONSTANTS=1`): the
        // title's 32-bit graphics heap in place, big or not.
        if let Some(placed) = crate::port::place_for(key.0, len, false, big) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        if !big && let Some(placed) = crate::inplace::place_for(key.0, len, false) {
            entry.shadow = Some(Arc::new(Shadow::placed(placed, key.0, len, false)));
            return entry.shadow.clone();
        }
        // `VICTORY_ZERO_COPY`: the title's own pages, where the copy would be
        // in the PC's memory alone.
        if !(big && card_has_room(size))
            && let Some(shadow) = crate::zerocopy::buffer(key.0, len)
        {
            entry.shadow = Some(shadow);
            return entry.shadow.clone();
        }
        // Write-combined memory with `VICTORY_WC_BAR`: one buffer in the card's
        // memory that the CPU maps, no CPU's side, nothing sent, and what
        // shaders write stays there ([`wc_bar`]).
        if wc_bar()
            && is_write_combined(key.0, len)
            && let Some((buffer, data)) = wc_mapped_for(size)
        {
            crate::host::name(&buffer, || {
                format!("title buffer {:#x}+{len:#x} mapped on the card", key.0)
            });
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "a write-combined buffer's host copy is in card memory the CPU maps"
            );
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
            shadow.mapped = true;
            *shadow.wc.get_mut() = 2;
            entry.shadow = Some(Arc::new(shadow));
            return entry.shadow.clone();
        }
        // With `plain_cpu_side`: the copy's CPU side is ordinary memory, and
        // only the card's side is a buffer; a buffer without a card side is
        // the one copy there is, and stays a shared buffer.
        let mut plain = None;
        let mut no_card = false;
        // With `buffer_no_cpu`: the card's side alone, until shaders write it.
        let mut cpu_less = None;
        if buffer_no_cpu() {
            match card_for(size) {
                Some(on_card) => cpu_less = Some(on_card),
                None => no_card = true,
            }
        }
        if cpu_less.is_none() && !no_card && plain_cpu_side() {
            match card_for(size) {
                None => no_card = true,
                Some(on_card) => match cpu_side(size) {
                Some((data, _, own)) if own.is_some() => plain = Some((on_card, data, own)),
                _ => {
                    CARD_BYTES[0].fetch_sub(size, Ordering::Relaxed);
                }
            },
            }
        }
        let (buffer, data, card) = if let Some(on_card) = cpu_less {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card, no CPU side", key.0));
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "a buffer's host copy is in the card's memory, with no CPU side until a shader writes it"
            );
            let card = Card {
                staging: None,
                plain: Default::default(),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
                me: std::sync::OnceLock::new(),
                size,
            };
            (on_card, std::ptr::null_mut(), Some(card))
        } else if let Some((on_card, data, own)) = plain {
            crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "a buffer's host copy is in the card's memory, its CPU side in ordinary memory"
            );
            let card = Card {
                staging: None,
                plain: plain_cell(own),
                before: Mutex::default(),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
                me: std::sync::OnceLock::new(),
                size,
            };
            (on_card, data, Some(card))
        } else {
            let (buffer, data) = host()?.shared_buffer(size)?;
            crate::host::name(&buffer, || format!("title buffer {:#x}+{len:#x}", key.0));
            // A big one, with `cards`: shaders get a buffer in the card's own
            // memory, and the one just made is the CPU's side.
            let (buffer, card) = match if no_card { None } else { card_for(size) } {
                Some(on_card) => {
                    crate::host::name(&on_card, || format!("title buffer {:#x}+{len:#x} on the card", key.0));
                    tracing::info!(
                        start = format_args!("{:#x}", key.0),
                        len,
                        "a buffer's host copy is in the card's memory"
                    );
                    let card = Card {
                        staging: Some(buffer),
                        plain: Default::default(),
                        before: Mutex::default(),
                        dirty: Mutex::default(),
                        sent: Mutex::default(),
                    touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
                    me: std::sync::OnceLock::new(),
                        size,
                    };
                    (on_card, Some(card))
                }
                None => (buffer, None),
            };
            (buffer, data, card)

        };
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        if len >= 16 << 20 {
            tracing::info!(
                start = format_args!("{:#x}", key.0),
                len,
                "large buffer copied to the host"
            );
        } else {
            tracing::debug!(
                start = format_args!("{:#x}", key.0),
                len,
                "buffer copied to the host"
            );
        }
        let mut shadow = Shadow::new(buffer, data, gpu, key.0, len);
        shadow.card = card;
        // With `crate::cardlife`: a card buffer reused holds another copy's
        // bytes, and a copy made again had every byte before; either takes
        // the whole buffer at its first refresh.
        let reused = REUSED.with(|r| r.replace(false)) && shadow.card.is_some();
        if remade && shadow.card.is_none() {
            crate::cardlife::count(crate::cardlife::REMADE_OFF_CARD, 1);
        }
        if reused || remade {
            *shadow.whole_first.get_mut() = true;
        }
        let shadow = Arc::new(shadow);
        if shadow.card.is_some() {
            carded(&shadow);
        }
        entry.shadow = Some(shadow);
    }
    entry.shadow.clone()
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end, and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Whether the window of an ask without a length begins at the ask instead
/// of at the 4 MiB line below it. Such an ask (a root view) reads from its
/// address to the end of its 4 MiB cell; what lies below the lowest
/// address ever asked for in the cell is memory the host zeroed and nothing
/// reads (513 of run 65's 782 windows were asked for that way, 2,052 MB;
/// of all windows' 3,236 MB, 1,988 MB were ever copied). With this on, the
/// window is the cell's tail from the ask's step on ([`TAIL_STEP`]); an ask
/// lower in the cell later makes a longer tail, which every ask from then
/// on takes, and the shorter one goes when nothing holds it any more.
/// shortcut: off unless `VICTORY_WINDOW_TAILS=1`. A longer tail is another
/// host buffer than the shorter one: what was bound to the shorter stays
/// right only because every list brings up to date the copy it bound
/// (`draw.rs` keeps a root view's copy with its slot). It pays only
/// together with `VICTORY_WINDOW_KB` below 4096: on the 4 MiB grid an ask
/// with a length in the same cell makes the whole cell's window, and the
/// tail is that.
fn tails() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WINDOW_TAILS").is_some_and(|v| v == "1"))
}

/// Tails begin on multiples of this. A longer tail is a new host buffer,
/// filled from title memory from its first byte to its last: begun on the
/// 64 KiB page of each ask, a cell whose asks came from the top down made
/// up to 63 of them, one after the other (part of run 71's copies). On
/// this step it is 15 at most, and a tail holds up to 192 KiB it did not
/// need.
const TAIL_STEP: u64 = 256 << 10;

/// The window (start, bytes) a tail ask at `address` makes: from the ask's
/// step ([`TAIL_STEP`]) to the end of its 4 MiB cell.
fn tail_of(address: u64, end: u64) -> (u64, u64) {
    let (cell, len) = window_of(address, end, WINDOW);
    let start = address & !(TAIL_STEP - 1);
    (start, cell + len - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

/// Whether windows may be smaller than their 4 MiB cell (a finer grid, or
/// tails): only then is there more than one window to choose from.
fn fine() -> bool {
    tails() || window() < WINDOW
}

/// For the memory line: the bytes of title memory the windows alive lie
/// over (each byte once), beside the windows' own bytes in
/// [`memory`]: the difference is memory that is in more than one window,
/// which is copied once for each.
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Of `windows` (start, bytes; in order), the longest tail a tail ask at
/// `address` can take: the first that begins in the ask's cell at or below
/// the ask's page and ends where the cell ends.
fn longest_tail(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    let (cell, len) = window_of(address, end, WINDOW);
    let step = address & !(TAIL_STEP - 1);
    windows
        .filter(|&(start, bytes)| start >= cell && start <= step && start + bytes == cell + len)
        .min()
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, e)| e.end >= end);
    found.map(|(k, e)| (k.0, e.end - k.0))
}

/// Whether a title buffer of at most `most` bytes lies in `[address, address
/// + len)`, all of it or in part.
pub(crate) fn small_buffer_in(address: u64, len: u64, most: u64) -> bool {
    let map = buffers_read();
    map.range((address.saturating_sub(most), 0)..(address + len, 0))
        .any(|(key, entry)| entry.end > address && entry.end - key.0 <= most)
}

/// A copy of the memory `[start, start + len)` (an arena of
/// [`crate::memory`]'s, its directory, title memory around a small buffer)
/// for the programs that find memory by address, on the card: the structures
/// rays are traced through, read with every step of every ray.
///
/// What shaders write there by address is not brought back, so the copy is
/// the only place that has it. The CPU's side holds the bytes as they were
/// last taken, and only dwords that changed since go up.
pub(crate) fn by_address(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let host = host()?;
    if !cards() || !host.card_ready() {
        return None;
    }
    // At most so much on the card's own memory (4 GiB unless
    // `VICTORY_MEMORY_CARD_MB` says otherwise), and while it has room; past
    // that the side shaders see is in the PC's memory.
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    static USED: AtomicU64 = AtomicU64::new(0);
    let most = *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    });
    let room = host.video_memory().is_none_or(|[budget, used, ..]| used + len < budget / 100 * 97);
    // `VICTORY_ZERO_COPY=2`: no CPU side, as windows without one
    // ([`window_no_cpu`]): what the title changed goes up from its memory.
    let (data, staging, plain) =
        if crate::zerocopy::level() >= 2 && window_no_cpu() { (std::ptr::null_mut(), None, None) } else { cpu_side(len)? };
    let on_card = if room && USED.fetch_add(len, Ordering::Relaxed) + len <= most {
        host.uav_buffer(len)
    } else {
        None
    };
    let buffer = match on_card {
        Some(buffer) => buffer,
        None => host.shared_buffer(len)?.0,
    };
    if let Some(staging) = &staging {
        crate::host::name(staging, || format!("title memory {start:#x}+{len:#x} by address, the CPU's side"));
    }
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} by address"));
    // (Counted down with the windows' on the card when it goes.)
    WINDOW_CARD_BYTES.fetch_add(len, Ordering::Relaxed);
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.changes_only.store(true, Ordering::Relaxed);
    shadow.card = Some(Card {
        staging,
        plain: plain_cell(plain),
        before: Mutex::default(),
        dirty: Mutex::default(),
        sent: Mutex::default(),
        touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
        me: std::sync::OnceLock::new(),
        size: len,
    });
    let shadow = Arc::new(shadow);
    carded(&shadow);
    Some(shadow)
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

fn loose(address: u64, end: u64, unsized_ask: bool, any: bool) -> Option<Arc<Shadow>> {
    let (cell, _) = window_of(address, end, WINDOW);
    let named = window_of(address, end, if unsized_ask { WINDOW } else { window() });
    // Under the lock, with the handing out: see `let_go_idle`.
    let note = |shadow: &Shadow| {
        if gpu_mem_rank() {
            shadow.heat[2].fetch_add(1, Ordering::Relaxed);
        }
        // (Read first: the lines are shared by all recording threads.)
        let now = crate::host::moment();
        let used = shadow.used.load(Ordering::Relaxed);
        if used != now {
            shadow.used.store(now, Ordering::Relaxed);
            // (A frame's first ask; now and then two count one frame.)
            if used >> 32 != now >> 32 && window_heat() {
                shadow.heat[0].fetch_add(1, Ordering::Relaxed);
                crate::budget::note_use(crate::budget::Class::Window, 1);
            }
        }
        if shadow.asked[0].load(Ordering::Relaxed) > address {
            shadow.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if shadow.asked[1].load(Ordering::Relaxed) < end {
            shadow.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            shadow.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    let kind = if unsized_ask { Ask::Unsized } else if any { Ask::Any } else { Ask::Sized };
    // `VICTORY_ZERO_COPY`: the title's own pages, if made for memory that
    // holds the ask (made where a copy would be, [`zero_copy_window`]).
    if let Some(shadow) = crate::zerocopy::found(address, end, unsized_ask) {
        note(&shadow);
        return Some(shadow);
    }
    if window_unify() > 0 {
        let name = if unsized_ask && tails() { tail_of(address, end) } else { named };
        return unified(address, end, name, kind, &note);
    }
    // The window is there already (nearly always): readers share the lock.
    if !(unsized_ask && tails()) && !(any && fine() && !unsized_ask) {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = map.get(&named) {
            note(shadow);
            return Some(shadow.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    let (start, len) = if unsized_ask && tails() {
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        longest_tail(there, address, end).unwrap_or_else(|| tail_of(address, end))
    } else if any && fine() && !unsized_ask {
        // The windows that begin in the ask's cell at or below the ask (one
        // that begins in a cell below and reaches this far is passed over:
        // the ask then makes its own).
        let there = map.range((cell, 0)..=(address, u64::MAX)).map(|(key, _)| *key);
        holder(there, address, end).unwrap_or(named)
    } else {
        named
    };
    if let Some(shadow) = map.get(&(start, len)) {
        note(shadow);
        return Some(shadow.clone());
    }
    if let Some(shadow) = zero_copy_window(address, end, unsized_ask) {
        note(&shadow);
        return Some(shadow);
    }
    let shadow = make_window(start, len)?;
    count_overlap(&map, start, len, kind);
    note(&shadow);
    longest(len);
    map.insert((start, len), shadow.clone());
    Some(shadow)
}

/// `VICTORY_ZERO_COPY` (`crate::zerocopy`): instead of a new window for an
/// ask of `[address, end)`, a buffer over the title's own pages, where the
/// copy would be in the PC's memory alone. Kept apart from the copies'
/// table: one window of copies may be several runs of pages.
fn zero_copy_window(address: u64, end: u64, unsized_ask: bool) -> Option<Arc<Shadow>> {
    crate::zerocopy::window(address, end, unsized_ask, |len| window_card_room(address, len))
}

/// A new window of title memory `[start, start + len)` outside buffers, not
/// yet in the table: in place, mapped on the card, with a card side, or in
/// the PC's memory alone.
fn make_window(start: u64, len: u64) -> Option<Arc<Shadow>> {
    let mut in_vram = false;
    // In place, if asked for and the window's memory can be opened: the
    // window is the title's own memory, with nothing to copy.
    if let Some(placed) = crate::port::place_for(start, len, true, false).or_else(|| crate::inplace::place_for(start, len, true)) {
        return Some(Arc::new(Shadow::placed(placed, start, len, true)));
    }
    // One buffer in the card's memory, filled by the CPU through the bus.
    if let Some((buffer, data)) = window_mapped_for(len) {
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} mapped on the card"));
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut shadow = Shadow::new(buffer, data, gpu, start, len);
        shadow.window = true;
        shadow.mapped = true;
        return Some(Arc::new(shadow));
    }
    // With `plain_cpu_side` the CPU's side is ordinary memory (only a window
    // with a card side has one; one without is the one copy there is).
    let mut plain = None;
    let mut no_card = false;
    // With `window_no_cpu`: the card's side alone.
    let mut cpu_less = None;
    if window_no_cpu() {
        match window_card_for(start, len) {
            Some((on_card, vram)) => {
                cpu_less = Some(on_card);
                in_vram = vram;
            }
            None => no_card = true,
        }
    }
    if cpu_less.is_none() && !no_card && plain_cpu_side() {
        match window_card_for(start, len) {
            None => no_card = true,
            Some((on_card, vram)) => match cpu_side(len) {
            Some((data, _, own)) if own.is_some() => {
                plain = Some((on_card, data, own));
                in_vram = vram;
            }
            _ => {
                WINDOW_CARD_BYTES.fetch_sub(len, Ordering::Relaxed);
            }
        },
        }
    }
    let (buffer, data, card) = if let Some(on_card) = cpu_less {
        crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card, no CPU side"));
        let card = Card {
            staging: None,
            plain: Default::default(),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
            me: std::sync::OnceLock::new(),
            size: len,
        };
        (on_card, std::ptr::null_mut(), Some(card))
    } else if let Some((on_card, data, own)) = plain {
        crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
        let card = Card {
            staging: None,
            plain: plain_cell(own),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
            me: std::sync::OnceLock::new(),
            size: len,
        };
        (on_card, data, Some(card))
    } else {
        let (buffer, data) = host()?.shared_buffer(len)?;
        crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x}"));
        // With room for windows on the card (`window_card_most`): shaders get a
        // buffer there, and the one just made is the CPU's side.
        let (buffer, card) = match if no_card { None } else { window_card_for(start, len) } {
            Some((on_card, vram)) => {
                in_vram = vram;
                crate::host::name(&on_card, || format!("title memory {start:#x}+{len:#x} on the card"));
                let card = Card {
                    staging: Some(buffer),
                    plain: Default::default(),
                    before: Mutex::default(),
                    dirty: Mutex::default(),
                    sent: Mutex::default(),
                    touched: Default::default(), hash_stale: Default::default(), life: Default::default(),
                    me: std::sync::OnceLock::new(),
                    size: len,
                };
                (on_card, Some(card))
            }
            None => (buffer, None),
        };
        (buffer, data, card)

    };
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        "loose memory copied to the host"
    );
    let mut shadow = Shadow::new(buffer, data, gpu, start, len);
    shadow.window = true;
    shadow.card = card;
    shadow.in_vram = in_vram;
    let shadow = Arc::new(shadow);
    if shadow.card.is_some() {
        carded(&shadow);
    }
    Some(shadow)
}

/// The kind of ask a window was made for: with a length (descriptor views
/// and the like, [`find`]), without one (root views), or by a draw that may
/// take any window ([`find_any`]).
#[derive(Clone, Copy)]
enum Ask {
    Sized = 0,
    Unsized = 1,
    Any = 2,
}

/// The longest window made so far: a window that overlaps an ask begins at
/// most this far below it.
static LONGEST: AtomicU64 = AtomicU64::new(0);

fn longest(len: u64) {
    if LONGEST.load(Ordering::Relaxed) < len {
        LONGEST.fetch_max(len, Ordering::Relaxed);
    }
}

/// The windows of `map` that hold part of `[start, end)`, in order of start.
fn overlapping(
    map: &BTreeMap<(u64, u64), Arc<Shadow>>,
    start: u64,
    end: u64,
) -> impl Iterator<Item = (&(u64, u64), &Arc<Shadow>)> {
    let low = start.saturating_sub(LONGEST.load(Ordering::Relaxed));
    map.range((low, 0)..(end, 0)).filter(move |((s, l), _)| s + l > start)
}

/// Since the start, windows made while others alive held part of their
/// memory, by [`Ask`] (with a length, without one, a draw's): the windows
/// ([0..3]), their bytes others held ([3..6]); and of the windows they
/// overlapped, those a descriptor slot showed ([6]) and those a list held
/// ([7]).
static OVERLAPS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Counts a window about to go into `map` in [`OVERLAPS`] if others there
/// hold part of its memory.
fn count_overlap(map: &BTreeMap<(u64, u64), Arc<Shadow>>, start: u64, len: u64, kind: Ask) {
    let end = start + len;
    let (mut spans, mut slots, mut lists) = (Vec::new(), 0, 0);
    for (&(s, l), shadow) in overlapping(map, start, end) {
        spans.push((s.max(start), (s + l).min(end) - s.max(start)));
        slots += u64::from(crate::host::references(&shadow.buffer) > 1);
        lists += u64::from(Arc::strong_count(shadow) > 1);
    }
    if spans.is_empty() {
        return;
    }
    let k = kind as usize;
    OVERLAPS[k].fetch_add(1, Ordering::Relaxed);
    OVERLAPS[3 + k].fetch_add(cover(spans.into_iter()), Ordering::Relaxed);
    OVERLAPS[6].fetch_add(slots, Ordering::Relaxed);
    OVERLAPS[7].fetch_add(lists, Ordering::Relaxed);
}

/// For the memory line: [`OVERLAPS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn overlaps() -> [u64; 8] {
    OVERLAPS.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// How far windows outside buffers are made one copy per byte of title
/// memory (`VICTORY_WINDOW_UNIFY`; 0, the default, as before: a window is
/// named by its ask alone, and asks that cut the same memory differently
/// each get a window, which is copied once each: 2019 MB of windows over
/// 1470 MB of title memory in one measured run).
/// - `1`: the ask's name is not the window ([`NAMES`]): an ask a window
///   alive holds whole takes it ([`plan`]), for [`find`] as for
///   [`find_any`]. A name keeps the window it first took while that one
///   lives, so a descriptor slot made on it and the pass that brings the
///   slot's copy up to date find the same one.
/// - `2`: and an ask that crosses windows alive makes their union (on
///   [`TAIL_STEP`], inside the ask's 4 MiB cells), and the windows the union
///   holds whole are let go ([`retire_window`]) if nothing holds them: no
///   descriptor slot shows them, no list holds them, no shader writes them.
///   Those still held stay, and are counted.
/// - `3`: and the sweep ([`let_go_idle`]) lets go of windows that nothing
///   holds any more and another window alive holds whole: what a slot kept
///   moves to the union once the title writes the slot again.
///
/// A/B with the same `VICTORY_WINDOW_KB` and `VICTORY_WINDOW_TAILS` on both
/// sides; read the `memory, windows` line (windows' MB against the MB they
/// lie over) and keep "buffer views of the heap whose slot showed another
/// copy" at 0.
fn window_unify() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        // (`VICTORY_RAM_WINDOWS` makes it 3 unless it is set, without
        // unions: [`window_unions`].)
        let unset = if crate::ram::windows_on() { 3 } else { 0 };
        std::env::var("VICTORY_WINDOW_UNIFY").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(unset).min(3)
    })
}

/// Whether an ask that crosses windows alive makes their union
/// ([`window_unify`] 2 and up). Not with `VICTORY_RAM_WINDOWS` when
/// `VICTORY_WINDOW_UNIFY` is unset (`crate::ram::windows_on`): a union is a
/// new window beside those a slot or a list still holds, more memory (and
/// card room) until they go; run 677 made 3,321, with 5,840 MB of the
/// windows they held kept that way. Without unions an ask takes the window
/// alive that holds it, or makes its own named window, and the sweep lets
/// go of the windows another alive holds once nothing holds them: memory
/// only goes down.
fn window_unions() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        window_unify() >= 2 && !(crate::ram::windows_on() && std::env::var_os("VICTORY_WINDOW_UNIFY").is_none())
    })
}

/// Whether the card's room for windows ([`window_card_most`]) goes to the
/// windows draws ask for most (`VICTORY_WINDOW_HEAT=1`; off by default: the
/// first windows made take it, and the rest stay in the PC's memory, read
/// across the bus every time a draw binds them: about 1.5 GB of windows
/// bound a frame on an 8 GB card). With it
/// - each window counts the frames it is asked for in (every bind finds
///   its window), a score that loses a quarter at each sweep, kept also by
///   4 MiB cell so that a window made anew knows how hot its memory was;
/// - the last quarter of the room is only for windows of hot memory;
/// - at each sweep (once a second) hot windows in the PC's memory take the
///   place of the coldest windows on the card, at most 64 MiB a sweep: the
///   cold one is let go (and its bytes taken off the room at once), and the
///   hot one is let go to be made anew on the card at its next ask. Only
///   windows nothing holds move ([`free_window`]: no descriptor slot shows
///   them, no list holds them, no shader writes them); a hot one still held
///   moves at a later sweep, the room kept for it meanwhile.
fn window_heat() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_WINDOW_HEAT").is_some_and(|v| v == "1") || crate::budget::on() || gpu_mem_rank()
    })
}

/// `VICTORY_GPU_MEM=1` (the host's side of how the card reaches title memory; the
/// translator's is `victory_shader` `emit/memplan.rs`): the card's room for windows goes by
/// rank, as with [`window_heat`] (which it turns on), but a window's rank is the binds that
/// ask for it (every draw or dispatch that reads it, not one a frame), decayed as the heat
/// is: what the card reads of a window in the PC's memory crosses the bus once per bind, so
/// a window many draws of every frame read moves before one a single draw reads, at the
/// same cost in card room per byte. Within the budget as it is, no more room. Every fourth
/// sweep (about 4 s) the line "gpu mem: windows by rank" says per frame how many binds and
/// bytes bound went to windows on the card and in the PC's memory, and the most-ranked
/// windows left in the PC's memory.
fn gpu_mem_rank() -> bool {
    victory_shader::emit::gpu_mem()
}

/// With [`gpu_mem_rank`]: the moment of the last line and the sweeps since.
static RANK_LINE: Mutex<(u64, u32)> = Mutex::new((0, 0));

/// A window's score from which it is hot ([`window_heat`]): asked for in
/// about two frames a second, steadily (the score settles at four times the
/// frames per sweep).
const HOT: u64 = 8;

/// With [`window_heat`]: the score of the hottest window of each 4 MiB cell
/// of title memory, by the cell's start, decayed as the windows' are.
static CELL_HEAT: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

/// Whether a window of `[start, start + len)` is of hot memory.
fn hot_memory(start: u64, len: u64) -> bool {
    let cells = CELL_HEAT.lock().unwrap_or_else(|e| e.into_inner());
    cells.range(start & !(WINDOW - 1)..start + len).any(|(_, &warm)| warm >= HOT)
}

/// Since the start, with [`window_heat`]: hot windows let go from the PC's
/// memory to be made on the card, and their bytes ([0], [1]); cold windows
/// let go from the card for them, and their bytes ([2], [3]). As of the last
/// sweep: hot windows in the PC's memory and their bytes ([4], [5]); windows
/// on the card and their bytes ([6], [7]), of them cold ([8], [9]).
static HEAT: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// For the memory line: [`HEAT`].
#[cfg(feature = "diagnostics")]
pub(crate) fn heat_counts() -> [u64; 10] {
    HEAT.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// The sweep's part of [`window_heat`], under [`LOOSE`]'s write lock: takes
/// the windows that move out of `map`.
fn swap_heat(map: &mut BTreeMap<(u64, u64), Arc<Shadow>>) -> Vec<Arc<Shadow>> {
    const MOST_PER_SWEEP: u64 = 64 << 20;
    let mut hot = Vec::new();
    let mut cold = Vec::new();
    let mut now = [0u64; 6];
    let mut ranks: Vec<(u64, u64, (u64, u64), bool)> = Vec::new();
    {
        let mut cells = CELL_HEAT.lock().unwrap_or_else(|e| e.into_inner());
        for warm in cells.values_mut() {
            *warm = *warm * 3 / 4;
        }
        cells.retain(|_, warm| *warm > 0);
        for (&key, s) in map.iter() {
            let frames = s.heat[0].swap(0, Ordering::Relaxed);
            let warm = s.heat[1].load(Ordering::Relaxed) * 3 / 4 + frames;
            s.heat[1].store(warm, Ordering::Relaxed);
            let asks = s.heat[2].swap(0, Ordering::Relaxed);
            let rank = s.heat[3].load(Ordering::Relaxed) * 3 / 4 + asks;
            s.heat[3].store(rank, Ordering::Relaxed);
            if gpu_mem_rank() && !(s.place.is_some() || s.mapped) {
                ranks.push((rank, asks, key, s.in_vram));
            }
            // With `VICTORY_GPU_MEM` the order is by binds (the hot test stays by frames).
            let order = if gpu_mem_rank() { rank } else { warm };
            let mut cell = key.0 & !(WINDOW - 1);
            while cell < key.0 + key.1 {
                let there = cells.entry(cell).or_insert(0);
                *there = (*there).max(warm);
                cell += WINDOW;
            }
            if s.place.is_some() || s.mapped {
                continue;
            }
            if s.in_vram {
                now[2] += 1;
                now[3] += key.1;
                if warm < HOT {
                    now[4] += 1;
                    now[5] += key.1;
                }
                cold.push((order, warm, key));
            } else if warm >= HOT {
                now[0] += 1;
                now[1] += key.1;
                hot.push((order, key));
            }
        }
    }
    for (i, n) in now.into_iter().enumerate() {
        HEAT[4 + i].store(n, Ordering::Relaxed);
    }
    if gpu_mem_rank() {
        rank_line(&mut ranks);
    }
    let most = window_card_most();
    cold.sort_unstable();
    // The one budget (`VICTORY_TEXTURES=2`): the class gives up what it was
    // asked, the coldest windows first, whatever the heat of the rest.
    let mut out = Vec::new();
    if crate::budget::on() {
        let mut want = crate::budget::shed(crate::budget::Class::Window);
        for &(_, _, there) in &cold {
            if want == 0 {
                break;
            }
            if !map.get(&there).is_some_and(free_window) {
                continue;
            }
            let Some(gone) = map.remove(&there) else { continue };
            if let Some(card) = &gone.card
                && !gone.card_given.swap(true, Ordering::Relaxed)
            {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            }
            want = want.saturating_sub(there.1);
            HEAT[2].fetch_add(1, Ordering::Relaxed);
            HEAT[3].fetch_add(there.1, Ordering::Relaxed);
            out.push(gone);
        }
    }
    if most == 0 || hot.is_empty() {
        return out;
    }
    // A window made anew would not get to the card ([`window_room_for`]).
    if crate::budget::on() {
        if !crate::budget::admits(crate::budget::Class::Window, 0) {
            return out;
        }
    } else if !windows_over_full()
        && let Some([budget, used, ..]) = host().and_then(|h| h.video_memory())
        && used > budget / 10 * 8
    {
        return out;
    }
    hot.sort_unstable_by(|a, b| b.cmp(a));
    let (mut left, mut next) = (MOST_PER_SWEEP, 0);
    'hot: for (warm, key) in hot {
        if key.1 > left {
            break;
        }
        while WINDOW_CARD_BYTES.load(Ordering::Relaxed) + key.1 > most {
            // The coldest on the card first, while it is much colder.
            let Some(&(cool, cool_frames, there)) = cold.get(next) else { break 'hot };
            if cool_frames >= HOT || cool * 2 >= warm {
                break 'hot;
            }
            next += 1;
            if !map.get(&there).is_some_and(free_window) || there.1 > left {
                continue;
            }
            let Some(gone) = map.remove(&there) else { continue };
            if let Some(card) = &gone.card
                && !gone.card_given.swap(true, Ordering::Relaxed)
            {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            }
            left -= there.1;
            HEAT[2].fetch_add(1, Ordering::Relaxed);
            HEAT[3].fetch_add(there.1, Ordering::Relaxed);
            out.push(gone);
        }
        if map.get(&key).is_some_and(free_window)
            && let Some(gone) = map.remove(&key)
        {
            left -= key.1;
            HEAT[0].fetch_add(1, Ordering::Relaxed);
            HEAT[1].fetch_add(key.1, Ordering::Relaxed);
            out.push(gone);
        }
    }
    out
}

/// The window an ask's name took, by name ([`NAMES`]).
type Names = BTreeMap<(u64, u64), ((u64, u64), std::sync::Weak<Shadow>)>;

/// With [`window_unify`]: the window each ask's name (the window
/// [`window_of`] or [`tail_of`] gives it) took, by name: its span (its key
/// in [`LOOSE`]) and the window. Weak, so that it does not count as a
/// holder ([`let_go_idle`] looks at the strong count); an entry is good only
/// while [`LOOSE`] has that same window under that span, which is looked at
/// under [`LOOSE`]'s lock (always taken before this one).
static NAMES: RwLock<Names> = RwLock::new(BTreeMap::new());

/// The window alive `name` took, if it is still in `map`.
fn named_window(map: &BTreeMap<(u64, u64), Arc<Shadow>>, names: &Names, name: (u64, u64)) -> Option<Arc<Shadow>> {
    let (span, weak) = names.get(&name)?;
    map.get(span).filter(|s| std::ptr::eq(Arc::as_ptr(s), weak.as_ptr())).cloned()
}

/// Since the start, with [`window_unify`]: names that took a window alive
/// holding them ([0]); unions made ([1]); windows the unions held whole and
/// let go, and their bytes ([2], [3]); windows the unions held whole that a
/// slot or a list held, and their bytes ([4], [5]); windows the sweep let go
/// for another that holds them, and their bytes ([6], [7]).
static UNIFIED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// Every ten seconds while [`window_unify`] is on (and without the
/// diagnostics build): the windows' bytes against the bytes of title memory
/// they lie over, which level 2 and 3 are to bring together, and what
/// stands in the way.
pub(crate) fn unify_tick() {
    if window_unify() == 0 {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 10_000 || LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_err() {
        return;
    }
    let (windows, bytes) = {
        let m = memory();
        (m[2], m[3])
    };
    let covered = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        cover(loose.keys().copied())
    };
    let u = unified_counts();
    let mb = |b: u64| b as f64 / (1 << 20) as f64;
    tracing::info!(
        "memory, windows (VICTORY_WINDOW_UNIFY={}): {} windows of {:.0} MB lie over {:.0} MB of title memory ({:.0} MB more than they cover, copied more than once);          {} names took a window that holds them, {} unions made, {} windows {:.0} MB let go into them, {} windows {:.0} MB they hold kept for a slot or a list,          {} windows {:.0} MB let go by the sweep for one that holds them",
        window_unify(),
        windows,
        mb(bytes),
        mb(covered),
        mb(bytes.saturating_sub(covered)),
        u[0],
        u[1],
        u[2],
        mb(u[3]),
        u[4],
        mb(u[5]),
        u[6],
        mb(u[7]),
    );
}

/// For the memory line: [`UNIFIED`].
pub(crate) fn unified_counts() -> [u64; 8] {
    UNIFIED.each_ref().map(|n| n.load(Ordering::Relaxed))
}

/// Whether a window may be let go for another that holds its memory:
/// nothing but the table holds it (no list, no descriptor slot), shaders
/// were never declared to write it (what they wrote would be on the card's
/// side only), and no shader write or snapshot of it is outstanding.
///
/// Called under [`LOOSE`]'s write lock: the copy's own locks are only tried
/// (one held elsewhere says it is busy), so that nothing that holds one of
/// them while it looks a window up can wait on the table and be waited on.
fn free_window(shadow: &Arc<Shadow>) -> bool {
    fn empty<T>(lock: &Mutex<T>, empty: impl FnOnce(&T) -> bool) -> bool {
        match lock.try_lock() {
            Ok(held) => empty(&held),
            Err(std::sync::TryLockError::Poisoned(e)) => empty(&e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => false,
        }
    }
    Arc::strong_count(shadow) == 1
        && crate::host::references(&shadow.buffer) == 1
        && !shadow.written()
        && empty(&shadow.pending, Vec::is_empty)
        && empty(&shadow.before, Option::is_none)
        && shadow.card.as_ref().is_none_or(|c| empty(&c.before, Option::is_none))
}

/// [`loose`] with [`window_unify`]: the window for the ask `[address, end)`
/// named `name`.
fn unified(address: u64, end: u64, name: (u64, u64), kind: Ask, note: &dyn Fn(&Shadow)) -> Option<Arc<Shadow>> {
    {
        // The name has its window (nearly always): readers share the locks.
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let names = NAMES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(shadow) = named_window(&map, &names, name) {
            note(&shadow);
            return Some(shadow);
        }
    }
    // Under the lock from the look to the handing out: see `let_go_idle`.
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(shadow) = named_window(&map, &NAMES.read().unwrap_or_else(|e| e.into_inner()), name) {
        note(&shadow);
        return Some(shadow);
    }
    let (lo, hi) = plan_region(name, address, end);
    let there: Vec<(u64, u64)> = overlapping(&map, lo, hi).map(|(key, _)| *key).collect();
    let unsized_ask = matches!(kind, Ask::Unsized);
    let (span, over) = match plan(&there, name, address, end, unsized_ask, window_unions()) {
        Plan::Take(span) => {
            let shadow = map.get(&span)?.clone();
            NAMES.write().unwrap_or_else(|e| e.into_inner()).insert(name, (span, Arc::downgrade(&shadow)));
            UNIFIED[0].fetch_add(1, Ordering::Relaxed);
            note(&shadow);
            return Some(shadow);
        }
        Plan::Make { span, over } => (span, over),
    };
    if let Some(shadow) = map.get(&span) {
        // (Not made by `plan`, which takes a window that holds the ask; but
        // the table's window must never be replaced under its key.)
        let shadow = shadow.clone();
        NAMES.write().unwrap_or_else(|e| e.into_inner()).insert(name, (span, Arc::downgrade(&shadow)));
        note(&shadow);
        return Some(shadow);
    }
    // (Not named: the name's next ask finds it in `crate::zerocopy` first.)
    if let Some(shadow) = zero_copy_window(address, end, matches!(kind, Ask::Unsized)) {
        note(&shadow);
        return Some(shadow);
    }
    let shadow = make_window(span.0, span.1)?;
    count_overlap(&map, span.0, span.1, kind);
    let mut gone = Vec::new();
    for key in over {
        let Some(old) = map.get(&key) else { continue };
        if free_window(old) {
            gone.extend(map.remove(&key));
        } else {
            UNIFIED[4].fetch_add(1, Ordering::Relaxed);
            UNIFIED[5].fetch_add(key.1, Ordering::Relaxed);
        }
    }
    if span != name {
        UNIFIED[1].fetch_add(1, Ordering::Relaxed);
    }
    note(&shadow);
    longest(span.1);
    map.insert(span, shadow.clone());
    NAMES.write().unwrap_or_else(|e| e.into_inner()).insert(name, (span, Arc::downgrade(&shadow)));
    drop(map);
    for old in gone {
        UNIFIED[2].fetch_add(1, Ordering::Relaxed);
        UNIFIED[3].fetch_add(old.len, Ordering::Relaxed);
        retire_window(old);
    }
    Some(shadow)
}

/// What an ask outside buffers gets ([`plan`]).
#[derive(Debug, PartialEq, Eq)]
enum Plan {
    /// The window alive (start, bytes) that holds it.
    Take((u64, u64)),
    /// A new window (start, bytes), and the windows alive it holds whole
    /// (let go if nothing holds them).
    Make { span: (u64, u64), over: Vec<(u64, u64)> },
}

/// The title memory [`plan`] looks at for an ask named `name` of
/// `[address, end)`: the 4 MiB cells the name lies in (a union stays in
/// them), and the ask.
fn plan_region(name: (u64, u64), address: u64, end: u64) -> (u64, u64) {
    let (cell, cells) = window_of(name.0, name.0 + name.1, WINDOW);
    (cell.min(address), (cell + cells).max(end))
}

/// The window an ask of `[address, end)` named `name` takes or makes, of
/// the windows alive `windows` (start, bytes; those that may overlap
/// [`plan_region`]).
/// 1. A window that holds the ask whole is taken, the longest (of two as
///    long, the lower). An ask without a length (`unsized_ask`: a root view,
///    which reads from its address to its window's end) takes only one that
///    ends where its name ends, so that it reads no further than before.
/// 2. Else, with `unite`, a new window that is the union of the name and
///    the windows it crosses (and those they cross), of those that lie in
///    the name's 4 MiB cells (one that does not is left as it is), begun and
///    ended on [`TAIL_STEP`]; the windows it holds whole go with it.
/// 3. Else, or if it crosses none, the window of the name.
fn plan(windows: &[(u64, u64)], name: (u64, u64), address: u64, end: u64, unsized_ask: bool, unite: bool) -> Plan {
    let name_end = name.0 + name.1;
    let held = windows
        .iter()
        .copied()
        .filter(|&(start, bytes)| {
            start <= address && if unsized_ask { start + bytes == name_end } else { start + bytes >= end }
        })
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)));
    if let Some(span) = held {
        return Plan::Take(span);
    }
    let alone = Plan::Make { span: name, over: Vec::new() };
    if !unite {
        return alone;
    }
    let (cell, cells) = window_of(name.0, name_end, WINDOW);
    let cell_end = cell + cells;
    let (mut low, mut high) = (name.0, name_end);
    let mut crossed = false;
    loop {
        let mut grew = false;
        for &(start, bytes) in windows.iter().filter(|&&(start, bytes)| start >= cell && start + bytes <= cell_end) {
            if start < high && start + bytes > low {
                crossed = true;
                if start < low || start + bytes > high {
                    low = low.min(start);
                    high = high.max(start + bytes);
                    grew = true;
                }
            }
        }
        if !grew {
            break;
        }
    }
    if !crossed {
        return alone;
    }
    let low = (low & !(TAIL_STEP - 1)).max(cell);
    let high = high.next_multiple_of(TAIL_STEP).min(cell_end);
    let over = windows.iter().copied().filter(|&(start, bytes)| start >= low && start + bytes <= high).collect();
    Plan::Make { span: (low, high - low), over }
}


/// Copies of single buffer views' own bytes ([`exact`]), by (start,
/// bytes), each with the asking that last took it; and the askings so far.
#[allow(clippy::type_complexity)]
static EXACT: Mutex<(u64, BTreeMap<(u64, u64), (Arc<Shadow>, u64)>)> = Mutex::new((0, BTreeMap::new()));

/// Since the last frame line: askings for such copies, and copies made.
static EXACT_STATS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A copy of the title memory `[address, address + len)` that starts at
/// `address` itself: for a buffer view whose bytes do not start on an
/// element of the copy its buffer has (`descriptor/host.rs` `view_home`).
/// A host view counts its first element from its buffer's start; a console
/// view starts at any address, and the title places views at ring
/// positions inside its big GPU heap. Such a view was refused and its slot
/// read zeros ("buffer view not on an element of its host copy", in every
/// run; upstream VIctory 86a5ed6 found its meshlet culling constants and
/// colour-bake parameter blocks among them and gives each a copy of its
/// own bytes, as here).
///
/// The copy is brought up to date and written back like any other (a list
/// refreshes the copy its view's slot shows, `buffer_copy`). Kept by
/// (start, bytes) for as long as a list or a slot holds it; of the others,
/// those not asked for lately go once there are many (ring positions
/// change every frame).
pub(crate) fn exact(address: u64, len: u64) -> Option<Arc<Shadow>> {
    /// Copies kept before the idle ones are looked for, and the askings an
    /// idle one stays for.
    const MANY: usize = 256;
    const LATELY: u64 = 512;
    /// The largest, and no view the title made on purpose: off its dwords.
    const MOST: u64 = 64 << 20;
    if len == 0 || len > MOST || !address.is_multiple_of(4) {
        return None;
    }
    EXACT_STATS[0].fetch_add(1, Ordering::Relaxed);
    let mut guard = EXACT.lock().unwrap_or_else(|e| e.into_inner());
    let (tick, map) = &mut *guard;
    *tick += 1;
    let now = *tick;
    if let Some((shadow, used)) = map.get_mut(&(address, len)) {
        *used = now;
        shadow.used.store(crate::host::moment(), Ordering::Relaxed);
        return Some(shadow.clone());
    }
    if map.len() >= MANY {
        // Held by the map alone (no list), its buffer by the copy alone (no
        // slot shows it), and not asked for lately.
        map.retain(|_, (shadow, used)| {
            Arc::strong_count(shadow) > 1 || crate::host::references(&shadow.buffer) > 1 || *used + LATELY > now
        });
    }
    let (buffer, data) = host()?.shared_buffer(len.next_multiple_of(256))?;
    crate::host::name(&buffer, || format!("title view {address:#x}+{len:#x}"));
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    let shadow = Arc::new(Shadow::new(buffer, data, gpu, address, len));
    map.insert((address, len), (shadow.clone(), now));
    EXACT_STATS[1].fetch_add(1, Ordering::Relaxed);
    OWN_MADE.fetch_add(1, Ordering::Relaxed);
    Some(shadow)
}

/// Copies of single views' bytes made since the start.
pub(crate) static OWN_MADE: AtomicU64 = AtomicU64::new(0);

/// With the frame line: the buffer views that got a copy of their own
/// bytes ([`exact`]), per frame over `frames`, and the copies kept now.
/// Nothing while there are none.
pub(crate) fn exact_line(frames: f64) {
    let [asked, made] = [0, 1].map(|i| EXACT_STATS[i].swap(0, Ordering::Relaxed));
    if asked == 0 {
        return;
    }
    let kept = EXACT.lock().unwrap_or_else(|e| e.into_inner()).1.len();
    tracing::info!(
        "buffer views off their copy's elements (they were refused and read zeros; VICTORY_VIEW_BYTES=0 refuses them again): \
         {:.1} asked for per frame, {:.1} copies of their own bytes made per frame, {kept} kept",
        asked as f64 / frames,
        made as f64 / frames
    );
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, write_combined_freed};

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        let _watch = crate::test_serial::watch();
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(
            !is_write_combined(base as u64 + 0xff_f000, 0x2000),
            "past its end"
        );
        assert!(
            !is_write_combined(base as u64 - 0x1000, 0x2000),
            "before its start"
        );
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(
            !is_write_combined(base as u64, 0x1000),
            "part of it decommitted"
        );
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(
            !is_write_combined(other as u64, 0x1000),
            "the allocation released"
        );
    }
}

#[cfg(test)]
mod window_tests {
    use super::{
        Plan, TAIL_STEP, WINDOW, cover, default_card_limits_mb, grid, holder, holds_elsewhere,
        longest_tail, plan, resolve_card_limits, tail_of, window_of,
    };

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure): the old baseline. <= 12 GiB: 18% of
        // the budget, 512 to 2048 MiB.
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(2 * GIB)), (16, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (16, 1474));
        assert_eq!(default_card_limits_mb(Some(11229 * MIB)), (16, 2021));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (16, 2048));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (4, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (4, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= 1 MiB, and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (MIB, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    #[test]
    fn window_room_follows_the_budget() {
        const GIB: u64 = 1 << 30;
        assert_eq!(super::default_window_card_mb(None, None), 0);
        assert_eq!(super::default_window_card_mb(Some(6 * GIB), None), 0);
        assert_eq!(super::default_window_card_mb(Some(8 * GIB), None), 737);
        assert_eq!(super::default_window_card_mb(Some(11229 << 20), None), 1010);
        assert_eq!(super::default_window_card_mb(Some(24 * GIB), None), 1024);
        // An 8 GB card with the desktop's share kept: its size decides.
        assert_eq!(super::default_window_card_mb(Some(7110 << 20), Some(8 * GIB)), 639);
        assert_eq!(super::default_window_card_mb(Some(5 * GIB), Some(6 * GIB)), 0);
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// A tail runs from the ask's page to the end of its 4 MiB cell, and an
    /// ask takes the longest tail there is that holds it.
    #[test]
    fn tails_run_to_the_cells_end_and_the_longest_is_taken() {
        let cell = 0xd_1200_0000u64;
        let ask = cell + 0x12_3456;
        assert_eq!(tail_of(ask, ask + 1), (cell + 0x10_0000, WINDOW - 0x10_0000));
        // The cell's first page: the whole cell, the window there always was.
        assert_eq!(tail_of(cell + 0xffff, cell + 0x1_0000), (cell, WINDOW));
        let end = cell + WINDOW;
        let tail = |from: u64| (cell + from, WINDOW - from);
        // Nothing there, or only tails that begin above the ask.
        assert_eq!(longest_tail([].into_iter(), ask, ask + 1), None);
        assert_eq!(longest_tail([tail(0x20_0000)].into_iter(), ask, ask + 1), None);
        // The longest of those that hold the ask; windows that do not reach
        // the cell's end (cut on a finer grid for asks with a length) and
        // windows of other cells are not tails.
        let there = [
            (cell - WINDOW, WINDOW),
            (cell, 0x4_0000),
            tail(0x8_0000),
            tail(0x10_0000),
            (cell + 0x10_0000, 0x4_0000),
            tail(0x20_0000),
        ];
        assert_eq!(longest_tail(there.into_iter(), ask, ask + 1), Some(tail(0x8_0000)));
        let (start, bytes) = tail(0x8_0000);
        assert!(start <= ask && start + bytes == end);
        // The whole cell's window is the longest tail of all.
        let with_whole = [(cell, WINDOW), tail(0x8_0000)];
        assert_eq!(longest_tail(with_whole.into_iter(), ask, ask + 1), Some((cell, WINDOW)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }

    /// With unified windows an ask takes a window alive that holds it whole
    /// (the longest); one without a length only one that ends where its name
    /// ends.
    #[test]
    fn a_held_ask_takes_the_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x4_0000, cell + 0x4_8000);
        let name = window_of(ask, end, 64 << 10);
        let there = [(cell, 0x10_0000), (cell + 0x4_0000, 0x2_0000), (cell + 0x8_0000, 0x10_0000)];
        for unite in [false, true] {
            assert_eq!(plan(&there, name, ask, end, false, unite), Plan::Take((cell, 0x10_0000)));
        }
        // Without a length: the name is the cell, or its tail.
        let name = (cell, WINDOW);
        let tail = (cell + 0x20_0000, WINDOW - 0x20_0000);
        let there = [(cell, 0x10_0000), tail];
        assert_eq!(plan(&there, name, cell + 0x30_0000, cell + 0x30_0001, true, false), Plan::Take(tail));
        // (Not the one that ends below the cell's end, though it holds the address.)
        assert_eq!(
            plan(&[(cell, 0x10_0000)], name, cell + 0x4_0000, cell + 0x4_0001, true, false),
            Plan::Make { span: name, over: vec![] }
        );
        assert_eq!(
            plan(&[(cell, 0x10_0000)], name, cell + 0x4_0000, cell + 0x4_0001, true, true),
            Plan::Make { span: name, over: vec![(cell, 0x10_0000)] }
        );
    }

    /// An ask that crosses windows makes their union on the 256 KiB step,
    /// which takes with it the windows it holds whole; without `unite` the
    /// ask's own window.
    #[test]
    fn a_crossing_ask_makes_the_union_on_the_step() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x2_8000, cell + 0x4_8000);
        let name = window_of(ask, end, 64 << 10);
        assert_eq!(name, (cell + 0x2_0000, 0x3_0000));
        let crossed = (cell + 0x1_0000, 0x2_0000);
        let inside = (cell + 0x6_0000, 0x1_0000);
        let past = (cell + 0x9_0000, 0x1_0000);
        let there = [crossed, inside, past];
        assert_eq!(plan(&there, name, ask, end, false, false), Plan::Make { span: name, over: vec![] });
        let made = plan(&there, name, ask, end, false, true);
        assert_eq!(made, Plan::Make { span: (cell, 0x8_0000), over: vec![crossed, inside] });
        let Plan::Make { span, .. } = made else { unreachable!() };
        assert!(span.0.is_multiple_of(TAIL_STEP) && span.1.is_multiple_of(TAIL_STEP));
        // Windows crossed through another one join too.
        let chain = [(cell + 0x1_0000, 0x2_0000), (cell + 0x2_0000, 0x6_0000)];
        assert_eq!(
            plan(&chain, (cell, 0x2_0000), cell, cell + 0x1_8000, false, true),
            Plan::Make { span: (cell, 0x8_0000), over: chain.to_vec() }
        );
    }

    /// Windows apart from the ask, or that reach past its 4 MiB cells, are
    /// left as they are, and a union never leaves the cells.
    #[test]
    fn unrelated_windows_and_the_cell_cap() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x2_0000, cell + 0x3_0000);
        let name = window_of(ask, end, 64 << 10);
        let apart = [(cell + 0x10_0000, 0x1_0000), (cell + WINDOW, WINDOW)];
        assert_eq!(plan(&apart, name, ask, end, false, true), Plan::Make { span: name, over: vec![] });
        // Crosses a window that begins in the cell below: not joined.
        let below = [(cell - 0x1_0000, 0x3_8000)];
        assert_eq!(plan(&below, name, ask, end, false, true), Plan::Make { span: name, over: vec![] });
        // Near the cell's end the step stops at the line.
        let top = WINDOW - 0x1_0000;
        let there = [(cell + top - 0x1_0000, 0x1_8000)];
        let made = plan(&there, (cell + top, 0x1_0000), cell + top, cell + WINDOW, false, true);
        assert_eq!(made, Plan::Make { span: (cell + WINDOW - TAIL_STEP, TAIL_STEP), over: there.to_vec() });
        // An ask over two cells may join what lies in both.
        let two = [(cell + WINDOW - 0x1_0000, 0x2_0000)];
        let name = (cell + WINDOW - 0x2_0000, 0x4_0000);
        assert_eq!(
            plan(&two, name, name.0, name.0 + name.1, false, true),
            Plan::Make { span: (cell + WINDOW - TAIL_STEP, 2 * TAIL_STEP), over: two.to_vec() }
        );
    }

    /// The sweep lets a window go for another that holds it whole; one that
    /// ends at its cell's end only for one that ends there too.
    #[test]
    fn a_window_is_held_elsewhere_only_whole() {
        let cell = 0xd_1200_0000u64;
        let small = (cell + 0x4_0000, 0x1_0000);
        assert!(!holds_elsewhere([small].into_iter(), small));
        assert!(holds_elsewhere([(cell, 0x10_0000), small].into_iter(), small));
        assert!(!holds_elsewhere([(cell + 0x4_8000, 0x10_0000), small].into_iter(), small));
        let tail = (cell + 0x20_0000, WINDOW - 0x20_0000);
        assert!(holds_elsewhere([(cell, WINDOW), tail].into_iter(), tail));
        assert!(!holds_elsewhere([(cell, 2 * WINDOW), tail].into_iter(), tail));
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let mut all: Vec<(u64, u64, u64)> = buffers()
        .values()
        .filter_map(|e| e.shadow.as_deref().map(|s| (s.gpu, s.start, s.len)))
        .collect();
    all.extend(
        LOOSE
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .map(|s| (s.gpu, s.start, s.len)),
    );
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod merge_gap_tests {
    use super::joined_over;

    #[test]
    fn runs_over_small_gaps_are_joined() {
        let runs = vec![(0, 2), (4, 1), (20, 3)];
        assert_eq!(joined_over(runs.clone(), 0), runs);
        assert_eq!(joined_over(runs.clone(), 2), [(0, 5), (20, 3)]);
        assert_eq!(joined_over(runs, 64), [(0, 23)]);
    }
}

#[cfg(test)]
mod memory_cap_tests {
    use super::*;
    #[test]
    fn memory_cap_decommit_retains_reservation_until_drop() {
        use windows_sys::Win32::System::Memory::*;
        let owner = Arc::new(Plain::new(8193).expect("plain allocation"));
        let weak = Arc::downgrade(&owner);
        let plain = Arc::try_unwrap(owner).ok().expect("exclusive owner despite weak registry");
        assert!(weak.upgrade().is_none());
        let at = plain.0;
        // SAFETY: owned live allocation of at least 8193 bytes.
        unsafe { std::ptr::write_bytes(at, 7, 8193); }
        assert!(plain.decommit());
        assert!(plain.decommit(), "idempotent, no double accounting");
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: querying an address; no read of decommitted storage.
        assert_ne!(unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) }, 0);
        assert_eq!(info.State, MEM_RESERVE);
        assert!(!plain.committed());
        drop(plain);
        assert_ne!(unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) }, 0);
        assert_ne!(info.AllocationBase, at.cast(), "reservation released");
    }

    /// A snapshot buffer idle through the passes goes; one taken in
    /// between starts again.
    #[test]
    fn idle_snapshot_buffers_decay() {
        let mut pool: Vec<Vec<u8>> = vec![Vec::with_capacity(100), Vec::with_capacity(200)];
        let (a, b) = (pool[0].as_ptr() as usize, pool[1].as_ptr() as usize);
        let mut marked = Vec::new();
        assert!(super::idle_out(&mut pool, &mut marked, 2).is_empty(), "one pass is not enough");
        // `b` was taken and given back: no longer marked.
        marked.retain(|m| m.0 != b);
        let gone = super::idle_out(&mut pool, &mut marked, 2);
        assert_eq!(gone.iter().map(|v| v.as_ptr() as usize).collect::<Vec<_>>(), vec![a]);
        assert_eq!(pool.len(), 1);
        assert_eq!(marked, vec![(b, 1)]);
        assert_eq!(super::idle_out(&mut pool, &mut marked, 2).len(), 1);
        assert!(pool.is_empty() && marked.is_empty());
    }

    #[test]
    fn memory_cap_preserves_only_fitting_unused_buffers() {
        let mut pool = vec![Vec::<u8>::with_capacity(256), Vec::with_capacity(64), Vec::with_capacity(32)];
        let gone = cap_snapshots(&mut pool, 96);
        assert_eq!(gone.iter().map(Vec::capacity).sum::<usize>(), 256);
        assert_eq!(pool.iter().map(Vec::capacity).sum::<usize>(), 96);
        assert_eq!(cap_snapshots(&mut pool, 0).len(), 2);
        assert!(pool.is_empty());
        assert!(cap_snapshots(&mut pool, usize::MAX).is_empty());
    }
}

/// [`gpu_mem_rank`]'s line, every fourth sweep: `ranks` is (rank, binds since the last
/// sweep, span, on the card) per window.
fn rank_line(ranks: &mut [(u64, u64, (u64, u64), bool)]) {
    let mut line = RANK_LINE.lock().unwrap_or_else(|e| e.into_inner());
    line.1 += 1;
    let now = crate::host::moment();
    if line.1 < 4 {
        return;
    }
    let frames = ((now >> 32).saturating_sub(line.0 >> 32)).max(1) as f64 / f64::from(line.1);
    *line = (now, 0);
    drop(line);
    // (binds and bytes bound in the last sweep, on the card and in the PC's memory)
    let mut sums = [[0u64; 2]; 2];
    for &(_, asks, (_, len), card) in ranks.iter() {
        let at = usize::from(!card);
        sums[at][0] += asks;
        sums[at][1] += asks * len;
    }
    ranks.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    let top: Vec<String> = ranks
        .iter()
        .filter(|r| !r.3)
        .take(6)
        .map(|&(rank, asks, (start, len), _)| format!("{start:#x}+{}KB rank {rank} binds/frame {:.1}", len >> 10, asks as f64 / frames))
        .collect();
    let per = |x: u64| x as f64 / frames;
    tracing::info!(
        "gpu mem: windows by rank: binds/frame on the card {:.0} ({:.0} MB bound), in the PC's memory {:.0} ({:.0} MB bound); \
         windows on the card {}, in the PC's memory {}; most ranked in the PC's memory: {}",
        per(sums[0][0]),
        per(sums[0][1]) / 1048576.0,
        per(sums[1][0]),
        per(sums[1][1]) / 1048576.0,
        ranks.iter().filter(|r| r.3).count(),
        ranks.iter().filter(|r| !r.3).count(),
        top.join(", ")
    );
}
