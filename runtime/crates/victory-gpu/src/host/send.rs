//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at.is_multiple_of(4) && len.is_multiple_of(4)
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

const RUNS: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint table; uint count; };
ByteAddressBuffer memory : register(t0);
RWByteAddressBuffer card : register(u0);
// One group a piece of a run: where it goes in the card's copy, where its
// bytes are in the submission's memory, how many words (256 at most).
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 g : SV_GroupID, uint t : SV_GroupIndex) {
    if (g.x >= count) return;
    uint3 e = memory.Load3(table + g.x * 16u);
    for (uint i = t; i < e.z; i += 64u) {
        card.Store(e.x + i * 4u, memory.Load(e.y + i * 4u));
    }
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// [`RUNS`], with [`runs_limit`].
    runs: Option<ID3D12PipelineState>,
}

/// Runs of the sends up to this many bytes (`VICTORY_SEND_RUNS=<bytes>`; 0,
/// off, unless set; read once), of whole words, are stored by one dispatch a
/// copy ([`RUNS`]) in pieces of 256 words, not each by a copy command of its
/// own: some 1,700 copy commands a frame, 5.1 ms of the card for ~16 MB
/// (capture of run 837), each crossing the bus on its own.
fn runs_limit() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("VICTORY_SEND_RUNS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Whether a run of `len` bytes at offset `at` goes by the runs' dispatch.
fn scattered(at: usize, len: usize) -> bool {
    let most = runs_limit();
    most > 0 && len <= most && at.is_multiple_of(4) && len.is_multiple_of(4)
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            let runs = if runs_limit() > 0 {
                compile(RUNS, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok().and_then(|code| {
                    let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
                    let pso: ID3D12PipelineState = host
                        .device
                        .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                            pRootSignature: std::mem::transmute_copy(&root),
                            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                            ..Default::default()
                        })
                        .ok()?;
                    name(&pso, || "victory: runs sent to the card".into());
                    Some(pso)
                })
            } else {
                None
            };
            Some(Pass { root, pso, runs })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// Whether the upload buffers a submission's sends came from are given back
/// while the PC is short of memory, instead of kept for the next
/// submission (`VICTORY_SEND_GIVE_BACK=1`; off by default).
///
/// Up to 768 MB of them were kept (upload memory is the PC's, pinned for the
/// card) however little the PC had free. With the switch, while
/// `residency::pressured` says host memory is short, at most
/// [`PRESSURED_KEPT`] is kept, and the surplus is let go when a submission
/// gives its memory back; it is made again, by doubles, when a submission
/// needs more.
///
/// It assumes the memory is not read by a submission still in the air when it
/// is given back (the caller gives it back after the submission has run). What
/// can go wrong: under pressure a submission that sends more than the kept
/// memory makes a new buffer, whose creation takes the submitting thread
/// about as long as an allocation of any size (some 0.3 ms); the frame then
/// is slower, not different.
fn give_back_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_GIVE_BACK").is_some_and(|v| v == "1"))
}

/// What is kept while the PC is short of memory with [`give_back_on`].
const PRESSURED_KEPT: u64 = 128 << 20;

/// At most this much is kept (of the card's memory, with [`on_card`]).
fn kept() -> u64 {
    if give_back_on() && crate::residency::pressured() {
        PRESSURED_KEPT
    } else if on_card() {
        256 << 20
    } else {
        768 << 20
    }
}

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    let limit = kept();
    while spare.iter().map(|m| m.size).sum::<u64>() > limit {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
    /// With [`runs_limit`]: where the table of its scattered runs' pieces is
    /// in the memory, and how many pieces.
    pieces: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// The bytes of the first `used` of `memory`, copied into card memory by
    /// the copy queue; the list reads them from there.
    stage: Option<super::queues::Staged>,
    used: u64,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Send the submission's ranges to its staging memory on the kept threads
/// however few bytes they are (`VICTORY_SEND_WIDE=1`; off: only above 4 MiB).
///
/// A frame sends 48.6 MB in 5,411 ranges: many submissions stay under the
/// threshold and copy on the submitting thread while other threads are free.
/// This assumes the ranges are pieces of one mapping written once each, so
/// two threads never write one byte. Were two ranges to name the same byte,
/// the staging memory could hold a mix of the two and the card would read a
/// value neither submission prepared. The switch is read once, and off
/// unless its variable is exactly `1`.
#[inline(never)]
fn send_wide() -> bool {
    crate::asked_for!("VICTORY_SEND_WIDE")
}

/// `VICTORY_ECHO_CENSUS=1` (off when unset; a diagnostic, changes nothing it sends): of
/// the bytes sent up to copies in the card's memory, those in 4 KiB pages that shaders'
/// writes were landed into in this frame or the one before ([`crate::watch::landed_lately`]):
/// bytes that came down from the card and go up again, into the copy that wrote them
/// (an echo) or into another copy over the same title memory. Every ~10 s, per second.
fn echo_census(dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static SENT: AtomicU64 = AtomicU64::new(0);
    static LANDED: AtomicU64 = AtomicU64::new(0);
    static RANGES: AtomicU64 = AtomicU64::new(0);
    static LANDED_RANGES: AtomicU64 = AtomicU64::new(0);
    static LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
    if !*ON.get_or_init(|| crate::asked_for!("VICTORY_ECHO_CENSUS")) {
        return;
    }
    for (shadow, ranges) in dirty {
        let base = shadow.span().0 as usize;
        for &(a, b) in ranges {
            let (from, to) = (base + a, base + b);
            SENT.fetch_add((to - from) as u64, Relaxed);
            RANGES.fetch_add(1, Relaxed);
            let mut landed = 0u64;
            let mut page = from / 4096 * 4096;
            while page < to {
                let (lo, hi) = (page.max(from), (page + 4096).min(to));
                if crate::watch::landed_lately(lo, hi - lo, 1) {
                    landed += (hi - lo) as u64;
                }
                page += 4096;
            }
            if landed > 0 {
                LANDED.fetch_add(landed, Relaxed);
                LANDED_RANGES.fetch_add(1, Relaxed);
            }
        }
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let now = std::time::Instant::now();
    let Some(t) = *last else {
        *last = Some(now);
        return;
    };
    let secs = now.duration_since(t).as_secs_f64();
    if secs < 10.0 {
        return;
    }
    *last = Some(now);
    let (sent, landed) = (SENT.swap(0, Relaxed), LANDED.swap(0, Relaxed));
    let (ranges, landed_ranges) = (RANGES.swap(0, Relaxed), LANDED_RANGES.swap(0, Relaxed));
    tracing::info!(
        "sends to copies in the card's memory, per second (VICTORY_ECHO_CENSUS=1): {:.2} MB in {:.0} ranges, of them \
         {:.2} MB in {:.0} ranges on pages shaders' writes were landed into this frame or the one before",
        sent as f64 / secs / 1e6,
        ranges as f64 / secs,
        landed as f64 / secs / 1e6,
        landed_ranges as f64 / secs,
    );
}

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    // Per copy: its scattered runs (offset in the copy, in the memory, bytes).
    let mut scattered_runs: Vec<Vec<(usize, u64, usize)>> = Vec::with_capacity(dirty.len());
    for (_, ranges) in dirty {
        let mut runs = Vec::new();
        let mut spread = Vec::new();
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            if scattered(a, b - a) {
                spread.push((a, at, b - a));
            } else {
                runs.push((a, at, b - a));
            }
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        let pairs = (at, words as u32);
        at += (words as u64 * 8).next_multiple_of(16);
        let n: usize = spread.iter().map(|&(_, _, len)| (len / 4).div_ceil(256)).sum();
        let pieces = (at, n as u32);
        at += n as u64 * 16;
        copies.push(Copy { runs, pairs, pieces });
        scattered_runs.push(spread);
    }
    if at == 0 {
        return None;
    }
    echo_census(dirty);
    let memory = memory(host, at)?;
    let mut moves: Vec<(usize, usize, usize)> = Vec::new();
    // Of copies with no CPU side (`VICTORY_WINDOW_NO_CPU`, `VICTORY_BUFFER_NO_CPU`):
    // the runs are read from title memory itself.
    let mut title_moves: Vec<(usize, usize, usize)> = Vec::new();
    let mut work: Vec<(usize, &[(usize, usize)], usize, bool)> = Vec::new();
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let title = shadow.cpu_less();
        let from = if title { shadow.span().0 as usize } else { shadow.card_data() as usize };
        let moves = if title { &mut title_moves } else { &mut moves };
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to, title));
                to += words * 8;
            }
        }
    }
    for (((shadow, _), copy), spread) in dirty.iter().zip(&copies).zip(&scattered_runs) {
        if spread.is_empty() {
            continue;
        }
        let title = shadow.cpu_less();
        let from = if title { shadow.span().0 as usize } else { shadow.card_data() as usize };
        let moves = if title { &mut title_moves } else { &mut moves };
        moves.extend(spread.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        let mut entry = (memory.data + copy.pieces.0 as usize) as *mut [u32; 4];
        for &(a, to, n) in spread {
            let words = n / 4;
            let mut done = 0;
            while done < words {
                let k = (words - done).min(256);
                // SAFETY: inside the memory, which has room for every piece's entry.
                unsafe {
                    entry.write([(a + done * 4) as u32, (to as usize + done * 4) as u32, k as u32, 0]);
                    entry = entry.add(1);
                }
                done += k;
            }
        }
    }
    let one = |i: usize| {
        // A held piece met here is fetched without asking for the queue's
        // order, which this send holds ([`crate::host::TakeHoldsOrder`]).
        let _in_take = crate::host::InTake::enter();
        let (from, ranges, to, title) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            let mut bytes = [0u8; SHORT];
            if title {
                // (A page that is not there reads as zeros.)
                crate::host::copy_mapped(bytes.as_mut_ptr(), (from + a) as *const u8, b - a, false);
            }
            for offset in (a..b).step_by(4) {
                if title {
                    let k = offset - a;
                    let word = u32::from_le_bytes([bytes[k], bytes[k + 1], bytes[k + 2], bytes[k + 3]]);
                    // SAFETY: as below.
                    unsafe {
                        to.write([offset as u32, word]);
                        to = to.add(1);
                    }
                    continue;
                }
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    STATS[0].fetch_add(moves.iter().chain(&title_moves).map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add((moves.len() + title_moves.len()) as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    if !title_moves.is_empty() {
        crate::shadow::copy_title_runs(title_moves);
    }
    if send_wide() {
        crate::shadow::copy_wide_runs(moves);
    } else {
        crate::shadow::copy_all(moves);
    }
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies, stage: None, used: at })
}

impl Own {
    /// Has the copy queue fill a staging segment; the value of its fence the
    /// draw queue has to wait for before the list that
    /// records the sends runs (`None`: they are read from the upload memory).
    pub(super) fn stage(&mut self, host: &Host) -> Option<u64> {
        let staged = if super::queues::send_overlap_on() {
            host.stage_send_overlap(&self.memory.buffer, self.used)
        } else {
            host.stage_upload(&self.memory.buffer, self.used)
        }?;
        let value = staged.value;
        self.stage = Some(staged);
        Some(value)
    }

    /// How the send segment is kept alive until its last reader is done.
    pub(super) fn staged_use(&self) -> Option<super::queues::StagedUse> {
        self.stage.as_ref().map(|s| s.usage)
    }

    /// Whether this submission uses the fixed-budget overlap ring.
    pub(super) fn staged_overlap(&self) -> bool {
        self.stage.as_ref().is_some_and(|s| matches!(s.usage, super::queues::StagedUse::Overlap(_)))
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let (mut first, mut last) = (Vec::new(), Vec::new());
        // Staging is read by copies and by the pairs' pass: moved from the
        // common state it was left in, and back (the copy queue writes it).
        let source = self.stage.as_ref().map_or(&self.memory.buffer, |s| &s.buffer);
        if let Some(stage) = &self.stage {
            let reads = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | read.0);
            // SAFETY: the caller's; a live buffer.
            unsafe {
                crate::barriers::site!(BarSend);
                list.ResourceBarrier(&[transition(&stage.buffer, D3D12_RESOURCE_STATE_COMMON, reads)]);
            }
        }
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, source, from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 || copy.pieces.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            // The last barrier makes the card side readable to the hash
            // pass. It stays even when that pass is skipped: a later one may
            // hash the whole side, and the state left here is what it reads.
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0 || copy.pieces.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                crate::barriers::site!(BarSend);
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        crate::work::add(crate::work::C::LayerOther, 1);
                        done += n;
                    }
                }
            }
            if let Some(pass) = pass(host)
                && let Some(runs) = &pass.runs
                && self.copies.iter().any(|c| c.pieces.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(runs);
                list.SetComputeRootShaderResourceView(1, source.GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pieces.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    let (table, pieces) = copy.pieces;
                    let mut done = 0;
                    while done < pieces {
                        let n = (pieces - done).min(D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION);
                        let constants = [table as u32 + done * 16, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n, 1, 1);
                        crate::work::add(crate::work::C::LayerOther, 1);
                        done += n;
                    }
                }
            }
            if let Some(stage) = &self.stage {
                let reads = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_COPY_SOURCE.0 | read.0);
                last.push(transition(&stage.buffer, reads, D3D12_RESOURCE_STATE_COMMON));
            }
            if !last.is_empty() {
                crate::barriers::site!(BarSend);
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}
