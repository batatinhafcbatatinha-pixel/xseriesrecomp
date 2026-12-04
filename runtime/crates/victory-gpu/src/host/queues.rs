//! Independent copy and compute queues on the host (`VICTORY_QUEUES=1`;
//! off by default, then nothing here runs and every list is a direct list
//! on the one queue, as before).
//!
//! What the switch changes:
//!
//! - **Uploads of copies in the card's memory go through a ring of two
//!   staging buffers in the card's memory** ([`Ring`]). A submission's bytes
//!   for those copies are taken out of the CPU sides into upload memory
//!   (`send::take`), and the card then read them over the bus inside the
//!   list that writes the copies' card sides, on the queue the submission
//!   before it still runs on. Now a COPY queue copies the bytes into the
//!   ring's slot while that submission runs, and the list on the draw queue
//!   copies from the slot (card to card) once the copy queue's fence says
//!   the slot is filled: the draw queue waits only for the copy queue's
//!   fence of its own submission. A slot is written again only after the
//!   draw queue has finished the submission that last read it (the copy
//!   queue waits for the host fence for that, [`Ring::pick`]). The copies'
//!   own card sides are written by the draw queue alone, in the order of the
//!   submissions: what the views, the root addresses and the compare name
//!   does not move, which is why the ring is of staging slots and not of the
//!   views' buffers (every descriptor the title wrote would have to be made
//!   again for a buffer that changes under it).
//! - **`VICTORY_SEND_OVERLAP=1`** uses a separate fixed-budget heap (64 MiB
//!   by default, configurable up to 256 MiB with `VICTORY_SEND_OVERLAP_MB`).
//!   The byte allocator reuses ranges only after their host fence completes;
//!   each placed segment has its own resource state so a copy can fill one
//!   while the draw queue reads another. A pool of three copy lists is reused
//!   only after each copy fence completes. Exhausted space or lists fall back
//!   to reading the existing `send::Memory` directly; neither fallback waits
//!   for a fence on the CPU. This switch is independent of `VICTORY_QUEUES`.
//! - **The title's compute queues run on a host compute queue.** A list the
//!   title makes for a compute queue is a COMPUTE list ([`crate::host::HostList`]
//!   keeps its [`Engine`]); the work the layer records beside the title's
//!   commands that a compute list cannot hold is kept out of it: texture
//!   reads are made in the non-pixel read state alone, and the passes that
//!   draw (a depth plane's twin) go into a direct list that runs after it
//!   (`HostList::tail`). The state moves of a list's textures (its prelude),
//!   the sends and the compare of copies in the card's memory are direct
//!   lists of ours ahead of and behind the compute lists: a submission is a
//!   chain of segments, one queue each ([`Host::chain`]), ordered by fences
//!   of the engines, and the host fence the rest of the layer waits on is
//!   signalled behind the chain by a queue of its own, in the order of the
//!   submissions ([`Host::signal_main`]).
//! - **The order between the queues** is what [`super::two_queues::Plan`]
//!   keeps (textures, copies in the card's memory, steps, memory values,
//!   tiles, ours), made real: its values are mapped to the engines' fences
//!   ([`ValueMap`]). The title's own fences are mapped too ([`TitleFences`]):
//!   what a title queue signals is the placement of its last submission, and
//!   a queue that waits for it waits on the host queues for that placement
//!   as well (the line still holds the waiting submission back until the
//!   signal's landing, so the wait on the card is met when it is made; it is
//!   what keeps the order when that gate is lifted).
//!
//! Counters (the frame line, [`line`]): bytes and lists of the copy queue,
//! submissions and lists of the compute queue, waits between queues by kind.

use super::*;
use super::two_queues::Engine;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `VICTORY_QUEUES=1`.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("VICTORY_QUEUES").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("host copy and compute queues (VICTORY_QUEUES=1): staged uploads on a copy queue, the title's compute lists on a compute queue");
        }
        on
    })
}

/// `VICTORY_SEND_OVERLAP=1`.
pub(super) fn send_overlap_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SEND_OVERLAP").is_ok_and(|v| v.trim() == "1"))
}

/// Slots of the staging ring.
pub(crate) const SLOTS: usize = 2;

/// Which staging slot the next upload goes to.
#[derive(Default, Debug)]
pub(crate) struct Ring {
    /// The host fence value of the last submission that reads each slot
    /// (0: none).
    used: [u64; SLOTS],
    next: usize,
}

impl Ring {
    /// The slot the next upload is written to, and the host fence value the
    /// copy queue has to wait for before writing it (`None`: the submission
    /// that read it last has finished, `done` being the fence's completed
    /// value). A slot that is free now is taken in turn; when both are in
    /// use, the one read the longest ago.
    pub(crate) fn pick(&mut self, done: u64) -> (usize, Option<u64>) {
        let order = [self.next, (self.next + 1) % SLOTS];
        let slot = order
            .into_iter()
            .find(|&s| self.used[s] <= done)
            .unwrap_or_else(|| if self.used[order[0]] <= self.used[order[1]] { order[0] } else { order[1] });
        self.next = (slot + 1) % SLOTS;
        let wait = (self.used[slot] > done).then_some(self.used[slot]);
        (slot, wait)
    }

    /// The submission that has the host fence value `value` reads `slot`.
    pub(crate) fn used(&mut self, slot: usize, value: u64) {
        self.used[slot] = self.used[slot].max(value);
    }
}

/// A byte range held until its host-fence value has completed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Allocation {
    start: u64,
    len: u64,
    fence: u64,
}

/// Nonblocking allocator for the fixed send heap.
#[derive(Debug)]
struct ByteRing {
    capacity: u64,
    alignment: u64,
    head: u64,
    live: Vec<Allocation>,
}

impl ByteRing {
    fn new(capacity: u64, alignment: u64) -> Self {
        Self { capacity, alignment, head: 0, live: Vec::new() }
    }

    fn aligned(&self, n: u64) -> Option<u64> {
        n.checked_add(self.alignment - 1).map(|n| n / self.alignment * self.alignment)
    }

    fn reap(&mut self, completed: u64) {
        self.live.retain(|a| a.fence > completed);
        if self.live.is_empty() {
            self.head = 0;
        }
    }

    fn gap(alignment: u64, from: u64, to: u64, len: u64, live: &mut Vec<Allocation>) -> Option<u64> {
        live.sort_by_key(|a| a.start);
        let mut at = from;
        for allocation in live.iter() {
            let end = allocation.start.checked_add(allocation.len)?;
            if end <= at || allocation.start >= to {
                continue;
            }
            if allocation.start >= at && allocation.start - at >= len {
                return Some(at);
            }
            at = end.checked_add(alignment - 1)? / alignment * alignment;
            if at.checked_add(len)? > to {
                return None;
            }
        }
        (at.checked_add(len)? <= to).then_some(at)
    }

    /// Reserves immediately or returns without waiting for any fence.
    fn reserve(&mut self, bytes: u64, completed: u64) -> Option<(u64, u64)> {
        self.reap(completed);
        let len = self.aligned(bytes)?;
        if len == 0 || len > self.capacity {
            return None;
        }
        let from = self.aligned(self.head).filter(|at| *at < self.capacity).unwrap_or(0);
        let at = Self::gap(self.alignment, from, self.capacity, len, &mut self.live)
            .or_else(|| Self::gap(self.alignment, 0, from, len, &mut self.live))?;
        self.live.push(Allocation { start: at, len, fence: u64::MAX });
        self.head = (at + len) % self.capacity;
        Some((at, len))
    }

    fn used(&mut self, start: u64, fence: u64) {
        if let Some(allocation) = self.live.iter_mut().find(|a| a.start == start) {
            allocation.fence = fence;
        }
    }

    fn cancel(&mut self, start: u64) {
        self.live.retain(|a| a.start != start);
    }

    fn is_live(&self, start: u64) -> bool {
        self.live.iter().any(|a| a.start == start)
    }
}

/// How many pairs of values a [`ValueMap`] keeps.
const KEPT: usize = 4096;

/// The values [`super::two_queues::Plan`] numbers a queue's submissions with,
/// against the values the engine's fence was signalled with.
#[derive(Default, Debug)]
pub(crate) struct ValueMap {
    pairs: std::collections::VecDeque<(u64, u64)>,
}

impl ValueMap {
    /// The plan's value `plan` is signalled as fence value `real`.
    pub(crate) fn push(&mut self, plan: u64, real: u64) {
        self.pairs.push_back((plan, real));
        if self.pairs.len() > KEPT {
            self.pairs.pop_front();
        }
    }

    /// The fence value that says the plan's `plan` is done: that of the
    /// first submission at or after it (a plan value with no signal of its
    /// own, a state move made ahead, is done with the one that follows). `None`:
    /// nothing signalled that far yet, or too long ago to be kept (done).
    pub(crate) fn real(&self, plan: u64) -> Option<u64> {
        let at = self.pairs.partition_point(|p| p.0 < plan);
        self.pairs.get(at).map(|p| p.1)
    }
}

/// Where a title fence value was signalled on the host: the engine and the
/// plan's value behind that queue's last submission when it signalled.
#[derive(Default, Debug)]
pub(crate) struct TitleFences {
    signals: Vec<(usize, u64, Engine, u64)>,
}

/// Signals kept per title fence.
const SIGNALS_KEPT: usize = 64;

impl TitleFences {
    /// Title fence `fence` is signalled `value` by a queue whose last
    /// submission is `placed` (engine and plan value).
    pub(crate) fn signalled(&mut self, fence: usize, value: u64, placed: (Engine, u64)) {
        self.signals.push((fence, value, placed.0, placed.1));
        let mine = self.signals.iter().filter(|s| s.0 == fence).count();
        if mine > SIGNALS_KEPT
            && let Some(old) = self.signals.iter().position(|s| s.0 == fence)
        {
            self.signals.remove(old);
        }
    }

    /// What a wait for `value` of title fence `fence` waits for on the host:
    /// the placement of the first signal at or above it (the fence only goes
    /// up). `None`: no signal of that fence is known.
    pub(crate) fn wait_for(&self, fence: usize, value: u64) -> Option<(Engine, u64)> {
        self.signals
            .iter()
            .filter(|s| s.0 == fence && s.1 >= value)
            .min_by_key(|s| s.1)
            .map(|s| (s.2, s.3))
    }
}

/// The resource state bits a compute list may name: vertex and constant
/// buffer, unordered access, non-pixel shader resource, indirect argument,
/// copy destination and source, acceleration structure.
const COMPUTE_BITS: u32 = 0x1 | 0x8 | 0x40 | 0x200 | 0x400 | 0x800 | 0x40_0000;

/// The state a compute list may name where `state` is wanted: the pixel
/// shader's read, and the depth read beside a shader read, are drawing
/// states; what a compute list reads of a texture it reads in the
/// non-pixel state. A state that is drawing and nothing else is left as it
/// is (see [`drawing_only`]: the list must be a direct one).
pub(crate) fn compute_state(state: u32) -> u32 {
    const PIXEL: u32 = 0x80;
    const NON_PIXEL: u32 = 0x40;
    match state & COMPUTE_BITS {
        0 if state & PIXEL != 0 && state & !PIXEL == 0 => NON_PIXEL,
        0 => state,
        kept => kept,
    }
}

/// Whether a compute list may be told `state` as it is: the common state or
/// a mix of the compute bits, nothing else.
pub(crate) fn accepted_by_compute(state: u32) -> bool {
    state & !COMPUTE_BITS == 0
}

/// Whether `state` is one only a direct list may move a texture to: render
/// target, depth, resolve, shading rate (and not a mix with a state a compute
/// list may name, which [`compute_state`] cuts down to that).
pub(crate) fn drawing_only(state: u32) -> bool {
    state != 0 && state & COMPUTE_BITS == 0 && state != 0x80
}

/// A command only a direct list takes was about to be recorded into a
/// compute list ([`HostList::gfx`]): nothing is recorded; the device would
/// be removed at the list's close.
pub(crate) fn refused() -> ! {
    fail(format_args!(
        "VICTORY_QUEUES: a draw-state command reached a compute list (a title call that records one must call list::needs_direct first)"
    ));
}

/// Counters since the last frame line.
const COPY_BYTES: usize = 0;
const COPY_LISTS: usize = 1;
const COPY_RING_WAITS: usize = 2;
const COPY_CPU_WAITS: usize = 3;
const COMPUTE_SUBMISSIONS: usize = 4;
const COMPUTE_LISTS: usize = 5;
const WAITS_CHAIN: usize = 6;
const WAITS_PLAN: usize = 7;
const WAITS_DRAW_ON_COPY: usize = 8;
const WAITS_TITLE: usize = 9;
const TAIL_LISTS: usize = 10;
const STAGING_MADE: usize = 11;
const SUBMISSIONS: usize = 12;
const DEMOTED: usize = 13;
const SEND_RING_BYTES: usize = 14;
const SEND_FALLBACK_SPACE: usize = 15;
const SEND_FALLBACK_TOO_LARGE: usize = 16;
const SEND_FALLBACK_LISTS: usize = 17;
const SEND_FALLBACK_SETUP: usize = 18;
const SEND_FALLBACK_QUEUE: usize = 19;
const SEND_GPU_WAITS: usize = 20;
static STATS: [AtomicU64; 21] = [const { AtomicU64::new(0) }; 21];

/// A title list made for a compute queue recorded a command only a direct
/// list takes and became a direct list ([`crate::list::needs_direct`]).
pub(crate) fn demoted() {
    count(DEMOTED, 1);
}

/// A list of the title's compute queue was executed on the compute queue.
fn count(which: usize, by: u64) {
    STATS[which].fetch_add(by, Relaxed);
}

/// For the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !on() && !send_overlap_on() {
        return;
    }
    let s: Vec<f64> = STATS.iter().map(|s| s.swap(0, Relaxed) as f64).collect();
    let per = |i: usize| s[i] / frames;
    if on() {
        tracing::info!(
            "host queues per frame (VICTORY_QUEUES): copy queue {:.2} MB in {:.1} lists, {:.1} slot waits for the draw queue's \
             finishing, {:.2} stands of the CPU for a slot's list, {:.2} staging buffers made; compute queue {:.1} submissions of \
             {:.1} lists (of {:.1} submissions), {:.1} direct lists behind them; waits between queues: {:.1} in submissions' \
             chains, {:.1} by the plan, {:.1} of the draw queue for the copy queue, {:.1} for the title's fences; {:.2} title lists          for compute queues turned direct by a command only a direct list takes",
            s[COPY_BYTES] / frames / (1 << 20) as f64,
            per(COPY_LISTS),
            per(COPY_RING_WAITS),
            per(COPY_CPU_WAITS),
            per(STAGING_MADE),
            per(COMPUTE_SUBMISSIONS),
            per(COMPUTE_LISTS),
            per(SUBMISSIONS),
            per(TAIL_LISTS),
            per(WAITS_CHAIN),
            per(WAITS_PLAN),
            per(WAITS_DRAW_ON_COPY),
            per(WAITS_TITLE),
            per(DEMOTED),
        );
    }
    if send_overlap_on() {
        tracing::info!(
            "send overlap per frame (VICTORY_SEND_OVERLAP, {:.0} MiB budget): {:.2} MB via ring, fallbacks (no space {:.2}, too large {:.2}, copy lists busy {:.2}, setup {:.2}, queue unavailable {:.2}), {:.2} GPU waits",
            send_ring_budget() as f64 / (1 << 20) as f64,
            per(SEND_RING_BYTES) / (1 << 20) as f64,
            per(SEND_FALLBACK_SPACE),
            per(SEND_FALLBACK_TOO_LARGE),
            per(SEND_FALLBACK_LISTS),
            per(SEND_FALLBACK_SETUP),
            per(SEND_FALLBACK_QUEUE),
            per(SEND_GPU_WAITS),
        );
    }
}

const SEND_RING_ALIGNMENT: u64 = 64 << 10;
const SEND_RING_DEFAULT: u64 = 64 << 20;
const SEND_COPY_LISTS: usize = 3;

fn send_ring_budget() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        match std::env::var("VICTORY_SEND_OVERLAP_MB") {
            Err(std::env::VarError::NotPresent) => SEND_RING_DEFAULT,
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_SEND_OVERLAP_MB is not valid UTF-8; using 64 MiB");
                SEND_RING_DEFAULT
            }
            Ok(value) => match value.parse::<u64>().ok().filter(|mb| *mb > 0 && *mb <= 256) {
                Some(mb) => mb << 20,
                None => {
                    tracing::warn!(value, "VICTORY_SEND_OVERLAP_MB must be 1..=256; using 64 MiB");
                    SEND_RING_DEFAULT
                }
            },
        }
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) enum StagedUse {
    Slot(usize),
    Overlap(u64),
}

struct SendBuffer {
    start: u64,
    _buffer: ID3D12Resource,
}

struct SendRing {
    heap: ID3D12Heap,
    allocations: ByteRing,
    buffers: Vec<SendBuffer>,
}

struct SendCopyList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    copied: u64,
}

/// A staging slot: its buffer and the list that fills it.
#[derive(Default)]
struct Slot {
    buffer: Option<(ID3D12Resource, u64)>,
    /// Buffers it let go of that a submission may still read, with the host
    /// fence value of the last that did.
    retired: Vec<(u64, ID3D12Resource)>,
    list: Option<Prelude>,
    /// The copy fence value of the last copy that used the list.
    copied: u64,
}

struct State {
    /// The last value signalled on each engine's fence.
    values: [u64; 2],
    maps: [ValueMap; 2],
    copy_value: u64,
    ring: Ring,
    slots: [Slot; SLOTS],
    send_ring: Option<SendRing>,
    send_lists: Vec<SendCopyList>,
    titles: TitleFences,
}

/// The queues beside the direct one, and their fences.
pub(crate) struct Queues {
    compute: ID3D12CommandQueue,
    copy: ID3D12CommandQueue,
    /// Signals the host fence behind the chain of each submission.
    marker: ID3D12CommandQueue,
    /// Per engine: the fence its chain's values are signalled on.
    fences: [ID3D12Fence; 2],
    copy_fence: ID3D12Fence,
    event: HANDLE,
    state: Mutex<State>,
}

// SAFETY: D3D12 queues and fences are free-threaded; the event is only
// waited on under `state`.
unsafe impl Send for Queues {}
// SAFETY: as above.
unsafe impl Sync for Queues {}

impl Queues {
    /// Made with the host's device; `None` if the device refuses a queue.
    pub(super) fn make(device: &ID3D12Device) -> Option<Queues> {
        // SAFETY: plain object creation.
        let made = unsafe {
            (|| -> windows::core::Result<Queues> {
                let queue = |kind| {
                    device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() })
                };
                Ok(Queues {
                    compute: queue(D3D12_COMMAND_LIST_TYPE_COMPUTE)?,
                    copy: queue(D3D12_COMMAND_LIST_TYPE_COPY)?,
                    marker: queue(D3D12_COMMAND_LIST_TYPE_COPY)?,
                    fences: [
                        device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                        device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                    ],
                    copy_fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                    event: CreateEventW(None, false, false, None)?,
                    state: Mutex::new(State {
                        values: [0; 2],
                        maps: Default::default(),
                        copy_value: 0,
                        ring: Ring::default(),
                        slots: Default::default(),
                        send_ring: None,
                        send_lists: Vec::new(),
                        titles: TitleFences::default(),
                    }),
                })
            })()
        };
        match made {
            Ok(queues) => Some(queues),
            Err(e) => {
                tracing::warn!(error = %e, "VICTORY_QUEUES: no compute or copy queue on the host device; everything stays on the direct queue");
                None
            }
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn queue<'a>(&'a self, host: &'a Host, engine: Engine) -> &'a ID3D12CommandQueue {
        match engine {
            Engine::Direct => &host.queue,
            Engine::Compute => &self.compute,
        }
    }

    /// Signals engine `engine`'s fence behind everything given to its queue
    /// so far: the value.
    fn signal(&self, host: &Host, engine: Engine) -> u64 {
        let mut state = self.state();
        state.values[engine as usize] += 1;
        let value = state.values[engine as usize];
        // SAFETY: our queue and fence.
        let _ = unsafe { self.queue(host, engine).Signal(&self.fences[engine as usize], value) };
        value
    }

    /// Queue `on` waits for `value` of `engine`'s fence.
    fn wait(&self, host: &Host, on: Engine, engine: Engine, value: u64) {
        // SAFETY: our queue and fence.
        let _ = unsafe { self.queue(host, on).Wait(&self.fences[engine as usize], value) };
    }

    /// The fence value that says the plan's value `plan` of `engine` is done.
    pub(crate) fn real(&self, engine: Engine, plan: u64) -> Option<u64> {
        self.state().maps[engine as usize].real(plan)
    }
}

impl Host {
    fn queue_set(&self) -> Option<&Queues> {
        self.queues.get_or_init(|| Queues::make(&self.device)).as_ref()
    }

    /// The copy and compute queues, made at the first ask (`None` without
    /// the switch, or if the device refused them).
    pub(crate) fn queues(&self) -> Option<&Queues> {
        if !on() {
            return None;
        }
        self.queue_set()
    }

    fn send_queues(&self) -> Option<&Queues> {
        if !send_overlap_on() {
            return None;
        }
        self.queue_set()
    }

    /// Whether lists of `engine` can be made now.
    pub(crate) fn engine_ready(&self, engine: Engine) -> Engine {
        if engine == Engine::Compute && self.queues().is_some() { Engine::Compute } else { Engine::Direct }
    }

    /// Sends `lists` in order, each to the queue of its engine in `tags`
    /// (`cuts`: places where one call to the queue ends and another begins
    /// on the same one), and leaves the chain ended on `main`'s queue with
    /// that engine's fence signalled behind it: the value signalled.
    ///
    /// `waits`: what the chain's first queue waits for first (engine and the
    /// value of that engine's fence); `direct_ahead`: work was given to the
    /// direct queue before this call that the chain is behind (the sends
    /// of copies in the card's memory).
    pub(crate) fn chain(
        &self,
        tags: &[Engine],
        lists: &[Option<ID3D12CommandList>],
        cuts: &[usize],
        main: Engine,
        waits: &[(Engine, u64)],
        direct_ahead: bool,
    ) -> u64 {
        let Some(q) = self.queues() else {
            // SAFETY: closed lists; the queue is ours.
            unsafe {
                for (i, part) in split_at(lists.len(), cuts).windows(2).enumerate() {
                    let _ = i;
                    self.queue.ExecuteCommandLists(&lists[part[0]..part[1]]);
                }
            }
            return 0;
        };
        count(SUBMISSIONS, 1);
        let mut at = Engine::Direct;
        let mut placed = false;
        let mut bounds = split_at(lists.len(), cuts);
        // A segment ends where the engine changes too.
        let mut b = 0;
        while b + 1 < bounds.len() {
            let (from, to) = (bounds[b], bounds[b + 1]);
            if let Some(change) = (from + 1..to).find(|&i| tags[i] != tags[i - 1]) {
                bounds.insert(b + 1, change);
                continue;
            }
            let engine = tags.get(from).copied().unwrap_or(Engine::Direct);
            if !placed {
                for &(on, value) in waits {
                    if on != engine {
                        q.wait(self, engine, on, value);
                        count(WAITS_PLAN, 1);
                    }
                }
                if direct_ahead && engine != Engine::Direct {
                    let value = q.signal(self, Engine::Direct);
                    q.wait(self, engine, Engine::Direct, value);
                    count(WAITS_CHAIN, 1);
                }
                placed = true;
            } else if engine != at {
                let value = q.signal(self, at);
                q.wait(self, engine, at, value);
                count(WAITS_CHAIN, 1);
            }
            if engine == Engine::Compute {
                count(COMPUTE_LISTS, lists[from..to].iter().flatten().count() as u64);
            } else if main == Engine::Compute {
                count(TAIL_LISTS, lists[from..to].iter().flatten().count() as u64);
            }
            // SAFETY: closed lists of the queue's type; the queue is ours.
            unsafe { q.queue(self, engine).ExecuteCommandLists(&lists[from..to]) };
            at = engine;
            b += 1;
        }
        if main == Engine::Compute {
            count(COMPUTE_SUBMISSIONS, 1);
        }
        if at != main {
            let value = q.signal(self, at);
            q.wait(self, main, at, value);
            count(WAITS_CHAIN, 1);
        }
        q.signal(self, main)
    }

    /// The host fence `value` is signalled behind `real` of `main`'s fence,
    /// by the marker queue: values go up in the order submissions are sent
    /// (the caller holds the submission lock), whichever engine they end on.
    pub(crate) fn signal_main(&self, value: u64, main: Engine, real: u64) -> windows::core::Result<()> {
        let Some(q) = self.queues() else {
            // SAFETY: our queue and fence.
            return unsafe { self.queue.Signal(&self.fence, value) };
        };
        // SAFETY: our queues and fences.
        unsafe {
            q.marker.Wait(&q.fences[main as usize], real)?;
            q.marker.Signal(&self.fence, value)
        }
    }

    /// Signals the host fence `value` behind everything on the direct queue.
    pub(crate) fn signal_direct(&self, value: u64) -> windows::core::Result<()> {
        match self.queues() {
            None => {
                // SAFETY: our queue and fence.
                unsafe { self.queue.Signal(&self.fence, value) }
            }
            Some(q) => {
                let real = q.signal(self, Engine::Direct);
                self.signal_main(value, Engine::Direct, real)
            }
        }
    }

    /// The submission with plan value `plan` of `engine` was signalled as
    /// `real`.
    pub(crate) fn mapped(&self, engine: Engine, plan: u64, real: u64) {
        if let Some(q) = self.queues() {
            q.state().maps[engine as usize].push(plan, real);
        }
    }

    /// The fence values the plan's waits mean (`wait`: engine, plan value).
    pub(crate) fn real_waits(&self, wait: Option<(Engine, u64)>) -> Vec<(Engine, u64)> {
        let (Some(q), Some((engine, plan))) = (self.queues(), wait) else {
            return Vec::new();
        };
        q.real(engine, plan).map(|real| (engine, real)).into_iter().collect()
    }

    /// Fills a staging slot of the ring with the first `bytes` of `source`
    /// (upload memory) on the copy queue; `None` if that cannot be done (the
    /// uploads then are read from `source` by the draw queue's list).
    pub(super) fn stage_upload(&self, source: &ID3D12Resource, bytes: u64) -> Option<Staged> {
        let q = self.queues()?;
        // SAFETY: a plain query.
        let done = unsafe { self.fence.GetCompletedValue() };
        let mut guard = q.state();
        let state = &mut *guard;
        let (slot, wait) = state.ring.pick(done);
        let s = &mut state.slots[slot];
        s.retired.retain(|(v, _)| *v > done);
        let need = bytes.next_power_of_two().max(4 << 20);
        if s.buffer.as_ref().is_none_or(|b| b.1 < need) {
            let buffer = self.uav_buffer(need)?;
            name(&buffer, || "staging for the bytes a submission sends up".into());
            count(STAGING_MADE, 1);
            if let Some((old, _)) = s.buffer.replace((buffer, need)) {
                s.retired.push((state.ring.used[slot].max(done + 1), old));
            }
        }
        let (buffer, _) = s.buffer.clone()?;
        if s.list.is_none() {
            // SAFETY: plain object creation.
            s.list = unsafe {
                (|| -> windows::core::Result<Prelude> {
                    let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list: ID3D12GraphicsCommandList =
                        self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    list.Close()?;
                    Ok((allocator, list))
                })()
            }
            .ok();
        }
        let (allocator, list) = s.list.as_ref()?;
        // SAFETY: our queue, fence, event and list; a list is written again
        // only after its last copy has run.
        unsafe {
            if q.copy_fence.GetCompletedValue() < s.copied {
                count(COPY_CPU_WAITS, 1);
                if q.copy_fence.SetEventOnCompletion(s.copied, q.event).is_ok() {
                    WaitForSingleObject(q.event, INFINITE);
                }
            }
            let recorded = allocator.Reset().and_then(|()| list.Reset(allocator, None)).and_then(|()| {
                list.CopyBufferRegion(&buffer, 0, source, 0, bytes);
                list.Close()
            });
            if let Err(e) = recorded {
                tracing::warn!(error = %e, "VICTORY_QUEUES: a staging copy could not be recorded");
                return None;
            }
            if let Some(value) = wait {
                // The draw queue's submission that read the slot last.
                let _ = q.copy.Wait(&self.fence, value);
                count(COPY_RING_WAITS, 1);
            }
            q.copy.ExecuteCommandLists(&[list.cast().ok()]);
            state.copy_value += 1;
            let value = state.copy_value;
            let _ = q.copy.Signal(&q.copy_fence, value);
            s.copied = value;
            count(COPY_BYTES, bytes);
            count(COPY_LISTS, 1);
            Some(Staged { buffer, usage: StagedUse::Slot(slot), value })
        }
    }

    /// Copies a send into a placed resource in the fixed-size card heap.
    /// Every allocation has its own resource state, so other ring segments
    /// can be read on the draw queue while this copy queue writes.
    pub(super) fn stage_send_overlap(&self, source: &ID3D12Resource, bytes: u64) -> Option<Staged> {
        let Some(q) = self.send_queues() else {
            count(SEND_FALLBACK_QUEUE, 1);
            return None;
        };
        let done = unsafe { self.fence.GetCompletedValue() };
        let copy_done = unsafe { q.copy_fence.GetCompletedValue() };
        if done == u64::MAX || copy_done == u64::MAX {
            count(SEND_FALLBACK_SETUP, 1);
            return None;
        }
        let mut state = q.state();
        if state.send_ring.is_none() {
            let capacity = send_ring_budget();
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: capacity,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Alignment: 0,
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | super::not_resident(),
            };
            let made = unsafe {
                (|| -> windows::core::Result<ID3D12Heap> {
                    let mut heap = None;
                    self.device.CreateHeap(&desc, &mut heap)?;
                    let heap = heap.ok_or_else(windows::core::Error::empty)?;
                    super::resident(&self.device, &heap)?;
                    super::mapped(&self.device)?;
                    crate::mem_census::record_heap(&heap, &desc, crate::mem_census::Owner::Other);
                    Ok(heap)
                })()
            };
            match made {
                Ok(heap) => {
                    state.send_ring = Some(SendRing {
                        heap,
                        allocations: ByteRing::new(capacity, SEND_RING_ALIGNMENT),
                        buffers: Vec::new(),
                    });
                }
                Err(e) => {
                    tracing::warn!(error = %e, capacity, "VICTORY_SEND_OVERLAP: no fixed card-memory ring");
                    count(SEND_FALLBACK_SETUP, 1);
                    return None;
                }
            }
        }
        let Some(ring) = state.send_ring.as_mut() else {
            count(SEND_FALLBACK_SETUP, 1);
            return None;
        };
        ring.allocations.reap(done);
        ring.buffers.retain(|buffer| ring.allocations.is_live(buffer.start));
        let too_large = ring.allocations.aligned(bytes).is_none_or(|len| len > ring.allocations.capacity);
        let Some((start, len)) = ring.allocations.reserve(bytes, done) else {
            count(if too_large { SEND_FALLBACK_TOO_LARGE } else { SEND_FALLBACK_SPACE }, 1);
            return None;
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let made = unsafe {
            (|| -> windows::core::Result<ID3D12Resource> {
                let mut buffer = None;
                self.device.CreatePlacedResource(&ring.heap, start, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)?;
                let buffer = buffer.ok_or_else(windows::core::Error::empty)?;
                crate::mem_census::observe_resource(
                    &buffer,
                    Some(&D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() }),
                    crate::mem_census::Owner::Other,
                    len,
                    crate::mem_census::ResourceKind::Placed,
                );
                Ok(buffer)
            })()
        };
        let buffer = match made {
            Ok(buffer) => buffer,
            Err(e) => {
                ring.allocations.cancel(start);
                tracing::warn!(error = %e, bytes, "VICTORY_SEND_OVERLAP: no placed send segment");
                count(SEND_FALLBACK_SETUP, 1);
                return None;
            }
        };
        ring.buffers.push(SendBuffer { start, _buffer: buffer.clone() });

        let list_index = if let Some(i) = state.send_lists.iter().position(|list| list.copied <= copy_done) {
            i
        } else if state.send_lists.len() < SEND_COPY_LISTS {
            let made = unsafe {
                (|| -> windows::core::Result<SendCopyList> {
                    let allocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list: ID3D12GraphicsCommandList =
                        self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    list.Close()?;
                    Ok(SendCopyList { allocator, list, copied: 0 })
                })()
            };
            match made {
                Ok(list) => {
                    state.send_lists.push(list);
                    state.send_lists.len() - 1
                }
                Err(e) => {
                    let ring = state.send_ring.as_mut().expect("send ring was just made");
                    ring.allocations.cancel(start);
                    ring.buffers.retain(|b| b.start != start);
                    tracing::warn!(error = %e, "VICTORY_SEND_OVERLAP: no copy list");
                    count(SEND_FALLBACK_SETUP, 1);
                    return None;
                }
            }
        } else {
            let ring = state.send_ring.as_mut().expect("send ring was just made");
            ring.allocations.cancel(start);
            ring.buffers.retain(|b| b.start != start);
            count(SEND_FALLBACK_LISTS, 1);
            return None;
        };
        let (allocator, list) = {
            let list = &state.send_lists[list_index];
            (list.allocator.clone(), list.list.clone())
        };
        let recorded = unsafe {
            allocator
                .Reset()
                .and_then(|()| list.Reset(&allocator, None))
                .and_then(|()| {
                    list.CopyBufferRegion(&buffer, 0, source, 0, bytes);
                    list.Close()
                })
        };
        if let Err(e) = recorded {
            let ring = state.send_ring.as_mut().expect("send ring was just made");
            ring.allocations.cancel(start);
            ring.buffers.retain(|b| b.start != start);
            tracing::warn!(error = %e, bytes, "VICTORY_SEND_OVERLAP: copy could not be recorded");
            count(SEND_FALLBACK_SETUP, 1);
            return None;
        }
        let Some(closed) = list.cast().ok() else {
            let ring = state.send_ring.as_mut().expect("send ring was just made");
            ring.allocations.cancel(start);
            ring.buffers.retain(|b| b.start != start);
            count(SEND_FALLBACK_SETUP, 1);
            return None;
        };
        unsafe {
            q.copy.ExecuteCommandLists(&[Some(closed)]);
            state.copy_value += 1;
            let value = state.copy_value;
            if let Err(e) = q.copy.Signal(&q.copy_fence, value) {
                state.send_lists[list_index].copied = u64::MAX;
                let ring = state.send_ring.as_mut().expect("send ring was just made");
                ring.allocations.used(start, u64::MAX);
                tracing::warn!(error = %e, "VICTORY_SEND_OVERLAP: copy queue could not signal");
                count(SEND_FALLBACK_SETUP, 1);
                return None;
            }
            state.send_lists[list_index].copied = value;
            count(SEND_RING_BYTES, bytes);
            Some(Staged { buffer, usage: StagedUse::Overlap(start), value })
        }
    }

    /// The draw queue waits for the copy queue to have filled a slot.
    pub(super) fn wait_for_staged(&self, value: u64, overlap: bool) {
        if let Some(q) = if overlap { self.send_queues() } else { self.queues() } {
            // SAFETY: our queue and fence.
            let _ = unsafe { self.queue.Wait(&q.copy_fence, value) };
            count(WAITS_DRAW_ON_COPY, 1);
            if overlap {
                count(SEND_GPU_WAITS, 1);
            }
        }
    }

    /// The submission with host fence value `value` reads a staged segment.
    pub(super) fn staged_used(&self, usage: StagedUse, value: u64) {
        if let Some(q) = if matches!(usage, StagedUse::Overlap(_)) { self.send_queues() } else { self.queues() } {
            let mut state = q.state();
            match usage {
                StagedUse::Slot(slot) => state.ring.used(slot, value),
                StagedUse::Overlap(start) => {
                    if let Some(ring) = state.send_ring.as_mut() {
                        ring.allocations.used(start, value);
                    }
                }
            }
        }
    }

    /// Title queue `queue` signals `fence` to `value` behind the submission
    /// that was placed last as `placed`.
    pub(crate) fn title_signalled(&self, fence: usize, value: u64, placed: (Engine, u64)) {
        if let Some(q) = self.queues() {
            q.state().titles.signalled(fence, value, placed);
        }
    }

    /// What a title queue that waits for `value` of `fence` waits for on
    /// the host, as fence values.
    pub(crate) fn title_waits(&self, fence: usize, value: u64) -> Vec<(Engine, u64)> {
        let Some(q) = self.queues() else {
            return Vec::new();
        };
        let state = q.state();
        let Some((engine, plan)) = state.titles.wait_for(fence, value) else {
            return Vec::new();
        };
        let real = state.maps[engine as usize].real(plan);
        drop(state);
        count(WAITS_TITLE, u64::from(real.is_some()));
        real.map(|real| (engine, real)).into_iter().collect()
    }
}

/// The engine a submission of `runs` is placed on: the compute queue's if its
/// lists (but the first, a list of ours, with `ours`) are compute lists.
pub(crate) fn main_engine(runs: &[&HostList], ours: bool) -> Engine {
    let title = &runs[usize::from(ours).min(runs.len())..];
    if !title.is_empty() && title.iter().all(|l| l.engine() == Engine::Compute) {
        Engine::Compute
    } else {
        Engine::Direct
    }
}

impl Host {
    /// Sends a placed submission: `lists` tagged with their engines, behind
    /// the waits the plan put and those the title's fences mapped, the host
    /// fence signalled to `value` behind them.
    pub(super) fn send_placed(
        &self,
        tags: &[Engine],
        lists: &[Option<ID3D12CommandList>],
        cuts: &[usize],
        main: Engine,
        placed: super::two_queues::Placed,
        direct_ahead: bool,
        value: u64,
    ) -> windows::core::Result<()> {
        let other = if main == Engine::Direct { Engine::Compute } else { Engine::Direct };
        let mut waits = self.real_waits(placed.wait.map(|(plan, _)| (other, plan)));
        waits.extend(take_waits());
        let real = self.chain(tags, lists, cuts, main, &waits, direct_ahead);
        self.mapped(main, placed.value, real);
        self::placed((main, placed.value));
        self.signal_main(value, main, real)
    }
}

/// A slot of the ring filled for a submission.
pub(super) struct Staged {
    pub(super) buffer: ID3D12Resource,
    pub(super) usage: StagedUse,
    /// The copy queue's fence value that says the slot is filled.
    pub(super) value: u64,
}

/// Where the segments of `len` lists begin and end for the calls `cuts`
/// separate: `[0, cuts.., len]`, without empty ones.
fn split_at(len: usize, cuts: &[usize]) -> Vec<usize> {
    let mut at = vec![0];
    at.extend(cuts.iter().copied().filter(|&c| c > 0 && c < len));
    at.push(len);
    at.dedup();
    at
}

/// What the line of title queues keeps for the mapping of their fences.
#[derive(Default)]
struct Line {
    /// Each title queue's last submission, placed.
    last: std::collections::HashMap<usize, (Engine, u64)>,
    /// Title fence signals pushed behind a queue's submissions, not placed
    /// yet: (fence, value) and the queue.
    signals: std::collections::HashMap<(usize, u64), usize>,
    /// What a queue's next submission waits for on the host.
    waits: std::collections::HashMap<usize, Vec<(Engine, u64)>>,
}

static LINE: Mutex<Option<Line>> = Mutex::new(None);

fn line_of<R>(f: impl FnOnce(&mut Line) -> R) -> R {
    f(LINE.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Line::default))
}

/// Title queue `queue` signals `fence` to `value` behind what it has in the
/// line.
pub(crate) fn queue_signal(queue: usize, fence: usize, value: u64) {
    if on() {
        line_of(|l| {
            if l.signals.len() > 4096 {
                l.signals.clear();
            }
            l.signals.insert((fence, value), queue);
        });
    }
}

/// Title queue `queue` waits for `value` of `fence`: its next submission
/// waits for the placement of the signal on the host queues, if it is known.
pub(crate) fn queue_wait(queue: usize, fence: usize, value: u64) {
    if !on() {
        return;
    }
    let Some(host) = host() else { return };
    let waits = host.title_waits(fence, value);
    if !waits.is_empty() {
        line_of(|l| l.waits.entry(queue).or_default().extend(waits));
    }
}

/// Title queue `queue` is about to send a submission: it waits for what its
/// waits mapped.
pub(crate) fn queue_sending(queue: usize) {
    if on() {
        waits_for_next(line_of(|l| l.waits.remove(&queue)).unwrap_or_default());
        PLACED.set(None);
    }
}

/// Title queue `queue` sent a submission (placed as [`take_placed`] says).
pub(crate) fn queue_sent(queue: usize) {
    if on()
        && let Some(placed) = take_placed()
    {
        line_of(|l| l.last.insert(queue, placed));
    }
}

/// The signal of `fence` to `value`, pushed by [`queue_signal`], is reached:
/// the title fence is the placement of its queue's last submission.
pub(crate) fn queue_signalled(fence: usize, value: u64) {
    if !on() {
        return;
    }
    let Some(host) = host() else { return };
    let placed = line_of(|l| l.signals.remove(&(fence, value)).and_then(|queue| l.last.get(&queue).copied()));
    if let Some(placed) = placed {
        host.title_signalled(fence, value, placed);
    }
}

thread_local! {
    /// What the submission this thread sends waits for on the host before
    /// its first list: title fences it waited for ([`Host::title_waits`]).
    static TITLE_WAITS: std::cell::RefCell<Vec<(Engine, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Where the last submission this thread sent was placed: the engine and
    /// the plan's value.
    static PLACED: std::cell::Cell<Option<(Engine, u64)>> = const { std::cell::Cell::new(None) };
}

/// The submission this thread sends next waits for these (taken by it).
pub(crate) fn waits_for_next(waits: Vec<(Engine, u64)>) {
    TITLE_WAITS.with_borrow_mut(|w| *w = waits);
}

/// What was set by [`waits_for_next`], taken.
pub(super) fn take_waits() -> Vec<(Engine, u64)> {
    TITLE_WAITS.with_borrow_mut(std::mem::take)
}

/// The submission sent now was placed as `placed`.
pub(super) fn placed(placed: (Engine, u64)) {
    PLACED.set(Some(placed));
}

/// Where the last submission this thread sent was placed, taken.
pub(crate) fn take_placed() -> Option<(Engine, u64)> {
    PLACED.take()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn send_ring_wraps_into_reclaimed_space() {
        let mut ring = ByteRing::new(100, 1);
        let (first, _) = ring.reserve(60, 0).unwrap();
        ring.used(first, 4);
        let (second, _) = ring.reserve(40, 0).unwrap();
        ring.used(second, 5);
        assert_eq!((first, second), (0, 60));
        let (wrapped, _) = ring.reserve(60, 4).unwrap();
        assert_eq!(wrapped, 0);
    }

    #[test]
    fn send_ring_reclaims_segments_by_their_own_fence_values() {
        let mut ring = ByteRing::new(100, 1);
        let (a, _) = ring.reserve(30, 0).unwrap();
        let (b, _) = ring.reserve(30, 0).unwrap();
        let (c, _) = ring.reserve(30, 0).unwrap();
        ring.used(a, 8);
        ring.used(b, 3);
        ring.used(c, 10);
        let (reused, _) = ring.reserve(25, 3).unwrap();
        assert_eq!((a, b, c, reused), (0, 30, 60, 30));
        assert!(ring.reserve(20, 3).is_none());
    }

    #[test]
    fn send_ring_returns_immediately_when_space_or_capacity_is_insufficient() {
        let mut ring = ByteRing::new(100, 1);
        let (used, _) = ring.reserve(60, 0).unwrap();
        ring.used(used, 1);
        assert!(ring.reserve(50, 0).is_none());
        assert!(ring.reserve(101, 0).is_none());
        assert_eq!(ring.live.len(), 1);
    }

    /// Slots are taken in turn while they are free; the draw queue's
    /// submission that read a slot last is waited for only if it is still
    /// running.
    #[test]
    fn the_ring_alternates_and_waits_for_the_slot_it_reuses() {
        let mut ring = Ring::default();
        assert_eq!(ring.pick(0), (0, None));
        ring.used(0, 5);
        assert_eq!(ring.pick(4), (1, None));
        ring.used(1, 6);
        // Both slots are read by submissions not done (5, 6 against 4): the
        // one read longer ago, and the wait names that submission.
        assert_eq!(ring.pick(4), (0, Some(5)));
        ring.used(0, 7);
        // Submission 6 is done now: slot 1 is free.
        assert_eq!(ring.pick(6), (1, None));
    }

    /// A slot whose submission has finished needs no wait, and the one in
    /// turn is kept when it is free.
    #[test]
    fn a_free_slot_in_turn_is_taken_without_a_wait() {
        let mut ring = Ring::default();
        let (a, _) = ring.pick(0);
        ring.used(a, 3);
        let (b, _) = ring.pick(0);
        ring.used(b, 4);
        assert_ne!(a, b);
        assert_eq!(ring.pick(10), (a, None));
        assert_eq!(ring.pick(10), (b, None));
    }

    /// A used value only goes up.
    #[test]
    fn a_slot_remembers_its_latest_reader() {
        let mut ring = Ring::default();
        ring.used(0, 9);
        ring.used(0, 4);
        assert_eq!(ring.pick(0), (1, None));
        ring.used(1, 2);
        assert_eq!(ring.pick(0), (1, Some(2)), "both in use: the one read longer ago");
    }

    /// The plan's values map to the fence values signalled; a value with no
    /// signal of its own is done with the next one; one past the last
    /// signalled is not known yet.
    #[test]
    fn plan_values_map_to_the_next_signalled_fence_value() {
        let mut map = ValueMap::default();
        map.push(1, 10);
        map.push(3, 12);
        map.push(4, 13);
        assert_eq!(map.real(1), Some(10));
        assert_eq!(map.real(2), Some(12));
        assert_eq!(map.real(4), Some(13));
        assert_eq!(map.real(5), None);
        assert_eq!(map.real(0), Some(10));
    }

    /// The oldest values are dropped, and then waits for them resolve to the
    /// oldest kept (which has finished before the ones that follow).
    #[test]
    fn the_value_map_keeps_a_bounded_tail() {
        let mut map = ValueMap::default();
        for i in 1..=(KEPT as u64 + 10) {
            map.push(i, i * 2);
        }
        assert_eq!(map.pairs.len(), KEPT);
        assert_eq!(map.real(1), Some(2 * 11));
        assert_eq!(map.real(KEPT as u64 + 10), Some(2 * (KEPT as u64 + 10)));
    }

    /// A title fence's wait is the placement of the first signal at or above
    /// its value, of that fence only.
    #[test]
    fn a_title_fence_maps_to_the_placement_of_its_signal() {
        let mut fences = TitleFences::default();
        fences.signalled(0x10, 5, (Engine::Compute, 7));
        fences.signalled(0x10, 6, (Engine::Compute, 9));
        fences.signalled(0x20, 1, (Engine::Direct, 3));
        assert_eq!(fences.wait_for(0x10, 5), Some((Engine::Compute, 7)));
        assert_eq!(fences.wait_for(0x10, 6), Some((Engine::Compute, 9)));
        assert_eq!(fences.wait_for(0x10, 4), Some((Engine::Compute, 7)));
        assert_eq!(fences.wait_for(0x10, 7), None);
        assert_eq!(fences.wait_for(0x20, 1), Some((Engine::Direct, 3)));
        assert_eq!(fences.wait_for(0x30, 1), None);
    }

    /// Old signals of a fence are dropped past the bound.
    #[test]
    fn title_fence_signals_are_bounded_per_fence() {
        let mut fences = TitleFences::default();
        for v in 1..=(SIGNALS_KEPT as u64 + 5) {
            fences.signalled(1, v, (Engine::Compute, v));
        }
        fences.signalled(2, 1, (Engine::Direct, 1));
        assert_eq!(fences.signals.iter().filter(|s| s.0 == 1).count(), SIGNALS_KEPT);
        assert_eq!(fences.wait_for(1, 1), Some((Engine::Compute, 6)));
        assert_eq!(fences.wait_for(2, 1), Some((Engine::Direct, 1)));
    }

    /// What a compute list reads: the pixel read alone becomes the non-pixel
    /// read, both stay the non-pixel one, other states are as they were.
    #[test]
    fn a_compute_list_reads_in_the_non_pixel_state() {
        assert_eq!(compute_state(0x80), 0x40);
        assert_eq!(compute_state(0x40 | 0x80), 0x40);
        assert_eq!(compute_state(0x8), 0x8);
        assert_eq!(compute_state(0x800), 0x800);
        assert_eq!(compute_state(0), 0);
        assert_eq!(compute_state(0x8 | 0x80), 0x8);
        assert_eq!(compute_state(0x20 | 0x40), 0x40);
        assert_eq!(compute_state(0x4), 0x4, "left for the direct list");
    }

    /// What a compute list may be told of a state: the common state, and any
    /// mix of the compute bits; anything with another bit is cut down to
    /// them (the pixel read to the non-pixel one) or, if nothing is left,
    /// is a drawing state only a direct list may name.
    #[test]
    fn states_a_compute_list_accepts() {
        let accepted = accepted_by_compute;
        for s in [0, 0x40, 0x8, 0x400, 0x800, 0x200, 0x1, 0x40 | 0x8 | 0x1] {
            assert!(accepted(s), "{s:#x}");
        }
        for s in [0x80, 0x40 | 0x80, 0x4, 0x10, 0x20, 0x100, 0x1000, 0x2000, 0x100_0000, 0x40 | 0x20] {
            assert!(!accepted(s), "{s:#x}");
        }
        // Whatever it is cut to is accepted, or is drawing only (refused).
        for s in 0..0x200u32 << 4 {
            let c = compute_state(s);
            assert!(accepted(c) || drawing_only(c), "{s:#x} -> {c:#x}");
            // What it is cut to is accepted unless nothing of it was.
            assert_eq!(accepted(c), s & COMPUTE_BITS != 0 || s == 0 || s == 0x80, "{s:#x}");
        }
    }

    #[test]
    fn render_target_depth_and_resolve_states_are_drawing_only() {
        for state in [0x4, 0x10, 0x20, 0x20 | 0x10, 0x1000, 0x2000, 0x100_0000] {
            assert!(drawing_only(state), "{state:#x}");
        }
        for state in [0, 0x80, 0x40, 0x8, 0x400, 0x800, 0x20 | 0x40, 0x4 | 0x8] {
            assert!(!drawing_only(state), "{state:#x}");
        }
    }

    /// The body of `fn name` in `source`: from its signature to the next
    /// function at the same or a lower indentation.
    fn body<'a>(source: &'a str, name: &str) -> &'a str {
        let at = source
            .match_indices(&format!("fn {name}("))
            .map(|m| m.0)
            .next()
            .unwrap_or_else(|| panic!("no fn {name}"));
        let rest = &source[at..];
        let end = rest[1..].find("
    pub(super) extern").or_else(|| rest[1..].find("
extern \"system\" fn")).map_or(rest.len(), |e| e + 1);
        &rest[..end]
    }

    /// Every title call that records a command only a direct list takes
    /// turns a compute list into a direct one first (`list::needs_direct`).
    #[test]
    fn the_title_calls_only_a_direct_list_takes_ask_for_one() {
        let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/list.rs")).unwrap();
        for name in ["draw", "draw_indexed", "dispatch_mesh", "dispatch_mesh_x", "targets", "clear_rtv", "clear_dsv", "resolve", "barrier"] {
            assert!(body(&source, name).contains("needs_direct("), "{name} records into a list without asking for a direct one");
        }
        // ExecuteIndirect of anything but a dispatch.
        assert!(body(&source, "execute_indirect").contains("needs_direct("));
    }

    /// Every call of the draw state that records into the host list when the
    /// title makes it (all but the lazy bindings and the compute dispatch)
    /// asks for a direct list first.
    #[test]
    fn every_recording_draw_state_call_asks_for_a_direct_list() {
        let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/list.rs")).unwrap();
        let state = &source[source.find("pub(super) extern \"system\" fn topology").unwrap()..];
        let mut seen = 0;
        for call in state.split("pub(super) extern \"system\" fn ").skip(1) {
            let name = call.split('(').next().unwrap();
            let end = call.find("
    }
").unwrap_or(call.len());
            let body = &call[..end];
            if body.contains("with_state(") && name != "dispatch" {
                seen += 1;
                assert!(body.contains("needs_direct("), "state::{name} records into the list without asking for a direct one");
            }
        }
        assert!(seen >= 10, "found {seen} recording calls: the scan lost its way");
    }

    /// No file that records through a `HostList` reaches a command only a
    /// direct list takes except through `HostList::gfx`, which refuses a
    /// compute list: the list field is not named in front of one.
    #[test]
    fn drawing_commands_on_a_host_list_go_through_gfx() {
        let calls = regex_like();
        for file in ["draw.rs", "list.rs"] {
            let source = std::fs::read_to_string(format!("{}/src/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap();
            let flat: String = source.split_whitespace().collect::<Vec<_>>().join(" ");
            for call in &calls {
                for front in ["list.list.", "list.list ."] {
                    assert!(!flat.contains(&format!("{front}{call}")), "{file}: {front}{call}( records without HostList::gfx");
                }
            }
        }
        // Resource barriers on a host list go through `HostList::barrier`,
        // which keeps a compute list to the states it may name.
        for file in ["draw.rs", "list.rs", "texture.rs", "memory.rs", "host/upcheck.rs", "host.rs", "barriers.rs", "resource.rs"] {
            let source = std::fs::read_to_string(format!("{}/src/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap();
            let flat: String = source.split_whitespace().collect::<Vec<_>>().join(" ");
            for front in ["list.list.ResourceBarrier(", "list.list .ResourceBarrier(", "self.list.ResourceBarrier(", "self.list .ResourceBarrier("] {
                let found = flat.matches(front).count();
                // (`host.rs`: the one in `HostList::barrier` itself, twice.)
                let allowed = if file == "host.rs" && front.starts_with("self.list.") { 2 } else if file == "resource.rs" && front.starts_with("list.list.") { 6 } else { 0 };
                assert!(found <= allowed, "{file}: {front} {found} times records a barrier without HostList::barrier");
            }
        }
        let draw = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/draw.rs")).unwrap();
        assert!(!draw.contains("l.SetGraphicsRoot"), "graphics roots go through list.gfx()");
    }

    fn regex_like() -> Vec<String> {
        let mut calls: Vec<String> = ["DrawInstanced", "DrawIndexedInstanced", "ClearRenderTargetView", "ClearDepthStencilView", "ResolveSubresource", "DispatchMesh", "BeginRenderPass"]
            .into_iter()
            .map(String::from)
            .collect();
        for family in ["IASet", "OMSet", "RSSet", "SetGraphicsRoot"] {
            for tail in ["PrimitiveTopology", "VertexBuffers", "IndexBuffer", "RenderTargets", "BlendFactor", "StencilRef", "DepthBounds", "Viewports", "ScissorRects", "Signature", "DescriptorTable", "32BitConstants", "32BitConstant", "ConstantBufferView", "ShaderResourceView", "UnorderedAccessView"] {
                calls.push(format!("{family}{tail}("));
            }
        }
        calls.iter_mut().for_each(|c| {
            if !c.ends_with('(') {
                c.push('(');
            }
        });
        calls
    }

    /// The files that record drawing commands (draws, clears of targets,
    /// resolves, output-merger, input-assembler and rasterizer calls) into a
    /// host list have been read: each is a title call guarded by the test
    /// above, or records into a direct list of ours. A new file that does
    /// fails here until it is read.
    #[test]
    fn files_that_record_drawing_commands_are_the_audited_ones() {
        const AUDITED: [&str; 9] = [
            "compose.rs",           // the present's own direct list
            "draw.rs",              // behind the title's draws and clears (guarded in list.rs)
            "host.rs",              // plane pass: the list behind a compute list; present passes
            "indirect.rs",          // lists of ours
            "indirect/bench.rs",    // lists of ours
            "list.rs",              // the title's calls, guarded
            "pipeline/host.rs",     // a pipeline's own test list
            "replay/play.rs",       // lists of ours
            "resource.rs",          // lists of ours
        ];
        const CALLS: [&str; 13] = [
            ".DrawInstanced(", ".DrawIndexedInstanced(", ".ClearRenderTargetView(", ".ClearDepthStencilView(",
            ".OMSetRenderTargets(", ".ResolveSubresource(", ".ResolveSubresourceRegion(", ".DispatchMesh(",
            ".IASetPrimitiveTopology(", ".IASetVertexBuffers(", ".IASetIndexBuffer(", ".RSSetViewports(", ".RSSetScissorRects(",
        ];
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    walk(&path, out);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    out.push(path);
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        walk(&root, &mut files);
        for file in files {
            let name = file.strip_prefix(&root).unwrap().to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
            let source = std::fs::read_to_string(&file).unwrap();
            if name != "host/queues.rs" && CALLS.iter().any(|c| source.contains(c)) {
                assert!(AUDITED.contains(&name.as_str()), "{name} records drawing commands: read it for compute lists, then list it");
            }
        }
    }

    #[test]
    fn calls_to_a_queue_are_split_at_the_cuts() {
        assert_eq!(split_at(5, &[]), vec![0, 5]);
        assert_eq!(split_at(5, &[2, 4]), vec![0, 2, 4, 5]);
        assert_eq!(split_at(5, &[0, 5, 9]), vec![0, 5]);
    }
}
