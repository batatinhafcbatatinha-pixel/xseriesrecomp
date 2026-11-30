//! One budget for everything the card's memory holds (`VICTORY_TEXTURES=2`).
//!
//! Three classes share the card: textures (pool blocks and committed host
//! copies), card sides of title buffers (`VICTORY_CARD_BUFFERS_MB`) and card
//! sides of windows of title memory (`VICTORY_CARD_WINDOWS_MB`, heat). Each
//! used to have its own limit and none knew of the others; the system's
//! memory manager then moved whatever it liked to the PC's memory when the
//! process went over its budget.
//!
//! This module owns the decision. Once a second ([`pass`], from the
//! submitting thread's sweep) it reads the card's budget and use (DXGI),
//! each class's bytes and its recent use (texture uses and sightings, window
//! binds, buffer copies' sends: [`note_use`]), and [`plan`] says how many
//! bytes each class gives up: when the card is over the line, the class with
//! the lowest use per byte yields first, down to a lower line. What a class
//! does with it:
//! - textures: the idlest ones (oldest use, not reached by the GPU lately)
//!   up to the asked bytes get the lowest residency priority, the others the
//!   normal one (nothing is evicted and nothing becomes unreachable);
//! - windows: while the class yields, no new window goes to the card
//!   ([`admits`]) and the coldest ones on it are let go ([`shed`], used by
//!   the heat sweep);
//! - buffer copies: no new one is taken while the class yields ([`admits`]).
//!
//! Without the switch the old per-class limits apply unchanged. The line in
//! the log, once a second: "VRAM budget".

use std::sync::atomic::{AtomicU64, Ordering::Relaxed, Ordering::SeqCst};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Pageable;
use windows::core::Interface;

/// Whether the budget owner decides (`VICTORY_TEXTURES=2`; the switch of
/// the texture lifecycle: dirty-region uploads and this budget).
pub(crate) fn on() -> bool {
    textures_level() >= 2 || crate::usage::on()
}

/// `VICTORY_TEXTURES` (0, the default: as before; 2: dirty-region uploads
/// and the one budget).
pub(crate) fn textures_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_TEXTURES").ok().and_then(|v| v.trim().parse::<u8>().ok()).unwrap_or(0))
}

/// What holds card memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Class {
    Texture = 0,
    Buffer = 1,
    Window = 2,
}

const CLASSES: [Class; 3] = [Class::Texture, Class::Buffer, Class::Window];

/// A class's bytes on the card, the part of them that can be given up, and
/// its uses since the last pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct State {
    pub(crate) bytes: u64,
    pub(crate) yieldable: u64,
    pub(crate) uses: u64,
}

/// Percent of the budget the card may be filled to before a class yields,
/// and the percent it is brought down to once one does.
const HIGH: u64 = 92;
const LOW: u64 = 85;

/// How many bytes each class gives up: `used` bytes of `budget` are in use
/// by everything (the classes and what is not counted in them: swap chains,
/// our own working buffers). Over [`HIGH`] percent (or already yielding and
/// not yet under [`LOW`]) the excess over [`LOW`] is taken from the classes
/// in order of use per byte, the lowest first, each up to its `yieldable`.
pub(crate) fn plan(budget: u64, used: u64, yielding: bool, classes: &[State; 3]) -> [u64; 3] {
    let mut out = [0u64; 3];
    if budget == 0 {
        return out;
    }
    let high = budget / 100 * HIGH;
    let low = budget / 100 * LOW;
    if used <= if yielding { low } else { high } {
        return out;
    }
    let mut need = used - low;
    let mut order = [0usize, 1, 2];
    // Uses per MiB, in thousandths: integers keep the order exact.
    let density = |c: &State| (c.uses as u128 * (1000u128 << 20) / u128::from(c.bytes.max(1))) as u64;
    order.sort_by_key(|&i| density(&classes[i]));
    for i in order {
        let take = classes[i].yieldable.min(classes[i].bytes).min(need);
        out[i] = take;
        need -= take;
        if need == 0 {
            break;
        }
    }
    out
}

/// Whether a class may take `size` more bytes of a card of `budget` with
/// `used` in use, while the class is asked to give up `shed` bytes: not while
/// it yields, and not past [`HIGH`] percent.
pub(crate) fn admits_with(budget: u64, used: u64, size: u64, shed: u64) -> bool {
    shed == 0 && used.saturating_add(size) <= budget / 100 * HIGH
}

struct Books {
    shed: [u64; 3],
    yielding: bool,
}

static BOOKS: Mutex<Books> = Mutex::new(Books { shed: [0; 3], yielding: false });

fn books() -> std::sync::MutexGuard<'static, Books> {
    BOOKS.lock().unwrap_or_else(|e| e.into_inner())
}

static USES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// `n` uses of class `class` (a window bound by a draw, a buffer copy sent
/// up, a texture sighted): counted for the next pass.
pub(crate) fn note_use(class: Class, n: u64) {
    if on() {
        USES[class as usize].fetch_add(n, Relaxed);
    }
}

/// Bytes the class is asked to give up now (0 without the switch).
pub(crate) fn shed(class: Class) -> u64 {
    if !on() {
        return 0;
    }
    books().shed[class as usize]
}

/// Whether the class may take `size` more bytes of the card (true without
/// the switch: the class's own rules apply).
pub(crate) fn admits(class: Class, size: u64) -> bool {
    if !on() {
        return true;
    }
    let Some([budget, used, ..]) = crate::host::host().and_then(|h| h.video_memory()) else {
        return true;
    };
    // Buffer copies cannot give anything up, but they do not grow while
    // another class has to.
    let asked = if class == Class::Texture { shed(class) } else { books().shed.iter().sum() };
    admits_with(budget, used, size, asked)
}

/// A last use (frame, `crate::frame::current`) of memory the budget knows.
struct Marks {
    touched: AtomicU64,
    /// Frames it was used in since `crate::usage` last took them.
    frames: AtomicU64,
}

impl Marks {
    fn new() -> Marks {
        Marks { touched: AtomicU64::new(crate::frame::current()), frames: AtomicU64::new(0) }
    }
}

/// What a block of the texture pool carries.
pub(crate) struct BlockMark(Marks);

impl Default for BlockMark {
    fn default() -> Self {
        BlockMark(Marks::new())
    }
}

impl BlockMark {
    /// The frame of the block's last use.
    pub(crate) fn stamp(&self) -> u64 {
        self.0.touched.load(SeqCst)
    }

    /// The frames it was used in since the last time this was asked.
    pub(crate) fn take_frames(&self) -> u64 {
        self.0.frames.swap(0, Relaxed)
    }
}

/// What a host texture carries: its own mark, or its block's.
pub(crate) struct Mark {
    own: Marks,
    block: Option<Arc<BlockMark>>,
}

impl Mark {
    pub(crate) fn new(block: Option<Arc<BlockMark>>) -> Mark {
        Mark { own: Marks::new(), block }
    }

    fn marks(&self) -> &Marks {
        self.block.as_ref().map_or(&self.own, |b| &b.0)
    }

    /// The frame of its last use (of a texture in a block, the block's).
    pub(crate) fn stamp(&self) -> u64 {
        self.marks().touched.load(SeqCst)
    }

    pub(crate) fn block(&self) -> Option<&Arc<BlockMark>> {
        self.block.as_ref()
    }

    /// The frames it was used in since the last time this was asked (of a
    /// texture in a block, the block's).
    pub(crate) fn take_frames(&self) -> u64 {
        self.marks().frames.swap(0, Relaxed)
    }
}

/// A use of host texture `host` (`crate::resource` `hosted`): stamped.
pub(crate) fn touch(host: &Arc<crate::resource::HostTexture>) {
    if !on() {
        return;
    }
    let m = host.vram.marks();
    let frame = crate::frame::current();
    if m.touched.load(SeqCst) != frame {
        m.touched.store(frame, SeqCst);
        m.frames.fetch_add(1, Relaxed);
    }
    // `VICTORY_RESIDENCY=1`: evicted, it is made resident before this use
    // is recorded.
    crate::usage::resident(&host.texture, host.serial);
}

/// Frames a texture is unused before it counts as idle
/// (`VICTORY_VRAM_PRIORITY_FRAMES`, 60).
pub(crate) fn idle_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_VRAM_PRIORITY_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(60).max(2)
    })
}

/// Once a second, before a submission starts, by the thread that submits
/// (`crate::host` `sweep`).
pub(crate) fn pass() {
    if !on() {
        return;
    }
    let Some(host) = crate::host::host() else {
        return;
    };
    let Some([budget, used, ..]) = host.video_memory() else {
        return;
    };
    crate::texture::dirty_line();
    let scan = scan_textures();
    let [buffers, windows] = crate::shadow::budget_books();
    let mut classes = [scan.state, buffers, windows];
    for c in CLASSES {
        classes[c as usize].uses += USES[c as usize].swap(0, Relaxed);
    }
    let (shed, yielding) = {
        let mut b = books();
        let shed = plan(budget, used, b.yielding, &classes);
        b.yielding = shed.iter().any(|&s| s > 0);
        b.shed = shed;
        (shed, b.yielding)
    };
    // `VICTORY_RESIDENCY=1` gives every card resource its priority instead.
    if crate::usage::on() {
        crate::usage::pass(&host.device, budget, used);
    } else {
        apply_priorities(&host.device, scan, shed[Class::Texture as usize]);
    }
    let mb = |b: u64| b >> 20;
    tracing::info!(
        "VRAM budget (VICTORY_TEXTURES=2): card {} of {} MB ({}%), {}; textures {} MB (idle {} MB, {} used), buffer copies {} MB ({} sends), windows {} MB ({} binds); \
         asked to give up: textures {} MB, buffers {} MB, windows {} MB",
        mb(used),
        mb(budget),
        used * 100 / budget.max(1),
        if yielding { "yielding" } else { "within the line" },
        mb(classes[0].bytes),
        mb(classes[0].yieldable),
        classes[0].uses,
        mb(classes[1].bytes),
        classes[1].uses,
        mb(classes[2].bytes),
        classes[2].uses,
        mb(shed[0]),
        mb(shed[1]),
        mb(shed[2]),
    );
}

/// One block or texture the scan found: last use, bytes, idle, key, memory.
struct Found {
    stamp: u64,
    bytes: u64,
    idle: bool,
    key: usize,
    pageable: Option<ID3D12Pageable>,
}

/// What the scan of textures found.
struct Scan {
    state: State,
    all: Vec<Found>,
}

/// The card's textures: pool blocks and host copies of their own. One is
/// idle if nothing used it for [`idle_frames`] frames and, with
/// `VICTORY_TEXTURE_USE=2`, no slot showing it was seen reached by the GPU
/// lately ([`crate::feedback::window`]); of a block, one piece reached keeps
/// it all.
fn scan_textures() -> Scan {
    let Some(host) = crate::host::host() else {
        return Scan { state: State::default(), all: Vec::new() };
    };
    let frame = crate::frame::current();
    let cutoff = frame.saturating_sub(idle_frames());
    let own = crate::resource::priority_scan();
    let blocks = crate::pool::blocks_for_priority();
    let busy: std::collections::HashSet<usize> = if crate::feedback::residency_uses_it() && crate::feedback::observing() {
        let members = crate::resource::block_members();
        let raws: std::collections::HashSet<usize> =
            own.iter().map(|(t, _)| t.as_raw() as usize).chain(members.iter().map(|m| m.1)).collect();
        let busy = crate::descriptor::gpu_busy(&raws, frame);
        let busy_blocks: Vec<usize> = members.iter().filter(|m| busy.contains(&m.1)).map(|m| m.0).collect();
        busy.into_iter().chain(busy_blocks).collect()
    } else {
        Default::default()
    };
    let mut all = Vec::new();
    let mut state = State::default();
    let mut add = |stamp: u64, bytes: u64, busy: bool, key: usize, pageable: Option<ID3D12Pageable>| {
        let idle = stamp <= cutoff && !busy;
        state.bytes += bytes;
        if idle {
            state.yieldable += bytes;
        } else {
            state.uses += 1;
        }
        all.push(Found { stamp, bytes, idle, key, pageable });
    };
    for (heap, mark) in blocks {
        let busy = busy.contains(&(Arc::as_ptr(&mark) as usize));
        add(mark.stamp(), 64 << 20, busy, heap.as_raw() as usize, heap.cast().ok());
    }
    for (texture, stamp) in own {
        // SAFETY: a plain query of a live resource.
        let bytes = unsafe { host.device.GetResourceAllocationInfo(0, &[texture.GetDesc()]).SizeInBytes };
        add(stamp, bytes, busy.contains(&(texture.as_raw() as usize)), texture.as_raw() as usize, texture.cast().ok());
    }
    Scan { state, all }
}

/// What each pageable was last given (true: the lowest), by its pointer.
static PRIORITIES: Mutex<Option<std::collections::HashMap<usize, bool>>> = Mutex::new(None);

/// Which of the idle `(stamp, bytes, key)` get the lowest priority to cover
/// `want` bytes: the oldest first; none when nothing is asked.
pub(crate) fn lowest(idle: &mut [(u64, u64, usize)], want: u64) -> Vec<usize> {
    idle.sort_by_key(|&(stamp, bytes, key)| (stamp, std::cmp::Reverse(bytes), key));
    let mut out = Vec::new();
    let mut sum = 0;
    for &(_, bytes, key) in idle.iter() {
        if sum >= want {
            break;
        }
        sum += bytes;
        out.push(key);
    }
    out
}

fn apply_priorities(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device, scan: Scan, want: u64) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Ok(device) = device.cast::<ID3D12Device1>() else {
        return;
    };
    let mut idle: Vec<(u64, u64, usize)> = scan.all.iter().filter(|f| f.idle).map(|f| (f.stamp, f.bytes, f.key)).collect();
    let low: std::collections::HashSet<usize> = lowest(&mut idle, want).into_iter().collect();
    let mut lowered: Vec<Option<ID3D12Pageable>> = Vec::new();
    let mut raised: Vec<Option<ID3D12Pageable>> = Vec::new();
    let mut guard = PRIORITIES.lock().unwrap_or_else(|e| e.into_inner());
    let known = guard.get_or_insert_with(std::collections::HashMap::new);
    let mut seen = std::collections::HashSet::new();
    for f in scan.all {
        seen.insert(f.key);
        let is_low = low.contains(&f.key);
        if known.get(&f.key) != Some(&is_low) {
            // A first look at a normal one needs no call.
            if known.insert(f.key, is_low).is_none() && !is_low {
                continue;
            }
            if is_low { lowered.push(f.pageable) } else { raised.push(f.pageable) }
        }
    }
    known.retain(|k, _| seen.contains(k));
    drop(guard);
    for (set, priority) in [(lowered, D3D12_RESIDENCY_PRIORITY_MINIMUM), (raised, D3D12_RESIDENCY_PRIORITY_NORMAL)] {
        let set: Vec<Option<ID3D12Pageable>> = set.into_iter().filter(Option::is_some).collect();
        if set.is_empty() {
            continue;
        }
        let priorities = vec![priority; set.len()];
        // SAFETY: live pageables and as many priorities.
        if let Err(e) = unsafe { device.SetResidencyPriority(set.len() as u32, set.as_ptr(), priorities.as_ptr()) } {
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| tracing::warn!(error = %e, "residency priorities refused"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;
    fn st(bytes: u64, yieldable: u64, uses: u64) -> State {
        State { bytes, yieldable, uses }
    }

    #[test]
    fn under_the_line_nothing_yields() {
        let c = [st(4 * GB, GB, 10), st(GB, GB, 1), st(GB, GB, 1)];
        assert_eq!(plan(8 * GB, 6 * GB, false, &c), [0, 0, 0]);
    }

    #[test]
    fn the_lowest_use_per_byte_yields_first() {
        let c = [st(4 * GB, 2 * GB, 4000), st(GB, GB, 10), st(GB, GB, 5000)];
        let used = 15 * GB / 2;
        let need = used - 8 * GB / 100 * 85;
        let out = plan(8 * GB, used, false, &c);
        assert_eq!(out, [0, need.min(GB), 0]);
    }

    #[test]
    fn what_the_first_cannot_give_comes_from_the_next() {
        let c = [st(4 * GB, 4 * GB, 100), st(GB / 4, GB / 4, 1), st(GB, GB, 1000)];
        let out = plan(8 * GB, 8 * GB, false, &c);
        let need = 8 * GB - 8 * GB / 100 * 85;
        assert_eq!(out[1], GB / 4);
        assert_eq!(out[0], need - GB / 4);
        assert_eq!(out[2], 0);
    }

    #[test]
    fn a_class_gives_no_more_than_it_can() {
        let c = [st(GB, 0, 0), st(GB, 100, 0), st(GB, 0, 0)];
        assert_eq!(plan(8 * GB, 8 * GB, false, &c), [0, 100, 0]);
    }

    #[test]
    fn yielding_goes_on_until_under_the_low_line() {
        let c = [st(4 * GB, 4 * GB, 1), st(GB, GB, 1), st(GB, GB, 1)];
        let used = 8 * GB / 100 * 90;
        assert_eq!(plan(8 * GB, used, false, &c), [0, 0, 0]);
        assert!(plan(8 * GB, used, true, &c).iter().sum::<u64>() > 0);
        assert_eq!(plan(8 * GB, 8 * GB / 100 * 84, true, &c), [0, 0, 0]);
    }

    #[test]
    fn no_budget_no_plan() {
        assert_eq!(plan(0, GB, false, &[State::default(); 3]), [0, 0, 0]);
    }

    #[test]
    fn growth_is_refused_while_yielding_or_past_the_line() {
        assert!(admits_with(8 * GB, 4 * GB, GB, 0));
        assert!(!admits_with(8 * GB, 4 * GB, GB, 1));
        assert!(!admits_with(8 * GB, 7 * GB, GB, 0));
    }

    #[test]
    fn the_oldest_idle_get_the_lowest_priority_up_to_the_ask() {
        let mut idle = vec![(50, 64, 1), (10, 64, 2), (30, 64, 3)];
        assert_eq!(lowest(&mut idle, 100), vec![2, 3]);
        assert!(lowest(&mut idle, 0).is_empty());
        assert_eq!(lowest(&mut idle, 10_000), vec![2, 3, 1]);
    }
}
