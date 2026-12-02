//! One residency system driven by how often and how much the GPU uses each
//! resource (`VICTORY_RESIDENCY=1`).
//!
//! `VICTORY_RESIDENCY` (read once; xseriesrecomp RUNTIME-SWITCHES style):
//! unset or `0` keeps the separate pieces as they are (`VICTORY_TEXTURES=2`'s
//! budget priorities, `VICTORY_CARD_LIFE=1`'s tiers, the sweep's idle times);
//! `1` turns on the one VRAM budget (`crate::budget`) and the card copy life
//! (`crate::cardlife`) and replaces where they overlap:
//!
//! 1. Usage. One record per card resource ([`Record`]): the last frame it
//!    was used in, and decayed averages of its uses per frame and bytes used
//!    per frame. Host textures with memory of their own and pool blocks take
//!    their uses from the frames the host recorded them in
//!    (`crate::budget::touch`) and from the view heap slots the GPU was seen
//!    to reach (`crate::feedback`, `VICTORY_TEXTURE_USE=2`: counted a frame
//!    at a time here, [`note_seen_slots`], and mapped to resources once a
//!    second); card copies of title buffers from the frames they were bound
//!    in and the bytes sent up to them. Windows of title memory stay a class
//!    of the budget (their heat sweep).
//! 2. Residency. Once a second ([`pass`], from `crate::budget::pass`) every
//!    record is ranked by its uses per frame times bytes used per frame, per
//!    byte ([`Record::score`]); the top ones that fit the line of the DXGI
//!    budget ([`line`]) get the normal priority (high when used in this frame
//!    or the last), the rest the low one ([`rank`]). While the card is over
//!    the budget's line, the coldest low host textures that no list and no
//!    descriptor slot holds and whose last use every finished submission
//!    covers ([`may_evict`]) are evicted (`ID3D12Device::Evict`, contents
//!    kept); pool blocks and card copies only lose priority. An evicted
//!    texture is made resident again at its next use, before the list that
//!    names it is closed ([`resident`], from `crate::budget::touch`, which
//!    every recording and every view of a host texture goes through): a
//!    resource a list references is never left evicted at execution.
//! 3. Disposal and reuse. While the card is over the line, a host copy of a
//!    texture the title fills that the GPU was not seen to reach and nothing
//!    recorded for [`idle_frames`] frames and at least a second, with no
//!    view in a table a draw showed lately, is let go
//!    (`crate::resource::let_go_idle` and its slot eviction, with these
//!    times); its piece goes back to its pool block's free ranges, and the
//!    next use makes and uploads it again. Pieces are then taken best fit by
//!    size class ([`class_fit`]) instead of first fit.
//! 4. Physical sharing. A view the title placed in the memory of a texture
//!    the host writes (`crate::resource::alias_of`) in a format the host can
//!    view that texture in ([`share_format`]: the same format, or one of its
//!    family where the host casts fully typed formats or the texture is
//!    typeless) is made a view of that texture itself ([`shared`]): one
//!    allocation, no copy through a buffer at every use. Formats of another
//!    family keep the copy (`crate::texture::alias`), except under
//!    `VICTORY_ALIAS_VIEW=1` ([`alias_view`]), which also shares without
//!    `VICTORY_RESIDENCY` and across families for textures made castable. Buffer views of the same
//!    range already share one copy (`crate::shadow`, by address).
//!
//! The line in the log, once a second: "residency (VICTORY_RESIDENCY=1)".

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

/// Whether the switch is on (`VICTORY_RESIDENCY=1`; read once).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENCY").is_some_and(|v| v == "1"))
}

/// Frames a texture is unused before it may be let go or evicted
/// (`VICTORY_RESIDENCY_IDLE_FRAMES`, 120, at least 2); always with
/// [`IDLE_MS`] too.
pub(crate) fn idle_frames() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_RESIDENCY_IDLE_FRAMES").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(120).max(2)
    })
}

/// Milliseconds a texture is unused before it may be let go.
pub(crate) const IDLE_MS: u64 = 1000;

/// Percent of the DXGI budget the ranked resources may fill, and the percent
/// the card is brought down to once it is over that (as `crate::budget`).
pub(crate) const HIGH: u64 = 92;
pub(crate) const LOW: u64 = 85;

/// Weight the last average keeps at each pass (once a second).
const KEEP: f64 = 0.5;

/// What the system knows of one resource.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Record {
    /// The last frame it was used in.
    pub(crate) last_frame: u64,
    /// Its bytes on the card.
    pub(crate) size: u64,
    /// Uses per frame and bytes used per frame, decayed averages.
    pub(crate) uses: f64,
    pub(crate) bytes: f64,
}

impl Record {
    /// Folds in a period of `frames` frames in which it was used `uses`
    /// times, `bytes` in all, the last time in frame `last` (0: not at all).
    pub(crate) fn fold(&mut self, frames: u64, uses: u64, bytes: u64, last: u64, size: u64) {
        let f = frames.max(1) as f64;
        self.uses = self.uses * KEEP + uses as f64 / f * (1.0 - KEEP);
        self.bytes = self.bytes * KEEP + bytes as f64 / f * (1.0 - KEEP);
        self.last_frame = self.last_frame.max(last);
        self.size = size;
    }

    /// Uses per frame times bytes used per frame, per byte it holds.
    pub(crate) fn score(&self) -> f64 {
        self.uses * self.bytes / self.size.max(1) as f64
    }
}

/// A residency priority class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Place {
    High,
    Normal,
    Low,
}

/// The ranking order: the highest score first; among equals the most
/// recently used, then the smaller, then by key (a total order).
fn hotter(a: &(usize, Record), b: &(usize, Record)) -> std::cmp::Ordering {
    b.1.score()
        .total_cmp(&a.1.score())
        .then(b.1.last_frame.cmp(&a.1.last_frame))
        .then(a.1.size.cmp(&b.1.size))
        .then(a.0.cmp(&b.0))
}

/// Each `(key, record)`'s place at `frame` with `line` bytes for them: in
/// order of [`Record::score`], as many as fit under the line keep the normal
/// priority (high if used in this frame or the last); from the first that
/// does not fit on, all are low.
pub(crate) fn rank(all: &[(usize, Record)], line: u64, frame: u64) -> Vec<(usize, Place)> {
    let mut order: Vec<&(usize, Record)> = all.iter().collect();
    order.sort_by(|a, b| hotter(a, b));
    let mut sum = 0u64;
    let mut full = false;
    order
        .into_iter()
        .map(|&(key, r)| {
            full = full || sum.saturating_add(r.size) > line;
            if full {
                return (key, Place::Low);
            }
            sum += r.size;
            (key, if frame.saturating_sub(r.last_frame) <= 1 { Place::High } else { Place::Normal })
        })
        .collect()
}

/// The bytes the ranked resources may hold: [`HIGH`] percent of `budget`
/// less what the card holds that is not ranked (`used` less `ranked`).
pub(crate) fn line(budget: u64, used: u64, ranked: u64) -> u64 {
    (budget / 100 * HIGH).saturating_sub(used.saturating_sub(ranked))
}

/// How many bytes to give up: none until `used` passes [`HIGH`] percent of
/// `budget` (or, `over` already, while it is above [`LOW`]); then down to
/// [`LOW`].
pub(crate) fn excess(budget: u64, used: u64, over: bool) -> u64 {
    if budget == 0 || used <= budget / 100 * if over { LOW } else { HIGH } {
        return 0;
    }
    used - budget / 100 * LOW
}

/// What says whether a resource may be evicted now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Hold {
    /// A list (recorded or running) or a descriptor slot holds it.
    pub(crate) held: bool,
    /// The frame of its last use by the host or the GPU.
    pub(crate) last_use: u64,
    /// Its memory is a placed heap (a pool block): priority only.
    pub(crate) heap: bool,
}

/// Whether a resource may be evicted at `frame`: nothing holds it, every
/// submission up to its last use has finished (`finished` is the newest
/// frame all of whose submissions have), it is not a placed heap's, and it
/// has been unused for `idle` frames.
pub(crate) fn may_evict(h: &Hold, finished: u64, frame: u64, idle: u64) -> bool {
    !h.held && !h.heap && h.last_use < finished && frame.saturating_sub(h.last_use) >= idle
}

/// The newest frame all of whose submissions have finished: `ring` holds
/// (frame, submissions begun or queued by then) samples, oldest first, and
/// `finished` is the newest submission all before which have finished. A
/// sample taken in frame `f` covers every frame before `f`. 0 if none is.
pub(crate) fn finished_frame(ring: &VecDeque<(u64, u64)>, finished: u64) -> u64 {
    ring.iter().rev().find(|&&(_, begun)| begun <= finished).map_or(0, |&(frame, _)| frame.saturating_sub(1))
}

/// Which of the low ones go to give up `need` bytes: of `all` (key, record,
/// place, may be evicted) the low ones that may be evicted, the lowest score
/// first, the least recently used first among equals, then the bigger.
pub(crate) fn victims(all: &[(usize, Record, Place, bool)], need: u64) -> Vec<usize> {
    if need == 0 {
        return Vec::new();
    }
    let mut can: Vec<&(usize, Record, Place, bool)> = all.iter().filter(|e| e.2 == Place::Low && e.3).collect();
    can.sort_by(|a, b| {
        a.1.score()
            .total_cmp(&b.1.score())
            .then(a.1.last_frame.cmp(&b.1.last_frame))
            .then(b.1.size.cmp(&a.1.size))
            .then(a.0.cmp(&b.0))
    });
    let mut out = Vec::new();
    let mut sum = 0u64;
    for e in can {
        if sum >= need {
            break;
        }
        sum += e.1.size;
        out.push(e.0);
    }
    out
}

/// The evicted resources, by key and the serial that tells host copies
/// that had one address apart.
#[derive(Default)]
pub(crate) struct Evicted {
    set: HashSet<(usize, u64)>,
}

impl Evicted {
    /// Notes `key` evicted.
    pub(crate) fn evict(&mut self, key: (usize, u64)) {
        self.set.insert(key);
    }

    /// A use of `key`: true if it was evicted (it must be made resident now,
    /// before the use is recorded); it is not evicted any more.
    pub(crate) fn used(&mut self, key: (usize, u64)) -> bool {
        self.set.remove(&key)
    }

    /// Forgets those not in `live` (released): nothing to make resident.
    pub(crate) fn keep_only(&mut self, live: &HashSet<(usize, u64)>) {
        self.set.retain(|k| live.contains(k));
    }

    pub(crate) fn len(&self) -> usize {
        self.set.len()
    }

    pub(crate) fn contains(&self, key: (usize, u64)) -> bool {
        self.set.contains(&key)
    }
}

/// The size class of `bytes`: the power of two it rounds up to, as its
/// exponent.
pub(crate) fn class_of(bytes: u64) -> u32 {
    bytes.max(1).checked_next_power_of_two().map_or(64, u64::trailing_zeros)
}

/// How well a free range of `size` bytes at `start` holds `len` bytes at a
/// multiple of `align`: `None` if it does not; lower is better (its size
/// class first, then its size, then its start: the smallest class that
/// holds it, best fit inside it).
pub(crate) fn class_fit(start: u64, size: u64, len: u64, align: u64) -> Option<(u32, u64, u64)> {
    let at = start.checked_next_multiple_of(align.max(1))?;
    (at.checked_add(len)? <= start + size).then(|| (class_of(size), size, start))
}

/// Physical sharing: the format a view in title format `view` (the host's
/// format for it) takes as a view of a host texture of format `own`, so that
/// both are one allocation; `None` keeps the copy. The same format shares;
/// another of the same family does where the texture is typeless or the host
/// casts fully typed formats (`CastingFullyTypedFormatSupported`); any other
/// does not.
/// `castable`: the texture was made with [`castable_formats`] of its format
/// (`VICTORY_ALIAS_VIEW=1`), so a view in any of them shares too.
pub(crate) fn share_format(own: u32, view: u32, cast_fully_typed: bool, castable: bool) -> Option<u32> {
    use crate::resource::family;
    if view == 0 || own == 0 {
        return None;
    }
    if view == own {
        return Some(own);
    }
    let typeless = family(own) == own && family(own + 1) == own;
    if family(view) == family(own) && (typeless || cast_fully_typed) {
        return Some(view);
    }
    (castable && castable_formats(own).contains(&view)).then_some(view)
}

/// `VICTORY_ALIAS_VIEW` (read once; xseriesrecomp RUNTIME-SWITCHES style):
/// unset or `0` keeps the copy through a buffer (`crate::texture::alias`)
/// at every read of a view the title placed in the memory of a texture the
/// host writes, in another format (outside `VICTORY_RESIDENCY=1`'s sharing
/// within a family); `1` makes such views views of that texture itself,
/// within a family and, where the host has relaxed format casting
/// (`RelaxedFormatCastingSupported`), across families too: one-channel
/// 32-bit textures shaders write (unordered access, also targets, not depth) are
/// made with the list of fully typed 32-bit formats they may be viewed in
/// ([`castable_formats`]; R32_UINT written by compute and read as
/// R9G9B9E5). No copy, no buffer, the same bits read.
pub(crate) fn alias_view() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_ALIAS_VIEW").is_some_and(|v| v == "1"))
}

/// The fully typed formats of 32-bit single texels a texture of format
/// `own` is made castable to under `VICTORY_ALIAS_VIEW=1`. Only one-channel
/// 32-bit textures (R32_FLOAT, R32_UINT, R32_SINT) get them: shaders write
/// those in place of packed formats they cannot store to (R9G9B9E5 read
/// through a view of another format), and every alias copy measured was one
/// (run 653: all R32_UINT read as R9G9B9E5). Any other format gets none: a
/// castable list on every 32-bit target (colour targets included) cost
/// memory (runs 659-668: +0.2 GB private, +0.1-0.2 GB on the card) for
/// views that never come. Depth, typeless, console-only and the XR-bias
/// format are never in the list.
pub(crate) fn castable_formats(own: u32) -> Vec<u32> {
    use crate::resource::{element, family};
    let typed32 = |f: u32| {
        let typeless = family(f) == f && family(f + 1) == f;
        f <= 115 && element(f) == Some((4, 1)) && !typeless && !matches!(f, 40 | 45 | 46 | 47 | 89)
    };
    if !matches!(own, 41..=43) {
        return Vec::new();
    }
    (1..=115).filter(|&f| typed32(f)).collect()
}

// The parts that need the host.

/// GPU sightings of view heap slots since the last pass: for each slot, the
/// frames it was seen in, and the frames read back.
static SEEN: Mutex<(Vec<u16>, u64)> = Mutex::new((Vec::new(), 0));

/// From `crate::feedback`, once a frame: the slots the GPU was seen to reach.
pub(crate) fn note_seen_slots(slots: &[u32]) {
    if !on() {
        return;
    }
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let (counts, frames) = &mut *seen;
    *frames += 1;
    for &s in slots {
        let s = s as usize;
        if s >= counts.len() {
            counts.resize(s + 1, 0);
        }
        counts[s] = counts[s].saturating_add(1);
    }
}

struct Books {
    records: HashMap<usize, Record>,
    /// The frame of the last pass.
    frame: u64,
    over: bool,
    /// (frame, submissions begun or queued) once a pass, two minutes.
    ring: VecDeque<(u64, u64)>,
    /// What each pageable was last given, by key.
    given: HashMap<usize, Place>,
}

static BOOKS: Mutex<Option<Books>> = Mutex::new(None);
static EVICTED: Mutex<Option<Evicted>> = Mutex::new(None);
/// How many are evicted (a use looks at the set only when some are).
static EVICTED_COUNT: AtomicU64 = AtomicU64::new(0);
/// Since the start: evicted, their bytes, made resident again, failures.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
/// Bytes over the line at the last pass (what disposal may give up).
static OVER_BY: AtomicU64 = AtomicU64::new(0);

/// Bytes the card is over the line by, as of the last pass (0: within it).
pub(crate) fn over_by() -> u64 {
    if on() { OVER_BY.load(Relaxed) } else { 0 }
}

/// A use of the host texture `texture` (serial `serial`) about to be
/// recorded or viewed: if it was evicted it is made resident first, at
/// once (`MakeResident` returns when it is).
pub(crate) fn resident(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, serial: u64) {
    use windows::Win32::Graphics::Direct3D12::ID3D12Pageable;
    use windows::core::Interface;
    if EVICTED_COUNT.load(Relaxed) == 0 {
        return;
    }
    let key = (texture.as_raw() as usize, serial);
    let mut guard = EVICTED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(evicted) = guard.as_mut() else { return };
    if !evicted.used(key) {
        return;
    }
    EVICTED_COUNT.store(evicted.len() as u64, Relaxed);
    // (Under the lock: a pass does not evict it again meanwhile.)
    let Some(host) = crate::host::host() else { return };
    let pageable: Option<ID3D12Pageable> = texture.cast().ok();
    // SAFETY: a live pageable.
    match unsafe { host.device.MakeResident(&[pageable]) } {
        Ok(()) => {
            COUNTS[2].fetch_add(1, Relaxed);
        }
        Err(e) => {
            COUNTS[3].fetch_add(1, Relaxed);
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| tracing::warn!(error = %e, "residency: MakeResident refused"));
        }
    }
}

/// Evicts host texture `texture` (serial `serial`), called under its
/// lock by `crate::resource::evict_textures` once nothing holds it: true if
/// it was. Its next use makes it resident ([`resident`]).
pub(crate) fn evict_one(texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, serial: u64) -> bool {
    use windows::Win32::Graphics::Direct3D12::ID3D12Pageable;
    use windows::core::Interface;
    let Some(host) = crate::host::host() else { return false };
    let mut guard = EVICTED.lock().unwrap_or_else(|e| e.into_inner());
    let evicted = guard.get_or_insert_with(Evicted::default);
    let pageable: Option<ID3D12Pageable> = texture.cast().ok();
    // SAFETY: a live pageable no list or slot holds, under its texture's
    // lock: a use waits for it, then finds it in the set.
    match unsafe { host.device.Evict(&[pageable]) } {
        Ok(()) => {
            evicted.evict((texture.as_raw() as usize, serial));
            EVICTED_COUNT.store(evicted.len() as u64, Relaxed);
            COUNTS[0].fetch_add(1, Relaxed);
            // SAFETY: a plain query of a live resource.
            let bytes = unsafe { host.device.GetResourceAllocationInfo(0, &[texture.GetDesc()]).SizeInBytes };
            COUNTS[1].fetch_add(bytes, Relaxed);
            true
        }
        Err(e) => {
            COUNTS[3].fetch_add(1, Relaxed);
            static TOLD: std::sync::Once = std::sync::Once::new();
            TOLD.call_once(|| tracing::warn!(error = %e, "residency: Evict refused"));
            false
        }
    }
}

/// One resource the pass looks at.
pub(crate) struct Seen {
    pub(crate) key: usize,
    pub(crate) serial: u64,
    pub(crate) size: u64,
    /// Uses and bytes used since the last pass, and the last frame used.
    pub(crate) uses: u64,
    pub(crate) bytes: u64,
    pub(crate) last: u64,
    pub(crate) hold: Hold,
    pub(crate) pageable: Option<windows::Win32::Graphics::Direct3D12::ID3D12Pageable>,
}

/// From the pass: the frames each host texture (raw pointer) was seen
/// reached by the GPU since the last pass, and how many frames were read
/// back; the counts start again.
fn take_seen() -> (HashMap<usize, u64>, u64) {
    let (counts, frames) = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let frames = std::mem::take(&mut seen.1);
        (std::mem::take(&mut seen.0), frames)
    };
    if frames == 0 {
        return (HashMap::new(), 0);
    }
    (crate::descriptor::seen_resources(&counts), frames)
}

/// Once a second, from `crate::budget::pass` (the thread that submits),
/// with the card's `budget` and `used` bytes: the records are brought up to
/// date, ranked, given their priorities, and the coldest evicted while the
/// card is over the line.
pub(crate) fn pass(device: &windows::Win32::Graphics::Direct3D12::ID3D12Device, budget: u64, used: u64) {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
    if !on() {
        return;
    }
    let frame = crate::frame::current();
    let (gpu, gpu_frames) = take_seen();
    let mut all = crate::resource::residency_scan(&gpu);
    all.extend(crate::shadow::residency_scan());
    let (begun, finished) = crate::host::submissions();
    let mut guard = BOOKS.lock().unwrap_or_else(|e| e.into_inner());
    let books = guard.get_or_insert_with(|| Books {
        records: HashMap::new(),
        frame,
        over: false,
        ring: VecDeque::new(),
        given: HashMap::new(),
    });
    books.ring.push_back((frame, begun + crate::queue::queued()));
    while books.ring.len() > 120 {
        books.ring.pop_front();
    }
    let frames = frame.saturating_sub(books.frame).max(1);
    books.frame = frame;
    let done = finished_frame(&books.ring, finished);
    let mut live = HashSet::new();
    let mut ranked_bytes = 0u64;
    let mut list = Vec::with_capacity(all.len());
    for s in &all {
        let r = books.records.entry(s.key).or_default();
        r.fold(frames, s.uses, s.bytes, s.last, s.size);
        ranked_bytes += s.size;
        live.insert(s.key);
        list.push((s.key, *r));
    }
    books.records.retain(|k, _| live.contains(k));
    let line = line(budget, used, ranked_bytes);
    let need = excess(budget, used, books.over);
    books.over = need > 0;
    OVER_BY.store(need, Relaxed);
    let places: HashMap<usize, Place> = rank(&list, line, frame).into_iter().collect();
    let idle = idle_frames();
    let by_key: HashMap<usize, &Seen> = all.iter().map(|s| (s.key, s)).collect();
    let (looked, held_evicted) = {
        let mut evicted = EVICTED.lock().unwrap_or_else(|e| e.into_inner());
        let evicted = evicted.get_or_insert_with(Evicted::default);
        evicted.keep_only(&all.iter().map(|s| (s.key, s.serial)).collect());
        EVICTED_COUNT.store(evicted.len() as u64, Relaxed);
        let looked: Vec<(usize, Record, Place, bool)> = list
            .iter()
            .map(|&(k, r)| {
                let s = by_key[&k];
                let can = !evicted.contains((k, s.serial)) && may_evict(&s.hold, done, frame, idle);
                (k, r, places[&k], can)
            })
            .collect();
        (looked, evicted.len())
    };
    let out = victims(&looked, need);
    // Priorities: only changes are given (a first look at a normal one needs none).
    let mut change: [Vec<Option<ID3D12Pageable>>; 3] = Default::default();
    let mut bytes = [0u64; 3];
    for s in &all {
        let place = places[&s.key];
        bytes[place as usize] += s.size;
        let was = books.given.insert(s.key, place);
        if was != Some(place) && !(was.is_none() && place == Place::Normal) {
            change[place as usize].push(s.pageable.clone());
        }
    }
    books.given.retain(|k, _| live.contains(k));
    drop(guard);
    if let Ok(device1) = device.cast::<ID3D12Device1>() {
        for (set, priority) in change
            .into_iter()
            .zip([D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_NORMAL, D3D12_RESIDENCY_PRIORITY_LOW])
        {
            let set: Vec<Option<ID3D12Pageable>> = set.into_iter().filter(Option::is_some).collect();
            if set.is_empty() {
                continue;
            }
            let priorities = vec![priority; set.len()];
            // SAFETY: live pageables and as many priorities.
            if let Err(e) = unsafe { device1.SetResidencyPriority(set.len() as u32, set.as_ptr(), priorities.as_ptr()) } {
                static TOLD: std::sync::Once = std::sync::Once::new();
                TOLD.call_once(|| tracing::warn!(error = %e, "residency: priorities refused"));
            }
        }
    }
    // Looked at again under each texture's lock (`crate::resource::evict_textures`).
    let which: HashMap<(usize, u64), u64> = out.iter().map(|k| ((*k, by_key[k].serial), by_key[k].last)).collect();
    let (gone_bytes, gone) = crate::resource::evict_textures(&which);
    let held_evicted = held_evicted + gone as usize;
    let gpu_seen: usize = gpu.len();
    let mb = |b: u64| b >> 20;
    tracing::info!(
        "residency (VICTORY_RESIDENCY=1): card {} of {} MB, {}; {} resources ranked ({} MB, line {} MB): high {} MB, normal {} MB, low {} MB; \
         evicted now {} ({} MB), held evicted {}; GPU-seen textures {} over {} frames; since the start evicted {} ({} MB), made resident again {}, refused {}; \
         all submissions finished up to frame {} of {}; shared alias views used {}",
        mb(used),
        mb(budget),
        if need > 0 { "over the line" } else { "within the line" },
        list.len(),
        mb(ranked_bytes),
        mb(line),
        mb(bytes[0]),
        mb(bytes[1]),
        mb(bytes[2]),
        gone,
        mb(gone_bytes),
        held_evicted,
        gpu_seen,
        gpu_frames,
        COUNTS[0].load(Relaxed),
        mb(COUNTS[1].load(Relaxed)),
        COUNTS[2].load(Relaxed),
        COUNTS[3].load(Relaxed),
        done,
        frame,
        SHARED.load(Relaxed),
    );
}

/// Physical sharing ([`share_format`]): for a view of title texture `this`
/// in host format `view` (`None`: the title gave no description, so the
/// texture's own) that the title placed in the memory of a texture the host
/// writes, that texture (held) and the format a view of its host copy takes;
/// `None` keeps the alias copy (or there is no such texture).
pub(crate) fn shared(this: crate::object::This, view: Option<u32>) -> Option<(crate::resource::Held, u32)> {
    if !on() && !alias_view() {
        return None;
    }
    let source = crate::resource::alias_of(this)?;
    let host = crate::resource::host_resource(source.get())?;
    // SAFETY: a live resource.
    let d = unsafe { host.GetDesc() };
    // (A view of it could not be made: the slot keeps the copy.)
    if d.Flags.0 & windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 != 0 {
        return None;
    }
    let own = d.Format.0 as u32;
    let format = match view {
        Some(view) => share_format(
            own,
            view,
            crate::resource::casting_support().0,
            alias_view() && crate::resource::made_castable(host),
        )?,
        // Without a description the view cannot name another format.
        None => {
            let its = crate::resource::pc_format(crate::resource::texture_format(this)?);
            (its == own).then_some(own)?
        }
    };
    SHARED.fetch_add(1, Relaxed);
    Some((source, format))
}

/// `VICTORY_ALIAS_VIEW=1`: whether the shader view of title texture `this`
/// described by `desc` is a view of the texture the host writes in its memory
/// ([`shared`]): the passes that fill title textures leave it alone (its own
/// host copy is never read, so it is not made, uploaded or staged).
pub(crate) fn shared_view(this: crate::object::This, desc: Option<&[u32; 10]>) -> bool {
    alias_view() && shared(this, desc.map(|d| crate::resource::pc_format(d[0]))).is_some()
}

/// Uses of shared views since the start ([`shared`]: slots made, reads recorded).
static SHARED: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;

    const M: u64 = 1 << 20;

    fn rec(last_frame: u64, size: u64, uses: f64, bytes: f64) -> Record {
        Record { last_frame, size, uses, bytes }
    }

    #[test]
    fn a_record_decays_toward_its_recent_use() {
        let mut r = Record::default();
        r.fold(10, 10, 10 * M, 100, M);
        assert_eq!((r.uses, r.bytes, r.last_frame, r.size), (0.5, 0.5 * M as f64, 100, M));
        r.fold(10, 10, 10 * M, 110, M);
        assert_eq!(r.uses, 0.75);
        // Unused for a period: halves, and keeps its last frame.
        r.fold(10, 0, 0, 0, M);
        assert_eq!((r.uses, r.last_frame), (0.375, 110));
        assert!((r.score() - 0.375 * 0.375).abs() < 1e-9);
    }

    #[test]
    fn the_score_is_uses_times_bytes_per_byte() {
        // Every frame, all of it: 1. Every frame, a sixteenth of it: 1/16.
        assert_eq!(rec(0, 16 * M, 1.0, 16.0 * M as f64).score(), 1.0);
        assert_eq!(rec(0, 16 * M, 1.0, M as f64).score(), 1.0 / 16.0);
        assert!(rec(0, 16 * M, 0.1, M as f64).score() < rec(0, M, 0.1, M as f64).score());
    }

    #[test]
    fn the_hottest_per_byte_stay_within_the_line() {
        let all = vec![
            (1, rec(100, 4 * M, 1.0, 4.0 * M as f64)), // 1
            (2, rec(90, 4 * M, 0.1, 0.4 * M as f64)),  // 0.01
            (3, rec(99, 2 * M, 1.0, 2.0 * M as f64)),  // 1, used a frame earlier
            (4, rec(50, 2 * M, 0.5, 1.0 * M as f64)),  // 0.25
        ];
        let places: HashMap<usize, Place> = rank(&all, 8 * M, 100).into_iter().collect();
        assert_eq!(places[&1], Place::High);
        assert_eq!(places[&3], Place::High);
        assert_eq!(places[&4], Place::Normal);
        assert_eq!(places[&2], Place::Low);
        // Without room all are low; with room for all, none.
        assert!(rank(&all, 0, 100).iter().all(|e| e.1 == Place::Low));
        assert!(rank(&all, u64::MAX, 100).iter().all(|e| e.1 != Place::Low));
    }

    #[test]
    fn past_the_first_that_does_not_fit_all_are_low() {
        // The second does not fit; the small third would, but ranks below it.
        let all = vec![(1, rec(10, 4 * M, 1.0, 4.0 * M as f64)), (2, rec(10, 8 * M, 0.5, 4.0 * M as f64)), (3, rec(10, M, 0.1, 0.1 * M as f64))];
        let places: HashMap<usize, Place> = rank(&all, 6 * M, 100).into_iter().collect();
        assert_eq!((places[&1], places[&2], places[&3]), (Place::Normal, Place::Low, Place::Low));
    }

    #[test]
    fn equal_scores_rank_the_most_recent_first() {
        let all = vec![(1, rec(10, M, 0.0, 0.0)), (2, rec(20, M, 0.0, 0.0))];
        let places: HashMap<usize, Place> = rank(&all, M, 21).into_iter().collect();
        assert_eq!((places[&2], places[&1]), (Place::High, Place::Low));
    }

    #[test]
    fn the_line_leaves_room_for_what_is_not_ranked() {
        let budget = 100 * M;
        assert_eq!(line(budget, 50 * M, 30 * M), budget / 100 * HIGH - 20 * M);
        assert_eq!(line(budget, 200 * M, 0), 0);
    }

    #[test]
    fn excess_has_two_lines() {
        let b = 100 * M;
        assert_eq!(excess(b, b / 100 * 90, false), 0);
        assert_eq!(excess(b, b / 100 * 90, true), b / 100 * 90 - b / 100 * LOW);
        assert_eq!(excess(b, b / 100 * 95, false), b / 100 * 95 - b / 100 * LOW);
        assert_eq!(excess(b, b / 100 * 80, true), 0);
        assert_eq!(excess(0, M, true), 0);
    }

    #[test]
    fn only_what_nothing_holds_and_every_finished_submission_covers_is_evicted() {
        let h = Hold { held: false, last_use: 10, heap: false };
        assert!(may_evict(&h, 11, 200, 120));
        // A list or a slot holds it.
        assert!(!may_evict(&Hold { held: true, ..h }, 11, 200, 120));
        // A submission of its last frame may still run.
        assert!(!may_evict(&h, 10, 200, 120));
        assert!(!may_evict(&h, 0, 200, 120));
        // Used lately.
        assert!(!may_evict(&h, 150, 100, 120));
        // A pool block: priority only.
        assert!(!may_evict(&Hold { heap: true, ..h }, 11, 200, 120));
    }

    #[test]
    fn the_finished_frame_comes_from_the_newest_covered_sample() {
        let ring: VecDeque<(u64, u64)> = [(10, 100), (20, 200), (30, 300)].into_iter().collect();
        assert_eq!(finished_frame(&ring, 99), 0);
        assert_eq!(finished_frame(&ring, 100), 9);
        assert_eq!(finished_frame(&ring, 250), 19);
        assert_eq!(finished_frame(&ring, 300), 29);
        assert_eq!(finished_frame(&VecDeque::new(), 1000), 0);
    }

    #[test]
    fn victims_are_the_coldest_low_ones_that_may_go() {
        let all = vec![
            (1, rec(10, 4 * M, 0.1, 0.1 * M as f64), Place::Low, true),
            (2, rec(5, 2 * M, 0.0, 0.0), Place::Low, true),
            (3, rec(1, 8 * M, 0.0, 0.0), Place::Low, false), // held
            (4, rec(1, 8 * M, 0.0, 0.0), Place::Normal, true),
            (5, rec(5, 4 * M, 0.0, 0.0), Place::Low, true),
        ];
        // Same score: the older first, the bigger among equals.
        assert_eq!(victims(&all, M), vec![5]);
        assert_eq!(victims(&all, 5 * M), vec![5, 2]);
        assert_eq!(victims(&all, u64::MAX), vec![5, 2, 1]);
        assert!(victims(&all, 0).is_empty());
    }

    #[test]
    fn an_evicted_resource_is_made_resident_at_its_next_use_once() {
        let mut e = Evicted::default();
        e.evict((1, 7));
        assert!(!e.used((1, 8)), "another host copy at the same address");
        assert!(e.used((1, 7)));
        assert!(!e.used((1, 7)));
        e.evict((2, 1));
        e.evict((3, 1));
        e.keep_only(&[(3, 1)].into_iter().collect());
        assert_eq!(e.len(), 1);
        assert!(!e.contains((2, 1)));
    }

    #[test]
    fn a_list_never_executes_with_an_evicted_resource() {
        // A model of the rules: a pass evicts only what nothing holds; a
        // recording uses (`resident`) before the list holds it; the next
        // pass sees it held and leaves it.
        let mut e = Evicted::default();
        let mut held = false;
        let mut resident = true;
        for step in 0..6 {
            if step % 2 == 0 {
                if may_evict(&Hold { held, last_use: 0, heap: false }, 1, 500, 120) {
                    e.evict((9, 0));
                    resident = false;
                }
            } else {
                if e.used((9, 0)) {
                    resident = true;
                }
                held = true;
                assert!(resident, "a list holding it executes");
            }
        }
    }

    #[test]
    fn ranges_are_taken_by_size_class_then_best_fit() {
        assert_eq!(class_of(1), 0);
        assert_eq!(class_of(64 << 10), 16);
        assert_eq!(class_of((64 << 10) + 1), 17);
        // 64 KiB in a 64 KiB range rather than a 1 MiB one.
        let a = class_fit(0, M, 64 << 10, 64 << 10).unwrap();
        let b = class_fit(4 * M, 64 << 10, 64 << 10, 64 << 10).unwrap();
        assert!(b < a);
        // Alignment counts.
        assert!(class_fit(4096, 64 << 10, 64 << 10, 64 << 10).is_none());
        assert!(class_fit(0, 32 << 10, 64 << 10, 1).is_none());
    }

    #[test]
    fn views_share_within_a_family_and_copy_across() {
        // R8G8B8A8_UNORM (28) and _UNORM_SRGB (29): one family (27).
        assert_eq!(share_format(28, 28, false, false), Some(28));
        assert_eq!(share_format(28, 29, true, false), Some(29));
        assert_eq!(share_format(28, 29, false, false), None, "a typed texture without casts");
        // Typeless (27) is viewed in any of its family.
        assert_eq!(share_format(27, 29, false, false), Some(29));
        // R32_UINT (42) and R9G9B9E5_SHAREDEXP (67): another family, the copy.
        assert_eq!(share_format(42, 67, true, false), None);
        // R32_UINT and R32_FLOAT (41): family R32_TYPELESS (39).
        assert_eq!(share_format(42, 41, true, false), Some(41));
        assert_eq!(share_format(0, 41, true, false), None);
    }

    #[test]
    fn a_castable_texture_shares_with_views_of_any_32_bit_format() {
        // R32_UINT made castable: viewed as R9G9B9E5, no copy.
        assert_eq!(share_format(42, 67, false, true), Some(67));
        // R32_FLOAT (41) as R8G8B8A8_UNORM_SRGB (29).
        assert_eq!(share_format(41, 29, false, true), Some(29));
        // Other 32-bit textures are not made castable: R11G11B10_FLOAT (26)
        // as R8G8B8A8_UNORM_SRGB keeps the copy.
        assert_eq!(share_format(26, 29, false, true), None);
        // Another texel width is never shared: R16G16B16A16_FLOAT (10).
        assert_eq!(share_format(42, 10, true, true), None);
        // Depth (40) is not in the list.
        assert_eq!(share_format(42, 40, false, true), None);
    }

    #[test]
    fn castable_formats_are_the_typed_32_bit_ones() {
        let list = castable_formats(42);
        for f in [24, 26, 28, 29, 31, 34, 41, 42, 43, 67, 87, 91] {
            assert!(list.contains(&f), "{f}");
        }
        for f in [23, 27, 39, 40, 44, 45, 46, 47, 89, 90, 10, 116] {
            assert!(!list.contains(&f), "{f}");
        }
        // Formats of other widths, depth and typeless ones get none.
        assert!(castable_formats(10).is_empty());
        assert!(castable_formats(40).is_empty());
        assert!(castable_formats(39).is_empty());
        assert!(castable_formats(71).is_empty());
        // Only the one-channel 32-bit formats: colour targets get none.
        assert_eq!(castable_formats(41), list);
        assert_eq!(castable_formats(43), list);
        for f in [24, 26, 28, 29, 67, 87] {
            assert!(castable_formats(f).is_empty(), "{f}");
        }
    }
}
