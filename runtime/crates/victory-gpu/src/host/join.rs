//! The time the submitting thread waits for the front pass
//! ([`Batch::refresh_front`]), counted in every build ([`line`], on the
//! frame-rate line), and with `VICTORY_REFRESH_JOIN=late` ([`late`]) the
//! pass joined where the steps first need it instead of all at once.
//!
//! The front pass refreshes everything a submission refreshes on the threads
//! kept for it, and the submitting thread waits for its last item before the
//! lists' steps begin. Joined late the pass is begun and this thread goes on
//! with the steps; the rules (each with its test below):
//! - a copy the front pass refreshes is joined (its item) before shaders are
//!   given a range of it (`Step::GpuWrite`: `Shadow::writing` marks the
//!   range, which a refresh then leaves alone);
//! - the whole pass is joined before the first step that writes title memory
//!   or may read what the pass refreshes (a copy of ours, a step of ours, a
//!   placed copy), and before a full flush; fills, planes, textures noted and
//!   refreshes the pass already covers go on beside it;
//! - an asking the pass made (`crate::watch::ask_ahead`) stands until its
//!   last item is done;
//! - a pass still open at the end of the submission is joined
//!   ([`Batch::finish_front`]; a pass dropped unjoined joins in its `Drop`).
//!
//! Counted: the passes at once and the time this thread waited in them (the
//! helpers' jobs it had none of its own call to take, `crate::shadow::waited_ns`);
//! the passes joined late, the time the steps ran from the pass's beginning
//! to the first need (what the late join overlaps), the waiting and the items
//! run in the joins, and the first need by kind.
//!
//! Ported from the Whiplash NVIDIA fork (GPL-3.0): `host/join.rs` and
//! `host/join/pass.rs`.

mod pass;

use super::{Batch, ByCopy, PREPARING, SPLIT};
pub(super) use pass::Pass;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// What first needs the front pass's refreshes after it ([`Batch::need`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Need {
    /// A range of a copy the pass refreshed is given to shaders.
    Shader = 0,
    /// Title memory is written (a copy of the title's, a step of ours, a
    /// placed copy).
    Title = 1,
    /// A step of ours that writes host memory only.
    Host = 2,
    /// A full flush of the refreshes left (and the end of the steps).
    Flush = 3,
    /// A list's prelude decides the upload of a texture the pass refreshes:
    /// that texture's item only.
    Prelude = 4,
}

/// Whether the front pass is joined where the steps first need it
/// (`VICTORY_REFRESH_JOIN=late`; off by default).
///
/// With `VICTORY_PRELUDE_UPLOADS=1` a list's upload decision
/// ([`crate::texture::PreludeUpload::finish_refresh`]) reads the staging
/// state (dirty, uploaded, parts) that the texture's own item of the pass
/// changes; so each upload's texture item is joined, and only that one,
/// just before its decision ([`Batch::need_staging`]). The decisions come
/// after the list's steps, so the copies' items and the other textures' go
/// on while the steps run.
pub(super) fn late() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = late_enabled(std::env::var("VICTORY_REFRESH_JOIN").ok().as_deref());
        if on {
            tracing::info!("the front pass's refreshes joined where the steps first need them (VICTORY_REFRESH_JOIN=late)");
        }
        on
    })
}

fn late_enabled(setting: Option<&str>) -> bool {
    setting.is_some_and(|v| v.trim() == "late")
}

/// A submission's late front pass, in its [`Batch`].
#[derive(Default)]
pub(super) struct State {
    /// The pass, while it is open.
    front: Pass,
    /// The copies (by address) the pass refreshes, each with its item.
    items: ByCopy<usize>,
    /// What ends with the pass: the asking it made.
    asking_end: Option<fn()>,
    /// The microseconds its items added to `PREPARING[0]` (copies) and
    /// `PREPARING[2]` (textures), taken back at the join: the time counted is
    /// the time this thread spent, not the threads' sum.
    counted: Option<Arc<[AtomicU64; 2]>>,
    /// When the pass began, until the first need.
    window: Option<std::time::Instant>,
}

impl State {
    /// Whether a pass is open.
    #[cfg(test)]
    pub(super) fn open(&self) -> bool {
        self.front.open()
    }

    /// Begins the pass: `work` of every number under `n` on the kept
    /// threads; `items` says which number refreshes which copy;
    /// `asking_end` is called once its last item is done.
    pub(super) fn begin(
        &mut self,
        n: usize,
        items: ByCopy<usize>,
        counted: Arc<[AtomicU64; 2]>,
        asking_end: Option<fn()>,
        work: impl Fn(usize) + Send + Sync + 'static,
    ) {
        self.join();
        self.front = Pass::begin(n, work);
        self.counted = Some(counted);
        if self.front.open() {
            self.items = items;
            self.asking_end = asking_end;
            self.window = Some(std::time::Instant::now());
        } else {
            // (Nothing to wait for: an asking made for it ends at once.)
            if let Some(end) = asking_end {
                end();
            }
        }
    }

    /// The first need closes the window the steps ran in.
    fn first_need(&mut self, need: Need) {
        if let Some(since) = self.window.take() {
            add(4, since.elapsed().as_nanos() as u64);
            add(8 + need as usize, 1);
        }
    }

    /// A step needs what the pass refreshed: the whole pass is joined.
    pub(super) fn need(&mut self, need: Need) {
        if !self.front.open() {
            return;
        }
        self.first_need(need);
        self.join();
    }

    /// The copy or texture `key` is needed (`need`): its item is joined if
    /// the pass refreshes it.
    pub(super) fn need_item(&mut self, key: usize, need: Need) {
        let Some(&item) = self.items.get(&key) else {
            return;
        };
        if !self.front.open() {
            return;
        }
        self.first_need(need);
        self.front.join_item(item);
    }

    /// The pass, whole, and what ends with it.
    pub(super) fn join(&mut self) {
        if !self.front.open() {
            return;
        }
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.front.join()));
        if let Some(end) = self.asking_end.take() {
            end();
        }
        let front = std::mem::take(&mut self.front);
        joined(&front, self.counted.take());
        self.window = None;
        if let Err(panic) = ended {
            std::panic::resume_unwind(panic);
        }
    }

    /// Emptied for the thread's next submission (the room kept); a pass
    /// still open is joined.
    pub(super) fn reset(&mut self) {
        self.join();
        self.items.clear();
    }
}

/// A late pass joined whole: its joins counted, and what its items added to
/// `PREPARING` taken back for this thread's time.
fn joined(pass: &Pass, counted: Option<Arc<[AtomicU64; 2]>>) {
    let here = pass.ran_ns + pass.waited_ns;
    add(5, pass.joins);
    add(6, pass.waited_ns);
    add(7, pass.ran_ns);
    SPLIT[6].fetch_add(here, Ordering::Relaxed);
    if let Some(counted) = counted {
        for (i, slot) in [0, 2].into_iter().enumerate() {
            let us = counted[i].load(Ordering::Relaxed);
            let _ = PREPARING[slot].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(us)));
        }
    }
    PREPARING[0].fetch_add(here / 1000, Ordering::Relaxed);
}

/// Since the last frame-rate line: the front passes at once (how many, the
/// time they took here, the waiting for the helpers in it, ns); the passes
/// joined late (how many, the time from their beginning to the first need,
/// the joins, the waiting in them and the items run in them, ns); the first
/// need by kind ([`Need`]).
static COUNT: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

fn add(i: usize, n: u64) {
    COUNT[i].fetch_add(n, Ordering::Relaxed);
}

/// A front pass joined at once: it took `took_ns` here, `waited_ns` of them
/// waiting for the helpers.
pub(super) fn at_once(took_ns: u64, waited_ns: u64) {
    add(0, 1);
    add(1, took_ns);
    add(2, waited_ns);
}

/// A front pass begun to be joined late.
pub(super) fn begun() {
    add(3, 1);
}

impl Batch {
    /// A step needs what the front pass refreshed ([`Need`]).
    pub(super) fn need(&mut self, need: Need) {
        self.join.need(need);
    }

    /// Shaders are to be given a range of `shadow`'s copy: its item of the
    /// front pass is joined, if it has one.
    pub(super) fn need_copy(&mut self, shadow: &Arc<crate::shadow::Shadow>) {
        self.join.need_item(Arc::as_ptr(shadow) as usize, Need::Shader);
    }

    /// A list's prelude is to decide the upload of `staging`'s texture: its
    /// item of the front pass is joined, if it has one.
    pub(super) fn need_staging(&mut self, staging: &Arc<crate::texture::Staging>) {
        self.join.need_item(Arc::as_ptr(staging) as usize, Need::Prelude);
    }

    /// The end of the steps: a front pass still open is joined.
    pub(super) fn finish_front(&mut self) {
        self.need(Need::Flush);
    }
}

/// The count's line, per frame, with the frame-rate line.
pub(super) fn line(frames: f64) {
    let n: [u64; 13] = std::array::from_fn(|i| COUNT[i].swap(0, Ordering::Relaxed));
    if n[0] + n[3] == 0 {
        return;
    }
    let ms = |i: usize| n[i] as f64 / 1e6 / frames;
    let per = |i: usize| n[i] as f64 / frames;
    tracing::info!(
        "the submitting thread and the front pass, per frame (VICTORY_REFRESH_JOIN={}, a count): waited for the front pass \
         {:.2} ms ({:.2} ms in {:.1} passes joined at once, {:.2} ms in the joins of {:.1} passes joined late, where it also \
         ran {:.2} ms of their items); the steps ran {:.2} ms beside the late passes before their first need ({:.1} at a \
         shader write, {:.1} a title write, {:.1} a step of ours, {:.1} the flush or the end, {:.1} a prelude's upload decision); {:.1} joins",
        if late() { "late" } else { "off" },
        ms(2) + ms(6),
        ms(2),
        per(0),
        ms(6),
        per(3),
        ms(7),
        ms(4),
        per(8),
        per(9),
        per(10),
        per(11),
        per(12),
        per(5),
    );
}

#[cfg(test)]
mod tests;
