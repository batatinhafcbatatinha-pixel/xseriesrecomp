//! The late join's bookkeeping: which need joins what. Device-free: the
//! items are plain closures.

use super::*;
use std::sync::atomic::{AtomicBool, AtomicUsize};

/// A pass of `n` items on a state: item `i` is the copy `100 + i`; item
/// `held` waits until `gate` is set; `ran[i]` counts its runs, `done[i]`
/// says it ended.
struct Rig {
    state: State,
    ran: Arc<Vec<AtomicUsize>>,
    done: Arc<Vec<AtomicBool>>,
    entered: Arc<AtomicBool>,
    gate: Arc<AtomicBool>,
}

static ENDED: AtomicUsize = AtomicUsize::new(0);

fn ended() {
    ENDED.fetch_add(1, Ordering::SeqCst);
}

fn rig(n: usize, held: Option<usize>) -> Rig {
    let ran: Arc<Vec<AtomicUsize>> = Arc::new((0..n).map(|_| AtomicUsize::new(0)).collect());
    let done: Arc<Vec<AtomicBool>> = Arc::new((0..n).map(|_| AtomicBool::new(false)).collect());
    let entered = Arc::new(AtomicBool::new(false));
    let gate = Arc::new(AtomicBool::new(held.is_none()));
    let (r, d, e, g) = (ran.clone(), done.clone(), entered.clone(), gate.clone());
    let mut items = ByCopy::default();
    for i in 0..n {
        items.insert(100 + i, i);
    }
    let mut state = State::default();
    state.begin(n, items, Arc::new([AtomicU64::new(0), AtomicU64::new(0)]), Some(ended), move |i| {
        r[i].fetch_add(1, Ordering::SeqCst);
        if Some(i) == held {
            e.store(true, Ordering::SeqCst);
            while !g.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        d[i].store(true, Ordering::SeqCst);
    });
    Rig { state, ran, done, entered, gate }
}

fn wait_entered(rig: &Rig) {
    while !rig.entered.load(Ordering::SeqCst) {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// A copy needed before its item finished is waited for.
#[test]
fn an_item_needed_before_it_finished_is_waited_for() {
    let mut rig = rig(4, Some(0));
    wait_entered(&rig);
    let gate = rig.gate.clone();
    let release = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(60));
        gate.store(true, Ordering::SeqCst);
    });
    rig.state.need_item(100, Need::Shader);
    assert!(rig.done[0].load(Ordering::SeqCst), "joined: its work is seen");
    assert!(rig.state.front.waited_ns >= 20_000_000, "it waited, not ran it: {} ns", rig.state.front.waited_ns);
    release.join().unwrap();
    // A copy the pass does not refresh needs nothing.
    rig.state.need_item(999, Need::Shader);
    rig.state.reset();
    assert!(rig.ran.iter().all(|r| r.load(Ordering::SeqCst) == 1), "each item once");
}

/// An item joined does not wait for the others.
#[test]
fn a_copys_join_leaves_the_other_items_running() {
    let mut rig = rig(3, Some(2));
    wait_entered(&rig);
    rig.state.need_item(100, Need::Shader);
    assert!(rig.done[0].load(Ordering::SeqCst));
    assert!(!rig.done[2].load(Ordering::SeqCst), "the held item is still going");
    assert!(rig.state.open());
    rig.gate.store(true, Ordering::SeqCst);
    rig.state.need(Need::Title);
    assert!(!rig.state.open());
    assert!(rig.done.iter().all(|d| d.load(Ordering::SeqCst)));
}

/// A copy never needed is joined at the end, with the asking the pass made.
#[test]
fn an_item_never_needed_is_joined_at_the_end() {
    let before = ENDED.load(Ordering::SeqCst);
    let mut rig = rig(50, None);
    assert!(rig.state.open());
    rig.state.need(Need::Flush);
    assert!(!rig.state.open());
    assert!(rig.ran.iter().all(|r| r.load(Ordering::SeqCst) == 1), "each item once");
    assert!(rig.done.iter().all(|d| d.load(Ordering::SeqCst)));
    assert!(ENDED.load(Ordering::SeqCst) > before, "the asking ended");
    // Joined again: nothing more happens.
    rig.state.reset();
    assert!(rig.ran.iter().all(|r| r.load(Ordering::SeqCst) == 1));
}

/// The asking stands until the last item is done, not before.
#[test]
fn the_asking_ends_after_the_last_item() {
    static AT_END: AtomicBool = AtomicBool::new(false);
    static GATE: AtomicBool = AtomicBool::new(false);
    fn end() {
        // Called from the join, after every item.
        AT_END.store(true, Ordering::SeqCst);
    }
    let finished = Arc::new(AtomicBool::new(false));
    let f = finished.clone();
    let mut state = State::default();
    let mut items = ByCopy::default();
    items.insert(1, 0);
    state.begin(1, items, Arc::new([AtomicU64::new(0), AtomicU64::new(0)]), Some(end), move |_| {
        while !GATE.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        f.store(true, Ordering::SeqCst);
    });
    assert!(!AT_END.load(Ordering::SeqCst), "not while the item runs");
    GATE.store(true, Ordering::SeqCst);
    state.need(Need::Host);
    assert!(finished.load(Ordering::SeqCst));
    assert!(AT_END.load(Ordering::SeqCst));
}

#[test]
fn the_switch() {
    assert!(late_enabled(Some("late")));
    assert!(late_enabled(Some(" late ")));
    assert!(!late_enabled(Some("1")));
    assert!(!late_enabled(None));
}

/// With prelude uploads: a texture's upload decision joins that texture's
/// item and no other; the copies' items and the other textures' go on.
#[test]
fn a_prelude_decision_joins_only_its_textures_item() {
    // Items 0 and 1 are textures (keys 7 and 8), 2 is a copy (key 100).
    let ran: Arc<Vec<AtomicUsize>> = Arc::new((0..3).map(|_| AtomicUsize::new(0)).collect());
    let gate = Arc::new(AtomicBool::new(false));
    let (r, g) = (ran.clone(), gate.clone());
    let mut items = ByCopy::default();
    items.insert(7, 0);
    items.insert(8, 1);
    items.insert(100, 2);
    let mut state = State::default();
    state.begin(3, items, Arc::new([AtomicU64::new(0), AtomicU64::new(0)]), None, move |i| {
        r[i].fetch_add(1, Ordering::SeqCst);
        if i == 1 {
            while !g.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    });
    // The decision of texture 7 comes first: its item is done after it, the
    // pass stays open (texture 8's item still holds).
    state.need_item(7, Need::Prelude);
    assert_eq!(ran[0].load(Ordering::SeqCst), 1);
    assert!(state.open());
    // A step that writes title memory then joins the rest.
    gate.store(true, Ordering::SeqCst);
    state.need(Need::Title);
    assert!(!state.open());
    assert!(ran.iter().all(|r| r.load(Ordering::SeqCst) == 1), "each item once");
}
