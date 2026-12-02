//! Tests only: named locks for the tests that share a process-wide resource
//! that cannot be made per test.
//!
//! * [`watch`]: the write-watch state (the guards, the journal, the asking
//!   that stands, the page epochs, the refresh counters). It is one per
//!   process, as the memory it watches is, so two tests of it cannot run at
//!   the same time and tell the truth: one asks while the other writes, one
//!   counts hits while the other's decisions are counted.
//! * [`texture_ahead`]: the copy queue of uploads and its "everything on its
//!   way" wait.
//!
//! A test holds the lock for its whole body; tests that touch none of that
//! state, or only an instance of their own, do not take it. Take it after
//! anything that waits for another test (the host device made once for all)
//! and never wait for another test while holding it. A waiter that has stood
//! two minutes fails naming the test that holds the lock, rather than
//! hanging the run.

use std::sync::{Condvar, Mutex};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(120);

struct Lock {
    /// The thread holding it, its name, and how many times it took it (a
    /// test that runs other tests as functions takes it again: it nests).
    holder: Mutex<Option<(ThreadId, String, usize)>>,
    free: Condvar,
}

impl Lock {
    const fn new() -> Self {
        Self { holder: Mutex::new(None), free: Condvar::new() }
    }

    fn take(&'static self, what: &'static str) -> Held {
        let thread = std::thread::current();
        let me = thread.name().unwrap_or("a test").to_string();
        let began = Instant::now();
        let mut holder = self.holder.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match holder.as_mut() {
                None => {
                    *holder = Some((thread.id(), me, 1));
                    break;
                }
                Some((id, _, depth)) if *id == thread.id() => {
                    *depth += 1;
                    break;
                }
                Some((_, other, _)) => {
                    let left = PATIENCE.saturating_sub(began.elapsed());
                    if left.is_zero() {
                        panic!("{me}: the {what} lock is still held by {other} after {PATIENCE:?}");
                    }
                    holder = self.free.wait_timeout(holder, left).unwrap_or_else(|e| e.into_inner()).0;
                }
            }
        }
        Held(self)
    }
}

/// A held lock; let go when dropped, also while a test panics.
pub(crate) struct Held(&'static Lock);

impl Drop for Held {
    fn drop(&mut self) {
        let mut holder = self.0.holder.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, depth)) = holder.as_mut()
            && *depth > 1
        {
            *depth -= 1;
            return;
        }
        *holder = None;
        self.0.free.notify_one();
    }
}

static WATCH: Lock = Lock::new();
static AHEAD: Lock = Lock::new();

/// The lock of the write-watch tests.
pub(crate) fn watch() -> Held {
    WATCH.take("write-watch")
}

/// The lock of the tests that put uploads on the one copy queue and then
/// wait for what is on its way (`texture::ahead::drain`): another test's
/// upload would be counted in theirs. Take it after the host device.
pub(crate) fn texture_ahead() -> Held {
    AHEAD.take("texture-ahead")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lock_is_held_by_one_at_a_time_and_let_go_on_a_panic() {
        static LOCK: Lock = Lock::new();
        let first = LOCK.take("test");
        assert!(LOCK.holder.lock().unwrap().is_some());
        let again = LOCK.take("test"); // the same thread nests
        drop(again);
        assert!(LOCK.holder.lock().unwrap().is_some(), "still held once");
        let other = std::thread::scope(|s| {
            s.spawn(|| {
                // Another thread would wait; the holder says who has it.
                LOCK.holder.lock().unwrap().as_ref().map(|h| h.2)
            })
            .join()
            .unwrap()
        });
        assert_eq!(other, Some(1));
        drop(first);
        let panicked = std::thread::spawn(|| {
            let _held = LOCK.take("test");
            panic!("a test failing while it holds the lock");
        })
        .join();
        assert!(panicked.is_err());
        assert!(LOCK.holder.lock().unwrap().is_none(), "a panic lets go");
        drop(LOCK.take("test"));
    }
}
