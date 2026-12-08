//! Ctrl+C for a running turn. Front ends call `request()` (async-signal-safe: one atomic
//! store); the agent loop, the model client and shell commands stop at the next check and the
//! turn ends with an `Interrupted` error, leaving the conversation consistent.
//!
//! A front end that runs several conversations in one process (the Discord bot, one per
//! channel) interrupts one of them with a scoped flag instead: [`scoped`] makes `requested()`
//! on this thread also look at that flag.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

static FLAG: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SCOPE: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Run `f` with `flag` as this thread's interrupt (besides the global one).
pub fn scoped<R>(flag: Option<Arc<AtomicBool>>, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<AtomicBool>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            SCOPE.with(|s| *s.borrow_mut() = prev);
        }
    }
    let _restore = Restore(SCOPE.with(|s| s.replace(flag)));
    f()
}

/// This thread's scoped flag, to carry into threads it starts.
pub fn current() -> Option<Arc<AtomicBool>> {
    SCOPE.with(|s| s.borrow().clone())
}

pub fn request() {
    FLAG.store(true, Ordering::SeqCst);
}

pub fn clear() {
    FLAG.store(false, Ordering::SeqCst);
}

pub fn requested() -> bool {
    FLAG.load(Ordering::SeqCst) || SCOPE.with(|s| s.borrow().as_ref().is_some_and(|f| f.load(Ordering::SeqCst)))
}

#[derive(Debug)]
pub struct Interrupted;

impl std::fmt::Display for Interrupted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("interrupted by the user")
    }
}

impl std::error::Error for Interrupted {}

pub fn is(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.downcast_ref::<Interrupted>().is_some())
}

/// Bail out of a loop when the user pressed Ctrl+C.
pub fn check() -> anyhow::Result<()> {
    if requested() {
        return Err(Interrupted.into());
    }
    Ok(())
}
