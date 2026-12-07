//! Ctrl+C for a running turn. Front ends call `request()` (async-signal-safe: one atomic
//! store); the agent loop, the model client and shell commands stop at the next check and the
//! turn ends with an `Interrupted` error, leaving the conversation consistent.

use std::sync::atomic::{AtomicBool, Ordering};

static FLAG: AtomicBool = AtomicBool::new(false);

pub fn request() {
    FLAG.store(true, Ordering::SeqCst);
}

pub fn clear() {
    FLAG.store(false, Ordering::SeqCst);
}

pub fn requested() -> bool {
    FLAG.load(Ordering::SeqCst)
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
