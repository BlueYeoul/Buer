//! Buer's model scheduler. Models (in-process engines, model servers, one-shot generation
//! commands, the LFM daemon) share one memory budget; callers lease what they use.
pub mod backends;
pub mod config;
pub mod image;
pub mod mem;
pub mod qwen;
pub mod sched;
pub mod server;

pub use sched::{Backend, Lease, MacMemory, Policy, Scheduler, SystemMemory};
