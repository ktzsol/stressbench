//! Storage workloads: file-based, unbuffered, queue-depth-driven I/O that verifies every byte it reads.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(windows)]
mod cliff;
#[cfg(windows)]
mod common;
#[cfg(windows)]
mod health;
#[cfg(windows)]
mod pattern;
#[cfg(windows)]
mod random;
#[cfg(windows)]
mod seq;
#[cfg(windows)]
mod slc;

use std::sync::Arc;
use workload_api::WorkloadFactory;

/// All storage workload factories (empty on non-Windows targets).
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    #[cfg(windows)]
    {
        vec![Arc::new(seq::SeqFactory), Arc::new(random::RandomFactory), Arc::new(slc::SlcFactory)]
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}
