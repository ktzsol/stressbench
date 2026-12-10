//! CPU workloads.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod cache_latency;
mod clock;
mod common;
mod fft;
mod int_mix;
mod integer_hash;
mod isa;
mod lz;
mod memory;
mod sort;

use std::sync::Arc;
use workload_api::WorkloadFactory;

/// All CPU workload factories.
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![
        Arc::new(fft::FftFactory),
        Arc::new(clock::ClockFactory),
        Arc::new(memory::MemoryFactory),
    ]
}
