//! CPU workloads.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod cache_latency;
mod common;
mod fft;
mod int_mix;
mod integer_hash;
mod isa;
mod sort;

use std::sync::Arc;
use workload_api::WorkloadFactory;

/// All CPU workload factories.
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![
        Arc::new(integer_hash::IntegerHashFactory),
        Arc::new(int_mix::IntMixFactory),
        Arc::new(sort::SortFactory),
        Arc::new(fft::FftFactory),
        Arc::new(cache_latency::CacheLatencyFactory),
    ]
}
