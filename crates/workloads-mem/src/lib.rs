//! Memory workloads.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod bandwidth;
mod common;
mod latency;

use std::sync::Arc;
use workload_api::WorkloadFactory;

/// All memory workload factories.
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![Arc::new(bandwidth::BandwidthFactory), Arc::new(latency::LatencyFactory)]
}
