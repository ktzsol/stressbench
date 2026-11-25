//! CPU workloads.
#![forbid(unsafe_code)]

mod integer_hash;

use std::sync::Arc;
use workload_api::WorkloadFactory;

/// All CPU workload factories.
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![Arc::new(integer_hash::IntegerHashFactory)]
}
