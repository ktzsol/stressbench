//! Memory workloads.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

mod bandwidth;
mod common;
mod latency;
#[allow(unsafe_code)]
mod nt;
mod pattern;

use serde_json::Value;
use std::sync::Arc;
use workload_api::{Descriptor, WorkloadClass, WorkloadFactory};

/// All memory workload factories.
pub fn factories() -> Vec<Arc<dyn WorkloadFactory>> {
    vec![
        Arc::new(bandwidth::BandwidthFactory),
        Arc::new(latency::LatencyFactory),
        Arc::new(pattern::PatternFactory),
    ]
}

fn pages_auto(descriptor: &Descriptor, params: &Value) -> bool {
    descriptor.class == WorkloadClass::Memory && params.get("pages").is_none_or(|p| p.as_str() == Some("auto"))
}

/// A note for the user when a memory workload runs with `pages` auto but large pages cannot be used at all.
pub fn large_page_note(descriptor: &Descriptor, resolved_params: &Value) -> Option<String> {
    if !pages_auto(descriptor, resolved_params) {
        return None;
    }
    platform::large_pages_status()
        .err()
        .map(|e| format!("note: large pages unavailable, memory workloads use 4 KiB pages: {e}"))
}

/// The note shown once when a worker fell back to 4 KiB pages although large pages looked available.
pub fn fallback_note() -> &'static str {
    "note: at least one worker fell back to 4 KiB pages (large-page allocation failed; physical memory may be fragmented, retry after a reboot or with a smaller size)"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_page_note_scoping() {
        let fs = factories();
        let mem = fs[0].descriptor();
        assert!(large_page_note(&mem, &serde_json::json!({ "pages": "normal" })).is_none());
        assert!(large_page_note(&mem, &serde_json::json!({ "pages": "large" })).is_none());
        let mut cpu = mem.clone();
        cpu.class = WorkloadClass::Cpu;
        assert!(large_page_note(&cpu, &serde_json::json!({ "pages": "auto" })).is_none());
    }
}
