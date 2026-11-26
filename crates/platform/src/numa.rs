//! NUMA topology queries.
use crate::LogicalProcessor;
use serde::Serialize;
use windows::Win32::System::Kernel::PROCESSOR_NUMBER;
use windows::Win32::System::Threading::{GetNumaHighestNodeNumber, GetNumaProcessorNodeEx};

/// Sampled page residency of a buffer: how many sampled pages are in the working set, of which large, bad, and on
/// which NUMA node.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Residency {
    /// Pages queried.
    pub sampled: u32,
    /// Sampled pages that are resident.
    pub resident: u32,
    /// Resident pages that are large pages.
    pub large: u32,
    /// Resident pages flagged bad.
    pub bad: u32,
    /// (node, resident pages on it), sorted by node, only nodes with a non-zero count.
    pub nodes: Vec<(u16, u32)>,
}

/// Number of NUMA nodes; 1 when the query fails.
pub fn numa_node_count() -> u32 {
    let mut highest = 0u32;
    // SAFETY: `highest` is a valid out pointer.
    match unsafe { GetNumaHighestNodeNumber(&mut highest) } {
        Ok(()) => highest.saturating_add(1),
        Err(_) => 1,
    }
}

/// The NUMA node of a logical processor; `None` when the query fails or the processor has no node.
pub fn numa_node_of(lp: LogicalProcessor) -> Option<u16> {
    let pn = PROCESSOR_NUMBER { Group: lp.group, Number: lp.number, Reserved: 0 };
    let mut node = 0u16;
    // SAFETY: `pn` is a valid PROCESSOR_NUMBER and `node` a valid out pointer.
    unsafe { GetNumaProcessorNodeEx(&pn, &mut node) }.ok()?;
    if node == 0xFFFF { None } else { Some(node) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_count_and_current_node() {
        let count = numa_node_count();
        assert!(count >= 1);
        let n = numa_node_of(crate::current_processor()).expect("node of current cpu");
        assert!(u32::from(n) < count);
    }
}
