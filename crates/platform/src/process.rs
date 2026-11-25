//! Process memory counters.
use crate::PlatformError;
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::System::Threading::GetCurrentProcess;

/// Memory counters of the current process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessMemory {
    /// Current working set in bytes.
    pub working_set_bytes: u64,
    /// Peak working set in bytes.
    pub peak_working_set_bytes: u64,
    /// Private commit in bytes (`PROCESS_MEMORY_COUNTERS.PagefileUsage`).
    pub private_bytes: u64,
}

/// Memory counters of the current process (GetProcessMemoryInfo on GetCurrentProcess()).
pub fn process_memory() -> Result<ProcessMemory, PlatformError> {
    let mut c = PROCESS_MEMORY_COUNTERS::default();
    let cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    c.cb = cb;
    // SAFETY: `c` is a valid, writable PROCESS_MEMORY_COUNTERS whose `cb` matches `cb`; the pseudo handle of
    // the current process is always valid.
    unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, cb) }
        .map_err(|e| PlatformError::win32("GetProcessMemoryInfo", e))?;
    Ok(ProcessMemory {
        working_set_bytes: c.WorkingSetSize as u64,
        peak_working_set_bytes: c.PeakWorkingSetSize as u64,
        private_bytes: c.PagefileUsage as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_nonzero_working_set() {
        let m = process_memory().unwrap();
        assert!(m.working_set_bytes > 0);
    }
}
