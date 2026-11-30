//! Process memory counters and process identity / liveness.
use crate::PlatformError;
use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows::Win32::Foundation::{CloseHandle, ERROR_INVALID_PARAMETER, FILETIME, HANDLE};
use windows::Win32::System::SystemInformation::{GetSystemTimeAsFileTime, GetTickCount64};
use windows::Win32::System::Threading::{
    GetCurrentProcess, GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::core::HRESULT;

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

/// Identity of a process: pid plus creation time, which survives pid reuse.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ProcessIdentity {
    /// Process id.
    pub pid: u32,
    /// FILETIME (100 ns since 1601-01-01 UTC) of process creation.
    pub created: u64,
}

/// Whether a recorded process is still running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Liveness {
    /// The process exists with the recorded creation time and has not exited.
    Alive,
    /// The process is gone (or its pid was reused).
    Dead,
    /// The OS would not tell.
    Unknown,
}

fn ft_u64(f: FILETIME) -> u64 {
    (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime)
}

/// Closes the wrapped handle on drop.
struct HandleGuard(HANDLE);

impl Drop for HandleGuard {
    fn drop(&mut self) {
        // SAFETY: the handle was returned by OpenProcess and is closed exactly once, here.
        let _ = unsafe { CloseHandle(self.0) };
    }
}

/// Creation time of `h` as a FILETIME value.
fn creation_time(h: HANDLE) -> Option<u64> {
    let (mut c, mut e, mut k, mut u) = (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
    // SAFETY: `h` is a valid process handle with query rights and the four out pointers are valid, writable FILETIMEs.
    unsafe { GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) }.ok()?;
    Some(ft_u64(c))
}

/// This process: GetCurrentProcessId + GetProcessTimes(GetCurrentProcess()). None if GetProcessTimes fails.
pub fn current_process_identity() -> Option<ProcessIdentity> {
    // SAFETY: GetCurrentProcess returns a pseudo handle that is always valid and needs no closing.
    let created = creation_time(unsafe { GetCurrentProcess() })?;
    Some(ProcessIdentity { pid: std::process::id(), created })
}

/// Liveness of the process `id` refers to (pid 0 is Dead without asking the OS).
pub fn process_liveness(id: &ProcessIdentity) -> Liveness {
    if id.pid == 0 {
        return Liveness::Dead;
    }
    // SAFETY: plain Win32 call with by-value arguments; the returned handle is owned by the guard below.
    let h = match unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, id.pid) } {
        Ok(h) => HandleGuard(h),
        Err(e) if e.code() == HRESULT::from_win32(ERROR_INVALID_PARAMETER.0) => return Liveness::Dead,
        Err(_) => return Liveness::Unknown,
    };
    match creation_time(h.0) {
        None => return Liveness::Unknown,
        Some(c) if c != id.created => return Liveness::Dead,
        Some(_) => {}
    }
    let mut code = 0u32;
    // SAFETY: `h.0` is a valid process handle with query rights and `code` is a valid, writable u32.
    if unsafe { GetExitCodeProcess(h.0, &mut code) }.is_ok() && code != 259 {
        return Liveness::Dead;
    }
    Liveness::Alive
}

/// Approximate boot time as FILETIME: GetSystemTimeAsFileTime() - GetTickCount64() * 10_000.
pub fn boot_time_filetime() -> Option<u64> {
    // SAFETY: both calls take no arguments (or valid ones) and have no preconditions.
    let (now, ticks) = unsafe { (ft_u64(GetSystemTimeAsFileTime()), GetTickCount64()) };
    now.checked_sub(ticks.checked_mul(10_000)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_nonzero_working_set() {
        let m = process_memory().unwrap();
        assert!(m.working_set_bytes > 0);
    }

    #[test]
    fn identity_and_liveness() {
        let me = current_process_identity().unwrap();
        assert_eq!(me.pid, std::process::id());
        assert_eq!(process_liveness(&me), Liveness::Alive);
        assert_eq!(process_liveness(&ProcessIdentity { created: me.created + 1, ..me }), Liveness::Dead);
        assert_eq!(process_liveness(&ProcessIdentity { pid: 0, created: 0 }), Liveness::Dead);
        assert!(boot_time_filetime().unwrap() < me.created);
    }
}
