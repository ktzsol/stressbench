//! Large-page-capable memory buffers for the memory workloads.
use serde::{Deserialize, Serialize};
use std::ptr::NonNull;
use std::sync::OnceLock;
use windows::Win32::Foundation::{CloseHandle, ERROR_NOT_ALL_ASSIGNED, ERROR_PRIVILEGE_NOT_HELD, GetLastError, HANDLE, LUID};
use windows::Win32::Security::{
    AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_LOCK_MEMORY_NAME, SE_PRIVILEGE_ENABLED,
    TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
};
use windows::Win32::System::Memory::{
    GetLargePageMinimum, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};
use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

/// Which kind of pages a buffer should use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagePolicy {
    /// Try large pages, fall back to normal pages.
    Auto,
    /// Large pages or an error.
    Large,
    /// Normal pages.
    Normal,
}

/// Which kind of pages a buffer actually uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PageKind {
    /// Large pages.
    Large,
    /// Normal pages.
    Normal,
}

/// Allocation errors.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AllocError {
    /// Zero or unaligned size.
    #[error("size must be a non-zero multiple of 8 bytes, got {0}")]
    InvalidSize(usize),
    /// No large-page support.
    #[error("large pages are not supported on this system")]
    LargePagesUnsupported,
    /// The Lock pages in memory right is missing.
    #[error(
        "SeLockMemoryPrivilege not held: grant \"Lock pages in memory\" (secpol.msc > Local Policies > User Rights Assignment) to this account, then sign out and back in"
    )]
    PrivilegeNotHeld,
    /// A Win32 call failed.
    #[error("{call}: {msg}")]
    Win32 {
        /// Call name.
        call: &'static str,
        /// Error text.
        msg: String,
    },
    /// The large-page allocation failed.
    #[error(
        "large-page allocation of {bytes} bytes failed ({msg}); physical memory may be fragmented, retry with a smaller size or after a reboot"
    )]
    LargePageAlloc {
        /// Requested (rounded) size.
        bytes: usize,
        /// Error text.
        msg: String,
    },
    /// The normal allocation failed.
    #[error("allocation of {bytes} bytes failed: {msg}")]
    Alloc {
        /// Requested size.
        bytes: usize,
        /// Error text.
        msg: String,
    },
}

/// The minimum large-page size in bytes; 0 when large pages are unsupported.
pub fn large_page_minimum() -> usize {
    // SAFETY: plain query without arguments.
    unsafe { GetLargePageMinimum() }
}

/// Total physical memory in bytes.
pub fn total_physical_memory() -> Option<u64> {
    let mut m = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: `m` is a valid MEMORYSTATUSEX with dwLength set.
    unsafe { GlobalMemoryStatusEx(&mut m) }.ok()?;
    Some(m.ullTotalPhys)
}

fn win32(call: &'static str, e: impl std::fmt::Display) -> AllocError {
    AllocError::Win32 { call, msg: e.to_string() }
}

fn enable_privilege_uncached() -> Result<(), AllocError> {
    let mut token = HANDLE::default();
    // SAFETY: the pseudo handle of the current process is always valid; `token` is a valid out pointer.
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) }
        .map_err(|e| win32("OpenProcessToken", e))?;
    let r = adjust(token);
    // SAFETY: `token` was opened above and is closed exactly once; failure is ignored.
    let _ = unsafe { CloseHandle(token) };
    r
}

fn adjust(token: HANDLE) -> Result<(), AllocError> {
    let mut luid = LUID::default();
    // SAFETY: SE_LOCK_MEMORY_NAME is a valid static wide string; `luid` is a valid out pointer.
    unsafe { LookupPrivilegeValueW(None, SE_LOCK_MEMORY_NAME, &mut luid) }.map_err(|e| win32("LookupPrivilegeValueW", e))?;
    let tp = TOKEN_PRIVILEGES {
        PrivilegeCount: 1,
        Privileges: [LUID_AND_ATTRIBUTES { Luid: luid, Attributes: SE_PRIVILEGE_ENABLED }],
    };
    // SAFETY: `token` is an open token with TOKEN_ADJUST_PRIVILEGES; `tp` is a valid TOKEN_PRIVILEGES with one entry.
    unsafe { AdjustTokenPrivileges(token, false, Some(&tp), 0, None, None) }.map_err(|e| win32("AdjustTokenPrivileges", e))?;
    // SAFETY: plain query; called immediately after AdjustTokenPrivileges so it reads that call's status.
    if unsafe { GetLastError() } == ERROR_NOT_ALL_ASSIGNED {
        return Err(AllocError::PrivilegeNotHeld);
    }
    Ok(())
}

/// Enable `SeLockMemoryPrivilege` for this process (once; the result is cached).
pub fn enable_lock_memory_privilege() -> Result<(), AllocError> {
    static CACHE: OnceLock<Result<(), AllocError>> = OnceLock::new();
    CACHE.get_or_init(enable_privilege_uncached).clone()
}

/// A zero-filled, page-aligned buffer of `u64` words backed by `VirtualAlloc`.
pub struct MemBuffer {
    ptr: NonNull<u64>,
    words: usize,
    #[allow(dead_code)]
    alloc_bytes: usize,
    kind: PageKind,
    fallback: Option<String>,
}

// SAFETY: owns the allocation exclusively; VirtualAlloc memory has no thread affinity.
unsafe impl Send for MemBuffer {}

fn os_err() -> String {
    std::io::Error::last_os_error().to_string()
}

fn alloc_normal(bytes: usize) -> Result<MemBuffer, AllocError> {
    // SAFETY: a null base address lets the system choose; size is non-zero.
    let p = unsafe { VirtualAlloc(None, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    match NonNull::new(p.cast::<u64>()) {
        Some(ptr) => Ok(MemBuffer { ptr, words: bytes / 8, alloc_bytes: bytes, kind: PageKind::Normal, fallback: None }),
        None => Err(AllocError::Alloc { bytes, msg: os_err() }),
    }
}

fn alloc_large(bytes: usize) -> Result<MemBuffer, AllocError> {
    let min = large_page_minimum();
    if min == 0 {
        return Err(AllocError::LargePagesUnsupported);
    }
    enable_lock_memory_privilege()?;
    let alloc_bytes = bytes.div_ceil(min).checked_mul(min).ok_or(AllocError::InvalidSize(bytes))?;
    // SAFETY: a null base address lets the system choose; size is a non-zero multiple of the large-page minimum.
    let p = unsafe { VirtualAlloc(None, alloc_bytes, MEM_LARGE_PAGES | MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
    match NonNull::new(p.cast::<u64>()) {
        Some(ptr) => Ok(MemBuffer { ptr, words: bytes / 8, alloc_bytes, kind: PageKind::Large, fallback: None }),
        None => {
            // SAFETY: plain query right after the failed call.
            let code = unsafe { GetLastError() };
            if code == ERROR_PRIVILEGE_NOT_HELD {
                Err(AllocError::PrivilegeNotHeld)
            } else {
                Err(AllocError::LargePageAlloc { bytes: alloc_bytes, msg: std::io::Error::from_raw_os_error(code.0 as i32).to_string() })
            }
        }
    }
}

impl MemBuffer {
    /// Allocate `bytes` (a non-zero multiple of 8) according to `policy`.
    pub fn alloc(bytes: usize, policy: PagePolicy) -> Result<MemBuffer, AllocError> {
        if bytes == 0 || !bytes.is_multiple_of(8) {
            return Err(AllocError::InvalidSize(bytes));
        }
        match policy {
            PagePolicy::Normal => alloc_normal(bytes),
            PagePolicy::Large => alloc_large(bytes),
            PagePolicy::Auto => match alloc_large(bytes) {
                Ok(b) => Ok(b),
                Err(e) => {
                    let mut b = alloc_normal(bytes)?;
                    b.fallback = Some(e.to_string());
                    Ok(b)
                }
            },
        }
    }

    /// The page kind in use.
    pub fn kind(&self) -> PageKind {
        self.kind
    }

    /// The requested size in bytes (not the rounded-up allocation).
    pub fn len_bytes(&self) -> usize {
        self.words * 8
    }

    /// Why large pages were not used; `Some` only for `PagePolicy::Auto` fallbacks.
    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback.as_deref()
    }

    /// The buffer as words.
    pub fn as_slice(&self) -> &[u64] {
        // SAFETY: `ptr` is a valid, aligned, committed, zero-initialised allocation of at least `words` u64s that
        // this buffer owns until drop; no `&mut` can exist while `&self` is borrowed.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.words) }
    }

    /// The buffer as mutable words.
    pub fn as_mut_slice(&mut self) -> &mut [u64] {
        // SAFETY: as in `as_slice`; `&mut self` guarantees the slice is the only access for its lifetime.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.words) }
    }
}

impl Drop for MemBuffer {
    fn drop(&mut self) {
        // SAFETY: `ptr` is the base address returned by VirtualAlloc and is released exactly once; with MEM_RELEASE the
        // size must be 0; failure is ignored.
        let _ = unsafe { VirtualFree(self.ptr.as_ptr().cast(), 0, MEM_RELEASE) };
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn normal_alloc_roundtrip() {
        let mut b = MemBuffer::alloc(1 << 20, PagePolicy::Normal).expect("alloc");
        assert_eq!(b.kind(), PageKind::Normal);
        assert_eq!(b.len_bytes(), 1 << 20);
        assert!(b.fallback_reason().is_none());
        assert!(b.as_slice().iter().all(|&w| w == 0));
        b.as_mut_slice().fill(0xABCD);
        b.as_mut_slice()[7] = 9;
        assert_eq!(b.as_slice()[7], 9);
        assert_eq!(b.as_slice()[8], 0xABCD);
    }

    #[test]
    fn invalid_sizes() {
        assert_eq!(MemBuffer::alloc(0, PagePolicy::Normal).err(), Some(AllocError::InvalidSize(0)));
        assert_eq!(MemBuffer::alloc(7, PagePolicy::Auto).err(), Some(AllocError::InvalidSize(7)));
    }

    #[test]
    fn auto_alloc_works() {
        let b = MemBuffer::alloc(4 << 20, PagePolicy::Auto).expect("alloc");
        assert_eq!(b.len_bytes(), 4 << 20);
        if b.kind() == PageKind::Normal {
            assert!(b.fallback_reason().is_some());
        }
    }

    #[test]
    fn large_alloc_never_panics() {
        match MemBuffer::alloc(4 << 20, PagePolicy::Large) {
            Ok(mut b) => {
                eprintln!("large-page test: Ok (Large pages in use)");
                assert_eq!(b.kind(), PageKind::Large);
                assert_eq!(b.len_bytes(), 4 << 20);
                b.as_mut_slice()[0] = 1;
            }
            Err(e) => {
                eprintln!("large-page test: Err branch: {e}");
                assert!(matches!(
                    e,
                    AllocError::PrivilegeNotHeld | AllocError::LargePageAlloc { .. } | AllocError::LargePagesUnsupported
                ));
            }
        }
    }

    #[test]
    fn query_helpers() {
        let m = large_page_minimum();
        assert!(m == 0 || m.is_power_of_two());
        assert!(total_physical_memory().is_some_and(|t| t > 0));
    }
}
