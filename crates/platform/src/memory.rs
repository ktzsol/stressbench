//! Large-page-capable memory buffers for the memory workloads.
use crate::{PlatformError, Residency};
use serde::{Deserialize, Serialize};
use std::ptr::NonNull;
use std::sync::OnceLock;
use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, ERROR_NOT_ALL_ASSIGNED, ERROR_PRIVILEGE_NOT_HELD, GetLastError, HANDLE, LUID};
use windows::Win32::Security::{
    AdjustTokenPrivileges, LUID_AND_ATTRIBUTES, LookupPrivilegeValueW, SE_LOCK_MEMORY_NAME, SE_MANAGE_VOLUME_NAME, SE_PRIVILEGE_ENABLED,
    TOKEN_ADJUST_PRIVILEGES, TOKEN_PRIVILEGES, TOKEN_QUERY,
};
use windows::Win32::System::Memory::{
    GetLargePageMinimum, MEM_COMMIT, MEM_LARGE_PAGES, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VIRTUAL_ALLOCATION_TYPE,
    VirtualAlloc, VirtualAllocExNuma, VirtualFree,
};
use windows::Win32::System::ProcessStatus::{PSAPI_WORKING_SET_EX_INFORMATION, QueryWorkingSetEx};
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

fn enable_privilege(name: PCWSTR) -> Result<(), AllocError> {
    let mut token = HANDLE::default();
    // SAFETY: the pseudo handle of the current process is always valid; `token` is a valid out pointer.
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &mut token) }
        .map_err(|e| win32("OpenProcessToken", e))?;
    let r = adjust(token, name);
    // SAFETY: `token` was opened above and is closed exactly once; failure is ignored.
    let _ = unsafe { CloseHandle(token) };
    r
}

fn adjust(token: HANDLE, name: PCWSTR) -> Result<(), AllocError> {
    let mut luid = LUID::default();
    // SAFETY: `name` is a valid NUL-terminated static wide string; `luid` is a valid out pointer.
    unsafe { LookupPrivilegeValueW(None, name, &mut luid) }.map_err(|e| win32("LookupPrivilegeValueW", e))?;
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
    CACHE.get_or_init(|| enable_privilege(SE_LOCK_MEMORY_NAME)).clone()
}

/// Enable `SeManageVolumePrivilege` (needed by SetFileValidData) for this process (once; cached). False if unavailable.
pub(crate) fn enable_manage_volume_privilege() -> bool {
    static CACHE: OnceLock<bool> = OnceLock::new();
    *CACHE.get_or_init(|| enable_privilege(SE_MANAGE_VOLUME_NAME).is_ok())
}

/// A zero-filled, page-aligned buffer of `u64` words backed by `VirtualAlloc`.
pub struct MemBuffer {
    ptr: NonNull<u64>,
    words: usize,
    kind: PageKind,
    fallback: Option<String>,
}

// SAFETY: owns the allocation exclusively; VirtualAlloc memory has no thread affinity.
unsafe impl Send for MemBuffer {}

fn os_err() -> String {
    std::io::Error::last_os_error().to_string()
}

/// VirtualAlloc, or VirtualAllocExNuma with a preferred node.
fn virtual_alloc(size: usize, flags: VIRTUAL_ALLOCATION_TYPE, node: Option<u16>) -> *mut std::ffi::c_void {
    match node {
        // SAFETY: a null base address lets the system choose; `size` is non-zero.
        None => unsafe { VirtualAlloc(None, size, flags, PAGE_READWRITE) },
        // SAFETY: as above; the pseudo handle of the current process is always valid.
        Some(n) => unsafe { VirtualAllocExNuma(GetCurrentProcess(), None, size, flags, PAGE_READWRITE.0, u32::from(n)) },
    }
}

fn alloc_normal(bytes: usize, node: Option<u16>) -> Result<MemBuffer, AllocError> {
    let p = virtual_alloc(bytes, MEM_RESERVE | MEM_COMMIT, node);
    match NonNull::new(p.cast::<u64>()) {
        Some(ptr) => Ok(MemBuffer { ptr, words: bytes / 8, kind: PageKind::Normal, fallback: None }),
        None => Err(AllocError::Alloc { bytes, msg: os_err() }),
    }
}

fn alloc_large(bytes: usize, node: Option<u16>) -> Result<MemBuffer, AllocError> {
    let min = large_page_minimum();
    if min == 0 {
        return Err(AllocError::LargePagesUnsupported);
    }
    enable_lock_memory_privilege()?;
    let alloc_bytes = bytes.div_ceil(min).checked_mul(min).ok_or(AllocError::InvalidSize(bytes))?;
    // The size is a non-zero multiple of the large-page minimum.
    let p = virtual_alloc(alloc_bytes, MEM_LARGE_PAGES | MEM_RESERVE | MEM_COMMIT, node);
    match NonNull::new(p.cast::<u64>()) {
        Some(ptr) => Ok(MemBuffer { ptr, words: bytes / 8, kind: PageKind::Large, fallback: None }),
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
        Self::alloc_on(bytes, policy, None)
    }

    /// Like [`MemBuffer::alloc`], preferring physical memory on NUMA node `node` when given.
    pub fn alloc_on(bytes: usize, policy: PagePolicy, node: Option<u16>) -> Result<MemBuffer, AllocError> {
        if bytes == 0 || !bytes.is_multiple_of(8) {
            return Err(AllocError::InvalidSize(bytes));
        }
        match policy {
            PagePolicy::Normal => alloc_normal(bytes, node),
            PagePolicy::Large => alloc_large(bytes, node),
            PagePolicy::Auto => match alloc_large(bytes, node) {
                Ok(b) => Ok(b),
                Err(e) => {
                    let mut b = alloc_normal(bytes, node)?;
                    b.fallback = Some(e.to_string());
                    Ok(b)
                }
            },
        }
    }

    /// Query the working-set state of up to `max_samples` evenly spaced pages of the buffer.
    pub fn residency(&self, max_samples: usize) -> Result<Residency, PlatformError> {
        let page = if self.kind == PageKind::Large { large_page_minimum().max(4096) } else { 4096 } as u64;
        let pages = (self.len_bytes() as u64).div_ceil(page);
        let n = pages.min(max_samples.max(1) as u64);
        let base = self.ptr.as_ptr() as u64;
        let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = (0..n)
            .map(|k| PSAPI_WORKING_SET_EX_INFORMATION {
                VirtualAddress: (base + (k * pages / n) * page) as *mut std::ffi::c_void,
                ..Default::default()
            })
            .collect();
        let cb = u32::try_from(info.len() * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>())
            .map_err(|_| PlatformError::win32("QueryWorkingSetEx", "too many samples"))?;
        // SAFETY: `info` holds `n` initialised entries with VirtualAddress set and `cb` is its size in bytes; the
        // pseudo handle of the current process is always valid.
        unsafe { QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), cb) }
            .map_err(|e| PlatformError::win32("QueryWorkingSetEx", e))?;
        let mut r = Residency { sampled: n as u32, ..Residency::default() };
        let mut per_node: std::collections::BTreeMap<u16, u32> = std::collections::BTreeMap::new();
        for e in &info {
            // SAFETY: both union views are plain integers and the OS filled the whole word.
            let flags = unsafe { e.VirtualAttributes.Flags };
            // PSAPI_WORKING_SET_EX_BLOCK (psapi.h): Valid:1 @0, ShareCount:3, Win32Protection:11, Shared:1, Node:6 @16,
            // Locked:1, LargePage:1 @23, Reserved:7, Bad:1 @31.
            if flags & 1 == 0 {
                continue;
            }
            r.resident += 1;
            *per_node.entry(((flags >> 16) & 0x3F) as u16).or_insert(0) += 1;
            if flags & (1 << 23) != 0 {
                r.large += 1;
            }
            if flags & (1 << 31) != 0 {
                r.bad += 1;
            }
        }
        r.nodes = per_node.into_iter().collect();
        Ok(r)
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

/// Whether large pages can be used by this process: Ok with the large-page minimum when supported and the Lock pages in
/// memory right is held. Does not allocate.
pub fn large_pages_status() -> Result<usize, AllocError> {
    let min = large_page_minimum();
    if min == 0 {
        return Err(AllocError::LargePagesUnsupported);
    }
    enable_lock_memory_privilege()?;
    Ok(min)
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
    fn alloc_on_current_node() {
        let node = crate::numa_node_of(crate::current_processor()).expect("node");
        let b = MemBuffer::alloc_on(1 << 20, PagePolicy::Normal, Some(node)).expect("alloc_on");
        assert_eq!(b.len_bytes(), 1 << 20);
    }

    #[test]
    fn residency_of_written_buffer() {
        let mut b = MemBuffer::alloc(1 << 20, PagePolicy::Normal).expect("alloc");
        b.as_mut_slice().fill(1);
        let r = b.residency(1024).expect("residency");
        assert_eq!(r.sampled, 256);
        assert_eq!(r.resident, r.sampled);
        assert_eq!(r.nodes.iter().map(|n| n.1).sum::<u32>(), r.resident);
        assert_eq!(r.bad, 0);
        assert_eq!(b.residency(1).expect("residency").sampled, 1);
    }

    #[test]
    fn residency_of_large_buffer() {
        if let Ok(mut b) = MemBuffer::alloc(4 << 20, PagePolicy::Large) {
            b.as_mut_slice().fill(1);
            let r = b.residency(1024).expect("residency");
            assert_eq!(r.large, r.resident);
        }
    }

    #[test]
    fn large_pages_status_never_panics() {
        match large_pages_status() {
            Ok(min) => assert!(min > 0),
            Err(e) => assert!(matches!(
                e,
                AllocError::LargePagesUnsupported | AllocError::PrivilegeNotHeld | AllocError::Win32 { .. }
            )),
        }
    }

    #[test]
    fn query_helpers() {
        let m = large_page_minimum();
        assert!(m == 0 || m.is_power_of_two());
        assert!(total_physical_memory().is_some_and(|t| t > 0));
    }
}
