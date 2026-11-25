//! Cross-process named mutex.
use crate::PlatformError;
use std::marker::PhantomData;
use std::time::Duration;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_ABANDONED, WAIT_OBJECT_0};
use windows::Win32::System::Threading::{
    CreateMutexW, MUTEX_MODIFY_STATE, OpenMutexW, ReleaseMutex, SYNCHRONIZATION_SYNCHRONIZE, WaitForSingleObject,
};
use windows::core::PCWSTR;

/// A Win32 named mutex (cross-process).
pub struct NamedMutex {
    handle: HANDLE,
}

// SAFETY: a kernel mutex handle may be used from any thread; ownership of the mutex itself is per thread and
// is tracked by the kernel, not by this struct.
unsafe impl Send for NamedMutex {}
// SAFETY: see above; all operations on the handle are thread-safe kernel calls.
unsafe impl Sync for NamedMutex {}

impl NamedMutex {
    /// Create the named mutex, or open it if it already exists.
    pub fn open_or_create(name: &str) -> Result<NamedMutex, PlatformError> {
        let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call; no security attributes.
        let created = unsafe { CreateMutexW(None, false, PCWSTR(wide.as_ptr())) };
        match created {
            Ok(handle) => Ok(NamedMutex { handle }),
            Err(create_err) => {
                // SAFETY: `wide` is a NUL-terminated UTF-16 string that outlives the call.
                let opened = unsafe { OpenMutexW(SYNCHRONIZATION_SYNCHRONIZE | MUTEX_MODIFY_STATE, false, PCWSTR(wide.as_ptr())) };
                match opened {
                    Ok(handle) => Ok(NamedMutex { handle }),
                    Err(_) => Err(PlatformError::win32("CreateMutexW", create_err)),
                }
            }
        }
    }

    /// Wait up to `timeout` for ownership. `None` on timeout or failure.
    pub fn try_lock(&self, timeout: Duration) -> Option<NamedMutexGuard<'_>> {
        let ms = u32::try_from(timeout.as_millis()).unwrap_or(u32::MAX - 1);
        // SAFETY: `handle` is a valid mutex handle owned by `self`.
        let r = unsafe { WaitForSingleObject(self.handle, ms) };
        if r == WAIT_OBJECT_0 || r == WAIT_ABANDONED { Some(NamedMutexGuard { m: self, _not_send: PhantomData }) } else { None }
    }
}

impl Drop for NamedMutex {
    fn drop(&mut self) {
        // SAFETY: the handle is valid and closed exactly once.
        let _ = unsafe { CloseHandle(self.handle) };
    }
}

/// Releases the mutex on drop. Not `Send`: mutex ownership is per thread.
pub struct NamedMutexGuard<'a> {
    m: &'a NamedMutex,
    _not_send: PhantomData<*const ()>,
}

impl Drop for NamedMutexGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: the guard proves the current thread owns the mutex (it is !Send); failure is ignored.
        let _ = unsafe { ReleaseMutex(self.m.handle) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn lock_is_exclusive_across_threads() {
        let name = format!("Local\\stressbench-test-{}", std::process::id());
        let m = Arc::new(NamedMutex::open_or_create(&name).expect("create"));
        let g = m.try_lock(Duration::from_millis(100)).expect("first lock");
        let m2 = m.clone();
        let busy = std::thread::spawn(move || m2.try_lock(Duration::from_millis(10)).is_none()).join().expect("thread");
        assert!(busy);
        drop(g);
        let m3 = m.clone();
        let free = std::thread::spawn(move || m3.try_lock(Duration::from_millis(100)).is_some()).join().expect("thread");
        assert!(free);
    }
}
