//! Thread pinning.
use crate::{LogicalProcessor, PlatformError};
use std::marker::PhantomData;
use windows::Win32::System::SystemInformation::GROUP_AFFINITY;
use windows::Win32::System::Threading::{
    GetActiveProcessorGroupCount, GetCurrentProcessorNumberEx, GetCurrentThread, SetThreadGroupAffinity, SetThreadPriority,
    THREAD_PRIORITY_HIGHEST,
};

fn group_affinity_for(lp: LogicalProcessor) -> Result<GROUP_AFFINITY, PlatformError> {
    if lp.number >= 64 {
        return Err(PlatformError::InvalidLp(lp));
    }
    // SAFETY: plain query without arguments.
    let groups = unsafe { GetActiveProcessorGroupCount() };
    if lp.group >= groups {
        return Err(PlatformError::InvalidLp(lp));
    }
    Ok(GROUP_AFFINITY { Mask: 1usize << lp.number, Group: lp.group, Reserved: [0; 3] })
}

/// Pin the calling thread to one logical processor.
pub fn pin_current_thread(lp: LogicalProcessor) -> Result<(), PlatformError> {
    let aff = group_affinity_for(lp)?;
    // SAFETY: `aff` is a valid GROUP_AFFINITY; the pseudo handle of the current thread is always valid; the
    // previous-affinity out pointer is optional and omitted.
    let r = unsafe { SetThreadGroupAffinity(GetCurrentThread(), &aff, None) };
    if r.as_bool() {
        Ok(())
    } else {
        Err(PlatformError::win32("SetThreadGroupAffinity", std::io::Error::last_os_error()))
    }
}

/// Restores the thread's previous group affinity on drop. Not `Send`: it is tied to one thread.
pub struct AffinityGuard {
    prev: GROUP_AFFINITY,
    _not_send: PhantomData<*const ()>,
}

impl Drop for AffinityGuard {
    fn drop(&mut self) {
        // SAFETY: `prev` is a valid GROUP_AFFINITY captured from the kernel; the pseudo handle of the current
        // thread is always valid (the guard is !Send, so this runs on the pinned thread); failure is ignored.
        let _ = unsafe { SetThreadGroupAffinity(GetCurrentThread(), &self.prev, None) };
    }
}

/// Like [`pin_current_thread`], but restores the previous affinity when the guard drops. Nested guards restore in LIFO order.
pub fn pin_current_thread_scoped(lp: LogicalProcessor) -> Result<AffinityGuard, PlatformError> {
    let aff = group_affinity_for(lp)?;
    let mut prev = GROUP_AFFINITY::default();
    // SAFETY: `aff` is a valid GROUP_AFFINITY; the pseudo handle of the current thread is always valid; `prev`
    // is a valid out pointer for the duration of the call.
    let r = unsafe { SetThreadGroupAffinity(GetCurrentThread(), &aff, Some(&mut prev)) };
    if r.as_bool() {
        Ok(AffinityGuard { prev, _not_send: PhantomData })
    } else {
        Err(PlatformError::win32("SetThreadGroupAffinity", std::io::Error::last_os_error()))
    }
}

/// Raise the calling thread to `THREAD_PRIORITY_HIGHEST`.
pub fn raise_current_thread_priority() -> Result<(), PlatformError> {
    // SAFETY: the pseudo handle of the current thread is always valid.
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) }.map_err(|e| PlatformError::win32("SetThreadPriority", e))
}

/// The logical processor the calling thread is running on right now.
pub fn current_processor() -> LogicalProcessor {
    // SAFETY: the call only writes to the PROCESSOR_NUMBER out pointer we pass.
    let n = unsafe { GetCurrentProcessorNumberEx() };
    LogicalProcessor { group: n.Group, number: n.Number }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Topology;

    #[test]
    fn scoped_guard_nests_and_restores() {
        let order = Topology::detect().expect("topology").physical_first_order();
        if order.len() < 2 {
            return;
        }
        let (a, b) = (order[0], order[1]);
        std::thread::spawn(move || {
            let outer = pin_current_thread_scoped(a).expect("pin a");
            let inner = pin_current_thread_scoped(b).expect("pin b");
            std::thread::yield_now();
            assert_eq!(current_processor(), b);
            drop(inner);
            std::thread::yield_now();
            assert_eq!(current_processor(), a);
            drop(outer);
        })
        .join()
        .expect("thread");
    }
}
