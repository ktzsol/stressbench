//! Thread pinning.
use crate::{LogicalProcessor, PlatformError};
use windows::Win32::System::SystemInformation::GROUP_AFFINITY;
use windows::Win32::System::Threading::{
    GetActiveProcessorGroupCount, GetCurrentProcessorNumberEx, GetCurrentThread, SetThreadGroupAffinity,
};

/// Pin the calling thread to one logical processor.
pub fn pin_current_thread(lp: LogicalProcessor) -> Result<(), PlatformError> {
    if lp.number >= 64 {
        return Err(PlatformError::InvalidLp(lp));
    }
    // SAFETY: plain query without arguments.
    let groups = unsafe { GetActiveProcessorGroupCount() };
    if lp.group >= groups {
        return Err(PlatformError::InvalidLp(lp));
    }
    let aff = GROUP_AFFINITY { Mask: 1usize << lp.number, Group: lp.group, Reserved: [0; 3] };
    // SAFETY: `aff` is a valid GROUP_AFFINITY; the pseudo handle of the current thread is always valid; the
    // previous-affinity out pointer is optional and omitted.
    let r = unsafe { SetThreadGroupAffinity(GetCurrentThread(), &aff, None) };
    if r.as_bool() {
        Ok(())
    } else {
        Err(PlatformError::win32("SetThreadGroupAffinity", std::io::Error::last_os_error()))
    }
}

/// The logical processor the calling thread is running on right now.
pub fn current_processor() -> LogicalProcessor {
    // SAFETY: the call only writes to the PROCESSOR_NUMBER out pointer we pass.
    let n = unsafe { GetCurrentProcessorNumberEx() };
    LogicalProcessor { group: n.Group, number: n.Number }
}
