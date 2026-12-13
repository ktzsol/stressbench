//! The Windows system directory, from the OS rather than from the (user-controllable) environment.
use std::path::PathBuf;

/// Absolute path of the Windows system directory (GetSystemDirectoryW, e.g. C:\Windows\System32); `None` on failure or
/// off Windows.
#[cfg(windows)]
pub fn system_directory() -> Option<PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use windows::Win32::System::SystemInformation::GetSystemDirectoryW;

    let mut buf = vec![0u16; 260];
    // SAFETY: `buf` is a live, writable buffer of `buf.len()` u16 and the API writes at most that many, NUL included.
    let mut n = unsafe { GetSystemDirectoryW(Some(&mut buf)) } as usize;
    if n > buf.len() {
        // Too small: the return value is the required size including the terminating NUL.
        buf.resize(n, 0);
        // SAFETY: as above, with the resized buffer.
        n = unsafe { GetSystemDirectoryW(Some(&mut buf)) } as usize;
    }
    if n == 0 || n > buf.len() {
        return None;
    }
    Some(PathBuf::from(std::ffi::OsString::from_wide(&buf[..n])))
}

/// Absolute path of the Windows system directory; always `None` off Windows.
#[cfg(not(windows))]
pub fn system_directory() -> Option<PathBuf> {
    None
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn system_directory_is_system32() {
        let d = system_directory().expect("system directory");
        assert!(d.is_absolute(), "{d:?}");
        assert!(d.exists(), "{d:?}");
        assert!(d.file_name().unwrap().eq_ignore_ascii_case("System32"), "{d:?}");
    }
}
