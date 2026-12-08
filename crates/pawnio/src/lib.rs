//! Minimal FFI wrapper over `PawnIOLib.dll` (the PawnIO driver user-mode library).
//!
//! The DLL is loaded by absolute path only (never via PATH) and every entry point is resolved at load time.
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

use serde::{Deserialize, Serialize};
use std::ffi::{CString, c_void};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// File name of the PawnIO user-mode library.
pub const LIB_FILE: &str = "PawnIOLib.dll";

/// `%ProgramFiles%\PawnIO\PawnIOLib.dll`; falls back to `C:\Program Files` when the variable is missing.
pub fn default_lib_path() -> PathBuf {
    let base = std::env::var_os("ProgramFiles").map_or_else(|| PathBuf::from(r"C:\Program Files"), PathBuf::from);
    base.join("PawnIO").join(LIB_FILE)
}

type Hresult = i32;
type VersionFn = unsafe extern "system" fn(*mut u32) -> Hresult;
type OpenFn = unsafe extern "system" fn(*mut *mut c_void) -> Hresult;
type LoadFn = unsafe extern "system" fn(*mut c_void, *const u8, usize) -> Hresult;
type ExecuteFn =
    unsafe extern "system" fn(*mut c_void, *const u8, *const u64, usize, *mut u64, usize, *mut usize) -> Hresult;
type CloseFn = unsafe extern "system" fn(*mut c_void) -> Hresult;

struct Inner {
    // Keeps the DLL mapped for as long as the function pointers below may be called.
    _lib: libloading::Library,
    version: VersionFn,
    open: OpenFn,
    load: LoadFn,
    execute: ExecuteFn,
    close: CloseFn,
    path: PathBuf,
}

/// A loaded PawnIOLib.
#[derive(Clone)]
pub struct Library {
    inner: Arc<Inner>,
}

impl fmt::Debug for Library {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Library").field("path", &self.inner.path).finish()
    }
}

/// Decoded library API version.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Version {
    /// Major.
    pub major: u32,
    /// Minor.
    pub minor: u32,
    /// Patch.
    pub patch: u32,
}

impl Version {
    /// Decode `(major << 16) | (minor << 8) | patch`.
    pub fn decode(raw: u32) -> Self {
        Self { major: raw >> 16, minor: (raw >> 8) & 0xFF, patch: raw & 0xFF }
    }
}

impl fmt::Display for Version {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.patch)
    }
}

/// Oldest PawnIOLib API version we accept (`pawnio_version`; PawnIO 2.2.0 reports 2.0.0).
pub const MIN_LIB_VERSION: Version = Version { major: 2, minor: 0, patch: 0 };

/// One line shown with every "PawnIO unavailable" message.
pub const INSTALL_HINT: &str =
    "hint: hardware telemetry needs the PawnIO driver (2.2.0 or newer): install it from https://pawnio.eu/ (the Stressbench installer can install it for you; the portable zip cannot)";

/// Errors from PawnIO.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The library could not be loaded.
    #[error("PawnIO library not loadable at {path}: {reason}")]
    NotInstalled {
        /// Attempted path.
        path: PathBuf,
        /// Why.
        reason: String,
    },
    /// An expected export is missing.
    #[error("PawnIOLib missing export {0}")]
    MissingSymbol(&'static str),
    /// A call returned a failure HRESULT.
    #[error("{call} failed: HRESULT 0x{hr:08X}")]
    Hresult {
        /// Call name.
        call: &'static str,
        /// The HRESULT bits.
        hr: u32,
    },
    /// Bad ioctl name.
    #[error("ioctl name must be 1..=31 ASCII bytes without NUL")]
    InvalidName,
    /// A module is already loaded.
    #[error("a module is already loaded on this handle")]
    AlreadyLoaded,
    /// No module is loaded.
    #[error("no module loaded")]
    NoModule,
    /// PawnIOLib is older than `MIN_LIB_VERSION`.
    #[error("PawnIO library API {found} is too old (need {required} or newer)")]
    TooOld {
        /// Reported version.
        found: Version,
        /// Minimum accepted version.
        required: Version,
    },
}

impl Error {
    /// `INSTALL_HINT` for NotInstalled, MissingSymbol, TooOld and a failed `pawnio_open` (driver not installed or
    /// not running); `None` otherwise.
    pub fn hint(&self) -> Option<&'static str> {
        match self {
            Error::NotInstalled { .. } | Error::MissingSymbol(_) | Error::TooOld { .. } => Some(INSTALL_HINT),
            Error::Hresult { call: "pawnio_open", .. } => Some(INSTALL_HINT),
            _ => None,
        }
    }
}

fn check_min(found: Version) -> Result<(), Error> {
    if found < MIN_LIB_VERSION { Err(Error::TooOld { found, required: MIN_LIB_VERSION }) } else { Ok(()) }
}

fn check(call: &'static str, hr: Hresult) -> Result<(), Error> {
    if hr < 0 { Err(Error::Hresult { call, hr: hr as u32 }) } else { Ok(()) }
}

/// Resolve one export and copy its function pointer out.
///
/// `T` must be the `extern "system"` fn-pointer type matching the documented signature of `name`.
fn resolve<T: Copy>(lib: &libloading::Library, name: &'static str) -> Result<T, Error> {
    let mut sym = name.as_bytes().to_vec();
    sym.push(0);
    // SAFETY: the caller supplies the fn-pointer type documented for this export; the pointer is copied out
    // and the library is kept alive alongside it in `Inner`.
    let s: libloading::Symbol<'_, T> = unsafe { lib.get(&*sym) }.map_err(|_| Error::MissingSymbol(name))?;
    Ok(*s)
}

fn validate_name(name: &str) -> Result<CString, Error> {
    let b = name.as_bytes();
    if b.is_empty() || b.len() > 31 || !b.is_ascii() || b.contains(&0) {
        return Err(Error::InvalidName);
    }
    CString::new(b).map_err(|_| Error::InvalidName)
}

impl Library {
    /// Load from the default install location.
    pub fn load() -> Result<Library, Error> {
        Self::load_from(&default_lib_path())
    }

    /// Load from an absolute path.
    pub fn load_from(path: &Path) -> Result<Library, Error> {
        let not_installed = |reason: String| Error::NotInstalled { path: path.to_path_buf(), reason };
        if !path.is_absolute() {
            return Err(not_installed("path must be absolute".into()));
        }
        use libloading::os::windows::{LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32, Library as WinLib};
        // SAFETY: loading PawnIOLib runs its DllMain; the path is absolute and the search flags restrict
        // dependency lookup to the DLL's own directory and System32 (no PATH search).
        let lib = unsafe { WinLib::load_with_flags(path, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32) }
            .map_err(|e| not_installed(e.to_string()))?;
        let lib: libloading::Library = lib.into();

        let version = resolve::<VersionFn>(&lib, "pawnio_version")?;
        let open = resolve::<OpenFn>(&lib, "pawnio_open")?;
        let load = resolve::<LoadFn>(&lib, "pawnio_load")?;
        let execute = resolve::<ExecuteFn>(&lib, "pawnio_execute")?;
        let close = resolve::<CloseFn>(&lib, "pawnio_close")?;
        Ok(Library { inner: Arc::new(Inner { _lib: lib, version, open, load, execute, close, path: path.to_path_buf() }) })
    }

    /// Path the library was loaded from.
    pub fn path(&self) -> &Path {
        &self.inner.path
    }

    /// Library API version (`pawnio_version`).
    pub fn version(&self) -> Result<Version, Error> {
        let mut raw = 0u32;
        // SAFETY: `raw` is a valid out pointer for the duration of the call.
        let hr = unsafe { (self.inner.version)(&mut raw) };
        check("pawnio_version", hr)?;
        Ok(Version::decode(raw))
    }

    /// Open a driver handle (`pawnio_open`).
    pub fn open(&self) -> Result<Executor, Error> {
        check_min(self.version()?)?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        // SAFETY: `handle` is a valid out pointer for the duration of the call.
        let hr = unsafe { (self.inner.open)(&mut handle) };
        if hr < 0 {
            if !handle.is_null() {
                // SAFETY: handle came from pawnio_open and is closed exactly once here.
                let _ = unsafe { (self.inner.close)(handle) };
            }
            return Err(Error::Hresult { call: "pawnio_open", hr: hr as u32 });
        }
        if handle.is_null() {
            return Err(Error::Hresult { call: "pawnio_open", hr: 0x8000_4005 });
        }
        Ok(Executor { lib: self.clone(), handle, loaded: false })
    }
}

/// One open driver handle, holding at most one loaded module. Send but not Sync.
pub struct Executor {
    lib: Library,
    handle: *mut c_void,
    loaded: bool,
}

// SAFETY: the handle is an opaque driver handle without thread affinity; `Executor` takes `&mut self`
// for every call, so it is never used from two threads at once. It is deliberately not Sync.
unsafe impl Send for Executor {}

impl Executor {
    /// Load a signed module blob. Fails with `AlreadyLoaded` if one is loaded.
    pub fn load_module(&mut self, blob: &[u8]) -> Result<(), Error> {
        if self.loaded {
            return Err(Error::AlreadyLoaded);
        }
        // SAFETY: handle is open; blob pointer/length describe a valid readable slice.
        let hr = unsafe { (self.lib.inner.load)(self.handle, blob.as_ptr(), blob.len()) };
        check("pawnio_load", hr)?;
        self.loaded = true;
        Ok(())
    }

    /// Run a module ioctl. `input` and `output` are u64 counts. Returns the number of u64s written.
    pub fn execute(&mut self, name: &str, input: &[u64], output: &mut [u64]) -> Result<usize, Error> {
        let cname = validate_name(name)?;
        if !self.loaded {
            return Err(Error::NoModule);
        }
        let mut ret: usize = 0;
        // SAFETY: handle is open; `cname` is NUL-terminated; in/out pointers and element counts come from
        // live slices; `ret` is a valid out pointer.
        let hr = unsafe {
            (self.lib.inner.execute)(
                self.handle,
                cname.as_ptr().cast(),
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                output.len(),
                &mut ret,
            )
        };
        check("pawnio_execute", hr)?;
        Ok(ret.min(output.len()))
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: handle came from pawnio_open and is closed exactly once.
            let _ = unsafe { (self.lib.inner.close)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// Best-effort detection result.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Probe {
    /// Path tried.
    pub lib_path: String,
    /// Whether the DLL loaded with all exports.
    pub lib_loaded: bool,
    /// Library API version.
    pub lib_version: Option<String>,
    /// Whether the driver handle opened.
    pub driver_open: bool,
    /// First failure, if any.
    pub error: Option<String>,
}

/// Best-effort detection: load, version, open, drop. Never panics, never fails.
pub fn probe() -> Probe {
    let path = default_lib_path();
    let mut p = Probe { lib_path: path.display().to_string(), ..Probe::default() };
    let lib = match Library::load_from(&path) {
        Ok(l) => l,
        Err(e) => {
            p.error = Some(e.to_string());
            return p;
        }
    };
    p.lib_loaded = true;
    match lib.version() {
        Ok(v) => p.lib_version = Some(v.to_string()),
        Err(e) => p.error = Some(e.to_string()),
    }
    match lib.open() {
        Ok(_exec) => p.driver_open = true,
        Err(e) => {
            if p.error.is_none() {
                p.error = Some(e.to_string());
            }
        }
    }
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn name_validation() {
        assert!(validate_name("ioctl_read_msr").is_ok());
        assert!(matches!(validate_name(""), Err(Error::InvalidName)));
        assert!(matches!(validate_name(&"a".repeat(32)), Err(Error::InvalidName)));
        assert!(validate_name(&"a".repeat(31)).is_ok());
        assert!(matches!(validate_name("a\0b"), Err(Error::InvalidName)));
        assert!(matches!(validate_name("caf\u{e9}"), Err(Error::InvalidName)));
    }

    #[test]
    fn missing_absolute_path_has_hint() {
        let p = std::env::temp_dir().join("stressbench-no-such-dir-7f3a9c").join("PawnIOLib.dll");
        assert!(p.is_absolute());
        assert!(!p.exists());
        let Err(e) = Library::load_from(&p) else { panic!("load_from unexpectedly succeeded") };
        assert!(matches!(e, Error::NotInstalled { .. }));
        assert_eq!(e.hint(), Some(INSTALL_HINT));
    }

    #[test]
    fn version_decode_display() {
        let v = Version::decode(0x0002_0200);
        assert_eq!(v, Version { major: 2, minor: 2, patch: 0 });
        assert_eq!(v.to_string(), "2.2.0");
    }

    #[test]
    fn negative_hresult_is_err() {
        assert!(check("x", 0).is_ok());
        assert!(check("x", 1).is_ok());
        assert!(matches!(check("x", 0x8000_4005u32 as i32), Err(Error::Hresult { hr: 0x8000_4005, .. })));
    }

    #[test]
    fn version_ordering() {
        let v = |major, minor, patch| Version { major, minor, patch };
        assert!(v(2, 0, 0) < v(2, 0, 1));
        assert!(v(2, 0, 1) < v(2, 1, 0));
        assert!(v(2, 1, 0) < v(3, 0, 0));
        assert_eq!(Version::decode(0x0002_0000), MIN_LIB_VERSION);
    }

    #[test]
    fn min_version_check() {
        assert!(check_min(MIN_LIB_VERSION).is_ok());
        assert!(check_min(Version { major: 2, minor: 2, patch: 0 }).is_ok());
        let e = check_min(Version { major: 1, minor: 9, patch: 9 }).unwrap_err();
        assert!(matches!(e, Error::TooOld { .. }));
        assert_eq!(e.to_string(), "PawnIO library API 1.9.9 is too old (need 2.0.0 or newer)");
    }

    #[test]
    fn hint_per_variant() {
        let some = |e: Error| e.hint() == Some(INSTALL_HINT);
        assert!(some(Error::NotInstalled { path: PathBuf::from("x"), reason: "r".into() }));
        assert!(some(Error::MissingSymbol("pawnio_open")));
        assert!(some(Error::TooOld { found: Version::decode(0x0001_0000), required: MIN_LIB_VERSION }));
        assert!(some(Error::Hresult { call: "pawnio_open", hr: 0x8007_0002 }));
        assert!(Error::Hresult { call: "pawnio_load", hr: 1 }.hint().is_none());
        assert!(Error::Hresult { call: "pawnio_version", hr: 1 }.hint().is_none());
        assert!(Error::InvalidName.hint().is_none());
        assert!(Error::AlreadyLoaded.hint().is_none());
        assert!(Error::NoModule.hint().is_none());
    }

    #[test]
    fn default_path_shape() {
        assert!(default_lib_path().ends_with(r"PawnIO\PawnIOLib.dll"));
    }

    #[test]
    fn relative_path_rejected() {
        assert!(matches!(Library::load_from(Path::new("PawnIOLib.dll")), Err(Error::NotInstalled { .. })));
    }
}
