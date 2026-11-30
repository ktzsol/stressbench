//! File / directory ACL check: can a principal other than SYSTEM / Administrators / TrustedInstaller modify a path?

use std::path::Path;

/// One access-control entry reduced to what the classifier needs.
#[derive(Debug, Clone)]
pub struct Ace {
    /// Raw `ACE_HEADER.AceType`.
    pub ace_type: u8,
    /// Raw `ACE_HEADER.AceFlags`.
    pub flags: u8,
    /// Access mask.
    pub mask: u32,
    /// String SID of the trustee ("" when it could not be determined).
    pub sid: String,
}

const SYSTEM: &str = "S-1-5-18";
const ADMINS: &str = "S-1-5-32-544";
const TRUSTED_INSTALLER: &str = "S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464";
const CREATOR_OWNER: &str = "S-1-3-0";
const INHERIT_ONLY_ACE: u8 = 0x08;
const WRITE_MASK: u32 =
    0x2 | 0x4 | 0x10 | 0x40 | 0x1_0000 | 0x4_0000 | 0x8_0000 | 0x1000_0000 | 0x4000_0000 | 0x0200_0000;

fn trusted(sid: &str) -> bool {
    sid == SYSTEM || sid == ADMINS || sid == TRUSTED_INSTALLER
}

/// Pure classifier (fails closed). `owner` and `Ace::sid` are string SIDs; `dacl == None` means a NULL DACL.
pub fn classify_writable(owner: Option<&str>, dacl: Option<&[Ace]>) -> bool {
    match owner {
        Some(o) if trusted(o) => {}
        _ => return true,
    }
    let Some(aces) = dacl else { return true };
    for a in aces {
        if a.flags & INHERIT_ONLY_ACE != 0 {
            continue;
        }
        if matches!(a.ace_type, 1 | 6 | 0x0A | 0x0C) {
            continue;
        }
        if !trusted(&a.sid) && a.sid != CREATOR_OWNER && a.mask & WRITE_MASK != 0 {
            return true;
        }
    }
    false
}

/// True when a principal other than SYSTEM / BUILTIN\Administrators / TrustedInstaller can modify `path` (file or
/// directory): its owner is not one of those, or its DACL is NULL, or a non-inherit-only allow ACE grants a
/// write-class right to any other SID. Err only when the security descriptor cannot be read.
pub fn writable_by_non_admins(path: &Path) -> Result<bool, String> {
    imp::writable_by_non_admins(path)
}

#[cfg(windows)]
mod imp {
    use super::{Ace, classify_writable};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use windows::Win32::Foundation::{ERROR_SUCCESS, HLOCAL, LocalFree};
    use windows::Win32::Security::Authorization::{ConvertSidToStringSidW, GetNamedSecurityInfoW, SE_FILE_OBJECT};
    use windows::Win32::Security::{
        ACE_HEADER, ACL, DACL_SECURITY_INFORMATION, GetAce, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
    };
    use windows::core::{PCWSTR, PWSTR};

    /// Frees a `LocalAlloc`-ed block on drop.
    struct LocalGuard(*mut core::ffi::c_void);
    impl Drop for LocalGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: the pointer came from a Win32 call documented to allocate with LocalAlloc and is freed once.
                unsafe {
                    LocalFree(Some(HLOCAL(self.0)));
                }
            }
        }
    }

    /// String form of a SID; "" when it cannot be converted.
    ///
    /// # Safety
    /// `sid` must point to a valid SID that outlives the call.
    unsafe fn sid_string(sid: PSID) -> String {
        let mut out = PWSTR::null();
        // SAFETY: the caller guarantees `sid` is valid; `out` is a valid out-pointer.
        if unsafe { ConvertSidToStringSidW(sid, &mut out) }.is_err() {
            return String::new();
        }
        let _g = LocalGuard(out.0.cast());
        // SAFETY: on success `out` is a NUL-terminated UTF-16 string.
        unsafe { out.to_string() }.unwrap_or_default()
    }

    pub(super) fn writable_by_non_admins(path: &Path) -> Result<bool, String> {
        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(core::iter::once(0)).collect();
        let mut owner = PSID::default();
        let mut dacl: *mut ACL = core::ptr::null_mut();
        let mut sd = PSECURITY_DESCRIPTOR::default();
        // SAFETY: `wide` is NUL-terminated and outlives the call; all out-pointers are valid locals.
        let rc = unsafe {
            GetNamedSecurityInfoW(
                PCWSTR(wide.as_ptr()),
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                Some(&mut owner),
                None,
                Some(&mut dacl),
                None,
                &mut sd,
            )
        };
        let _guard = LocalGuard(sd.0);
        if rc != ERROR_SUCCESS {
            return Err(format!("GetNamedSecurityInfoW {}: error {}", path.display(), rc.0));
        }
        let owner_s = if owner.0.is_null() {
            None
        } else {
            // SAFETY: `owner` points into the security descriptor kept alive by `_guard`.
            Some(unsafe { sid_string(owner) })
        };
        if dacl.is_null() {
            return Ok(classify_writable(owner_s.as_deref(), None));
        }
        // SAFETY: `dacl` is non-null and points into the descriptor kept alive by `_guard`.
        let count = unsafe { (*dacl).AceCount };
        let mut aces = Vec::with_capacity(count as usize);
        for i in 0..u32::from(count) {
            let mut p: *mut core::ffi::c_void = core::ptr::null_mut();
            // SAFETY: `dacl` is valid and `i < AceCount`.
            if unsafe { GetAce(dacl, i, &mut p) }.is_err() || p.is_null() {
                return Err(format!("GetAce {}: entry {i} unreadable", path.display()));
            }
            // SAFETY: GetAce returned a pointer to an ACE, which begins with an ACE_HEADER.
            let h = unsafe { core::ptr::read_unaligned(p.cast::<ACE_HEADER>()) };
            let size = usize::from(h.AceSize);
            let mask = if size >= 8 {
                // SAFETY: the ACE is at least 8 bytes; the mask is the u32 at offset 4.
                unsafe { core::ptr::read_unaligned(p.cast::<u8>().add(4).cast::<u32>()) }
            } else {
                // Malformed: treat as granting everything (fail closed).
                u32::MAX
            };
            // Only the plain ACCESS_ALLOWED_ACE layout (SID at offset 8) is parsed; others stay untrusted.
            let sid = if h.AceType == 0 && size >= 12 {
                // SAFETY: the SID starts at offset 8 inside the ACE and lives as long as the descriptor.
                unsafe { sid_string(PSID(p.cast::<u8>().add(8).cast())) }
            } else {
                String::new()
            };
            aces.push(Ace { ace_type: h.AceType, flags: h.AceFlags, mask, sid });
        }
        Ok(classify_writable(owner_s.as_deref(), Some(&aces)))
    }
}

#[cfg(not(windows))]
mod imp {
    use std::path::Path;

    pub(super) fn writable_by_non_admins(_path: &Path) -> Result<bool, String> {
        Err("ACL checks are only supported on Windows".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ace(ace_type: u8, flags: u8, mask: u32, sid: &str) -> Ace {
        Ace { ace_type, flags, mask, sid: sid.to_owned() }
    }

    #[test]
    fn trusted_only_is_protected() {
        let d = [ace(0, 0, 0x1f01ff, SYSTEM), ace(0, 0, 0x1f01ff, ADMINS), ace(0, 0, 0x1f01ff, TRUSTED_INSTALLER)];
        assert!(!classify_writable(Some(ADMINS), Some(&d)));
    }

    #[test]
    fn users_read_execute_is_protected() {
        let d = [ace(0, 0, 0x1200a9, "S-1-5-32-545")];
        assert!(!classify_writable(Some(SYSTEM), Some(&d)));
    }

    #[test]
    fn authenticated_users_modify_is_writable() {
        let d = [ace(0, 0, 0x1301bf, "S-1-5-11")];
        assert!(classify_writable(Some(ADMINS), Some(&d)));
    }

    #[test]
    fn inherit_only_creator_owner_is_ignored() {
        let d = [ace(0, 0x08 | 0x03, 0x1000_0000, CREATOR_OWNER)];
        assert!(!classify_writable(Some(ADMINS), Some(&d)));
        let d = [ace(0, 0x08, 0x1000_0000, "S-1-5-11")];
        assert!(!classify_writable(Some(ADMINS), Some(&d)));
    }

    #[test]
    fn untrusted_or_missing_owner_is_writable() {
        assert!(classify_writable(Some("S-1-5-21-1-2-3-1001"), Some(&[])));
        assert!(classify_writable(None, Some(&[])));
    }

    #[test]
    fn null_dacl_is_writable() {
        assert!(classify_writable(Some(ADMINS), None));
    }

    #[test]
    fn unknown_ace_type_fails_closed() {
        assert!(classify_writable(Some(ADMINS), Some(&[ace(0x55, 0, 0x2, "S-1-5-11")])));
        assert!(classify_writable(Some(ADMINS), Some(&[ace(5, 0, 0x2, "")])));
        assert!(!classify_writable(Some(ADMINS), Some(&[ace(1, 0, 0x2, "S-1-5-11")])));
    }

    #[cfg(windows)]
    #[test]
    fn live_system32_is_protected() {
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        assert_eq!(writable_by_non_admins(&std::path::PathBuf::from(root).join("System32")), Ok(false));
    }

    #[cfg(windows)]
    #[test]
    fn live_fresh_temp_dir_is_writable() {
        let d = std::env::temp_dir().join(format!("sb-acl-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let r = writable_by_non_admins(&d);
        let _ = std::fs::remove_dir_all(&d);
        assert_eq!(r, Ok(true));
    }

    #[cfg(windows)]
    #[test]
    fn live_missing_path_errs() {
        assert!(writable_by_non_admins(Path::new(r"C:\definitely\not\here\sb-acl")).is_err());
    }
}
