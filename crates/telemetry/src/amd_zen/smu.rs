//! Read-only AMD SMU PM-table access through the PawnIO RyzenSMU module.
//!
//! This module sends only SMU query messages (code name, table address/version, table transfer to DRAM). It never
//! writes registers or changes any setting.
use super::{PCI_MUTEX_NAME, ZenError};
use std::path::Path;
use std::time::Duration;

/// PM table version whose layout was verified on hardware (9950X3D, M11c spike).
pub const SMU_TABLE_GRANITE_RIDGE: u32 = 0x0062_0205;
/// RyzenSMU code name for Granite Ridge (measured on the 9950X3D).
pub const SMU_CODE_GRANITE_RIDGE: i64 = 17;
/// Module blob file name.
pub const SMU_MODULE_FILE: &str = "RyzenSMU.bin";

/// f32 indices in table 0x00620205.
pub(crate) const PPT_LIMIT: usize = 2;
pub(crate) const TDC_LIMIT: usize = 8;
pub(crate) const TDC_VALUE: usize = 9;
pub(crate) const EDC_LIMIT: usize = 63;
pub(crate) const EDC_VALUE: usize = 64;
/// 307 qwords.
pub(crate) const TABLE_FLOATS: usize = 613;

/// Lock wait for `resolve`, which runs only at open.
const RESOLVE_LOCK: Duration = Duration::from_millis(100);
/// Lock wait for `snapshot`; `sample()` must not block longer than this.
const SNAPSHOT_LOCK: Duration = Duration::from_millis(5);

/// Hardware seam for the SMU PM table (faked in tests).
pub trait SmuSource: Send {
    /// RyzenSMU code name of the CPU.
    fn code_name(&mut self) -> Result<i64, ZenError>;
    /// (table version, base address). Sends SMU query messages; holds the PCI mutex.
    fn resolve(&mut self) -> Result<(u32, u64), ZenError>;
    /// Refresh + read the first `floats` f32 of the table under ONE PCI-mutex guard. `Err(Busy)` on lock timeout.
    fn snapshot(&mut self, floats: usize) -> Result<Vec<f32>, ZenError>;
}

/// Real source over the PawnIO RyzenSMU module. Takes the same `Global\Access_PCI` mutex as the AMDFamily17 backend.
pub struct PawnioSmu {
    exec: pawnio::Executor,
    pci: Option<platform::NamedMutex>,
}

impl PawnioSmu {
    /// Load the library, open a handle and load `<dir>\RyzenSMU.bin`.
    pub fn open(module_dir: &Path) -> Result<PawnioSmu, ZenError> {
        let lib = pawnio::Library::load()?;
        let mut exec = lib.open()?;
        let path = module_dir.join(SMU_MODULE_FILE);
        let blob = std::fs::read(&path).map_err(|source| ZenError::ModuleMissing { path, source })?;
        exec.load_module(&blob)?;
        let pci = platform::NamedMutex::open_or_create(PCI_MUTEX_NAME).ok();
        Ok(PawnioSmu { exec, pci })
    }

    /// The only call site of `execute`; callers pass one of the four allowed ioctl names, with no input.
    fn call(exec: &mut pawnio::Executor, name: &'static str, out: &mut [u64]) -> Result<usize, ZenError> {
        Ok(exec.execute(name, &[], out)?)
    }
}

impl SmuSource for PawnioSmu {
    fn code_name(&mut self) -> Result<i64, ZenError> {
        let mut out = [0u64; 1];
        let n = Self::call(&mut self.exec, "ioctl_get_code_name", &mut out)?;
        if n < 1 {
            return Err(ZenError::Probe("code name query returned no value".into()));
        }
        Ok(out[0] as i64)
    }

    fn resolve(&mut self) -> Result<(u32, u64), ZenError> {
        let _guard = match &self.pci {
            Some(m) => Some(m.try_lock(RESOLVE_LOCK).ok_or(ZenError::Busy)?),
            None => None,
        };
        let mut out = [0u64; 2];
        let n = Self::call(&mut self.exec, "ioctl_resolve_pm_table", &mut out)?;
        if n < 2 {
            return Err(ZenError::Probe(format!("pm table resolve returned {n} values")));
        }
        Ok((out[0] as u32, out[1]))
    }

    fn snapshot(&mut self, floats: usize) -> Result<Vec<f32>, ZenError> {
        let _guard = match &self.pci {
            Some(m) => Some(m.try_lock(SNAPSHOT_LOCK).ok_or(ZenError::Busy)?),
            None => None,
        };
        let mut none: [u64; 0] = [];
        Self::call(&mut self.exec, "ioctl_update_pm_table", &mut none)?;
        let qwords = floats.div_ceil(2);
        let mut out = vec![0u64; qwords];
        let n = Self::call(&mut self.exec, "ioctl_read_pm_table", &mut out)?;
        if n < qwords {
            return Err(ZenError::Probe("short pm table read".into()));
        }
        let mut v = Vec::with_capacity(2 * qwords);
        for q in &out[..qwords] {
            v.push(f32::from_bits(*q as u32));
            v.push(f32::from_bits((*q >> 32) as u32));
        }
        v.truncate(floats);
        Ok(v)
    }
}

/// The values of one table snapshot used by the provider.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SmuValues {
    pub ppt_limit: f64,
    pub tdc: f64,
    pub tdc_limit: f64,
    pub edc: f64,
    pub edc_limit: f64,
}

/// Pick the provider's values out of a snapshot; `None` if the slice is too short, any value is non-finite, a limit
/// is <= 0, or a value is < 0.
pub(crate) fn extract(d: &[f32]) -> Option<SmuValues> {
    let g = |i: usize| d.get(i).copied().filter(|v| v.is_finite()).map(f64::from);
    let (ppt_limit, tdc, tdc_limit) = (g(PPT_LIMIT)?, g(TDC_VALUE)?, g(TDC_LIMIT)?);
    let (edc, edc_limit) = (g(EDC_VALUE)?, g(EDC_LIMIT)?);
    if ppt_limit <= 0.0 || tdc_limit <= 0.0 || edc_limit <= 0.0 || tdc < 0.0 || edc < 0.0 {
        return None;
    }
    Some(SmuValues { ppt_limit, tdc, tdc_limit, edc, edc_limit })
}
