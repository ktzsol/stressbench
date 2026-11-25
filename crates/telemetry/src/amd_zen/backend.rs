//! Hardware access seam and the PawnIO implementation.
use super::{MODULE_FILE, PCI_MUTEX_NAME, ZenError};
use platform::LogicalProcessor;
use std::path::Path;
use std::time::{Duration, Instant};

/// Hardware access seam, so the provider logic can be unit-tested with a fake.
pub trait ZenBackend: Send {
    /// Pin the calling thread to `lp` (scoped guard), read every MSR in `msrs` back-to-back into `out` (same length),
    /// then restore affinity. Returns the Instant taken right after the last read, before the guard drops.
    fn read_msrs_on(&mut self, lp: LogicalProcessor, msrs: &[u32], out: &mut [u64]) -> Result<Instant, ZenError>;
    /// SMN read. The real backend holds `PCI_MUTEX_NAME` for the call (try_lock 2 ms; timeout is `Err(Busy)`).
    fn read_smn(&mut self, addr: u32) -> Result<u32, ZenError>;
}

/// Real backend over the PawnIO AMDFamily17 module.
pub struct PawnioBackend {
    exec: pawnio::Executor,
    pci: Option<platform::NamedMutex>,
}

impl PawnioBackend {
    /// Load the library, open a handle and load `<dir>\AMDFamily17.bin`.
    pub fn open(module_dir: &Path) -> Result<PawnioBackend, ZenError> {
        let lib = pawnio::Library::load()?;
        let mut exec = lib.open()?;
        let path = module_dir.join(MODULE_FILE);
        let blob = std::fs::read(&path).map_err(|source| ZenError::ModuleMissing { path, source })?;
        exec.load_module(&blob)?;
        let pci = platform::NamedMutex::open_or_create(PCI_MUTEX_NAME).ok();
        Ok(PawnioBackend { exec, pci })
    }
}

impl ZenBackend for PawnioBackend {
    fn read_msrs_on(&mut self, lp: LogicalProcessor, msrs: &[u32], out: &mut [u64]) -> Result<Instant, ZenError> {
        if msrs.len() != out.len() {
            return Err(ZenError::Probe("msr buffer length mismatch".into()));
        }
        let _guard = platform::pin_current_thread_scoped(lp)?;
        for (msr, slot) in msrs.iter().zip(out.iter_mut()) {
            let mut o = [0u64; 1];
            let n = self.exec.execute("ioctl_read_msr", &[u64::from(*msr)], &mut o)?;
            if n != 1 {
                return Err(ZenError::Probe(format!("ioctl_read_msr {msr:#x} returned {n} values")));
            }
            *slot = o[0];
        }
        Ok(Instant::now())
    }

    fn read_smn(&mut self, addr: u32) -> Result<u32, ZenError> {
        let _lock = match &self.pci {
            Some(m) => Some(m.try_lock(Duration::from_millis(2)).ok_or(ZenError::Busy)?),
            None => None,
        };
        let mut o = [0u64; 1];
        let n = self.exec.execute("ioctl_read_smn", &[u64::from(addr)], &mut o)?;
        if n != 1 {
            return Err(ZenError::Probe(format!("ioctl_read_smn {addr:#x} returned {n} values")));
        }
        Ok(o[0] as u32)
    }
}
