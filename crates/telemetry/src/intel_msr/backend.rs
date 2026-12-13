//! Hardware access seam and the PawnIO implementation.
use super::{IntelError, MODULE_FILE};
use platform::LogicalProcessor;
use std::path::Path;
use std::time::Instant;

/// Hardware access seam, so the provider logic can be unit-tested with a fake.
pub trait IntelBackend: Send {
    /// Pin the calling thread to `lp` (scoped guard), read every MSR in `msrs` back-to-back, restore affinity.
    /// `out[i]` is `Some(value)`, or `None` if that one MSR read failed. `Err` only when the whole call fails (length
    /// mismatch, pinning failed). Returns the Instant taken right after the last read.
    fn read_msrs_on(
        &mut self,
        lp: LogicalProcessor,
        msrs: &[u32],
        out: &mut [Option<u64>],
    ) -> Result<Instant, IntelError>;
}

/// Real backend over the PawnIO IntelMSR module (read-only: only `ioctl_read_msr` is ever executed).
pub struct PawnioBackend {
    exec: pawnio::Executor,
}

impl PawnioBackend {
    /// Load the library, open a handle and load `<dir>\IntelMSR.bin`.
    pub fn open(module_dir: &Path) -> Result<PawnioBackend, IntelError> {
        let lib = pawnio::Library::load()?;
        let mut exec = lib.open()?;
        let path = module_dir.join(MODULE_FILE);
        let blob = std::fs::read(&path).map_err(|source| IntelError::ModuleMissing { path, source })?;
        exec.load_module(&blob)?;
        Ok(PawnioBackend { exec })
    }
}

impl IntelBackend for PawnioBackend {
    fn read_msrs_on(
        &mut self,
        lp: LogicalProcessor,
        msrs: &[u32],
        out: &mut [Option<u64>],
    ) -> Result<Instant, IntelError> {
        if msrs.len() != out.len() {
            return Err(IntelError::Probe("msr buffer length mismatch".into()));
        }
        let _guard = platform::pin_current_thread_scoped(lp)?;
        for (msr, slot) in msrs.iter().zip(out.iter_mut()) {
            let mut o = [0u64; 1];
            // One failing optional MSR must not cost the others on this core: record None and carry on.
            *slot = match self.exec.execute("ioctl_read_msr", &[u64::from(*msr)], &mut o) {
                Ok(1) => Some(o[0]),
                _ => None,
            };
        }
        Ok(Instant::now())
    }
}
