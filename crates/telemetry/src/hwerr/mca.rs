//! AMD SMCA machine-check bank polling through a [`ZenBackend`] (read-only).
use super::{HwComponent, HwError, HwErrorOrigin, HwErrorSource, HwSeverity};
use crate::amd_zen::{PawnioBackend, ZenBackend, ZenError, require_zen_cpu};
use platform::LogicalProcessor;
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

/// MCG_CAP: bits 7:0 are the bank count.
pub const MCG_CAP: u32 = 0x179;
/// MCA_STATUS of bank 0 (SMCA); + 0x10 per bank. ADDR = status + 1, MISC0 = status + 2.
pub const SMCA_STATUS_BASE: u32 = 0xC000_2001;
/// Minimum interval between two scans in `poll()`.
pub const MCA_POLL_INTERVAL: Duration = Duration::from_millis(1000);

/// Decoded MCA_STATUS flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McaStatus {
    /// Raw register value.
    pub raw: u64,
    /// Bit 63: valid.
    pub val: bool,
    /// Bit 62: overflow.
    pub overflow: bool,
    /// Bit 61: uncorrected.
    pub uc: bool,
    /// Bit 60: enabled.
    pub en: bool,
    /// Bit 59: MISC valid.
    pub miscv: bool,
    /// Bit 58: ADDR valid.
    pub addrv: bool,
    /// Bit 57: processor context corrupt.
    pub pcc: bool,
    /// Bit 44: deferred.
    pub deferred: bool,
}

/// Decode the flag bits of an MCA_STATUS value.
pub fn decode_status(raw: u64) -> McaStatus {
    let bit = |n: u32| raw >> n & 1 == 1;
    McaStatus {
        raw,
        val: bit(63),
        overflow: bit(62),
        uc: bit(61),
        en: bit(60),
        miscv: bit(59),
        addrv: bit(58),
        pcc: bit(57),
        deferred: bit(44),
    }
}

/// Severity of a valid status.
pub fn severity_of(s: &McaStatus) -> HwSeverity {
    if s.uc && s.pcc {
        HwSeverity::Fatal
    } else if s.uc {
        HwSeverity::Uncorrected
    } else if s.deferred {
        HwSeverity::Deferred
    } else {
        HwSeverity::Corrected
    }
}

/// Polls the SMCA status registers of every logical processor.
pub struct McaPoller<B: ZenBackend> {
    backend: B,
    lps: Vec<LogicalProcessor>,
    apic: HashMap<LogicalProcessor, u32>,
    /// Maximum bank count over all LPs.
    banks: u32,
    /// Bank count of each LP (parallel to `lps`); MCG_CAP differs per LP (measured: 32 on some, 7 on the rest).
    lp_banks: Vec<usize>,
    status_msrs: Vec<u32>,
    last: HashMap<(LogicalProcessor, u32), u64>,
    pending: Vec<HwError>,
    last_poll: Instant,
    interval: Duration,
}

struct Hit {
    lp: LogicalProcessor,
    bank: u32,
    status: McaStatus,
    addr: Option<u64>,
    misc: Option<u64>,
}

impl<B: ZenBackend> McaPoller<B> {
    /// Read MCG_CAP, then take the baseline (a full read of every LP) before returning.
    pub fn with_backend(
        mut backend: B,
        lps: Vec<LogicalProcessor>,
        apic: HashMap<LogicalProcessor, u32>,
        interval: Duration,
    ) -> Result<Self, ZenError> {
        let Some(&first) = lps.first() else {
            return Err(ZenError::Probe("no logical processors for MCA polling".into()));
        };
        let mut lp_banks = Vec::with_capacity(lps.len());
        for &lp in &lps {
            let mut cap = [0u64; 1];
            backend.read_msrs_on(lp, &[MCG_CAP], &mut cap)?;
            lp_banks.push(usize::try_from((cap[0] & 0xFF).min(64)).unwrap_or(0));
        }
        let banks = u32::try_from(lp_banks.iter().copied().max().unwrap_or(0)).unwrap_or(0);
        if banks == 0 {
            return Err(ZenError::Probe(format!("MCG_CAP of {first:?} and all other LPs report no MCA banks")));
        }
        let status_msrs = (0..banks).map(|b| SMCA_STATUS_BASE + 0x10 * b).collect();
        let mut p = Self {
            backend,
            lps,
            apic,
            banks,
            lp_banks,
            status_msrs,
            last: HashMap::new(),
            pending: Vec::new(),
            last_poll: Instant::now(),
            interval,
        };
        let baseline = p.scan(true)?;
        p.pending = baseline;
        p.last_poll = Instant::now();
        Ok(p)
    }

    /// Largest MCA bank count of any processor.
    pub fn banks(&self) -> u32 {
        self.banks
    }

    /// One pass over every LP. `baseline` marks hits as pre-existing and makes a read failure fatal.
    fn scan(&mut self, baseline: bool) -> Result<Vec<HwError>, ZenError> {
        let mut hits: Vec<Hit> = Vec::new();
        for i in 0..self.lps.len() {
            let lp = self.lps[i];
            let n = self.lp_banks[i];
            if n == 0 {
                continue;
            }
            let mut raw = vec![0u64; n];
            match self.backend.read_msrs_on(lp, &self.status_msrs[..n], &mut raw) {
                Ok(_) => {}
                Err(e) if baseline => return Err(e),
                Err(_) => continue,
            }
            for (bank, &value) in (0u32..).zip(raw.iter()) {
                let prev = self.last.insert((lp, bank), value);
                let status = decode_status(value);
                if !status.val || (!baseline && prev == Some(value)) {
                    continue;
                }
                let (mut addr, mut misc) = (None, None);
                if status.addrv || status.miscv {
                    let base = SMCA_STATUS_BASE + 0x10 * bank;
                    let mut ex = [0u64; 2];
                    if self.backend.read_msrs_on(lp, &[base + 1, base + 2], &mut ex).is_ok() {
                        if status.addrv {
                            addr = Some(ex[0]);
                        }
                        if status.miscv {
                            misc = Some(ex[1]);
                        }
                    }
                }
                hits.push(Hit { lp, bank, status, addr, misc });
            }
        }
        // One event per (bank, raw, addr) per scan: shared banks show the same value on several LPs.
        let mut groups: Vec<(usize, Vec<LogicalProcessor>)> = Vec::new();
        for (idx, h) in hits.iter().enumerate() {
            match groups
                .iter_mut()
                .find(|(first, _)| hits[*first].bank == h.bank && hits[*first].status.raw == h.status.raw && hits[*first].addr == h.addr)
            {
                Some((_, lps)) => lps.push(h.lp),
                None => groups.push((idx, vec![h.lp])),
            }
        }
        Ok(groups
            .into_iter()
            .map(|(idx, seen)| {
                let h = &hits[idx];
                let severity = severity_of(&h.status);
                let mut detail = format!("MCA bank {} status={:#018x} {severity:?}", h.bank, h.status.raw);
                if h.status.overflow {
                    detail.push_str(" overflow");
                }
                if baseline {
                    detail.push_str(" (preexisting)");
                }
                let lp_list: Vec<String> = seen.iter().map(|l| format!("{}:{}", l.group, l.number)).collect();
                detail.push_str(&format!(" seen on lps=[{}]", lp_list.join(", ")));
                HwError {
                    origin: HwErrorOrigin::Mca,
                    severity,
                    component: HwComponent::ProcessorCore,
                    event_id: None,
                    record_id: None,
                    time_created: None,
                    apic_id: self.apic.get(&h.lp).copied(),
                    lp: Some(h.lp),
                    bank: Some(h.bank),
                    mci_status: Some(h.status.raw),
                    mci_addr: h.addr,
                    mci_misc: h.misc,
                    error_type: None,
                    preexisting: baseline,
                    detail,
                }
            })
            .collect())
    }
}

impl McaPoller<PawnioBackend> {
    /// Open the PawnIO backend on an AMD Zen CPU and take the baseline.
    pub fn open(module_dir: &Path) -> Result<Self, ZenError> {
        require_zen_cpu()?;
        let topo = platform::Topology::detect()?;
        let lps: Vec<LogicalProcessor> = topo.cores.iter().flat_map(|c| c.lps.clone()).collect();
        let backend = PawnioBackend::open(module_dir)?;
        let apic = platform::apic_ids(&lps).map(|v| v.into_iter().collect()).unwrap_or_default();
        Self::with_backend(backend, lps, apic, MCA_POLL_INTERVAL)
    }
}

impl<B: ZenBackend> HwErrorSource for McaPoller<B> {
    fn name(&self) -> &str {
        "mca"
    }

    fn poll(&mut self) -> Vec<HwError> {
        let mut out = std::mem::take(&mut self.pending);
        if self.last_poll.elapsed() >= self.interval {
            out.extend(self.scan(false).unwrap_or_default());
            self.last_poll = Instant::now();
        }
        out
    }

    fn finish(&mut self) -> Vec<HwError> {
        let mut out = std::mem::take(&mut self.pending);
        out.extend(self.scan(false).unwrap_or_default());
        self.last_poll = Instant::now();
        out
    }
}
