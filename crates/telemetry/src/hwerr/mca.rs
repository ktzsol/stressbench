//! AMD SMCA machine-check bank polling through a [`ZenBackend`] (read-only).
use super::{HwComponent, HwError, HwErrorOrigin, HwErrorSource, HwSeverity};
use crate::amd_zen::{PawnioBackend, ZenBackend, ZenError, require_zen_cpu};
use platform::LogicalProcessor;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// MCG_CAP: bits 7:0 are the bank count.
pub const MCG_CAP: u32 = 0x179;
/// MCA_STATUS of bank 0 (SMCA); + 0x10 per bank. ADDR = status + 1, MISC0 = status + 2.
pub const SMCA_STATUS_BASE: u32 = 0xC000_2001;
/// Offset of MCA_IPID from MCA_STATUS in an SMCA bank (CONFIG = +3).
pub const SMCA_IPID_OFFSET: u32 = 4;
/// Offset of MCA_SYND from MCA_STATUS in an SMCA bank.
pub const SMCA_SYND_OFFSET: u32 = 5;
/// MCA_IPID[43:32] HardwareID of a Unified Memory Controller (DRAM ECC errors).
pub const HWID_UMC: u16 = 0x096;
/// MCA_IPID[43:32] HardwareID of core banks (LS/IF/L2/DE/EX/FP).
pub const HWID_CORE: u16 = 0x0B0;
/// Minimum interval between two scans in `poll()`.
pub const MCA_POLL_INTERVAL: Duration = Duration::from_millis(1000);

/// What an SMCA bank reports on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McaBankKind {
    /// Unified Memory Controller: DRAM errors.
    Umc,
    /// Core bank.
    Core,
    /// Another block (data fabric, PSP, ...).
    Other,
    /// IPID unreadable or zero.
    Unknown,
}

/// Decoded MCA_IPID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BankIpid {
    /// Raw register value.
    pub raw: u64,
    /// HardwareID, bits 43:32.
    pub hwid: u16,
    /// McaType, bits 63:48.
    pub mca_type: u16,
    /// InstanceId, bits 31:0.
    pub instance: u32,
    /// Classification.
    pub kind: McaBankKind,
}

/// Decode an MCA_IPID value.
pub fn decode_ipid(raw: u64) -> BankIpid {
    let hwid = ((raw >> 32) & 0xFFF) as u16;
    let kind = match hwid {
        _ if raw == 0 => McaBankKind::Unknown,
        HWID_UMC => McaBankKind::Umc,
        HWID_CORE => McaBankKind::Core,
        _ => McaBankKind::Other,
    };
    BankIpid { raw, hwid, mca_type: (raw >> 48) as u16, instance: raw as u32, kind }
}

/// Component class of a bank kind.
pub fn component_of_kind(k: McaBankKind) -> HwComponent {
    match k {
        McaBankKind::Umc => HwComponent::Memory,
        McaBankKind::Core | McaBankKind::Unknown => HwComponent::ProcessorCore,
        McaBankKind::Other => HwComponent::Northbridge,
    }
}

/// Shared, read-only bank map (lp, bank) to IPID, taken once at poller start.
#[derive(Debug, Clone, Default)]
pub struct BankKinds(Arc<HashMap<(LogicalProcessor, u32), BankIpid>>);

impl BankKinds {
    /// The IPID of one bank of one LP.
    pub fn get(&self, lp: LogicalProcessor, bank: u32) -> Option<BankIpid> {
        self.0.get(&(lp, bank)).copied()
    }

    /// No bank was read.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// An entry of `bank` (smallest raw, for determinism) when all non-Unknown entries agree on the kind.
    pub fn bank_kind(&self, bank: u32) -> Option<BankIpid> {
        let mut all: Vec<BankIpid> =
            self.0.iter().filter(|((_, b), v)| *b == bank && v.kind != McaBankKind::Unknown).map(|(_, v)| *v).collect();
        all.sort_by_key(|v| v.raw);
        let first = *all.first()?;
        all.iter().all(|v| v.kind == first.kind).then_some(first)
    }

    /// Number of distinct bank numbers whose kind is UMC.
    pub fn umc_banks(&self) -> usize {
        let mut banks: Vec<u32> = self.0.iter().filter(|(_, v)| v.kind == McaBankKind::Umc).map(|((_, b), _)| *b).collect();
        banks.sort_unstable();
        banks.dedup();
        banks.len()
    }

    /// Distinct (bank, ipid) with the LPs that report it, sorted by bank then first LP.
    pub fn summary(&self) -> Vec<(u32, BankIpid, Vec<LogicalProcessor>)> {
        let mut m: HashMap<(u32, u64), (BankIpid, Vec<LogicalProcessor>)> = HashMap::new();
        for (&(lp, bank), ipid) in self.0.iter() {
            m.entry((bank, ipid.raw)).or_insert_with(|| (*ipid, Vec::new())).1.push(lp);
        }
        let mut out: Vec<_> = m
            .into_iter()
            .map(|((bank, _), (ipid, mut lps))| {
                lps.sort_by_key(|l| (l.group, l.number));
                (bank, ipid, lps)
            })
            .collect();
        out.sort_by_key(|(bank, _, lps)| (*bank, lps.first().map(|l| (l.group, l.number))));
        out
    }
}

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
    /// Bit 53: SYND valid.
    pub syndv: bool,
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
        syndv: bit(53),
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
    kinds: BankKinds,
    last: HashMap<(LogicalProcessor, u32), u64>,
    pending: Vec<HwError>,
    last_poll: Instant,
    interval: Duration,
    virtualized: bool,
}

struct Hit {
    lp: LogicalProcessor,
    bank: u32,
    status: McaStatus,
    addr: Option<u64>,
    misc: Option<u64>,
    synd: Option<u64>,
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
        // MCA_IPID is best-effort: a failed read leaves that LP without kinds.
        let ipid_msrs: Vec<u32> = (0..banks).map(|b| SMCA_STATUS_BASE + 0x10 * b + SMCA_IPID_OFFSET).collect();
        let mut kinds = HashMap::new();
        for (&lp, &n) in lps.iter().zip(&lp_banks) {
            if n == 0 {
                continue;
            }
            let mut buf = vec![0u64; n];
            if backend.read_msrs_on(lp, &ipid_msrs[..n], &mut buf).is_ok() {
                for (bank, &raw) in (0u32..).zip(buf.iter()) {
                    kinds.insert((lp, bank), decode_ipid(raw));
                }
            }
        }
        let mut p = Self {
            backend,
            lps,
            apic,
            banks,
            lp_banks,
            status_msrs,
            kinds: BankKinds(Arc::new(kinds)),
            last: HashMap::new(),
            pending: Vec::new(),
            last_poll: Instant::now(),
            interval,
            virtualized: false,
        };
        let baseline = p.scan(true)?;
        p.pending = baseline;
        p.last_poll = Instant::now();
        Ok(p)
    }

    /// The bank kinds read at start.
    pub fn bank_kinds(&self) -> BankKinds {
        self.kinds.clone()
    }

    /// True when opened under a hypervisor: MCA banks are virtualized and polling likely sees no real errors.
    pub fn virtualized(&self) -> bool {
        self.virtualized
    }

    /// Override the flag (tests; `open` sets it from CPUID).
    pub fn set_virtualized(&mut self, v: bool) {
        self.virtualized = v;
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
                let (mut addr, mut misc, mut synd) = (None, None, None);
                if status.addrv || status.miscv || status.syndv {
                    let base = SMCA_STATUS_BASE + 0x10 * bank;
                    let mut ex = [0u64; 3];
                    if self.backend.read_msrs_on(lp, &[base + 1, base + 2, base + SMCA_SYND_OFFSET], &mut ex).is_ok() {
                        if status.addrv {
                            addr = Some(ex[0]);
                        }
                        if status.miscv {
                            misc = Some(ex[1]);
                        }
                        if status.syndv {
                            synd = Some(ex[2]);
                        }
                    }
                }
                hits.push(Hit { lp, bank, status, addr, misc, synd });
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
                let ipid = self.kinds.get(h.lp, h.bank);
                let tag = match ipid.map(|i| (i.kind, i)) {
                    Some((McaBankKind::Umc, i)) => format!(" [UMC inst {:#010x}]", i.instance),
                    Some((McaBankKind::Core, _)) => " [core]".to_string(),
                    Some((McaBankKind::Other, i)) => format!(" [hwid {:#05x}]", i.hwid),
                    _ => String::new(),
                };
                let mut detail = format!("MCA bank {}{tag} status={:#018x} {severity:?}", h.bank, h.status.raw);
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
                    component: component_of_kind(ipid.map_or(McaBankKind::Unknown, |i| i.kind)),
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
                    mca_ipid: ipid.map(|i| i.raw).filter(|&r| r != 0),
                    mci_synd: h.synd,
                    entry_id: None,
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
        let mut p = Self::with_backend(backend, lps, apic, MCA_POLL_INTERVAL)?;
        p.virtualized = platform::cached().cpu.hypervisor;
        Ok(p)
    }
}

/// Source name used when the poller runs under a hypervisor.
pub const MCA_VIRTUALIZED_NAME: &str = "mca (virtualized)";

/// Text after "mca " in the run start line. Under a hypervisor the banks are virtualized: the Hyper-V root
/// partition (VBS) exposes virtualized banks whose STATUS/IPID read 0 (measured on the dev box).
pub fn mca_status_text(banks: u32, umc_banks: usize, virtualized: bool) -> String {
    let mem = if umc_banks > 0 { format!(", {umc_banks} memory") } else { String::new() };
    let virt = if virtualized { "; virtualized: hypervisor present, likely blind" } else { "" };
    format!("on ({banks} banks{mem}{virt})")
}

impl<B: ZenBackend> HwErrorSource for McaPoller<B> {
    fn name(&self) -> &str {
        if self.virtualized {
            MCA_VIRTUALIZED_NAME
        } else {
            "mca"
        }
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
