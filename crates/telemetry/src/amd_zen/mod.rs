//! AMD Zen (family 0x17..=0x1A) telemetry through the PawnIO AMDFamily17 module.
mod backend;
mod decode;
mod smu;
#[cfg(test)]
mod tests;

pub use backend::{PawnioBackend, ZenBackend};
pub use smu::{PawnioSmu, SMU_CODE_GRANITE_RIDGE, SMU_MODULE_FILE, SMU_TABLE_GRANITE_RIDGE, SmuSource};
use smu::{SmuValues, TABLE_FLOATS, extract};
pub use decode::{
    SMN_REPORTED_TEMP_CTRL_BASE, VidScheme, ccd_temp_addr, ccd_temp_layout, decode_ccd_temp, decode_hw_pstate_mhz,
    decode_hw_pstate_volts, decode_pstate_mhz, decode_tctl, energy_delta, energy_unit_joules, vid_scheme,
};

use crate::{ChannelDesc, ChannelKind, Reading, TelemetryProvider};
use platform::LogicalProcessor;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Module blob file name.
pub const MODULE_FILE: &str = "AMDFamily17.bin";
/// Environment variable naming the directory holding the module blobs.
pub const MODULE_DIR_ENV: &str = "STRESSBENCH_PAWNIO_MODULES";
/// PCI config mutex, shared with LibreHardwareMonitor / HWiNFO.
pub const PCI_MUTEX_NAME: &str = "Global\\Access_PCI";
/// Read-only MPERF.
pub const MSR_MPERF_RO: u32 = 0xC000_00E7;
/// Read-only APERF.
pub const MSR_APERF_RO: u32 = 0xC000_00E8;
/// P-state 0 definition.
pub const MSR_PSTATE_0: u32 = 0xC001_0064;
/// RAPL power unit.
pub const MSR_PWR_UNIT: u32 = 0xC001_0299;
/// Core energy counter.
pub const MSR_CORE_ENERGY_STAT: u32 = 0xC001_029A;
/// Package energy counter.
pub const MSR_PKG_ENERGY_STAT: u32 = 0xC001_029B;
/// Hardware P-state status (current FID / VID), read-only.
pub const MSR_HW_PSTATE_STATUS: u32 = 0xC001_0293;
/// SMN address of THM_TCON_CUR_TMP.
pub const SMN_THM_TCON_CUR_TMP: u32 = 0x0005_9800;

/// Minimum interval between two counter reads that produces a rate.
const MIN_DT: Duration = Duration::from_millis(10);
/// Minimum interval between two SMU PM-table snapshots (user-approved <= 4 Hz).
const SMU_MIN_INTERVAL: Duration = Duration::from_millis(250);
/// CPU (family, model) on which the SMU channels are verified: Granite Ridge desktop.
const SMU_FAMILY: u32 = 0x1A;
const SMU_MODEL: u32 = 0x44;
/// Plausible Tctl range in degrees Celsius.
const TCTL_RANGE: std::ops::RangeInclusive<f64> = -20.0..=125.0;

/// explicit > env `MODULE_DIR_ENV` (if set and non-empty) > `<dir of current_exe>\pawnio-modules`.
pub fn resolve_module_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if let Some(v) = std::env::var_os(MODULE_DIR_ENV)
        && !v.is_empty()
    {
        return PathBuf::from(v);
    }
    match std::env::current_exe() {
        Ok(exe) => exe.parent().map_or_else(|| PathBuf::from("pawnio-modules"), |d| d.join("pawnio-modules")),
        Err(_) => PathBuf::from("pawnio-modules"),
    }
}

/// Errors opening or reading the Zen provider.
#[derive(Debug, thiserror::Error)]
pub enum ZenError {
    /// Not an AMD Zen CPU.
    #[error("unsupported CPU: {vendor} family {family:#x} (need AuthenticAMD family 0x17..=0x1A)")]
    Unsupported {
        /// CPU vendor string.
        vendor: String,
        /// CPU family.
        family: u32,
    },
    /// The module blob could not be read.
    #[error("cannot read PawnIO module {}: {source}", path.display())]
    ModuleMissing {
        /// Blob path.
        path: PathBuf,
        /// IO error.
        #[source]
        source: std::io::Error,
    },
    /// PawnIO error.
    #[error(transparent)]
    Pawnio(#[from] pawnio::Error),
    /// Platform error.
    #[error(transparent)]
    Platform(#[from] platform::PlatformError),
    /// PCI config mutex busy.
    #[error("PCI config mutex busy")]
    Busy,
    /// Probe or protocol failure.
    #[error("{0}")]
    Probe(String),
}

impl ZenError {
    /// Install hint for PawnIO failures; `None` for every other variant (unsupported CPU, module-file errors, ...).
    pub fn hint(&self) -> Option<&'static str> {
        match self {
            ZenError::Pawnio(e) => e.hint(),
            _ => None,
        }
    }
}

/// What the provider found at construction.
#[derive(Debug, Clone, Serialize)]
pub struct ZenInfo {
    /// CPU family.
    pub family: u32,
    /// Number of cores sampled.
    pub cores: usize,
    /// P0 frequency in MHz, if decodable.
    pub p0_mhz: Option<f64>,
    /// Energy counter unit in joules.
    pub energy_unit_j: f64,
    /// Whether Tctl is available.
    pub tctl: bool,
    /// Whether per-core requested-clock channels are available (probe read Ok and its clock plausible). VID channels
    /// additionally need `vid_scheme != Unknown`.
    pub hw_pstate: bool,
    /// VID encoding for this CPU (`Unknown` -> no `_vid` channels).
    pub vid_scheme: VidScheme,
    /// CCD indices with a valid temperature sensor at probe time (`amd.ccd<N>_temp`).
    pub ccds: Vec<u32>,
    /// SMU PM table version when the SMU channels are active.
    pub smu_table: Option<u32>,
}

#[derive(Clone, Copy)]
struct Prev {
    t: Instant,
    mperf: u64,
    aperf: u64,
    energy: u64,
}

struct CoreState {
    lp: LogicalProcessor,
    eff_id: String,
    active_id: String,
    power_id: String,
    req_id: String,
    vid_id: String,
    prev: Option<Prev>,
}

/// AMD Zen telemetry provider.
pub struct AmdZenProvider<B: ZenBackend = PawnioBackend> {
    backend: B,
    cores: Vec<CoreState>,
    info: ZenInfo,
    channels: Vec<ChannelDesc>,
    /// (SMN address, channel id) per CCD with a valid sensor at probe time.
    ccd_channels: Vec<(u32, String)>,
    pkg_prev: Option<(Instant, u64)>,
    smu: Option<SmuState>,
}

/// Active SMU PM-table source, rate-limited to one snapshot per `SMU_MIN_INTERVAL`.
struct SmuState {
    src: Box<dyn SmuSource>,
    /// Set on every `snapshot()` call, successful or not.
    last_attempt: Instant,
    /// Values of the last snapshot; `None` after a failed one.
    cached: Option<SmuValues>,
}

/// Accept only AuthenticAMD family 0x17..=0x1A; returns `(family, model)`.
pub(crate) fn require_zen_cpu() -> Result<(u32, u32), ZenError> {
    let cpu = &platform::cached().cpu;
    if cpu.vendor != "AuthenticAMD" || !(0x17..=0x1A).contains(&cpu.family) {
        return Err(ZenError::Unsupported { vendor: cpu.vendor.clone(), family: cpu.family });
    }
    Ok((cpu.family, cpu.model))
}

impl AmdZenProvider<PawnioBackend> {
    /// Open the PawnIO backend and probe the CPU.
    pub fn open(module_dir: &Path) -> Result<Self, ZenError> {
        let (family, model) = require_zen_cpu()?;
        let topo = platform::Topology::detect()?;
        let cores: Vec<(u32, LogicalProcessor)> = topo.cores.iter().filter_map(|c| c.lps.first().map(|lp| (c.id, *lp))).collect();
        let backend = PawnioBackend::open(module_dir)?;
        let p = Self::with_backend(backend, family, model, cores)?;
        if (family, model) != (SMU_FAMILY, SMU_MODEL) {
            return Ok(p);
        }
        Ok(match PawnioSmu::open(module_dir) {
            Ok(s) => p.with_smu(Box::new(s), family, model),
            Err(_) => p,
        })
    }
}

fn desc(id: &str, name: String, unit: &str, kind: ChannelKind) -> ChannelDesc {
    ChannelDesc { id: id.to_string(), name, unit: unit.to_string(), kind }
}

impl<B: ZenBackend> AmdZenProvider<B> {
    /// Probe the backend and build the channel list.
    pub fn with_backend(
        mut backend: B,
        family: u32,
        model: u32,
        cores: Vec<(u32, LogicalProcessor)>,
    ) -> Result<Self, ZenError> {
        let Some(&(_, first_lp)) = cores.first() else {
            return Err(ZenError::Probe("no cores".into()));
        };
        let mut buf = [0u64; 2];
        backend.read_msrs_on(first_lp, &[MSR_PWR_UNIT, MSR_PSTATE_0], &mut buf)?;
        let energy_unit_j = energy_unit_joules(buf[0]);
        if !energy_unit_j.is_finite() || energy_unit_j <= 0.0 {
            return Err(ZenError::Probe(format!("implausible energy unit from PWR_UNIT {:#x}", buf[0])));
        }
        let p0_mhz = decode_pstate_mhz(family, buf[1]);
        let vid_scheme = vid_scheme(family, model);
        let hw_pstate = matches!(family, 0x17 | 0x19 | 0x1A) && {
            let mut hb = [0u64; 1];
            backend.read_msrs_on(first_lp, &[MSR_HW_PSTATE_STATUS], &mut hb).is_ok()
                && decode_hw_pstate_mhz(family, hb[0]).is_some()
        };
        let tctl = match backend.read_smn(SMN_THM_TCON_CUR_TMP) {
            Ok(raw) => TCTL_RANGE.contains(&decode_tctl(raw)),
            Err(ZenError::Busy) => true,
            Err(_) => false,
        };

        let mut channels = Vec::new();
        let mut states = Vec::with_capacity(cores.len());
        for &(id, lp) in &cores {
            let eff_id = format!("amd.core{id}_eff_clock");
            let active_id = format!("amd.core{id}_active_clock");
            let power_id = format!("amd.core{id}_power");
            channels.push(desc(&eff_id, format!("Core {id} effective clock (thread 0)"), "MHz", ChannelKind::EffectiveClockMhz));
            if p0_mhz.is_some() {
                channels.push(desc(&active_id, format!("Core {id} active clock (thread 0)"), "MHz", ChannelKind::ClockMhz));
            }
            channels.push(desc(&power_id, format!("Core {id} power"), "W", ChannelKind::PowerW));
            let req_id = format!("amd.core{id}_req_clock");
            let vid_id = format!("amd.core{id}_vid");
            if hw_pstate {
                channels.push(desc(&req_id, format!("Core {id} requested clock (HW P-state)"), "MHz", ChannelKind::ClockMhz));
                if vid_scheme != VidScheme::Unknown {
                    channels.push(desc(&vid_id, format!("Core {id} requested voltage (VID)"), "V", ChannelKind::VoltageV));
                }
            }
            states.push(CoreState { lp, eff_id, active_id, power_id, req_id, vid_id, prev: None });
        }
        channels.push(desc("amd.package_power", "Package power".into(), "W", ChannelKind::PowerW));
        if tctl {
            channels.push(desc("amd.tctl", "Tctl".into(), "C", ChannelKind::TemperatureC));
        }
        let mut ccds = Vec::new();
        let mut ccd_channels = Vec::new();
        if let Some((off, n)) = ccd_temp_layout(family, model) {
            for i in 0..n {
                let addr = ccd_temp_addr(off, i);
                let mut res = backend.read_smn(addr);
                for _ in 0..4 {
                    if !matches!(res, Err(ZenError::Busy)) {
                        break;
                    }
                    res = backend.read_smn(addr);
                }
                if let Ok(raw) = res
                    && decode_ccd_temp(raw).is_some_and(|c| TCTL_RANGE.contains(&c))
                {
                    ccds.push(i);
                }
            }
        }
        for &i in &ccds {
            let id = format!("amd.ccd{i}_temp");
            channels.push(desc(&id, format!("CCD{i} temperature (Tccd)"), "C", ChannelKind::TemperatureC));
            let Some((off, _)) = ccd_temp_layout(family, model) else { continue };
            ccd_channels.push((ccd_temp_addr(off, i), id));
        }
        channels.push(desc("amd.sample_ms", "Sample time".into(), "ms", ChannelKind::Other));

        let info = ZenInfo {
            family,
            cores: cores.len(),
            p0_mhz,
            energy_unit_j,
            tctl,
            hw_pstate,
            vid_scheme,
            ccds,
            smu_table: None,
        };
        Ok(Self { backend, cores: states, info, channels, ccd_channels, pkg_prev: None, smu: None })
    }

    /// Attach SMU PM-table channels when this is a Granite Ridge desktop CPU, the module reports the verified code
    /// name and table version, and a first snapshot extracts. Never fails: on any miss the provider is returned
    /// unchanged. Non-matching CPUs never touch `src`.
    pub fn with_smu(mut self, mut src: Box<dyn SmuSource>, family: u32, model: u32) -> Self {
        if (family, model) != (SMU_FAMILY, SMU_MODEL) {
            return self;
        }
        if !matches!(src.code_name(), Ok(SMU_CODE_GRANITE_RIDGE)) {
            return self;
        }
        let Ok((version @ SMU_TABLE_GRANITE_RIDGE, _)) = src.resolve() else {
            return self;
        };
        let last_attempt = Instant::now();
        let Some(values) = src.snapshot(TABLE_FLOATS).ok().and_then(|d| extract(&d)) else {
            return self;
        };
        let at = self.channels.iter().position(|c| c.id == "amd.sample_ms").unwrap_or(self.channels.len());
        let descs = [
            desc("amd.ppt_power_limit", "PPT limit (SMU)".into(), "W", ChannelKind::Other),
            desc("amd.tdc_current", "TDC current (SMU)".into(), "A", ChannelKind::Other),
            desc("amd.tdc_current_limit", "TDC limit (SMU)".into(), "A", ChannelKind::Other),
            desc("amd.edc_current", "EDC current (SMU)".into(), "A", ChannelKind::Other),
            desc("amd.edc_current_limit", "EDC limit (SMU)".into(), "A", ChannelKind::Other),
        ];
        self.channels.splice(at..at, descs);
        self.info.smu_table = Some(version);
        self.smu = Some(SmuState { src, last_attempt, cached: Some(values) });
        self
    }

    /// What the probe found.
    pub fn info(&self) -> &ZenInfo {
        &self.info
    }
}

fn push(out: &mut Vec<Reading>, id: &str, value: f64, non_negative: bool) {
    if value.is_finite() && !(non_negative && value < 0.0) {
        out.push(Reading { channel: id.to_string(), value });
    }
}

impl<B: ZenBackend> TelemetryProvider for AmdZenProvider<B> {
    fn name(&self) -> &str {
        "amd"
    }

    fn channels(&self) -> Vec<ChannelDesc> {
        self.channels.clone()
    }

    fn sample(&mut self) -> Vec<Reading> {
        let t0 = Instant::now();
        let mut out = Vec::new();
        let unit = self.info.energy_unit_j;
        let p0 = self.info.p0_mhz;
        let family = self.info.family;
        let scheme = self.info.vid_scheme;
        let hw_pstate = self.info.hw_pstate;
        for (i, core) in self.cores.iter_mut().enumerate() {
            let mut msrs = [MSR_MPERF_RO, MSR_APERF_RO, MSR_CORE_ENERGY_STAT, 0, 0];
            let mut n = 3;
            let mut hwps_idx = None;
            if hw_pstate {
                msrs[n] = MSR_HW_PSTATE_STATUS;
                hwps_idx = Some(n);
                n += 1;
            }
            let pkg_idx = n;
            if i == 0 {
                msrs[n] = MSR_PKG_ENERGY_STAT;
                n += 1;
            }
            let mut buf = [0u64; 5];
            let t = match self.backend.read_msrs_on(core.lp, &msrs[..n], &mut buf[..n]) {
                Ok(t) => t,
                Err(_) => {
                    core.prev = None;
                    if i == 0 {
                        self.pkg_prev = None;
                    }
                    continue;
                }
            };
            let cur = Prev { t, mperf: buf[0], aperf: buf[1], energy: buf[2] };
            match core.prev {
                None => core.prev = Some(cur),
                Some(p) => {
                    let dt = t.saturating_duration_since(p.t);
                    if dt >= MIN_DT {
                        let da = cur.aperf.wrapping_sub(p.aperf) as f64;
                        let dm = cur.mperf.wrapping_sub(p.mperf);
                        push(&mut out, &core.eff_id, da / (dt.as_secs_f64() * 1e6), true);
                        if let Some(p0) = p0
                            && dm > 0
                        {
                            push(&mut out, &core.active_id, da / dm as f64 * p0, true);
                        }
                        let joules = energy_delta(p.energy, cur.energy) as f64 * unit;
                        push(&mut out, &core.power_id, joules / dt.as_secs_f64(), true);
                        if let Some(h) = hwps_idx {
                            if let Some(mhz) = decode_hw_pstate_mhz(family, buf[h]) {
                                push(&mut out, &core.req_id, mhz, true);
                            }
                            if let Some(v) = decode_hw_pstate_volts(scheme, buf[h]) {
                                push(&mut out, &core.vid_id, v, true);
                            }
                        }
                        core.prev = Some(cur);
                    }
                }
            }
            if i == 0 {
                let pkg = buf[pkg_idx];
                match self.pkg_prev {
                    None => self.pkg_prev = Some((t, pkg)),
                    Some((pt, pe)) => {
                        let dt = t.saturating_duration_since(pt);
                        if dt >= MIN_DT {
                            let joules = energy_delta(pe, pkg) as f64 * unit;
                            push(&mut out, "amd.package_power", joules / dt.as_secs_f64(), true);
                            self.pkg_prev = Some((t, pkg));
                        }
                    }
                }
            }
        }
        let mut tctl_busy = false;
        if self.info.tctl {
            match self.backend.read_smn(SMN_THM_TCON_CUR_TMP) {
                Ok(raw) => {
                    let c = decode_tctl(raw);
                    if TCTL_RANGE.contains(&c) {
                        push(&mut out, "amd.tctl", c, false);
                    }
                }
                Err(ZenError::Busy) => tctl_busy = true,
                Err(_) => {}
            }
        }
        let mut ccd_busy = false;
        if !tctl_busy {
            for (addr, id) in &self.ccd_channels {
                match self.backend.read_smn(*addr) {
                    Ok(raw) => {
                        if let Some(c) = decode_ccd_temp(raw)
                            && TCTL_RANGE.contains(&c)
                        {
                            push(&mut out, id, c, false);
                        }
                    }
                    Err(ZenError::Busy) => {
                        ccd_busy = true;
                        break;
                    }
                    Err(_) => {}
                }
            }
        }
        if let Some(s) = self.smu.as_mut() {
            if s.last_attempt.elapsed() >= SMU_MIN_INTERVAL && !tctl_busy && !ccd_busy {
                s.last_attempt = Instant::now();
                s.cached = s.src.snapshot(TABLE_FLOATS).ok().and_then(|d| extract(&d));
            }
            if let Some(v) = s.cached {
                push(&mut out, "amd.ppt_power_limit", v.ppt_limit, true);
                push(&mut out, "amd.tdc_current", v.tdc, true);
                push(&mut out, "amd.tdc_current_limit", v.tdc_limit, true);
                push(&mut out, "amd.edc_current", v.edc, true);
                push(&mut out, "amd.edc_current_limit", v.edc_limit, true);
            }
        }
        push(&mut out, "amd.sample_ms", t0.elapsed().as_secs_f64() * 1e3, true);
        out
    }
}
