//! Intel (Sandy Bridge and later) telemetry through the PawnIO IntelMSR module. Read-only.
mod backend;
mod decode;
#[cfg(test)]
mod tests;

pub use backend::{IntelBackend, PawnioBackend};
pub use decode::{
    decode_base_mhz, decode_perf_status_mhz, decode_perf_status_volts, decode_therm_c, decode_tjmax, is_supported_model,
};

/// Same env/exe-dir logic and same folder as the AMD provider.
pub use crate::amd_zen::resolve_module_dir;

use crate::amd_zen::{energy_delta, energy_unit_joules};
use crate::{ChannelDesc, ChannelKind, Reading, TelemetryProvider};
use platform::LogicalProcessor;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Module blob file name.
pub const MODULE_FILE: &str = "IntelMSR.bin";
/// Read-only MPERF.
pub const MSR_MPERF: u32 = 0xE7;
/// Read-only APERF.
pub const MSR_APERF: u32 = 0xE8;
/// Platform info (base ratio).
pub const MSR_PLATFORM_INFO: u32 = 0xCE;
/// Current performance status (resolved ratio and VID).
pub const MSR_PERF_STATUS: u32 = 0x198;
/// Per-core thermal status.
pub const MSR_THERM_STATUS: u32 = 0x19C;
/// Temperature target (TjMax).
pub const MSR_TEMPERATURE_TARGET: u32 = 0x1A2;
/// Package thermal status.
pub const MSR_PACKAGE_THERM_STATUS: u32 = 0x1B1;
/// RAPL power unit.
pub const MSR_RAPL_POWER_UNIT: u32 = 0x606;
/// Package energy counter.
pub const MSR_PKG_ENERGY_STATUS: u32 = 0x611;
/// PP0 (cores) energy counter.
pub const MSR_PP0_ENERGY_STATUS: u32 = 0x639;

/// Minimum interval between two counter reads that produces a rate.
const MIN_DT: Duration = Duration::from_millis(10);

/// Errors opening or reading the Intel provider.
#[derive(Debug, thiserror::Error)]
pub enum IntelError {
    /// Not a supported Intel CPU.
    #[error(
        "unsupported CPU: {vendor} family {family:#x} model {model:#x} (need GenuineIntel Sandy Bridge or later, non-Silvermont/Airmont)"
    )]
    Unsupported {
        /// CPU vendor string.
        vendor: String,
        /// CPU family.
        family: u32,
        /// CPU model.
        model: u32,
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
    /// Probe or protocol failure.
    #[error("{0}")]
    Probe(String),
}

impl IntelError {
    /// Install hint for PawnIO failures; `None` for every other variant.
    pub fn hint(&self) -> Option<&'static str> {
        match self {
            IntelError::Pawnio(e) => e.hint(),
            _ => None,
        }
    }
}

/// One physical core to sample: topology core id, its first LP, its efficiency class (0 on non-hybrid).
#[derive(Debug, Clone, Copy)]
pub struct IntelCore {
    /// Topology core id.
    pub id: u32,
    /// First logical processor of the core.
    pub lp: LogicalProcessor,
    /// Efficiency class (higher = more performant).
    pub efficiency_class: u8,
}

/// What the provider found at construction.
#[derive(Debug, Clone, Serialize)]
pub struct IntelInfo {
    /// CPU family.
    pub family: u32,
    /// CPU model.
    pub model: u32,
    /// Number of cores sampled.
    pub cores: usize,
    /// Efficiency classes differ across the sampled cores.
    pub hybrid: bool,
    /// Base clock from PLATFORM_INFO; `None` -> no `_active_clock` channels.
    pub base_mhz: Option<f64>,
    /// TjMax from TEMPERATURE_TARGET; `None` -> no temperature channels at all.
    pub tjmax_c: Option<f64>,
    /// At least one core has a `_temp` channel.
    pub core_temp: bool,
    /// Cores with a `_temp` channel.
    pub temp_cores: usize,
    /// Package temperature channel exists.
    pub package_temp: bool,
    /// Energy unit in joules from RAPL_POWER_UNIT; `None` -> no power channels.
    pub energy_unit_j: Option<f64>,
    /// Package power channel exists.
    pub package_power: bool,
    /// PP0 power channel exists.
    pub pp0_power: bool,
    /// Cores with a `_ratio_clock` channel.
    pub ratio_cores: usize,
    /// Cores with a `_vid` channel.
    pub vid_cores: usize,
}

#[derive(Clone, Copy)]
struct Prev {
    t: Instant,
    mperf: u64,
    aperf: u64,
}

struct CoreState {
    lp: LogicalProcessor,
    eff_id: String,
    active_id: String,
    ratio_id: String,
    vid_id: String,
    temp_id: String,
    ratio: bool,
    vid: bool,
    temp: bool,
    prev: Option<Prev>,
}

/// Intel MSR telemetry provider.
pub struct IntelMsrProvider<B: IntelBackend = PawnioBackend> {
    backend: B,
    cores: Vec<CoreState>,
    info: IntelInfo,
    channels: Vec<ChannelDesc>,
    pkg_prev: Option<(Instant, u64)>,
    pp0_prev: Option<(Instant, u64)>,
}

/// Accept only GenuineIntel with a supported model; returns `(family, model)`.
pub(crate) fn require_intel_cpu() -> Result<(u32, u32), IntelError> {
    let cpu = &platform::cached().cpu;
    if cpu.vendor != "GenuineIntel" || !is_supported_model(cpu.family, cpu.model) {
        return Err(IntelError::Unsupported { vendor: cpu.vendor.clone(), family: cpu.family, model: cpu.model });
    }
    Ok((cpu.family, cpu.model))
}

impl IntelMsrProvider<PawnioBackend> {
    /// Open the PawnIO backend and probe the CPU.
    pub fn open(module_dir: &Path) -> Result<Self, IntelError> {
        let (family, model) = require_intel_cpu()?;
        let topo = platform::Topology::detect()?;
        let cores: Vec<IntelCore> = topo
            .cores
            .iter()
            .filter_map(|c| c.lps.first().map(|lp| IntelCore { id: c.id, lp: *lp, efficiency_class: c.efficiency_class }))
            .collect();
        let backend = PawnioBackend::open(module_dir)?;
        Self::with_backend(backend, family, model, cores)
    }
}

fn desc(id: &str, name: String, unit: &str, kind: ChannelKind) -> ChannelDesc {
    ChannelDesc { id: id.to_string(), name, unit: unit.to_string(), kind }
}

/// Read one MSR on `lp`; `None` on any failure.
fn read1<B: IntelBackend>(backend: &mut B, lp: LogicalProcessor, msr: u32) -> Option<u64> {
    let mut b = [None; 1];
    backend.read_msrs_on(lp, &[msr], &mut b).ok().and_then(|_| b[0])
}

impl<B: IntelBackend> IntelMsrProvider<B> {
    /// Probe the backend and build the channel list.
    ///
    /// Probe call order (fake backends must match it): (a) `[MPERF, APERF]` on `cores[0]` (mandatory: an outer error or
    /// either slot `None` fails construction); (b) `[PLATFORM_INFO]`; (c) `[TEMPERATURE_TARGET]`; (d)
    /// `[PACKAGE_THERM_STATUS]` only if TjMax decoded; (e) `[RAPL_POWER_UNIT]`, then `[PKG_ENERGY_STATUS]` and
    /// `[PP0_ENERGY_STATUS]` only if the unit decoded; (f) per core, in order, one call on that core's LP:
    /// `[PERF_STATUS]`, or `[PERF_STATUS, THERM_STATUS]` if TjMax decoded (every core is probed for its own
    /// temperature). Optional probes never fail construction.
    pub fn with_backend(mut backend: B, family: u32, model: u32, cores: Vec<IntelCore>) -> Result<Self, IntelError> {
        let Some(first) = cores.first() else {
            return Err(IntelError::Probe("no cores".into()));
        };
        let first_lp = first.lp;
        let mut buf = [None; 2];
        backend.read_msrs_on(first_lp, &[MSR_MPERF, MSR_APERF], &mut buf)?;
        if buf.iter().any(Option::is_none) {
            return Err(IntelError::Probe("MPERF/APERF unreadable".into()));
        }
        let base_mhz = read1(&mut backend, first_lp, MSR_PLATFORM_INFO).and_then(decode_base_mhz);
        let tjmax_c = read1(&mut backend, first_lp, MSR_TEMPERATURE_TARGET).and_then(decode_tjmax);
        let mut package_temp = false;
        if let Some(tj) = tjmax_c {
            package_temp = read1(&mut backend, first_lp, MSR_PACKAGE_THERM_STATUS)
                .is_some_and(|raw| decode_therm_c(raw, tj, false).is_some());
        }
        let energy_unit_j = read1(&mut backend, first_lp, MSR_RAPL_POWER_UNIT)
            .filter(|raw| (raw >> 8) & 0x1F != 0)
            .map(energy_unit_joules)
            .filter(|u| u.is_finite() && *u > 0.0);
        let mut package_power = false;
        let mut pp0_power = false;
        if energy_unit_j.is_some() {
            package_power = read1(&mut backend, first_lp, MSR_PKG_ENERGY_STATUS).is_some_and(|raw| raw as u32 != 0);
            pp0_power = read1(&mut backend, first_lp, MSR_PP0_ENERGY_STATUS).is_some_and(|raw| raw as u32 != 0);
        }
        let max_class = cores.iter().map(|c| c.efficiency_class).max().unwrap_or(0);
        let hybrid = cores.iter().any(|c| c.efficiency_class != first.efficiency_class);

        let mut channels = Vec::new();
        let mut states = Vec::with_capacity(cores.len());
        let mut ratio_cores = 0;
        let mut vid_cores = 0;
        let mut temp_cores = 0;
        for c in &cores {
            let (mut ratio, mut vid, mut temp) = (false, false, false);
            let probe: &[u32] = if tjmax_c.is_some() { &[MSR_PERF_STATUS, MSR_THERM_STATUS] } else { &[MSR_PERF_STATUS] };
            let mut pb = [None; 2];
            if backend.read_msrs_on(c.lp, probe, &mut pb[..probe.len()]).is_ok() {
                if let Some(raw) = pb[0] {
                    ratio = decode_perf_status_mhz(raw).is_some();
                    vid = decode_perf_status_volts(raw).is_some();
                }
                if let (Some(tj), Some(raw)) = (tjmax_c, pb[1]) {
                    temp = decode_therm_c(raw, tj, true).is_some();
                }
            }
            let id = c.id;
            let tag = match (hybrid, c.efficiency_class == max_class) {
                (false, _) => "",
                (true, true) => " (P-core)",
                (true, false) => " (E-core)",
            };
            let eff_id = format!("intel.core{id}_eff_clock");
            let active_id = format!("intel.core{id}_active_clock");
            let ratio_id = format!("intel.core{id}_ratio_clock");
            let vid_id = format!("intel.core{id}_vid");
            let temp_id = format!("intel.core{id}_temp");
            channels.push(desc(&eff_id, format!("Core {id} effective clock{tag}"), "MHz", ChannelKind::EffectiveClockMhz));
            if base_mhz.is_some() {
                channels.push(desc(&active_id, format!("Core {id} active clock{tag}"), "MHz", ChannelKind::ClockMhz));
            }
            if ratio {
                ratio_cores += 1;
                let name = format!("Core {id} current ratio clock (PERF_STATUS){tag}");
                channels.push(desc(&ratio_id, name, "MHz", ChannelKind::ClockMhz));
            }
            if vid {
                vid_cores += 1;
                channels.push(desc(&vid_id, format!("Core {id} voltage (VID){tag}"), "V", ChannelKind::VoltageV));
            }
            if temp {
                temp_cores += 1;
                channels.push(desc(&temp_id, format!("Core {id} temperature{tag}"), "C", ChannelKind::TemperatureC));
            }
            states.push(CoreState { lp: c.lp, eff_id, active_id, ratio_id, vid_id, temp_id, ratio, vid, temp, prev: None });
        }
        if package_temp {
            channels.push(desc("intel.package_temp", "Package temperature".into(), "C", ChannelKind::TemperatureC));
        }
        if package_power {
            channels.push(desc("intel.package_power", "Package power".into(), "W", ChannelKind::PowerW));
        }
        if pp0_power {
            channels.push(desc("intel.pp0_power", "Cores (PP0) power".into(), "W", ChannelKind::PowerW));
        }
        channels.push(desc("intel.sample_ms", "Sample time".into(), "ms", ChannelKind::Other));

        let core_temp = temp_cores > 0;
        let info = IntelInfo {
            family,
            model,
            cores: cores.len(),
            hybrid,
            base_mhz,
            tjmax_c,
            core_temp,
            temp_cores,
            package_temp,
            energy_unit_j,
            package_power,
            pp0_power,
            ratio_cores,
            vid_cores,
        };
        Ok(Self { backend, cores: states, info, channels, pkg_prev: None, pp0_prev: None })
    }

    /// What the probe found.
    pub fn info(&self) -> &IntelInfo {
        &self.info
    }
}

fn push(out: &mut Vec<Reading>, id: &str, value: f64, non_negative: bool) {
    if value.is_finite() && !(non_negative && value < 0.0) {
        out.push(Reading { channel: id.to_string(), value });
    }
}

/// Rate of a 32-bit energy counter in watts, updating `prev`; first read stores, `dt < MIN_DT` keeps the old value.
fn energy_power(prev: &mut Option<(Instant, u64)>, t: Instant, raw: u64, unit: f64) -> Option<f64> {
    match *prev {
        None => {
            *prev = Some((t, raw));
            None
        }
        Some((pt, pe)) => {
            let dt = t.saturating_duration_since(pt);
            if dt < MIN_DT {
                return None;
            }
            *prev = Some((t, raw));
            Some(energy_delta(pe, raw) as f64 * unit / dt.as_secs_f64())
        }
    }
}

impl<B: IntelBackend> TelemetryProvider for IntelMsrProvider<B> {
    fn name(&self) -> &str {
        "intel"
    }

    fn channels(&self) -> Vec<ChannelDesc> {
        self.channels.clone()
    }

    fn sample(&mut self) -> Vec<Reading> {
        let t0 = Instant::now();
        let mut out = Vec::new();
        let base = self.info.base_mhz;
        let tjmax = self.info.tjmax_c;
        let package_temp = self.info.package_temp;
        let unit = self.info.energy_unit_j;
        let (package_power, pp0_power) = (self.info.package_power, self.info.pp0_power);
        for (i, core) in self.cores.iter_mut().enumerate() {
            let mut msrs = [0u32; 8];
            msrs[0] = MSR_MPERF;
            msrs[1] = MSR_APERF;
            let mut n = 2;
            let mut next = |msr: u32| {
                msrs[n] = msr;
                n += 1;
                n - 1
            };
            let perf_idx = (core.ratio || core.vid).then(|| next(MSR_PERF_STATUS));
            let therm_idx = core.temp.then(|| next(MSR_THERM_STATUS));
            let (mut pkg_therm_idx, mut pkg_idx, mut pp0_idx) = (None, None, None);
            if i == 0 {
                pkg_therm_idx = package_temp.then(|| next(MSR_PACKAGE_THERM_STATUS));
                pkg_idx = package_power.then(|| next(MSR_PKG_ENERGY_STATUS));
                pp0_idx = pp0_power.then(|| next(MSR_PP0_ENERGY_STATUS));
            }
            let mut buf = [None::<u64>; 8];
            let t = match self.backend.read_msrs_on(core.lp, &msrs[..n], &mut buf[..n]) {
                Ok(t) => t,
                Err(_) => {
                    core.prev = None;
                    if i == 0 {
                        self.pkg_prev = None;
                        self.pp0_prev = None;
                    }
                    continue;
                }
            };
            if let Some(raw) = perf_idx.and_then(|p| buf[p]) {
                if core.ratio
                    && let Some(mhz) = decode_perf_status_mhz(raw)
                {
                    push(&mut out, &core.ratio_id, mhz, true);
                }
                if core.vid
                    && let Some(v) = decode_perf_status_volts(raw)
                {
                    push(&mut out, &core.vid_id, v, true);
                }
            }
            if let (Some(raw), Some(tj)) = (therm_idx.and_then(|ix| buf[ix]), tjmax)
                && let Some(c) = decode_therm_c(raw, tj, true)
            {
                push(&mut out, &core.temp_id, c, false);
            }
            if let (Some(raw), Some(tj)) = (pkg_therm_idx.and_then(|ix| buf[ix]), tjmax)
                && let Some(c) = decode_therm_c(raw, tj, false)
            {
                push(&mut out, "intel.package_temp", c, false);
            }
            if let (Some(mperf), Some(aperf)) = (buf[0], buf[1]) {
                let cur = Prev { t, mperf, aperf };
                match core.prev {
                    None => core.prev = Some(cur),
                    Some(p) => {
                        let dt = t.saturating_duration_since(p.t);
                        if dt >= MIN_DT {
                            let da = cur.aperf.wrapping_sub(p.aperf) as f64;
                            let dm = cur.mperf.wrapping_sub(p.mperf);
                            push(&mut out, &core.eff_id, da / (dt.as_secs_f64() * 1e6), true);
                            if let Some(b) = base
                                && dm > 0
                            {
                                push(&mut out, &core.active_id, da / dm as f64 * b, true);
                            }
                            core.prev = Some(cur);
                        }
                    }
                }
            } else {
                core.prev = None;
            }
            if let Some(unit) = unit {
                if let Some(raw) = pkg_idx.and_then(|ix| buf[ix])
                    && let Some(w) = energy_power(&mut self.pkg_prev, t, raw, unit)
                {
                    push(&mut out, "intel.package_power", w, true);
                }
                if let Some(raw) = pp0_idx.and_then(|ix| buf[ix])
                    && let Some(w) = energy_power(&mut self.pp0_prev, t, raw, unit)
                {
                    push(&mut out, "intel.pp0_power", w, true);
                }
            }
        }
        push(&mut out, "intel.sample_ms", t0.elapsed().as_secs_f64() * 1e3, true);
        out
    }
}
