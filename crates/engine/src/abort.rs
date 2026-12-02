//! Abort limits: user-set ceilings that stop a run with `RunStatus::Aborted`, their validation and the live
//! telemetry watch used by the sampler thread.
use crate::EngineError;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::Duration;
use telemetry::{ChannelDesc, ChannelKind, Reading};

/// Consecutive samples without a finite reading after which a watched channel counts as lost.
pub(crate) const LOST_TICKS: u32 = 5;

/// User-set limits; all off by default. Checked live; the first limit hit stops the run with `RunStatus::Aborted`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AbortLimits {
    /// Ceiling for every `ChannelKind::TemperatureC` channel, in °C.
    pub temp_c: Option<f64>,
    /// Ceiling for every measured `ChannelKind::PowerW` channel (configured limits such as NVML power limits are
    /// excluded), in W.
    pub power_w: Option<f64>,
    /// Explicit ceilings for named channels (any kind).
    pub channels: Vec<ChannelLimit>,
    /// Abort once this many counted hardware error detections have been seen. When set, it replaces
    /// stop-on-first-hardware-error (spec.stop_on_error still governs verify and workload errors).
    pub hw_errors: Option<u64>,
    /// Watchdog: abort when one `run_iteration` call has been running this long (milliseconds when serialized).
    /// Covers `run_iteration` only; choose a limit above your longest iteration.
    #[serde(with = "crate::serde_opt_ms")]
    pub stall: Option<Duration>,
    /// Consecutive telemetry samples at/over a ceiling needed to trip (temp/power/channel). >= 1.
    pub sustain: u32,
}

impl Default for AbortLimits {
    fn default() -> Self {
        Self { temp_c: None, power_w: None, channels: Vec::new(), hw_errors: None, stall: None, sustain: 1 }
    }
}

impl AbortLimits {
    /// True when no limit is set (`sustain` is ignored).
    pub fn is_empty(&self) -> bool {
        self.temp_c.is_none()
            && self.power_w.is_none()
            && self.channels.is_empty()
            && self.hw_errors.is_none()
            && self.stall.is_none()
    }

    /// A copy with the given limits removed (Temp clears temp_c, Power power_w, Channel(id) every channel entry with
    /// that id, HwErrors hw_errors). stall and sustain are kept.
    pub fn without(&self, drop: &[UnsatisfiedLimit]) -> AbortLimits {
        let mut out = self.clone();
        for d in drop {
            match d {
                UnsatisfiedLimit::Temp => out.temp_c = None,
                UnsatisfiedLimit::Power => out.power_w = None,
                UnsatisfiedLimit::Channel(id) => out.channels.retain(|c| &c.channel != id),
                UnsatisfiedLimit::HwErrors => out.hw_errors = None,
            }
        }
        out
    }
}

/// Ceiling for one named telemetry channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChannelLimit {
    /// Channel id.
    pub channel: String,
    /// Ceiling in the channel's unit.
    pub max: f64,
}

/// Why a run was aborted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbortKind {
    /// A temperature channel reached `temp_c`.
    Temperature,
    /// A measured power channel reached `power_w`.
    Power,
    /// A named channel reached its ceiling.
    Channel,
    /// The counted hardware error limit was reached.
    HwErrors,
    /// A worker was stuck in one iteration.
    Stall,
    /// Telemetry guarding a limit stopped delivering.
    TelemetryLost,
}

/// Structured reason of an aborted run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbortInfo {
    /// Which limit tripped.
    pub kind: AbortKind,
    /// Channel id (Temperature/Power/Channel/TelemetryLost).
    #[serde(default)]
    pub channel: Option<String>,
    /// Worker index (Stall).
    #[serde(default)]
    pub worker: Option<u32>,
    /// The limit: °C, W, channel unit, count, or seconds (Stall).
    pub limit: f64,
    /// The observed value, same unit as `limit`.
    pub observed: f64,
    /// Human-readable description produced by the engine.
    pub detail: String,
}

/// True for measured power channels; excludes configured limits such as NVML `nvml.gpu{N}_power_limit`
/// (a setting, not a measurement).
pub(crate) fn is_measured_power(d: &ChannelDesc) -> bool {
    d.kind == ChannelKind::PowerW && !d.id.ends_with("_power_limit")
}

fn positive(name: &str, v: f64) -> Result<(), EngineError> {
    if v.is_finite() && v > 0.0 {
        Ok(())
    } else {
        Err(EngineError::InvalidSpec(format!("abort {name} must be a finite number > 0")))
    }
}

/// Checks that need no telemetry: finite positive temp/power/channel limits, sustain >= 1, hw_errors != Some(0),
/// stall >= 1 s.
pub(crate) fn validate_static(l: &AbortLimits) -> Result<(), EngineError> {
    let invalid = |m: String| Err(EngineError::InvalidSpec(m));
    if let Some(v) = l.temp_c {
        positive("temp limit", v)?;
    }
    if let Some(v) = l.power_w {
        positive("power limit", v)?;
    }
    for c in &l.channels {
        positive(&format!("channel limit for '{}'", c.channel), c.max)?;
    }
    if l.sustain < 1 {
        return invalid("abort sustain must be >= 1".into());
    }
    if l.hw_errors == Some(0) {
        return invalid("abort hw-error limit must be >= 1".into());
    }
    if l.stall.is_some_and(|s| s < Duration::from_secs(1)) {
        return invalid("abort stall limit must be >= 1 s".into());
    }
    Ok(())
}

/// An abort limit whose telemetry channel or hardware error source is not available.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnsatisfiedLimit {
    /// `temp_c` is set but there is no temperature channel.
    Temp,
    /// `power_w` is set but there is no measured power channel.
    Power,
    /// A channel limit names a channel that is not provided (the channel id).
    Channel(String),
    /// `hw_errors` is set but no hardware error source is active.
    HwErrors,
}

impl std::fmt::Display for UnsatisfiedLimit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Temp => {
                f.write_str("abort temp limit set but no temperature channel is available (enable telemetry)")
            }
            Self::Power => {
                f.write_str("abort power limit set but no measured power channel is available (enable telemetry)")
            }
            Self::Channel(id) => write!(f, "abort limit channel '{id}' is not provided by the active telemetry"),
            Self::HwErrors => f.write_str("abort hw-error limit set but no hardware error source is active"),
        }
    }
}

/// Limits in `l` that cannot be watched with `channels` / `has_hw`, in the order temp, power, channels (in
/// `l.channels` order), hw_errors. Same rules as `Engine::start_with`'s validation (power uses measured power only).
pub fn unsatisfied_limits(l: &AbortLimits, channels: &[ChannelDesc], has_hw: bool) -> Vec<UnsatisfiedLimit> {
    let mut out = Vec::new();
    if l.temp_c.is_some() && !channels.iter().any(|c| c.kind == ChannelKind::TemperatureC) {
        out.push(UnsatisfiedLimit::Temp);
    }
    if l.power_w.is_some() && !channels.iter().any(is_measured_power) {
        out.push(UnsatisfiedLimit::Power);
    }
    for c in &l.channels {
        if !channels.iter().any(|d| d.id == c.channel) {
            out.push(UnsatisfiedLimit::Channel(c.channel.clone()));
        }
    }
    if l.hw_errors.is_some() && !has_hw {
        out.push(UnsatisfiedLimit::HwErrors);
    }
    out
}

/// Validate the limits against the active telemetry channels and hardware error sources.
pub(crate) fn validate(l: &AbortLimits, channels: &[ChannelDesc], has_hw: bool) -> Result<(), EngineError> {
    validate_static(l)?;
    match unsatisfied_limits(l, channels, has_hw).into_iter().next() {
        Some(u) => Err(EngineError::InvalidSpec(u.to_string())),
        None => Ok(()),
    }
}

struct Rule {
    kind: AbortKind,
    limit: f64,
    ids: Vec<String>,
}

/// Live view of the watched telemetry channels; owned by the sampler thread.
pub(crate) struct Watch {
    rules: Vec<Rule>,
    watched: Vec<String>,
    sustain: u32,
    over: HashMap<(usize, String), u32>,
    missing: HashMap<String, u32>,
    tick: u64,
    guards: Vec<bool>,
    done: bool,
}

impl Watch {
    /// Build the watch table from the start-time channel list of each provider; None when nothing is watched.
    pub(crate) fn new(l: &AbortLimits, per_provider: &[Vec<ChannelDesc>]) -> Option<Self> {
        let all = || per_provider.iter().flatten();
        let mut rules = Vec::new();
        for c in &l.channels {
            rules.push(Rule { kind: AbortKind::Channel, limit: c.max, ids: vec![c.channel.clone()] });
        }
        if let Some(limit) = l.temp_c {
            let ids = all().filter(|d| d.kind == ChannelKind::TemperatureC).map(|d| d.id.clone()).collect();
            rules.push(Rule { kind: AbortKind::Temperature, limit, ids });
        }
        if let Some(limit) = l.power_w {
            let ids = all().filter(|d| is_measured_power(d)).map(|d| d.id.clone()).collect();
            rules.push(Rule { kind: AbortKind::Power, limit, ids });
        }
        rules.retain(|r| !r.ids.is_empty());
        if rules.is_empty() {
            return None;
        }
        let mut watched: Vec<String> = Vec::new();
        for id in rules.iter().flat_map(|r| &r.ids) {
            if !watched.contains(id) {
                watched.push(id.clone());
            }
        }
        let guards = per_provider.iter().map(|chs| chs.iter().any(|d| watched.contains(&d.id))).collect();
        Some(Self {
            rules,
            watched,
            sustain: l.sustain.max(1),
            over: HashMap::new(),
            missing: HashMap::new(),
            tick: 0,
            guards,
            done: false,
        })
    }

    /// Whether provider `i` (index in start order) supplies a watched channel.
    pub(crate) fn guards(&self, i: usize) -> bool {
        self.guards.get(i).copied().unwrap_or(false)
    }

    /// True once a trip was attempted; nothing more is checked afterwards.
    pub(crate) fn is_done(&self) -> bool {
        self.done
    }

    /// Stop checking for the rest of the sampler's life.
    pub(crate) fn finish(&mut self) {
        self.done = true;
    }

    /// Check one sample (after its Telemetry event was sent). Returns the abort to trip, if any; the watch is then done.
    pub(crate) fn on_tick(&mut self, readings: &[Reading]) -> Option<AbortInfo> {
        if self.done {
            return None;
        }
        let tick = self.tick;
        self.tick += 1;
        let vals: HashMap<&str, f64> =
            readings.iter().filter(|r| r.value.is_finite()).map(|r| (r.channel.as_str(), r.value)).collect();
        for (ri, rule) in self.rules.iter().enumerate() {
            for id in &rule.ids {
                let Some(&v) = vals.get(id.as_str()) else { continue };
                let c = self.over.entry((ri, id.clone())).or_insert(0);
                if v >= rule.limit {
                    *c += 1;
                    if *c >= self.sustain {
                        self.done = true;
                        return Some(over_info(rule.kind, id, rule.limit, v));
                    }
                } else {
                    *c = 0;
                }
            }
        }
        for id in &self.watched {
            let c = self.missing.entry(id.clone()).or_insert(0);
            if vals.contains_key(id.as_str()) {
                *c = 0;
            } else if tick > 0 {
                *c += 1;
                if *c >= LOST_TICKS {
                    self.done = true;
                    return Some(AbortInfo {
                        kind: AbortKind::TelemetryLost,
                        channel: Some(id.clone()),
                        worker: None,
                        limit: 0.0,
                        observed: 0.0,
                        detail: format!("{id} gave no reading for {LOST_TICKS} samples while guarding an abort limit"),
                    });
                }
            }
        }
        None
    }
}

fn over_info(kind: AbortKind, id: &str, limit: f64, observed: f64) -> AbortInfo {
    let detail = match kind {
        AbortKind::Temperature => format!("{id} reached {observed:.1} °C (limit {limit:.1} °C)"),
        AbortKind::Power => format!("{id} reached {observed:.1} W (limit {limit:.1} W)"),
        _ => format!("{id} reached {observed} (limit {limit})"),
    };
    AbortInfo { kind, channel: Some(id.to_string()), worker: None, limit, observed, detail }
}

/// Abort for a guarding telemetry provider that panicked.
pub(crate) fn provider_lost(name: &str) -> AbortInfo {
    AbortInfo {
        kind: AbortKind::TelemetryLost,
        channel: None,
        worker: None,
        limit: 0.0,
        observed: 0.0,
        detail: format!("telemetry provider {name} stopped while guarding an abort limit"),
    }
}

/// Abort for hardware errors reaching the count limit.
pub(crate) fn hw_errors_info(limit: u64, observed: u64) -> AbortInfo {
    AbortInfo {
        kind: AbortKind::HwErrors,
        channel: None,
        worker: None,
        limit: limit as f64,
        observed: observed as f64,
        detail: format!("{observed} hardware error detections (limit {limit})"),
    }
}

/// Abort for a worker stuck in one iteration.
pub(crate) fn stall_info(worker: u32, limit_s: f64, observed_s: f64) -> AbortInfo {
    AbortInfo {
        kind: AbortKind::Stall,
        channel: None,
        worker: Some(worker),
        limit: limit_s,
        observed: observed_s,
        detail: format!("worker {worker} stuck in one iteration for {observed_s:.1} s (limit {limit_s:.1} s)"),
    }
}
