//! Headline figures of a run: the few values a workload is judged by (throughput, FPS, clocks, temperatures, powers),
//! for a live run (now), a finished run (mean, peak, average) and a stored run. Data and logic only; the run view
//! draws the tiles.
#![allow(dead_code)] // used by the run view (headline-units A2)
use crate::live::{LiveRun, LiveStatus};
use analysis::units::{fmt_rate, fmt_value};
use std::collections::{BTreeMap, HashMap};
use store::{RunId, Store, StoreError, work_average};

/// What a tile shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum FigureKind {
    Throughput,
    Fps,
    CpuClock,
    CpuTemp,
    CpuPower,
    GpuClock,
    VramClock,
    GpuTemp,
    GpuPower,
    CpuGpuPower,
    DriveTemp,
}

/// How the readings of several channels become one value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Combine {
    Mean,
    Sum,
}

/// The telemetry channels a figure reads and how they combine.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Source {
    pub channels: Vec<String>,
    pub combine: Combine,
}

/// Which wording a tile caption uses; `Finished` also covers a stored run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Running,
    Finished,
}

/// One tile's content. `value == None` = the sensor (or the data) is missing: the view prints [`NOT_AVAILABLE`].
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Figure {
    pub kind: FigureKind,
    pub caption: String,
    pub value: Option<String>,
}

/// The text of a tile whose sensor or data is missing.
pub(crate) const NOT_AVAILABLE: &str = "not available";

/// Key under which a live run keeps the tick-combined CPU clock samples (not a channel id).
pub(crate) const CPU_CLOCK_KEY: &str = "cpu.active_clock";

/// Drive temperature extra metric of the storage workloads.
pub(crate) const DRIVE_TEMP_METRIC: &str = "result.nvme_temp_c";

const CPU_POWER_IDS: [&str; 3] = ["amd.package_power", "intel.package_power", "synthetic.package_power"];
const CPU_TEMP_IDS: [&str; 3] = ["amd.tctl", "intel.package_temp", "synthetic.package_temp"];

/// The figures of a workload in display order: its throughput where that says something, then the sensors that
/// matter for the part it stresses. A benchmark has none (its tiles are scores); a plugin keeps its single headline.
pub(crate) fn figure_set(workload_id: &str) -> &'static [FigureKind] {
    use FigureKind::*;
    match workload_id {
        "cpu.clock" | "cpu.heat" => &[CpuClock, CpuTemp, CpuPower],
        "cpu.memory" => &[Throughput, CpuClock, CpuTemp, CpuPower],
        "mem.bandwidth" | "mem.latency" => &[Throughput, CpuTemp, CpuPower],
        "mem.stability" => &[CpuTemp, CpuPower],
        "gpu.compute" => &[Throughput, GpuClock, VramClock, GpuTemp, GpuPower],
        "gpu.heat" => &[GpuClock, VramClock, GpuTemp, GpuPower],
        "gpu.raster" | "gpu.ray" | "gpu.mixed" => &[Throughput, Fps, GpuClock, VramClock, GpuTemp, GpuPower],
        "gpu.bandwidth" => &[Throughput, VramClock, GpuClock, GpuTemp, GpuPower],
        "gpu.vram" => &[VramClock, GpuClock, GpuTemp, GpuPower],
        "gpu.pcie" => &[Throughput, GpuTemp, GpuPower],
        "storage.throughput" | "storage.responsiveness" | "storage.sustained" => &[Throughput, DriveTemp],
        "sys.power" => &[CpuGpuPower, CpuPower, GpuPower],
        id if analysis::bench::is_benchmark(id) => &[],
        _ => &[Throughput],
    }
}

/// The workload's set holds a throughput figure.
pub(crate) fn throughput_in_set(workload_id: &str) -> bool {
    figure_set(workload_id).contains(&FigureKind::Throughput)
}

/// What the figure is called.
pub(crate) fn label(kind: FigureKind) -> &'static str {
    match kind {
        FigureKind::Throughput => "Throughput",
        FigureKind::Fps => "FPS",
        FigureKind::CpuClock => "CPU active clock",
        FigureKind::CpuTemp => "CPU temperature",
        FigureKind::CpuPower => "CPU package power",
        FigureKind::GpuClock => "GPU clock",
        FigureKind::VramClock => "VRAM clock",
        FigureKind::GpuTemp => "GPU temperature",
        FigureKind::GpuPower => "GPU power",
        FigureKind::CpuGpuPower => "CPU + GPU power",
        FigureKind::DriveTemp => "Drive temperature",
    }
}

/// "<label> (<qualifier>)": "now" while running; after the run the mean of a rate, the peak of a temperature and the
/// average over the measured work of everything else.
pub(crate) fn caption(kind: FigureKind, phase: Phase) -> String {
    let qualifier = match (phase, kind) {
        (Phase::Running, _) => "now",
        (Phase::Finished, FigureKind::Throughput | FigureKind::Fps) => "mean",
        (Phase::Finished, FigureKind::CpuTemp | FigureKind::GpuTemp | FigureKind::DriveTemp) => "peak",
        (Phase::Finished, _) => "avg",
    };
    format!("{} ({qualifier})", label(kind))
}

/// The prefix of an NVML channel id ("nvml.gpu1_" of "nvml.gpu1_power"), None for any other id.
fn nvml_prefix(id: &str) -> Option<&str> {
    const HEAD: &str = "nvml.gpu";
    let rest = id.strip_prefix(HEAD)?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    (digits > 0 && rest[digits..].starts_with('_')).then(|| &id[..HEAD.len() + digits + 1])
}

/// Every distinct `nvml.gpu<n>_` prefix among the channel ids, in order of appearance.
pub(crate) fn nvml_prefixes(channel_ids: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for p in channel_ids.iter().filter_map(|id| nvml_prefix(id)) {
        if !out.iter().any(|o| o == p) {
            out.push(p.to_string());
        }
    }
    out
}

/// The channel prefix of the GPU the figures read: the stressed GPU's when the run recorded it, else the only GPU
/// the channel list has; with none or several (and no stressed one) there is no way to tell, so `None`.
pub(crate) fn gpu_prefix(stressed: Option<&str>, channel_ids: &[&str]) -> Option<String> {
    if let Some(p) = stressed {
        return Some(p.to_string());
    }
    let mut all = nvml_prefixes(channel_ids);
    if all.len() == 1 { all.pop() } else { None }
}

/// Whether `id` is `<provider>.core<digits><suffix>`.
fn core_channel(id: &str, provider: &str, suffix: &str) -> bool {
    let Some(rest) = id.strip_prefix(provider).and_then(|r| r.strip_prefix(".core")) else { return false };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && &rest[digits..] == suffix
}

/// The channels a figure is read from, from the channel ids alone; `None` when the sensor is missing and for the
/// figures no channel feeds (throughput, FPS, drive temperature).
pub(crate) fn source(kind: FigureKind, channel_ids: &[&str], gpu_prefix: Option<&str>) -> Option<Source> {
    let one = |id: String| Some(Source { channels: vec![id], combine: Combine::Mean });
    let first = |candidates: &[&str]| candidates.iter().find(|c| channel_ids.contains(c)).map(|c| (*c).to_string());
    let gpu = |suffix: &str| {
        let id = format!("{}{suffix}", gpu_prefix?);
        channel_ids.contains(&id.as_str()).then_some(id)
    };
    match kind {
        FigureKind::CpuClock => {
            let with = |provider: &str, suffix: &str| -> Vec<String> {
                channel_ids.iter().filter(|id| core_channel(id, provider, suffix)).map(|id| (*id).to_string()).collect()
            };
            let channels = ["amd", "intel"]
                .iter()
                .map(|p| with(p, "_active_clock"))
                .find(|c| !c.is_empty())
                .unwrap_or_else(|| with("synthetic", "_clock"));
            (!channels.is_empty()).then_some(Source { channels, combine: Combine::Mean })
        }
        FigureKind::CpuTemp => first(&CPU_TEMP_IDS).and_then(one),
        FigureKind::CpuPower => first(&CPU_POWER_IDS).and_then(one),
        FigureKind::GpuClock => gpu("graphics_clock").and_then(one),
        FigureKind::VramClock => gpu("mem_clock").and_then(one),
        FigureKind::GpuTemp => gpu("temp").and_then(one),
        FigureKind::GpuPower => gpu("power").and_then(one),
        FigureKind::CpuGpuPower => {
            Some(Source { channels: vec![first(&CPU_POWER_IDS)?, gpu("power")?], combine: Combine::Sum })
        }
        FigureKind::Throughput | FigureKind::Fps | FigureKind::DriveTemp => None,
    }
}

/// The channels whose raw samples a live run keeps for the average figures of `set`: the CPU power channel and, of
/// every GPU the channel list has, the clocks and the power the set reads. Temperatures need no samples (their peak
/// is a running maximum) and the CPU clock is kept tick-combined under [`CPU_CLOCK_KEY`].
pub(crate) fn sample_channels(set: &[FigureKind], channel_ids: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut add = |id: Option<String>| {
        if let Some(id) = id.filter(|id| !out.contains(id)) {
            out.push(id);
        }
    };
    let has = |k: FigureKind| set.contains(&k);
    if has(FigureKind::CpuPower) || has(FigureKind::CpuGpuPower) {
        add(source(FigureKind::CpuPower, channel_ids, None).map(|s| s.channels[0].clone()));
    }
    for prefix in nvml_prefixes(channel_ids) {
        let p = Some(prefix.as_str());
        for (kind, wanted) in [
            (FigureKind::GpuClock, has(FigureKind::GpuClock)),
            (FigureKind::VramClock, has(FigureKind::VramClock)),
            (FigureKind::GpuPower, has(FigureKind::GpuPower) || has(FigureKind::CpuGpuPower)),
        ] {
            if wanted {
                add(source(kind, channel_ids, p).map(|s| s.channels[0].clone()));
            }
        }
    }
    out
}

/// One value of several channels at one tick. Missing and non-finite entries are left out: a Mean is the mean of the
/// rest (None when nothing is left), a Sum needs every entry present and finite (None otherwise, and for no entry).
pub(crate) fn combine_tick(values: &[Option<f64>], c: Combine) -> Option<f64> {
    match c {
        Combine::Mean => {
            let (sum, n) =
                values.iter().flatten().filter(|v| v.is_finite()).fold((0.0f64, 0u32), |(s, n), v| (s + v, n + 1));
            (n > 0).then(|| sum / f64::from(n))
        }
        Combine::Sum => {
            if values.is_empty() {
                return None;
            }
            let mut sum = 0.0;
            for v in values {
                match v {
                    Some(x) if x.is_finite() => sum += x,
                    _ => return None,
                }
            }
            Some(sum)
        }
    }
}

/// Several series (t_ns, value) as one: the samples are grouped by `t_ns` (ascending), each tick becomes one
/// [`combine_tick`] of the series' values at it, and a tick that gives none is dropped. One series comes out as it
/// went in, minus the non-finite values.
pub(crate) fn combine_series(series: &[Vec<(i64, f64)>], c: Combine) -> Vec<(i64, f64)> {
    let mut ticks: BTreeMap<i64, Vec<Option<f64>>> = BTreeMap::new();
    for (k, s) in series.iter().enumerate() {
        for &(t, v) in s {
            ticks.entry(t).or_insert_with(|| vec![None; series.len()])[k] = Some(v);
        }
    }
    ticks.into_iter().filter_map(|(t, values)| combine_tick(&values, c).map(|v| (t, v))).collect()
}

/// Frames per second at `ops_per_sec`: the derived FPS of a scene workload, or, for `gpu.mixed` (one op = one pixel
/// of its `width` x `height` frame), `ops_per_sec` over the frame's pixels; `None` otherwise or when a size is missing
/// or zero or the rate is not a positive finite number.
pub(crate) fn fps(workload_id: &str, params: Option<&serde_json::Value>, ops_per_sec: f64) -> Option<f64> {
    if let Some(f) = analysis::fps::derived_fps(workload_id, params, ops_per_sec) {
        return Some(f);
    }
    if workload_id != "gpu.mixed" || !ops_per_sec.is_finite() || ops_per_sec <= 0.0 {
        return None;
    }
    let size = |key: &str| params?.get(key)?.as_u64();
    let pixels = size("width")?.checked_mul(size("height")?).filter(|&p| p > 0)?;
    Some(ops_per_sec / pixels as f64)
}

/// The mean of a run's repeat rates in `ops_unit` with its 95% interval ("1.10 GiB/s ± 4.5%", no interval for one
/// repeat): (mean, text); `None` when no repeat has a usable rate. The one text of a finished throughput.
pub(crate) fn mean_rate(rates: &[f64], ops_unit: &str) -> Option<(f64, String)> {
    let st = analysis::sample_stats(rates)?;
    let mut t = fmt_rate(st.mean, ops_unit);
    if st.n >= 2 && st.mean != 0.0 {
        t.push_str(&format!(" \u{b1} {:.1}%", st.ci95_half / st.mean.abs() * 100.0));
    }
    Some((st.mean, t))
}

/// A value as the tile prints it. The units are the ones the channel descriptors use, so the text matches the
/// Overview rows.
pub(crate) fn format_value(kind: FigureKind, v: f64, ops_unit: &str) -> String {
    match kind {
        FigureKind::Throughput => fmt_rate(v, ops_unit),
        FigureKind::Fps => analysis::fps::fmt_fps_compact(v),
        FigureKind::CpuClock | FigureKind::GpuClock | FigureKind::VramClock => fmt_value(v, "MHz"),
        FigureKind::CpuTemp | FigureKind::GpuTemp | FigureKind::DriveTemp => fmt_value(v, "C"),
        FigureKind::CpuPower | FigureKind::GpuPower | FigureKind::CpuGpuPower => fmt_value(v, "W"),
    }
}

/// The tile text of a value: `None` for a missing or non-finite one (never a formatted 0).
fn text(kind: FigureKind, v: Option<f64>, ops_unit: &str) -> Option<String> {
    v.filter(|v| v.is_finite()).map(|v| format_value(kind, v, ops_unit))
}

/// Figures of a live run in [`figure_set`] order: while it runs the current values, once it finished the final ones.
pub(crate) fn live_figures(live: &LiveRun) -> Vec<Figure> {
    let finished = match &live.status {
        LiveStatus::Running => None,
        LiveStatus::Finished(s) => Some(s),
    };
    let phase = if finished.is_some() { Phase::Finished } else { Phase::Running };
    let ids = live.channel_ids();
    let prefix = gpu_prefix(live.stressed_gpu_prefix(), &ids);
    let params = Some(&live.resolved_params);
    // The mean rate of the finished run (the text and the number the FPS follows).
    let mean = finished.and_then(|s| {
        let rates: Vec<f64> = s.repeats.iter().map(|r| r.ops_per_sec).collect();
        mean_rate(&rates, &live.ops_unit)
    });
    let current = live.current_ops_per_sec();
    figure_set(&live.workload_id)
        .iter()
        .map(|&kind| {
            let value = match (kind, finished.is_some()) {
                (FigureKind::Throughput, false) => text(kind, current, &live.ops_unit),
                (FigureKind::Throughput, true) => mean.as_ref().map(|(_, t)| t.clone()),
                (FigureKind::Fps, false) => current.and_then(|c| text(kind, fps(&live.workload_id, params, c), "")),
                (FigureKind::Fps, true) => {
                    mean.as_ref().and_then(|(m, _)| text(kind, fps(&live.workload_id, params, *m), ""))
                }
                (FigureKind::DriveTemp, false) => text(kind, live.drive_temp().last(), ""),
                (_, true) => text(kind, live.final_figure_value(kind), ""),
                (_, false) => {
                    let now = source(kind, &ids, prefix.as_deref()).and_then(|s| {
                        let last: Vec<Option<f64>> =
                            s.channels.iter().map(|c| live.series_by_id(c).and_then(|x| x.stats.last())).collect();
                        combine_tick(&last, s.combine)
                    });
                    text(kind, now, "")
                }
            };
            Figure { kind, caption: caption(kind, phase), value }
        })
        .collect()
}

/// The samples of a stored run's channels, each read once.
struct StoredSamples<'a> {
    store: &'a Store,
    id: RunId,
    cache: HashMap<String, Vec<(i64, f64)>>,
}

impl StoredSamples<'_> {
    fn channel(&mut self, channel: &str) -> Result<&[(i64, f64)], StoreError> {
        if !self.cache.contains_key(channel) {
            let samples = self.store.channel_samples(self.id, channel)?;
            self.cache.insert(channel.to_string(), samples);
        }
        Ok(&self.cache[channel])
    }
}

/// Sensor values of a stored run (every kind of the set except Throughput and Fps), `None` = not available:
/// temperatures are the peak over the run, the other sensors the average over the measured work. The same values
/// the live run reports at its end. Opens nothing: the caller passes the store. Reads iterations and telemetry: call
/// it off the UI thread.
pub(crate) fn stored_values(
    store: &Store,
    id: RunId,
    workload_id: &str,
) -> Result<Vec<(FigureKind, Option<f64>)>, StoreError> {
    let set: Vec<FigureKind> = figure_set(workload_id)
        .iter()
        .copied()
        .filter(|k| !matches!(k, FigureKind::Throughput | FigureKind::Fps))
        .collect();
    if set.is_empty() {
        return Ok(Vec::new());
    }
    let d = store.get_run(id)?;
    let channels = serde_json::from_str::<Vec<telemetry::ChannelDesc>>(&d.channels_json).unwrap_or_default();
    let ids: Vec<&str> = channels.iter().map(|c| c.id.as_str()).collect();
    let stressed = store::stressed_gpu_json(d.devices_json.as_deref()).and_then(|g| g.telemetry_prefix);
    let prefix = gpu_prefix(stressed.as_deref(), &ids);
    let averaged = |k: &FigureKind| !matches!(k, FigureKind::CpuTemp | FigureKind::GpuTemp | FigureKind::DriveTemp);
    let work = if set.iter().any(averaged) { store.work_intervals(id)? } else { Vec::new() };
    let mut samples = StoredSamples { store, id, cache: HashMap::new() };
    let mut out = Vec::with_capacity(set.len());
    for kind in set {
        let src = source(kind, &ids, prefix.as_deref());
        let value = match (kind, src) {
            (FigureKind::DriveTemp, _) => store.iteration_metric_max(id, DRIVE_TEMP_METRIC)?,
            (_, None) => None,
            (FigureKind::CpuTemp | FigureKind::GpuTemp, Some(s)) => {
                let all = samples.channel(&s.channels[0])?;
                all.iter().map(|&(_, v)| v).filter(|v| v.is_finite()).reduce(f64::max)
            }
            (_, Some(s)) => {
                let mut series = Vec::with_capacity(s.channels.len());
                for c in &s.channels {
                    series.push(samples.channel(c)?.to_vec());
                }
                work_average(&combine_series(&series, s.combine), &work).ok()
            }
        };
        out.push((kind, value.filter(|v| v.is_finite())));
    }
    Ok(out)
}

/// Figures of a stored run in [`figure_set`] order. `mean_ops` = mean ops/s over the repeats (None = no samples),
/// `throughput_text` = the already formatted mean text without an FPS suffix, `values` = [`stored_values`].
pub(crate) fn stored_figures(
    workload_id: &str,
    params: Option<&serde_json::Value>,
    mean_ops: Option<f64>,
    throughput_text: Option<String>,
    values: &[(FigureKind, Option<f64>)],
) -> Vec<Figure> {
    figure_set(workload_id)
        .iter()
        .map(|&kind| {
            let value = match kind {
                FigureKind::Throughput => throughput_text.clone(),
                FigureKind::Fps => mean_ops.and_then(|m| text(kind, fps(workload_id, params, m), "")),
                _ => values.iter().find(|(k, _)| *k == kind).and_then(|(_, v)| text(kind, *v, "")),
            };
            Figure { kind, caption: caption(kind, Phase::Finished), value }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::{RunController, default_registry};
    use engine::{IterationRecord, RunEvent, RunSpec, RunStatus, RunSummary};
    use serde_json::json;
    use telemetry::{ChannelDesc, ChannelKind, Reading};
    use workload_api::Mode;
    use FigureKind::*;

    const MS: u64 = 1_000_000;

    // ---- the table ----

    /// The table of the spec, written out independently of `figure_set`.
    fn expected_sets() -> Vec<(&'static str, Vec<FigureKind>)> {
        vec![
            ("cpu.clock", vec![CpuClock, CpuTemp, CpuPower]),
            ("cpu.heat", vec![CpuClock, CpuTemp, CpuPower]),
            ("cpu.memory", vec![Throughput, CpuClock, CpuTemp, CpuPower]),
            ("mem.bandwidth", vec![Throughput, CpuTemp, CpuPower]),
            ("mem.latency", vec![Throughput, CpuTemp, CpuPower]),
            ("mem.stability", vec![CpuTemp, CpuPower]),
            ("gpu.compute", vec![Throughput, GpuClock, VramClock, GpuTemp, GpuPower]),
            ("gpu.heat", vec![GpuClock, VramClock, GpuTemp, GpuPower]),
            ("gpu.raster", vec![Throughput, Fps, GpuClock, VramClock, GpuTemp, GpuPower]),
            ("gpu.ray", vec![Throughput, Fps, GpuClock, VramClock, GpuTemp, GpuPower]),
            ("gpu.mixed", vec![Throughput, Fps, GpuClock, VramClock, GpuTemp, GpuPower]),
            ("gpu.bandwidth", vec![Throughput, VramClock, GpuClock, GpuTemp, GpuPower]),
            ("gpu.vram", vec![VramClock, GpuClock, GpuTemp, GpuPower]),
            ("gpu.pcie", vec![Throughput, GpuTemp, GpuPower]),
            ("storage.throughput", vec![Throughput, DriveTemp]),
            ("storage.responsiveness", vec![Throughput, DriveTemp]),
            ("storage.sustained", vec![Throughput, DriveTemp]),
            ("sys.power", vec![CpuGpuPower, CpuPower, GpuPower]),
        ]
    }

    #[test]
    fn every_builtin_workload_has_its_figure_set() {
        let all = RunController::new(default_registry().unwrap()).descriptors();
        let descriptors: Vec<_> = all.into_iter().filter(|d| !analysis::bench::is_benchmark(&d.id)).collect();
        assert_eq!(descriptors.len(), 18, "built-in workload count changed: give the new one a figure set");
        let table = expected_sets();
        for d in &descriptors {
            let (_, want) = table
                .iter()
                .find(|(id, _)| *id == d.id)
                .unwrap_or_else(|| panic!("{} has no figure set in the table", d.id));
            assert_eq!(figure_set(&d.id), want.as_slice(), "{}", d.id);
        }
        // The storage ids exist on Windows only: the rest of the table is checked either way.
        for (id, want) in &table {
            assert_eq!(figure_set(id), want.as_slice(), "{id}");
        }
    }

    #[test]
    fn figure_sets_by_class_and_the_throughput_rule() {
        assert_eq!(figure_set("cpu.memory")[0], Throughput);
        assert_eq!(figure_set("mem.bandwidth")[0], Throughput);
        assert!(figure_set("gpu.raster").contains(&Fps) && figure_set("gpu.mixed").contains(&Fps));
        assert!(!figure_set("gpu.compute").contains(&Fps));
        assert_eq!(figure_set("storage.sustained"), [Throughput, DriveTemp]);
        assert_eq!(figure_set("sys.power"), [CpuGpuPower, CpuPower, GpuPower]);
        for id in ["sys.power", "cpu.clock", "cpu.heat", "gpu.heat", "mem.stability", "gpu.vram"] {
            assert!(!throughput_in_set(id), "{id}");
        }
        for id in ["cpu.memory", "mem.bandwidth", "mem.latency", "gpu.compute", "gpu.bandwidth", "gpu.pcie"] {
            assert!(throughput_in_set(id), "{id}");
        }
        // A plugin keeps its single headline whatever its class; so does an id nobody knows.
        assert_eq!(figure_set("cpu.acme.demo"), [Throughput]);
        assert_eq!(figure_set("gpu.acme.demo"), [Throughput]);
        assert_eq!(figure_set("nothing.at.all"), [Throughput]);
        // A benchmark shows scores, not figures.
        for id in ["bench.cpu", "bench.memory", "bench.gpu"] {
            assert!(figure_set(id).is_empty(), "{id}");
        }
    }

    #[test]
    fn captions_follow_the_phase() {
        assert_eq!(caption(Throughput, Phase::Running), "Throughput (now)");
        assert_eq!(caption(CpuClock, Phase::Running), "CPU active clock (now)");
        assert_eq!(caption(Throughput, Phase::Finished), "Throughput (mean)");
        assert_eq!(caption(Fps, Phase::Finished), "FPS (mean)");
        for k in [CpuTemp, GpuTemp, DriveTemp] {
            assert!(caption(k, Phase::Finished).ends_with("(peak)"), "{k:?}");
        }
        for k in [CpuClock, CpuPower, GpuClock, VramClock, GpuPower, CpuGpuPower] {
            assert!(caption(k, Phase::Finished).ends_with("(avg)"), "{k:?}");
        }
        assert_eq!(caption(CpuGpuPower, Phase::Finished), "CPU + GPU power (avg)");
        assert_eq!(caption(VramClock, Phase::Running), "VRAM clock (now)");
    }

    // ---- sensors ----

    #[test]
    fn gpu_prefix_stressed_or_the_only_gpu() {
        let one = ["nvml.gpu0_power", "nvml.gpu0_temp", "amd.tctl"];
        assert_eq!(gpu_prefix(None, &one).as_deref(), Some("nvml.gpu0_"));
        let two = ["nvml.gpu0_power", "nvml.gpu1_power", "nvml.gpu1_temp"];
        assert_eq!(gpu_prefix(None, &two), None);
        assert_eq!(gpu_prefix(Some("nvml.gpu1_"), &two).as_deref(), Some("nvml.gpu1_"));
        // The stressed GPU wins even when the list has only another one, or none.
        assert_eq!(gpu_prefix(Some("nvml.gpu2_"), &one).as_deref(), Some("nvml.gpu2_"));
        assert_eq!(gpu_prefix(None, &["amd.tctl"]), None);
        // A two-digit index and a look-alike id.
        assert_eq!(gpu_prefix(None, &["nvml.gpu12_temp", "nvml.gpu12_power"]).as_deref(), Some("nvml.gpu12_"));
        assert_eq!(gpu_prefix(None, &["nvml.gpu_power", "nvml.gpuX_power"]), None);
    }

    fn ids_of<'a>(s: &'a Option<Source>) -> Vec<&'a str> {
        s.as_ref().map(|s| s.channels.iter().map(String::as_str).collect()).unwrap_or_default()
    }

    #[test]
    fn source_of_an_amd_list() {
        let ids = [
            "amd.core0_active_clock",
            "amd.core1_active_clock",
            "amd.core0_eff_clock",
            "amd.core_active_clock",
            "amd.tctl",
            "amd.package_power",
            "synthetic.package_temp",
        ];
        let clock = source(CpuClock, &ids, None);
        assert_eq!(ids_of(&clock), ["amd.core0_active_clock", "amd.core1_active_clock"]);
        assert_eq!(clock.unwrap().combine, Combine::Mean);
        assert_eq!(ids_of(&source(CpuTemp, &ids, None)), ["amd.tctl"]);
        assert_eq!(ids_of(&source(CpuPower, &ids, None)), ["amd.package_power"]);
        // Not channel-fed.
        for k in [Throughput, Fps, DriveTemp] {
            assert_eq!(source(k, &ids, None), None, "{k:?}");
        }
    }

    #[test]
    fn source_of_an_intel_list_and_a_synthetic_list() {
        let intel = ["intel.core0_active_clock", "intel.core1_active_clock", "intel.package_temp", "intel.package_power"];
        assert_eq!(ids_of(&source(CpuClock, &intel, None)), ["intel.core0_active_clock", "intel.core1_active_clock"]);
        assert_eq!(ids_of(&source(CpuTemp, &intel, None)), ["intel.package_temp"]);
        assert_eq!(ids_of(&source(CpuPower, &intel, None)), ["intel.package_power"]);
        let synthetic = [
            "synthetic.core0_clock",
            "synthetic.core0_eff_clock",
            "synthetic.core1_clock",
            "synthetic.package_temp",
            "synthetic.package_power",
        ];
        assert_eq!(ids_of(&source(CpuClock, &synthetic, None)), ["synthetic.core0_clock", "synthetic.core1_clock"]);
        assert_eq!(ids_of(&source(CpuTemp, &synthetic, None)), ["synthetic.package_temp"]);
        assert_eq!(ids_of(&source(CpuPower, &synthetic, None)), ["synthetic.package_power"]);
        // AMD wins over Intel, a real provider over the synthetic one.
        let mixed = ["synthetic.core0_clock", "intel.core0_active_clock", "amd.core0_active_clock", "intel.package_power"];
        assert_eq!(ids_of(&source(CpuClock, &mixed, None)), ["amd.core0_active_clock"]);
        assert_eq!(ids_of(&source(CpuPower, &mixed, None)), ["intel.package_power"]);
    }

    #[test]
    fn a_missing_sensor_has_no_source() {
        // No Tctl, no CPU clock, no CPU power.
        let ids = ["amd.package_power_limit", "nvml.gpu0_power"];
        assert_eq!(source(CpuTemp, &ids, None), None);
        assert_eq!(source(CpuClock, &ids, None), None);
        assert_eq!(source(CpuPower, &ids, None), None);
        // No NVML channels at all, or a prefix whose channel is not there.
        let cpu_only = ["synthetic.package_power", "synthetic.package_temp"];
        for k in [GpuClock, VramClock, GpuTemp, GpuPower] {
            assert_eq!(source(k, &cpu_only, None), None, "{k:?}");
            assert_eq!(source(k, &cpu_only, Some("nvml.gpu0_")), None, "{k:?}");
        }
        assert_eq!(source(GpuTemp, &["nvml.gpu0_power"], Some("nvml.gpu0_")), None);
        assert_eq!(ids_of(&source(GpuPower, &["nvml.gpu0_power"], Some("nvml.gpu0_"))), ["nvml.gpu0_power"]);
        // The GPU figures read the given prefix only.
        let two = ["nvml.gpu0_power", "nvml.gpu1_power", "nvml.gpu1_graphics_clock", "nvml.gpu1_mem_clock", "nvml.gpu1_temp"];
        assert_eq!(ids_of(&source(GpuPower, &two, Some("nvml.gpu1_"))), ["nvml.gpu1_power"]);
        assert_eq!(ids_of(&source(GpuClock, &two, Some("nvml.gpu1_"))), ["nvml.gpu1_graphics_clock"]);
        assert_eq!(ids_of(&source(VramClock, &two, Some("nvml.gpu1_"))), ["nvml.gpu1_mem_clock"]);
        assert_eq!(ids_of(&source(GpuTemp, &two, Some("nvml.gpu1_"))), ["nvml.gpu1_temp"]);
        assert_eq!(source(GpuClock, &two, Some("nvml.gpu0_")), None);
    }

    #[test]
    fn cpu_plus_gpu_power_needs_both_sensors() {
        let both = ["amd.package_power", "nvml.gpu0_power"];
        let s = source(CpuGpuPower, &both, Some("nvml.gpu0_")).unwrap();
        assert_eq!((s.channels, s.combine), (vec!["amd.package_power".into(), "nvml.gpu0_power".into()], Combine::Sum));
        assert_eq!(source(CpuGpuPower, &["amd.package_power"], Some("nvml.gpu0_")), None);
        assert_eq!(source(CpuGpuPower, &["nvml.gpu0_power"], Some("nvml.gpu0_")), None);
        assert_eq!(source(CpuGpuPower, &both, None), None);
    }

    #[test]
    fn sample_channels_name_what_the_set_averages() {
        let ids = ["synthetic.package_power", "synthetic.core0_clock", "nvml.gpu0_power", "nvml.gpu0_graphics_clock"];
        // CPU set: the CPU power only (the clock is kept tick-combined, temperatures need no samples).
        assert_eq!(sample_channels(figure_set("cpu.heat"), &ids), ["synthetic.package_power"]);
        assert_eq!(
            sample_channels(figure_set("sys.power"), &ids),
            ["synthetic.package_power", "nvml.gpu0_power"]
        );
        assert_eq!(sample_channels(figure_set("gpu.compute"), &ids), ["nvml.gpu0_graphics_clock", "nvml.gpu0_power"]);
        assert!(sample_channels(figure_set("storage.throughput"), &ids).is_empty());
        assert!(sample_channels(&[Throughput], &ids).is_empty());
    }

    // ---- combining ----

    #[test]
    fn combine_tick_mean_and_sum() {
        assert_eq!(combine_tick(&[Some(2.0), Some(4.0)], Combine::Mean), Some(3.0));
        assert_eq!(combine_tick(&[Some(2.0), None, Some(f64::NAN), Some(6.0)], Combine::Mean), Some(4.0));
        assert_eq!(combine_tick(&[None, Some(f64::INFINITY)], Combine::Mean), None);
        assert_eq!(combine_tick(&[], Combine::Mean), None);
        assert_eq!(combine_tick(&[Some(2.0), Some(4.0)], Combine::Sum), Some(6.0));
        assert_eq!(combine_tick(&[Some(2.0), None], Combine::Sum), None);
        assert_eq!(combine_tick(&[Some(2.0), Some(f64::NAN)], Combine::Sum), None);
        assert_eq!(combine_tick(&[], Combine::Sum), None);
    }

    #[test]
    fn combine_series_groups_by_time() {
        let a = vec![(1, 10.0), (2, 20.0), (3, 30.0)];
        let b = vec![(2, 4.0), (3, 6.0), (4, 8.0)];
        // Mean: every tick with at least one value; Sum: only the ticks both series have.
        assert_eq!(
            combine_series(&[a.clone(), b.clone()], Combine::Mean),
            [(1, 10.0), (2, 12.0), (3, 18.0), (4, 8.0)]
        );
        assert_eq!(combine_series(&[a.clone(), b], Combine::Sum), [(2, 24.0), (3, 36.0)]);
        // One series comes out as it went in, without its non-finite values.
        let c = vec![(1, 1.0), (2, f64::NAN), (3, 3.0), (4, f64::INFINITY)];
        assert_eq!(combine_series(&[c], Combine::Mean), [(1, 1.0), (3, 3.0)]);
        assert_eq!(combine_series(&[a.clone()], Combine::Sum), a);
        assert!(combine_series(&[], Combine::Mean).is_empty());
        assert!(combine_series(&[Vec::new(), Vec::new()], Combine::Sum).is_empty());
    }

    // ---- FPS and text ----

    #[test]
    fn fps_of_scenes_pixels_and_others() {
        let p = json!({"width": 100, "height": 50});
        // A scene workload: the shared derivation.
        assert_eq!(fps("gpu.raster", Some(&p), 150_000.0), Some(30.0));
        assert_eq!(fps("gpu.raster", Some(&p), 150_000.0), analysis::fps::derived_fps("gpu.raster", Some(&p), 150_000.0));
        // The mixed workload: one op is one pixel.
        assert_eq!(fps("gpu.mixed", Some(&p), 150_000.0), Some(30.0));
        assert_eq!(fps("gpu.mixed", Some(&json!({"width": 100})), 150_000.0), None);
        assert_eq!(fps("gpu.mixed", Some(&json!({"width": 0, "height": 50})), 150_000.0), None);
        assert_eq!(fps("gpu.mixed", Some(&json!({})), 150_000.0), None);
        assert_eq!(fps("gpu.mixed", None, 150_000.0), None);
        assert_eq!(fps("gpu.mixed", Some(&p), f64::NAN), None);
        assert_eq!(fps("gpu.mixed", Some(&p), 0.0), None);
        // Anything else has none.
        assert_eq!(fps("cpu.heat", Some(&p), 150_000.0), None);
        assert_eq!(fps("gpu.compute", Some(&p), 150_000.0), None);
    }

    #[test]
    fn values_are_formatted_like_the_overview_rows() {
        assert_eq!(format_value(Throughput, 1.5e9, "op"), fmt_rate(1.5e9, "op"));
        assert_eq!(format_value(Fps, 2214.4, "op"), "2214 FPS");
        assert_eq!(format_value(CpuClock, 4250.0, ""), fmt_value(4250.0, "MHz"));
        assert_eq!(format_value(VramClock, 900.0, ""), "900 MHz");
        assert_eq!(format_value(GpuTemp, 71.25, ""), fmt_value(71.25, "C"));
        assert_eq!(format_value(CpuGpuPower, 320.0, ""), fmt_value(320.0, "W"));
        assert_eq!(text(CpuPower, None, ""), None);
        assert_eq!(text(CpuPower, Some(f64::NAN), ""), None);
        assert_eq!(text(CpuPower, Some(0.0), "").as_deref(), Some("0.0 W"));
    }

    #[test]
    fn mean_rate_has_an_interval_from_two_repeats() {
        assert_eq!(mean_rate(&[], "op"), None);
        assert_eq!(mean_rate(&[f64::NAN], "op"), None);
        assert_eq!(mean_rate(&[1.0e9], "op"), Some((1.0e9, fmt_rate(1.0e9, "op"))));
        let (mean, t) = mean_rate(&[1.0e9, 1.2e9], "op").unwrap();
        assert!((mean - 1.1e9).abs() < 1.0);
        assert!(t.starts_with(&fmt_rate(mean, "op")) && t.contains(" \u{b1} ") && t.ends_with('%'), "{t}");
    }

    // ---- a run through the store and through the live model ----

    fn chan(id: &str) -> ChannelDesc {
        ChannelDesc { id: id.into(), name: id.into(), unit: "u".into(), kind: ChannelKind::Other }
    }

    fn started(workload_id: &str, channels: &[&str]) -> RunEvent {
        let mut spec = RunSpec::new(workload_id, Mode::Stress);
        spec.label = Some("figures".into());
        RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: workload_api::Descriptor {
                id: workload_id.into(),
                version: "1".into(),
                class: workload_api::WorkloadClass::Cpu,
                name: "mock".into(),
                description: "mock".into(),
                stresses: Vec::new(),
                params_schema: json!({"type": "object"}),
                default_params: json!({}),
                ops_unit: "op".into(),
                requirements: Default::default(),
                contract_version: workload_api::CONTRACT_VERSION,
            },
            resolved_params: json!({}),
            threads: 2,
            channels: channels.iter().map(|c| chan(c)).collect(),
            system: Default::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        }
    }

    fn iteration(worker: u32, index: u64, start_ms: u64, dur_ms: u64, ops: u64) -> RunEvent {
        RunEvent::Iteration(IterationRecord {
            repeat: 0,
            worker,
            index,
            t_start_ns: start_ms * MS,
            duration_ns: dur_ms * MS,
            ops,
            bytes: 0,
            extra: Vec::new(),
            lp: None,
        })
    }

    fn finished() -> RunEvent {
        RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 1,
            iterations: 0,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        })
    }

    /// Two workers working 1 s to 11 s (a 40 ms verify gap after every iteration of worker 1), the AMD sensors read
    /// every 500 ms up to 13 s with values that change at every tick and differ outside the work.
    fn amd_run_events() -> Vec<RunEvent> {
        let mut ev = vec![started(
            "cpu.heat",
            &["amd.core0_active_clock", "amd.core1_active_clock", "amd.tctl", "amd.package_power"],
        )];
        for i in 0..100u64 {
            ev.push(iteration(0, i, 1_000 + i * 100, 100, 3));
            ev.push(iteration(1, i, 1_000 + i * 140, 100, 2));
        }
        for k in 0..=26u64 {
            let x = k as f64;
            let r = |c: &str, value: f64| Reading { channel: c.into(), value };
            ev.push(RunEvent::Telemetry {
                t_ns: k * 500 * MS,
                readings: vec![
                    r("amd.core0_active_clock", 4000.0 + 7.0 * x),
                    r("amd.core1_active_clock", 3500.0 + 3.0 * x * x / 10.0),
                    r("amd.tctl", 40.0 + (x * 1.7) % 31.0),
                    r("amd.package_power", 60.0 + 2.5 * x),
                ],
            });
        }
        ev
    }

    #[test]
    fn a_stored_run_gives_the_values_the_live_run_ended_with() {
        let events = amd_run_events();
        let mut live = LiveRun::new();
        let mut db = Store::open_in_memory().unwrap();
        let id = {
            let mut rec = db.recorder();
            let mut id = None;
            for ev in events.iter().chain(std::iter::once(&finished())) {
                live.apply(ev);
                if let Some(i) = rec.record(ev).unwrap() {
                    id = Some(i);
                }
            }
            rec.finish().unwrap();
            id.expect("a run id")
        };
        let stored = stored_values(&db, id, "cpu.heat").unwrap();
        assert_eq!(stored.iter().map(|(k, _)| *k).collect::<Vec<_>>(), [CpuClock, CpuTemp, CpuPower]);
        assert!(stored.iter().all(|(_, v)| v.is_some()), "{stored:?}");
        for (kind, value) in &stored {
            assert_eq!(live.final_figure_value(*kind), *value, "{kind:?}");
        }
        // The values are what the data says: the temperature peak over the whole run, and a power average that lies
        // between the readings inside the work (the readings outside it are lower or higher than that).
        let peak = events
            .iter()
            .filter_map(|e| match e {
                RunEvent::Telemetry { readings, .. } => readings.iter().find(|r| r.channel == "amd.tctl").map(|r| r.value),
                _ => None,
            })
            .fold(f64::MIN, f64::max);
        assert_eq!(stored[1].1, Some(peak));
        let power = stored[2].1.unwrap();
        assert!((60.0..=125.0).contains(&power), "{power}");
        // The tiles agree as well.
        let figures = live_figures(&live);
        let texts: Vec<Option<String>> = figures.iter().map(|f| f.value.clone()).collect();
        let from_store = stored_figures("cpu.heat", None, None, None, &stored);
        assert_eq!(texts, from_store.iter().map(|f| f.value.clone()).collect::<Vec<_>>());
        assert_eq!(figures.iter().map(|f| f.caption.as_str()).collect::<Vec<_>>(), [
            "CPU active clock (avg)",
            "CPU temperature (peak)",
            "CPU package power (avg)"
        ]);
    }

    #[test]
    fn stored_values_of_a_gpu_run_follow_the_stressed_gpu_and_missing_sensors_are_none() {
        let mut db = Store::open_in_memory().unwrap();
        let mut ev = vec![started("gpu.heat", &["nvml.gpu0_power", "nvml.gpu1_power", "nvml.gpu1_temp", "amd.tctl"])];
        ev.push(RunEvent::TelemetryDevices {
            t_ns: 0,
            devices: ["00000000:01:00.0", "00000000:0A:00.0"]
                .iter()
                .enumerate()
                .map(|(i, pci)| telemetry::TelemetryDevice {
                    provider: "nvml".into(),
                    channel_prefix: format!("nvml.gpu{i}_"),
                    name: "RTX".into(),
                    pci_bus_id: Some((*pci).into()),
                    ..Default::default()
                })
                .collect(),
        });
        ev.push(RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: json!({"kind": "gpu", "name": "RTX", "vulkan_index": 1, "pci_bus_id": "00000000:0A:00.0", "luid": null}),
        });
        for i in 0..40u64 {
            ev.push(iteration(0, i, 1_000 + i * 100, 100, 1));
        }
        for k in 0..=10u64 {
            let r = |c: &str, value: f64| Reading { channel: c.into(), value };
            ev.push(RunEvent::Telemetry {
                t_ns: k * 500 * MS,
                readings: vec![r("nvml.gpu0_power", 10.0), r("nvml.gpu1_power", 200.0), r("nvml.gpu1_temp", 60.0 + k as f64)],
            });
        }
        ev.push(finished());
        let mut live = LiveRun::new();
        let id = {
            let mut rec = db.recorder();
            let mut id = None;
            for e in &ev {
                live.apply(e);
                if let Some(i) = rec.record(e).unwrap() {
                    id = Some(i);
                }
            }
            rec.finish().unwrap();
            id.unwrap()
        };
        let v = stored_values(&db, id, "gpu.heat").unwrap();
        // gpu.heat: GpuClock, VramClock, GpuTemp, GpuPower; the second GPU has no clock channels.
        assert_eq!(v, [(GpuClock, None), (VramClock, None), (GpuTemp, Some(70.0)), (GpuPower, Some(200.0))]);
        for (kind, value) in &v {
            assert_eq!(live.final_figure_value(*kind), *value, "{kind:?}");
        }
        // A workload without sensor figures reads nothing; an unknown run is an error.
        assert_eq!(stored_values(&db, id, "storage.throughput").unwrap(), [(DriveTemp, None)]);
        assert!(stored_values(&db, id + 100, "gpu.heat").is_err());
    }

    #[test]
    fn stored_figures_print_the_missing_ones_as_none() {
        let values = [(CpuTemp, Some(71.0)), (CpuPower, None)];
        let f = stored_figures("mem.bandwidth", None, Some(2.0e9), Some("1.86 GiB/s".into()), &[
            (CpuTemp, Some(71.0)),
            (CpuPower, None),
        ]);
        assert_eq!(f.iter().map(|f| f.kind).collect::<Vec<_>>(), [Throughput, CpuTemp, CpuPower]);
        assert_eq!(f[0].value.as_deref(), Some("1.86 GiB/s"));
        assert_eq!(f[0].caption, "Throughput (mean)");
        assert_eq!(f[1].value, Some(format_value(CpuTemp, 71.0, "")));
        assert_eq!(f[2].value, None);
        // FPS follows the mean rate; without a mean it is missing.
        let p = json!({"width": 100, "height": 50});
        let f = stored_figures("gpu.mixed", Some(&p), Some(150_000.0), Some("x".into()), &[]);
        assert_eq!(f[1].value.as_deref(), Some("30.0 FPS"));
        assert!(f[2..].iter().all(|f| f.value.is_none()));
        let f = stored_figures("gpu.mixed", Some(&p), None, None, &values);
        assert!(f[0].value.is_none() && f[1].value.is_none());
    }
}
