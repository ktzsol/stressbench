//! Live run monitor: a header of stat tiles above four pages (Overview, Graphs, Table, Log).
use crate::app::abandoned_warning;
use crate::live::{LiveRun, LiveStats, LiveStatus, StoreStatus, status_word};
use crate::settings::WindowChoice;
use crate::theme;
use analysis::units::{fmt_rate, fmt_score, fmt_value};
use eframe::egui::{self, RichText};
use egui_plot::{Corner, HoverPosition, Legend, Line, LineStyle, Plot, PlotBounds, PlotPoint, PlotPoints};
use engine::RunStatus;
use std::borrow::Cow;
use store::score::RunScore;
use telemetry::{ChannelDesc, ChannelKind};
use workload_api::WorkloadClass;

/// Groups with more series than this plot only the highest, average and lowest value.
pub(crate) const AGG_THRESHOLD: usize = 6;
const PLOT_HEIGHT: f32 = 160.0;
/// Minimum width of one graph card; the Graphs page shows as many columns as fit.
const CARD_WIDTH: f32 = 460.0;
const MAX_COLUMNS: usize = 3;
const KIND_ORDER: [ChannelKind; 8] = [
    ChannelKind::ClockMhz,
    ChannelKind::EffectiveClockMhz,
    ChannelKind::TemperatureC,
    ChannelKind::PowerW,
    ChannelKind::VoltageV,
    ChannelKind::Percent,
    ChannelKind::Counter,
    ChannelKind::Other,
];

/// The page shown under the header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum MonitorPage {
    /// Result, throughput and a sensor summary.
    #[default]
    Overview,
    /// One plot card per sensor group.
    Graphs,
    /// Now / Min / Avg / Max of every sensor.
    Table,
    /// Event log.
    Log,
}

/// Telemetry series (indices into the descriptor slice) that share a kind, provider, unit and sensor role.
#[derive(Debug, PartialEq)]
pub(crate) struct ChartGroup {
    pub id: String,
    pub title: String,
    pub kind: ChannelKind,
    pub unit: String,
    pub series: Vec<usize>,
    /// Plotted on the Graphs page (all groups appear on the Table page).
    pub graph: bool,
    /// Indices (subset of `series`, same order) of limit channels drawn with this group's sensor; never part of the
    /// group's now/avg/peak values or its aggregate.
    pub limits: Vec<usize>,
    /// Id and title of the (kind, provider, unit) bucket this group belongs to (the pre-split grouping: the old id
    /// format "kind-{kind:?}-{prov}-{unit}" and the old title "{provider_label} · {kind_label}"). The Table page shows
    /// one section per bucket.
    pub bucket: String,
    pub bucket_title: String,
    /// `series` minus `limits`, in order; all of `series` when every series is a limit (a limit-only group).
    /// Computed once by `chart_groups`.
    pub measured: Vec<usize>,
    /// Parallel to `limits`: the series index of the sensor each limit belongs to (the measured series whose id equals
    /// the limit's id minus its trailing "_limit"), or None.
    pub limit_sensor: Vec<Option<usize>>,
    /// Sensor role key of the group (the id text after the provider and instance prefix, without a trailing "_limit",
    /// e.g. "fan", "vram_used"); empty for a group that is not split by role (not plotted).
    pub role: String,
    /// Provider of the group's sensors (the channel id text before the first '.', e.g. "nvml", "amd").
    pub provider: String,
}

fn provider(d: &ChannelDesc) -> &str {
    d.id.split_once('.').map_or(d.id.as_str(), |(p, _)| p)
}

/// Providers whose sensors matter for a workload class; None = all providers relevant.
/// Memory and storage workloads have no sensors of their own (no DIMM or drive telemetry exists; storage I/O load
/// shows on the CPU), so they follow the CPU. The combined system workload loads everything. Synthetic telemetry is
/// always relevant so the dev/smoke path shows data.
pub(crate) fn relevant_providers(class: Option<WorkloadClass>, workload_id: &str) -> Option<&'static [&'static str]> {
    if workload_id.starts_with("sys.") {
        return None;
    }
    // A fixed benchmark follows the family it measures (bench.gpu the GPU, bench.cpu the CPU), whatever class its
    // composite workload reports.
    let class = if analysis::bench::is_benchmark(workload_id) {
        match analysis::bench::family_prefix(workload_id) {
            "gpu." => Some(WorkloadClass::Gpu),
            "mem." => Some(WorkloadClass::Memory),
            "storage." => Some(WorkloadClass::Storage),
            _ => Some(WorkloadClass::Cpu),
        }
    } else {
        class
    };
    match class? {
        WorkloadClass::Cpu | WorkloadClass::Memory | WorkloadClass::Storage => Some(&["amd", "intel", "synthetic"]),
        WorkloadClass::Gpu => Some(&["nvml", "synthetic"]),
    }
}

/// Splits `groups` into (relevant, other), keeping the order within each half. A group is relevant iff the provider of
/// its first series is in `relevant`; None = everything is relevant.
pub(crate) fn split_relevant(
    groups: Vec<ChartGroup>,
    descs: &[&ChannelDesc],
    relevant: Option<&[&str]>,
) -> (Vec<ChartGroup>, Vec<ChartGroup>) {
    let Some(list) = relevant else { return (groups, Vec::new()) };
    groups.into_iter().partition(|g| g.series.first().is_none_or(|&i| list.contains(&provider(descs[i]))))
}

/// A one-line note about missing sensors; `warn` is set when a telemetry note says the provider failed.
#[derive(Debug, PartialEq)]
struct Notice {
    text: String,
    warn: bool,
    /// The full telemetry note, shown on hover.
    hover: Option<String>,
}

/// Separator between a telemetry failure and its hint in a controller note.
const HINT_SEP: &str = " \u{2014} ";

/// The warning for a provider whose controller `note` ("telemetry: PawnIO unavailable (e) \u{2014} hint") says it
/// failed: "CPU sensors unavailable \u{2014} hint", or "...: reason" when the note has no hint.
fn unavailable_notice(label: &str, note: &str) -> Notice {
    let full = note.strip_prefix("telemetry: ").unwrap_or(note);
    let text = match full.rfind(HINT_SEP) {
        Some(i) => {
            // Only the first clause of the hint is shown; the rest (a URL, installer advice) is in the hover.
            let hint = &full[i + HINT_SEP.len()..];
            let hint = hint.strip_prefix("hint: ").unwrap_or(hint);
            let hint = hint.split_once(": ").map_or(hint, |(first, _)| first);
            format!("{label} sensors unavailable \u{2014} {hint}")
        }
        None => {
            let after = full.split_once(" unavailable").map_or(full, |(_, r)| r);
            let reason = after.trim().trim_start_matches(':').trim();
            let reason = reason.strip_prefix('(').and_then(|r| r.strip_suffix(')')).unwrap_or(reason);
            if reason.is_empty() {
                format!("{label} sensors unavailable")
            } else {
                format!("{label} sensors unavailable: {reason}")
            }
        }
    };
    Notice { text, warn: true, hover: Some(full.to_string()) }
}

/// The notice for a run whose relevant sensors are missing; None when there is nothing to say: all providers are
/// relevant, a relevant group exists, the run has no telemetry channels, or telemetry was switched off.
fn missing_notice(
    relevant: Option<&[&str]>,
    have_relevant: bool,
    has_series: bool,
    notes: &[String],
) -> Option<Notice> {
    let list = relevant?;
    if have_relevant || !has_series || notes.iter().any(|n| n == "telemetry: off") {
        return None;
    }
    let (label, marker) = if list.contains(&"nvml") {
        ("GPU", "telemetry: NVML unavailable")
    } else {
        ("CPU", "telemetry: PawnIO unavailable")
    };
    Some(match notes.iter().find(|n| n.starts_with(marker)) {
        Some(n) => unavailable_notice(label, n),
        None => Notice { text: format!("No {label} sensors"), warn: false, hover: None },
    })
}

/// One line for a run without any sensor series; None when series exist. `started` is whether the run's `Started`
/// event arrived: before it only a reason is shown, since "No sensors found" would be premature.
fn no_sensors_notice(started: bool, has_series: bool, relevant: Option<&[&str]>, notes: &[String]) -> Option<Notice> {
    if has_series {
        return None;
    }
    if notes.iter().any(|n| n == "telemetry: off") {
        return Some(Notice { text: "Sensors off".to_string(), warn: false, hover: None });
    }
    let markers = [("CPU", "telemetry: PawnIO unavailable"), ("GPU", "telemetry: NVML unavailable")];
    let ordered = if relevant.is_some_and(|l| l.contains(&"nvml")) { [markers[1], markers[0]] } else { markers };
    for (label, marker) in ordered {
        if let Some(n) = notes.iter().find(|n| n.starts_with(marker)) {
            return Some(unavailable_notice(label, n));
        }
    }
    started.then(|| Notice { text: "No sensors found".to_string(), warn: false, hover: None })
}

fn notice(ui: &mut egui::Ui, n: &Notice) {
    let text = RichText::new(n.text.as_str());
    let text = if n.warn { text.color(theme::warn(ui)) } else { text.weak() };
    let resp = ui.add(egui::Label::new(text).wrap());
    if let Some(h) = &n.hover {
        resp.on_hover_text(h.as_str());
    }
}

/// Instance prefixes stripped from a channel id's role: "core", "gpu", "ccd" followed by >=1 ASCII digit and '_'.
const INSTANCE_PREFIXES: [&str; 3] = ["core", "gpu", "ccd"];

/// Role of a channel: the id text after the first '.', minus one leading instance prefix.
fn role(d: &ChannelDesc) -> &str {
    let rest = d.id.split_once('.').map_or(d.id.as_str(), |(_, r)| r);
    for p in INSTANCE_PREFIXES {
        if let Some(after) = rest.strip_prefix(p) {
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && after[digits..].starts_with('_') {
                return &after[digits + 1..];
            }
        }
    }
    rest
}

/// Grouping key of a role and whether it is a limit (only a trailing "_limit" counts).
fn role_key(role: &str) -> (&str, bool) {
    match role.strip_suffix("_limit") {
        Some(k) if !k.is_empty() => (k, true),
        _ => (role, false),
    }
}

/// Display form of a channel name without vendor jargon: register and firmware tags dropped, plain words for the
/// SMU limits and for NVML terms. Only for showing; ids, grouping and the stored name keep the original.
pub(crate) fn plain_name(name: &str) -> String {
    if name == "Tctl" {
        return "CPU temperature".to_string();
    }
    let mut s = name.to_string();
    for tag in [" (thread 0)", " (HW P-state)", " (SMU)", " (Tccd)", " (PERF_STATUS)", " (raw bits)", " (VID)"] {
        s = s.replace(tag, "");
    }
    // Longer phrases first: "memory-controller utilisation" before "utilisation". "requested voltage" and "voltage"
    // stay as they are.
    for (from, to) in [
        ("current ratio clock", "ratio clock"),
        ("PPT limit", "Power limit"),
        ("TDC current", "Sustained current"),
        ("TDC limit", "Sustained current limit"),
        ("EDC current", "Peak current"),
        ("EDC limit", "Peak current limit"),
        ("Cores (PP0) power", "Cores power"),
        ("memory-controller utilisation", "memory controller usage"),
        ("utilisation", "usage"),
        ("NVML sample time", "GPU sample time"),
    ] {
        s = s.replace(from, to);
    }
    s
}

/// Sensor label of a channel name for a group title (see the tests for the forms). A leading "GPU{n} " is dropped and
/// "CCD{n} " becomes "CCD " so the sensors of different dies stay one group.
fn sensor_label(name: &str) -> String {
    let mut s = name;
    let ccd;
    for tok in ["GPU", "CCD"] {
        if let Some(after) = s.strip_prefix(tok) {
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && after[digits..].starts_with(' ') {
                if tok == "CCD" {
                    ccd = format!("CCD {}", &after[digits + 1..]);
                    s = &ccd;
                } else {
                    s = &after[digits + 1..];
                }
                break;
            }
        }
    }
    let core;
    if let Some(after) = s.strip_prefix("Core ") {
        let digits = after.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && after[digits..].starts_with(' ') {
            core = format!("Core {}", &after[digits + 1..]);
            s = &core;
        }
    }
    for suffix in [" (P-core)", " (E-core)"] {
        if let Some(t) = s.strip_suffix(suffix) {
            s = t;
            break;
        }
    }
    let mut chars = s.chars();
    chars.next().map_or_else(String::new, |c| c.to_uppercase().chain(chars).collect())
}

fn provider_label(p: &str) -> String {
    match p {
        "amd" | "intel" => "CPU".to_string(),
        "nvml" => "GPU".to_string(),
        "synthetic" => "Synthetic".to_string(),
        other => other.to_string(),
    }
}

/// Hardware part a sensor provider belongs to. The variant order is the display order of the blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Part {
    Cpu,
    Gpu,
    Other,
}

/// "amd" | "intel" | "synthetic" -> Cpu; "nvml" -> Gpu; anything else -> Other.
pub(crate) fn part_of(provider: &str) -> Part {
    match provider {
        "amd" | "intel" | "synthetic" => Part::Cpu,
        "nvml" => Part::Gpu,
        _ => Part::Other,
    }
}

/// "CPU", "GPU", "Other hardware".
pub(crate) fn part_label(p: Part) -> &'static str {
    match p {
        Part::Cpu => "CPU",
        Part::Gpu => "GPU",
        Part::Other => "Other hardware",
    }
}

/// Stable sort by `part_of(&g.provider)`: the order inside a part stays as `chart_groups` gave it.
pub(crate) fn sort_by_part(groups: &mut [ChartGroup]) {
    groups.sort_by_key(|g| part_of(&g.provider));
}

/// Key text of a part in a sensor key.
fn part_key(p: Part) -> &'static str {
    match p {
        Part::Cpu => "cpu",
        Part::Gpu => "gpu",
        Part::Other => "other",
    }
}

/// Key of a group's sensor type for the visibility toggles: "<part>/<kind:?>/<unit>/<role>", part = "cpu" | "gpu" |
/// "other" (from `part_of(&g.provider)`), e.g. "cpu/ClockMhz/MHz/active_clock", "gpu/TemperatureC/C/temp",
/// "cpu/Counter/ms/" (a group that is not split by role has an empty role). No provider in it: a choice made on an
/// AMD CPU holds on an Intel one where the role names match.
pub(crate) fn sensor_key(g: &ChartGroup) -> String {
    format!("{}/{:?}/{}/{}", part_key(part_of(&g.provider)), g.kind, g.unit, g.role)
}

/// Sensor types hidden on the Graphs and Table pages. Drawing only.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct HiddenSensors {
    keys: std::collections::BTreeSet<String>,
}

impl HiddenSensors {
    pub(crate) fn from_keys(keys: impl IntoIterator<Item = String>) -> Self {
        Self { keys: keys.into_iter().collect() }
    }

    /// The hidden keys, sorted, no duplicates.
    pub(crate) fn keys(&self) -> Vec<String> {
        self.keys.iter().cloned().collect()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub(crate) fn is_hidden(&self, g: &ChartGroup) -> bool {
        self.has(&sensor_key(g))
    }

    /// Whether `key` is hidden.
    fn has(&self, key: &str) -> bool {
        self.keys.contains(key)
    }

    pub(crate) fn set_hidden(&mut self, key: &str, hidden: bool) {
        if hidden {
            self.keys.insert(key.to_string());
        } else {
            self.keys.remove(key);
        }
    }

    /// Shows everything: removes every key, also keys of sensors the current run does not have.
    pub(crate) fn show_all(&mut self) {
        self.keys.clear();
    }
}

/// The runs of consecutive equal parts of a list already sorted by part, as index ranges in order.
fn part_runs(parts: impl Iterator<Item = Part>) -> Vec<(Part, std::ops::Range<usize>)> {
    let mut runs: Vec<(Part, std::ops::Range<usize>)> = Vec::new();
    for (i, p) in parts.enumerate() {
        match runs.last_mut() {
            Some((last, range)) if *last == p => range.end = i + 1,
            _ => runs.push((p, i..i + 1)),
        }
    }
    runs
}

/// The heading of a part block on the Graphs and Table pages: one strong label with the part's label.
fn part_heading(ui: &mut egui::Ui, p: Part) {
    ui.add_space(4.0);
    ui.label(RichText::new(part_label(p)).strong().size(16.0));
}

/// `sensor` without a leading "{provider} " (the title already starts with the provider), first letter capitalised.
fn strip_provider(sensor: &str, provider: &str) -> String {
    let Some(rest) = sensor.strip_prefix(provider).and_then(|r| r.strip_prefix(' ')).filter(|r| !r.is_empty()) else {
        return sensor.to_string();
    };
    let mut chars = rest.chars();
    chars.next().map_or_else(String::new, |c| c.to_uppercase().chain(chars).collect())
}

fn kind_label(kind: ChannelKind, unit: &str) -> String {
    match kind {
        ChannelKind::ClockMhz => "Clock".to_string(),
        ChannelKind::EffectiveClockMhz => "Effective clock".to_string(),
        ChannelKind::TemperatureC => "Temperature".to_string(),
        ChannelKind::PowerW => "Power".to_string(),
        ChannelKind::VoltageV => "Voltage".to_string(),
        ChannelKind::Percent => "Usage".to_string(),
        // The NVML throttle-time counters (cumulative ms) get a title of their own next to the replay count.
        ChannelKind::Counter if unit == "ms" => "Throttle time".to_string(),
        ChannelKind::Counter => "Counter".to_string(),
        ChannelKind::Other => match unit {
            "A" => "Current".to_string(),
            "W" => "Power limit".to_string(),
            "ms" => "Sample time".to_string(),
            "bits" => "Flags".to_string(),
            "" => "State".to_string(),
            u => format!("Other ({u})"),
        },
    }
}

fn is_graph(kind: ChannelKind, unit: &str) -> bool {
    match kind {
        ChannelKind::ClockMhz
        | ChannelKind::EffectiveClockMhz
        | ChannelKind::TemperatureC
        | ChannelKind::PowerW
        | ChannelKind::VoltageV
        | ChannelKind::Percent => true,
        ChannelKind::Other => matches!(unit, "A" | "W"),
        ChannelKind::Counter => false,
    }
}

/// Group channels by (kind, provider, unit): clocks of a CPU and a GPU must not share one y-axis, and `Other` mixes
/// units. Graphable buckets are split further by sensor role (a limit channel joins the sensor it limits). The
/// provider is the id text before the first '.'. Groups come in `KIND_ORDER`, then by first appearance.
pub(crate) fn chart_groups(descs: &[&ChannelDesc]) -> Vec<ChartGroup> {
    let mut groups = Vec::new();
    for kind in KIND_ORDER {
        let mut keys: Vec<(&str, &str)> = Vec::new();
        for d in descs.iter().filter(|d| d.kind == kind) {
            let key = (provider(d), d.unit.as_str());
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        for (prov, unit) in keys {
            let bucket_series: Vec<usize> = (0..descs.len())
                .filter(|&i| descs[i].kind == kind && provider(descs[i]) == prov && descs[i].unit == unit)
                .collect();
            let bucket = format!("kind-{kind:?}-{prov}-{unit}");
            let bucket_title = format!("{} \u{b7} {}", provider_label(prov), kind_label(kind, unit));
            let graph = is_graph(kind, unit);
            if !graph {
                groups.push(ChartGroup {
                    id: bucket.clone(),
                    title: bucket_title.clone(),
                    kind,
                    unit: unit.to_string(),
                    measured: bucket_series.clone(),
                    series: bucket_series,
                    graph,
                    limits: Vec::new(),
                    limit_sensor: Vec::new(),
                    bucket,
                    bucket_title,
                    role: String::new(),
                    provider: prov.to_string(),
                });
                continue;
            }
            let keyed: Vec<(usize, &str, bool)> = bucket_series
                .iter()
                .map(|&i| {
                    let (k, l) = role_key(role(descs[i]));
                    (i, k, l)
                })
                .collect();
            let mut role_keys: Vec<&str> = Vec::new();
            for &(_, k, _) in &keyed {
                if !role_keys.contains(&k) {
                    role_keys.push(k);
                }
            }
            for &key in &role_keys {
                let series: Vec<usize> = keyed.iter().filter(|e| e.1 == key).map(|e| e.0).collect();
                let limits: Vec<usize> = keyed.iter().filter(|e| e.1 == key && e.2).map(|e| e.0).collect();
                let mut measured: Vec<usize> = series.iter().copied().filter(|i| !limits.contains(i)).collect();
                if measured.is_empty() {
                    measured = series.clone();
                }
                let limit_sensor: Vec<Option<usize>> = limits
                    .iter()
                    .map(|&l| {
                        let stripped = descs[l].id.strip_suffix("_limit")?;
                        measured.iter().copied().find(|&m| m != l && descs[m].id == stripped)
                    })
                    .collect();
                let title = if role_keys.len() == 1 {
                    bucket_title.clone()
                } else {
                    let label = provider_label(prov);
                    let sensor = sensor_label(&plain_name(&descs[measured[0]].name));
                    format!("{label} \u{b7} {}", strip_provider(&sensor, &label))
                };
                groups.push(ChartGroup {
                    id: format!("{bucket}-{key}"),
                    title,
                    kind,
                    unit: unit.to_string(),
                    series,
                    graph,
                    limits,
                    measured,
                    limit_sensor,
                    bucket: bucket.clone(),
                    bucket_title: bucket_title.clone(),
                    role: key.to_string(),
                    provider: prov.to_string(),
                });
            }
        }
    }
    groups
}

/// Mantissas of the nice y range tops.
const NICE_STEPS: [f64; 11] = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];

/// Mantissas of the y grid steps for steps below 25 (no 2.5, so ticks print exactly with the 1-decimal value
/// formatters).
const GRID_STEPS: [f64; 9] = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];

/// Mantissas of the y grid steps for steps of 25 and more: `GRID_STEPS` plus 2.5.
const GRID_STEPS_QUARTER: [f64; 10] = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];

/// Smallest value of the form m x 10^k, m in {1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10}, that is at least `x`; 1.0 when
/// `x` is not positive and finite.
pub(crate) fn nice_ceil(x: f64) -> f64 {
    ceil_to_steps(x, &NICE_STEPS)
}

/// Y grid step of a plot whose fixed range is 0..top: 3-4 labelled intervals, the step's mantissa in
/// {1, 1.5, 2, 3, 4, 5, 6, 8, 10}, or 2.5 when the step is 25 or more (0/25/50/75/100 on a percent axis). A 2.5 x 10^k
/// step is only used from 25 up, so every tick is a whole number and prints exactly with every 0- and 1-decimal
/// formatter; below that (1 W, 1 A, 1 ms, 10 W tops) the table without 2.5 stays (0.3, 3, ...).
pub(crate) fn y_grid_step(top: f64) -> f64 {
    let q = ceil_to_steps(top / 4.0, &GRID_STEPS_QUARTER);
    if q >= 25.0 * (1.0 - 1e-9) { q } else { ceil_to_steps(top / 4.0, &GRID_STEPS) }
}

/// Smallest value of the form m x 10^k, m in `steps` (ascending, 1.0 first, 10.0 last), that is at least `x`; 1.0 when
/// `x` is not positive and finite.
fn ceil_to_steps(x: f64, steps: &[f64]) -> f64 {
    if !(x.is_finite() && x > 0.0) {
        return 1.0;
    }
    let mut k = x.log10().floor() as i32;
    let mut base = 10f64.powi(k);
    // Guard against log10 rounding at exact powers of ten.
    if x / base < 1.0 {
        k -= 1;
        base = 10f64.powi(k);
    } else if x / base >= 10.0 {
        k += 1;
        base = 10f64.powi(k);
    }
    let m = x / base;
    let step = steps.iter().copied().find(|s| *s >= m * (1.0 - 1e-9)).unwrap_or(10.0);
    step * base
}

/// Fixed y range of a plot: always starts at 0 and covers the run's maximum so far, so the scale only ever grows.
/// `kind` is `None` for throughput.
pub(crate) fn y_bounds(kind: Option<ChannelKind>, _unit: &str, run_max: f64) -> (f64, f64) {
    let top = nice_ceil(run_max * 1.05);
    match kind {
        Some(ChannelKind::Percent) => (0.0, 100.0),
        Some(ChannelKind::TemperatureC) => (0.0, top.max(100.0)),
        _ => (0.0, top),
    }
}

/// Seconds as a clock: 75 -> "1:15", 3725 -> "1:02:05"; negative or non-finite gives "0:00".
pub(crate) fn fmt_clock(secs: f64) -> String {
    let total = if secs.is_finite() && secs > 0.0 { secs as u64 } else { 0 };
    let (h, m, s) = (total / 3600, total % 3600 / 60, total % 60);
    if h > 0 { format!("{h}:{m:02}:{s:02}") } else { format!("{m}:{s:02}") }
}

/// How a plot formats its y values.
#[derive(Clone, Copy)]
enum ValFmt<'a> {
    /// A telemetry value of this unit.
    Value(&'a str),
    /// A throughput of this ops unit.
    Rate(&'a str),
}

impl ValFmt<'_> {
    fn fmt(self, v: f64) -> String {
        match self {
            Self::Value(unit) => fmt_value(v, unit),
            Self::Rate(unit) => fmt_rate(v, unit),
        }
    }
}

/// Y-axis tick label of a plot whose range is 0..top with ticks `step` apart. A clock axis ("MHz") uses one unit for
/// all ticks (MHz up to a top of 1000, else GHz with just enough decimals for the step), so "0 MHz" and "1.00 GHz"
/// never share an axis; every other formatter is `vf.fmt` unchanged.
fn axis_label(vf: ValFmt<'_>, v: f64, top: f64, step: f64) -> String {
    match vf {
        ValFmt::Value("MHz") if v.is_finite() => {
            if top <= 1000.0 {
                return format!("{v:.0} MHz");
            }
            let ghz_step = step / 1000.0;
            let decimals = (0..=2usize)
                .find(|&d| {
                    let scaled = ghz_step * 10f64.powi(d as i32);
                    (scaled - scaled.round()).abs() < 1e-6
                })
                .unwrap_or(2);
            format!("{:.*} GHz", decimals, v / 1000.0)
        }
        _ => vf.fmt(v),
    }
}

struct PlotLine<'a> {
    name: Cow<'a, str>,
    pts: &'a [PlotPoint],
    color: egui::Color32,
    dashed: bool,
}

/// Whether a plot with these lines shows a legend.
fn show_legend(lines: &[PlotLine<'_>]) -> bool {
    lines.len() >= 2
}

fn draw_plot(ui: &mut egui::Ui, id: &str, x: (f64, f64), y: (f64, f64), vf: ValFmt<'_>, lines: &[PlotLine<'_>]) {
    // A lone series is named by the card title, so its name is only repeated when several lines share the plot.
    let single = lines.len() == 1;
    // The default log grid can pick steps too tight to label (top 80 M: 10 M apart) and then skips every label.
    let step = y_grid_step(y.1);
    let mut plot = Plot::new(id)
        .height(PLOT_HEIGHT)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .y_axis_formatter(move |m, _| axis_label(vf, m.value, y.1, step))
        .y_grid_spacer(egui_plot::uniform_grid_spacer(move |_| [step, step * 2.0, step * 4.0]))
        .x_axis_formatter(|m, _| {
            if (m.value - m.value.round()).abs() < 1e-6 { fmt_clock(m.value.round()) } else { String::new() }
        })
        .label_formatter(move |hp| match hp {
            HoverPosition::NearDataPoint { plot_name, position, .. } => {
                let at = format!("{} \u{b7} {}", fmt_clock(position.x), vf.fmt(position.y));
                Some(if single { at } else { format!("{plot_name}\n{at}") })
            }
            HoverPosition::Elsewhere { .. } => None,
        });
    if show_legend(lines) {
        plot = plot.legend(Legend::default().position(Corner::LeftTop));
    }
    plot.show(ui, |plot_ui| {
        plot_ui.set_plot_bounds(PlotBounds::from_min_max([x.0, y.0], [x.1, y.1]));
        for l in lines {
            let mut line = Line::new(l.name.as_ref(), PlotPoints::Borrowed(l.pts)).color(l.color);
            if l.dashed {
                line = line.style(LineStyle::Dashed { length: 6.0 });
            }
            plot_ui.line(line);
        }
    });
}

/// Shared inputs of the plotting pages.
struct View<'a> {
    live: &'a LiveRun,
    /// Groups of the sensors relevant to the running workload.
    groups: &'a [ChartGroup],
    /// The remaining groups, shown under "Other sensors".
    other: &'a [ChartGroup],
    /// Set when no relevant group exists.
    missing: Option<&'a Notice>,
    /// Set when the run has no sensor series at all.
    no_sensors: Option<&'a Notice>,
    /// What the run has before the visibility filter of the Graphs and Table pages.
    had: Had,
    scratch: &'a [Vec<PlotPoint>],
    x: (f64, f64),
}

/// What a run's group lists held before hidden sensor types were taken out of them for the Graphs and Table pages: a
/// page tests these, not the filtered lists, for "this run has nothing relevant" and "nothing to graph".
#[derive(Clone, Copy)]
struct Had {
    /// The relevant list was not empty.
    relevant: bool,
    /// The relevant list had a group plotted on the Graphs page.
    relevant_graphs: bool,
    /// The other list was not empty.
    other: bool,
    /// The other list had a group plotted on the Graphs page.
    other_graphs: bool,
}

/// The line shown where a non-empty list of sensors is hidden completely.
const ALL_HIDDEN: &str = "All sensor types are hidden. Use Sensors, Show all.";

/// Scratch slot of the first aggregate line of aggregate `a`; slot 0 is throughput, 1..=n are the series.
fn agg_slot(live: &LiveRun, a: usize) -> usize {
    1 + live.series.len() + 3 * a
}

fn agg_index(live: &LiveRun, g: &ChartGroup) -> Option<usize> {
    live.aggs.iter().position(|a| a.group_id == g.id)
}

/// Measured series only: a limit above the sensor's peak is clipped by the plot bounds.
fn group_run_max(live: &LiveRun, g: &ChartGroup) -> f64 {
    g.measured.iter().filter_map(|&i| live.series[i].stats.max()).fold(0.0, f64::max)
}

fn group_lasts(live: &LiveRun, g: &ChartGroup) -> Vec<f64> {
    g.measured.iter().filter_map(|&i| live.series[i].stats.last()).collect()
}

fn mean(xs: &[f64]) -> Option<f64> {
    (!xs.is_empty()).then(|| xs.iter().sum::<f64>() / xs.len() as f64)
}

fn max_of(xs: &[f64]) -> Option<f64> {
    xs.iter().copied().reduce(f64::max)
}

/// The value shown at the right of a graph card header.
fn card_value(live: &LiveRun, g: &ChartGroup) -> String {
    let lasts = group_lasts(live, g);
    let f = |v: Option<f64>| v.map_or_else(|| "\u{2014}".to_string(), |v| fmt_value(v, &g.unit));
    if agg_index(live, g).is_some() {
        format!("avg {} \u{b7} max {}", f(mean(&lasts)), f(max_of(&lasts)))
    } else if g.measured.len() > 1 {
        format!("max {}", f(max_of(&lasts)))
    } else {
        f(lasts.first().copied())
    }
}

/// A framed block spanning the full width of `ui`.
pub(crate) fn card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        add(ui);
    });
}

fn card_header(ui: &mut egui::Ui, title: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.strong(title);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value).size(16.0));
        });
    });
}

fn throughput_card(ui: &mut egui::Ui, v: &View<'_>) {
    let live = v.live;
    card(ui, |ui| {
        let waiting = live.current_ops_per_sec().is_none()
            && matches!(live.status, LiveStatus::Running)
            && v.scratch[0].is_empty();
        ui.horizontal(|ui| {
            ui.strong("Throughput");
            if waiting {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new("Waiting for data\u{2026}").size(16.0));
                });
            }
        });
        // A workload whose throughput is not among its headline figures keeps the number here.
        if !analysis::bench::is_benchmark(&live.workload_id) && !crate::figures::throughput_in_set(&live.workload_id) {
            let dash = "\u{2014}".to_string();
            let line = match &live.status {
                LiveStatus::Running => format!(
                    "Throughput (now): {}",
                    live.current_ops_per_sec().map_or_else(|| dash.clone(), |r| live.rate_text(r))
                ),
                LiveStatus::Finished(s) => {
                    format!("Throughput (mean): {}", mean_throughput_text(live, s).unwrap_or(dash))
                }
            };
            ui.label(line);
        }
        let y = y_bounds(None, "", live.throughput_stats.max().unwrap_or(0.0));
        let lines = [PlotLine {
            name: Cow::Borrowed("throughput"),
            pts: &v.scratch[0],
            color: theme::series(0),
            dashed: false,
        }];
        draw_plot(ui, "throughput", v.x, y, ValFmt::Rate(&live.ops_unit), &lines);
    });
}

/// The (limit index, sensor) pairs of the limits of `g` that are not themselves measured series.
fn extra_limits(g: &ChartGroup) -> Vec<(usize, Option<usize>)> {
    g.limits.iter().copied().zip(g.limit_sensor.iter().copied()).filter(|(i, _)| !g.measured.contains(i)).collect()
}

/// The lines a graph card draws for `g`.
fn group_lines<'a>(live: &'a LiveRun, g: &ChartGroup, scratch: &'a [Vec<PlotPoint>]) -> Vec<PlotLine<'a>> {
    let extra = extra_limits(g);
    if let Some(a) = agg_index(live, g) {
        let s = agg_slot(live, a);
        let mut lines: Vec<PlotLine<'_>> = ["highest", "average", "lowest"]
            .iter()
            .enumerate()
            .map(|(k, name)| PlotLine {
                name: Cow::Borrowed(*name),
                pts: &scratch[s + k],
                color: theme::series(k),
                dashed: false,
            })
            .collect();
        lines.extend(extra.iter().map(|&(i, _)| PlotLine {
            name: Cow::Borrowed("limit"),
            pts: &scratch[i + 1],
            color: theme::limit(),
            dashed: true,
        }));
        return lines;
    }
    let mut lines: Vec<PlotLine<'_>> = g
        .measured
        .iter()
        .enumerate()
        .map(|(k, &i)| PlotLine {
            name: Cow::Owned(plain_name(&live.series[i].desc.name)),
            pts: &scratch[i + 1],
            color: theme::series(k),
            dashed: false,
        })
        .collect();
    let single = extra.len() == 1;
    for (i, sensor) in extra {
        let color = sensor
            .and_then(|m| g.measured.iter().position(|&x| x == m))
            .map_or_else(theme::limit, theme::series);
        let name = if single { Cow::Owned(plain_name(&live.series[i].desc.name)) } else { Cow::Borrowed("limit") };
        lines.push(PlotLine { name, pts: &scratch[i + 1], color, dashed: true });
    }
    lines
}

fn group_card(ui: &mut egui::Ui, v: &View<'_>, g: &ChartGroup) {
    let live = v.live;
    card(ui, |ui| {
        card_header(ui, &g.title, &card_value(live, g));
        let y = y_bounds(Some(g.kind), &g.unit, group_run_max(live, g));
        let lines = group_lines(live, g, v.scratch);
        draw_plot(ui, &g.id, v.x, y, ValFmt::Value(&g.unit), &lines);
    });
}

/// Value size of the four big tiles on the first row of the header.
pub(crate) const HERO_SIZE: f32 = 26.0;
/// Value size of the other header tiles.
pub(crate) const TILE_SIZE: f32 = 18.0;

/// A header tile: a small caption above a value of `size` points (and an optional note). It is one label, so the
/// wrapped row moves the whole tile to the next line instead of squeezing it.
pub(crate) fn tile(
    ui: &mut egui::Ui,
    caption: &str,
    value: &str,
    color: Option<egui::Color32>,
    note: Option<&str>,
    size: f32,
) -> egui::Response {
    use egui::text::{LayoutJob, TextFormat};
    let small = TextFormat::simple(egui::TextStyle::Small.resolve(ui.style()), ui.visuals().weak_text_color());
    let big = TextFormat::simple(
        egui::FontId::proportional(size),
        color.unwrap_or_else(|| ui.visuals().strong_text_color()),
    );
    let mut job = LayoutJob::default();
    job.append(caption, 0.0, small.clone());
    job.append("\n", 0.0, small.clone());
    job.append(value, 0.0, big);
    if let Some(n) = note {
        job.append(&format!("  {n}"), 0.0, small);
    }
    ui.add(egui::Label::new(job).wrap_mode(egui::TextWrapMode::Extend))
}

/// Draws one figure as a tile; a missing value prints `figures::NOT_AVAILABLE` in the weak text colour (a throughput
/// or FPS without a rate yet prints a dash: it is not a sensor).
pub(crate) fn figure_tile(ui: &mut egui::Ui, f: &crate::figures::Figure, size: f32) -> egui::Response {
    use crate::figures::{FigureKind, NOT_AVAILABLE};
    match &f.value {
        Some(v) => tile(ui, &f.caption, v, None, None, size),
        None => {
            let text = match f.kind {
                FigureKind::Throughput | FigureKind::Fps => "\u{2014}",
                _ => NOT_AVAILABLE,
            };
            let weak = ui.visuals().weak_text_color();
            tile(ui, &f.caption, text, Some(weak), None, size)
        }
    }
}

/// A finished run with no errors whose hardware-error detection ran and found nothing (the pass colour). A benchmark
/// whose every headline is "not supported" is never a pass: it measured nothing.
fn passed(live: &LiveRun) -> bool {
    matches!(&live.status, LiveStatus::Finished(s) if crate::live::clean_pass(s))
        && !store::score::all_not_supported(&live.headlines())
}

/// Run status in words and the colour to show it in, if any.
fn status_text(ui: &egui::Ui, live: &LiveRun) -> (&'static str, Option<egui::Color32>) {
    match &live.status {
        LiveStatus::Running if live.spec.is_none() => ("Starting\u{2026}", None),
        LiveStatus::Running => ("Running", None),
        LiveStatus::Finished(s) => {
            let color = match s.status {
                RunStatus::Completed => passed(live).then(|| theme::pass(ui)),
                RunStatus::CompletedWithErrors | RunStatus::Failed => Some(theme::error(ui)),
                RunStatus::Cancelled | RunStatus::Aborted => Some(theme::warn(ui)),
            };
            (status_word(s.status), color)
        }
    }
}

/// What the hardware-error tile shows.
struct HwTile {
    value: String,
    note: Option<String>,
    hover: Option<String>,
    /// No error source ran, so "0" would read as a pass.
    unchecked: bool,
}

/// Errors to show: the summary's once the run is finished, else the live counter.
fn errors_count(live: &LiveRun) -> u64 {
    match &live.status {
        LiveStatus::Finished(s) => s.errors,
        LiveStatus::Running => live.errors,
    }
}

/// Hardware errors to show: the summary's once the run is finished, else the live counter.
fn hw_count(live: &LiveRun) -> u64 {
    match &live.status {
        LiveStatus::Finished(s) => s.hw_errors,
        LiveStatus::Running => live.hw_errors,
    }
}

fn hw_tile(live: &LiveRun) -> HwTile {
    let checked = match &live.status {
        LiveStatus::Finished(s) => !s.hw_sources.is_empty(),
        LiveStatus::Running => live
            .notes
            .iter()
            .find(|n| n.starts_with("hw-errors: whea "))
            .is_some_and(|n| n != "hw-errors: whea off, mca off"),
    };
    let hw_errors = hw_count(live);
    let uncounted = live.hw_detections.saturating_sub(hw_errors);
    let unchecked = !checked && hw_errors == 0 && live.hw_detections == 0;
    let mut parts = Vec::new();
    if let LiveStatus::Finished(s) = &live.status
        && s.hw_memory_errors > 0
    {
        parts.push(format!("{} memory", s.hw_memory_errors));
    }
    if uncounted > 0 {
        parts.push(format!("+{uncounted} not counted"));
    }
    let hover = (uncounted > 0).then(|| format!("{uncounted} logged before the run or not counted"));
    HwTile {
        value: if unchecked { "not checked".to_string() } else { hw_errors.to_string() },
        note: (!parts.is_empty()).then(|| parts.join(" \u{b7} ")),
        hover,
        unchecked,
    }
}

/// The "Saved" tile value and whether it is an error: "no", "saving…" (only while running), "run #12" or "failed".
fn saved_value(store: &StoreStatus, finished: bool) -> (String, bool) {
    match store {
        StoreStatus::Off => ("no".to_string(), false),
        // A run that ended while the store was still pending was not saved.
        StoreStatus::Pending if finished => ("no".to_string(), false),
        StoreStatus::Pending => ("saving\u{2026}".to_string(), false),
        StoreStatus::Stored(id) => (format!("run #{id}"), false),
        StoreStatus::Failed { .. } => ("failed".to_string(), true),
    }
}

/// Fraction and text inside the progress bar, e.g. "0:42 of ~1:00" or "0:42 of ~3:00 \u{b7} repeat 2 of 3"; None for
/// runs without a planned length.
fn progress_text(live: &LiveRun) -> Option<(f32, String)> {
    let planned = live.planned_secs()?;
    let t = live.progress_elapsed().unwrap_or(0.0);
    // A benchmark's nominal length leaves out its preparation, so the clock stops at the plan instead of passing it.
    let shown = if live.spec.as_ref().is_some_and(|s| analysis::bench::is_benchmark(&s.workload_id)) {
        t.clamp(0.0, planned)
    } else {
        t
    };
    let mut text = format!("{} of ~{}", fmt_clock(shown), fmt_clock(planned));
    if let (Some(spec), Some(r)) = (&live.spec, live.current_repeat)
        && spec.repeats > 1
    {
        // The engine counts repeats from 0; the bar shows an ordinal.
        text.push_str(&format!(" \u{b7} repeat {} of {}", r + 1, spec.repeats));
    }
    Some(((t / planned).clamp(0.0, 1.0) as f32, text))
}

/// Score text, the note beside it (the reason it is missing, or the caveats of a scored run; short) and the hover
/// text.
pub(crate) fn score_parts(score: &RunScore) -> (String, Option<String>, String) {
    match score {
        RunScore::Scored { score: value, ci95_half, .. } => {
            let mut t = fmt_score(*value);
            if let Some(ci) = ci95_half {
                t.push_str(&format!(" \u{b1} {}", fmt_score(*ci)));
            }
            let explain = format!("Reference system: {}", analysis::score::REFERENCE_SYSTEM);
            match score.note_detail() {
                Some(detail) => (t, score.note(), format!("{detail}\n\n{explain}")),
                None => (t, None, explain),
            }
        }
        RunScore::NotScored(n) => ("\u{2014}".to_string(), Some(n.short()), n.detail()),
    }
}

/// The score as a line of text of the given size, with the explanation on hover.
pub(crate) fn score_line(ui: &mut egui::Ui, score: &RunScore, size: f32) {
    let (mut text, reason, hover) = score_parts(score);
    let caveat = matches!(score, RunScore::Scored { .. }) && reason.is_some();
    if caveat {
        text.push_str(" *");
    }
    let reason = reason.map(|r| if caveat { format!("* {r}") } else { r });
    ui.horizontal(|ui| {
        ui.label(RichText::new(text).size(size).strong()).on_hover_text(hover.as_str());
        if let Some(r) = reason {
            ui.weak(r).on_hover_text(hover.as_str());
        }
    });
}

/// The mean throughput of a finished run's repeats with its 95% interval (and the frame rate where there is one);
/// None when no repeat has a usable rate.
fn mean_throughput_text(live: &LiveRun, s: &engine::RunSummary) -> Option<String> {
    let rates: Vec<f64> = s.repeats.iter().map(|r| r.ops_per_sec).collect();
    let (mean, t) = crate::figures::mean_rate(&rates, &live.ops_unit)?;
    Some(analysis::fps::with_fps(t, live.fps(mean)))
}

fn header(ui: &mut egui::Ui, live: &LiveRun, score: Option<&RunScore>) {
    let running = matches!(live.status, LiveStatus::Running);
    let progress = if running { progress_text(live) } else { None };
    let hw = hw_tile(live);
    // A benchmark shows its headline scores, its overall score and its parts; its summed throughput adds different
    // units and is shown nowhere.
    let bench = analysis::bench::is_benchmark(&live.workload_id);
    let result = match &live.status {
        LiveStatus::Finished(_) if bench => {
            let overall = score.cloned().unwrap_or(RunScore::NotScored(store::score::NotScored::Incomplete));
            let parts = live.part_scores().unwrap_or_default();
            Some(crate::bench_view::result_texts(&live.headlines(), &overall, &parts))
        }
        _ => None,
    };
    // The headline figures of a workload (none for a benchmark: its tiles are scores). A finished run that is not
    // scored and has a rate has no Score tile (as before, when the mean throughput took its place); its explanation
    // is the hover of the first figure. Without a usable rate the Score tile stays and carries the reason itself.
    let figures = if bench || live.workload_id.is_empty() { Vec::new() } else { crate::figures::live_figures(live) };
    let not_scored_hover = match (&live.status, score) {
        (LiveStatus::Finished(s), Some(sc @ RunScore::NotScored(_)))
            if !bench && mean_throughput_text(live, s).is_some() =>
        {
            Some(score_parts(sc).2)
        }
        _ => None,
    };
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        let (error, warn) = (theme::error(ui), theme::warn(ui));
        let pass = passed(live).then(|| theme::pass(ui));
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(22.0, 6.0);
            let (status, color) = status_text(ui, live);
            let phase = if running { live.phase } else { None };
            tile(ui, "Status", status, color, phase, HERO_SIZE);
            match (&live.status, score) {
                _ if bench => {
                    if let Some(texts) = &result {
                        crate::bench_view::result_tiles(ui, texts);
                    }
                }
                (LiveStatus::Finished(_), Some(RunScore::NotScored(_))) if not_scored_hover.is_some() => {}
                (LiveStatus::Finished(_), Some(sc)) => {
                    let (mut text, reason, hover) = score_parts(sc);
                    let caveat = matches!(sc, RunScore::Scored { .. }) && reason.is_some();
                    if caveat {
                        text.push_str(" *");
                    }
                    let note = reason.map(|r| if caveat { format!("* {r}") } else { r });
                    let resp = tile(ui, "Score", &text, None, note.as_deref(), HERO_SIZE);
                    // A missing score is already explained by the tile's note.
                    if matches!(sc, RunScore::Scored { .. }) {
                        resp.on_hover_text(hover);
                    }
                }
                (LiveStatus::Finished(_), None) => {
                    tile(ui, "Score", "\u{2014}", None, None, HERO_SIZE);
                }
                (LiveStatus::Running, _) => {}
            }
            for (i, f) in figures.iter().enumerate() {
                let resp = figure_tile(ui, f, HERO_SIZE);
                if let (0, Some(h)) = (i, &not_scored_hover) {
                    resp.on_hover_text(h.as_str());
                }
            }
            let errors = errors_count(live);
            let errors_color = if errors > 0 { Some(error) } else { pass };
            tile(ui, "Errors", &errors.to_string(), errors_color, None, HERO_SIZE);
            let hw_color = if hw_count(live) > 0 {
                Some(error)
            } else if hw.unchecked {
                Some(warn)
            } else {
                pass
            };
            let resp = tile(ui, "Hardware errors", &hw.value, hw_color, hw.note.as_deref(), HERO_SIZE);
            if let Some(h) = hw.hover {
                resp.on_hover_text(h);
            }
        });
        if let Some(texts) = &result {
            crate::bench_view::parts_grid(ui, texts);
        }
        if let LiveStatus::Finished(s) = &live.status {
            if let Some(f) = &s.failure {
                ui.colored_label(error, crate::live::failure_label(f));
            }
            if let Some(a) = &s.abort {
                ui.colored_label(warn, format!("Aborted: {}", a.detail));
            }
            if s.abandoned_workers > 0 {
                ui.colored_label(warn, abandoned_warning(s.abandoned_workers));
            }
            if let StoreStatus::Failed { id, error: e } = &live.store {
                let mut t = format!("Not saved: {e}");
                if let Some(id) = id {
                    t.push_str(&format!(" (run #{id} partly saved)"));
                }
                ui.colored_label(error, t);
            }
        }
        if let Some((frac, text)) = &progress {
            ui.add(egui::ProgressBar::new(*frac).text(text.as_str()).desired_width(ui.available_width()));
        }
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(22.0, 6.0);
            if !live.workload_name.is_empty() {
                tile(ui, "Workload", &live.workload_name, None, None, TILE_SIZE);
            }
            match &live.status {
                LiveStatus::Running if progress.is_none() => {
                    tile(ui, "Elapsed", &fmt_clock(live.latest_t().unwrap_or(0.0)), None, None, TILE_SIZE);
                }
                LiveStatus::Running => {}
                LiveStatus::Finished(s) => {
                    tile(ui, "Duration", &fmt_clock(s.wall_ns as f64 / 1e9), None, None, TILE_SIZE);
                }
            }
            let (saved, failed) = saved_value(&live.store, !running);
            tile(ui, "Saved", &saved, failed.then_some(error), None, TILE_SIZE);
        });
    });
}

/// The per-repeat table and the drift warning (when there is one) of a finished run with more than one repeat.
fn repeats_card(ui: &mut egui::Ui, live: &LiveRun, s: &engine::RunSummary, score: Option<&RunScore>) {
    let scores: &[f64] = match score {
        Some(RunScore::Scored { repeat_scores, .. }) => repeat_scores,
        _ => &[],
    };
    // A benchmark has no per-repeat table, live or in History (history.rs) or in its report: its summed rate adds
    // different units, and the per-repeat overall scores misled.
    if analysis::bench::is_benchmark(&live.workload_id) {
        return;
    }
    card(ui, |ui| {
        // `repeat_scores` skips repeats without a usable rate; walk it in step with the repeats.
        let mut next = 0;
        egui::Grid::new("repeats-grid").striped(true).num_columns(3).show(ui, |ui| {
            ui.strong("Repeat");
            ui.strong("Throughput");
            ui.strong("Score");
            ui.end_row();
            for r in &s.repeats {
                ui.label((r.repeat + 1).to_string());
                ui.label(live.rate_text(r.ops_per_sec));
                if r.ops_per_sec.is_finite() && r.ops_per_sec > 0.0 {
                    ui.label(scores.get(next).map_or_else(|| "\u{2014}".to_string(), |v| fmt_score(*v)));
                    next += 1;
                } else {
                    ui.label("\u{2014}");
                }
                ui.end_row();
            }
        });
        let d = store::drift::run_drift(&live.workload_id, s, None, &analysis::drift::DriftParams::default());
        if let Some(w) = store::drift::drift_warning(&d) {
            ui.colored_label(theme::warn(ui), w);
        }
    });
}

/// Whether the Overview sensor summary has a row for sensors of this kind: clock, temperature, power and usage. The
/// Overview also shows the GPU core voltage (see `glance_group`); CPU voltages are not in this list.
fn glance_kind(k: ChannelKind) -> bool {
    matches!(
        k,
        ChannelKind::ClockMhz
            | ChannelKind::EffectiveClockMhz
            | ChannelKind::TemperatureC
            | ChannelKind::PowerW
            | ChannelKind::Percent
    )
}

/// Percent sensor roles that are not load: fan speed and VRAM filled. They stay on Graphs and Table.
const GLANCE_EXCLUDED_ROLES: [&str; 2] = ["fan", "vram_used"];

/// Providers whose voltage has an Overview row: the GPU core voltage (NVIDIA, through NVAPI). CPU voltages are
/// requested VIDs and stay on the Graphs and Table pages.
const GLANCE_VOLTAGE_PROVIDERS: [&str; 1] = ["nvml"];

/// Whether the Overview sensor summary has a row for this group. The Overview shows clock, temperature, power and load
/// ("usage") rows and the GPU core voltage; CPU voltages, fan speed and VRAM filled stay on the Graphs and Table pages.
fn glance_group(g: &ChartGroup) -> bool {
    g.graph
        && ((glance_kind(g.kind)
            && !(g.kind == ChannelKind::Percent && GLANCE_EXCLUDED_ROLES.contains(&g.role.as_str())))
            || (g.kind == ChannelKind::VoltageV && GLANCE_VOLTAGE_PROVIDERS.contains(&g.provider.as_str())))
}

fn glance_section(ui: &mut egui::Ui, live: &LiveRun, groups: &[ChartGroup], notes: [Option<&Notice>; 2]) {
    let graphs: Vec<&ChartGroup> = groups.iter().filter(|g| glance_group(g)).collect();
    if graphs.is_empty() && notes.iter().all(Option::is_none) {
        return;
    }
    card(ui, |ui| {
        for n in notes.into_iter().flatten() {
            notice(ui, n);
        }
        if graphs.is_empty() {
            return;
        }
        egui::Grid::new("glance-grid").striped(true).num_columns(3).show(ui, |ui| {
            ui.strong("Sensor");
            ui.strong("Now");
            ui.strong("Peak");
            ui.end_row();
            // More than one part: one heading row before the first row of each block, in the same grid so the Now and
            // Peak columns stay aligned across blocks.
            let runs = part_runs(graphs.iter().map(|g| part_of(&g.provider)));
            for (k, g) in graphs.into_iter().enumerate() {
                if runs.len() > 1
                    && let Some((part, _)) = runs.iter().find(|(_, r)| r.start == k)
                {
                    ui.strong(part_label(*part));
                    ui.end_row();
                }
                let lasts = group_lasts(live, g);
                let measured = &g.measured;
                let now = match (measured.len(), mean(&lasts)) {
                    (_, None) => "\u{2014}".to_string(),
                    (1, Some(m)) => fmt_value(m, &g.unit),
                    (_, Some(m)) => format!("avg {}", fmt_value(m, &g.unit)),
                };
                let peak = measured.iter().filter_map(|&i| live.series[i].stats.max()).reduce(f64::max);
                ui.label(g.title.as_str());
                ui.label(now);
                ui.label(peak.map_or_else(|| "\u{2014}".to_string(), |p| fmt_value(p, &g.unit)));
                ui.end_row();
            }
        });
    });
}

fn overview(ui: &mut egui::Ui, v: &View<'_>, score: Option<&RunScore>) {
    if let LiveStatus::Finished(s) = &v.live.status
        && s.repeats.len() > 1
    {
        repeats_card(ui, v.live, s, score);
    }
    // A benchmark's summed rate adds different units: no throughput graph for it.
    if !analysis::bench::is_benchmark(&v.live.workload_id) {
        throughput_card(ui, v);
    }
    glance_section(ui, v.live, v.groups, [v.missing, v.no_sensors]);
}

fn graph_columns(ui: &mut egui::Ui, v: &View<'_>, n: usize, graphs: &[&ChartGroup]) {
    ui.columns(n, |cols| {
        for (k, g) in graphs.iter().enumerate() {
            group_card(&mut cols[k % n], v, g);
        }
    });
}

/// `graph_columns` for a list sorted by part: one headed block per part when the list holds more than one part, else
/// the plain columns.
fn graph_blocks(ui: &mut egui::Ui, v: &View<'_>, n: usize, list: &[&ChartGroup]) {
    let runs = part_runs(list.iter().map(|g| part_of(&g.provider)));
    if runs.len() > 1 {
        for (part, range) in runs {
            part_heading(ui, part);
            graph_columns(ui, v, n, &list[range]);
        }
    } else {
        graph_columns(ui, v, n, list);
    }
}

fn graphs(ui: &mut egui::Ui, v: &View<'_>, n: usize) {
    if v.live.series.is_empty() {
        if let Some(n) = v.no_sensors {
            notice(ui, n);
        }
        return;
    }
    if let Some(m) = v.missing {
        notice(ui, m);
    }
    // `v.groups` and `v.other` hold the visible groups; "nothing relevant" is decided on what the run had.
    let graphs: Vec<&ChartGroup> = v.groups.iter().filter(|g| g.graph).collect();
    let other: Vec<&ChartGroup> = v.other.iter().filter(|g| g.graph).collect();
    if !v.had.relevant {
        // Nothing relevant: show what exists rather than a collapsed section under an empty page.
        if other.is_empty() {
            ui.weak(if v.had.other_graphs { ALL_HIDDEN } else { "Nothing to graph" });
        } else {
            graph_blocks(ui, v, n, &other);
        }
        return;
    }
    if graphs.is_empty() {
        ui.weak(if v.had.relevant_graphs { ALL_HIDDEN } else { "Nothing to graph" });
    } else {
        graph_blocks(ui, v, n, &graphs);
    }
    if !other.is_empty() {
        egui::CollapsingHeader::new(format!("Other sensors ({})", sensor_count(&other)))
            .id_salt("monitor-other-graphs")
            .default_open(false)
            .show(ui, |ui| graph_blocks(ui, v, n, &other));
    }
}

/// Number of sensors (series) in `groups`.
fn sensor_count(groups: &[&ChartGroup]) -> usize {
    groups.iter().map(|g| g.series.len()).sum()
}

/// One table row.
fn stat_row(ui: &mut egui::Ui, name: &str, st: &LiveStats, f: impl Fn(f64) -> String) {
    let cell = |v: Option<f64>| v.map_or_else(|| "\u{2014}".to_string(), &f);
    ui.label(name);
    ui.label(cell(st.last()));
    ui.label(cell(st.min()));
    ui.label(cell(st.avg()));
    ui.label(cell(st.max()));
    ui.end_row();
}

fn stat_header(ui: &mut egui::Ui) {
    for h in ["Sensor", "Now", "Min", "Avg", "Max"] {
        ui.strong(h);
    }
    ui.end_row();
}

fn table(
    ui: &mut egui::Ui,
    live: &LiveRun,
    groups: &[ChartGroup],
    other: &[ChartGroup],
    had: Had,
    notes: [Option<&Notice>; 2],
) {
    // `groups` and `other` hold the visible groups; "nothing relevant" is decided on what the run had.
    // A benchmark's summed rate adds different units: its only workload row would be that rate, so there is no section.
    if !analysis::bench::is_benchmark(&live.workload_id) {
        egui::CollapsingHeader::new("Workload").id_salt("table-workload").default_open(true).show(ui, |ui| {
            egui::Grid::new("table-workload-grid").striped(true).num_columns(5).show(ui, |ui| {
                stat_header(ui);
                stat_row(ui, "Throughput", &live.throughput_stats, |v| fmt_rate(v, &live.ops_unit));
                if live.fps(1.0).is_some() {
                    stat_row(ui, "FPS (wall clock)", &live.throughput_stats, |v| {
                        live.fps(v).map_or_else(|| "\u{2014}".to_string(), analysis::fps::fmt_fps_number)
                    });
                }
            });
        });
    }
    for n in notes.into_iter().flatten() {
        notice(ui, n);
    }
    if !had.relevant {
        if other.is_empty() && had.other {
            ui.weak(ALL_HIDDEN);
        } else {
            table_blocks(ui, live, other);
        }
        return;
    }
    if groups.is_empty() {
        ui.weak(ALL_HIDDEN);
    } else {
        table_blocks(ui, live, groups);
    }
    if !other.is_empty() {
        let refs: Vec<&ChartGroup> = other.iter().collect();
        egui::CollapsingHeader::new(format!("Other sensors ({})", sensor_count(&refs)))
            .id_salt("monitor-other-table")
            .default_open(false)
            .show(ui, |ui| table_blocks(ui, live, other));
    }
}

/// `table_buckets` for a list sorted by part: one headed block per part when the list holds more than one part, else
/// the plain sections. A bucket has one provider, so it never spans two blocks.
fn table_blocks(ui: &mut egui::Ui, live: &LiveRun, groups: &[ChartGroup]) {
    let runs = part_runs(groups.iter().map(|g| part_of(&g.provider)));
    if runs.len() > 1 {
        for (part, range) in runs {
            part_heading(ui, part);
            table_buckets(ui, live, &groups[range]);
        }
    } else {
        table_buckets(ui, live, groups);
    }
}

/// One collapsible section per (kind, provider, unit) bucket of `groups`.
fn table_buckets(ui: &mut egui::Ui, live: &LiveRun, groups: &[ChartGroup]) {
    for (n, g) in groups.iter().enumerate() {
        if groups[..n].iter().any(|o| o.bucket == g.bucket) {
            continue;
        }
        let mut rows: Vec<usize> =
            groups[n..].iter().filter(|o| o.bucket == g.bucket).flat_map(|o| o.series.iter().copied()).collect();
        rows.sort_unstable();
        let header = egui::CollapsingHeader::new(g.bucket_title.as_str()).id_salt(g.bucket.as_str());
        header.default_open(true).show(ui, |ui| {
            egui::Grid::new(("table-grid", g.bucket.as_str())).striped(true).num_columns(5).show(ui, |ui| {
                stat_header(ui);
                for &i in &rows {
                    let s = &live.series[i];
                    let plain = plain_name(&s.desc.name);
                    stat_row(ui, &plain, &s.stats, |v| fmt_value(v, &s.desc.unit));
                }
            });
        });
    }
}

fn log(ui: &mut egui::Ui, live: &LiveRun) {
    for line in &live.log {
        ui.monospace(line);
    }
}

/// Decimates what `page` draws into the scratch slots: 0 = throughput, 1..=n = series, then 3 per aggregate.
fn fill_scratch(
    scratch: &mut Vec<Vec<PlotPoint>>,
    live: &LiveRun,
    groups: &[ChartGroup],
    other: &[ChartGroup],
    page: MonitorPage,
    x: (f64, f64),
    columns: usize,
) {
    let slots = 1 + live.series.len() + 3 * live.aggs.len();
    if scratch.len() < slots {
        scratch.resize_with(slots, Vec::new);
    }
    for v in scratch.iter_mut() {
        v.clear();
    }
    match page {
        MonitorPage::Overview => {
            // No throughput graph for a benchmark, so nothing is decimated for it.
            if !analysis::bench::is_benchmark(&live.workload_id) {
                live.throughput.decimate(x.0, x.1, columns, |t, v| scratch[0].push(PlotPoint::new(t, v)));
            }
        }
        MonitorPage::Graphs => {
            for g in groups.iter().chain(other).filter(|g| g.graph) {
                if let Some(a) = agg_index(live, g) {
                    let s = agg_slot(live, a);
                    let agg = &live.aggs[a];
                    for (k, ring) in [&agg.max, &agg.avg, &agg.min].into_iter().enumerate() {
                        ring.decimate(x.0, x.1, columns, |t, v| scratch[s + k].push(PlotPoint::new(t, v)));
                    }
                    // Limit lines are drawn per series even though the group is aggregated (limits that are not
                    // themselves measured series; a limit-only group aggregates its limits).
                    for (i, _) in extra_limits(g) {
                        let ring = &live.series[i].ring;
                        ring.decimate(x.0, x.1, columns, |t, v| scratch[i + 1].push(PlotPoint::new(t, v)));
                    }
                } else {
                    for &i in &g.series {
                        let ring = &live.series[i].ring;
                        ring.decimate(x.0, x.1, columns, |t, v| scratch[i + 1].push(PlotPoint::new(t, v)));
                    }
                }
            }
        }
        MonitorPage::Table | MonitorPage::Log => {}
    }
}

/// The sensor types of a run for the Sensors menu: (part, key, title) of each distinct `sensor_key` over the relevant
/// and the other groups (each part-sorted, then stable-sorted by part overall), titled like the first group that has
/// the key.
fn sensor_entries(groups: &[ChartGroup], other: &[ChartGroup]) -> Vec<(Part, String, String)> {
    let mut all: Vec<&ChartGroup> = groups.iter().chain(other).collect();
    all.sort_by_key(|g| part_of(&g.provider));
    let mut entries: Vec<(Part, String, String)> = Vec::new();
    for g in all {
        let key = sensor_key(g);
        if !entries.iter().any(|e| e.1 == key) {
            entries.push((part_of(&g.provider), key, g.title.clone()));
        }
    }
    entries
}

/// Body of the Sensors menu: "Show all" and "Hide all", then one checkbox per sensor type (ticked = drawn), with a
/// part label before each part's entries when the entries span more than one part.
fn sensor_menu_body(ui: &mut egui::Ui, entries: &[(Part, String, String)], hidden: &mut HiddenSensors) {
    ui.horizontal(|ui| {
        if ui.add_enabled(!hidden.is_empty(), egui::Button::new("Show all")).clicked() {
            hidden.show_all();
        }
        let some_visible = entries.iter().any(|(_, key, _)| !hidden.has(key));
        if ui.add_enabled(some_visible, egui::Button::new("Hide all")).clicked() {
            for (_, key, _) in entries {
                hidden.set_hidden(key, true);
            }
        }
    });
    let several_parts = entries.iter().any(|e| e.0 != entries[0].0);
    egui::ScrollArea::vertical().max_height(420.0).show(ui, |ui| {
        let mut last = None;
        for (part, key, title) in entries {
            if several_parts && last != Some(*part) {
                ui.label(RichText::new(part_label(*part)).strong());
            }
            last = Some(*part);
            let mut visible = !hidden.has(key);
            if ui.checkbox(&mut visible, title.as_str()).changed() {
                hidden.set_hidden(key, !visible);
            }
        }
    });
}

/// Draws the monitor for `live`: header, page tabs and the selected page. `hidden` sensor types are left out of the
/// Graphs and Table pages (the Sensors menu changes it); nothing else reads it.
pub(crate) fn ui(
    ui: &mut egui::Ui,
    live: &LiveRun,
    page: &mut MonitorPage,
    window: &mut WindowChoice,
    hidden: &mut HiddenSensors,
    scratch: &mut Vec<Vec<PlotPoint>>,
) {
    let score = live.score();
    header(ui, live, score.as_ref());
    ui.add_space(4.0);
    let descs: Vec<&ChannelDesc> = live.series.iter().map(|s| &s.desc).collect();
    let relevant = relevant_providers(live.workload_class, &live.workload_id);
    // Aggregates are looked up by group id, so splitting the groups leaves them untouched.
    let (mut groups, mut other) = split_relevant(chart_groups(&descs), &descs, relevant);
    // One block per hardware part (CPU, then GPU) on every sensor view; one part keeps today's order (stable sort).
    sort_by_part(&mut groups);
    sort_by_part(&mut other);
    let missing = missing_notice(relevant, !groups.is_empty(), !descs.is_empty(), &live.notes);
    let no_sensors = no_sensors_notice(live.spec.is_some(), !descs.is_empty(), relevant, &live.notes);
    let had = Had {
        relevant: !groups.is_empty(),
        relevant_graphs: groups.iter().any(|g| g.graph),
        other: !other.is_empty(),
        other_graphs: other.iter().any(|g| g.graph),
    };
    let entries = sensor_entries(&groups, &other);
    ui.horizontal(|ui| {
        ui.selectable_value(page, MonitorPage::Overview, "Overview");
        ui.selectable_value(page, MonitorPage::Graphs, "Graphs");
        ui.selectable_value(page, MonitorPage::Table, "Table");
        ui.selectable_value(page, MonitorPage::Log, "Log");
        if matches!(*page, MonitorPage::Graphs | MonitorPage::Table) && !entries.is_empty() {
            ui.separator();
            let n = entries.iter().filter(|e| hidden.has(&e.1)).count();
            let text = if n == 0 { "Sensors".to_string() } else { format!("Sensors ({n} hidden)") };
            // Stays open while boxes are ticked; a click outside closes it.
            let config = egui::containers::menu::MenuConfig::new()
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside);
            egui::containers::menu::MenuButton::new(text)
                .config(config)
                .ui(ui, |ui| sensor_menu_body(ui, &entries, hidden));
        }
        if matches!(page, MonitorPage::Overview | MonitorPage::Graphs) {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.selectable_value(window, WindowChoice::All, "All");
                ui.selectable_value(window, WindowChoice::Min15, "15 min");
                ui.selectable_value(window, WindowChoice::Min5, "5 min");
                ui.selectable_value(window, WindowChoice::Min1, "1 min");
                ui.label("Time span");
            });
        }
    });
    ui.separator();

    // The Overview keeps every sensor; the Graphs and Table pages draw (and decimate) only the visible ones.
    if matches!(*page, MonitorPage::Graphs | MonitorPage::Table) {
        groups.retain(|g| !hidden.is_hidden(g));
        other.retain(|g| !hidden.is_hidden(g));
    }
    let salt = match *page {
        MonitorPage::Overview => "monitor-overview",
        MonitorPage::Graphs => "monitor-graphs",
        MonitorPage::Table => "monitor-table",
        MonitorPage::Log => "monitor-log",
    };
    let page = *page;
    egui::ScrollArea::vertical()
        .id_salt(salt)
        .auto_shrink([false, false])
        .stick_to_bottom(page == MonitorPage::Log)
        .show(ui, |ui| match page {
            MonitorPage::Overview | MonitorPage::Graphs => {
                let x1 = live.latest_t().unwrap_or(0.0);
                let x0 = match window.secs() {
                    // Clamp to the first sample so a young run fills the plot instead of hugging the right edge.
                    Some(w) => (x1 - w).max(live.earliest_t().unwrap_or(0.0)),
                    None => live.earliest_t().unwrap_or(0.0),
                };
                let x = if x1 > x0 { (x0, x1) } else { (0.0, 1.0) };
                let n = if page == MonitorPage::Graphs {
                    ((ui.available_width() / CARD_WIDTH) as usize).clamp(1, MAX_COLUMNS)
                } else {
                    1
                };
                let ppp = ui.ctx().pixels_per_point();
                let columns = ((ui.available_width() / n as f32 * ppp) as usize).max(1);
                fill_scratch(scratch, live, &groups, &other, page, x, columns);
                let v = View {
                    live,
                    groups: &groups,
                    other: &other,
                    missing: missing.as_ref(),
                    no_sensors: no_sensors.as_ref(),
                    had,
                    scratch,
                    x,
                };
                if page == MonitorPage::Overview {
                    overview(ui, &v, score.as_ref());
                } else {
                    graphs(ui, &v, n);
                }
            }
            MonitorPage::Table => table(ui, live, &groups, &other, had, [missing.as_ref(), no_sensors.as_ref()]),
            MonitorPage::Log => log(ui, live),
        });
}

/// Rendering helper for the view tests of this crate.
#[cfg(test)]
pub(crate) mod test_text {
    use eframe::egui;

    fn collect(shape: &egui::Shape, out: &mut Vec<String>) {
        match shape {
            egui::Shape::Text(t) => out.push(t.galley.text().to_string()),
            egui::Shape::Vec(v) => v.iter().for_each(|s| collect(s, out)),
            _ => {}
        }
    }

    /// Runs `f` for two frames on a fresh context with a `width` x 4000 px screen and returns the text of every text
    /// galley painted in the second frame, one entry per galley (a header tile is one galley: "caption\nvalue  note").
    /// Text outside the clip rect or inside collapsed headers is not painted, so a negative assertion needs a positive
    /// control from the same render.
    pub(crate) fn rendered_lines(width: f32, mut f: impl FnMut(&mut egui::Ui)) -> Vec<String> {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 4000.0))),
            ..Default::default()
        };
        let mut lines = Vec::new();
        for _ in 0..2 {
            let out = ctx.run_ui(input.clone(), |u| f(u));
            lines.clear();
            for clipped in &out.shapes {
                collect(&clipped.shape, &mut lines);
            }
            out.drop_without_applying_deltas();
        }
        lines
    }

    /// What one frame painted: every text galley with its screen rect, and every filled rectangle, in paint order.
    pub(crate) struct Painted {
        pub(crate) texts: Vec<(String, egui::Rect)>,
        pub(crate) fills: Vec<(egui::Rect, egui::Color32)>,
    }

    fn collect_painted(shape: &egui::Shape, out: &mut Painted) {
        match shape {
            egui::Shape::Text(t) => {
                out.texts.push((t.galley.text().to_string(), t.galley.rect.translate(t.pos.to_vec2())));
            }
            egui::Shape::Rect(r) => out.fills.push((r.rect, r.fill)),
            egui::Shape::Vec(v) => v.iter().for_each(|s| collect_painted(s, out)),
            _ => {}
        }
    }

    /// Like `rendered_lines`, but returns the second frame's galleys with their rects and the filled rectangles.
    pub(crate) fn rendered_shapes(width: f32, mut f: impl FnMut(&mut egui::Ui)) -> Painted {
        let ctx = egui::Context::default();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 4000.0))),
            ..Default::default()
        };
        let mut painted = Painted { texts: Vec::new(), fills: Vec::new() };
        for _ in 0..2 {
            let out = ctx.run_ui(input.clone(), |u| f(u));
            painted = Painted { texts: Vec::new(), fills: Vec::new() };
            for clipped in &out.shapes {
                collect_painted(&clipped.shape, &mut painted);
            }
            out.drop_without_applying_deltas();
        }
        painted
    }

    /// Checks a tile row: the first galley of every name in `names` is painted, in this order, and the label of tile
    /// `selected` (none when `None`) sits inside a rectangle filled with the selection colour while no other
    /// tile's label does.
    pub(crate) fn assert_tile_selection(p: &Painted, names: &[&str], selected: Option<usize>) {
        let fill = egui::Visuals::dark().selection.bg_fill;
        let mut last = None;
        for (i, name) in names.iter().enumerate() {
            let at = p.texts.iter().position(|(t, _)| t == name).unwrap_or_else(|| panic!("{name} not painted"));
            assert!(last.is_none_or(|l| l < at), "{name} is out of order");
            last = Some(at);
            let centre = p.texts[at].1.center();
            let marked = p.fills.iter().any(|(r, c)| *c == fill && r.contains(centre));
            assert_eq!(marked, selected == Some(i), "tile {name}: marked = {marked}, selected = {selected:?}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ch(id: &str, unit: &str, kind: ChannelKind) -> ChannelDesc {
        ChannelDesc { id: id.into(), name: id.into(), unit: unit.into(), kind }
    }

    fn groups(descs: &[ChannelDesc]) -> Vec<ChartGroup> {
        let refs: Vec<&ChannelDesc> = descs.iter().collect();
        chart_groups(&refs)
    }

    fn titles(descs: &[ChannelDesc]) -> Vec<String> {
        groups(descs).into_iter().map(|g| g.title).collect()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    #[test]
    fn score_parts_caveats_go_in_the_note() {
        use store::score::Caveat;
        let scored = |caveats: Vec<Caveat>| RunScore::Scored {
            score: 10_000.0,
            repeat_scores: vec![10_000.0],
            ci95_half: None,
            caveats,
        };
        let (text, reason, hover) = score_parts(&scored(vec![Caveat::Errors]));
        assert_eq!(text, "10,000");
        assert_eq!(reason.as_deref(), Some("errors"));
        assert!(hover.starts_with("Scored with caveats: the run had errors"), "{hover}");
        assert!(!hover.contains(analysis::score::SCORE_HELP), "{hover}");
        let reference = format!("Reference system: {}", analysis::score::REFERENCE_SYSTEM);
        let detail = scored(vec![Caveat::Errors]).note_detail().unwrap();
        assert_eq!(hover, format!("{detail}\n\n{reference}"));
        let (text, reason, hover) = score_parts(&scored(vec![]));
        assert_eq!(text, "10,000");
        assert_eq!(reason, None);
        assert_eq!(hover, reference);
    }

    #[test]
    fn chart_groups_single_provider_titles() {
        let d = [
            ch("amd.core0_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.core1_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.tctl", "C", ChannelKind::TemperatureC),
            ch("amd.package_power", "W", ChannelKind::PowerW),
        ];
        assert_eq!(titles(&d), ["CPU \u{b7} Clock", "CPU \u{b7} Temperature", "CPU \u{b7} Power"]);
        assert_eq!(groups(&d)[0].series, [0, 1]);
    }

    #[test]
    fn chart_groups_split_by_provider() {
        let d = [
            ch("amd.core0_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("nvml.gpu0_graphics_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.core1_active_clock", "MHz", ChannelKind::ClockMhz),
        ];
        assert_eq!(titles(&d), ["CPU \u{b7} Clock", "GPU \u{b7} Clock"]);
        let g = groups(&d);
        assert_eq!(g[0].series, [0, 2]);
        assert_eq!(g[1].series, [1]);
        assert_ne!(g[0].id, g[1].id);
        let d = [d[1].clone(), d[0].clone()];
        assert_eq!(titles(&d), ["GPU \u{b7} Clock", "CPU \u{b7} Clock"]);
    }

    #[test]
    fn chart_groups_provider_labels() {
        let d = [
            ch("intel.tj", "C", ChannelKind::TemperatureC),
            ch("synthetic.sine", "", ChannelKind::Percent),
            ch("acme.x", "C", ChannelKind::TemperatureC),
        ];
        assert_eq!(
            titles(&d),
            ["CPU \u{b7} Temperature", "acme \u{b7} Temperature", "Synthetic \u{b7} Usage"]
        );
    }

    #[test]
    fn chart_groups_other_splits_by_unit() {
        let d = [
            ch("nvml.sample_ms", "ms", ChannelKind::Other),
            ch("nvml.gpu0_pstate", "", ChannelKind::Other),
            ch("nvml.gpu0_clock_reasons", "bits", ChannelKind::Other),
            ch("nvml.gpu0_pcie_gen", "", ChannelKind::Other),
            ch("nvml.limit", "W", ChannelKind::Other),
            ch("nvml.draw", "A", ChannelKind::Other),
            ch("nvml.odd", "rpm", ChannelKind::Other),
        ];
        assert_eq!(
            titles(&d),
            [
                "GPU \u{b7} Sample time",
                "GPU \u{b7} State",
                "GPU \u{b7} Flags",
                "GPU \u{b7} Power limit",
                "GPU \u{b7} Current",
                "GPU \u{b7} Other (rpm)"
            ]
        );
        assert_eq!(groups(&d)[1].series, [1, 3]);
    }

    #[test]
    fn chart_groups_graph_flag() {
        let d = [
            ch("amd.clk", "MHz", ChannelKind::ClockMhz),
            ch("amd.eff", "MHz", ChannelKind::EffectiveClockMhz),
            ch("amd.t", "C", ChannelKind::TemperatureC),
            ch("amd.p", "W", ChannelKind::PowerW),
            ch("amd.v", "V", ChannelKind::VoltageV),
            ch("amd.u", "%", ChannelKind::Percent),
            ch("amd.n", "", ChannelKind::Counter),
            ch("nvml.a", "A", ChannelKind::Other),
            ch("nvml.w", "W", ChannelKind::Other),
            ch("nvml.ms", "ms", ChannelKind::Other),
            ch("nvml.bits", "bits", ChannelKind::Other),
            ch("nvml.state", "", ChannelKind::Other),
        ];
        let flags: Vec<(String, bool)> = groups(&d).into_iter().map(|g| (g.title, g.graph)).collect();
        let graph: Vec<&str> = flags.iter().filter(|f| f.1).map(|f| f.0.as_str()).collect();
        let table_only: Vec<&str> = flags.iter().filter(|f| !f.1).map(|f| f.0.as_str()).collect();
        assert_eq!(graph.len(), 8);
        assert_eq!(
            table_only,
            [
                "CPU \u{b7} Counter",
                "GPU \u{b7} Sample time",
                "GPU \u{b7} Flags",
                "GPU \u{b7} State"
            ]
        );
    }

    #[test]
    fn chart_groups_empty() {
        assert!(chart_groups(&[]).is_empty());
    }

    #[test]
    fn relevant_providers_by_class() {
        let cpu: &[&str] = &["amd", "intel", "synthetic"];
        for c in [WorkloadClass::Cpu, WorkloadClass::Memory, WorkloadClass::Storage] {
            assert_eq!(relevant_providers(Some(c), "x.y"), Some(cpu));
        }
        assert_eq!(relevant_providers(Some(WorkloadClass::Gpu), "gpu.rt"), Some(&["nvml", "synthetic"][..]));
        assert_eq!(relevant_providers(None, "cpu.heat"), None);
        // The combined workload is class Cpu but loads everything.
        assert_eq!(relevant_providers(Some(WorkloadClass::Cpu), "sys.power"), None);
        assert_eq!(relevant_providers(Some(WorkloadClass::Cpu), "sys.other"), None);
        assert!(relevant_providers(Some(WorkloadClass::Cpu), "cpu.system").is_some());
    }

    fn split_titles(d: &[ChannelDesc], relevant: Option<&[&str]>) -> (Vec<String>, Vec<String>) {
        let refs: Vec<&ChannelDesc> = d.iter().collect();
        let (a, b) = split_relevant(chart_groups(&refs), &refs, relevant);
        (a.into_iter().map(|g| g.title).collect(), b.into_iter().map(|g| g.title).collect())
    }

    #[test]
    fn split_relevant_keeps_order_and_provider() {
        let d = [
            ch("nvml.gpu0_power", "W", ChannelKind::PowerW),
            ch("amd.tctl", "C", ChannelKind::TemperatureC),
            ch("nvml.gpu0_temp", "C", ChannelKind::TemperatureC),
            ch("amd.package_power", "W", ChannelKind::PowerW),
            ch("synthetic.sine", "", ChannelKind::Percent),
        ];
        // chart_groups orders by sensor kind; the split must keep that order within each half.
        let all = titles(&d);
        assert_eq!(all.len(), 5);
        let keep = |wanted: &[&str]| -> Vec<String> {
            all.iter().filter(|t| wanted.iter().any(|w| t.starts_with(w))).cloned().collect()
        };
        let (rel, other) = split_titles(&d, Some(&["amd", "intel", "synthetic"]));
        assert_eq!(rel, keep(&["CPU", "Synthetic"]));
        assert_eq!(other, keep(&["GPU"]));
        assert_eq!((rel.len(), other.len()), (3, 2));
        let (rel, other) = split_titles(&d, Some(&["nvml", "synthetic"]));
        assert_eq!(rel, keep(&["GPU", "Synthetic"]));
        assert_eq!(other, keep(&["CPU"]));
        let (rel, other) = split_titles(&d, None);
        assert_eq!(rel, all);
        assert!(other.is_empty());
        let only_gpu = [ch("nvml.gpu0_power", "W", ChannelKind::PowerW)];
        let (rel, other) = split_titles(&only_gpu, Some(&["amd", "intel", "synthetic"]));
        assert!(rel.is_empty());
        assert_eq!(other, ["GPU \u{b7} Power"]);
    }

    #[test]
    fn missing_notice_wording_and_silence() {
        let cpu: Option<&[&str]> = Some(&["amd", "intel", "synthetic"]);
        let gpu: Option<&[&str]> = Some(&["nvml", "synthetic"]);
        let notes = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let n = missing_notice(cpu, false, true, &notes(&["telemetry: PawnIO unavailable (driver missing)"])).unwrap();
        assert_eq!(n.text, "CPU sensors unavailable: driver missing");
        assert!(n.warn);
        let n = missing_notice(gpu, false, true, &notes(&["telemetry: NVML unavailable (no dll)"])).unwrap();
        assert_eq!(n.text, "GPU sensors unavailable: no dll");
        let n = missing_notice(cpu, false, true, &notes(&["telemetry: nvml (RTX)"])).unwrap();
        assert_eq!((n.text.as_str(), n.warn), ("No CPU sensors", false));
        assert_eq!(missing_notice(gpu, false, true, &[]).unwrap().text, "No GPU sensors");
        // Nothing to say: all relevant, a relevant group exists, no channels, telemetry off.
        assert!(missing_notice(None, false, true, &[]).is_none());
        assert!(missing_notice(cpu, true, true, &[]).is_none());
        assert!(missing_notice(cpu, false, false, &[]).is_none());
        assert!(missing_notice(cpu, false, true, &notes(&["telemetry: off"])).is_none());
    }

    #[test]
    fn other_group_reads_its_own_aggregate() {
        let live = populated(false);
        let descs: Vec<&ChannelDesc> = live.series.iter().map(|s| &s.desc).collect();
        let cpu = relevant_providers(Some(WorkloadClass::Cpu), "x");
        let (rel, other) = split_relevant(chart_groups(&descs), &descs, cpu);
        let agg_titles = |gs: &[ChartGroup]| -> Vec<String> {
            gs.iter().filter(|g| agg_index(&live, g).is_some()).map(|g| g.title.clone()).collect()
        };
        assert_eq!(agg_titles(&rel), ["CPU \u{b7} Clock"]);
        assert_eq!(agg_titles(&other), ["GPU \u{b7} Power"]);
        let g = other.iter().find(|g| g.title == "GPU \u{b7} Power").unwrap();
        assert_eq!(live.aggs[agg_index(&live, g).unwrap()].group_id, g.id);
    }

    #[test]
    fn role_key_and_label_forms() {
        let r = |id: &str| role(&ch(id, "", ChannelKind::Other)).to_string();
        assert_eq!(r("amd.core3_active_clock"), "active_clock");
        assert_eq!(r("nvml.gpu0_mem_clock"), "mem_clock");
        assert_eq!(r("amd.ccd1_temp"), "temp");
        assert_eq!(r("amd.tctl"), "tctl");
        assert_eq!(r("intel.pp0_power"), "pp0_power");
        assert_eq!(r("x"), "x");
        assert_eq!(role_key("power_limit"), ("power", true));
        assert_eq!(role_key("tdc_current_limit"), ("tdc_current", true));
        assert_eq!(role_key("mem_clock"), ("mem_clock", false));
        assert_eq!(role_key("limit_power"), ("limit_power", false));
        for (name, want) in [
            ("GPU0 memory clock", "Memory clock"),
            ("GPU12 memory clock", "Memory clock"),
            ("Core 3 active clock (thread 0)", "Core active clock (thread 0)"),
            ("Core 3 power", "Core power"),
            ("Core 2 temperature (P-core)", "Core temperature"),
            ("CCD1 temperature (Tccd)", "CCD temperature (Tccd)"),
            ("Tctl", "Tctl"),
            ("Package power", "Package power"),
        ] {
            assert_eq!(sensor_label(name), want);
        }
    }

    fn named(id: &str, name: &str, unit: &str, kind: ChannelKind) -> ChannelDesc {
        ChannelDesc { id: id.into(), name: name.into(), unit: unit.into(), kind }
    }

    #[test]
    fn nvml_clocks_split_by_role() {
        let d = [
            named("nvml.gpu0_graphics_clock", "GPU0 graphics clock", "MHz", ChannelKind::ClockMhz),
            named("nvml.gpu0_sm_clock", "GPU0 SM clock", "MHz", ChannelKind::ClockMhz),
            named("nvml.gpu0_mem_clock", "GPU0 memory clock", "MHz", ChannelKind::ClockMhz),
        ];
        let g = groups(&d);
        assert_eq!(titles(&d), ["GPU \u{b7} Graphics clock", "GPU \u{b7} SM clock", "GPU \u{b7} Memory clock"]);
        assert!(g.iter().all(|g| g.series.len() == 1));
        assert_ne!(g[0].id, g[1].id);
        assert_ne!(g[1].id, g[2].id);
        assert_ne!(g[0].id, g[2].id);
    }

    #[test]
    fn per_instance_channels_stay_together() {
        let d = [
            ch("amd.core0_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.core1_active_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.core0_req_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.core1_req_clock", "MHz", ChannelKind::ClockMhz),
        ];
        let g = groups(&d);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].series, [0, 1]);
        assert_eq!(g[1].series, [2, 3]);
    }

    #[test]
    fn limit_joins_its_sensor() {
        let d = [ch("nvml.gpu0_power", "W", ChannelKind::PowerW), ch("nvml.gpu0_power_limit", "W", ChannelKind::PowerW)];
        let g = groups(&d);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].series, [0, 1]);
        assert_eq!(g[0].limits, [1]);
        assert_eq!(g[0].measured, [0]);
        assert_eq!(g[0].limit_sensor, [Some(0)]);
        let d = [
            ch("amd.tdc_current", "A", ChannelKind::Other),
            ch("amd.tdc_current_limit", "A", ChannelKind::Other),
            ch("amd.edc_current", "A", ChannelKind::Other),
            ch("amd.edc_current_limit", "A", ChannelKind::Other),
        ];
        let g = groups(&d);
        assert_eq!(g.len(), 2);
        assert!(g.iter().all(|g| g.limits.len() == 1 && g.measured.len() == 1));
        let d = [ch("amd.ppt_power_limit", "W", ChannelKind::Other)];
        let g = groups(&d);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].measured, g[0].series);
    }

    #[test]
    fn limit_sensor_pairing() {
        let p = ChannelKind::PowerW;
        let d = [
            ch("nvml.gpu0_power", "W", p),
            ch("nvml.gpu0_power_limit", "W", p),
            ch("nvml.gpu1_power", "W", p),
            ch("nvml.gpu1_power_limit", "W", p),
        ];
        let g = groups(&d);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].measured, [0, 2]);
        assert_eq!(g[0].limits, [1, 3]);
        assert_eq!(g[0].limit_sensor, [Some(0), Some(2)]);
        let d = [ch("amd.ppt_power", "W", p), ch("amd.ppt_power_limit", "W", p)];
        assert_eq!(groups(&d)[0].limit_sensor, [Some(0)]);
        let d = [ch("x.gpu1_power", "W", p), ch("x.gpu0_power_limit", "W", p)];
        let g = groups(&d);
        assert_eq!(g[0].limits, [1]);
        assert_eq!(g[0].limit_sensor, [None]);
    }

    #[test]
    fn non_graph_group_has_no_limits() {
        let d = [ch("amd.a_limit", "", ChannelKind::Counter), ch("amd.b", "", ChannelKind::Counter)];
        let g = groups(&d);
        assert_eq!(g.len(), 1);
        assert!(!g[0].graph);
        assert_eq!(g[0].measured, g[0].series);
        assert!(g[0].limits.is_empty() && g[0].limit_sensor.is_empty());
    }

    fn power_run(gpus: usize) -> LiveRun {
        let mut channels = Vec::new();
        for i in 0..gpus {
            channels.push(named(&format!("nvml.gpu{i}_power"), &format!("GPU{i} power"), "W", ChannelKind::PowerW));
            let (id, name) = (format!("nvml.gpu{i}_power_limit"), format!("GPU{i} power limit"));
            channels.push(named(&id, &name, "W", ChannelKind::PowerW));
        }
        run_with(channels, false)
    }

    fn lines_of(live: &LiveRun, f: impl FnOnce(&[PlotLine<'_>])) {
        let descs: Vec<&ChannelDesc> = live.series.iter().map(|s| &s.desc).collect();
        let g = chart_groups(&descs).remove(0);
        let scratch = vec![Vec::new(); 1 + live.series.len() + 3 * live.aggs.len()];
        f(&group_lines(live, &g, &scratch));
    }

    #[test]
    fn group_lines_four_gpus() {
        let live = power_run(4);
        assert!(live.aggs.is_empty());
        lines_of(&live, |lines| {
            assert_eq!(lines.len(), 8);
            assert!(show_legend(lines));
            let measured: Vec<_> = lines.iter().filter(|l| !l.dashed).collect();
            assert_eq!(measured.len(), 4);
            for (a, la) in measured.iter().enumerate() {
                for lb in &measured[a + 1..] {
                    assert_ne!(la.color, lb.color);
                }
            }
            let dashed: Vec<_> = lines.iter().filter(|l| l.dashed).collect();
            assert_eq!(dashed.len(), 4);
            for (k, l) in dashed.iter().enumerate() {
                assert_eq!(l.name, "limit");
                assert_eq!(l.color, measured[k].color);
            }
        });
    }

    #[test]
    fn group_lines_single_gpu_keeps_limit_name() {
        let live = power_run(1);
        lines_of(&live, |lines| {
            assert_eq!(lines.len(), 2);
            assert!(!lines[0].dashed);
            assert!(lines[1].dashed);
            assert_eq!(lines[1].name, "GPU0 power limit");
            assert_eq!(lines[1].color, lines[0].color);
        });
    }

    #[test]
    fn group_lines_aggregated_limits() {
        let live = power_run(7);
        assert_eq!(live.aggs.len(), 1);
        lines_of(&live, |lines| {
            assert_eq!(lines.len(), 10);
            assert_eq!(lines.iter().filter(|l| !l.dashed).count(), 3);
            let dashed: Vec<_> = lines.iter().filter(|l| l.dashed).collect();
            assert_eq!(dashed.len(), 7);
            for l in dashed {
                assert_eq!(l.name, "limit");
                assert_eq!(l.color, theme::limit());
                assert!(lines[..3].iter().all(|s| s.color != l.color));
            }
        });
    }

    #[test]
    fn glance_and_card_values_exclude_limits() {
        let mut live = run_with(Vec::new(), false);
        let d = [ch("nvml.gpu0_power", "W", ChannelKind::PowerW), ch("nvml.gpu0_power_limit", "W", ChannelKind::PowerW)];
        let g = groups(&d).remove(0);
        live.series.clear();
        for (desc, v) in d.iter().zip([100.0, 450.0]) {
            let mut s = crate::live::Series {
                desc: desc.clone(),
                ring: crate::ring::RingSeries::new(8),
                stats: Default::default(),
            };
            s.stats.push(v);
            live.series.push(s);
        }
        assert_eq!(group_lasts(&live, &g), [100.0]);
        assert_eq!(card_value(&live, &g), fmt_value(100.0, "W"));
        assert_eq!(group_run_max(&live, &g), 100.0);
    }

    #[test]
    fn group_run_max_ignores_limits() {
        let mut live = run_with(Vec::new(), false);
        let d = [ch("nvml.gpu0_power", "W", ChannelKind::PowerW), ch("nvml.gpu0_power_limit", "W", ChannelKind::PowerW)];
        let g = groups(&d).remove(0);
        live.series.clear();
        for (desc, v) in d.iter().zip([100.0, 450.0]) {
            let mut s = crate::live::Series {
                desc: desc.clone(),
                ring: crate::ring::RingSeries::new(8),
                stats: Default::default(),
            };
            s.stats.push(v);
            live.series.push(s);
        }
        assert_eq!(group_run_max(&live, &g), 100.0);
        assert_ne!(group_run_max(&live, &g), 450.0);
    }

    #[test]
    fn table_buckets() {
        let d = [
            ch("nvml.gpu0_graphics_clock", "MHz", ChannelKind::ClockMhz),
            ch("nvml.gpu0_sm_clock", "MHz", ChannelKind::ClockMhz),
            ch("nvml.gpu0_mem_clock", "MHz", ChannelKind::ClockMhz),
        ];
        let g = groups(&d);
        assert!(g.iter().all(|x| x.bucket == g[0].bucket && x.bucket_title == "GPU \u{b7} Clock"));
        let d = [ch("nvml.gpu0_pstate", "", ChannelKind::Other), ch("nvml.gpu0_pcie_gen", "", ChannelKind::Other)];
        let g = groups(&d);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0].series, [0, 1]);
        assert_eq!(g[0].id, g[0].bucket);
        assert_eq!(g[0].title, g[0].bucket_title);
        assert_eq!(g[0].title, "GPU \u{b7} State");
    }

    #[test]
    fn nice_ceil_steps() {
        for (x, want) in [
            (0.7, 0.8),
            (1.0, 1.0),
            (1.3, 1.5),
            (2.2, 2.5),
            (3.0, 3.0),
            (7.0, 8.0),
            (4321.0, 5000.0),
            (9.5, 10.0),
            (0.0, 1.0),
            (-3.0, 1.0),
            (f64::NAN, 1.0),
            (f64::INFINITY, 1.0),
            (1000.0, 1000.0),
            (0.001, 0.001),
        ] {
            let got = nice_ceil(x);
            assert!(close(got, want), "nice_ceil({x}) = {got}, want {want}");
        }
    }

    fn rel_close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs()
    }

    #[test]
    fn y_grid_step_known_values() {
        for (top, want) in [
            (80e6, 20e6),
            (100.0, 25.0),
            (1.0, 0.3),
            (10.0, 3.0),
            (1000.0, 250.0),
            (1e8, 2.5e7),
            (6000.0, 1500.0),
            (120.0, 30.0),
        ] {
            let got = y_grid_step(top);
            assert!(rel_close(got, want), "y_grid_step({top}) = {got}, want {want}");
        }
    }

    #[test]
    fn y_grid_step_gives_three_to_four_intervals() {
        for m in [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0] {
            for k in -3..=9 {
                let top = nice_ceil(m * 10f64.powi(k));
                let step = y_grid_step(top);
                assert!(step.is_finite() && step > 0.0, "step({top}) = {step}");
                let n = top / step;
                assert!(n > 2.66 && n <= 4.0 + 1e-9, "top {top}, step {step}: {n} intervals");
            }
        }
    }

    #[test]
    fn y_grid_step_degenerate_tops() {
        for top in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let step = y_grid_step(top);
            assert!(step.is_finite() && step > 0.0, "y_grid_step({top}) = {step}");
        }
    }

    #[test]
    fn y_grid_labels_are_distinct() {
        for (vf, top) in [
            (ValFmt::Value("W"), 1.0),
            (ValFmt::Value("W"), 10.0),
            (ValFmt::Value("W"), 100.0),
            (ValFmt::Value("W"), 400.0),
            (ValFmt::Value("%"), 100.0),
            (ValFmt::Value("\u{b0}C"), 100.0),
            (ValFmt::Value("MHz"), 6000.0),
            (ValFmt::Rate("records"), 80e6),
            (ValFmt::Rate("FLOP"), 5e11),
        ] {
            let step = y_grid_step(top);
            let labels: Vec<String> =
                (0..4).map(|i| f64::from(i) * step).filter(|v| *v < top * (1.0 - 1e-9)).map(|v| vf.fmt(v)).collect();
            assert!(labels.len() >= 3, "top {top}: only {labels:?}");
            for (i, a) in labels.iter().enumerate() {
                assert!(labels[i + 1..].iter().all(|b| a != b), "top {top}: duplicate labels in {labels:?}");
            }
        }
        // A percent axis reads 0/25/50/75/100, a temperature axis 0.0/25.0/...
        let labels = |vf: ValFmt<'_>| -> Vec<String> {
            let step = y_grid_step(100.0);
            (0..=4).map(|i| vf.fmt(f64::from(i) * step)).collect()
        };
        assert_eq!(labels(ValFmt::Value("%")), ["0 %", "25 %", "50 %", "75 %", "100 %"]);
        assert_eq!(labels(ValFmt::Value("\u{b0}C"))[1], "25.0 \u{b0}C");
    }

    #[test]
    fn clock_axis_uses_one_unit() {
        let clock = ValFmt::Value("MHz");
        let axis = |top: f64, step: f64| -> Vec<String> {
            let n = (top / step).round() as i32;
            (0..=n).map(|i| axis_label(clock, f64::from(i) * step, top, step)).collect()
        };
        assert_eq!(axis(6000.0, 1500.0), ["0.0 GHz", "1.5 GHz", "3.0 GHz", "4.5 GHz", "6.0 GHz"]);
        assert_eq!(axis(8000.0, 2000.0), ["0 GHz", "2 GHz", "4 GHz", "6 GHz", "8 GHz"]);
        assert_eq!(axis(1000.0, 250.0), ["0 MHz", "250 MHz", "500 MHz", "750 MHz", "1000 MHz"]);
        assert!(axis(1000.0, 250.0).iter().all(|l| l.ends_with(" MHz")));
        assert_eq!(axis(1200.0, 300.0), ["0.0 GHz", "0.3 GHz", "0.6 GHz", "0.9 GHz", "1.2 GHz"]);
        assert_eq!(axis(800.0, 200.0), ["0 MHz", "200 MHz", "400 MHz", "600 MHz", "800 MHz"]);
        // Every tick of an axis ends with the same unit.
        for top in [1200.0, 3000.0, 6000.0, 8000.0] {
            let labels = axis(top, y_grid_step(top));
            let unit = |l: &String| l.rsplit(' ').next().unwrap_or_default().to_string();
            assert!(labels.iter().all(|l| unit(l) == unit(&labels[0])), "top {top}: {labels:?}");
            assert_eq!(unit(&labels[0]), "GHz", "top {top}: {labels:?}");
        }
    }

    #[test]
    fn axis_label_leaves_other_formatters_alone() {
        for (unit, v) in [("W", 25.0), ("%", 75.0), ("\u{b0}C", 50.0), ("GHz", 1.5)] {
            assert_eq!(axis_label(ValFmt::Value(unit), v, 100.0, 25.0), ValFmt::Value(unit).fmt(v), "{unit}");
        }
        let rate = ValFmt::Rate("records");
        assert_eq!(axis_label(rate, 2e7, 8e7, 2e7), rate.fmt(2e7));
    }

    #[test]
    fn y_bounds_by_kind() {
        let eq = |a: (f64, f64), b: (f64, f64)| close(a.0, b.0) && close(a.1, b.1);
        assert_eq!(y_bounds(Some(ChannelKind::Percent), "%", 37.0), (0.0, 100.0));
        assert!(eq(y_bounds(Some(ChannelKind::TemperatureC), "C", 70.0), (0.0, 100.0)));
        assert!(eq(y_bounds(Some(ChannelKind::TemperatureC), "C", 104.0), (0.0, 120.0)));
        assert!(eq(y_bounds(Some(ChannelKind::ClockMhz), "MHz", 5432.0), (0.0, 6000.0)));
        assert!(eq(y_bounds(None, "", 0.0), (0.0, 1.0)));
    }

    fn populated(finish: bool) -> LiveRun {
        let mut channels: Vec<ChannelDesc> =
            (0..8).map(|i| ch(&format!("amd.core{i}_clock"), "MHz", ChannelKind::ClockMhz)).collect();
        channels.push(ch("amd.tctl", "C", ChannelKind::TemperatureC));
        channels.push(ch("amd.count", "", ChannelKind::Counter));
        // An aggregated group with limits (7 GPUs) and a plain group with a limit.
        for i in 0..7 {
            channels.push(named(&format!("nvml.gpu{i}_power"), &format!("GPU{i} power"), "W", ChannelKind::PowerW));
            channels.push(named(
                &format!("nvml.gpu{i}_power_limit"),
                &format!("GPU{i} power limit"),
                "W",
                ChannelKind::PowerW,
            ));
        }
        channels.push(ch("amd.package_power", "W", ChannelKind::PowerW));
        channels.push(ch("amd.package_power_limit", "W", ChannelKind::PowerW));
        run_with(channels, finish)
    }

    fn run_with(channels: Vec<ChannelDesc>, finish: bool) -> LiveRun {
        run_as("cpu.clock", workload_api::WorkloadClass::Cpu, channels, finish)
    }

    /// `run_with` for any workload id and class; every channel gets the same generic readings.
    fn run_as(id: &str, class: workload_api::WorkloadClass, channels: Vec<ChannelDesc>, finish: bool) -> LiveRun {
        run_reading(id, class, channels, finish, |i, _, k| Some(3000.0 + (i as u64 * 10 + k) as f64))
    }

    /// `run_as` with the reading of channel `i` (descriptor `c`) at step `k` given by `value`; None emits no reading.
    fn run_reading(
        id: &str,
        class: workload_api::WorkloadClass,
        channels: Vec<ChannelDesc>,
        finish: bool,
        value: impl Fn(usize, &ChannelDesc, u64) -> Option<f64>,
    ) -> LiveRun {
        use engine::{RunEvent, RunSpec, RunStatus, RunSummary};
        use telemetry::Reading;
        use workload_api::Mode;
        let mut spec = RunSpec::new(id, Mode::Stress);
        spec.duration = std::time::Duration::from_secs(30);
        let mut l = LiveRun::new();
        l.apply(&RunEvent::Started {
            run_id: uuid::Uuid::nil(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: workload_api::Descriptor {
                id: id.into(),
                version: "1".into(),
                class,
                name: "CPU Clock".into(),
                description: String::new(),
                stresses: Vec::new(),
                params_schema: serde_json::json!({}),
                default_params: serde_json::json!({}),
                ops_unit: "op".into(),
                requirements: Default::default(),
                contract_version: workload_api::CONTRACT_VERSION,
            },
            resolved_params: serde_json::json!({}),
            threads: 1,
            channels: channels.clone(),
            system: Default::default(),
            affinity: Vec::new(),
            cycle: Vec::new(),
        });
        for k in 0..5u64 {
            let readings = channels
                .iter()
                .enumerate()
                .filter_map(|(i, c)| value(i, c, k).map(|value| Reading { channel: c.id.clone(), value }))
                .collect();
            l.apply(&RunEvent::Telemetry { t_ns: k * 1_000_000_000, readings });
        }
        if finish {
            l.apply(&RunEvent::Finished(RunSummary {
                status: RunStatus::Completed,
                wall_ns: 30_000_000_000,
                iterations: 1234,
                errors: 0,
                repeats: [(0, 1.0e9), (1, 0.0), (2, 1.2e9)]
                    .into_iter()
                    .map(|(repeat, ops_per_sec)| engine::RepeatSummary {
                        repeat,
                        wall_ns: 10_000_000_000,
                        busy_ns: 10_000_000_000,
                        ops: 0,
                        bytes: 0,
                        ops_per_sec,
                        iterations: 400,
                        errors: 0,
                        parts: Vec::new(),
                        skipped_parts: Vec::new(),
                    })
                    .collect(),
                failure: None,
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: Vec::new(),
                abort: None,
                abandoned_workers: 0,
            }));
        }
        l
    }

    #[test]
    fn every_page_renders_running_and_finished() {
        let ctx = egui::Context::default();
        let mut scratch = Vec::new();
        let mut window = WindowChoice::Min1;
        for finish in [false, true] {
            let live = populated(finish);
            assert_eq!(live.aggs.len(), 2);
            for width in [500.0, 1500.0] {
                for p in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table, MonitorPage::Log] {
                    let mut page = p;
                    let input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 900.0))),
                        ..Default::default()
                    };
                    for _ in 0..2 {
                        ctx.run_ui(input.clone(), |u| {
                            ui(u, &live, &mut page, &mut window, &mut HiddenSensors::default(), &mut scratch)
                        })
                        .drop_without_applying_deltas();
                    }
                }
            }
        }
        // 8 clock series + temperature + counter + 14 GPU power/limit + 2 package power/limit, then 3 lines for each
        // of the two aggregates.
        assert_eq!(scratch.len(), 1 + 26 + 6);
    }

    #[test]
    fn header_tiles_wrap_inside_the_frame() {
        let live = populated(true);
        let ctx = egui::Context::default();
        let height_at = |width: f32| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 900.0))),
                ..Default::default()
            };
            let mut rect = egui::Rect::NOTHING;
            for _ in 0..2 {
                ctx.run_ui(input.clone(), |u| {
                    let before = u.cursor().top();
                    header(u, &live, live.score().as_ref());
                    let (right, bottom) = (u.min_rect().right(), u.cursor().top());
                    rect = egui::Rect::from_min_max(egui::pos2(0.0, before), egui::pos2(right, bottom));
                })
                .drop_without_applying_deltas();
            }
            rect
        };
        let (wide, narrow) = (height_at(1800.0), height_at(450.0));
        assert!(narrow.height() > wide.height() + 10.0, "narrow {} vs wide {}", narrow.height(), wide.height());
        assert!(narrow.right() <= 450.0 + 1.0, "header overflows: {}", narrow.right());
    }

    #[test]
    fn fmt_clock_forms() {
        assert_eq!(fmt_clock(75.0), "1:15");
        assert_eq!(fmt_clock(3725.0), "1:02:05");
        assert_eq!(fmt_clock(0.0), "0:00");
        assert_eq!(fmt_clock(59.9), "0:59");
        assert_eq!(fmt_clock(-5.0), "0:00");
        assert_eq!(fmt_clock(f64::NAN), "0:00");
    }

    #[test]
    fn plain_name_drops_vendor_jargon() {
        for (name, want) in [
            ("Core 3 effective clock (thread 0)", "Core 3 effective clock"),
            ("Core 3 requested clock (HW P-state)", "Core 3 requested clock"),
            ("Core 3 requested voltage (VID)", "Core 3 requested voltage"),
            ("Tctl", "CPU temperature"),
            ("CCD0 temperature (Tccd)", "CCD0 temperature"),
            ("PPT limit (SMU)", "Power limit"),
            ("TDC current (SMU)", "Sustained current"),
            ("EDC limit (SMU)", "Peak current limit"),
            ("Cores (PP0) power", "Cores power"),
            ("Core 2 current ratio clock (PERF_STATUS) (P-core)", "Core 2 ratio clock (P-core)"),
            ("Core 2 voltage (VID) (E-core)", "Core 2 voltage (E-core)"),
            ("GPU0 SM clock", "GPU0 SM clock"),
            ("GPU0 memory-controller utilisation", "GPU0 memory controller usage"),
            ("GPU0 utilisation", "GPU0 usage"),
            ("GPU0 clock-limit reasons (raw bits)", "GPU0 clock-limit reasons"),
            ("NVML sample time", "GPU sample time"),
            ("Package power", "Package power"),
            ("TDC limit (SMU)", "Sustained current limit"),
            ("EDC current (SMU)", "Peak current"),
            ("Core 1 active clock (P-core)", "Core 1 active clock (P-core)"),
            ("Tctl is not a whole name here", "Tctl is not a whole name here"),
            // The NVML throttle-time counters and flags keep their telemetry names (only "utilisation" is reworded).
            ("GPU0 power-limited time (cumulative)", "GPU0 power-limited time (cumulative)"),
            ("GPU0 thermal-limited time (cumulative)", "GPU0 thermal-limited time (cumulative)"),
            ("GPU0 sync-boost-limited time (cumulative)", "GPU0 sync-boost-limited time (cumulative)"),
            ("GPU0 board-limited time (cumulative)", "GPU0 board-limited time (cumulative)"),
            ("GPU0 low-utilisation-limited time (cumulative)", "GPU0 low-usage-limited time (cumulative)"),
            ("GPU0 reliability-limited time (cumulative)", "GPU0 reliability-limited time (cumulative)"),
            ("GPU0 time below application clocks (cumulative)", "GPU0 time below application clocks (cumulative)"),
            ("GPU0 time below base clocks (cumulative)", "GPU0 time below base clocks (cumulative)"),
            ("GPU0 board-limited", "GPU0 board-limited"),
            ("GPU0 reliability-limited", "GPU0 reliability-limited"),
        ] {
            assert_eq!(plain_name(name), want, "{name}");
        }
    }

    fn amd_channels() -> Vec<ChannelDesc> {
        use ChannelKind::*;
        let mut v = Vec::new();
        for n in 0..4 {
            let c = |id: &str, name: &str, unit: &str, kind| {
                named(&format!("amd.core{n}_{id}"), &format!("Core {n} {name}"), unit, kind)
            };
            v.push(c("eff_clock", "effective clock (thread 0)", "MHz", EffectiveClockMhz));
            v.push(c("active_clock", "active clock (thread 0)", "MHz", ClockMhz));
            v.push(c("power", "power", "W", PowerW));
            v.push(c("req_clock", "requested clock (HW P-state)", "MHz", ClockMhz));
            v.push(c("vid", "requested voltage (VID)", "V", VoltageV));
        }
        v.push(named("amd.package_power", "Package power", "W", PowerW));
        v.push(named("amd.tctl", "Tctl", "C", TemperatureC));
        for i in 0..2 {
            v.push(named(&format!("amd.ccd{i}_temp"), &format!("CCD{i} temperature (Tccd)"), "C", TemperatureC));
        }
        v.push(named("amd.sample_ms", "Sample time", "ms", Other));
        for (id, name, unit) in [
            ("ppt_power_limit", "PPT limit (SMU)", "W"),
            ("tdc_current", "TDC current (SMU)", "A"),
            ("tdc_current_limit", "TDC limit (SMU)", "A"),
            ("edc_current", "EDC current (SMU)", "A"),
            ("edc_current_limit", "EDC limit (SMU)", "A"),
        ] {
            v.push(named(&format!("amd.{id}"), name, unit, Other));
        }
        v
    }

    fn intel_channels() -> Vec<ChannelDesc> {
        use ChannelKind::*;
        let mut v = Vec::new();
        for n in 0..4 {
            let c = |id: &str, name: &str, unit: &str, kind| {
                named(&format!("intel.core{n}_{id}"), &format!("Core {n} {name} (P-core)"), unit, kind)
            };
            v.push(c("eff_clock", "effective clock", "MHz", EffectiveClockMhz));
            v.push(c("active_clock", "active clock", "MHz", ClockMhz));
            v.push(c("ratio_clock", "current ratio clock (PERF_STATUS)", "MHz", ClockMhz));
            v.push(c("vid", "voltage (VID)", "V", VoltageV));
            v.push(c("temp", "temperature", "C", TemperatureC));
        }
        v.push(named("intel.package_temp", "Package temperature", "C", TemperatureC));
        v.push(named("intel.package_power", "Package power", "W", PowerW));
        v.push(named("intel.pp0_power", "Cores (PP0) power", "W", PowerW));
        v.push(named("intel.sample_ms", "Sample time", "ms", Other));
        v
    }

    fn nvml_channels() -> Vec<ChannelDesc> {
        use ChannelKind::*;
        let mut v = Vec::new();
        for i in 0..2 {
            let c = |id: &str, name: &str, unit: &str, kind| {
                named(&format!("nvml.gpu{i}_{id}"), &format!("GPU{i} {name}"), unit, kind)
            };
            v.push(c("graphics_clock", "graphics clock", "MHz", ClockMhz));
            v.push(c("sm_clock", "SM clock", "MHz", ClockMhz));
            v.push(c("mem_clock", "memory clock", "MHz", ClockMhz));
            v.push(c("power", "power", "W", PowerW));
            v.push(c("power_limit", "power limit", "W", PowerW));
            v.push(c("temp", "temperature", "C", TemperatureC));
            v.push(c("util", "utilisation", "%", Percent));
            v.push(c("mem_util", "memory-controller utilisation", "%", Percent));
            v.push(c("vram_used", "VRAM used", "%", Percent));
            v.push(c("fan", "fan", "%", Percent));
            v.push(c("pstate", "P-state", "", Other));
            v.push(c("pcie_replay", "PCIe replays", "count", Counter));
            v.push(c("clock_reasons", "clock-limit reasons (raw bits)", "bits", Other));
            for (id, name) in [
                ("viol_power", "power-limited time (cumulative)"),
                ("viol_thermal", "thermal-limited time (cumulative)"),
                ("viol_sync_boost", "sync-boost-limited time (cumulative)"),
                ("viol_board", "board-limited time (cumulative)"),
                ("viol_low_util", "low-utilisation-limited time (cumulative)"),
                ("viol_reliability", "reliability-limited time (cumulative)"),
                ("viol_total_app_clocks", "time below application clocks (cumulative)"),
                ("viol_total_base_clocks", "time below base clocks (cumulative)"),
            ] {
                v.push(c(id, name, "ms", Counter));
            }
            v.push(c("limit_board", "board-limited", "", Other));
            v.push(c("limit_reliability", "reliability-limited", "", Other));
        }
        v.push(named("nvml.sample_ms", "NVML sample time", "ms", Other));
        v
    }

    #[test]
    fn real_titles_are_distinct() {
        let mut both = amd_channels();
        both.extend(nvml_channels());
        let runs =
            [("amd", amd_channels()), ("intel", intel_channels()), ("nvml", nvml_channels()), ("amd+nvml", both)];
        for (what, run) in runs {
            let t = titles(&run);
            let mut sorted = t.clone();
            sorted.sort();
            sorted.dedup();
            assert_eq!(sorted.len(), t.len(), "{what}: duplicate titles in {t:?}");
            for title in &t {
                let bad_words =
                    ["CPU \u{b7} CPU", "GPU \u{b7} GPU", "(thread 0)", "(SMU)", "(VID)", "Tctl", "PPT", "TDC", "EDC"];
                for bad in bad_words {
                    assert!(!title.contains(bad), "{what}: {title:?} contains {bad:?}");
                }
            }
        }
        let t = titles(&amd_channels());
        assert!(t.contains(&"CPU \u{b7} Temperature".to_string()), "{t:?}");
        assert!(t.contains(&"CPU \u{b7} CCD temperature".to_string()), "{t:?}");
        assert!(t.contains(&"CPU \u{b7} Sustained current".to_string()), "{t:?}");
        let t = titles(&intel_channels());
        assert!(t.contains(&"CPU \u{b7} Core temperature".to_string()), "{t:?}");
        assert!(t.contains(&"CPU \u{b7} Package temperature".to_string()), "{t:?}");
        let t = titles(&nvml_channels());
        assert!(t.contains(&"GPU \u{b7} SM clock".to_string()), "{t:?}");
        assert!(t.contains(&"GPU \u{b7} Memory controller usage".to_string()), "{t:?}");
        // The cumulative throttle-time counters and the PCIe replay count are different buckets with different titles.
        assert!(t.contains(&"GPU \u{b7} Throttle time".to_string()), "{t:?}");
        assert!(t.contains(&"GPU \u{b7} Counter".to_string()), "{t:?}");
    }

    #[test]
    fn strip_provider_only_strips_a_whole_leading_word() {
        assert_eq!(strip_provider("CPU temperature", "CPU"), "Temperature");
        assert_eq!(strip_provider("CPUs hot", "CPU"), "CPUs hot");
        assert_eq!(strip_provider("CCD temperature", "CPU"), "CCD temperature");
        assert_eq!(strip_provider("CPU ", "CPU"), "CPU ");
    }

    #[test]
    fn unavailable_notices_read_short() {
        let note = "telemetry: PawnIO unavailable (driver not installed) \u{2014} install PawnIO";
        let n = unavailable_notice("CPU", note);
        assert_eq!(n.text, "CPU sensors unavailable \u{2014} install PawnIO");
        assert!(n.warn);
        assert_eq!(n.hover.as_deref(), Some("PawnIO unavailable (driver not installed) \u{2014} install PawnIO"));
        // The real PawnIO hint (pawnio/src/lib.rs:81, INSTALL_HINT; the gui crate does not depend on pawnio): the line
        // shows its first clause, the hover keeps the whole note including the URL.
        let hint = concat!(
            "hint: hardware telemetry needs the PawnIO driver (2.2.0 or newer): install it from https://pawnio.eu/ ",
            "(the Stressbench installer can install it for you; the portable zip cannot)"
        );
        let n = unavailable_notice("CPU", &format!("telemetry: PawnIO unavailable (driver missing) \u{2014} {hint}"));
        assert_eq!(
            n.text,
            "CPU sensors unavailable \u{2014} hardware telemetry needs the PawnIO driver (2.2.0 or newer)"
        );
        assert!(n.hover.as_deref().is_some_and(|h| h.contains("https://pawnio.eu/")), "{:?}", n.hover);
        // The controller's real hint starts with "hint: ", which the line drops.
        let n = unavailable_notice("CPU", "telemetry: PawnIO unavailable (x) \u{2014} hint: install PawnIO");
        assert_eq!(n.text, "CPU sensors unavailable \u{2014} install PawnIO");
        assert_eq!(n.hover.as_deref(), Some("PawnIO unavailable (x) \u{2014} hint: install PawnIO"));
        assert_eq!(
            unavailable_notice("CPU", "telemetry: PawnIO unavailable: boom").text,
            "CPU sensors unavailable: boom"
        );
        assert_eq!(unavailable_notice("GPU", "telemetry: NVML unavailable").text, "GPU sensors unavailable");
    }

    #[test]
    fn no_sensors_notice_outcomes() {
        let cpu: Option<&[&str]> = Some(&["amd", "intel", "synthetic"]);
        let gpu: Option<&[&str]> = Some(&["nvml", "synthetic"]);
        let notes = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        // Series exist: nothing to say.
        assert!(no_sensors_notice(true, true, cpu, &notes(&["telemetry: off"])).is_none());
        // Telemetry off.
        let n = no_sensors_notice(true, false, cpu, &notes(&["telemetry: off"])).unwrap();
        assert_eq!((n.text.as_str(), n.warn), ("Sensors off", false));
        // A provider failed: the relevant one first.
        let both = notes(&["telemetry: NVML unavailable (no dll)", "telemetry: PawnIO unavailable (driver missing)"]);
        let n = no_sensors_notice(true, false, cpu, &both).unwrap();
        assert_eq!((n.text.as_str(), n.warn), ("CPU sensors unavailable: driver missing", true));
        let n = no_sensors_notice(true, false, gpu, &both).unwrap();
        assert_eq!(n.text, "GPU sensors unavailable: no dll");
        let n = no_sensors_notice(true, false, None, &notes(&["telemetry: NVML unavailable (no dll)"])).unwrap();
        assert_eq!(n.text, "GPU sensors unavailable: no dll");
        // Nothing explains it.
        let n = no_sensors_notice(true, false, cpu, &notes(&["telemetry: running without telemetry"])).unwrap();
        assert_eq!((n.text.as_str(), n.warn), ("No sensors found", false));
        // Before Started only a reason is shown.
        assert!(no_sensors_notice(false, false, None, &[]).is_none());
        assert!(no_sensors_notice(false, false, None, &notes(&["telemetry: running without telemetry"])).is_none());
        assert_eq!(no_sensors_notice(false, false, None, &notes(&["telemetry: off"])).unwrap().text, "Sensors off");
        assert!(no_sensors_notice(false, false, None, &notes(&["telemetry: PawnIO unavailable (x)"])).is_some());
    }

    #[test]
    fn saved_value_words() {
        assert_eq!(saved_value(&StoreStatus::Off, false), ("no".to_string(), false));
        assert_eq!(saved_value(&StoreStatus::Pending, false), ("saving\u{2026}".to_string(), false));
        // A finished run whose store never recorded it was not saved.
        assert_eq!(saved_value(&StoreStatus::Pending, true), ("no".to_string(), false));
        assert_eq!(saved_value(&StoreStatus::Stored(12), true), ("run #12".to_string(), false));
        let failed = StoreStatus::Failed { id: None, error: "x".into() };
        assert_eq!(saved_value(&failed, true), ("failed".to_string(), true));
    }

    #[test]
    fn sensor_count_counts_series_not_groups() {
        let d = amd_channels();
        let g = groups(&d);
        let refs: Vec<&ChartGroup> = g.iter().collect();
        assert!(refs.len() < d.len());
        assert_eq!(sensor_count(&refs), d.len());
        assert_eq!(sensor_count(&[]), 0);
    }

    fn summary_of(status: RunStatus) -> engine::RunSummary {
        engine::RunSummary {
            status,
            wall_ns: 30_000_000_000,
            iterations: 1234,
            errors: 0,
            repeats: vec![engine::RepeatSummary {
                repeat: 0,
                wall_ns: 30_000_000_000,
                busy_ns: 30_000_000_000,
                ops: 0,
                bytes: 0,
                ops_per_sec: 1.0e9,
                iterations: 1234,
                errors: 0,
                parts: Vec::new(),
                skipped_parts: Vec::new(),
            }],
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    /// A run without channels that is finished with a summary adjusted by `f`.
    fn finished_run(status: RunStatus, f: impl FnOnce(&mut engine::RunSummary)) -> LiveRun {
        let mut live = run_with(Vec::new(), false);
        let mut s = summary_of(status);
        f(&mut s);
        live.apply(&engine::RunEvent::Finished(s));
        live
    }

    #[test]
    fn hw_tile_wording() {
        let mut live = run_with(Vec::new(), false);
        let t = hw_tile(&live);
        assert_eq!((t.value.as_str(), t.unchecked, t.note), ("not checked", true, None));
        assert_eq!(t.hover, None);
        live.notes = vec!["hw-errors: whea off, mca off".into()];
        assert!(hw_tile(&live).unchecked);
        live.notes = vec!["hw-errors: whea on, mca off".into()];
        let t = hw_tile(&live);
        assert_eq!((t.value.as_str(), t.unchecked), ("0", false));
        assert_eq!(t.hover, None);
        // A finished run with sources, a memory error and uncounted detections.
        let mut live = finished_run(RunStatus::Completed, |s| {
            s.hw_sources = vec!["whea".into(), "mca".into()];
            s.hw_memory_errors = 1;
            s.hw_errors = 1;
        });
        // The summary's count wins over the live counter once the run is finished.
        live.hw_errors = 7;
        live.hw_detections = 3;
        let t = hw_tile(&live);
        assert_eq!((t.value.as_str(), t.unchecked), ("1", false));
        assert_eq!(t.note.as_deref(), Some("1 memory \u{b7} +2 not counted"));
        assert_eq!(t.hover.as_deref(), Some("2 logged before the run or not counted"));
        // No sources recorded but an error counted: not "unchecked".
        let mut live = finished_run(RunStatus::Completed, |s| s.hw_errors = 1);
        live.hw_errors = 0;
        live.hw_detections = 1;
        let t = hw_tile(&live);
        assert_eq!((t.value.as_str(), t.unchecked, t.note), ("1", false, None));
        assert_eq!(t.hover, None);
        // A finished run whose sources are empty and nothing was detected.
        assert!(hw_tile(&finished_run(RunStatus::Completed, |_| {})).unchecked);
    }

    #[test]
    fn passed_needs_a_finished_clean_run_with_hardware_detection() {
        assert!(!passed(&run_with(Vec::new(), false)), "still running");
        let checked = |s: &mut engine::RunSummary| s.hw_sources = vec!["whea".into()];
        assert!(passed(&finished_run(RunStatus::Completed, checked)));
        assert!(!passed(&finished_run(RunStatus::Completed, |_| {})), "no hardware error source ran");
        assert!(!passed(&finished_run(RunStatus::CompletedWithErrors, checked)));
        assert!(!passed(&finished_run(RunStatus::Completed, |s| {
            checked(s);
            s.errors = 2;
        })));
    }

    #[test]
    fn progress_text_shows_time_and_repeat() {
        assert_eq!(progress_text(&LiveRun::new()), None);
        let mut live = populated(false);
        let (frac, text) = progress_text(&live).unwrap();
        assert_eq!(text, "0:04 of ~0:30");
        assert!((frac - 4.0 / 30.0).abs() < 1e-6);
        // Three repeats: the bar counts ordinals while the engine counts from 0.
        live.spec.as_mut().unwrap().repeats = 3;
        assert_eq!(progress_text(&live).unwrap().1, "0:04 of ~1:30");
        live.apply(&engine::RunEvent::RepeatStarted { repeat: 1, t_ns: 0 });
        assert_eq!(live.current_repeat, Some(1));
        assert_eq!(progress_text(&live).unwrap().1, "0:04 of ~1:30 \u{b7} repeat 2 of 3");
        // Iteration-bounded runs have no bar.
        live.spec.as_mut().unwrap().max_iterations = Some(10);
        assert_eq!(progress_text(&live), None);
    }

    #[test]
    fn soak_progress_counts_idle_and_cooldown() {
        // No telemetry channels: nothing but the phase clock advances during the idle baseline.
        let mut live = run_with(Vec::new(), false);
        let spec = live.spec.as_mut().unwrap();
        spec.duration = std::time::Duration::from_secs(60);
        spec.soak = Some(engine::Soak { idle_before_ms: 30_000, cooldown_ms: 30_000 });
        assert_eq!(live.latest_t(), None);
        live.apply(&engine::RunEvent::SoakPhase {
            t_ns: 10_000_000_000,
            phase: engine::SoakPhase::IdleBaseline,
            planned_ms: 30_000,
        });
        let (frac, text) = progress_text(&live).unwrap();
        assert!(frac >= 10.0 / 120.0, "{frac}");
        assert!(text.ends_with("of ~2:00"), "{text}");
    }

    fn page_lines(live: &LiveRun, page: MonitorPage, width: f32) -> Vec<String> {
        let (mut scratch, mut window, mut page) = (Vec::new(), WindowChoice::All, page);
        let mut hidden = HiddenSensors::default();
        test_text::rendered_lines(width, |u| ui(u, live, &mut page, &mut window, &mut hidden, &mut scratch))
    }

    fn has(lines: &[String], text: &str) -> bool {
        lines.iter().any(|l| l == text)
    }

    /// A header tile with this caption whose text contains `value`.
    fn tile_has(lines: &[String], caption: &str, value: &str) -> bool {
        lines.iter().any(|l| l.starts_with(&format!("{caption}\n")) && l.contains(value))
    }

    /// A header tile with exactly this caption (whatever its value).
    fn has_tile(lines: &[String], caption: &str) -> bool {
        lines.iter().any(|l| l.starts_with(&format!("{caption}\n")))
    }

    /// Words of the old layout that must not appear on any page.
    fn assert_old_words_gone(lines: &[String]) {
        for old in ["Key", "Value", "Wall time", "Sensors at a glance", "Window:"] {
            assert!(!has(lines, old), "{old:?} is still shown: {lines:?}");
        }
        // Old tiles are one galley each ("caption\nvalue").
        for old in ["Throughput (now)\n", "Throughput (mean)\n", "Result"] {
            assert!(!lines.iter().any(|l| l.starts_with(old)), "{old:?} is still shown: {lines:?}");
        }
    }

    #[test]
    fn starting_run_says_starting_and_shows_no_sensor_verdict() {
        let live = LiveRun::new();
        for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table] {
            let lines = page_lines(&live, page, 1200.0);
            assert!(tile_has(&lines, "Status", "Starting\u{2026}"), "{lines:?}");
            assert!(!tile_has(&lines, "Status", "Running"), "{lines:?}");
            assert!(!lines.iter().any(|l| l.starts_with("Workload\n")), "{lines:?}");
            assert!(!lines.iter().any(|l| l.contains("No sensors found")), "{lines:?}");
            assert_old_words_gone(&lines);
        }
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(has(&lines, "Waiting for data\u{2026}"), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Elapsed\n")), "{lines:?}");
        assert!(tile_has(&lines, "Hardware errors", "not checked"), "{lines:?}");
    }

    #[test]
    fn running_run_shows_the_four_questions() {
        let live = populated(false);
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(tile_has(&lines, "Status", "Running"), "{lines:?}");
        assert!(tile_has(&lines, "Workload", "CPU Clock"), "{lines:?}");
        // CPU Clock's headline is its sensors; its throughput is a line of the throughput card (no bucket yet).
        assert!(lines.iter().any(|l| l.starts_with("CPU temperature (now)\n")), "{lines:?}");
        assert!(has(&lines, "Throughput (now): \u{2014}"), "{lines:?}");
        assert!(!has_tile(&lines, "Throughput") && !has_tile(&lines, "Throughput (now)"), "{lines:?}");
        assert!(has(&lines, "Errors\n0"), "{lines:?}");
        assert!(has(&lines, "Saved\nno"), "{lines:?}");
        // The bar carries the elapsed time, so there is no Elapsed tile.
        assert!(lines.iter().any(|l| l.contains("of ~0:30")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Elapsed\n")), "{lines:?}");
        assert!(has(&lines, "Sensor"), "{lines:?}");
        assert_old_words_gone(&lines);
        // The page selector reads "Time span".
        assert!(has(&lines, "Time span"), "{lines:?}");
        for finish in [false, true] {
            let live = populated(finish);
            for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table, MonitorPage::Log] {
                let lines = page_lines(&live, page, 1200.0);
                assert!(lines.iter().any(|l| l.starts_with("Status\n")), "{page:?}: {lines:?}");
                assert_old_words_gone(&lines);
            }
        }
    }

    #[test]
    fn soak_phase_shows_in_the_status_tile() {
        let mut live = run_with(Vec::new(), false);
        live.apply(&engine::RunEvent::SoakPhase { t_ns: 0, phase: engine::SoakPhase::IdleBaseline, planned_ms: 5000 });
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(tile_has(&lines, "Status", "Running") && tile_has(&lines, "Status", "idle baseline"), "{lines:?}");
        live.apply(&engine::RunEvent::SoakPhase { t_ns: 0, phase: engine::SoakPhase::Load, planned_ms: 0 });
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(tile_has(&lines, "Status", "Running") && !tile_has(&lines, "Status", "idle baseline"), "{lines:?}");
    }

    #[test]
    fn finished_run_leads_with_the_outcome() {
        let live = populated(true);
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(has(&lines, "Status\nCompleted"), "{lines:?}");
        // The fixture's workload is not scored, so there is no Score tile; CPU Clock keeps its throughput off the
        // headline and shows the mean on the throughput card instead.
        assert!(matches!(live.score(), Some(RunScore::NotScored(_))), "{:?}", live.score());
        assert!(!lines.iter().any(|l| l.starts_with("Score\n")), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("CPU temperature (peak)\n")), "{lines:?}");
        assert!(!has_tile(&lines, "Throughput") && !has_tile(&lines, "Throughput (mean)"), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Throughput (mean): ") && l.contains('\u{b1}')), "{lines:?}");
        assert!(tile_has(&lines, "Duration", "0:30"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Iterations\n")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Elapsed\n")), "{lines:?}");
        assert!(!lines.iter().any(|l| l == "Result"), "{lines:?}");
        // Three repeats: the repeat table is on the Overview page; the neutral drift lines are gone.
        assert!(has(&lines, "Repeat"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Drift") || l.starts_with("No drift")), "{lines:?}");
        // Repeats are numbered from 1 here: the first cell of each data row is 1, 2, 3 (rows are 3 cells wide).
        let head = lines.iter().position(|l| l == "Repeat").expect("repeats grid");
        let cells: Vec<&str> = [4, 7, 10].iter().map(|k| lines[head + k - 1].as_str()).collect();
        assert_eq!(cells, ["1", "2", "3"], "{lines:?}");
        assert_old_words_gone(&lines);
        // One repeat: no Repeats card.
        let live = finished_run(RunStatus::Completed, |_| {});
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(has(&lines, "Status\nCompleted"), "{lines:?}");
        assert!(!has(&lines, "Repeat"), "{lines:?}");
    }

    #[test]
    fn failure_cancel_and_store_error_are_in_the_header() {
        let err = workload_api::WlError::new(workload_api::ErrorKind::Resource, "no memory");
        let live = finished_run(RunStatus::Failed, |s| s.failure = Some(err.clone()));
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(has(&lines, "Status\nFailed"), "{lines:?}");
        assert!(has(&lines, "no memory"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("Failure:") || l.contains("Resource:")), "{lines:?}");
        let live = finished_run(RunStatus::Cancelled, |_| {});
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(has(&lines, "Status\nCancelled"), "{lines:?}");
        assert!(!has(&lines, "no memory"), "{lines:?}");
        // The summary's error count wins over the live counter (0 here).
        let mut live = finished_run(RunStatus::CompletedWithErrors, |s| s.errors = 2);
        live.store = StoreStatus::Failed { id: Some(7), error: "disk full".into() };
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(has(&lines, "Status\nCompleted with errors"), "{lines:?}");
        assert!(has(&lines, "Errors\n2"), "{lines:?}");
        assert!(has(&lines, "Saved\nfailed"), "{lines:?}");
        assert!(has(&lines, "Not saved: disk full (run #7 partly saved)"), "{lines:?}");
        live.store = StoreStatus::Stored(7);
        let lines = page_lines(&live, MonitorPage::Overview, 1200.0);
        assert!(tile_has(&lines, "Saved", "run #7") && !lines.iter().any(|l| l.starts_with("Not saved")), "{lines:?}");
    }

    #[test]
    fn no_sensor_runs_say_why_on_every_page() {
        let mut live = run_with(Vec::new(), false);
        live.notes = vec!["telemetry: off".into()];
        for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table] {
            let lines = page_lines(&live, page, 1200.0);
            assert!(has(&lines, "Sensors off"), "{page:?}: {lines:?}");
            let stale = |l: &String| l.contains("No sensors found") || l.contains("telemetry off or unavailable");
            assert!(!lines.iter().any(stale), "{lines:?}");
            assert!(tile_has(&lines, "Status", "Running"), "{lines:?}");
        }
        live.notes = vec!["telemetry: PawnIO unavailable (driver not installed) \u{2014} install PawnIO".into()];
        for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table] {
            let lines = page_lines(&live, page, 1200.0);
            assert!(has(&lines, "CPU sensors unavailable \u{2014} install PawnIO"), "{page:?}: {lines:?}");
            assert!(!lines.iter().any(|l| l.contains("PawnIO unavailable (")), "{lines:?}");
        }
        live.notes = vec!["telemetry: running without telemetry".into()];
        for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table] {
            assert!(has(&page_lines(&live, page, 1200.0), "No sensors found"), "{page:?}");
        }
    }

    #[test]
    fn sensor_names_are_plain_on_graphs_and_table() {
        let mut channels = amd_channels();
        channels.truncate(5);
        channels.push(named("amd.tctl", "Tctl", "C", ChannelKind::TemperatureC));
        let live = run_with(channels, false);
        let table = page_lines(&live, MonitorPage::Table, 1200.0);
        assert!(has(&table, "Core 0 effective clock"), "{table:?}");
        assert!(has(&table, "CPU temperature"), "{table:?}");
        assert!(!table.iter().any(|l| l.contains("(thread 0)") || l == "Tctl" || l.contains("(VID)")), "{table:?}");
        let graphs = page_lines(&live, MonitorPage::Graphs, 1200.0);
        assert!(graphs.iter().any(|l| l.starts_with("CPU \u{b7}")), "{graphs:?}");
        assert!(!graphs.iter().any(|l| l.contains("Tctl") || l.contains("(thread 0)")), "{graphs:?}");
    }

    fn repeats_of(rates: &[f64]) -> Vec<engine::RepeatSummary> {
        rates
            .iter()
            .enumerate()
            .map(|(i, &ops_per_sec)| engine::RepeatSummary {
                repeat: i as u32,
                wall_ns: 10_000_000_000,
                busy_ns: 10_000_000_000,
                ops: 0,
                bytes: 0,
                ops_per_sec,
                iterations: 400,
                errors: 0,
                parts: Vec::new(),
                skipped_parts: Vec::new(),
            })
            .collect()
    }

    fn header_lines(live: &LiveRun, score: &RunScore) -> Vec<String> {
        test_text::rendered_lines(1400.0, |u| header(u, live, Some(score)))
    }

    fn scored() -> RunScore {
        RunScore::Scored {
            score: 10_000.0,
            repeat_scores: vec![9_900.0, 10_100.0],
            ci95_half: Some(250.0),
            caveats: vec![store::score::Caveat::Errors],
        }
    }

    #[test]
    fn mean_throughput_text_is_the_mean_with_its_interval() {
        let live = finished_run(RunStatus::Completed, |s| s.repeats = repeats_of(&[1.0e9, 1.2e9]));
        let LiveStatus::Finished(s) = &live.status else { unreachable!() };
        let t = mean_throughput_text(&live, s).unwrap();
        assert!(t.starts_with(&fmt_rate(1.1e9, &live.ops_unit)), "{t}");
        assert!(t.contains(" \u{b1} ") && t.ends_with('%'), "{t}");
        // One repeat: no interval. No repeat: nothing.
        let live = finished_run(RunStatus::Completed, |s| s.repeats = repeats_of(&[1.0e9]));
        let LiveStatus::Finished(s) = &live.status else { unreachable!() };
        assert_eq!(mean_throughput_text(&live, s), Some(fmt_rate(1.0e9, &live.ops_unit)));
        let live = finished_run(RunStatus::Completed, |s| s.repeats.clear());
        let LiveStatus::Finished(s) = &live.status else { unreachable!() };
        assert_eq!(mean_throughput_text(&live, s), None);
    }

    /// A finished run of workload `id` (no telemetry channels) with a summary adjusted by `f`.
    fn finished_as(id: &str, f: impl FnOnce(&mut engine::RunSummary)) -> LiveRun {
        let mut live = run_as(id, workload_api::WorkloadClass::Cpu, Vec::new(), false);
        let mut s = summary_of(RunStatus::Completed);
        f(&mut s);
        live.apply(&engine::RunEvent::Finished(s));
        live
    }

    #[test]
    fn scored_run_leads_with_the_score_and_keeps_a_separate_throughput_tile() {
        let live = finished_as("cpu.memory", |s| s.repeats = repeats_of(&[1.0e9, 1.2e9]));
        let lines = header_lines(&live, &scored());
        let hero = lines.iter().find(|l| l.starts_with("Score\n")).unwrap_or_else(|| panic!("{lines:?}"));
        assert!(hero.contains(" \u{b1} ") && hero.contains(" *") && hero.contains("* errors"), "{hero:?}");
        assert_eq!(lines.iter().filter(|l| l.starts_with("Throughput (mean)\n")).count(), 1, "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("Throughput (mean)\n") && l.contains('\u{b1}')), "{lines:?}");
        assert!(!has_tile(&lines, "Throughput"), "the old tile is gone: {lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Iterations\n")), "{lines:?}");
    }

    #[test]
    fn not_scored_run_with_repeats_leads_with_the_mean_throughput() {
        use store::score::NotScored;
        let live = finished_as("cpu.memory", |s| s.repeats = repeats_of(&[1.0e9, 1.2e9]));
        let LiveStatus::Finished(s) = &live.status else { unreachable!() };
        let mean = mean_throughput_text(&live, s).unwrap();
        let lines = header_lines(&live, &RunScore::NotScored(NotScored::NotABenchmark));
        assert!(has(&lines, &format!("Throughput (mean)\n{mean}")), "{lines:?}");
        assert_eq!(lines.iter().filter(|l| l.starts_with("Throughput (mean)\n")).count(), 1, "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Score\n")), "{lines:?}");
    }

    #[test]
    fn not_scored_run_without_usable_repeats_keeps_the_score_tile_and_reason() {
        use store::score::NotScored;
        let live = finished_run(RunStatus::Failed, |s| s.repeats.clear());
        let n = NotScored::NoData;
        let lines = header_lines(&live, &RunScore::NotScored(n.clone()));
        let hero = lines.iter().find(|l| l.starts_with("Score\n")).unwrap_or_else(|| panic!("{lines:?}"));
        assert!(hero.starts_with("Score\n\u{2014}") && hero.contains(&n.short()), "{hero:?}");
    }

    #[test]
    fn falling_repeats_show_the_drift_warning_and_nothing_neutral() {
        let falling = [1.0e9, 0.9e9, 0.8e9, 0.7e9, 0.6e9];
        let live = finished_run(RunStatus::Completed, |s| s.repeats = repeats_of(&falling));
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        let d = store::drift::run_drift(
            &live.workload_id,
            match &live.status {
                LiveStatus::Finished(s) => s,
                LiveStatus::Running => unreachable!(),
            },
            None,
            &analysis::drift::DriftParams::default(),
        );
        let warning = store::drift::drift_warning(&d).expect("a clear fall is a warning");
        assert!(has(&lines, &warning), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Drift") || l.starts_with("No drift")), "{lines:?}");
        // Steady repeats: no warning and no neutral line either.
        let live = finished_run(RunStatus::Completed, |s| s.repeats = repeats_of(&[1.0e9; 5]));
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(!lines.iter().any(|l| l.contains("Throughput fell") || l.contains("drift")), "{lines:?}");
    }

    /// The summed rate every repeat of `bench_live` reports; it must be shown nowhere.
    const SUMMED_RATE: f64 = 123_456_789.0;

    /// A `bench.gpu` run in the given state: three repeats, every part at the reference rate except those in `skip`
    /// (listed as skipped, as the engine does for a part the hardware cannot run). `finish` = false leaves it running.
    fn bench_live(skip: &[&str], finish: bool) -> LiveRun {
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        let mut live = run_with(Vec::new(), false);
        live.workload_id = def.id.to_string();
        live.workload_version = def.version.to_string();
        live.spec = Some(crate::bench_view::bench_spec(def, &Default::default(), 1, ""));
        live.throughput.push(1.0, SUMMED_RATE);
        live.throughput_stats.push(SUMMED_RATE);
        if !finish {
            return live;
        }
        let repeats = (0..3u32)
            .map(|i| {
                let parts: Vec<engine::PartSummary> = def
                    .parts
                    .iter()
                    .filter(|p| !skip.contains(&p.key))
                    .map(|p| {
                        let (id, version, variant) = p.reference;
                        let row = analysis::score::reference_variant(id, version, variant).expect("a reference row");
                        engine::PartSummary { part: p.key.into(), ops: 1, busy_ns: 1, ops_per_sec: row.ops_per_sec }
                    })
                    .collect();
                engine::RepeatSummary {
                    repeat: i,
                    wall_ns: 1,
                    busy_ns: 1,
                    ops: 1,
                    bytes: 0,
                    ops_per_sec: SUMMED_RATE,
                    iterations: 1,
                    errors: 0,
                    parts,
                    skipped_parts: skip.iter().map(|k| k.to_string()).collect(),
                }
            })
            .collect();
        let mut s = summary_of(RunStatus::Completed);
        s.repeats = repeats;
        s.hw_sources = vec!["whea".into()];
        live.apply(&engine::RunEvent::Finished(s));
        live
    }

    /// A run of workload `id` with the GPU channels of `NvmlProvider` (in its order), each with a realistic reading.
    /// The core voltage channel is declared only when `declare_voltage`, and gets the reading `voltage` (none when
    /// None). For "bench.gpu" the run is set up like `bench_live`.
    fn gpu_run(
        id: &str,
        class: workload_api::WorkloadClass,
        voltage: Option<f64>,
        declare_voltage: bool,
        finish: bool,
    ) -> LiveRun {
        let mut channels = vec![
            named("nvml.gpu0_graphics_clock", "GPU0 graphics clock", "MHz", ChannelKind::ClockMhz),
            named("nvml.gpu0_power", "GPU0 power", "W", ChannelKind::PowerW),
            named("nvml.gpu0_temp", "GPU0 temperature", "C", ChannelKind::TemperatureC),
        ];
        if declare_voltage {
            let name = "GPU0 core voltage (driver-reported)";
            channels.push(named("nvml.gpu0_core_voltage", name, "V", ChannelKind::VoltageV));
        }
        channels.push(named("nvml.gpu0_util", "GPU0 utilisation", "%", ChannelKind::Percent));
        let mut live = run_reading(id, class, channels, finish, |_, c, _| match c.id.as_str() {
            "nvml.gpu0_graphics_clock" => Some(2500.0),
            "nvml.gpu0_power" => Some(300.0),
            "nvml.gpu0_temp" => Some(65.0),
            "nvml.gpu0_core_voltage" => voltage,
            _ => Some(99.0),
        });
        if id == "bench.gpu" {
            let def = analysis::bench::bench_def(id).unwrap();
            live.workload_id = def.id.to_string();
            live.workload_version = def.version.to_string();
            live.spec = Some(crate::bench_view::bench_spec(def, &Default::default(), 1, ""));
            live.throughput.push(1.0, SUMMED_RATE);
            live.throughput_stats.push(SUMMED_RATE);
        }
        live
    }

    #[test]
    fn overview_shows_gpu_voltage_for_a_gpu_workload() {
        use workload_api::WorkloadClass::{Cpu, Gpu};
        let pos = |lines: &[String], t: &str| {
            lines.iter().position(|l| l == t).unwrap_or_else(|| panic!("{t}: {lines:?}"))
        };
        for finish in [false, true] {
            let live = gpu_run("gpu.heat", Gpu, Some(0.875), true, finish);
            let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
            assert!(has(&lines, "GPU \u{b7} Voltage"), "{finish}: {lines:?}");
            assert!(has(&lines, "0.875 V"), "{finish}: {lines:?}");
            let (power, voltage, usage) = (
                pos(&lines, "GPU \u{b7} Power"),
                pos(&lines, "GPU \u{b7} Voltage"),
                pos(&lines, "GPU \u{b7} Usage"),
            );
            assert!(power < voltage && voltage < usage, "{finish}: {lines:?}");
        }
        // sys.* loads the GPU too: every provider is relevant.
        let live = gpu_run("sys.power", Cpu, Some(0.875), true, true);
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&lines, "GPU \u{b7} Voltage"), "{lines:?}");
    }

    #[test]
    fn overview_shows_gpu_voltage_for_the_gpu_benchmark() {
        let live = gpu_run("bench.gpu", workload_api::WorkloadClass::Gpu, Some(0.875), true, false);
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&lines, "GPU \u{b7} Voltage"), "{lines:?}");
        assert!(has(&lines, "0.875 V"), "{lines:?}");
    }

    #[test]
    fn overview_has_no_gpu_voltage_for_a_cpu_workload() {
        let live = gpu_run("cpu.clock", workload_api::WorkloadClass::Cpu, Some(0.875), true, true);
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(!lines.iter().any(|l| l.contains("Voltage")), "{lines:?}");
        let table = page_lines(&live, MonitorPage::Table, 1400.0);
        assert!(table.iter().any(|l| l.contains("core voltage")), "{table:?}");
    }

    #[test]
    fn overview_has_no_gpu_voltage_without_the_sensor() {
        let live = gpu_run("gpu.heat", workload_api::WorkloadClass::Gpu, None, false, true);
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(!lines.iter().any(|l| l.contains("Voltage")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.contains("unavailable")), "{lines:?}");
        assert!(has(&lines, "GPU \u{b7} Temperature"), "{lines:?}");
    }

    #[test]
    fn overview_gpu_voltage_without_samples_shows_a_dash_not_zero() {
        let live = gpu_run("gpu.heat", workload_api::WorkloadClass::Gpu, None, true, true);
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&lines, "GPU \u{b7} Voltage"), "{lines:?}");
        assert!(!has(&lines, "0.000 V"), "{lines:?}");
        assert!(!lines.iter().any(|l| l.ends_with(" V")), "{lines:?}");
    }

    #[test]
    fn glance_group_takes_gpu_voltage_but_not_cpu_or_synthetic_voltage() {
        let d = [
            named("nvml.gpu0_core_voltage", "GPU0 core voltage (driver-reported)", "V", ChannelKind::VoltageV),
            named("amd.core0_vid", "Core 0 VID", "V", ChannelKind::VoltageV),
            named("synthetic.vcore", "Synthetic vcore", "V", ChannelKind::VoltageV),
        ];
        let all = groups(&d);
        assert_eq!(all.len(), 3, "{all:?}");
        let glance: Vec<&str> = all.iter().filter(|g| glance_group(g)).map(|g| g.provider.as_str()).collect();
        assert_eq!(glance, ["nvml"], "{all:?}");
    }

    fn bench_header(live: &LiveRun) -> Vec<String> {
        let overall = live.score().unwrap_or(RunScore::NotScored(store::score::NotScored::Incomplete));
        header_lines(live, &overall)
    }

    #[test]
    fn a_finished_benchmark_shows_headline_tiles_overall_and_parts_but_no_throughput() {
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        let live = bench_live(&[], true);
        assert!(passed(&live));
        let lines = bench_header(&live);
        for g in def.groups {
            assert!(
                lines.iter().any(|l| l.starts_with(&format!("{}\n", g.name)) && l.chars().any(|c| c.is_ascii_digit())),
                "{} in {lines:?}",
                g.name
            );
        }
        assert!(lines.iter().any(|l| l.starts_with("Overall\n")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Throughput\n") || l.starts_with("Score\n")), "{lines:?}");
        // The parts grid: its header and one row per part.
        for h in ["Part", "Result", "Score"] {
            assert!(has(&lines, h), "{h} in {lines:?}");
        }
        for p in def.parts {
            assert!(has(&lines, p.name), "{} in {lines:?}", p.name);
        }
        assert!(!has(&lines, store::score::BENCH_NOT_SUPPORTED), "{lines:?}");
    }

    #[test]
    fn a_benchmark_with_one_part_the_hardware_cannot_run_reads_not_supported_for_that_part_only() {
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        let live = bench_live(&["ray"], true);
        let lines = bench_header(&live);
        let ray = def.parts.iter().find(|p| p.key == "ray").unwrap();
        let group = def.groups.iter().find(|g| g.parts.contains(&"ray")).unwrap();
        assert!(tile_has(&lines, group.name, store::score::NOT_SUPPORTED), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Overall\n")), "no overall when a part is missing: {lines:?}");
        assert!(has(&lines, ray.name) && has(&lines, store::score::NOT_SUPPORTED), "{lines:?}");
        // The other parts still show their rows, and there is no banner while any part ran.
        assert!(def.parts.iter().filter(|p| p.key != "ray").all(|p| has(&lines, p.name)), "{lines:?}");
        assert!(!has(&lines, store::score::BENCH_NOT_SUPPORTED), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Throughput\n")), "{lines:?}");
        assert!(passed(&live), "the other headlines are scored");
    }

    #[test]
    fn a_benchmark_no_part_of_which_runs_is_one_line_and_never_a_pass() {
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        let keys: Vec<&str> = def.parts.iter().map(|p| p.key).collect();
        let live = bench_live(&keys, true);
        assert!(!passed(&live), "it measured nothing, whatever the hardware error check found");
        let lines = bench_header(&live);
        assert_eq!(lines.iter().filter(|l| *l == store::score::BENCH_NOT_SUPPORTED).count(), 1, "{lines:?}");
        assert!(!has(&lines, "Part"), "no parts grid: {lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Throughput\n") || l.starts_with("Overall\n")), "{lines:?}");
        for g in def.groups {
            assert!(!lines.iter().any(|l| l.starts_with(&format!("{}\n", g.name))), "{} in {lines:?}", g.name);
        }
    }

    /// Every text the monitor draws for `live` on every page (and its header), joined.
    fn all_texts(live: &LiveRun) -> Vec<String> {
        let mut all = test_text::rendered_lines(1400.0, |u| header(u, live, live.score().as_ref()));
        for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table, MonitorPage::Log] {
            all.extend(page_lines(live, page, 1400.0));
        }
        all
    }

    #[test]
    fn a_benchmark_monitor_shows_no_summed_rate_on_any_page_running_or_finished() {
        let rate = fmt_rate(SUMMED_RATE, "op");
        assert!(rate.contains("123"), "{rate}");
        for live in [bench_live(&[], false), bench_live(&[], true), bench_live(&["ray"], true)] {
            assert_eq!(live.throughput.len(), 1, "the fixture holds a throughput point");
            let all = all_texts(&live);
            assert!(!all.iter().any(|l| l.contains(&rate)), "{rate} in {all:?}");
            assert!(!all.iter().any(|l| l == "Throughput" || l.starts_with("Throughput\n")), "{all:?}");
            assert!(!all.iter().any(|l| l.contains("FPS") || l == "Waiting for data\u{2026}"), "{all:?}");
        }
    }

    #[test]
    fn the_same_texts_show_the_rate_for_a_workload_that_is_not_a_benchmark() {
        let mut live = finished_run(RunStatus::Completed, |s| {
            s.repeats = repeats_of(&[SUMMED_RATE, SUMMED_RATE]);
            s.hw_sources = vec!["whea".into()];
        });
        live.throughput.push(1.0, SUMMED_RATE);
        live.throughput_stats.push(SUMMED_RATE);
        let rate = live.rate_text(SUMMED_RATE);
        let overview = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&overview, "Throughput"), "the repeats table column: {overview:?}");
        assert!(overview.iter().any(|l| l == &rate), "{rate} in {overview:?}");
        let table = page_lines(&live, MonitorPage::Table, 1400.0);
        assert!(has(&table, "Throughput") && has(&table, "Workload"), "{table:?}");
        assert!(table.iter().any(|l| l == &rate), "{rate} in {table:?}");
        // A workload with a throughput figure shows it in the header (CPU Clock's is on the card, checked above).
        live.workload_id = "cpu.memory".into();
        let header = header_lines(&live, &scored());
        assert!(header.iter().any(|l| l.starts_with("Throughput (mean)\n") && l.contains(&rate)), "{header:?}");
    }

    #[test]
    fn a_finished_benchmark_has_no_repeats_table() {
        for unsupported in [&[][..], &["ray"][..]] {
            let lines = page_lines(&bench_live(unsupported, true), MonitorPage::Overview, 1400.0);
            assert!(!has(&lines, "Repeat"), "{unsupported:?}: {lines:?}");
        }
    }

    #[test]
    fn a_running_benchmark_has_no_throughput_tile() {
        let live = bench_live(&[], false);
        let lines = test_text::rendered_lines(1400.0, |u| header(u, &live, None));
        assert!(has(&lines, "Running") || lines.iter().any(|l| l.starts_with("Status\n")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Throughput\n")), "{lines:?}");
        assert!(!lines.iter().any(|l| l.starts_with("Score\n") || l.starts_with("Overall\n")), "{lines:?}");
    }

    // ---- headline figures ----

    /// Constant readings: the clocks, temperatures and powers every figure test expects.
    fn steady(_: usize, c: &ChannelDesc, _: u64) -> Option<f64> {
        Some(match c.id.as_str() {
            id if id.ends_with("_active_clock") => 4500.0,
            "amd.tctl" => 70.0,
            "amd.package_power" => 95.0,
            "nvml.gpu0_graphics_clock" => 2500.0,
            "nvml.gpu0_mem_clock" => 10_000.0,
            "nvml.gpu0_temp" => 65.0,
            "nvml.gpu0_power" => 300.0,
            _ => 1.0,
        })
    }

    fn gpu_channels() -> Vec<ChannelDesc> {
        use ChannelKind::*;
        vec![
            named("nvml.gpu0_graphics_clock", "GPU0 graphics clock", "MHz", ClockMhz),
            named("nvml.gpu0_mem_clock", "GPU0 memory clock", "MHz", ClockMhz),
            named("nvml.gpu0_temp", "GPU0 temperature", "C", TemperatureC),
            named("nvml.gpu0_power", "GPU0 power", "W", PowerW),
        ]
    }

    /// A stress run of `id` with the `steady` readings and the throughput `rate` of its latest bucket (None = no
    /// bucket yet). `finish` ends it after work that covers every reading, with two repeats.
    fn figure_run(id: &str, channels: Vec<ChannelDesc>, rate: Option<f64>, finish: bool) -> LiveRun {
        let mut live = run_reading(id, workload_api::WorkloadClass::Cpu, channels, false, steady);
        if let Some(r) = rate {
            live.throughput.push(4.0, r);
            live.throughput_stats.push(r);
        }
        if finish {
            live.apply(&engine::RunEvent::Iteration(engine::IterationRecord {
                repeat: 0,
                worker: 0,
                index: 0,
                t_start_ns: 0,
                duration_ns: 4_500_000_000,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: None,
            }));
            let mut s = summary_of(RunStatus::Completed);
            s.repeats = repeats_of(&[1.0e9, 1.2e9]);
            live.apply(&engine::RunEvent::Finished(s));
        }
        live
    }

    fn live_header(live: &LiveRun) -> Vec<String> {
        test_text::rendered_lines(1400.0, |u| header(u, live, live.score().as_ref()))
    }

    /// The text of the tile with this caption (everything after its first line).
    fn tile_text<'a>(lines: &'a [String], caption: &str) -> Option<&'a str> {
        lines.iter().find_map(|l| l.strip_prefix(&format!("{caption}\n")))
    }

    /// The tile with this caption shows exactly `expected`.
    fn tile_is(lines: &[String], caption: &str, expected: String) {
        assert_eq!(tile_text(lines, caption), Some(expected.as_str()), "{caption}: {lines:?}");
    }

    fn fig_text(kind: crate::figures::FigureKind, v: f64) -> String {
        crate::figures::format_value(kind, v, "op")
    }

    #[test]
    fn heat_and_stability_workloads_keep_their_throughput_off_the_headline() {
        let cpu = amd_channels();
        for (id, channels, tiles) in [
            ("cpu.heat", cpu.clone(), 3),
            ("mem.stability", cpu, 2),
            ("gpu.heat", gpu_channels(), 4),
            ("gpu.vram", gpu_channels(), 4),
        ] {
            for finish in [false, true] {
                let live = figure_run(id, channels.clone(), Some(2.0e9), finish);
                let header = live_header(&live);
                // Positive control: the sensor tiles of the same render are there.
                let figure = |l: &&String| ["(now)\n", "(peak)\n", "(avg)\n"].iter().any(|q| l.contains(q));
                let sensor_tiles = header.iter().filter(figure).count();
                assert_eq!(sensor_tiles, tiles, "{id} finished={finish}: {header:?}");
                assert!(!header.iter().any(|l| l.starts_with("Throughput")), "{id} finished={finish}: {header:?}");
                let overview = page_lines(&live, MonitorPage::Overview, 1400.0);
                let line = if finish { "Throughput (mean): " } else { "Throughput (now): " };
                assert!(overview.iter().any(|l| l.starts_with(line)), "{id} finished={finish}: {overview:?}");
            }
        }
        // Control: a workload with a throughput figure shows it in the header and not on the card.
        let live = figure_run("cpu.memory", amd_channels(), Some(2.0e9), false);
        assert!(has_tile(&live_header(&live), "Throughput (now)"));
        let overview = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&overview, "Throughput") && !overview.iter().any(|l| l.starts_with("Throughput (now): ")));
    }

    #[test]
    fn a_cpu_memory_run_shows_throughput_clock_temperature_and_power() {
        use crate::figures::FigureKind::*;
        let live = figure_run("cpu.memory", amd_channels(), Some(2.0e9), false);
        let header = live_header(&live);
        tile_is(&header, "Throughput (now)", fig_text(Throughput, 2.0e9));
        tile_is(&header, "CPU active clock (now)", fig_text(CpuClock, 4500.0));
        tile_is(&header, "CPU temperature (now)", fig_text(CpuTemp, 70.0));
        tile_is(&header, "CPU package power (now)", fig_text(CpuPower, 95.0));
    }

    #[test]
    fn a_gpu_run_shows_six_tiles_with_fps_where_frames_are_rendered() {
        use crate::figures::FigureKind::*;
        let mut live = figure_run("gpu.mixed", gpu_channels(), Some(2_073_600.0 * 60.0), false);
        live.resolved_params = serde_json::json!({"width": 1920, "height": 1080});
        let header = live_header(&live);
        let want = [
            ("Throughput (now)", fig_text(Throughput, 2_073_600.0 * 60.0)),
            ("FPS (now)", fig_text(Fps, 60.0)),
            ("GPU clock (now)", fig_text(GpuClock, 2500.0)),
            ("VRAM clock (now)", fig_text(VramClock, 10_000.0)),
            ("GPU temperature (now)", fig_text(GpuTemp, 65.0)),
            ("GPU power (now)", fig_text(GpuPower, 300.0)),
        ];
        for (caption, text) in &want {
            assert_eq!(tile_text(&header, caption), Some(text.as_str()), "{caption}: {header:?}");
        }
        assert_eq!(header.iter().filter(|l| l.contains("(now)\n")).count(), 6, "{header:?}");
        // gpu.raster has the same set; its FPS needs the scene size, so without it the tile reads a dash.
        let live = figure_run("gpu.raster", gpu_channels(), Some(1.0e6), false);
        let header = live_header(&live);
        assert_eq!(tile_text(&header, "FPS (now)"), Some("\u{2014}"), "{header:?}");
        assert_eq!(header.iter().filter(|l| l.contains("(now)\n")).count(), 6, "{header:?}");
    }

    #[test]
    fn memory_bandwidth_and_storage_runs_show_their_sets() {
        use crate::figures::FigureKind::*;
        let live = figure_run("mem.bandwidth", amd_channels(), Some(2.0e9), false);
        let header = live_header(&live);
        for c in ["Throughput (now)", "CPU temperature (now)", "CPU package power (now)"] {
            assert!(has_tile(&header, c), "{c}: {header:?}");
        }
        assert_eq!(header.iter().filter(|l| l.contains("(now)\n")).count(), 3, "{header:?}");
        assert!(!has_tile(&header, "CPU active clock (now)"), "{header:?}");
        // Storage: the throughput and the drive temperature the iterations report.
        let mut live = figure_run("storage.throughput", Vec::new(), Some(2.0e9), false);
        let iteration = |t: f64| {
            engine::RunEvent::Iteration(engine::IterationRecord {
                repeat: 0,
                worker: 0,
                index: 0,
                t_start_ns: 0,
                duration_ns: 1,
                ops: 1,
                bytes: 0,
                extra: vec![workload_api::Metric { name: "result.nvme_temp_c".into(), unit: "C".into(), value: t }],
                lp: None,
            })
        };
        let header = live_header(&live);
        assert_eq!(tile_text(&header, "Drive temperature (now)"), Some("not available"), "no reading yet: {header:?}");
        live.apply(&iteration(41.0));
        live.apply(&iteration(44.0));
        let header = live_header(&live);
        tile_is(&header, "Drive temperature (now)", fig_text(DriveTemp, 44.0));
        assert!(has_tile(&header, "Throughput (now)"), "{header:?}");
        assert_eq!(header.iter().filter(|l| l.contains("(now)\n")).count(), 2, "{header:?}");
    }

    #[test]
    fn sys_power_shows_power_figures_and_keeps_the_rate_on_the_overview() {
        use crate::figures::FigureKind::*;
        let mut channels = amd_channels();
        channels.extend(gpu_channels());
        let live = figure_run("sys.power", channels.clone(), Some(2.0e9), false);
        let header = live_header(&live);
        tile_is(&header, "CPU + GPU power (now)", fig_text(CpuGpuPower, 395.0));
        tile_is(&header, "CPU package power (now)", fig_text(CpuPower, 95.0));
        tile_is(&header, "GPU power (now)", fig_text(GpuPower, 300.0));
        assert!(!header.iter().any(|l| l.starts_with("Throughput")), "{header:?}");
        let overview = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&overview, &format!("Throughput (now): {}", live.rate_text(2.0e9))), "{overview:?}");
        // Finished: averages over the work, and the mean on the Overview.
        let live = figure_run("sys.power", channels, Some(2.0e9), true);
        let header = live_header(&live);
        for c in ["CPU + GPU power (avg)", "CPU package power (avg)", "GPU power (avg)"] {
            assert!(has_tile(&header, c), "{c}: {header:?}");
        }
        tile_is(&header, "CPU + GPU power (avg)", fig_text(CpuGpuPower, 395.0));
        assert!(!header.iter().any(|l| l.starts_with("Throughput")), "{header:?}");
        let overview = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(overview.iter().any(|l| l.starts_with("Throughput (mean): ")), "{overview:?}");
    }

    #[test]
    fn a_missing_sensor_reads_not_available_never_zero() {
        use crate::figures::FigureKind::*;
        for finish in [false, true] {
            let live = figure_run("cpu.heat", Vec::new(), None, finish);
            let header = live_header(&live);
            let q = if finish { ["avg", "peak", "avg"] } else { ["now", "now", "now"] };
            for (label, q) in ["CPU active clock", "CPU temperature", "CPU package power"].iter().zip(q) {
                let caption = format!("{label} ({q})");
                assert_eq!(tile_text(&header, &caption), Some("not available"), "{caption}: {header:?}");
            }
            let zeros = [
                fig_text(CpuClock, 0.0),
                fig_text(CpuTemp, 0.0),
                fig_text(CpuPower, 0.0),
                "0".to_string(),
                "0 W".to_string(),
                "0 MHz".to_string(),
                "0 \u{b0}C".to_string(),
            ];
            let values: Vec<&str> = header.iter().filter_map(|l| l.split_once('\n')).map(|(_, v)| v).collect();
            assert!(values.contains(&"not available"), "{header:?}");
            for z in &zeros {
                // Errors (and, finished, nothing else) legitimately read "0"; no figure tile may.
                let figure_zero = header.iter().any(|l| {
                    let caption = l.split('\n').next().unwrap_or_default();
                    caption.starts_with("CPU ") && l.split_once('\n').is_some_and(|(_, v)| v == z)
                });
                assert!(!figure_zero, "{z}: {header:?}");
            }
        }
    }

    #[test]
    fn a_throughput_without_a_bucket_reads_a_dash_but_a_missing_sensor_reads_not_available() {
        let mut channels = amd_channels();
        channels.retain(|c| c.id != "amd.tctl");
        let live = figure_run("cpu.memory", channels, None, false);
        let header = live_header(&live);
        assert_eq!(tile_text(&header, "Throughput (now)"), Some("\u{2014}"), "{header:?}");
        let throughput = header.iter().find(|l| l.starts_with("Throughput (now)\n")).unwrap();
        assert!(!throughput.contains("not available"), "{throughput:?}");
        // Positive control from the same render.
        assert_eq!(tile_text(&header, "CPU temperature (now)"), Some("not available"), "{header:?}");
    }

    #[test]
    fn a_plugin_workload_has_one_throughput_tile() {
        let mut live = figure_run("cpu.acme.demo", amd_channels(), Some(2.0e9), false);
        live.ops_unit = "words".into();
        let header = live_header(&live);
        assert_eq!(tile_text(&header, "Throughput (now)"), Some(fmt_rate(2.0e9, "words").as_str()), "{header:?}");
        assert_eq!(header.iter().filter(|l| l.contains("(now)\n")).count(), 1, "{header:?}");
        // Its throughput is in the set, so the card has no extra line.
        let overview = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&overview, "Throughput") && !overview.iter().any(|l| l.starts_with("Throughput (now): ")));
    }

    #[test]
    fn a_finished_scored_run_shows_the_score_and_the_figures() {
        use crate::figures::FigureKind::*;
        let live = figure_run("cpu.memory", amd_channels(), Some(2.0e9), true);
        let lines = header_lines(&live, &scored());
        assert!(has_tile(&lines, "Score"), "{lines:?}");
        let mean = tile_text(&lines, "Throughput (mean)").unwrap_or_else(|| panic!("{lines:?}"));
        assert!(mean.contains('\u{b1}'), "{mean:?}");
        tile_is(&lines, "CPU temperature (peak)", fig_text(CpuTemp, 70.0));
        tile_is(&lines, "CPU package power (avg)", fig_text(CpuPower, 95.0));
        tile_is(&lines, "CPU active clock (avg)", fig_text(CpuClock, 4500.0));
    }

    #[test]
    fn a_finished_not_scored_run_has_no_score_tile_and_keeps_its_figures() {
        use store::score::NotScored;
        for id in ["gpu.heat", "mem.stability"] {
            let channels = if id == "gpu.heat" { gpu_channels() } else { amd_channels() };
            let live = figure_run(id, channels, Some(2.0e9), true);
            let lines = header_lines(&live, &RunScore::NotScored(NotScored::NotABenchmark));
            assert!(has_tile(&lines, "Status"), "{id}: {lines:?}");
            assert!(!has_tile(&lines, "Score"), "{id}: {lines:?}");
            let any = |q: &str| lines.iter().any(|l| l.contains(q));
            assert!(any("(peak)\n") && any("(avg)\n"), "{id}: {lines:?}");
        }
    }

    #[test]
    fn a_benchmark_header_draws_no_figure_tile() {
        let live = bench_live(&[], false);
        let lines = live_header(&live);
        assert!(has_tile(&lines, "Status"), "{lines:?}");
        let figure = |l: &String| ["(now)\n", "(mean)\n", "(peak)\n"].iter().any(|q| l.contains(q));
        assert!(!lines.iter().any(figure), "{lines:?}");
    }

    #[test]
    fn a_benchmark_follows_the_sensors_of_the_family_it_measures() {
        let cpu: &[&str] = &["amd", "intel", "synthetic"];
        let gpu: &[&str] = &["nvml", "synthetic"];
        // Whatever class the composite workload reports, the id decides.
        for class in [None, Some(WorkloadClass::Cpu), Some(WorkloadClass::Memory)] {
            assert_eq!(relevant_providers(class, "bench.gpu"), Some(gpu), "{class:?}");
        }
        for id in ["bench.cpu", "bench.memory", "bench.storage"] {
            assert_eq!(relevant_providers(None, id), Some(cpu), "{id}");
        }
        // A workload that is not a benchmark still uses the class it is given.
        assert_eq!(relevant_providers(Some(WorkloadClass::Gpu), "gpu.rt"), Some(gpu));
        assert_eq!(relevant_providers(None, "gpu.rt"), None);
    }

    #[test]
    fn a_benchmark_progress_clock_stops_at_its_nominal_length() {
        use telemetry::Reading;
        let mut live = populated(false);
        let def = analysis::bench::bench_def("bench.gpu").unwrap();
        live.spec = Some(crate::bench_view::bench_spec(def, &Default::default(), 1, ""));
        assert_eq!(progress_text(&live).unwrap().1, "0:04 of ~5:00");
        // Past the plan (preparation is not in the nominal length): the clock stays at the plan.
        live.apply(&engine::RunEvent::Telemetry {
            t_ns: 400_000_000_000,
            readings: vec![Reading { channel: "amd.core0_clock".into(), value: 3000.0 }],
        });
        let (frac, text) = progress_text(&live).unwrap();
        assert_eq!(text, "5:00 of ~5:00");
        assert!((frac - 1.0).abs() < 1e-6);
        // A stress run keeps its real elapsed time.
        let mut stress = populated(false);
        stress.apply(&engine::RunEvent::Telemetry {
            t_ns: 40_000_000_000,
            readings: vec![Reading { channel: "amd.core0_clock".into(), value: 3000.0 }],
        });
        assert_eq!(progress_text(&stress).unwrap().1, "0:40 of ~0:30");
    }

    #[test]
    fn glance_kinds_are_clock_temperature_power_and_usage() {
        use ChannelKind::*;
        for k in [ClockMhz, EffectiveClockMhz, TemperatureC, PowerW, Percent] {
            assert!(glance_kind(k), "{k:?}");
        }
        for k in [VoltageV, Counter, Other] {
            assert!(!glance_kind(k), "{k:?}");
        }
    }

    #[test]
    fn overview_usage_rows_leave_out_fan_and_vram_used() {
        let d: Vec<ChannelDesc> = [
            ("util", "utilisation"),
            ("mem_util", "memory-controller utilisation"),
            ("vram_used", "VRAM used"),
            ("fan", "fan"),
        ]
        .into_iter()
        .map(|(id, name)| named(&format!("nvml.gpu0_{id}"), &format!("GPU0 {name}"), "%", ChannelKind::Percent))
        .collect();
        let all = groups(&d);
        let glance: Vec<String> = all.iter().filter(|g| glance_group(g)).map(|g| g.title.clone()).collect();
        let graphs: Vec<String> = all.iter().filter(|g| g.graph).map(|g| g.title.clone()).collect();
        for t in ["GPU \u{b7} Usage", "GPU \u{b7} Memory controller usage"] {
            assert!(glance.contains(&t.to_string()), "{t}: {glance:?}");
        }
        for t in ["GPU \u{b7} VRAM used", "GPU \u{b7} Fan"] {
            assert!(!glance.contains(&t.to_string()), "{t}: {glance:?}");
        }
        for t in ["GPU \u{b7} Usage", "GPU \u{b7} Memory controller usage", "GPU \u{b7} VRAM used", "GPU \u{b7} Fan"] {
            assert!(graphs.contains(&t.to_string()), "{t}: {graphs:?}");
        }
    }

    #[test]
    fn overview_summary_has_no_cpu_voltage_or_current_rows_but_the_table_has() {
        let channels = vec![
            ch("amd.core0_clock", "MHz", ChannelKind::ClockMhz),
            ch("amd.tctl", "C", ChannelKind::TemperatureC),
            ch("amd.package_power", "W", ChannelKind::PowerW),
            ch("amd.core0_vid", "V", ChannelKind::VoltageV),
            ch("nvml.gpu0_current", "A", ChannelKind::Other),
        ];
        let live = run_with(channels, false);
        let overview = page_lines(&live, MonitorPage::Overview, 1400.0);
        for t in ["CPU \u{b7} Clock", "CPU \u{b7} Temperature", "CPU \u{b7} Power"] {
            assert!(has(&overview, t), "{t}: {overview:?}");
        }
        assert!(!overview.iter().any(|l| l.contains("Voltage") || l.contains("Current")), "{overview:?}");
        for page in [MonitorPage::Table, MonitorPage::Graphs] {
            let lines = page_lines(&live, page, 1400.0);
            assert!(lines.iter().any(|l| l.contains("Voltage")), "{page:?}: {lines:?}");
        }
    }

    #[test]
    fn a_memory_budget_failure_reads_as_one_short_sentence() {
        let msg = "Not enough memory: this run needs 8.0 GiB, 2.0 GiB more than the 6.0 GiB it may use (75% of RAM).";
        let err = workload_api::WlError::new(workload_api::ErrorKind::Resource, msg);
        let live = finished_run(RunStatus::Failed, |s| s.failure = Some(err.clone()));
        let lines = page_lines(&live, MonitorPage::Overview, 1400.0);
        assert!(has(&lines, "Not enough memory: needs 8.0 GiB, limit 6.0 GiB"), "{lines:?}");
        let stale = |l: &String| l.contains("Failure:") || l.contains("Resource:") || l.contains("75%");
        assert!(!lines.iter().any(stale), "{lines:?}");
    }

    // ---- one block per hardware part ----

    fn mixed_channels() -> Vec<ChannelDesc> {
        let mut channels = amd_channels();
        for (k, g) in gpu_channels().into_iter().enumerate() {
            channels.insert(2 + 3 * k, g);
        }
        channels
    }

    #[test]
    fn part_of_maps_providers_to_parts() {
        for p in ["amd", "intel", "synthetic"] {
            assert_eq!(part_of(p), Part::Cpu, "{p}");
        }
        assert_eq!(part_of("nvml"), Part::Gpu);
        assert_eq!(part_of("plugin"), Part::Other);
        assert_eq!(part_of(""), Part::Other);
        let labels = [Part::Cpu, Part::Gpu, Part::Other].map(part_label);
        assert_eq!(labels, ["CPU", "GPU", "Other hardware"]);
        assert!(Part::Cpu < Part::Gpu && Part::Gpu < Part::Other);
    }

    #[test]
    fn sort_by_part_is_stable_and_puts_the_cpu_first() {
        let channels = mixed_channels();
        let all = groups(&channels);
        // Control: chart_groups itself interleaves the two parts (clocks of both, then temperatures of both, ...).
        let first_gpu = all.iter().position(|g| part_of(&g.provider) == Part::Gpu).unwrap();
        assert!(all[first_gpu..].iter().any(|g| part_of(&g.provider) == Part::Cpu), "not interleaved");
        let mut sorted = groups(&channels);
        sort_by_part(&mut sorted);
        let last_cpu = sorted.iter().rposition(|g| part_of(&g.provider) == Part::Cpu).unwrap();
        let first_gpu = sorted.iter().position(|g| part_of(&g.provider) == Part::Gpu).unwrap();
        assert!(last_cpu < first_gpu, "CPU groups do not all come first");
        assert_eq!(all.len(), sorted.len());
        for part in [Part::Cpu, Part::Gpu] {
            let ids = |l: &[ChartGroup]| -> Vec<String> {
                l.iter().filter(|g| part_of(&g.provider) == part).map(|g| g.id.clone()).collect()
            };
            assert!(!ids(&all).is_empty(), "{part:?}");
            assert_eq!(ids(&all), ids(&sorted), "{part:?}");
        }
    }

    #[test]
    fn part_runs_are_the_consecutive_parts() {
        use Part::*;
        let runs = |p: &[Part]| part_runs(p.iter().copied());
        assert_eq!(runs(&[]), vec![]);
        assert_eq!(runs(&[Cpu, Cpu, Cpu]), vec![(Cpu, 0..3)]);
        assert_eq!(runs(&[Cpu, Cpu, Gpu]), vec![(Cpu, 0..2), (Gpu, 2..3)]);
        assert_eq!(runs(&[Cpu, Gpu, Gpu, Other]), vec![(Cpu, 0..1), (Gpu, 1..3), (Other, 3..4)]);
        assert_eq!(runs(&[Other]), vec![(Other, 0..1)]);
    }

    /// The part headings and the sensor titles ("CPU \u{b7} ..." / "GPU \u{b7} ...") of a page, in paint order.
    fn part_lines(lines: &[String]) -> Vec<String> {
        let sensor = |l: &str| l.starts_with("CPU \u{b7} ") || l.starts_with("GPU \u{b7} ");
        lines.iter().filter(|l| *l == "CPU" || *l == "GPU" || sensor(l)).cloned().collect()
    }

    /// Checks a page of a mixed run: the heading "CPU", then only CPU titles, then the heading "GPU", then only GPU
    /// titles; each heading once, and both parts have at least two titles (positive control).
    fn assert_two_blocks(lines: &[String]) -> (Vec<String>, Vec<String>) {
        let all = part_lines(lines);
        assert_eq!(all.iter().filter(|l| *l == "CPU").count(), 1, "{all:?}");
        assert_eq!(all.iter().filter(|l| *l == "GPU").count(), 1, "{all:?}");
        assert_eq!(all[0], "CPU", "{all:?}");
        let gpu = all.iter().position(|l| l == "GPU").unwrap();
        let (cpu_titles, gpu_titles) = (all[1..gpu].to_vec(), all[gpu + 1..].to_vec());
        assert!(cpu_titles.len() >= 2 && gpu_titles.len() >= 2, "{all:?}");
        assert!(cpu_titles.iter().all(|t| t.starts_with("CPU \u{b7} ")), "{all:?}");
        assert!(gpu_titles.iter().all(|t| t.starts_with("GPU \u{b7} ")), "{all:?}");
        (cpu_titles, gpu_titles)
    }

    /// The titles a one-part page shows, in the order of the sensors' groups.
    fn expected_titles(page: MonitorPage, channels: &[ChannelDesc]) -> Vec<String> {
        let all = groups(channels);
        match page {
            MonitorPage::Overview => all.into_iter().filter(glance_group).map(|g| g.title).collect(),
            MonitorPage::Graphs => all.into_iter().filter(|g| g.graph).map(|g| g.title).collect(),
            _ => {
                let mut seen: Vec<String> = Vec::new();
                for g in all {
                    if !seen.contains(&g.bucket) {
                        seen.push(g.bucket);
                    }
                }
                let all = groups(channels);
                seen.iter().map(|b| all.iter().find(|g| &g.bucket == b).unwrap().bucket_title.clone()).collect()
            }
        }
    }

    /// Graphs lines come column by column; one column keeps the group order.
    fn part_page(live: &LiveRun, page: MonitorPage) -> Vec<String> {
        page_lines(live, page, if page == MonitorPage::Graphs { 600.0 } else { 1400.0 })
    }

    #[test]
    fn a_run_with_cpu_and_gpu_sensors_shows_one_block_per_part_on_every_page() {
        let live = run_as("sys.power", workload_api::WorkloadClass::Cpu, mixed_channels(), false);
        let want = |page: MonitorPage, part: Part| -> Vec<String> {
            let mut g = groups(&mixed_channels());
            sort_by_part(&mut g);
            g.retain(|g| part_of(&g.provider) == part);
            match page {
                MonitorPage::Overview => g.into_iter().filter(glance_group).map(|g| g.title).collect(),
                MonitorPage::Graphs => g.into_iter().filter(|g| g.graph).map(|g| g.title).collect(),
                _ => {
                    let (mut seen, mut titles) = (Vec::new(), Vec::new());
                    for g in g {
                        if !seen.contains(&g.bucket) {
                            seen.push(g.bucket);
                            titles.push(g.bucket_title);
                        }
                    }
                    titles
                }
            }
        };
        for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table] {
            let lines = part_page(&live, page);
            let (cpu, gpu) = assert_two_blocks(&lines);
            // Inside a block the order is the one chart_groups gave.
            assert_eq!(cpu, want(page, Part::Cpu), "{page:?}");
            assert_eq!(gpu, want(page, Part::Gpu), "{page:?}");
            if page == MonitorPage::Overview {
                // The column header appears once, above both blocks.
                for h in ["Sensor", "Now", "Peak"] {
                    assert_eq!(lines.iter().filter(|l| *l == h).count(), 1, "{h}: {lines:?}");
                }
                let at = |t: &str| lines.iter().position(|l| l == t).unwrap();
                assert!(at("Sensor") < at("CPU"), "{lines:?}");
            }
            if page == MonitorPage::Table {
                let at = |t: &str| lines.iter().position(|l| l == t).unwrap();
                assert!(at("Workload") < at("CPU"), "{lines:?}");
            }
        }
    }

    #[test]
    fn a_run_with_one_part_shows_no_part_heading_and_today_s_order() {
        for (id, class, channels) in [
            ("cpu.heat", workload_api::WorkloadClass::Cpu, amd_channels()),
            ("gpu.heat", workload_api::WorkloadClass::Gpu, gpu_channels()),
            ("sys.power", workload_api::WorkloadClass::Cpu, amd_channels()),
            ("sys.power", workload_api::WorkloadClass::Gpu, gpu_channels()),
        ] {
            let live = run_as(id, class, channels.clone(), false);
            for page in [MonitorPage::Overview, MonitorPage::Graphs, MonitorPage::Table] {
                let lines = part_page(&live, page);
                let shown = part_lines(&lines);
                let want = expected_titles(page, &channels);
                // Positive control: the titles of the same render are there, so a heading would have been seen.
                assert!(want.len() >= 2, "{id} {page:?}");
                assert_eq!(shown, want, "{id} {page:?}: {lines:?}");
                assert!(!has(&lines, "CPU") && !has(&lines, "GPU"), "{id} {page:?}: {lines:?}");
                if page == MonitorPage::Table {
                    assert!(has(&lines, "Workload"), "{id}: {lines:?}");
                }
            }
        }
    }

    #[test]
    fn an_unknown_provider_is_a_block_of_its_own_after_the_gpu() {
        let mut g = groups(&[
            ch("plugin.x_clock", "MHz", ChannelKind::ClockMhz),
            ch("nvml.gpu0_temp", "C", ChannelKind::TemperatureC),
            ch("amd.tctl", "C", ChannelKind::TemperatureC),
        ]);
        sort_by_part(&mut g);
        let parts: Vec<Part> = g.iter().map(|g| part_of(&g.provider)).collect();
        let runs = part_runs(parts.into_iter());
        assert_eq!(runs.iter().map(|r| r.0).collect::<Vec<_>>(), [Part::Cpu, Part::Gpu, Part::Other]);
    }

    // ---- the Sensors menu (hidden sensor types) ----

    fn group_with(channels: &[ChannelDesc], kind: ChannelKind, role: &str) -> ChartGroup {
        groups(channels).into_iter().find(|g| g.kind == kind && g.role == role).unwrap_or_else(|| panic!("{role}"))
    }

    const ACTIVE: &str = "cpu/ClockMhz/MHz/active_clock";
    const EFFECTIVE: &str = "cpu/EffectiveClockMhz/MHz/eff_clock";

    #[test]
    fn sensor_keys_name_part_kind_unit_and_role_but_no_provider() {
        let amd = group_with(&amd_channels(), ChannelKind::ClockMhz, "active_clock");
        assert_eq!(sensor_key(&amd), ACTIVE);
        let gpu = group_with(&nvml_channels(), ChannelKind::TemperatureC, "temp");
        assert_eq!(sensor_key(&gpu), "gpu/TemperatureC/C/temp");
        // A group that is not split by role has an empty role.
        let counter = groups(&[ch("amd.stall", "ms", ChannelKind::Counter)]).remove(0);
        assert!(!counter.graph);
        assert_eq!(sensor_key(&counter), "cpu/Counter/ms/");
        let other = groups(&[ch("plugin.x_clock", "MHz", ChannelKind::ClockMhz)]).remove(0);
        assert_eq!(sensor_key(&other), "other/ClockMhz/MHz/x_clock");
        // The same sensor type of an AMD and an Intel CPU has one key.
        let intel = group_with(&intel_channels(), ChannelKind::ClockMhz, "active_clock");
        assert_ne!(amd.provider, intel.provider);
        assert_eq!(sensor_key(&amd), sensor_key(&intel));
    }

    #[test]
    fn hidden_sensors_set_unset_show_all_and_sorted_keys() {
        let mut h = HiddenSensors::default();
        assert!(h.is_empty() && h.keys().is_empty());
        let active = group_with(&amd_channels(), ChannelKind::ClockMhz, "active_clock");
        let temp = group_with(&amd_channels(), ChannelKind::TemperatureC, "tctl");
        assert!(!h.is_hidden(&active));
        h.set_hidden("gpu/PowerW/W/power", true);
        h.set_hidden(ACTIVE, true);
        h.set_hidden(ACTIVE, true);
        assert!(h.is_hidden(&active) && !h.is_hidden(&temp), "{h:?}");
        assert_eq!(h.keys(), [ACTIVE, "gpu/PowerW/W/power"]);
        h.set_hidden(ACTIVE, false);
        assert!(!h.is_hidden(&active) && !h.is_empty());
        assert_eq!(h.keys(), ["gpu/PowerW/W/power"]);
        // Show all removes keys of sensors this run does not have as well.
        h.show_all();
        assert!(h.is_empty() && h.keys().is_empty());
        let from = HiddenSensors::from_keys(["b".to_string(), "a".to_string(), "b".to_string()]);
        assert_eq!(from.keys(), ["a", "b"]);
    }

    fn page_with(live: &LiveRun, page: MonitorPage, hidden: &HiddenSensors) -> Vec<String> {
        let (mut scratch, mut window, mut page, mut hidden) =
            (Vec::new(), WindowChoice::All, page, hidden.clone());
        let width = if page == MonitorPage::Graphs { 600.0 } else { 1400.0 };
        test_text::rendered_lines(width, |u| ui(u, live, &mut page, &mut window, &mut hidden, &mut scratch))
    }

    fn hidden_of(keys: &[&str]) -> HiddenSensors {
        HiddenSensors::from_keys(keys.iter().map(|k| k.to_string()))
    }

    /// The header tiles of a render: the galleys with a caption line.
    fn tiles(lines: &[String]) -> Vec<String> {
        lines.iter().filter(|l| l.contains('\n')).cloned().collect()
    }

    #[test]
    fn a_hidden_type_leaves_the_graphs_and_the_table_but_not_the_overview_or_the_header() {
        let channels = amd_channels();
        let live = figure_run("cpu.clock", channels.clone(), Some(1.0e9), false);
        let active = group_with(&channels, ChannelKind::ClockMhz, "active_clock");
        let requested = group_with(&channels, ChannelKind::ClockMhz, "req_clock");
        let none = HiddenSensors::default();
        let hide = hidden_of(&[ACTIVE]);

        let graphs = page_with(&live, MonitorPage::Graphs, &hide);
        let graphs_all = page_with(&live, MonitorPage::Graphs, &none);
        assert!(has(&graphs_all, &active.title), "{graphs_all:?}");
        assert!(!has(&graphs, &active.title), "{graphs:?}");
        assert!(has(&graphs, &requested.title), "{graphs:?}");

        let table = page_with(&live, MonitorPage::Table, &hide);
        let table_all = page_with(&live, MonitorPage::Table, &none);
        assert!(has(&table_all, "Core 0 active clock") && has(&table_all, "Core 0 requested clock"));
        assert!(!has(&table, "Core 0 active clock"), "{table:?}");
        assert!(has(&table, "Core 0 requested clock") && has(&table, "CPU \u{b7} Clock"), "{table:?}");

        // The Overview and the header ignore the choice.
        let overview = page_with(&live, MonitorPage::Overview, &hide);
        assert!(has(&overview, &active.title), "{overview:?}");
        assert_eq!(overview, page_with(&live, MonitorPage::Overview, &none));
        let header = tiles(&overview);
        assert!(header.iter().any(|t| t.contains("clock")), "{header:?}");
        assert_eq!(header, tiles(&page_with(&live, MonitorPage::Overview, &none)));
        assert_eq!(tiles(&graphs), tiles(&graphs_all));
        assert_eq!(tiles(&table), tiles(&table_all));

        // A type that is alone in its table section takes the section with it.
        let hide = hidden_of(&[EFFECTIVE]);
        let table = page_with(&live, MonitorPage::Table, &hide);
        assert!(has(&table_all, "CPU \u{b7} Effective clock") && has(&table_all, "Core 0 effective clock"));
        assert!(!has(&table, "CPU \u{b7} Effective clock") && !has(&table, "Core 0 effective clock"), "{table:?}");
        assert!(has(&table, "CPU \u{b7} Clock"), "{table:?}");
        assert!(!has(&page_with(&live, MonitorPage::Graphs, &hide), "CPU \u{b7} Effective clock"));
    }

    #[test]
    fn show_all_draws_the_pages_as_if_nothing_was_hidden() {
        let live = run_as("cpu.heat", workload_api::WorkloadClass::Cpu, mixed_channels(), false);
        let mut hidden = hidden_of(&[ACTIVE, EFFECTIVE, "gpu/PowerW/W/power", "cpu/Nothing/x/y"]);
        for page in [MonitorPage::Graphs, MonitorPage::Table] {
            assert_ne!(page_with(&live, page, &hidden), page_with(&live, page, &HiddenSensors::default()));
        }
        hidden.show_all();
        for page in [MonitorPage::Graphs, MonitorPage::Table] {
            assert_eq!(page_with(&live, page, &hidden), page_with(&live, page, &HiddenSensors::default()), "{page:?}");
        }
    }

    #[test]
    fn only_the_active_and_the_effective_clock_leaves_exactly_their_cards_and_sections() {
        let channels = amd_channels();
        let live = run_as("cpu.heat", workload_api::WorkloadClass::Cpu, channels.clone(), false);
        let all = groups(&channels);
        let mut hidden = HiddenSensors::default();
        for (_, key, _) in sensor_entries(&all, &[]) {
            hidden.set_hidden(&key, true);
        }
        hidden.set_hidden(ACTIVE, false);
        hidden.set_hidden(EFFECTIVE, false);
        assert!(hidden.keys().len() >= 4, "{:?}", hidden.keys());
        let cards = |lines: &[String]| -> Vec<String> {
            lines.iter().filter(|l| l.starts_with("CPU \u{b7} ")).cloned().collect()
        };
        let active = group_with(&channels, ChannelKind::ClockMhz, "active_clock");
        let graphs = page_with(&live, MonitorPage::Graphs, &hidden);
        assert_eq!(cards(&graphs), [active.title, "CPU \u{b7} Effective clock".to_string()], "{graphs:?}");
        let table = page_with(&live, MonitorPage::Table, &hidden);
        assert_eq!(cards(&table), ["CPU \u{b7} Clock", "CPU \u{b7} Effective clock"], "{table:?}");
        // The rows of the shown sensors are there, those of the hidden ones are not.
        assert!(has(&table, "Core 0 active clock") && has(&table, "Core 0 effective clock"), "{table:?}");
        assert!(!has(&table, "Core 0 requested clock") && !has(&table, "Package power"), "{table:?}");
    }

    #[test]
    fn hiding_everything_says_so_and_never_promotes_the_other_sensors() {
        // A CPU workload: the GPU sensors are "other" ones.
        let live = run_as("cpu.heat", workload_api::WorkloadClass::Cpu, mixed_channels(), false);
        let entries = sensor_entries(&groups(&mixed_channels()), &[]);
        let all = HiddenSensors::from_keys(entries.iter().map(|e| e.1.clone()));
        let cpu = HiddenSensors::from_keys(entries.iter().filter(|e| e.0 == Part::Cpu).map(|e| e.1.clone()));
        let other_header = |l: &[String]| l.iter().any(|t| t.starts_with("Other sensors ("));
        let gpu_card = |l: &[String]| l.iter().any(|t| t.starts_with("GPU \u{b7} "));
        for page in [MonitorPage::Graphs, MonitorPage::Table] {
            // Control: nothing hidden has the header (collapsed, so no GPU titles) and no weak line.
            let shown = page_with(&live, page, &HiddenSensors::default());
            assert!(other_header(&shown) && !gpu_card(&shown) && !has(&shown, ALL_HIDDEN), "{page:?}: {shown:?}");
            assert!(has(&shown, "CPU \u{b7} Effective clock"), "{page:?}: {shown:?}");

            let lines = page_with(&live, page, &all);
            assert!(has(&lines, ALL_HIDDEN), "{page:?}: {lines:?}");
            assert!(!other_header(&lines) && !gpu_card(&lines), "{page:?}: {lines:?}");
            assert!(!has(&lines, "Nothing to graph") && !has(&lines, "CPU \u{b7} Effective clock"), "{lines:?}");
            if page == MonitorPage::Table {
                assert!(has(&lines, "Workload") && has(&lines, "Throughput"), "{lines:?}");
            }

            // Only the relevant (CPU) types hidden: the GPU types stay under their collapsed header.
            let lines = page_with(&live, page, &cpu);
            assert!(has(&lines, ALL_HIDDEN) && other_header(&lines), "{page:?}: {lines:?}");
            assert!(!gpu_card(&lines) && !has(&lines, "Nothing to graph"), "{page:?}: {lines:?}");
        }
        // A run with nothing to graph keeps its own line.
        let stall = vec![ch("amd.stall", "ms", ChannelKind::Counter)];
        let live = run_as("cpu.heat", workload_api::WorkloadClass::Cpu, stall, false);
        let lines = page_with(&live, MonitorPage::Graphs, &HiddenSensors::default());
        assert!(has(&lines, "Nothing to graph") && !has(&lines, ALL_HIDDEN), "{lines:?}");
    }

    #[test]
    fn hiding_every_gpu_type_of_a_mixed_run_leaves_one_part_without_headings() {
        let live = run_as("sys.power", workload_api::WorkloadClass::Cpu, mixed_channels(), false);
        let entries = sensor_entries(&groups(&mixed_channels()), &[]);
        let gpu = HiddenSensors::from_keys(entries.iter().filter(|e| e.0 == Part::Gpu).map(|e| e.1.clone()));
        assert!(entries.iter().any(|e| e.0 == Part::Gpu));
        for page in [MonitorPage::Graphs, MonitorPage::Table] {
            // Control: both headings with nothing hidden.
            let lines = part_page(&live, page);
            assert!(has(&lines, "CPU") && has(&lines, "GPU"), "{page:?}: {lines:?}");
            let lines = page_with(&live, page, &gpu);
            assert!(!has(&lines, "CPU") && !has(&lines, "GPU"), "{page:?}: {lines:?}");
            let shown = part_lines(&lines);
            assert!(shown.len() >= 2 && shown.iter().all(|t| t.starts_with("CPU \u{b7} ")), "{page:?}: {lines:?}");
        }
    }

    #[test]
    fn the_sensors_menu_lists_every_type_once_by_part_and_counts_hidden_ones_of_the_run() {
        let channels = mixed_channels();
        let all = groups(&channels);
        let entries = sensor_entries(&all, &[]);
        // Distinct keys, parts in order, titles of the first group with the key.
        let mut keys: Vec<String> = all.iter().map(sensor_key).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(entries.len(), keys.len());
        assert!(entries.windows(2).all(|w| w[0].0 <= w[1].0));
        let mut hidden = hidden_of(&[ACTIVE]);
        let lines = test_text::rendered_lines(500.0, |u| sensor_menu_body(u, &entries, &mut hidden));
        for t in ["Show all", "Hide all", "CPU", "GPU"] {
            assert_eq!(lines.iter().filter(|l| *l == t).count(), 1, "{t}: {lines:?}");
        }
        let active = group_with(&channels, ChannelKind::ClockMhz, "active_clock");
        assert!(entries.len() >= 6);
        for (_, key, title) in &entries {
            let first = all.iter().find(|g| &sensor_key(g) == key).unwrap();
            assert_eq!(&first.title, title);
            assert_eq!(lines.iter().filter(|l| *l == title).count(), 1, "{title}: {lines:?}");
        }
        assert!(has(&lines, &active.title));
        // One part: no part labels.
        let cpu: Vec<_> = entries.iter().filter(|e| e.0 == Part::Cpu).cloned().collect();
        let lines = test_text::rendered_lines(500.0, |u| sensor_menu_body(u, &cpu, &mut hidden));
        assert!(has(&lines, "Show all") && has(&lines, &active.title), "{lines:?}");
        assert!(!has(&lines, "CPU") && !has(&lines, "GPU"), "{lines:?}");

        // The button text counts the hidden types the run has; a key it does not have is not counted.
        let live = run_as("cpu.heat", workload_api::WorkloadClass::Cpu, amd_channels(), false);
        for page in [MonitorPage::Graphs, MonitorPage::Table] {
            let lines = page_with(&live, page, &HiddenSensors::default());
            assert!(has(&lines, "Sensors") && !lines.iter().any(|l| l.contains("hidden")), "{page:?}: {lines:?}");
            let lines = page_with(&live, page, &hidden_of(&[ACTIVE, EFFECTIVE, "gpu/PowerW/W/power"]));
            assert!(has(&lines, "Sensors (2 hidden)") && !has(&lines, "Sensors"), "{page:?}: {lines:?}");
        }
        // No menu on the Overview and the Log, nor for a run without sensors.
        for page in [MonitorPage::Overview, MonitorPage::Log] {
            let lines = page_with(&live, page, &HiddenSensors::default());
            assert!(has(&lines, "Overview") && !lines.iter().any(|l| l.starts_with("Sensors")), "{page:?}: {lines:?}");
        }
        let bare = run_as("cpu.heat", workload_api::WorkloadClass::Cpu, Vec::new(), false);
        let lines = page_with(&bare, MonitorPage::Graphs, &HiddenSensors::default());
        assert!(has(&lines, "Graphs") && !lines.iter().any(|l| l.starts_with("Sensors")), "{lines:?}");
    }

    /// Clicking the Sensors button opens the menu, ticking a box hides that type and keeps the menu open, and a click
    /// outside closes it.
    #[test]
    fn the_sensors_menu_opens_stays_open_while_ticking_and_closes_outside() {
        fn texts(out: &egui::FullOutput) -> Vec<(String, egui::Rect)> {
            fn walk(shape: &egui::Shape, out: &mut Vec<(String, egui::Rect)>) {
                match shape {
                    egui::Shape::Text(t) => {
                        out.push((t.galley.text().to_string(), t.galley.rect.translate(t.pos.to_vec2())));
                    }
                    egui::Shape::Vec(v) => v.iter().for_each(|s| walk(s, out)),
                    _ => {}
                }
            }
            let mut found = Vec::new();
            out.shapes.iter().for_each(|c| walk(&c.shape, &mut found));
            found
        }
        let live = run_as("cpu.heat", workload_api::WorkloadClass::Cpu, amd_channels(), false);
        let ctx = egui::Context::default();
        let (mut scratch, mut window, mut page) = (Vec::new(), WindowChoice::All, MonitorPage::Graphs);
        let hidden = std::cell::RefCell::new(HiddenSensors::default());
        let mut frame = |events: Vec<egui::Event>| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(900.0, 1600.0))),
                events,
                ..Default::default()
            };
            let out = ctx.run_ui(input, |u| {
                ui(u, &live, &mut page, &mut window, &mut hidden.borrow_mut(), &mut scratch)
            });
            let found = texts(&out);
            out.drop_without_applying_deltas();
            found
        };
        let click = |frame: &mut dyn FnMut(Vec<egui::Event>) -> Vec<(String, egui::Rect)>, at: egui::Pos2| {
            let button = |pressed| egui::Event::PointerButton {
                pos: at,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            frame(vec![egui::Event::PointerMoved(at)]);
            frame(vec![button(true)]);
            frame(vec![button(false)]);
            frame(Vec::new());
            frame(Vec::new())
        };
        frame(Vec::new());
        let before = frame(Vec::new());
        assert!(!before.iter().any(|(t, _)| t == "Hide all"));
        let button = before.iter().find(|(t, _)| t == "Sensors").expect("button").1.center();
        let opened = click(&mut frame, button);
        assert!(opened.iter().any(|(t, _)| t == "Hide all"), "{opened:?}");
        // Tick "Effective clock" off (its entry in the menu is painted after the card of the same title): the type
        // is hidden and the menu is still open.
        let at = opened.iter().rev().find(|(t, _)| t == "CPU \u{b7} Effective clock").expect("entry").1.center();
        let after = click(&mut frame, at);
        assert!(after.iter().any(|(t, _)| t == "Hide all"), "closed by a click inside: {after:?}");
        assert_eq!(hidden.borrow().keys(), [EFFECTIVE]);
        assert!(after.iter().any(|(t, _)| t == "Sensors (1 hidden)"), "{after:?}");
        // A click far outside closes it.
        let closed = click(&mut frame, egui::pos2(800.0, 1500.0));
        assert!(!closed.iter().any(|(t, _)| t == "Hide all"), "{closed:?}");
        assert_eq!(hidden.borrow().keys(), [EFFECTIVE]);
    }
}
