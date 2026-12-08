//! Live run monitor: a header of stat tiles above four pages (Overview, Graphs, Table, Log).
use crate::app::abandoned_warning;
use crate::live::{LiveRun, LiveStats, LiveStatus, StoreStatus};
use crate::settings::WindowChoice;
use crate::theme;
use analysis::units::{fmt_rate, fmt_score, fmt_value, group_thousands};
use eframe::egui::{self, RichText};
use egui_plot::{Corner, HoverPosition, Legend, Line, LineStyle, Plot, PlotBounds, PlotPoint, PlotPoints};
use engine::RunStatus;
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
}

fn provider(d: &ChannelDesc) -> &str {
    d.id.split_once('.').map_or(d.id.as_str(), |(p, _)| p)
}

/// Providers whose sensors matter for a workload class; None = all providers relevant.
/// Memory and storage workloads have no sensors of their own (no DIMM or drive telemetry exists; storage I/O load
/// shows on the CPU), so they follow the CPU. The combined system workload loads everything. Synthetic telemetry is
/// always relevant so the dev/smoke path shows data.
pub(crate) fn relevant_providers(class: Option<WorkloadClass>, workload_id: &str) -> Option<&'static [&'static str]> {
    if workload_id == "sys.combined" {
        return None;
    }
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

/// Why the relevant sensors are absent from the monitor; `warn` is set when a telemetry note says the provider failed.
#[derive(Debug, PartialEq)]
struct Notice {
    text: String,
    warn: bool,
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
        Some(n) => Notice {
            text: format!("{label} sensors unavailable: {}", n.strip_prefix("telemetry: ").unwrap_or(n)),
            warn: true,
        },
        None => Notice { text: format!("No {label} sensors in this run"), warn: false },
    })
}

fn notice(ui: &mut egui::Ui, n: &Notice) {
    let text = RichText::new(n.text.as_str());
    let text = if n.warn { text.color(theme::warn(ui)) } else { text.weak() };
    ui.add(egui::Label::new(text).wrap());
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

/// Sensor label of a channel name for a group title (see the tests for the forms).
fn sensor_label(name: &str) -> String {
    let mut s = name;
    for tok in ["GPU", "CCD"] {
        if let Some(after) = s.strip_prefix(tok) {
            let digits = after.bytes().take_while(u8::is_ascii_digit).count();
            if digits > 0 && after[digits..].starts_with(' ') {
                s = &after[digits + 1..];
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

fn kind_label(kind: ChannelKind, unit: &str) -> String {
    match kind {
        ChannelKind::ClockMhz => "Clock".to_string(),
        ChannelKind::EffectiveClockMhz => "Effective clock".to_string(),
        ChannelKind::TemperatureC => "Temperature".to_string(),
        ChannelKind::PowerW => "Power".to_string(),
        ChannelKind::VoltageV => "Voltage".to_string(),
        ChannelKind::Percent => "Usage".to_string(),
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
                    format!("{} \u{b7} {}", provider_label(prov), sensor_label(&descs[measured[0]].name))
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
                });
            }
        }
    }
    groups
}

/// Smallest value of the form {1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10} x 10^k that is at least `x`; 1.0 when `x` is
/// not positive and finite.
pub(crate) fn nice_ceil(x: f64) -> f64 {
    const STEPS: [f64; 11] = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0];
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
    let step = STEPS.iter().copied().find(|s| *s >= m * (1.0 - 1e-9)).unwrap_or(10.0);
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

struct PlotLine<'a> {
    name: &'a str,
    pts: &'a [PlotPoint],
    color: egui::Color32,
    dashed: bool,
}

/// Whether a plot with these lines shows a legend.
fn show_legend(lines: &[PlotLine<'_>]) -> bool {
    lines.len() >= 2
}

fn draw_plot(ui: &mut egui::Ui, id: &str, x: (f64, f64), y: (f64, f64), vf: ValFmt<'_>, lines: &[PlotLine<'_>]) {
    let mut plot = Plot::new(id)
        .height(PLOT_HEIGHT)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .y_axis_formatter(move |m, _| vf.fmt(m.value))
        .x_axis_formatter(|m, _| {
            if (m.value - m.value.round()).abs() < 1e-6 { fmt_clock(m.value.round()) } else { String::new() }
        })
        .label_formatter(move |hp| match hp {
            HoverPosition::NearDataPoint { plot_name, position, .. } => {
                Some(format!("{plot_name}\n{} \u{b7} {}", fmt_clock(position.x), vf.fmt(position.y)))
            }
            HoverPosition::Elsewhere { .. } => None,
        });
    if show_legend(lines) {
        plot = plot.legend(Legend::default().position(Corner::LeftTop));
    }
    plot.show(ui, |plot_ui| {
        plot_ui.set_plot_bounds(PlotBounds::from_min_max([x.0, y.0], [x.1, y.1]));
        for l in lines {
            let mut line = Line::new(l.name, PlotPoints::Borrowed(l.pts)).color(l.color);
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
    scratch: &'a [Vec<PlotPoint>],
    x: (f64, f64),
    dark: bool,
}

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
        let now = live.current_ops_per_sec().map_or_else(|| "\u{2014}".to_string(), |r| fmt_rate(r, &live.ops_unit));
        card_header(ui, "Throughput", &now);
        let y = y_bounds(None, "", live.throughput_stats.max().unwrap_or(0.0));
        let lines =
            [PlotLine { name: "throughput", pts: &v.scratch[0], color: theme::series(0, v.dark), dashed: false }];
        draw_plot(ui, "throughput", v.x, y, ValFmt::Rate(&live.ops_unit), &lines);
    });
}

/// The (limit index, sensor) pairs of the limits of `g` that are not themselves measured series.
fn extra_limits(g: &ChartGroup) -> Vec<(usize, Option<usize>)> {
    g.limits.iter().copied().zip(g.limit_sensor.iter().copied()).filter(|(i, _)| !g.measured.contains(i)).collect()
}

/// The lines a graph card draws for `g`.
fn group_lines<'a>(live: &'a LiveRun, g: &ChartGroup, scratch: &'a [Vec<PlotPoint>], dark: bool) -> Vec<PlotLine<'a>> {
    let extra = extra_limits(g);
    if let Some(a) = agg_index(live, g) {
        let s = agg_slot(live, a);
        let mut lines: Vec<PlotLine<'_>> = ["highest", "average", "lowest"]
            .iter()
            .enumerate()
            .map(|(k, name)| PlotLine { name, pts: &scratch[s + k], color: theme::series(k, dark), dashed: false })
            .collect();
        lines.extend(extra.iter().map(|&(i, _)| PlotLine {
            name: "limit",
            pts: &scratch[i + 1],
            color: theme::limit(dark),
            dashed: true,
        }));
        return lines;
    }
    let mut lines: Vec<PlotLine<'_>> = g
        .measured
        .iter()
        .enumerate()
        .map(|(k, &i)| PlotLine {
            name: live.series[i].desc.name.as_str(),
            pts: &scratch[i + 1],
            color: theme::series(k, dark),
            dashed: false,
        })
        .collect();
    let single = extra.len() == 1;
    for (i, sensor) in extra {
        let color = sensor
            .and_then(|m| g.measured.iter().position(|&x| x == m))
            .map_or_else(|| theme::limit(dark), |k| theme::series(k, dark));
        let name = if single { live.series[i].desc.name.as_str() } else { "limit" };
        lines.push(PlotLine { name, pts: &scratch[i + 1], color, dashed: true });
    }
    lines
}

fn group_card(ui: &mut egui::Ui, v: &View<'_>, g: &ChartGroup) {
    let live = v.live;
    card(ui, |ui| {
        card_header(ui, &g.title, &card_value(live, g));
        let y = y_bounds(Some(g.kind), &g.unit, group_run_max(live, g));
        let lines = group_lines(live, g, v.scratch, v.dark);
        draw_plot(ui, &g.id, v.x, y, ValFmt::Value(&g.unit), &lines);
    });
}

/// A header tile: a small caption above a large value (and an optional note). It is one label, so the wrapped row
/// moves the whole tile to the next line instead of squeezing it.
fn tile(
    ui: &mut egui::Ui,
    caption: &str,
    value: &str,
    color: Option<egui::Color32>,
    note: Option<&str>,
) -> egui::Response {
    use egui::text::{LayoutJob, TextFormat};
    let small = TextFormat::simple(egui::TextStyle::Small.resolve(ui.style()), ui.visuals().weak_text_color());
    let big = TextFormat::simple(
        egui::FontId::proportional(18.0),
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

/// Run status in words and the colour to show it in, if any.
fn status_text(ui: &egui::Ui, live: &LiveRun) -> (&'static str, Option<egui::Color32>) {
    match &live.status {
        LiveStatus::Running => ("Running", None),
        LiveStatus::Finished(s) => match s.status {
            RunStatus::Completed => ("Completed", None),
            RunStatus::CompletedWithErrors => ("Completed with errors", Some(theme::warn(ui))),
            RunStatus::Cancelled => ("Cancelled", Some(theme::warn(ui))),
            RunStatus::Aborted => ("Aborted", Some(theme::warn(ui))),
            RunStatus::Failed => ("Failed", Some(theme::error(ui))),
        },
    }
}

fn hw_errors_text(live: &LiveRun) -> String {
    let mut t = live.hw_errors.to_string();
    if live.hw_detections > live.hw_errors {
        t.push_str(&format!(" (+{} not counted)", live.hw_detections - live.hw_errors));
    }
    t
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
            let (help, reference) = (analysis::score::SCORE_HELP, analysis::score::REFERENCE_SYSTEM);
            let explain = format!("{help}\nReference system: {reference}");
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
    let (text, reason, hover) = score_parts(score);
    ui.horizontal(|ui| {
        ui.label(RichText::new(text).size(size).strong()).on_hover_text(hover.as_str());
        if let Some(r) = reason {
            ui.weak(r).on_hover_text(hover.as_str());
        }
    });
}

fn header(ui: &mut egui::Ui, live: &LiveRun, score: Option<&RunScore>) {
    let planned = live.planned_secs();
    let running = matches!(live.status, LiveStatus::Running);
    let dash = || "\u{2014}".to_string();
    egui::Frame::group(ui.style()).show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = egui::vec2(22.0, 6.0);
            let (status, color) = status_text(ui, live);
            tile(ui, "Status", status, color, None);
            tile(ui, "Workload", &live.workload_name, None, None);
            let mut elapsed = fmt_clock(live.latest_t().unwrap_or(0.0));
            if let Some(p) = planned {
                elapsed.push_str(&format!(" of ~{}", fmt_clock(p)));
            }
            tile(ui, "Elapsed", &elapsed, None, None);
            tile(ui, "Iterations", &group_thousands(i64::try_from(live.iterations).unwrap_or(i64::MAX)), None, None);
            match &live.status {
                LiveStatus::Running => {
                    let now = live.current_ops_per_sec().map_or_else(dash, |r| fmt_rate(r, &live.ops_unit));
                    tile(ui, "Throughput (now)", &now, None, None);
                }
                LiveStatus::Finished(s) => {
                    let rates: Vec<f64> = s.repeats.iter().map(|r| r.ops_per_sec).collect();
                    let mean = analysis::sample_stats(&rates).map_or_else(dash, |st| fmt_rate(st.mean, &live.ops_unit));
                    tile(ui, "Throughput (mean)", &mean, None, None);
                }
            }
            if let Some(sc) = score {
                let (text, reason, hover) = score_parts(sc);
                tile(ui, "Score", &text, None, reason.as_deref()).on_hover_text(hover);
            }
            let red = theme::error(ui);
            tile(ui, "Errors", &live.errors.to_string(), (live.errors > 0).then_some(red), None);
            tile(ui, "Hardware errors", &hw_errors_text(live), (live.hw_errors > 0).then_some(red), None);
            match &live.store {
                StoreStatus::Off => tile(ui, "Saved", "not saved", None, None),
                StoreStatus::Pending => tile(ui, "Saved", "saving\u{2026}", None, None),
                StoreStatus::Stored(id) => tile(ui, "Saved", &format!("run #{id}"), None, None),
                StoreStatus::Failed { error, .. } => {
                    tile(ui, "Saved", "save error", Some(theme::error(ui)), None).on_hover_text(error)
                }
            };
        });
        if let (true, Some(p)) = (running, planned) {
            let frac = (live.latest_t().unwrap_or(0.0) / p).clamp(0.0, 1.0) as f32;
            ui.add(egui::ProgressBar::new(frac).desired_width(ui.available_width()));
        }
    });
}

fn result_section(ui: &mut egui::Ui, live: &LiveRun, s: &engine::RunSummary, score: Option<&RunScore>) {
    card(ui, |ui| {
        ui.heading("Result");
        ui.horizontal(|ui| {
            ui.label(RichText::new("Score").weak());
            if let Some(sc) = score {
                score_line(ui, sc, 28.0);
            }
        });
        let rates: Vec<f64> = s.repeats.iter().map(|r| r.ops_per_sec).collect();
        egui::Grid::new("result-grid").striped(true).num_columns(2).show(ui, |ui| {
            ui.strong("Key");
            ui.strong("Value");
            ui.end_row();
            ui.label("Throughput");
            match analysis::sample_stats(&rates) {
                Some(st) => {
                    let mut t = fmt_rate(st.mean, &live.ops_unit);
                    if st.n >= 2 && st.mean != 0.0 {
                        t.push_str(&format!(" \u{b1} {:.1}%", st.ci95_half / st.mean.abs() * 100.0));
                    }
                    ui.label(t);
                }
                None => {
                    ui.label("\u{2014}");
                }
            }
            ui.end_row();
            ui.label("Wall time");
            ui.label(fmt_clock(s.wall_ns as f64 / 1e9));
            ui.end_row();
            ui.label("Iterations");
            ui.label(group_thousands(i64::try_from(s.iterations).unwrap_or(i64::MAX)));
            ui.end_row();
            ui.label("Errors");
            ui.label(s.errors.to_string());
            ui.end_row();
            let sources = if s.hw_sources.is_empty() { "none".to_string() } else { s.hw_sources.join(", ") };
            let mem = if s.hw_memory_errors > 0 { format!(" ({} memory)", s.hw_memory_errors) } else { String::new() };
            ui.label("Hardware errors");
            ui.label(format!("{}{mem} (sources: {sources})", s.hw_errors));
            ui.end_row();
            ui.label("History");
            match &live.store {
                StoreStatus::Stored(id) => {
                    ui.label(format!("stored as run #{id}"));
                }
                StoreStatus::Failed { id, error } => {
                    let mut t = format!("store error: {error}");
                    if let Some(id) = id {
                        t.push_str(&format!(" (run #{id} partially stored)"));
                    }
                    ui.colored_label(theme::error(ui), t);
                }
                StoreStatus::Off | StoreStatus::Pending => {
                    ui.label("not stored");
                }
            }
            ui.end_row();
        });
        if s.repeats.len() > 1 {
            ui.add_space(6.0);
            ui.strong("Repeats");
            let scores: &[f64] = match score {
                Some(RunScore::Scored { repeat_scores, .. }) => repeat_scores,
                _ => &[],
            };
            // `repeat_scores` skips repeats without a usable rate; walk it in step with the repeats.
            let mut next = 0;
            egui::Grid::new("repeats-grid").striped(true).num_columns(3).show(ui, |ui| {
                ui.strong("Repeat");
                ui.strong("Throughput");
                ui.strong("Score");
                ui.end_row();
                for r in &s.repeats {
                    ui.label(r.repeat.to_string());
                    ui.label(fmt_rate(r.ops_per_sec, &live.ops_unit));
                    if r.ops_per_sec.is_finite() && r.ops_per_sec > 0.0 {
                        ui.label(scores.get(next).map_or_else(|| "\u{2014}".to_string(), |v| fmt_score(*v)));
                        next += 1;
                    } else {
                        ui.label("\u{2014}");
                    }
                    ui.end_row();
                }
            });
        }
        if live.late_dropped() > 0 {
            ui.weak(format!("chart dropped late ops from {} iterations", live.late_dropped()));
        }
        if let Some(f) = &s.failure {
            ui.colored_label(theme::error(ui), format!("Failure: {f}"));
        }
        if let Some(a) = &s.abort {
            ui.colored_label(theme::warn(ui), format!("Aborted: {}", a.detail));
        }
        if s.abandoned_workers > 0 {
            ui.colored_label(theme::warn(ui), abandoned_warning(s.abandoned_workers));
        }
        let d = store::drift::run_drift(&live.workload_id, s, None, &analysis::drift::DriftParams::default());
        if let Some(line) = store::drift::drift_summary(&d, s.repeats.len()) {
            ui.label(line);
        }
        if let Some(w) = store::drift::drift_warning(&d) {
            ui.colored_label(theme::warn(ui), w);
        }
    });
}

fn glance_section(ui: &mut egui::Ui, live: &LiveRun, groups: &[ChartGroup], missing: Option<&Notice>) {
    let graphs: Vec<&ChartGroup> = groups.iter().filter(|g| g.graph).collect();
    if graphs.is_empty() && missing.is_none() {
        return;
    }
    card(ui, |ui| {
        ui.heading("Sensors at a glance");
        if let Some(m) = missing {
            notice(ui, m);
        }
        if graphs.is_empty() {
            return;
        }
        egui::Grid::new("glance-grid").striped(true).num_columns(3).show(ui, |ui| {
            ui.strong("Sensor group");
            ui.strong("Now");
            ui.strong("Peak");
            ui.end_row();
            for g in graphs {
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
    if let LiveStatus::Finished(s) = &v.live.status {
        result_section(ui, v.live, s, score);
    }
    throughput_card(ui, v);
    glance_section(ui, v.live, v.groups, v.missing);
}

fn graph_columns(ui: &mut egui::Ui, v: &View<'_>, n: usize, graphs: &[&ChartGroup]) {
    ui.columns(n, |cols| {
        for (k, g) in graphs.iter().enumerate() {
            group_card(&mut cols[k % n], v, g);
        }
    });
}

fn graphs(ui: &mut egui::Ui, v: &View<'_>, n: usize) {
    if v.live.series.is_empty() {
        ui.weak("No sensor data (telemetry off or unavailable)");
        return;
    }
    if let Some(m) = v.missing {
        notice(ui, m);
    }
    let graphs: Vec<&ChartGroup> = v.groups.iter().filter(|g| g.graph).collect();
    let other: Vec<&ChartGroup> = v.other.iter().filter(|g| g.graph).collect();
    if v.groups.is_empty() {
        // Nothing relevant: show what exists rather than a collapsed section under an empty page.
        if other.is_empty() {
            ui.weak("No graphable sensors (see Table)");
        } else {
            graph_columns(ui, v, n, &other);
        }
        return;
    }
    if graphs.is_empty() {
        ui.weak("No graphable sensors (see Table)");
    } else {
        graph_columns(ui, v, n, &graphs);
    }
    if !other.is_empty() {
        egui::CollapsingHeader::new(format!("Other sensors ({})", other.len()))
            .id_salt("monitor-other-graphs")
            .default_open(false)
            .show(ui, |ui| graph_columns(ui, v, n, &other));
    }
}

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

fn table(ui: &mut egui::Ui, live: &LiveRun, groups: &[ChartGroup], other: &[ChartGroup], missing: Option<&Notice>) {
    egui::CollapsingHeader::new("Workload").id_salt("table-workload").default_open(true).show(ui, |ui| {
        egui::Grid::new("table-workload-grid").striped(true).num_columns(5).show(ui, |ui| {
            stat_header(ui);
            stat_row(ui, "Throughput", &live.throughput_stats, |v| fmt_rate(v, &live.ops_unit));
        });
    });
    if let Some(m) = missing {
        notice(ui, m);
    }
    if groups.is_empty() {
        table_buckets(ui, live, other);
        return;
    }
    table_buckets(ui, live, groups);
    if !other.is_empty() {
        egui::CollapsingHeader::new(format!("Other sensors ({})", other.len()))
            .id_salt("monitor-other-table")
            .default_open(false)
            .show(ui, |ui| table_buckets(ui, live, other));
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
                    stat_row(ui, &s.desc.name, &s.stats, |v| fmt_value(v, &s.desc.unit));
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
            live.throughput.decimate(x.0, x.1, columns, |t, v| scratch[0].push(PlotPoint::new(t, v)));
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

/// Draws the monitor for `live`: header, page tabs and the selected page.
pub(crate) fn ui(
    ui: &mut egui::Ui,
    live: &LiveRun,
    page: &mut MonitorPage,
    window: &mut WindowChoice,
    scratch: &mut Vec<Vec<PlotPoint>>,
) {
    let score = live.score();
    header(ui, live, score.as_ref());
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.selectable_value(page, MonitorPage::Overview, "Overview");
        ui.selectable_value(page, MonitorPage::Graphs, "Graphs");
        ui.selectable_value(page, MonitorPage::Table, "Table");
        ui.selectable_value(page, MonitorPage::Log, format!("Log ({})", live.log.len()));
        if matches!(page, MonitorPage::Overview | MonitorPage::Graphs) {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.selectable_value(window, WindowChoice::All, "All");
                ui.selectable_value(window, WindowChoice::Min15, "15 min");
                ui.selectable_value(window, WindowChoice::Min5, "5 min");
                ui.selectable_value(window, WindowChoice::Min1, "1 min");
                ui.label("Window:");
            });
        }
    });
    ui.separator();

    let descs: Vec<&ChannelDesc> = live.series.iter().map(|s| &s.desc).collect();
    let relevant = relevant_providers(live.workload_class, &live.workload_id);
    // Aggregates are looked up by group id, so splitting the groups leaves them untouched.
    let (groups, other) = split_relevant(chart_groups(&descs), &descs, relevant);
    let missing = missing_notice(relevant, !groups.is_empty(), !descs.is_empty(), &live.notes);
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
                    scratch,
                    x,
                    dark: ui.visuals().dark_mode,
                };
                if page == MonitorPage::Overview {
                    overview(ui, &v, score.as_ref());
                } else {
                    graphs(ui, &v, n);
                }
            }
            MonitorPage::Table => table(ui, live, &groups, &other, missing.as_ref()),
            MonitorPage::Log => log(ui, live),
        });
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
        assert!(hover.contains(analysis::score::SCORE_HELP), "{hover}");
        let (text, reason, _) = score_parts(&scored(vec![]));
        assert_eq!(text, "10,000");
        assert_eq!(reason, None);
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
        assert_eq!(relevant_providers(None, "cpu.fft"), None);
        // The combined workload is class Cpu but loads everything.
        assert_eq!(relevant_providers(Some(WorkloadClass::Cpu), "sys.combined"), None);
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
        assert_eq!(n.text, "CPU sensors unavailable: PawnIO unavailable (driver missing)");
        assert!(n.warn);
        let n = missing_notice(gpu, false, true, &notes(&["telemetry: NVML unavailable (no dll)"])).unwrap();
        assert_eq!(n.text, "GPU sensors unavailable: NVML unavailable (no dll)");
        let n = missing_notice(cpu, false, true, &notes(&["telemetry: nvml (RTX)"])).unwrap();
        assert_eq!((n.text.as_str(), n.warn), ("No CPU sensors in this run", false));
        assert_eq!(missing_notice(gpu, false, true, &[]).unwrap().text, "No GPU sensors in this run");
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
            ("CCD1 temperature (Tccd)", "Temperature (Tccd)"),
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

    fn lines_of(live: &LiveRun, dark: bool, f: impl FnOnce(&[PlotLine<'_>])) {
        let descs: Vec<&ChannelDesc> = live.series.iter().map(|s| &s.desc).collect();
        let g = chart_groups(&descs).remove(0);
        let scratch = vec![Vec::new(); 1 + live.series.len() + 3 * live.aggs.len()];
        f(&group_lines(live, &g, &scratch, dark));
    }

    #[test]
    fn group_lines_four_gpus() {
        let live = power_run(4);
        assert!(live.aggs.is_empty());
        for dark in [true, false] {
            lines_of(&live, dark, |lines| {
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
    }

    #[test]
    fn group_lines_single_gpu_keeps_limit_name() {
        let live = power_run(1);
        lines_of(&live, true, |lines| {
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
        for dark in [true, false] {
            lines_of(&live, dark, |lines| {
                assert_eq!(lines.len(), 10);
                assert_eq!(lines.iter().filter(|l| !l.dashed).count(), 3);
                let dashed: Vec<_> = lines.iter().filter(|l| l.dashed).collect();
                assert_eq!(dashed.len(), 7);
                for l in dashed {
                    assert_eq!(l.name, "limit");
                    assert_eq!(l.color, theme::limit(dark));
                    assert!(lines[..3].iter().all(|s| s.color != l.color));
                }
            });
        }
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
        use engine::{RunEvent, RunSpec, RunStatus, RunSummary};
        use telemetry::Reading;
        use workload_api::{Mode, WorkloadClass};
        let mut spec = RunSpec::new("cpu.int-mix", Mode::Stress);
        spec.duration = std::time::Duration::from_secs(30);
        let mut l = LiveRun::new();
        l.apply(&RunEvent::Started {
            run_id: uuid::Uuid::nil(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: workload_api::Descriptor {
                id: "cpu.int-mix".into(),
                version: "1".into(),
                class: WorkloadClass::Cpu,
                name: "Int mix".into(),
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
                .map(|(i, c)| Reading { channel: c.id.clone(), value: 3000.0 + (i as u64 * 10 + k) as f64 })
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
                        ctx.run_ui(input.clone(), |u| ui(u, &live, &mut page, &mut window, &mut scratch))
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
}
