//! PCIe link health of the stressed device, recomputed on read; nothing is persisted.
use crate::{RunId, Store, StoreError, stressed_gpu};
use rusqlite::params;
use serde_json::Value;

/// Storage iteration extra (worst drive), NVML channel suffix.
pub const PCIE_GEN_METRIC: &str = "pcie_gen";
/// Storage iteration extra (worst drive), NVML channel suffix.
pub const PCIE_WIDTH_METRIC: &str = "pcie_width";
/// Prefixes of the per-drive storage extras "pcie_gen_d{disk}" / "pcie_width_d{disk}" (spanned volumes only).
pub const PCIE_GEN_DRIVE_PREFIX: &str = "pcie_gen_d";
pub const PCIE_WIDTH_DRIVE_PREFIX: &str = "pcie_width_d";
/// gpu.pcie headline extras, in display order.
pub const PCIE_RESULT_METRICS: [&str; 3] = ["result.h2d_gbs", "result.d2h_gbs", "result.bidir_gbs"];

/// Disk number of a per-drive extra named `{prefix}{disk}` (digits only); None for any other name.
pub fn drive_metric_disk(name: &str, prefix: &str) -> Option<u32> {
    let s = name.strip_prefix(prefix)?;
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

/// The device a link verdict is about.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub enum LinkSubject {
    Gpu { name: String },
    Storage { drives: usize },
}

/// Where the loaded link is observed.
#[derive(Debug, Clone, PartialEq)]
pub enum LoadedSource {
    /// Max over the run of these telemetry channels (GPU: "{telemetry_prefix}pcie_gen" / "...pcie_width").
    Telemetry { gen_channel: String, width_channel: String },
    /// Max over the run of iteration extras PCIE_GEN_METRIC / PCIE_WIDTH_METRIC (storage).
    Extras,
    /// No way to observe it (GPU not matched to a telemetry device).
    Unavailable,
}

/// Recorded link capability.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct LinkCaps {
    /// Best link reachable in the slot (GPU only, NVML = min(device, host)). Always None for storage.
    pub slot_max_gen: Option<u32>,
    pub slot_max_width: Option<u32>,
    /// The device's own capability (GPU: PnP; storage: MIN over drives that report one).
    pub device_max_gen: Option<u32>,
    pub device_max_width: Option<u32>,
}

/// Outcome of comparing the loaded link with the capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum LinkVerdict {
    AtCapability,
    BelowCapability,
    NotRecorded,
    CapabilityUnknown,
}

/// Why a run's link was not recorded (only set when the verdict is NotRecorded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum NotRecordedReason {
    /// GPU: the run has no NVML sensor devices at all (devices_json "telemetry" absent or empty).
    NoSensorData,
    /// GPU: sensor devices exist but none matched the stressed GPU.
    NoMatchingSensor,
    /// GPU: the matched telemetry entry has no "pcie" key. Storage: no drive entry has a "pcie" key.
    /// The run predates link capture.
    BeforeLinkCapture,
    /// Storage: every drive's "pcie" is null (controller or link could not be read when the run started).
    LinkUnreadable,
    /// Capture was set up but no usable loaded reading arrived (no sample, or only 0/NaN values, which `norm` rejects).
    NoSamples,
}

impl NotRecordedReason {
    pub fn text(self) -> &'static str {
        match self {
            NotRecordedReason::NoSensorData => "no GPU sensor data: NVML unavailable or sensors off",
            NotRecordedReason::NoMatchingSensor => "no NVML sensor matched this GPU",
            NotRecordedReason::BeforeLinkCapture => "recorded before Stressbench captured the PCIe link",
            NotRecordedReason::LinkUnreadable => "the drive's PCIe link could not be read",
            NotRecordedReason::NoSamples => "no usable link reading under load",
        }
    }
}

/// One drive of a storage target (from devices_json workload.nvme.drives[]).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct DriveLink {
    pub disk: Option<u32>,
    pub model: String,
    pub max_gen: Option<u32>,
    pub max_width: Option<u32>,
    /// Filled by `assess_with_drives` from the per-drive loaded maxima; None in `link_target`.
    pub loaded_gen: Option<u32>,
    pub loaded_width: Option<u32>,
    /// Per drive, same rules as the overall verdict; NotRecorded in `link_target`.
    pub verdict: LinkVerdict,
}

/// Which device to judge and how.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkTarget {
    pub subject: LinkSubject,
    pub source: LoadedSource,
    pub caps: LinkCaps,
    /// Storage: one entry per drive, in drives[] order. GPU: empty.
    pub drives: Vec<DriveLink>,
    /// The reason to report if nothing gets recorded (computed from devices_json only).
    pub not_recorded: NotRecordedReason,
}

/// One gpu.pcie direction against the loaded link's theoretical rate.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LinkThroughput {
    /// "h2d" | "d2h" | "bidir".
    pub name: String,
    pub gbs: f64,
    pub theoretical_gbs: Option<f64>,
    pub pct: Option<f64>,
}

/// Link health of one run.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LinkHealth {
    pub subject: LinkSubject,
    pub loaded_gen: Option<u32>,
    pub loaded_width: Option<u32>,
    pub caps: LinkCaps,
    pub verdict: LinkVerdict,
    /// GPU: slot max known and below device max in gen or width.
    pub slot_limited: bool,
    pub throughput: Vec<LinkThroughput>,
    /// Why nothing was recorded; Some only when the verdict is NotRecorded.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub not_recorded_reason: Option<NotRecordedReason>,
    /// Storage runs that recorded per-drive links: each drive's verdict. Otherwise empty.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub drives: Vec<DriveLink>,
}

/// Per-drive loaded maxima: (disk, max gen, max width) from "pcie_gen_d{disk}" / "pcie_width_d{disk}".
pub type DriveLoaded = (u32, Option<f64>, Option<f64>);

fn u32_of(v: &Value) -> Option<u32> {
    v.as_u64().and_then(|x| u32::try_from(x).ok())
}

/// Which device to judge and how. Only workload.kind "gpu" (via `stressed_gpu`), a composite (sys.*) workload with a
/// GPU role (same path) and "storage"; anything else -> None.
pub fn link_target(devices: &Value) -> Option<LinkTarget> {
    let wl = devices.get("workload")?;
    let kind = match wl.get("kind").and_then(Value::as_str) {
        Some(k) => k,
        // Composite (sys.*) workload: judge the GPU role; stressed_gpu returns None when there is no GPU role.
        None if wl.get("roles").is_some() => "gpu",
        None => return None,
    };
    match kind {
        "gpu" => {
            let sg = stressed_gpu(devices)?;
            let name = if sg.name.trim().is_empty() { "GPU".to_string() } else { sg.name.trim().to_string() };
            let (source, caps, not_recorded) = match &sg.telemetry_prefix {
                Some(p) => {
                    let entry = devices
                        .get("telemetry")
                        .and_then(Value::as_array)
                        .and_then(|a| a.iter().find(|d| d.get("channel_prefix").and_then(Value::as_str) == Some(p)));
                    // A "pcie": null entry means the driver gave no capability while a loaded sample may still come;
                    // only a missing key marks a run recorded before link capture.
                    let not_recorded = match entry {
                        Some(e) if e.get("pcie").is_none() => NotRecordedReason::BeforeLinkCapture,
                        _ => NotRecordedReason::NoSamples,
                    };
                    let caps = entry
                        .and_then(|e| e.get("pcie"))
                        .filter(|p| p.is_object())
                        .and_then(|p| serde_json::from_value::<telemetry::PcieCaps>(p.clone()).ok())
                        .map(|c| LinkCaps {
                            slot_max_gen: c.max_gen,
                            slot_max_width: c.max_width,
                            device_max_gen: c.device_max_gen,
                            device_max_width: c.device_max_width,
                        })
                        .unwrap_or_default();
                    (
                        LoadedSource::Telemetry {
                            gen_channel: format!("{p}{PCIE_GEN_METRIC}"),
                            width_channel: format!("{p}{PCIE_WIDTH_METRIC}"),
                        },
                        caps,
                        not_recorded,
                    )
                }
                None => {
                    let no_devices = devices.get("telemetry").and_then(Value::as_array).is_none_or(|a| a.is_empty());
                    let reason =
                        if no_devices { NotRecordedReason::NoSensorData } else { NotRecordedReason::NoMatchingSensor };
                    (LoadedSource::Unavailable, LinkCaps::default(), reason)
                }
            };
            Some(LinkTarget { subject: LinkSubject::Gpu { name }, source, caps, drives: Vec::new(), not_recorded })
        }
        "storage" => {
            let empty = Vec::new();
            let drives = devices
                .get("workload")
                .and_then(|w| w.get("nvme"))
                .and_then(|n| n.get("drives"))
                .and_then(Value::as_array)
                .unwrap_or(&empty);
            if drives.is_empty() {
                return None;
            }
            let min_of = |key: &str| drives.iter().filter_map(|d| d.get("pcie")?.get(key).and_then(u32_of)).min();
            let caps = LinkCaps {
                slot_max_gen: None,
                slot_max_width: None,
                device_max_gen: min_of("max_gen"),
                device_max_width: min_of("max_width"),
            };
            let drive_links = drives
                .iter()
                .map(|d| {
                    let p = d.get("pcie");
                    DriveLink {
                        disk: d.get("disk").and_then(u32_of),
                        model: d.get("model").and_then(Value::as_str).unwrap_or_default().to_string(),
                        max_gen: p.and_then(|p| p.get("max_gen")).and_then(u32_of),
                        max_width: p.and_then(|p| p.get("max_width")).and_then(u32_of),
                        loaded_gen: None,
                        loaded_width: None,
                        verdict: LinkVerdict::NotRecorded,
                    }
                })
                .collect();
            let not_recorded = if drives.iter().all(|d| d.get("pcie").is_none()) {
                NotRecordedReason::BeforeLinkCapture
            } else if drives.iter().all(|d| !d.get("pcie").is_some_and(Value::is_object)) {
                NotRecordedReason::LinkUnreadable
            } else {
                NotRecordedReason::NoSamples
            };
            Some(LinkTarget {
                subject: LinkSubject::Storage { drives: drives.len() },
                source: LoadedSource::Extras,
                caps,
                drives: drive_links,
                not_recorded,
            })
        }
        _ => None,
    }
}

fn norm(x: Option<f64>) -> Option<u32> {
    let x = x?;
    if x.is_finite() && x >= 1.0 { u32::try_from(x.round() as i64).ok() } else { None }
}

/// Verdict of one loaded link against a reference capability.
fn verdict_of(lg: Option<u32>, lw: Option<u32>, ref_gen: Option<u32>, ref_width: Option<u32>) -> LinkVerdict {
    if lg.is_none() && lw.is_none() {
        return LinkVerdict::NotRecorded;
    }
    let mut compared = false;
    let mut below = false;
    for (l, r) in [(lg, ref_gen), (lw, ref_width)] {
        if let (Some(l), Some(r)) = (l, r) {
            compared = true;
            below |= l < r;
        }
    }
    if below {
        LinkVerdict::BelowCapability
    } else if compared {
        LinkVerdict::AtCapability
    } else {
        LinkVerdict::CapabilityUnknown
    }
}

/// Pure verdict. `loaded_*` are raw maxima from telemetry/extras; `means` are (metric name, mean GB/s) pairs.
pub fn assess(target: &LinkTarget, loaded_gen: Option<f64>, loaded_width: Option<f64>, means: &[(String, f64)]) -> LinkHealth {
    assess_with_drives(target, loaded_gen, loaded_width, means, &[])
}

/// `assess` plus per-drive judgement of a storage target: each drive's loaded link against its own maximum. Used only
/// when `drives_loaded` has a reading for a drive of the target; otherwise (older runs, single aggregates, unknown
/// disks) the verdict is the cross-drive check of `assess`.
pub fn assess_with_drives(
    target: &LinkTarget,
    loaded_gen: Option<f64>,
    loaded_width: Option<f64>,
    means: &[(String, f64)],
    drives_loaded: &[DriveLoaded],
) -> LinkHealth {
    let lg = norm(loaded_gen);
    let lw = norm(loaded_width);
    let caps = target.caps;
    let ref_gen = caps.slot_max_gen.or(caps.device_max_gen);
    let ref_width = caps.slot_max_width.or(caps.device_max_width);
    let mut verdict = verdict_of(lg, lw, ref_gen, ref_width);
    let mut drives = Vec::new();
    let loaded_of = |disk: Option<u32>| {
        let disk = disk?;
        let (_, g, w) = drives_loaded.iter().find(|(d, ..)| *d == disk)?;
        Some((norm(*g), norm(*w)))
    };
    let per_drive = matches!(target.subject, LinkSubject::Storage { .. })
        && target.drives.iter().any(|d| matches!(loaded_of(d.disk), Some((g, w)) if g.is_some() || w.is_some()));
    if per_drive {
        drives = target.drives.clone();
        for d in &mut drives {
            if let Some((g, w)) = loaded_of(d.disk) {
                d.loaded_gen = g;
                d.loaded_width = w;
                d.verdict = verdict_of(g, w, d.max_gen, d.max_width);
            }
        }
        let any = |v: LinkVerdict| drives.iter().any(|d| d.verdict == v);
        verdict = if any(LinkVerdict::BelowCapability) {
            LinkVerdict::BelowCapability
        } else if any(LinkVerdict::AtCapability) {
            LinkVerdict::AtCapability
        } else if any(LinkVerdict::CapabilityUnknown) {
            LinkVerdict::CapabilityUnknown
        } else {
            LinkVerdict::NotRecorded
        };
    }
    let not_recorded_reason = (verdict == LinkVerdict::NotRecorded).then_some(target.not_recorded);
    let is_gpu = matches!(target.subject, LinkSubject::Gpu { .. });
    let lt = |s: Option<u32>, d: Option<u32>| matches!((s, d), (Some(s), Some(d)) if s < d);
    let slot_limited =
        is_gpu && (lt(caps.slot_max_gen, caps.device_max_gen) || lt(caps.slot_max_width, caps.device_max_width));
    let theoretical = match (lg, lw) {
        (Some(g), Some(w)) => lane_gbs(g).map(|l| l * f64::from(w)),
        _ => None,
    };
    let mut throughput = Vec::new();
    for metric in PCIE_RESULT_METRICS {
        if let Some((_, gbs)) = means.iter().find(|(n, g)| n == metric && g.is_finite()) {
            let name = metric.trim_start_matches("result.").trim_end_matches("_gbs").to_string();
            let pct = theoretical.filter(|t| *t > 0.0).map(|t| gbs / t * 100.0);
            throughput.push(LinkThroughput { name, gbs: *gbs, theoretical_gbs: theoretical, pct });
        }
    }
    LinkHealth {
        subject: target.subject.clone(),
        loaded_gen: lg,
        loaded_width: lw,
        caps,
        verdict,
        slot_limited,
        throughput,
        not_recorded_reason,
        drives,
    }
}

/// Approximate per-direction GB/s of one lane after line encoding.
pub fn lane_gbs(pcie_gen: u32) -> Option<f64> {
    let gen3 = 8.0 * 128.0 / 130.0 / 8.0;
    match pcie_gen {
        1 => Some(0.25),
        2 => Some(0.5),
        3 => Some(gen3),
        4 => Some(2.0 * gen3),
        5 => Some(4.0 * gen3),
        6 => Some(64.0 / 8.0 * 242.0 / 256.0),
        _ => None,
    }
}

/// Same semantics as `platform::pcie::link_text` (store must not call it: platform pcie is cfg(windows)).
pub fn link_text(pcie_gen: Option<u32>, width: Option<u32>) -> String {
    match (pcie_gen, width) {
        (Some(g), Some(w)) => format!("Gen{g} x{w}"),
        (Some(g), None) => format!("Gen{g} x?"),
        (None, Some(w)) => format!("Gen? x{w}"),
        (None, None) => "unknown".to_string(),
    }
}

impl LinkHealth {
    fn label(&self) -> String {
        match &self.subject {
            LinkSubject::Gpu { name } => format!(" ({name})"),
            LinkSubject::Storage { drives: 0 } => String::new(),
            LinkSubject::Storage { drives: 1 } => " (1 NVMe drive)".to_string(),
            LinkSubject::Storage { drives } => format!(" ({drives} NVMe drives)"),
        }
    }

    fn loaded(&self) -> String {
        link_text(self.loaded_gen, self.loaded_width)
    }

    pub fn summary_line(&self) -> String {
        let label = self.label();
        let mut s = if self.verdict == LinkVerdict::NotRecorded {
            match self.not_recorded_reason {
                Some(r) => format!("PCIe link{label}: not recorded under load ({})", r.text()),
                None => format!("PCIe link{label}: not recorded under load"),
            }
        } else {
            format!("PCIe link{label}: {} under load", self.loaded())
        };
        let c = &self.caps;
        let mut any = false;
        let mut part = |what: &str, g: Option<u32>, w: Option<u32>| {
            if g.is_some() || w.is_some() {
                any = true;
                s.push_str(&format!(" · {what} {}", link_text(g, w)));
            }
        };
        match self.subject {
            LinkSubject::Gpu { .. } => {
                part("slot max", c.slot_max_gen, c.slot_max_width);
                part("device max", c.device_max_gen, c.device_max_width);
            }
            LinkSubject::Storage { .. } => part("drive max", c.device_max_gen, c.device_max_width),
        }
        if !any {
            s.push_str(" · capability unknown");
        }
        s
    }

    /// Some only for BelowCapability.
    pub fn warning(&self) -> Option<String> {
        if self.verdict != LinkVerdict::BelowCapability {
            return None;
        }
        let loaded = self.loaded();
        let c = &self.caps;
        let below = |d: &DriveLink| d.verdict == LinkVerdict::BelowCapability;
        Some(match self.subject {
            LinkSubject::Gpu { .. } if c.slot_max_gen.is_some() || c.slot_max_width.is_some() => format!(
                "PCIe link ran below the slot's capability under load: {loaded} vs {}. Check card seating, the BIOS PCIe setting and any riser.",
                link_text(c.slot_max_gen.or(c.device_max_gen), c.slot_max_width.or(c.device_max_width))
            ),
            LinkSubject::Gpu { .. } => format!(
                "PCIe link ran below the GPU's capability under load: {loaded} vs {} (the slot may be the limit).",
                link_text(c.device_max_gen, c.device_max_width)
            ),
            LinkSubject::Storage { .. } if self.drives.len() >= 2 && self.drives.iter().any(below) => {
                let list: Vec<String> = self
                    .drives
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| below(d))
                    .map(|(i, d)| {
                        let who = d.disk.map_or_else(|| format!("drive {}", i + 1), |n| format!("PhysicalDrive{n}"));
                        let model = if d.model.is_empty() { String::new() } else { format!(" ({})", d.model) };
                        format!(
                            "{who}{model} {} vs {}",
                            link_text(d.loaded_gen, d.loaded_width),
                            link_text(d.max_gen, d.max_width)
                        )
                    })
                    .collect();
                format!(
                    "NVMe link ran below the drive's capability under load: {} (the slot may be the limit).",
                    list.join("; ")
                )
            }
            LinkSubject::Storage { .. } => format!(
                "NVMe link ran below the drive's capability under load: {loaded} vs {} (the slot may be the limit).",
                link_text(c.device_max_gen, c.device_max_width)
            ),
        })
    }

    /// Informational lines (slot limit).
    pub fn notes(&self) -> Vec<String> {
        if self.slot_limited {
            let c = &self.caps;
            vec![format!(
                "the slot/host limits this GPU to {} (the GPU supports {})",
                link_text(c.slot_max_gen, c.slot_max_width),
                link_text(c.device_max_gen, c.device_max_width)
            )]
        } else {
            Vec::new()
        }
    }

    pub fn throughput_lines(&self) -> Vec<String> {
        let loaded = self.loaded();
        self.throughput
            .iter()
            .map(|t| match (t.pct, t.theoretical_gbs) {
                (Some(p), Some(th)) if t.name == "bidir" => format!(
                    "bidir mean {:.2} GB/s = {:.0}% of {loaded} one direction ({th:.1} GB/s; both copies share one queue)",
                    t.gbs, p
                ),
                (Some(p), Some(th)) => {
                    format!("{} mean {:.2} GB/s = {:.0}% of {loaded} ({th:.1} GB/s per direction)", t.name, t.gbs, p)
                }
                _ => format!("{} mean {:.2} GB/s (link not recorded)", t.name, t.gbs),
            })
            .collect()
    }
}

/// Loaded link of one run, without the gpu.pcie throughput means (cheap; used by link_change).
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedLink {
    pub run_id: RunId,
    pub subject: LinkSubject,
    pub pcie_gen: Option<u32>,
    pub width: Option<u32>,
}

/// Distinct PCIe links seen under load across a set of runs of ONE device (compare / regress / track note). Computed on read.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LinkChange {
    /// The judged device (same for every counted run).
    pub subject: LinkSubject,
    /// Distinct loaded links as link_text(gen, width), ordered by first appearance in ascending run id;
    /// each with ALL ascending run ids that saw it (the cap applies to Display only). Always >= 2 entries.
    pub links: Vec<(String, Vec<RunId>)>,
}

impl std::fmt::Display for LinkChange {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (who, hint) = match &self.subject {
            LinkSubject::Gpu { name } => (name.clone(), "card seating, BIOS PCIe setting, riser"),
            LinkSubject::Storage { drives: 1 } => {
                ("NVMe drive".to_string(), "drive seating, BIOS PCIe setting, slot or adapter")
            }
            LinkSubject::Storage { drives } => {
                (format!("{drives} NVMe drives"), "drive seating, BIOS PCIe setting, slot or adapter")
            }
        };
        let entries: Vec<String> = self
            .links
            .iter()
            .map(|(link, ids)| {
                if ids.len() == 1 {
                    format!("{link} (run {})", ids[0])
                } else {
                    let shown: Vec<String> = ids.iter().take(3).map(ToString::to_string).collect();
                    let mut s = shown.join(", ");
                    if ids.len() > 3 {
                        s.push_str(&format!(", +{} more", ids.len() - 3));
                    }
                    format!("{link} (runs {s})")
                }
            })
            .collect();
        write!(
            f,
            "PCIe link under load differs between runs ({who}): {}; a throughput difference may come from the link ({hint}), not degradation",
            entries.join(" · ")
        )
    }
}

/// Pure. `items` in any order; sorted by run id inside. Only items with BOTH gen and width Some are counted
/// (not-recorded / partial links are ignored, never treated as a change). None when fewer than 2 distinct
/// link_text values remain OR when the counted items' subjects are not all equal.
pub fn link_change_of(items: &[LoadedLink]) -> Option<LinkChange> {
    let mut kept: Vec<&LoadedLink> = items.iter().filter(|i| i.pcie_gen.is_some() && i.width.is_some()).collect();
    kept.sort_by_key(|i| i.run_id);
    let first = *kept.first()?;
    if kept.iter().any(|i| i.subject != first.subject) {
        return None;
    }
    let mut links: Vec<(String, Vec<RunId>)> = Vec::new();
    for it in &kept {
        let text = link_text(it.pcie_gen, it.width);
        match links.iter_mut().find(|(t, _)| *t == text) {
            Some((_, ids)) => ids.push(it.run_id),
            None => links.push((text, vec![it.run_id])),
        }
    }
    if links.len() < 2 {
        return None;
    }
    Some(LinkChange { subject: first.subject.clone(), links })
}

/// Target, normalised loaded gen / width, and (only when asked for) the per-drive loaded maxima.
type LoadedParts = (LinkTarget, Option<u32>, Option<u32>, Vec<DriveLoaded>);

pub(crate) const LINK_MAX_SQL: &str = "SELECT MAX(value) FROM telemetry WHERE run_id = ?1 AND channel = ?2";

impl Store {
    /// devices_json -> link_target -> max gen/width (normalised), no means query. Ok(None) exactly when link_health would.
    /// `with_drives` also reads the per-drive extras of a storage run (link_change does not need them).
    fn loaded_link(&self, id: RunId, with_drives: bool) -> Result<Option<LoadedParts>, StoreError> {
        let Some(json) = self.run_devices_json(id)? else { return Ok(None) };
        let Ok(v) = serde_json::from_str::<Value>(&json) else { return Ok(None) };
        let Some(target) = link_target(&v) else { return Ok(None) };
        let max_channel = |ch: &str| -> Result<Option<f64>, StoreError> {
            Ok(self.conn.query_row(
                LINK_MAX_SQL,
                params![id, ch],
                |r| r.get::<_, Option<f64>>(0),
            )?)
        };
        let mut drives_loaded: Vec<DriveLoaded> = Vec::new();
        let (gen_max, width_max) = match &target.source {
            LoadedSource::Telemetry { gen_channel, width_channel } => (max_channel(gen_channel)?, max_channel(width_channel)?),
            LoadedSource::Extras => {
                let mut stmt = self.conn.prepare(
                    "SELECT json_extract(j.value, '$.name'), MAX(json_extract(j.value, '$.value')) \
                     FROM iterations i, json_each(i.extra_json) j \
                     WHERE i.run_id = ?1 AND i.extra_json IS NOT NULL AND json_extract(j.value, '$.name') IN (?2, ?3) \
                     GROUP BY 1",
                )?;
                let rows = stmt.query_map(params![id, PCIE_GEN_METRIC, PCIE_WIDTH_METRIC], |r| {
                    Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?))
                })?;
                let (mut g, mut w) = (None, None);
                for row in rows {
                    let (name, val) = row?;
                    if name == PCIE_GEN_METRIC {
                        g = val;
                    } else if name == PCIE_WIDTH_METRIC {
                        w = val;
                    }
                }
                if with_drives {
                    // GLOB, not LIKE: `_` is a LIKE wildcard. A suffix that is not a disk number is skipped.
                    let mut stmt = self.conn.prepare(
                        "SELECT json_extract(j.value, '$.name'), MAX(json_extract(j.value, '$.value')) \
                         FROM iterations i, json_each(i.extra_json) j \
                         WHERE i.run_id = ?1 AND i.extra_json IS NOT NULL \
                         AND (json_extract(j.value, '$.name') GLOB ?2 OR json_extract(j.value, '$.name') GLOB ?3) \
                         GROUP BY 1",
                    )?;
                    let gen_glob = format!("{PCIE_GEN_DRIVE_PREFIX}[0-9]*");
                    let width_glob = format!("{PCIE_WIDTH_DRIVE_PREFIX}[0-9]*");
                    let rows = stmt.query_map(params![id, gen_glob, width_glob], |r| {
                        Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?))
                    })?;
                    let mut by_disk: std::collections::BTreeMap<u32, (Option<f64>, Option<f64>)> = Default::default();
                    for row in rows {
                        let (name, val) = row?;
                        if let Some(disk) = drive_metric_disk(&name, PCIE_GEN_DRIVE_PREFIX) {
                            by_disk.entry(disk).or_default().0 = val;
                        } else if let Some(disk) = drive_metric_disk(&name, PCIE_WIDTH_DRIVE_PREFIX) {
                            by_disk.entry(disk).or_default().1 = val;
                        }
                    }
                    drives_loaded = by_disk.into_iter().map(|(disk, (g, w))| (disk, g, w)).collect();
                }
                (g, w)
            }
            LoadedSource::Unavailable => (None, None),
        };
        Ok(Some((target, norm(gen_max), norm(width_max), drives_loaded)))
    }

    /// loaded_link for each id (Ok(None) skipped) -> link_change_of. Err only on a store error.
    pub fn link_change(&self, ids: &[RunId]) -> Result<Option<LinkChange>, StoreError> {
        if ids.len() < 2 {
            return Ok(None);
        }
        let mut v = Vec::new();
        for &id in ids {
            if let Some((t, g, w, _)) = self.loaded_link(id, false)? {
                v.push(LoadedLink { run_id: id, subject: t.subject, pcie_gen: g, width: w });
            }
        }
        Ok(link_change_of(&v))
    }

    /// None when the run has no devices_json or `link_target` is None.
    pub fn link_health(&self, id: RunId) -> Result<Option<LinkHealth>, StoreError> {
        let Some((target, g, w, drives_loaded)) = self.loaded_link(id, true)? else { return Ok(None) };
        let mut means = Vec::new();
        if matches!(target.subject, LinkSubject::Gpu { .. }) {
            let mut stmt = self.conn.prepare(
                "SELECT json_extract(j.value, '$.name'), AVG(json_extract(j.value, '$.value')) \
                 FROM iterations i, json_each(i.extra_json) j \
                 WHERE i.run_id = ?1 AND i.extra_json IS NOT NULL AND json_extract(j.value, '$.name') IN (?2, ?3, ?4) \
                 GROUP BY 1",
            )?;
            let rows = stmt.query_map(
                params![id, PCIE_RESULT_METRICS[0], PCIE_RESULT_METRICS[1], PCIE_RESULT_METRICS[2]],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)),
            )?;
            for row in rows {
                let (name, val) = row?;
                if let Some(v) = val {
                    means.push((name, v));
                }
            }
        }
        Ok(Some(assess_with_drives(&target, g.map(f64::from), w.map(f64::from), &means, &drives_loaded)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(caps: LinkCaps) -> LinkTarget {
        LinkTarget {
            subject: LinkSubject::Gpu { name: "RTX".into() },
            source: LoadedSource::Unavailable,
            caps,
            drives: Vec::new(),
            not_recorded: NotRecordedReason::NoSamples,
        }
    }

    fn dl(disk: u32, model: &str, max: (u32, u32)) -> DriveLink {
        DriveLink {
            disk: Some(disk),
            model: model.into(),
            max_gen: Some(max.0),
            max_width: Some(max.1),
            loaded_gen: None,
            loaded_width: None,
            verdict: LinkVerdict::NotRecorded,
        }
    }

    fn storage(drives: Vec<DriveLink>) -> LinkTarget {
        let caps = LinkCaps {
            device_max_gen: drives.iter().filter_map(|d| d.max_gen).min(),
            device_max_width: drives.iter().filter_map(|d| d.max_width).min(),
            ..LinkCaps::default()
        };
        LinkTarget {
            subject: LinkSubject::Storage { drives: drives.len() },
            source: LoadedSource::Extras,
            caps,
            drives,
            not_recorded: NotRecordedReason::NoSamples,
        }
    }

    #[test]
    fn not_recorded_reason_texts() {
        use NotRecordedReason::*;
        assert_eq!(NoSensorData.text(), "no GPU sensor data: NVML unavailable or sensors off");
        assert_eq!(NoMatchingSensor.text(), "no NVML sensor matched this GPU");
        assert_eq!(BeforeLinkCapture.text(), "recorded before Stressbench captured the PCIe link");
        assert_eq!(LinkUnreadable.text(), "the drive's PCIe link could not be read");
        assert_eq!(NoSamples.text(), "no usable link reading under load");
    }

    #[test]
    fn drive_metric_disk_parses_digits_only() {
        assert_eq!(drive_metric_disk("pcie_gen_d12", PCIE_GEN_DRIVE_PREFIX), Some(12));
        assert_eq!(drive_metric_disk("pcie_gen_d", PCIE_GEN_DRIVE_PREFIX), None);
        assert_eq!(drive_metric_disk("pcie_gen_d1x", PCIE_GEN_DRIVE_PREFIX), None);
        assert_eq!(drive_metric_disk("pcie_gen_d+1", PCIE_GEN_DRIVE_PREFIX), None);
        assert_eq!(drive_metric_disk("pcie_width_d3", PCIE_GEN_DRIVE_PREFIX), None);
        assert_eq!(drive_metric_disk("pcie_width_d3", PCIE_WIDTH_DRIVE_PREFIX), Some(3));
    }

    #[test]
    fn unknown_disk_in_drives_loaded_falls_back_to_the_aggregate_verdict() {
        let t = storage(vec![dl(1, "A", (4, 4)), dl(2, "B", (3, 4))]);
        // Aggregate is the minimum (Gen3 x4) = the lowest maximum: At, as `assess` says; disk 9 is not a target drive.
        let h = assess_with_drives(&t, Some(3.0), Some(4.0), &[], &[(9, Some(1.0), Some(1.0))]);
        assert_eq!(h.verdict, LinkVerdict::AtCapability);
        assert!(h.drives.is_empty());
        assert_eq!(h, assess(&t, Some(3.0), Some(4.0), &[]));
        // A matching disk whose values are all rejected by norm does not switch to per-drive mode either.
        let h = assess_with_drives(&t, Some(3.0), Some(4.0), &[], &[(1, Some(0.0), Some(f64::NAN))]);
        assert!(h.drives.is_empty());
        assert_eq!(h.verdict, LinkVerdict::AtCapability);
    }

    #[test]
    fn per_drive_judgement_names_the_hidden_drive() {
        let t = storage(vec![dl(1, "Fast", (4, 4)), dl(2, "Slow", (3, 4))]);
        let loaded = [(1, Some(3.0), Some(4.0)), (2, Some(3.0), Some(4.0))];
        let h = assess_with_drives(&t, Some(3.0), Some(4.0), &[], &loaded);
        assert_eq!(h.verdict, LinkVerdict::BelowCapability);
        assert_eq!(h.drives[0].verdict, LinkVerdict::BelowCapability);
        assert_eq!(h.drives[1].verdict, LinkVerdict::AtCapability);
        assert_eq!((h.drives[0].loaded_gen, h.drives[0].loaded_width), (Some(3), Some(4)));
        assert_eq!(
            h.warning().unwrap(),
            "NVMe link ran below the drive's capability under load: PhysicalDrive1 (Fast) Gen3 x4 vs Gen4 x4 (the slot may be the limit)."
        );
    }

    #[test]
    fn per_drive_warning_without_model_or_disk_and_with_two_below() {
        let mut unnumbered = dl(0, "M", (4, 4));
        unnumbered.disk = None;
        let t = storage(vec![dl(5, "", (4, 8)), unnumbered]);
        let mut h = assess_with_drives(&t, Some(3.0), Some(4.0), &[], &[(5, Some(3.0), Some(4.0))]);
        // The second drive has no loaded entry (a drive without a disk number cannot match one): not listed.
        assert_eq!(h.drives[1].verdict, LinkVerdict::NotRecorded);
        assert_eq!(
            h.warning().unwrap(),
            "NVMe link ran below the drive's capability under load: PhysicalDrive5 Gen3 x4 vs Gen4 x8 (the slot may be the limit)."
        );
        // Both below, the unnumbered one named by position.
        h.drives[1].verdict = LinkVerdict::BelowCapability;
        h.drives[1].loaded_gen = Some(2);
        h.drives[1].loaded_width = Some(4);
        assert!(
            h.warning().unwrap().contains(": PhysicalDrive5 Gen3 x4 vs Gen4 x8; drive 2 (M) Gen2 x4 vs Gen4 x4 (the slot"),
            "{:?}",
            h.warning()
        );
    }

    #[test]
    fn per_drive_unknown_maximum_is_capability_unknown_not_the_cross_drive_verdict() {
        let mut unknown = dl(1, "U", (4, 4));
        unknown.max_gen = None;
        unknown.max_width = None;
        let t = storage(vec![unknown, dl(2, "V", (3, 4))]);
        // Aggregate Gen2 x2 would be Below by the old check; per drive only disk 1 has readings and no maximum.
        let h = assess_with_drives(&t, Some(2.0), Some(2.0), &[], &[(1, Some(4.0), Some(4.0))]);
        assert_eq!(h.verdict, LinkVerdict::CapabilityUnknown);
        assert_eq!(h.drives[0].verdict, LinkVerdict::CapabilityUnknown);
        assert_eq!(h.drives[1].verdict, LinkVerdict::NotRecorded);
        assert_eq!(h.warning(), None);
    }

    #[test]
    fn not_recorded_reason_only_when_not_recorded() {
        let mut t = target(LinkCaps::default());
        t.not_recorded = NotRecordedReason::NoMatchingSensor;
        let h = assess(&t, None, None, &[]);
        assert_eq!(h.not_recorded_reason, Some(NotRecordedReason::NoMatchingSensor));
        assert!(h.summary_line().starts_with("PCIe link (RTX): not recorded under load (no NVML sensor matched this GPU)"));
        assert_eq!(assess(&t, Some(4.0), Some(8.0), &[]).not_recorded_reason, None);
    }

    #[test]
    fn lane_table() {
        assert_eq!(lane_gbs(1), Some(0.25));
        assert_eq!(lane_gbs(2), Some(0.5));
        let g3 = lane_gbs(3).unwrap();
        assert!((g3 - 0.984_615).abs() < 1e-5);
        assert!((lane_gbs(4).unwrap() - 2.0 * g3).abs() < 1e-12);
        assert!((lane_gbs(5).unwrap() - 4.0 * g3).abs() < 1e-12);
        assert!((lane_gbs(6).unwrap() - 7.5625).abs() < 1e-12);
        assert_eq!(lane_gbs(0), None);
        assert_eq!(lane_gbs(7), None);
    }

    #[test]
    fn link_text_shapes() {
        assert_eq!(link_text(Some(5), Some(16)), "Gen5 x16");
        assert_eq!(link_text(Some(5), None), "Gen5 x?");
        assert_eq!(link_text(None, Some(4)), "Gen? x4");
        assert_eq!(link_text(None, None), "unknown");
    }

    #[test]
    fn unknown_capability() {
        let h = assess(&target(LinkCaps::default()), Some(4.0), Some(16.0), &[]);
        assert_eq!(h.verdict, LinkVerdict::CapabilityUnknown);
        assert!(h.summary_line().ends_with("capability unknown"));
        assert_eq!(h.warning(), None);
    }

    #[test]
    fn nan_and_zero_are_not_recorded() {
        let h = assess(&target(LinkCaps::default()), Some(f64::NAN), Some(0.0), &[]);
        assert_eq!(h.verdict, LinkVerdict::NotRecorded);
        assert_eq!((h.loaded_gen, h.loaded_width), (None, None));
    }

    fn ll(id: RunId, subject: &LinkSubject, g: Option<u32>, w: Option<u32>) -> LoadedLink {
        LoadedLink { run_id: id, subject: subject.clone(), pcie_gen: g, width: w }
    }

    fn gpu(name: &str) -> LinkSubject {
        LinkSubject::Gpu { name: name.into() }
    }

    #[test]
    fn link_change_order_and_wording() {
        let s = gpu("RTX 5080");
        let items = [ll(9, &s, Some(4), Some(16)), ll(5, &s, Some(5), Some(16)), ll(3, &s, Some(5), Some(16))];
        let c = link_change_of(&items).unwrap();
        assert_eq!(c.links, vec![("Gen5 x16".to_string(), vec![3, 5]), ("Gen4 x16".to_string(), vec![9])]);
        let text = c.to_string();
        assert!(text.contains("Gen5 x16 (runs 3, 5) · Gen4 x16 (run 9)"), "{text}");
    }

    #[test]
    fn link_change_full_display() {
        let s = gpu("RTX 5080");
        let mut items: Vec<LoadedLink> = [3, 5, 7, 11, 13].iter().map(|&i| ll(i, &s, Some(5), Some(16))).collect();
        items.push(ll(9, &s, Some(4), Some(16)));
        let c = link_change_of(&items).unwrap();
        assert_eq!(c.links[0].1, vec![3, 5, 7, 11, 13]);
        assert_eq!(
            c.to_string(),
            "PCIe link under load differs between runs (RTX 5080): Gen5 x16 (runs 3, 5, 7, +2 more) · Gen4 x16 (run 9); a throughput difference may come from the link (card seating, BIOS PCIe setting, riser), not degradation"
        );
    }

    #[test]
    fn link_change_none_cases() {
        let s = gpu("RTX");
        assert!(link_change_of(&[ll(1, &s, Some(5), Some(16)), ll(2, &s, Some(5), Some(16))]).is_none());
        assert!(link_change_of(&[ll(1, &s, Some(5), Some(16)), ll(2, &s, None, None)]).is_none());
        assert!(link_change_of(&[ll(1, &s, Some(5), Some(16)), ll(2, &s, None, Some(8))]).is_none());
        assert!(link_change_of(&[ll(1, &gpu("A"), Some(5), Some(16)), ll(2, &gpu("B"), Some(4), Some(16))]).is_none());
        assert!(link_change_of(&[]).is_none());
    }

    #[test]
    fn link_change_storage_wording() {
        let two = LinkSubject::Storage { drives: 2 };
        let t = link_change_of(&[ll(1, &two, Some(4), Some(4)), ll(2, &two, Some(3), Some(4))]).unwrap().to_string();
        assert!(t.contains("(2 NVMe drives)") && t.contains("drive seating, BIOS PCIe setting, slot or adapter"), "{t}");
        let one = LinkSubject::Storage { drives: 1 };
        let t = link_change_of(&[ll(1, &one, Some(4), Some(4)), ll(2, &one, Some(3), Some(4))]).unwrap().to_string();
        assert!(t.contains("(NVMe drive)"), "{t}");
    }
}
