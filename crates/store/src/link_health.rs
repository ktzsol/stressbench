//! PCIe link health of the stressed device, recomputed on read; nothing is persisted.
use crate::{RunId, Store, StoreError, stressed_gpu};
use rusqlite::params;
use serde_json::Value;

/// Storage iteration extra (worst drive), NVML channel suffix.
pub const PCIE_GEN_METRIC: &str = "pcie_gen";
/// Storage iteration extra (worst drive), NVML channel suffix.
pub const PCIE_WIDTH_METRIC: &str = "pcie_width";
/// gpu.pcie headline extras, in display order.
pub const PCIE_RESULT_METRICS: [&str; 3] = ["result.h2d_gbs", "result.d2h_gbs", "result.bidir_gbs"];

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

/// Which device to judge and how.
#[derive(Debug, Clone, PartialEq)]
pub struct LinkTarget {
    pub subject: LinkSubject,
    pub source: LoadedSource,
    pub caps: LinkCaps,
}

/// Outcome of comparing the loaded link with the capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum LinkVerdict {
    AtCapability,
    BelowCapability,
    NotRecorded,
    CapabilityUnknown,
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
}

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
            let (source, caps) = match &sg.telemetry_prefix {
                Some(p) => {
                    let entry = devices
                        .get("telemetry")
                        .and_then(Value::as_array)
                        .and_then(|a| a.iter().find(|d| d.get("channel_prefix").and_then(Value::as_str) == Some(p)));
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
                    )
                }
                None => (LoadedSource::Unavailable, LinkCaps::default()),
            };
            Some(LinkTarget { subject: LinkSubject::Gpu { name }, source, caps })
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
            Some(LinkTarget { subject: LinkSubject::Storage { drives: drives.len() }, source: LoadedSource::Extras, caps })
        }
        _ => None,
    }
}

fn norm(x: Option<f64>) -> Option<u32> {
    let x = x?;
    if x.is_finite() && x >= 1.0 { u32::try_from(x.round() as i64).ok() } else { None }
}

/// Pure verdict. `loaded_*` are raw maxima from telemetry/extras; `means` are (metric name, mean GB/s) pairs.
pub fn assess(target: &LinkTarget, loaded_gen: Option<f64>, loaded_width: Option<f64>, means: &[(String, f64)]) -> LinkHealth {
    let lg = norm(loaded_gen);
    let lw = norm(loaded_width);
    let caps = target.caps;
    let ref_gen = caps.slot_max_gen.or(caps.device_max_gen);
    let ref_width = caps.slot_max_width.or(caps.device_max_width);
    let verdict = if lg.is_none() && lw.is_none() {
        LinkVerdict::NotRecorded
    } else {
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
    };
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
    LinkHealth { subject: target.subject.clone(), loaded_gen: lg, loaded_width: lw, caps, verdict, slot_limited, throughput }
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
            format!("PCIe link{label}: not recorded under load")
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
        Some(match self.subject {
            LinkSubject::Gpu { .. } if c.slot_max_gen.is_some() || c.slot_max_width.is_some() => format!(
                "PCIe link ran below the slot's capability under load: {loaded} vs {}. Check the card is fully seated, the BIOS PCIe link setting and any riser cable.",
                link_text(c.slot_max_gen.or(c.device_max_gen), c.slot_max_width.or(c.device_max_width))
            ),
            LinkSubject::Gpu { .. } => format!(
                "PCIe link ran below the GPU's capability under load: {loaded} vs {} (the slot may be the limit).",
                link_text(c.device_max_gen, c.device_max_width)
            ),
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

/// Target plus normalised loaded gen / width.
type LoadedParts = (LinkTarget, Option<u32>, Option<u32>);

pub(crate) const LINK_MAX_SQL: &str = "SELECT MAX(value) FROM telemetry WHERE run_id = ?1 AND channel = ?2";

impl Store {
    /// devices_json -> link_target -> max gen/width (normalised), no means query. Ok(None) exactly when link_health would.
    fn loaded_link(&self, id: RunId) -> Result<Option<LoadedParts>, StoreError> {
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
                (g, w)
            }
            LoadedSource::Unavailable => (None, None),
        };
        Ok(Some((target, norm(gen_max), norm(width_max))))
    }

    /// loaded_link for each id (Ok(None) skipped) -> link_change_of. Err only on a store error.
    pub fn link_change(&self, ids: &[RunId]) -> Result<Option<LinkChange>, StoreError> {
        if ids.len() < 2 {
            return Ok(None);
        }
        let mut v = Vec::new();
        for &id in ids {
            if let Some((t, g, w)) = self.loaded_link(id)? {
                v.push(LoadedLink { run_id: id, subject: t.subject, pcie_gen: g, width: w });
            }
        }
        Ok(link_change_of(&v))
    }

    /// None when the run has no devices_json or `link_target` is None.
    pub fn link_health(&self, id: RunId) -> Result<Option<LinkHealth>, StoreError> {
        let Some((target, g, w)) = self.loaded_link(id)? else { return Ok(None) };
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
        Ok(Some(assess(&target, g.map(f64::from), w.map(f64::from), &means)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn target(caps: LinkCaps) -> LinkTarget {
        LinkTarget { subject: LinkSubject::Gpu { name: "RTX".into() }, source: LoadedSource::Unavailable, caps }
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
