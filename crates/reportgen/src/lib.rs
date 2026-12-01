//! Human-readable report export (Markdown and self-contained HTML) for a run and for a comparison.
#![forbid(unsafe_code)]

mod compare;
mod doc;
mod run;

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use store::RunId;

/// Output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Markdown.
    Markdown,
    /// Self-contained HTML.
    Html,
}

impl Format {
    /// File extension without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Html => "html",
        }
    }
}

/// When and by what the report was generated.
#[derive(Debug, Clone)]
pub struct Meta {
    /// RFC 3339, seconds precision.
    pub generated_at: String,
    /// `YYYYmmdd-HHMMSS`, for file names.
    pub file_ts: String,
    /// Stressbench version.
    pub version: String,
}

impl Meta {
    /// Local time now, this crate's version.
    pub fn now() -> Self {
        let now = chrono::Local::now();
        Self {
            generated_at: now.to_rfc3339_opts(chrono::SecondsFormat::Secs, false),
            file_ts: now.format("%Y%m%d-%H%M%S").to_string(),
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }
}

/// Everything a single-run report needs.
#[derive(Debug, Clone)]
pub struct RunReport {
    /// Stored run.
    pub detail: store::RunDetail,
    /// Parsed summary (None while unfinished).
    pub summary: Option<engine::RunSummary>,
    /// Per-repeat clock points (None if they could not be loaded).
    pub points: Option<store::RunPoints>,
    /// Per-core quality map (None for unpinned or non-cpu runs, or when it could not be loaded).
    pub core_map: Option<store::CoreMap>,
    /// PCIe link health of the stressed GPU / NVMe drives (None for other workloads or when unavailable).
    pub link: Option<store::LinkHealth>,
}

/// Loads a run. `get_run` and the summary are fatal on error; the repeat points are optional.
pub fn gather_run(store: &store::Store, id: RunId) -> Result<RunReport, store::StoreError> {
    let detail = store.get_run(id)?;
    let summary = store.summary(id)?;
    let points = store.repeat_points(id).ok();
    let core_map = store.core_map(id).ok().flatten();
    let link = store.link_health(id).ok().flatten();
    Ok(RunReport { detail, summary, points, core_map, link })
}

fn render(title: &str, blocks: &[doc::Block], fmt: Format) -> String {
    match fmt {
        Format::Markdown => doc::to_markdown(blocks),
        Format::Html => doc::to_html(title, blocks),
    }
}

/// Renders a single-run report.
pub fn render_run(r: &RunReport, fmt: Format, meta: &Meta) -> String {
    let (title, blocks) = run::run_blocks(r, meta);
    render(&title, &blocks, fmt)
}

/// Renders a comparison. `reg`: `Some(Ok)` adds the regression section, `Some(Err(msg))` a warning in its place,
/// `None` omits it.
pub fn render_compare(
    c: &store::compare::CompareReport,
    reg: Option<Result<&store::RegressionReport, &str>>,
    fmt: Format,
    meta: &Meta,
) -> String {
    let (title, blocks) = compare::compare_blocks(c, reg, meta);
    render(&title, &blocks, fmt)
}

/// `%LOCALAPPDATA%\Stressbench\reports`, else `./reports`.
pub fn default_reports_dir() -> PathBuf {
    match std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()) {
        Some(base) => PathBuf::from(base).join("Stressbench").join("reports"),
        None => PathBuf::from("reports"),
    }
}

/// File stem of a run report: `run-<id>-<file_ts>`.
pub fn run_stem(id: RunId, meta: &Meta) -> String {
    format!("run-{id}-{}", meta.file_ts)
}

/// File stem of a comparison report: `compare-<workload>-<file_ts>`, the workload id sanitised for file names.
pub fn compare_stem(workload_id: &str, meta: &Meta) -> String {
    let w: String =
        workload_id.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' }).collect();
    format!("compare-{w}-{}", meta.file_ts)
}

/// Writes `dir/<stem>.<ext>` (creating `dir`), never overwriting: an existing file makes it try `<stem>-2`, `-3`, ...
pub fn write_report(dir: &Path, stem: &str, fmt: Format, content: &str) -> io::Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let ext = fmt.extension();
    let mut last = io::Error::from(io::ErrorKind::AlreadyExists);
    for n in 1..=1000 {
        let name = if n == 1 { format!("{stem}.{ext}") } else { format!("{stem}-{n}.{ext}") };
        let path = dir.join(name);
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                f.write_all(content.as_bytes())?;
                return Ok(path);
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => last = e,
            Err(e) => return Err(e),
        }
    }
    Err(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use analysis::{group_by_label, sample_stats, welch};
    use engine::{RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
    use store::compare::{CompareReport, GroupReport};
    use workload_api::{Descriptor, Mode, Requirements, WorkloadClass};

    fn meta() -> Meta {
        Meta { generated_at: "2026-01-02T03:04:05+00:00".into(), file_ts: "20260102-030405".into(), version: "9.9.9".into() }
    }

    fn temp_dir() -> PathBuf {
        std::env::temp_dir().join(format!("sb-reportgen-{}", uuid::Uuid::new_v4()))
    }

    fn compare_report(mixed: Option<String>) -> CompareReport {
        let rows: Vec<(i64, Option<String>, Vec<f64>)> = vec![
            (1, Some("base<x>".into()), vec![100.0, 101.0, 99.0]),
            (2, Some("fast".into()), vec![110.0, 111.0, 109.0]),
        ];
        let groups: Vec<GroupReport> = group_by_label(&rows)
            .into_iter()
            .enumerate()
            .map(|(i, g)| GroupReport {
                run_means: Vec::new(),
                errors: 0,
                vs_baseline: if i == 0 { None } else { welch(&sample_stats(&rows[0].2).unwrap(), &g.stats.unwrap()) },
                group: g,
            })
            .collect();
        CompareReport { workload_id: "w/x".into(), baseline: 0, groups, notes: Vec::new(), mixed }
    }

    fn point(repeat: u32, ops: f64, mhz: Option<f64>) -> store::RepeatPoint {
        let clock = match mhz {
            Some(m) => Ok(store::ClockStats { mean_mhz: m, min_mhz: m, max_mhz: m, samples: 5 }),
            None => Err(store::NoClockReason::NoClockChannel),
        };
        store::RepeatPoint { repeat, ops_per_sec: ops, clock, ops_per_mhz: mhz.map(|m| ops / m) }
    }

    fn regression_report() -> store::RegressionReport {
        let run = |id: i64, label: &str, ops: [f64; 3], mhz: Option<f64>| store::RunPoints {
            run_id: id,
            label: Some(label.into()),
            repeats: ops.iter().enumerate().map(|(i, o)| point(i as u32, *o, mhz)).collect(),
        };
        let input = store::RegressionInput {
            workload_id: "w".into(),
            labels: Vec::new(),
            runs: vec![
                run(1, "a", [100.0, 101.0, 99.0], Some(4000.0)),
                run(2, "b", [90.0, 91.0, 89.0], Some(4000.0)),
                run(3, "c", [80.0, 81.0, 79.0], None),
            ],
            notes: Vec::new(),
            mixed: None,
        };
        input.report(&analysis::RegressionParams::default())
    }

    #[test]
    fn compare_has_title_label_columns_baseline_and_footer() {
        let c = compare_report(None);
        let reg = regression_report();
        assert!(reg.progression.peak_before_regression.is_some());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, Some(Ok(&reg)), fmt, &meta());
            assert!(out.contains("Stressbench comparison — w/x"), "{out}");
            assert!(out.contains("vs baseline") && out.contains("baseline"), "{out}");
            for col in store::COLUMNS {
                assert!(out.contains(col), "missing {col}");
            }
            assert!(out.contains("a (peak)"), "{out}");
            assert!(out.contains("Generated by Stressbench 9.9.9 at 2026-01-02T03:04:05+00:00"));
            assert!(out.contains("Peak before regression (clock-normalised)"));
            assert!(out.contains("run 3: no reference clock in 3/3 repeats"), "{out}");
        }
        let html = render_compare(&c, None, Format::Html, &meta());
        assert!(html.contains("base&lt;x&gt;") && !html.contains("base<x>"));
        assert!(!html.contains("clock-normalised"));
        assert!(html.contains("<svg"));
    }

    #[test]
    fn compare_regression_error_and_mixed_warning() {
        let c = compare_report(Some("runs have differing configurations".into()));
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_compare(&c, Some(Err("not enough runs")), fmt, &meta());
            assert!(out.contains("not enough runs"), "{out}");
            assert!(out.contains("runs have differing configurations"));
            assert!(out.contains("Warning:"));
        }
    }

    fn descriptor() -> Descriptor {
        Descriptor {
            id: "t.x".into(),
            version: "1".into(),
            class: WorkloadClass::Cpu,
            name: "x".into(),
            description: "x".into(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "op".into(),
            requirements: Requirements::default(),
            contract_version: 1,
        }
    }

    fn started(label: &str, system: engine::SystemInfo) -> RunEvent {
        let mut spec = RunSpec::new("t.x", Mode::Bench);
        spec.label = Some(label.into());
        RunEvent::Started {
            run_id: uuid::Uuid::new_v4(),
            started_at: chrono::Utc::now(),
            spec,
            descriptor: descriptor(),
            resolved_params: serde_json::json!({"size": 4}),
            threads: 1,
            channels: Vec::new(),
            system,
            affinity: Vec::new(),
            cycle: Vec::new(),
        }
    }

    fn repeat(i: u32, ops_per_sec: f64) -> RepeatSummary {
        RepeatSummary { repeat: i, wall_ns: 10, busy_ns: 9, ops: 5, bytes: 6, ops_per_sec, iterations: 2, errors: 0 }
    }

    fn seeded_store() -> store::Store {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut sys = engine::SystemInfo::default();
        sys.cpu.brand = "Test CPU <9000>".into();
        sys.memory_total_bytes = 16 << 30;
        sys.firmware.bios_vendor = Some("ACME".into());
        let mut rec = store.recorder();
        rec.record(&started("lbl", sys)).unwrap();
        let reps = vec![repeat(0, 100.0), repeat(1, 110.0)];
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 20,
            iterations: 2,
            errors: 0,
            repeats: reps,
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        store
    }

    #[test]
    fn run_report_end_to_end_from_a_temp_store() {
        let store = seeded_store();
        let r = gather_run(&store, 1).unwrap();
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Stressbench run #1 — t.x"), "{out}");
            assert!(out.contains("lbl"));
            assert!(out.contains("Generated by Stressbench 9.9.9"));
            assert!(out.contains("Ops/s per repeat") || fmt == Format::Markdown);
            assert!(out.contains("16.0 GiB") && out.contains("ACME"), "{out}");
            assert!(out.contains("size"), "{out}");
        }
        let html = render_run(&r, Format::Html, &meta());
        assert!(html.contains("Test CPU &lt;9000&gt;") && !html.contains("<9000>"));
        assert!(gather_run(&store, 99).is_err());
    }

    #[test]
    fn run_report_flags_same_clock_drift() {
        let store = seeded_store();
        let mut r = gather_run(&store, 1).unwrap();
        r.detail.row.workload_id = "cpu.x".into();
        let ys = [100.0, 97.0, 96.0, 95.7, 95.6];
        let mut sum = r.summary.clone().unwrap();
        sum.repeats = ys.iter().enumerate().map(|(i, y)| repeat(i as u32, *y)).collect();
        r.summary = Some(sum);
        r.points = Some(store::RunPoints {
            run_id: 1,
            label: None,
            repeats: ys
                .iter()
                .enumerate()
                .map(|(i, y)| store::RepeatPoint {
                    repeat: i as u32,
                    ops_per_sec: *y,
                    clock: Ok(store::ClockStats { mean_mhz: 4500.0, min_mhz: 4500.0, max_mhz: 4500.0, samples: 5 }),
                    ops_per_mhz: Some(*y / 4500.0),
                })
                .collect(),
        });
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("at a steady effective clock") && out.contains("not explained by the clock"), "{out}");
            assert!(out.contains("Warning:"));
        }
    }

    #[test]
    fn run_report_shows_stressed_gpu_only_with_devices_json() {
        let store = seeded_store();
        let mut r = gather_run(&store, 1).unwrap();
        for fmt in [Format::Markdown, Format::Html] {
            assert!(!render_run(&r, fmt, &meta()).contains("Stressed GPU"));
        }
        r.detail.devices_json = Some(
            serde_json::json!({
                "telemetry": [{"provider": "nvml", "channel_prefix": "nvml.gpu1_", "name": "RTX", "pci_bus_id": "00000000:0A:00.0"}],
                "workload": {"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "0000:0a:00.0", "luid": null}
            })
            .to_string(),
        );
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Stressed GPU"), "{out}");
            assert!(out.contains("RTX · Vulkan device 0 · PCI 0000:0a:00.0 · telemetry nvml.gpu1 (matched by pci)"), "{out}");
        }
    }

    #[test]
    fn run_report_skips_nameless_gpu_and_plugin_only_workload_info() {
        let store = seeded_store();
        let mut r = gather_run(&store, 1).unwrap();
        for w in [
            serde_json::json!({"kind": "gpu", "name": ""}),
            serde_json::json!({"kind": "gpu"}),
            serde_json::json!({"plugin": {"name": "p", "version": "1"}}),
        ] {
            r.detail.devices_json = Some(serde_json::json!({"telemetry": [], "workload": w}).to_string());
            for fmt in [Format::Markdown, Format::Html] {
                assert!(!render_run(&r, fmt, &meta()).contains("Stressed GPU"));
            }
        }
    }

    #[test]
    fn run_report_shows_pcie_link_health_for_gpu_runs_only() {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut rec = store.recorder();
        let id = rec.record(&started("g", engine::SystemInfo::default())).unwrap().unwrap();
        let dev = serde_json::json!({
            "provider": "nvml", "channel_prefix": "nvml.gpu0_", "name": "RTX", "pci_bus_id": "00000000:01:00.0",
            "pcie": {"max_gen": 5, "max_width": 16, "device_max_gen": 5, "device_max_width": 16}
        });
        rec.record(&RunEvent::TelemetryDevices { t_ns: 0, devices: vec![serde_json::from_value(dev).unwrap()] }).unwrap();
        rec.record(&RunEvent::WorkloadInfo {
            repeat: 0,
            worker: 0,
            t_ns: 1,
            info: serde_json::json!({"kind": "gpu", "name": "RTX", "vulkan_index": 0, "pci_bus_id": "00000000:01:00.0", "luid": null}),
        })
        .unwrap();
        let readings = |g: f64| -> Vec<_> {
            [("nvml.gpu0_pcie_gen", g), ("nvml.gpu0_pcie_width", 16.0)]
                .iter()
                .map(|(c, v)| serde_json::from_value(serde_json::json!({"channel": c, "value": v})).unwrap())
                .collect()
        };
        rec.record(&RunEvent::Telemetry { t_ns: 2, readings: readings(1.0) }).unwrap();
        rec.record(&RunEvent::Telemetry { t_ns: 3, readings: readings(3.0) }).unwrap();
        rec.finish().unwrap();
        let r = gather_run(&store, id).unwrap();
        let out = render_run(&r, Format::Markdown, &meta());
        assert!(out.contains("ran below the slot's capability"), "{out}");
        assert!(out.contains("Gen3 x16 under load"), "{out}");
        let cpu = gather_run(&seeded_store(), 1).unwrap();
        assert!(!render_run(&cpu, Format::Markdown, &meta()).contains("PCIe link"));
    }

    /// Core 0 = LPs 0,1; core 1 = LPs 2,3.
    fn core_system() -> engine::SystemInfo {
        let core = |id: u32, a: u8| serde_json::json!({"id": id, "lps": [{"group": 0, "number": a}, {"group": 0, "number": a + 1}]});
        serde_json::from_value(serde_json::json!({"topology": {"cores": [core(0, 0), core(1, 2)]}})).unwrap()
    }

    /// A core-cycle run: core 0 for 0-300 ms, core 1 for 350-700 ms (core 1 runs 4 % below its requested clock).
    fn record_core_cycle(store: &mut store::Store, finish: bool) -> RunId {
        let mut ev = started("cc", core_system());
        if let RunEvent::Started { spec, descriptor, .. } = &mut ev {
            spec.workload_id = "cpu.t".into();
            descriptor.id = "cpu.t".into();
            spec.pinning = engine::Pinning::CoreCycle;
        }
        let mut rec = store.recorder();
        let id = rec.record(&ev).unwrap().unwrap();
        for k in 0..=7u64 {
            let readings: Vec<_> = [
                ("amd.core0_active_clock", 5000.0),
                ("amd.core0_req_clock", 5000.0),
                ("amd.core1_active_clock", 4800.0),
                ("amd.core1_req_clock", 5000.0),
            ]
            .iter()
            .map(|(c, v)| serde_json::from_value(serde_json::json!({"channel": c, "value": v})).unwrap())
            .collect();
            rec.record(&RunEvent::Telemetry { t_ns: k * 100_000_000, readings }).unwrap();
        }
        let it = |t_ms: u64, n: u8| {
            RunEvent::Iteration(engine::IterationRecord {
                repeat: 0,
                worker: 0,
                index: t_ms / 10,
                t_start_ns: t_ms * 1_000_000,
                duration_ns: 10_000_000,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: Some(engine::LogicalProcessor { group: 0, number: n }),
            })
        };
        for t in (0..300).step_by(10) {
            rec.record(&it(t, 0)).unwrap();
        }
        for t in (350..700).step_by(10) {
            rec.record(&it(t, 2)).unwrap();
        }
        if finish {
            rec.record(&RunEvent::Finished(RunSummary {
                status: RunStatus::Completed,
                wall_ns: 700_000_000,
                iterations: 65,
                errors: 0,
                repeats: vec![repeat(0, 100.0)],
                failure: None,
                hw_errors: 0,
                hw_memory_errors: 0,
                hw_sources: Vec::new(),
                abort: None,
                abandoned_workers: 0,
            }))
            .unwrap();
        }
        // Without a Finished event, finish() marks the run interrupted (cause RecorderClosed).
        rec.finish().unwrap();
        id
    }

    #[test]
    fn run_report_has_per_core_quality_section() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = record_core_cycle(&mut store, true);
        let r = gather_run(&store, id).unwrap();
        assert!(r.core_map.is_some());
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("Per-core quality"), "{out}");
            assert!(out.contains("stretched") && out.contains("clean"), "{out}");
            assert!(!out.contains("suspect core"), "{out}");
        }
        // no core map -> no section
        let mut r = r;
        r.core_map = None;
        assert!(!render_run(&r, Format::Markdown, &meta()).contains("Per-core quality"));
    }

    #[test]
    fn interrupted_core_cycle_report_names_the_suspect_core() {
        let mut store = store::Store::open_in_memory().unwrap();
        let id = record_core_cycle(&mut store, false);
        let r = gather_run(&store, id).unwrap();
        let m = r.core_map.as_ref().expect("core map");
        assert!(m.interrupted, "{:?}", r.detail.row.status);
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("suspect core 1: the run was interrupted while this core was loaded"), "{out}");
        }
    }

    #[test]
    fn run_report_without_system_info_and_unfinished() {
        let mut store = store::Store::open_in_memory().unwrap();
        let mut rec = store.recorder();
        rec.record(&started("open", engine::SystemInfo::default())).unwrap();
        std::mem::forget(rec); // finish()/drop would mark the run interrupted; this models a killed process
        let mut r = gather_run(&store, 1).unwrap();
        r.detail.system_json = None;
        for fmt in [Format::Markdown, Format::Html] {
            let out = render_run(&r, fmt, &meta());
            assert!(out.contains("System information was not recorded for this run."), "{out}");
            assert!(out.contains("Run did not finish; no per-repeat data."));
            assert!(out.contains("unfinished"));
        }
    }

    #[test]
    fn system_section_uses_only_the_allowlist() {
        let sys = serde_json::json!({
            "hostname": "SECRET-HOST", "username": "secret-user", "serial": "SN123",
            "cpu": {"brand": "CPU X", "vendor": "V", "family": 25, "model": 97, "stepping": 2},
            "os": {"build": 26200, "ubr": 5, "display_version": "25H2", "product_name": "Windows 11 Pro"},
            "memory_total_bytes": 17179869184u64,
            "topology": {"cores": [{"lps": [{}, {}]}, {"lps": [{}]}]},
            "firmware": {"bios_vendor": "B", "bios_version": "1.2", "board_manufacturer": "M", "board_product": "P",
                         "system_serial": "SN999"}
        });
        let rows = run::system_rows(&sys);
        let text = format!("{rows:?}");
        assert!(!text.contains("SECRET") && !text.contains("SN123") && !text.contains("SN999"), "{text}");
        assert!(text.contains("Windows 11 Pro 25H2 (build 26200.5)"));
        assert!(text.contains("\"Cores\", \"2\"") && text.contains("\"Logical processors\", \"3\""), "{text}");
        assert!(text.contains("V family 25 model 97 stepping 2"));
    }

    #[test]
    fn system_section_memory_modules() {
        let a = serde_json::json!({"locator": "DIMM_A2", "size_mib": 16384, "memory_type": "DDR5", "speed_mts": 4800,
            "configured_speed_mts": 6000, "manufacturer": "G.Skill", "part_number": "F5-6000J3038F16G",
            "serial": "SN-DIMM-1"});
        let mut b = a.clone();
        b["locator"] = "DIMM_B2".into();
        let c = serde_json::json!({"locator": "DIMM_A1", "size_mib": 8192, "memory_type": "DDR5", "speed_mts": 4800,
            "configured_speed_mts": 4800, "manufacturer": "Kingston", "part_number": "KF548C38-8"});
        let d = serde_json::json!({"locator": "DIMM_X"});
        let sys = serde_json::json!({"firmware": {"memory_devices": [a, b, c, d]}});
        let rows = run::system_rows(&sys);
        let find = |n: &str| rows.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
        assert_eq!(
            find("Memory modules"),
            Some("2 × 16 GiB DDR5 6000 MT/s (rated 4800) G.Skill F5-6000J3038F16G; 1 × 8 GiB DDR5 4800 MT/s Kingston KF548C38-8")
        );
        assert_eq!(find("Memory slots"), Some("DIMM_A2, DIMM_B2, DIMM_A1, DIMM_X"));
        assert!(!format!("{rows:?}").contains("SN-DIMM-1"));
        let e = serde_json::json!({"locator": "DIMM 1", "bank_locator": "P0 CHANNEL A", "size_mib": 16384,
            "memory_type": "DDR5", "speed_mts": 6000, "configured_speed_mts": 6000, "manufacturer": "CORSAIR",
            "part_number": "CMH32GX5M2B6000Z30"});
        let mut f = e.clone();
        f["bank_locator"] = "P0 CHANNEL B".into();
        let rows = run::system_rows(&serde_json::json!({"firmware": {"memory_devices": [e, f]}}));
        let find = |n: &str| rows.iter().find(|(k, _)| k == n).map(|(_, v)| v.as_str());
        assert_eq!(find("Memory slots"), Some("P0 CHANNEL A DIMM 1, P0 CHANNEL B DIMM 1"));
        assert_eq!(find("Memory modules"), Some("2 × 16 GiB DDR5 6000 MT/s CORSAIR CMH32GX5M2B6000Z30"));
        for sys in [serde_json::json!({"firmware": {}}), serde_json::json!({"firmware": {"memory_devices": []}})] {
            let rows = run::system_rows(&sys);
            assert!(rows.iter().all(|(k, _)| k != "Memory modules" && k != "Memory slots"), "{rows:?}");
        }
    }

    #[test]
    fn stems_and_formats() {
        assert_eq!(run_stem(7, &meta()), "run-7-20260102-030405");
        assert_eq!(compare_stem("a/b:c.d-e_f g", &meta()), "compare-a_b_c.d-e_f_g-20260102-030405");
        assert_eq!((Format::Markdown.extension(), Format::Html.extension()), ("md", "html"));
        assert!(default_reports_dir().ends_with("reports"));
    }

    #[test]
    fn write_report_never_overwrites() {
        let dir = temp_dir().join("nested");
        let a = write_report(&dir, "stem", Format::Html, "one").unwrap();
        let b = write_report(&dir, "stem", Format::Html, "two").unwrap();
        let c = write_report(&dir, "stem", Format::Markdown, "md").unwrap();
        assert_eq!(a.file_name().unwrap(), "stem.html");
        assert!(b.to_string_lossy().ends_with("stem-2.html"), "{b:?}");
        assert_eq!(c.file_name().unwrap(), "stem.md");
        assert_eq!(std::fs::read_to_string(&a).unwrap(), "one");
        assert_eq!(std::fs::read_to_string(&b).unwrap(), "two");
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }
}
