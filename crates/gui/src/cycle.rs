//! The "Cycle" entry of a hardware part on the Stress page: every stress workload of the part, one after another,
//! `count` times, as an ad-hoc suite (`cycle-<part>`). This module holds the plan and the suite it becomes; the run
//! itself is the ordinary suite driver (`suite_run`) with the cycle switches on.
use crate::picker::{self, Category};
use std::collections::BTreeMap;
use std::time::Duration;
use workload_api::Descriptor;

/// Default number of cycles.
pub const DEFAULT_COUNT: u32 = 1;
/// Largest number of cycles the page and the settings allow; the step cap below may lower the usable maximum.
pub const MAX_COUNT: u32 = 99;
/// Default time each workload runs, seconds (15 min).
pub const DEFAULT_WORKLOAD_SECS: u64 = 900;
/// Largest number of steps (workload runs) in one cycle: the suite cap.
pub const MAX_STEPS: usize = suite::MAX_STEPS;

/// The start blocker of a part without workloads.
pub const NO_WORKLOADS: &str = "This part has no workloads to cycle.";

/// One workload of a cycle.
#[derive(Debug, Clone, PartialEq)]
pub struct CycleWorkload {
    /// Workload id.
    pub id: String,
    /// Display name (`Descriptor::name`); the step title and the tag of an error.
    pub name: String,
    /// What the Stress page would send for this workload alone (its form's run params).
    pub params: serde_json::Value,
}

/// What a Cycle start runs.
#[derive(Debug, Clone, PartialEq)]
pub struct CyclePlan {
    /// Display label of the part, e.g. "GPU".
    pub part: String,
    /// Key of the part, e.g. "gpu".
    pub key: String,
    /// The workloads, in dropdown order.
    pub workloads: Vec<CycleWorkload>,
    /// Number of cycles (at least 1).
    pub count: u32,
    /// Seconds each workload runs per cycle (at least 1).
    pub workload_secs: u64,
}

/// (cycle, workload position), both 1-based, of 1-based step `k` in a cycle of `n` workloads: `k = (c-1)*n + j`.
/// `n` and `k` of 0 count as 1.
pub fn position_of(n: u32, k: u32) -> (u32, u32) {
    let (n, k) = (n.max(1), k.max(1));
    ((k - 1) / n + 1, (k - 1) % n + 1)
}

impl CyclePlan {
    /// Number of workload runs: workloads times cycles.
    pub fn steps(&self) -> usize {
        self.workloads.len().saturating_mul(self.count as usize)
    }

    /// Total run time without start-up and wrap-up of the runs.
    pub fn total(&self) -> Duration {
        Duration::from_secs(self.workload_secs.saturating_mul(self.steps() as u64))
    }

    /// 1-based step `k` -> (cycle, workload position), both 1-based.
    pub fn position(&self, k: u32) -> (u32, u32) {
        position_of(u32::try_from(self.workloads.len()).unwrap_or(u32::MAX), k)
    }

    /// None when the plan can run; else the sentence the Stress page shows as the start blocker.
    pub fn blocker(&self) -> Option<String> {
        let n = self.workloads.len();
        if n == 0 {
            return Some(NO_WORKLOADS.into());
        }
        if self.steps() > MAX_STEPS {
            return Some(format!(
                "A cycle runs at most {MAX_STEPS} workloads: lower Cycles to {} or less.",
                MAX_STEPS / n
            ));
        }
        None
    }

    /// The ad-hoc suite: `cycle-<key>`, one optional stress step per workload and cycle (workloads in order, cycles
    /// after each other), stopping at the first failed step. Parses back to an equal definition whenever
    /// `blocker()` is None.
    pub fn suite_def(&self) -> suite::SuiteDef {
        let secs = self.workload_secs.max(1);
        let count = self.count.max(1);
        let mut steps = Vec::with_capacity(self.steps());
        for _ in 0..count {
            for w in &self.workloads {
                // The suite file format wants an object; a workload with no parameters sends an empty one.
                let params = if w.params.is_object() { w.params.clone() } else { serde_json::json!({}) };
                steps.push(suite::StepDef {
                    name: Some(w.name.clone()),
                    workload: w.id.clone(),
                    mode: workload_api::Mode::Stress,
                    duration: Duration::from_secs(secs),
                    iterations: None,
                    repeats: None,
                    threads: 0,
                    params,
                    pin: engine::Pinning::default(),
                    cores: Vec::new(),
                    dwell: None,
                    transitions: false,
                    load: None,
                    idle: Vec::new(),
                    idle_before: None,
                    cooldown: None,
                    verify_every: 1,
                    stop_on_error: None,
                    seed: None,
                    telemetry_interval: None,
                    abort: None,
                    optional: true,
                });
            }
        }
        let cycles = if count == 1 { "1 cycle".to_string() } else { format!("{count} cycles") };
        suite::SuiteDef {
            name: format!("cycle-{}", self.key),
            description: format!(
                "Cycle {}: each workload for {}, {cycles}",
                self.part,
                crate::app::fmt_secs(secs)
            ),
            label: None,
            on_failure: suite::OnFailure::Stop,
            abort: None,
            steps,
        }
    }
}

/// The plan for `part` from the Stress page's own grouping (`picker::group_workloads` over `descriptors`: the dropdown
/// order, plugin workloads of the part included). None for a part without a Cycle (System) or without workloads.
/// `params(d)` returns the run params of workload `d` or its form errors; the first workload with errors makes the
/// result `Err("{name}: {errors joined by '; '}")`.
pub(crate) fn plan_for(
    part: Category,
    descriptors: &[Descriptor],
    plugin_labels: &BTreeMap<String, String>,
    count: u32,
    workload_secs: u64,
    params: impl Fn(&Descriptor) -> Result<serde_json::Value, Vec<String>>,
) -> Option<Result<CyclePlan, String>> {
    if !part.has_cycle() {
        return None;
    }
    let groups = picker::group_workloads(descriptors, plugin_labels);
    let (_, rows) = groups.iter().find(|(c, _)| *c == part)?;
    if rows.is_empty() {
        return None;
    }
    let mut workloads = Vec::with_capacity(rows.len());
    for &i in rows {
        let d = &descriptors[i];
        match params(d) {
            Ok(p) => workloads.push(CycleWorkload { id: d.id.clone(), name: d.name.clone(), params: p }),
            Err(errs) => return Some(Err(format!("{}: {}", d.name, errs.join("; ")))),
        }
    }
    Some(Ok(CyclePlan {
        part: part.label().to_string(),
        key: part.key().to_string(),
        workloads,
        count: count.max(1),
        workload_secs: workload_secs.max(1),
    }))
}

/// Prefixes "[{tag}] " to the failure message and the abort detail of `summary` (each when present); nothing else
/// changes. A summary that `suite::classify` calls Skipped on an optional step (failed, kind Unsupported, no
/// iteration) is left alone: a skipped workload keeps its own text.
pub fn tag_summary(summary: &mut engine::RunSummary, tag: &str) {
    let skipped = summary.status == engine::RunStatus::Failed
        && summary.iterations == 0
        && summary.failure.as_ref().is_some_and(|f| f.kind == workload_api::ErrorKind::Unsupported);
    if skipped {
        return;
    }
    if let Some(f) = summary.failure.as_mut() {
        f.message = format!("[{tag}] {}", f.message);
    }
    if let Some(a) = summary.abort.as_mut() {
        a.detail = format!("[{tag}] {}", a.detail);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::default_registry;
    use workload_api::{ErrorKind, WlError};

    fn descriptors() -> Vec<Descriptor> {
        default_registry().unwrap().list()
    }

    fn no_params(_: &Descriptor) -> Result<serde_json::Value, Vec<String>> {
        Ok(serde_json::json!({}))
    }

    fn plan(part: Category, ds: &[Descriptor], count: u32, secs: u64) -> CyclePlan {
        plan_for(part, ds, &BTreeMap::new(), count, secs, no_params).expect("a part with a cycle").expect("params")
    }

    fn ids(p: &CyclePlan) -> Vec<&str> {
        p.workloads.iter().map(|w| w.id.as_str()).collect()
    }

    /// The ids `group_workloads` lists for `part`.
    fn listed(ds: &[Descriptor], part: Category) -> Vec<String> {
        picker::group_workloads(ds, &BTreeMap::new())
            .into_iter()
            .filter(|(c, _)| *c == part)
            .flat_map(|(_, rows)| rows.into_iter().map(|i| ds[i].id.clone()))
            .collect()
    }

    #[test]
    fn cycle_plan_follows_the_dropdown_of_each_part() {
        let ds = descriptors();
        assert_eq!(ids(&plan(Category::Cpu, &ds, 1, 60)), ["cpu.clock", "cpu.heat"]);
        assert_eq!(ids(&plan(Category::Memory, &ds, 1, 60)), ["mem.bandwidth", "mem.latency", "mem.stability"]);
        assert_eq!(
            ids(&plan(Category::Gpu, &ds, 1, 60)),
            ["gpu.compute", "gpu.raster", "gpu.ray", "gpu.mixed", "gpu.heat", "gpu.bandwidth", "gpu.vram", "gpu.pcie"]
        );
        // Storage exists on Windows only (workloads-storage registers nothing elsewhere).
        if cfg!(windows) {
            assert_eq!(
                ids(&plan(Category::Storage, &ds, 1, 60)),
                ["storage.responsiveness", "storage.throughput", "storage.sustained"]
            );
        } else {
            assert!(plan_for(Category::Storage, &ds, &BTreeMap::new(), 1, 60, no_params).is_none());
        }
        // Every cycle workload is a listed one: no benchmark and none of System.
        for part in [Category::Cpu, Category::Memory, Category::Gpu, Category::Storage] {
            if let Some(Ok(p)) = plan_for(part, &ds, &BTreeMap::new(), 1, 60, no_params) {
                assert!(p.workloads.iter().all(|w| !analysis::bench::is_benchmark(&w.id)));
                assert_eq!(p.key, part.key());
                assert_eq!(p.part, part.label());
            }
        }
        assert!(plan_for(Category::System, &ds, &BTreeMap::new(), 1, 60, no_params).is_none());
    }

    #[test]
    fn cycle_suite_steps_run_in_part_order() {
        let ds = descriptors();
        for part in [Category::Cpu, Category::Memory, Category::Gpu, Category::Storage] {
            let Some(Ok(p)) = plan_for(part, &ds, &BTreeMap::new(), 2, 60, no_params) else {
                continue;
            };
            let want: Vec<&str> = picker::part_order(part).iter().chain(picker::part_order(part)).copied().collect();
            let def = p.suite_def();
            let got: Vec<&str> = def.steps.iter().map(|s| s.workload.as_str()).collect();
            assert_eq!(got, want, "{part:?}: cycle 1, then cycle 2, each in part order");
        }
    }

    #[test]
    fn cycle_plan_names_come_from_the_descriptors() {
        let ds = descriptors();
        let p = plan(Category::Cpu, &ds, 1, 60);
        for w in &p.workloads {
            let d = ds.iter().find(|d| d.id == w.id).unwrap();
            assert_eq!(w.name, d.name);
        }
    }

    #[test]
    fn cycle_plan_for_an_extra_gpu_workload_lists_it_last() {
        let mut ds = descriptors();
        let mut extra = ds.iter().find(|d| d.id.starts_with("cpu.")).unwrap().clone();
        extra.id = "gpu.zzz".into();
        extra.name = "Zzz".into();
        extra.class = workload_api::WorkloadClass::Gpu;
        ds.push(extra);
        let p = plan(Category::Gpu, &ds, 1, 60);
        assert_eq!(p.workloads.last().map(|w| w.id.as_str()), Some("gpu.zzz"));
        assert_eq!(p.workloads.len(), listed(&ds, Category::Gpu).len());
        // A plugin workload of the part comes after the built-ins.
        let mut labels = BTreeMap::new();
        labels.insert("gpu.zzz".to_string(), "plugin".to_string());
        let plugin = plan_for(Category::Gpu, &ds, &labels, 1, 60, no_params).unwrap().unwrap();
        assert_eq!(plugin.workloads.last().map(|w| w.id.as_str()), Some("gpu.zzz"));
    }

    #[test]
    fn cycle_plan_without_workloads_is_none() {
        let ds: Vec<Descriptor> =
            descriptors().into_iter().filter(|d| !d.id.starts_with("gpu.")).collect();
        assert!(plan_for(Category::Gpu, &ds, &BTreeMap::new(), 1, 60, no_params).is_none());
    }

    #[test]
    fn cycle_plan_form_errors_name_the_first_workload_with_one() {
        let ds = descriptors();
        let got = plan_for(Category::Memory, &ds, &BTreeMap::new(), 1, 60, |d| {
            if d.id == "mem.latency" || d.id == "mem.stability" {
                Err(vec!["size: too big".into(), "x: bad".into()])
            } else {
                Ok(serde_json::json!({}))
            }
        })
        .unwrap();
        let name = ds.iter().find(|d| d.id == "mem.latency").unwrap().name.clone();
        assert_eq!(got.unwrap_err(), format!("{name}: size: too big; x: bad"));
    }

    #[test]
    fn cycle_plan_params_reach_the_steps() {
        let ds = descriptors();
        let tagged = |d: &Descriptor| Ok(serde_json::json!({"for": d.id}));
        let p = plan_for(Category::Cpu, &ds, &BTreeMap::new(), 2, 60, tagged).unwrap().unwrap();
        let def = p.suite_def();
        let got: Vec<&serde_json::Value> = def.steps.iter().map(|s| &s.params).collect();
        assert_eq!(got.len(), 4);
        assert_eq!(got[0], &serde_json::json!({"for": "cpu.clock"}));
        assert_eq!(got[3], &serde_json::json!({"for": "cpu.heat"}));
    }

    #[test]
    fn cycle_suite_def_orders_steps_by_cycle_then_workload() {
        let ds = descriptors();
        let p = plan(Category::Gpu, &ds, 2, 90);
        let n = p.workloads.len();
        assert!(n > 0, "the registry lists GPU workloads");
        let def = p.suite_def();
        assert_eq!(def.name, "cycle-gpu");
        assert_eq!(def.label, None);
        assert_eq!(def.on_failure, suite::OnFailure::Stop);
        assert_eq!(def.abort, None);
        assert_eq!(def.steps.len(), 2 * n);
        let want: Vec<&str> = p.workloads.iter().chain(&p.workloads).map(|w| w.id.as_str()).collect();
        let got: Vec<&str> = def.steps.iter().map(|s| s.workload.as_str()).collect();
        assert_eq!(got, want);
        for (s, w) in def.steps.iter().zip(p.workloads.iter().cycle()) {
            assert_eq!(s.name.as_deref(), Some(w.name.as_str()));
            assert_eq!(s.duration, Duration::from_secs(90));
            assert_eq!(s.mode, workload_api::Mode::Stress);
            assert!(s.optional);
            assert_eq!(s.threads, 0);
            assert_eq!(s.pin, engine::Pinning::default());
            assert_eq!((s.repeats, s.iterations, s.stop_on_error, s.abort.is_none()), (None, None, None, true));
        }
        let want = "Cycle GPU: each workload for 1 min 30 s, 2 cycles";
        assert!(def.description.starts_with(want), "{}", def.description);
    }

    #[test]
    fn cycle_suite_def_round_trips_through_the_file_format() {
        let ds = descriptors();
        for (count, secs) in [(1, 1), (1, 900), (3, 86_400), (2, 75)] {
            for part in [Category::Cpu, Category::Memory, Category::Gpu] {
                let p = plan(part, &ds, count, secs);
                assert_eq!(p.blocker(), None);
                let def = p.suite_def();
                let back = suite::SuiteDef::from_json(&def.to_json(), "cycle").expect("parses");
                assert_eq!(back, def, "{part:?} {count} x {secs}");
            }
        }
        // A workload whose form sends no object still makes a valid suite.
        let mut p = plan(Category::Cpu, &ds, 1, 60);
        p.workloads[0].params = serde_json::Value::Null;
        assert!(suite::SuiteDef::from_json(&p.suite_def().to_json(), "cycle").is_ok());
    }

    #[test]
    fn cycle_position_totals_and_counts() {
        let ds = descriptors();
        let p = plan(Category::Memory, &ds, 2, 60);
        assert_eq!(p.workloads.len(), 3);
        assert_eq!(p.steps(), 6);
        assert_eq!(p.total(), Duration::from_secs(360));
        let got: Vec<(u32, u32)> = (1..=6).map(|k| p.position(k)).collect();
        assert_eq!(got, [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)]);
        assert_eq!(position_of(3, 4), (2, 1));
        assert_eq!(position_of(0, 0), (1, 1));
    }

    #[test]
    fn cycle_blocker_at_the_step_cap() {
        let ds = descriptors();
        let mut p = plan(Category::Memory, &ds, 1, 60);
        assert_eq!(p.workloads.len(), 3);
        p.count = 85;
        assert_eq!(p.steps(), 255);
        assert_eq!(p.blocker(), None);
        p.count = 86;
        assert_eq!(p.steps(), 258);
        assert_eq!(p.blocker().as_deref(), Some("A cycle runs at most 256 workloads: lower Cycles to 85 or less."));
        // 256 is allowed, 257 is not.
        p.workloads.truncate(2);
        p.count = 128;
        assert_eq!(p.steps(), 256);
        assert_eq!(p.blocker(), None);
        assert!(suite::SuiteDef::from_json(&p.suite_def().to_json(), "cycle").is_ok());
        p.workloads.push(p.workloads[0].clone());
        p.count = 86;
        assert!(p.blocker().is_some());
        p.workloads.clear();
        assert_eq!(p.blocker().as_deref(), Some("This part has no workloads to cycle."));
    }

    fn summary(status: engine::RunStatus) -> engine::RunSummary {
        engine::RunSummary {
            status,
            wall_ns: 0,
            iterations: 5,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }
    }

    fn json(s: &engine::RunSummary) -> serde_json::Value {
        serde_json::to_value(s).unwrap()
    }

    fn abort_info(detail: &str) -> engine::AbortInfo {
        engine::AbortInfo {
            kind: engine::AbortKind::Temperature,
            channel: None,
            worker: None,
            limit: 1.0,
            observed: 2.0,
            detail: detail.into(),
        }
    }

    #[test]
    fn cycle_tag_summary_prefixes_failure_and_abort_text() {
        let mut s = summary(engine::RunStatus::Failed);
        s.failure = Some(WlError::new(ErrorKind::HardwareFault, "Stopped on error: verify failed: x"));
        tag_summary(&mut s, "GPU Raster");
        assert_eq!(s.failure.as_ref().unwrap().message, "[GPU Raster] Stopped on error: verify failed: x");
        assert_eq!(s.failure.as_ref().unwrap().kind, ErrorKind::HardwareFault);
        assert_eq!((s.status, s.iterations), (engine::RunStatus::Failed, 5));

        let mut s = summary(engine::RunStatus::Aborted);
        s.abort = Some(abort_info("temperature 90 C over 1 C"));
        tag_summary(&mut s, "CPU Heat");
        assert_eq!(s.abort.as_ref().unwrap().detail, "[CPU Heat] temperature 90 C over 1 C");
        assert!(s.failure.is_none());

        let mut s = summary(engine::RunStatus::Aborted);
        s.failure = Some(WlError::new(ErrorKind::Internal, "boom"));
        s.abort = Some(abort_info("d"));
        tag_summary(&mut s, "A");
        assert_eq!(s.failure.as_ref().unwrap().message, "[A] boom");
        assert_eq!(s.abort.as_ref().unwrap().detail, "[A] d");

        let mut s = summary(engine::RunStatus::Completed);
        let before = json(&s);
        tag_summary(&mut s, "A");
        assert_eq!(json(&s), before);
    }

    #[test]
    fn cycle_tag_summary_leaves_a_skipped_workload_alone() {
        let mut s = summary(engine::RunStatus::Failed);
        s.iterations = 0;
        s.failure = Some(WlError::new(ErrorKind::Unsupported, "no GPU found"));
        let before = json(&s);
        tag_summary(&mut s, "GPU Raster");
        assert_eq!(json(&s), before);
        // Unsupported after work was done is a real failure and is tagged.
        s.iterations = 3;
        tag_summary(&mut s, "GPU Raster");
        assert_eq!(s.failure.as_ref().unwrap().message, "[GPU Raster] no GPU found");
    }
}
