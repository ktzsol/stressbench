use engine::{Engine, Pinning, Registry};
use std::time::Duration;
use suite::{Source, StepCheck, SuiteDef, SuiteError};
use workload_api::Mode;

fn engine() -> Engine {
    let mut r = Registry::new();
    let all = workloads_cpu::factories()
        .into_iter()
        .chain(workloads_mem::factories())
        .chain(workloads_gpu::factories())
        .chain(workloads_storage::factories());
    for f in all {
        r.register(f).expect("register");
    }
    Engine::new(r)
}

fn parse(text: &str) -> Result<SuiteDef, SuiteError> {
    SuiteDef::from_json(text, "t.json")
}

fn one_step(step: &str) -> String {
    format!(r#"{{"name": "t", "steps": [{step}]}}"#)
}

const FULL: &str = r#"{
  "name": "full-suite",
  "description": "every field",
  "label": "lbl",
  "on_failure": "continue",
  "abort": { "temp_c": 90.0, "power_w": 200.0, "channels": [{"channel": "x", "max": 1.0}], "hw_errors": 2,
             "stall": "30s", "sustain": 3 },
  "steps": [{
    "name": "Everything", "workload": "cpu.heat", "mode": "bench", "duration": "1m 30s", "iterations": 100,
    "repeats": 2, "threads": 4, "params": {"size": 1024}, "pin": "cores", "cores": [0, 1], "dwell": "250ms",
    "verify_every": 5, "stop_on_error": false, "seed": 7, "telemetry_interval": "200ms",
    "abort": { "temp_c": 85.0, "sustain": 2 }, "optional": true
  }]
}"#;

#[test]
fn builtins_parse_and_validate_ok() {
    let all = suite::builtin();
    let names: Vec<&str> = all.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names, ["quick-check", "overnight-soak", "baseline", "transition-check", "thermal-soak"]);
    let e = engine();
    for d in &all {
        let checks = d.validate(&e);
        assert_eq!(checks.len(), d.steps.len());
        assert!(checks.iter().all(|c| *c == StepCheck::Ok), "{}: {checks:?}", d.name);
    }
}

#[test]
fn builtin_titles_are_pinned_and_other_names_map_to_themselves() {
    let all = suite::builtin();
    let titles: Vec<&str> = all.iter().map(|d| d.title()).collect();
    assert_eq!(titles, ["Quick", "Overnight", "baseline", "Transitions", "Thermal"]);
    assert_eq!(suite::title("thermal-soak"), "Thermal");
    assert_eq!(suite::title("my-suite"), "my-suite");
    assert_eq!(suite::title(""), "");
    let user = parse(&one_step(r#"{"workload": "cpu.heat"}"#)).expect("user suite");
    assert_eq!(user.title(), "t");
}

#[test]
fn json_round_trip() {
    for d in suite::builtin() {
        assert_eq!(SuiteDef::from_json(&d.to_json(), "rt").expect("parse"), d);
    }
    let full = parse(FULL).expect("full");
    assert_eq!(full.steps[0].duration, Duration::from_secs(90));
    assert_eq!(SuiteDef::from_json(&full.to_json(), "rt").expect("parse"), full);
}

#[test]
fn unknown_fields_rejected() {
    let e = parse(r#"{"name": "t", "bogus": 1, "steps": [{"workload": "cpu.heat"}]}"#).unwrap_err();
    assert!(matches!(&e, SuiteError::Parse { path, msg } if path == "t.json" && msg.contains("bogus")), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "thread": 2}"#)).unwrap_err();
    assert!(matches!(&e, SuiteError::Parse { msg, .. } if msg.contains("thread")), "{e}");
}

#[test]
fn bad_durations_rejected() {
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "duration": "3 parsecs"}"#)).unwrap_err();
    assert!(e.to_string().contains("3 parsecs"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "duration": 60}"#)).unwrap_err();
    assert!(e.to_string().contains("\"60s\""), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "dwell": 15}"#)).unwrap_err();
    assert!(e.to_string().contains("\"60s\""), "{e}");
}

#[test]
fn structural_rules() {
    let step = r#"{"workload": "cpu.heat"}"#;
    for bad in ["", "Upper", "-lead", "has space", "under_score", &"a".repeat(65)] {
        let e = parse(&format!(r#"{{"name": "{bad}", "steps": [{step}]}}"#)).unwrap_err();
        assert!(matches!(e, SuiteError::Invalid { .. }), "{bad:?}");
    }
    assert!(parse(&format!(r#"{{"name": "{}", "steps": [{step}]}}"#, "a".repeat(64))).is_ok());
    let e = parse(r#"{"name": "t", "steps": []}"#).unwrap_err();
    assert!(matches!(e, SuiteError::Invalid { .. }));
    let many = vec![step; 257].join(",");
    assert!(matches!(parse(&one_step(&many)).unwrap_err(), SuiteError::Invalid { .. }));
    let many = vec![step; 256].join(",");
    assert!(parse(&one_step(&many)).is_ok());
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "params": []}"#)).unwrap_err();
    assert!(e.to_string().contains("step 1 (cpu.heat)"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "duration": "0s"}"#)).unwrap_err();
    assert!(matches!(e, SuiteError::Invalid { .. }));
    assert!(parse(&one_step(r#"{"workload": "cpu.heat", "duration": "0s", "iterations": 5}"#)).is_ok());
}

#[test]
fn effective_abort_merge() {
    let d = parse(
        r#"{"name": "t", "abort": {"temp_c": 90, "channels": [{"channel": "x", "max": 1}]},
            "steps": [
              {"workload": "cpu.heat", "abort": {"temp_c": 85, "channels": [{"channel": "x", "max": 2},
                                                                           {"channel": "y", "max": 3}]}},
              {"workload": "cpu.heat"}]}"#,
    )
    .expect("parse");
    let a = d.effective_abort(0);
    assert_eq!(a.temp_c, Some(85.0));
    let ch: Vec<(&str, f64)> = a.channels.iter().map(|c| (c.channel.as_str(), c.max)).collect();
    assert_eq!(ch, [("x", 2.0), ("y", 3.0)]);
    assert_eq!(a.sustain, 1);
    let b = d.effective_abort(1);
    assert_eq!(b.temp_c, Some(90.0));
    assert_eq!(b.channels.len(), 1);
}

#[test]
fn run_spec_mapping() {
    let d = parse(FULL).expect("full");
    let s = d.run_spec(0, None);
    assert_eq!(s.workload_id, "cpu.heat");
    assert_eq!(s.mode, Mode::Bench);
    assert_eq!((s.threads, s.repeats, s.verify_every, s.seed), (4, 2, 5, 7));
    assert_eq!(s.max_iterations, Some(100));
    assert_eq!(s.duration, Duration::from_secs(90));
    assert!(!s.stop_on_error);
    assert_eq!(s.pinning, Pinning::Cores);
    assert_eq!(s.cores, [0, 1]);
    assert_eq!(s.cycle_dwell, Duration::from_millis(250));
    assert_eq!(s.telemetry_interval, Duration::from_millis(200));
    assert_eq!(s.label.as_deref(), Some("lbl"));
    assert_eq!(s.abort.temp_c, Some(85.0));
    assert_eq!(s.abort.sustain, 2);
    assert_eq!(s.abort.stall, Some(Duration::from_secs(30)));
    assert_eq!(d.run_spec(0, Some("over")).label.as_deref(), Some("over"));

    let d = parse(&one_step(r#"{"workload": "cpu.heat", "mode": "bench"}"#)).expect("parse");
    let s = d.run_spec(0, None);
    assert_eq!((s.repeats, s.seed, s.label), (3, 0x5EED, None));
    assert_eq!(s.cycle_dwell, Duration::from_secs(30));
    assert_eq!(s.telemetry_interval, Duration::from_millis(500));
    let d = parse(&one_step(r#"{"workload": "cpu.heat"}"#)).expect("parse");
    assert_eq!(d.run_spec(0, None).repeats, 1);
}

#[test]
fn estimate() {
    let d = parse(&one_step(
        r#"{"workload": "cpu.heat", "duration": "1m"},
           {"workload": "cpu.heat", "mode": "bench", "duration": "10s"},
           {"workload": "cpu.heat", "mode": "bench", "duration": "10s", "repeats": 5}"#,
    ))
    .expect("parse");
    assert_eq!(d.estimated(), (Duration::from_secs(60 + 30 + 50), false));
    let d = parse(&one_step(r#"{"workload": "cpu.heat", "duration": "0s", "iterations": 3}"#)).expect("parse");
    assert_eq!(d.estimated(), (Duration::ZERO, true));
}

#[test]
fn validate_checks() {
    let d = parse(
        r#"{"name": "t", "steps": [
            {"workload": "nope.nothing", "optional": true},
            {"workload": "nope.nothing"},
            {"workload": "cpu.heat", "params": {"no_such_param": 1}},
            {"workload": "cpu.heat"}]}"#,
    )
    .expect("parse");
    let c = d.validate(&engine());
    assert!(matches!(&c[0], StepCheck::Skipped(m) if m.contains("nope.nothing")), "{c:?}");
    assert!(matches!(&c[1], StepCheck::Invalid(m) if m.contains("nope.nothing")), "{c:?}");
    assert!(matches!(&c[2], StepCheck::Invalid(_)), "{c:?}");
    assert_eq!(c[3], StepCheck::Ok);
}

#[test]
fn a_benchmark_cannot_be_a_suite_step() {
    let d = parse(
        r#"{"name": "t", "steps": [
            {"workload": "bench.cpu"},
            {"workload": "bench.storage", "optional": true},
            {"workload": "bench.x", "optional": true},
            {"workload": "bench.x"},
            {"workload": "cpu.heat"}]}"#,
    )
    .expect("parse");
    let refusal = |id: &str| format!("{id} is a benchmark with fixed settings and cannot be a suite step");
    let e = engine();
    for c in [d.validate(&e), d.preflight(&e, None)] {
        assert_eq!(c[0], StepCheck::Invalid(refusal("bench.cpu")), "{c:?}");
        assert_eq!(c[1], StepCheck::Invalid(refusal("bench.storage")), "{c:?}");
        // A plugin workload that merely starts with "bench." is not one of the four benchmarks.
        assert!(matches!(&c[2], StepCheck::Skipped(m) if m.contains("bench.x")), "{c:?}");
        assert!(matches!(&c[3], StepCheck::Invalid(m) if m.contains("bench.x") && !m.contains("benchmark")), "{c:?}");
        assert_eq!(c[4], StepCheck::Ok);
    }
}

#[test]
fn load_all_with_user_dir() {
    let dir = std::env::temp_dir().join(format!("sb-suite-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let w = |f: &str, t: &str| std::fs::write(dir.join(f), t).expect("write");
    w("a-mine.json", r#"{"name": "mine", "steps": [{"workload": "cpu.heat"}]}"#);
    w("b-clash.json", r#"{"name": "quick-check", "steps": [{"workload": "cpu.heat"}]}"#);
    w("c-broken.json", "{ not json");
    w("d-readme.txt", "ignored");
    let (loaded, notices) = suite::load_all(Some(&dir));
    assert_eq!(loaded.len(), 6, "{notices:?}");
    assert_eq!(loaded[5].def.name, "mine");
    assert!(matches!(&loaded[5].source, Source::File(p) if p.ends_with("a-mine.json")));
    assert_eq!(notices.len(), 2, "{notices:?}");
    assert!(notices.iter().any(|n| n.contains("b-clash.json") && n.contains("already defined")));
    assert!(notices.iter().any(|n| n.contains("c-broken.json")));
    assert_eq!(suite::find("mine", Some(&dir)).expect("find").def.name, "mine");
    assert!(matches!(suite::find("zzz", Some(&dir)), Err(SuiteError::NotFound(_))));
    assert!(suite::load_file(&dir.join("c-broken.json")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
    let (none, n) = suite::load_all(Some(&dir));
    assert_eq!((none.len(), n.len()), (5, 0));
}

use engine::{AbortLimits, ChannelLimit, RunStatus, RunSummary, UnsatisfiedLimit as U};
use suite::{AbortDef, EffectiveAbort, OnFailure, StepOutcome, StepRecord, SuiteSummary};
use telemetry::{ChannelDesc, ChannelKind};
use workload_api::{ErrorKind, WlError};

fn chan(id: &str, kind: ChannelKind) -> ChannelDesc {
    ChannelDesc { id: id.into(), name: id.into(), unit: String::new(), kind }
}

fn summary(status: RunStatus, iterations: u64, failure: Option<WlError>) -> RunSummary {
    RunSummary {
        status,
        wall_ns: 0,
        iterations,
        errors: 0,
        repeats: Vec::new(),
        failure,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    }
}

fn step(optional: bool) -> suite::StepDef {
    let text = format!(r#"{{"name": "t", "steps": [{{"workload": "cpu.heat", "optional": {optional}}}]}}"#);
    parse(&text).expect("parse").steps.remove(0)
}

#[test]
fn best_effort_parse_and_round_trip() {
    let d = parse(
        r#"{"name": "t", "abort": {"temp_c": 90, "best_effort": true},
            "steps": [{"workload": "cpu.heat", "abort": {"stall": "5s"}}]}"#,
    )
    .expect("parse");
    assert!(d.abort.as_ref().expect("abort").best_effort);
    assert!(!d.steps[0].abort.as_ref().expect("step abort").best_effort);
    assert_eq!(SuiteDef::from_json(&d.to_json(), "rt").expect("rt"), d);
    assert!(d.to_json().contains("best_effort"));
    let plain = parse(r#"{"name": "t", "abort": {"temp_c": 90}, "steps": [{"workload": "cpu.heat"}]}"#).expect("parse");
    assert!(!plain.abort.as_ref().expect("abort").best_effort);
    assert!(!plain.to_json().contains("best_effort"));
}

#[test]
fn effective_abort_detail_flags() {
    let text = |step_abort: &str| {
        format!(
            r#"{{"name": "t", "abort": {{"temp_c": 100, "stall": "5m", "best_effort": true}},
                 "steps": [{{"workload": "cpu.heat" {step_abort}}}]}}"#
        )
    };
    let d = parse(&text(r#", "abort": {"temp_c": 90, "channels": [{"channel": "y", "max": 5}]}"#)).expect("parse");
    let e = d.effective_abort_detail(0, None);
    assert_eq!(e.limits.temp_c, Some(90.0));
    assert!(e.best_effort.is_empty(), "{:?}", e.best_effort);
    assert_eq!(d.effective_abort(0), e.limits);

    let d = parse(&text("")).expect("parse");
    assert_eq!(d.effective_abort_detail(0, None).best_effort, vec![U::Temp]);

    let strict_power = AbortDef { power_w: Some(200.0), ..AbortDef::default() };
    let e = d.effective_abort_detail(0, Some(&strict_power));
    assert_eq!(e.limits.power_w, Some(200.0));
    assert_eq!(e.best_effort, vec![U::Temp]);

    let be_temp = AbortDef { temp_c: Some(80.0), best_effort: true, ..AbortDef::default() };
    let e = d.effective_abort_detail(0, Some(&be_temp));
    assert_eq!(e.limits.temp_c, Some(80.0));
    assert_eq!(e.best_effort, vec![U::Temp]);

    let strict_temp = AbortDef { temp_c: Some(80.0), ..AbortDef::default() };
    assert!(d.effective_abort_detail(0, Some(&strict_temp)).best_effort.is_empty());
}

#[test]
fn resolve_best_effort_and_strict() {
    let limits = |temp: bool, power: bool| AbortLimits {
        temp_c: temp.then_some(90.0),
        power_w: power.then_some(100.0),
        ..AbortLimits::default()
    };
    let be = EffectiveAbort { limits: limits(true, false), best_effort: vec![U::Temp] };
    let (l, warnings) = be.resolve(&[], false).expect("ok");
    assert_eq!(l.temp_c, None);
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("temperature"), "{warnings:?}");

    let strict = EffectiveAbort { limits: limits(true, false), best_effort: vec![] };
    let err = strict.resolve(&[], false).expect_err("strict");
    assert!(err.contains("no temperature channel"), "{err}");

    let mixed = EffectiveAbort { limits: limits(true, true), best_effort: vec![U::Temp] };
    let err = mixed.resolve(&[], false).expect_err("mixed");
    assert!(err.contains("power") && !err.contains("temperature"), "{err}");

    let chans = [chan("x.t", ChannelKind::TemperatureC)];
    let ok = EffectiveAbort { limits: limits(true, false), best_effort: vec![U::Temp] };
    let (l, warnings) = ok.resolve(&chans, false).expect("ok");
    assert_eq!(l, ok.limits);
    assert!(warnings.is_empty());

    let ch = EffectiveAbort {
        limits: AbortLimits { channels: vec![ChannelLimit { channel: "q".into(), max: 1.0 }], ..AbortLimits::default() },
        best_effort: vec![U::Channel("q".into())],
    };
    let (l, warnings) = ch.resolve(&chans, false).expect("ok");
    assert!(l.channels.is_empty());
    assert!(warnings[0].contains("'q'"), "{warnings:?}");
}

#[test]
fn classify_outcomes() {
    let unsupported = || Some(WlError::new(ErrorKind::Unsupported, "no Vulkan"));
    let failed = summary(RunStatus::Failed, 0, unsupported());
    assert_eq!(suite::classify(&step(true), &failed), StepOutcome::Skipped("no Vulkan".into()));
    assert_eq!(suite::classify(&step(false), &failed), StepOutcome::Failed);
    let config = summary(RunStatus::Failed, 0, Some(WlError::new(ErrorKind::Config, "bad")));
    assert_eq!(suite::classify(&step(true), &config), StepOutcome::Failed);
    let mid_run = summary(RunStatus::Failed, 5, unsupported());
    assert_eq!(suite::classify(&step(true), &mid_run), StepOutcome::Failed);
    let no_failure = summary(RunStatus::Failed, 0, None);
    assert_eq!(suite::classify(&step(true), &no_failure), StepOutcome::Failed);
    for (status, want) in [
        (RunStatus::Completed, StepOutcome::Completed),
        (RunStatus::CompletedWithErrors, StepOutcome::CompletedWithErrors),
        (RunStatus::Cancelled, StepOutcome::Cancelled),
        (RunStatus::Aborted, StepOutcome::Aborted),
    ] {
        assert_eq!(suite::classify(&step(true), &summary(status, 3, None)), want);
    }
}

#[test]
fn continue_after_policy() {
    let mk = |on_failure: OnFailure| {
        let mut d = parse(&one_step(r#"{"workload": "cpu.heat"}"#)).expect("parse");
        d.on_failure = on_failure;
        d
    };
    let all = || {
        [
            StepOutcome::Completed,
            StepOutcome::CompletedWithErrors,
            StepOutcome::Failed,
            StepOutcome::Aborted,
            StepOutcome::Cancelled,
            StepOutcome::Skipped("s".into()),
            StepOutcome::NotRun,
            StepOutcome::StartFailed("e".into()),
        ]
    };
    // Order of `all`: Completed, CompletedWithErrors, Failed, Aborted, Cancelled, Skipped, NotRun, StartFailed.
    let stop = [true, false, false, false, false, true, false, false];
    let cont = [true, true, true, false, false, true, false, true];
    for (i, o) in all().iter().enumerate() {
        assert_eq!(mk(OnFailure::Stop).continue_after(o), stop[i], "stop {o:?}");
        assert_eq!(mk(OnFailure::Continue).continue_after(o), cont[i], "continue {o:?}");
    }
}

#[test]
fn rollup_severity() {
    use StepOutcome as O;
    assert_eq!(suite::rollup(&[]), RunStatus::Completed);
    assert_eq!(suite::rollup(&[O::Completed, O::Skipped("x".into()), O::NotRun]), RunStatus::Completed);
    assert_eq!(suite::rollup(&[O::CompletedWithErrors, O::Cancelled]), RunStatus::Cancelled);
    assert_eq!(suite::rollup(&[O::CompletedWithErrors]), RunStatus::CompletedWithErrors);
    assert_eq!(suite::rollup(&[O::StartFailed("e".into()), O::Cancelled]), RunStatus::Failed);
    assert_eq!(suite::rollup(&[O::Failed, O::Aborted]), RunStatus::Aborted);
}

#[test]
fn outcome_and_summary_serde() {
    let v = serde_json::to_value(StepOutcome::Skipped("x".into())).expect("ser");
    assert_eq!(v, serde_json::json!({"kind": "skipped", "detail": "x"}));
    assert_eq!(serde_json::to_value(StepOutcome::Completed).expect("ser"), serde_json::json!({"kind": "completed"}));
    let s = SuiteSummary {
        status: RunStatus::Failed,
        steps: vec![
            StepRecord { step: 1, workload: "cpu.heat".into(), run_id: Some(7), outcome: StepOutcome::Completed },
            StepRecord { step: 2, workload: "gpu.compute".into(), run_id: None, outcome: StepOutcome::StartFailed("e".into()) },
        ],
        wall_s: 12.5,
    };
    let back: SuiteSummary = serde_json::from_str(&serde_json::to_string(&s).expect("ser")).expect("de");
    assert_eq!(back, s);
}

#[test]
fn builtin_preset_abort_defaults_and_preflight() {
    let e = engine();
    for d in suite::builtin() {
        let a = d.effective_abort_detail(0, None);
        assert_eq!(a.limits.temp_c, None, "{}", d.name);
        assert_eq!(a.limits.power_w, None, "{}", d.name);
        assert_eq!(a.limits.sustain, 1, "{}", d.name);
        assert_eq!(a.limits.stall, Some(Duration::from_secs(300)), "{}", d.name);
        assert!(a.best_effort.is_empty(), "{}", d.name);
        let checks = d.preflight(&e, None);
        assert!(checks.iter().all(|c| *c == StepCheck::Ok), "{}: {checks:?}", d.name);
        let overlay = AbortDef { stall: Some(Duration::from_millis(500)), ..AbortDef::default() };
        let checks = d.preflight(&e, Some(&overlay));
        assert!(checks.iter().all(|c| matches!(c, StepCheck::Invalid(m) if m.contains("stall"))), "{}: {checks:?}", d.name);
    }
}

#[test]
fn load_schedule_fields() {
    let spec_of = |step: &str| parse(&one_step(step)).expect("parse").run_spec(0, None);
    assert_eq!(spec_of(r#"{"workload": "cpu.heat"}"#).load_schedule, None);
    assert_eq!(
        spec_of(r#"{"workload": "cpu.heat", "transitions": true}"#).load_schedule,
        Some(engine::LoadSchedule::default())
    );
    assert_eq!(spec_of(r#"{"workload": "cpu.heat", "transitions": false}"#).load_schedule, None);
    assert_eq!(
        spec_of(r#"{"workload": "cpu.heat", "load": "100ms", "idle": ["5ms", "1s"]}"#).load_schedule,
        Some(engine::LoadSchedule { load_ms: 100, idle_ms: vec![5, 1000] })
    );
    assert_eq!(
        spec_of(r#"{"workload": "cpu.heat", "idle": ["5ms"]}"#).load_schedule,
        Some(engine::LoadSchedule { load_ms: 250, idle_ms: vec![5] })
    );
    // Round trips, and the default step does not write the new keys.
    let d = parse(&one_step(r#"{"workload": "cpu.heat", "transitions": true, "load": "100ms", "idle": ["5ms", "1s"]}"#))
        .expect("parse");
    assert_eq!(SuiteDef::from_json(&d.to_json(), "rt").expect("round trip"), d);
    let plain = parse(&one_step(r#"{"workload": "cpu.heat"}"#)).expect("parse").to_json();
    assert!(!plain.contains("transitions") && !plain.contains("\"load\"") && !plain.contains("\"idle\""), "{plain}");
}

#[test]
fn load_schedule_rejects_bad_input() {
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "idle": ["0s"]}"#)).unwrap_err();
    assert!(matches!(&e, SuiteError::Invalid { .. }) && e.to_string().contains("idle durations"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "load": "0s"}"#)).unwrap_err();
    assert!(matches!(&e, SuiteError::Invalid { .. }) && e.to_string().contains("load must be greater"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "idle": [5]}"#)).unwrap_err();
    assert!(matches!(&e, SuiteError::Parse { .. }) && e.to_string().contains("expected a string"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "idle": ["soon"]}"#)).unwrap_err();
    assert!(e.to_string().contains("soon"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.heat", "transition": true}"#)).unwrap_err();
    assert!(matches!(&e, SuiteError::Parse { msg, .. } if msg.contains("transition")), "{e}");
    // Engine limits come from engine validation.
    let d = parse(&one_step(r#"{"workload": "cpu.heat", "load": "5ms"}"#)).expect("parse");
    let checks = d.validate(&engine());
    assert!(matches!(&checks[0], StepCheck::Invalid(m) if m.contains("load_schedule")), "{checks:?}");
}

#[test]
fn soak_fields() {
    let spec_of = |step: &str| parse(&one_step(step)).expect("parse").run_spec(0, None);
    assert_eq!(spec_of(r#"{"workload": "cpu.heat"}"#).soak, None);
    assert_eq!(
        spec_of(r#"{"workload": "cpu.heat", "idle_before": "2m", "cooldown": "5m"}"#).soak,
        Some(engine::Soak { idle_before_ms: 120_000, cooldown_ms: 300_000 })
    );
    assert_eq!(
        spec_of(r#"{"workload": "cpu.heat", "cooldown": "30s"}"#).soak,
        Some(engine::Soak { idle_before_ms: 0, cooldown_ms: 30_000 })
    );
    // Round trips, and a plain step does not write the new keys.
    let d = parse(&one_step(r#"{"workload": "cpu.heat", "idle_before": "2m", "cooldown": "5m"}"#)).expect("parse");
    assert_eq!(SuiteDef::from_json(&d.to_json(), "rt").expect("round trip"), d);
    let plain = parse(&one_step(r#"{"workload": "cpu.heat"}"#)).expect("parse").to_json();
    assert!(!plain.contains("idle_before") && !plain.contains("cooldown"), "{plain}");
    // Engine limits come from engine validation.
    let d = parse(&one_step(r#"{"workload": "cpu.heat", "idle_before": "0s"}"#)).expect("parse");
    let checks = d.validate(&engine());
    assert!(matches!(&checks[0], StepCheck::Invalid(m) if m.contains("soak")), "{checks:?}");
}

#[test]
fn estimate_adds_the_soak_phases_once_per_step() {
    let d = parse(&one_step(
        r#"{"workload": "cpu.heat", "mode": "bench", "duration": "10s", "repeats": 3, "idle_before": "2m", "cooldown": "5m"}"#,
    ))
    .expect("parse");
    assert_eq!(d.estimated(), (Duration::from_secs(30 + 7 * 60), false));
    let d = parse(&one_step(r#"{"workload": "cpu.heat", "mode": "bench", "duration": "10s", "repeats": 3}"#)).expect("parse");
    assert_eq!(d.estimated(), (Duration::from_secs(30), false));
}

#[test]
fn thermal_soak_preset_sets_soak_and_label() {
    let d = suite::builtin().into_iter().find(|d| d.name == "thermal-soak").expect("thermal-soak");
    assert_eq!(d.steps.len(), 2);
    for i in 0..2 {
        let spec = d.run_spec(i, None);
        assert_eq!(spec.soak, Some(engine::Soak { idle_before_ms: 120_000, cooldown_ms: 300_000 }));
        assert_eq!(spec.duration, Duration::from_secs(30 * 60));
        assert_eq!(spec.label.as_deref(), Some("thermal-soak"));
    }
    assert!(!d.steps[0].optional);
    assert!(d.steps[1].optional);
    assert_eq!(d.estimated(), (Duration::from_secs(74 * 60), false));
}

/// The presets that use `cpu.clock` pin its method instead of running the default (cycle).
#[test]
fn clock_steps_in_presets_pin_a_method() {
    let method_of = |preset: &str| -> Vec<Option<String>> {
        let d = suite::builtin().into_iter().find(|d| d.name == preset).unwrap_or_else(|| panic!("{preset}"));
        d.steps
            .iter()
            .filter(|s| s.workload == "cpu.clock")
            .map(|s| s.params.get("method").and_then(|m| m.as_str()).map(str::to_string))
            .collect()
    };
    assert_eq!(method_of("baseline"), [Some("hash".to_string())]);
    assert_eq!(method_of("transition-check"), [Some("hash".to_string())]);
    assert_eq!(method_of("overnight-soak"), [Some("mix".to_string())]);
    assert!(method_of("quick-check").is_empty());
    assert!(method_of("thermal-soak").is_empty());
}
