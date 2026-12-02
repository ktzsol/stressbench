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
    "name": "Everything", "workload": "cpu.fft", "mode": "bench", "duration": "1m 30s", "iterations": 100,
    "repeats": 2, "threads": 4, "params": {"size": 1024}, "pin": "cores", "cores": [0, 1], "dwell": "250ms",
    "verify_every": 5, "stop_on_error": false, "seed": 7, "telemetry_interval": "200ms",
    "abort": { "temp_c": 85.0, "sustain": 2 }, "optional": true
  }]
}"#;

#[test]
fn builtins_parse_and_validate_ok() {
    let all = suite::builtin();
    let names: Vec<&str> = all.iter().map(|d| d.name.as_str()).collect();
    assert_eq!(names, ["quick-check", "overnight-soak", "baseline"]);
    let e = engine();
    for d in &all {
        let checks = d.validate(&e);
        assert_eq!(checks.len(), d.steps.len());
        assert!(checks.iter().all(|c| *c == StepCheck::Ok), "{}: {checks:?}", d.name);
    }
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
    let e = parse(r#"{"name": "t", "bogus": 1, "steps": [{"workload": "cpu.fft"}]}"#).unwrap_err();
    assert!(matches!(&e, SuiteError::Parse { path, msg } if path == "t.json" && msg.contains("bogus")), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.fft", "thread": 2}"#)).unwrap_err();
    assert!(matches!(&e, SuiteError::Parse { msg, .. } if msg.contains("thread")), "{e}");
}

#[test]
fn bad_durations_rejected() {
    let e = parse(&one_step(r#"{"workload": "cpu.fft", "duration": "3 parsecs"}"#)).unwrap_err();
    assert!(e.to_string().contains("3 parsecs"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.fft", "duration": 60}"#)).unwrap_err();
    assert!(e.to_string().contains("\"60s\""), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.fft", "dwell": 15}"#)).unwrap_err();
    assert!(e.to_string().contains("\"60s\""), "{e}");
}

#[test]
fn structural_rules() {
    let step = r#"{"workload": "cpu.fft"}"#;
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
    let e = parse(&one_step(r#"{"workload": "cpu.fft", "params": []}"#)).unwrap_err();
    assert!(e.to_string().contains("step 1 (cpu.fft)"), "{e}");
    let e = parse(&one_step(r#"{"workload": "cpu.fft", "duration": "0s"}"#)).unwrap_err();
    assert!(matches!(e, SuiteError::Invalid { .. }));
    assert!(parse(&one_step(r#"{"workload": "cpu.fft", "duration": "0s", "iterations": 5}"#)).is_ok());
}

#[test]
fn effective_abort_merge() {
    let d = parse(
        r#"{"name": "t", "abort": {"temp_c": 90, "channels": [{"channel": "x", "max": 1}]},
            "steps": [
              {"workload": "cpu.fft", "abort": {"temp_c": 85, "channels": [{"channel": "x", "max": 2},
                                                                           {"channel": "y", "max": 3}]}},
              {"workload": "cpu.fft"}]}"#,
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
    assert_eq!(s.workload_id, "cpu.fft");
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

    let d = parse(&one_step(r#"{"workload": "cpu.fft", "mode": "bench"}"#)).expect("parse");
    let s = d.run_spec(0, None);
    assert_eq!((s.repeats, s.seed, s.label), (3, 0x5EED, None));
    assert_eq!(s.cycle_dwell, Duration::from_secs(30));
    assert_eq!(s.telemetry_interval, Duration::from_millis(500));
    let d = parse(&one_step(r#"{"workload": "cpu.fft"}"#)).expect("parse");
    assert_eq!(d.run_spec(0, None).repeats, 1);
}

#[test]
fn estimate() {
    let d = parse(&one_step(
        r#"{"workload": "cpu.fft", "duration": "1m"},
           {"workload": "cpu.fft", "mode": "bench", "duration": "10s"},
           {"workload": "cpu.fft", "mode": "bench", "duration": "10s", "repeats": 5}"#,
    ))
    .expect("parse");
    assert_eq!(d.estimated(), (Duration::from_secs(60 + 30 + 50), false));
    let d = parse(&one_step(r#"{"workload": "cpu.fft", "duration": "0s", "iterations": 3}"#)).expect("parse");
    assert_eq!(d.estimated(), (Duration::ZERO, true));
}

#[test]
fn validate_checks() {
    let d = parse(
        r#"{"name": "t", "steps": [
            {"workload": "nope.nothing", "optional": true},
            {"workload": "nope.nothing"},
            {"workload": "cpu.fft", "params": {"no_such_param": 1}},
            {"workload": "cpu.fft"}]}"#,
    )
    .expect("parse");
    let c = d.validate(&engine());
    assert!(matches!(&c[0], StepCheck::Skipped(m) if m.contains("nope.nothing")), "{c:?}");
    assert!(matches!(&c[1], StepCheck::Invalid(m) if m.contains("nope.nothing")), "{c:?}");
    assert!(matches!(&c[2], StepCheck::Invalid(_)), "{c:?}");
    assert_eq!(c[3], StepCheck::Ok);
}

#[test]
fn load_all_with_user_dir() {
    let dir = std::env::temp_dir().join(format!("sb-suite-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let w = |f: &str, t: &str| std::fs::write(dir.join(f), t).expect("write");
    w("a-mine.json", r#"{"name": "mine", "steps": [{"workload": "cpu.fft"}]}"#);
    w("b-clash.json", r#"{"name": "quick-check", "steps": [{"workload": "cpu.fft"}]}"#);
    w("c-broken.json", "{ not json");
    w("d-readme.txt", "ignored");
    let (loaded, notices) = suite::load_all(Some(&dir));
    assert_eq!(loaded.len(), 4, "{notices:?}");
    assert_eq!(loaded[3].def.name, "mine");
    assert!(matches!(&loaded[3].source, Source::File(p) if p.ends_with("a-mine.json")));
    assert_eq!(notices.len(), 2, "{notices:?}");
    assert!(notices.iter().any(|n| n.contains("b-clash.json") && n.contains("already defined")));
    assert!(notices.iter().any(|n| n.contains("c-broken.json")));
    assert_eq!(suite::find("mine", Some(&dir)).expect("find").def.name, "mine");
    assert!(matches!(suite::find("zzz", Some(&dir)), Err(SuiteError::NotFound(_))));
    assert!(suite::load_file(&dir.join("c-broken.json")).is_err());
    let _ = std::fs::remove_dir_all(&dir);
    let (none, n) = suite::load_all(Some(&dir));
    assert_eq!((none.len(), n.len()), (3, 0));
}
