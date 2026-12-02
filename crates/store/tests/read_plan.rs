//! Read-path measurement for telemetry/iterations (decision input for the telemetry index fix). Measurement only.
use engine::{IterationRecord, LogicalProcessor, Pinning, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use store::{StoreError, Store};
use telemetry::Reading;
use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

const MS: u64 = 1_000_000;

fn descriptor() -> Descriptor {
    Descriptor {
        id: "cpu.mock".into(),
        version: "1".into(),
        class: WorkloadClass::Cpu,
        name: "mock".into(),
        description: "mock".into(),
        params_schema: json!({"type": "object"}),
        default_params: json!({}),
        ops_unit: "ops".into(),
        requirements: Requirements::default(),
        contract_version: CONTRACT_VERSION,
    }
}

fn system() -> engine::SystemInfo {
    let cores: Vec<Value> = (0..16u32)
        .map(|c| json!({"id": c, "lps": [{"group": 0, "number": c as u8 * 2}, {"group": 0, "number": c as u8 * 2 + 1}]}))
        .collect();
    serde_json::from_value(json!({"topology": {"cores": cores}})).expect("system")
}

fn lp(n: u8) -> Option<LogicalProcessor> {
    Some(LogicalProcessor { group: 0, number: n })
}

fn started() -> RunEvent {
    let mut spec = RunSpec::new("cpu.mock", Mode::Bench);
    spec.label = Some("d".into());
    spec.pinning = Pinning::CoreCycle;
    RunEvent::Started {
        run_id: uuid::Uuid::new_v4(),
        started_at: chrono::Utc::now(),
        spec,
        descriptor: descriptor(),
        resolved_params: json!({}),
        threads: 2,
        channels: Vec::new(),
        system: system(),
        affinity: Vec::new(),
        cycle: Vec::new(),
    }
}

fn finished() -> RunEvent {
    RunEvent::Finished(RunSummary {
        status: RunStatus::Completed,
        wall_ns: 1,
        iterations: 1,
        errors: 0,
        repeats: vec![RepeatSummary { repeat: 0, wall_ns: 1, busy_ns: 1, ops: 1, bytes: 0, ops_per_sec: 1.0, iterations: 1, errors: 0 }],
        failure: None,
        hw_errors: 0,
        hw_memory_errors: 0,
        hw_sources: Vec::new(),
        abort: None,
        abandoned_workers: 0,
    })
}

fn channel_names() -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for suffix in ["active_clock", "req_clock", "vid", "power"] {
        names.extend((0..16).map(|c| format!("amd.core{c}_{suffix}")));
    }
    names.extend((0..19).map(|i| format!("misc.channel{i}")));
    assert_eq!(names.len(), 83);
    names
}

fn cleanup(path: &Path) {
    for suffix in ["", "-wal", "-shm"] {
        let mut p = path.to_path_buf().into_os_string();
        p.push(suffix);
        let _ = std::fs::remove_file(p);
    }
}

fn tmp_db() -> PathBuf {
    std::env::temp_dir().join(format!("stressbench-readplan-{}.db", uuid::Uuid::new_v4()))
}

fn env_u64(k: &str, d: u64) -> u64 {
    std::env::var(k).ok().and_then(|v| v.replace('_', "").parse().ok()).unwrap_or(d)
}

struct Rec {
    id: i64,
    insert: Duration,
    finish: Duration,
}

/// Record one run: `ticks` telemetry ticks x 83 channels, `iters` iterations x 16 workers (0 = none).
fn record_run(store: &mut Store, names: &[String], ticks: u64, iters: u64) -> Rec {
    let t0 = Instant::now();
    let mut rec = store.recorder();
    let id = rec.record(&started()).unwrap().unwrap();
    for k in 0..ticks {
        let readings = names
            .iter()
            .enumerate()
            .map(|(c, n)| Reading { channel: n.clone(), value: 1000.0 + (c as u64 * 7 + k % 13) as f64 })
            .collect();
        rec.record(&RunEvent::Telemetry { t_ns: k * 1000 * MS, readings }).unwrap();
    }
    for i in 0..iters {
        for w in 0..16u32 {
            rec.record(&RunEvent::Iteration(IterationRecord {
                repeat: 0,
                worker: w,
                index: i,
                t_start_ns: i * 920 * MS,
                duration_ns: 800 * MS,
                ops: 1,
                bytes: 0,
                extra: Vec::new(),
                lp: lp(w as u8 * 2),
            }))
            .unwrap();
        }
    }
    let insert = t0.elapsed();
    let t = Instant::now();
    rec.record(&finished()).unwrap();
    let finish = t.elapsed();
    rec.finish().unwrap();
    Rec { id, insert, finish }
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn size_mb(path: &Path) -> f64 {
    std::fs::metadata(path).map(|m| m.len() as f64 / 1_048_576.0).unwrap_or(0.0)
}

fn checkpoint(raw: &rusqlite::Connection) {
    raw.query_row("PRAGMA wal_checkpoint(TRUNCATE)", [], |_| Ok(())).unwrap();
}

fn plan(raw: &rusqlite::Connection, sql: &str, id: i64) -> Vec<String> {
    let mut st = raw.prepare(&format!("EXPLAIN QUERY PLAN {sql}")).unwrap();
    let rows = st.query_map([id], |r| r.get::<_, String>(3)).unwrap();
    rows.map(|r| r.unwrap()).collect()
}

struct ReadRes {
    name: String,
    plan: String,
    r1: f64,
    r2: f64,
    viol: u64,
}

fn tel_read(raw: &rusqlite::Connection, sql: &str, id: i64) -> (f64, u64) {
    let t = Instant::now();
    let mut st = raw.prepare(sql).unwrap();
    let mut rows = st.query([id]).unwrap();
    let (mut sum, mut viol, mut prev) = (0u64, 0u64, i64::MIN);
    while let Some(r) = rows.next().unwrap() {
        let t_ns: i64 = r.get(0).unwrap();
        let ch: String = r.get(1).unwrap();
        let v: f64 = r.get(2).unwrap();
        if t_ns < prev {
            viol += 1;
        }
        prev = t_ns;
        sum = sum.wrapping_add(t_ns as u64).wrapping_add(ch.len() as u64).wrapping_add(v.to_bits());
    }
    std::hint::black_box(sum);
    (ms(t.elapsed()), viol)
}

fn iter_read(raw: &rusqlite::Connection, sql: &str, id: i64) -> f64 {
    let t = Instant::now();
    let mut st = raw.prepare(sql).unwrap();
    let mut rows = st.query([id]).unwrap();
    let mut sum = 0u64;
    while let Some(r) = rows.next().unwrap() {
        for c in 0..7 {
            sum = sum.wrapping_add(r.get::<_, i64>(c).unwrap() as u64);
        }
        let extra: Option<String> = r.get(7).unwrap();
        let g: Option<i64> = r.get(8).unwrap();
        let n: Option<i64> = r.get(9).unwrap();
        sum = sum.wrapping_add(extra.map_or(0, |s| s.len() as u64)).wrapping_add(g.unwrap_or(0) as u64).wrapping_add(n.unwrap_or(0) as u64);
    }
    std::hint::black_box(sum);
    ms(t.elapsed())
}

/// I1: the lean derived-scan column set (7 columns), all decoded.
fn iter_read_lean(raw: &rusqlite::Connection, sql: &str, id: i64) -> f64 {
    let t = Instant::now();
    let mut st = raw.prepare(sql).unwrap();
    let mut rows = st.query([id]).unwrap();
    let mut sum = 0u64;
    while let Some(r) = rows.next().unwrap() {
        for c in 0..5 {
            sum = sum.wrapping_add(r.get::<_, i64>(c).unwrap() as u64);
        }
        let g: Option<i64> = r.get(5).unwrap();
        let n: Option<i64> = r.get(6).unwrap();
        sum = sum.wrapping_add(g.unwrap_or(0) as u64).wrapping_add(n.unwrap_or(0) as u64);
    }
    std::hint::black_box(sum);
    ms(t.elapsed())
}

/// I2: index-only read of (repeat, worker, idx).
fn iter_index_only(raw: &rusqlite::Connection, sql: &str, id: i64) -> f64 {
    let t = Instant::now();
    let mut st = raw.prepare(sql).unwrap();
    let mut rows = st.query([id]).unwrap();
    let mut sum = 0u64;
    while let Some(r) = rows.next().unwrap() {
        for c in 0..3 {
            sum = sum.wrapping_add(r.get::<_, i64>(c).unwrap() as u64);
        }
    }
    std::hint::black_box(sum);
    ms(t.elapsed())
}

/// I3: step only, no column reads (SQLite still does the table lookup and record decode before returning a row).
fn iter_step_only(raw: &rusqlite::Connection, sql: &str, id: i64) -> f64 {
    let t = Instant::now();
    let mut st = raw.prepare(sql).unwrap();
    let mut rows = st.query([id]).unwrap();
    let mut n = 0u64;
    while let Some(_r) = rows.next().unwrap() {
        n += 1;
    }
    std::hint::black_box(n);
    ms(t.elapsed())
}

fn run_variant(raw: &rusqlite::Connection, name: &str, sql: &str, id: i64, out: &mut Vec<ReadRes>) {
    let lines = plan(raw, sql, id);
    for l in &lines {
        eprintln!("EXPLAIN [{name}] {l}");
    }
    let (r1, v1) = tel_read(raw, sql, id);
    let (r2, _v2) = tel_read(raw, sql, id);
    eprintln!("{name}: run1 {r1:.0} ms, run2 {r2:.0} ms, violations {v1}");
    out.push(ReadRes { name: name.into(), plan: lines.join("; "), r1, r2, viol: v1 });
}

const T0: &str = "SELECT t_ns, channel, value FROM telemetry WHERE run_id = ?1 ORDER BY t_ns, channel";
const T1: &str = "SELECT t_ns, channel, value FROM telemetry WHERE run_id = ?1 ORDER BY rowid";
const T2: &str = "SELECT t_ns, channel, value FROM telemetry WHERE run_id = ?1";
const T3B2: &str = "SELECT t_ns, channel, value FROM telemetry WHERE run_id = ?1 ORDER BY t_ns";
const I1: &str = "SELECT repeat, worker, t_start_ns, duration_ns, ops, lp_group, lp_number FROM iterations WHERE run_id = ?1 ORDER BY repeat, worker, idx";
const I2: &str = "SELECT repeat, worker, idx FROM iterations WHERE run_id = ?1 ORDER BY repeat, worker, idx";
const I0: &str = "SELECT repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, lp_group, lp_number FROM iterations WHERE run_id = ?1 ORDER BY repeat, worker, idx";

fn timed2(label: &str, f: &dyn Fn()) -> (f64, f64) {
    let t = Instant::now();
    f();
    let a = ms(t.elapsed());
    let t = Instant::now();
    f();
    let b = ms(t.elapsed());
    eprintln!("{label}: run1 {a:.0} ms, run2 {b:.0} ms");
    (a, b)
}

fn api_reads(store: &Store, id: i64, raw: &rusqlite::Connection, tag: &str, out: &mut Vec<(String, f64, f64)>) {
    // NULL the derived_json so the scans really run.
    raw.execute("UPDATE runs SET derived_json = NULL", []).unwrap();
    let (a, b) = timed2(&format!("{tag} for_each_telemetry(no-op)"), &|| {
        store.for_each_telemetry(id, |_r| Ok::<(), StoreError>(())).unwrap();
    });
    out.push((format!("{tag} for_each_telemetry"), a, b));
    let (a, b) = timed2(&format!("{tag} repeat_points (NULL scan)"), &|| {
        assert!(store.repeat_points(id).unwrap().repeats[0].clock.is_ok());
    });
    out.push((format!("{tag} repeat_points scan"), a, b));
    let (a, b) = timed2(&format!("{tag} core_map (NULL scan)"), &|| {
        assert!(store.core_map(id).unwrap().is_some());
    });
    out.push((format!("{tag} core_map scan"), a, b));
}

fn count(raw: &rusqlite::Connection, table: &str, id: i64) -> i64 {
    raw.query_row(&format!("SELECT COUNT(*) FROM {table} WHERE run_id = ?1"), [id], |r| r.get(0)).unwrap()
}

#[test]
#[ignore = "timing: read-plan variants; run with --release --ignored --nocapture"]
fn read_plan_variants() {
    let iters = env_u64("SB_READ_PLAN_ITERS", 1_000_000) / 16;
    let ticks = env_u64("SB_READ_PLAN_TICKS", 57_600);
    let do_insert = std::env::var("SB_READ_PLAN_INSERT").map(|v| v == "1").unwrap_or(false);
    let names = channel_names();
    eprintln!("config: iterations {} (x16 workers = {} per worker), ticks {ticks}, insert step {do_insert}", iters * 16, iters);

    // Step 1: three runs in one DB.
    let path = tmp_db();
    let mut store = Store::open(&path).unwrap();
    let _a = record_run(&mut store, &names, 5_000, 0);
    let b = record_run(&mut store, &names, ticks, iters);
    let _c = record_run(&mut store, &names, 5_000, 0);
    let id = b.id;
    let raw = rusqlite::Connection::open(&path).unwrap();
    checkpoint(&raw);
    let tel_rows = count(&raw, "telemetry", id);
    let it_rows = count(&raw, "iterations", id);
    let base_size = size_mb(&path);
    eprintln!("STEP1 run B insert phase {:.0} ms; Finished record() {:.0} ms", ms(b.insert), ms(b.finish));
    eprintln!("STEP1 run B telemetry rows {tel_rows}, iteration rows {it_rows}; DB size after checkpoint {base_size:.1} MB");

    let mut costs: Vec<(String, f64, f64)> = vec![
        ("B insert phase".into(), ms(b.insert), base_size),
        ("B Finished record()".into(), ms(b.finish), base_size),
    ];

    // Step 2: public API baselines.
    let mut api: Vec<(String, f64, f64)> = Vec::new();
    api_reads(&store, id, &raw, "base", &mut api);
    let (a, bb) = timed2("base for_each_iteration(no-op)", &|| {
        store.for_each_iteration(id, |_r| Ok::<(), StoreError>(())).unwrap();
    });
    api.push(("base for_each_iteration".into(), a, bb));

    // Step 3: raw SQL variants.
    let mut res: Vec<ReadRes> = Vec::new();
    run_variant(&raw, "T0", T0, id, &mut res);
    run_variant(&raw, "T1", T1, id, &mut res);
    run_variant(&raw, "T2", T2, id, &mut res);

    let create = |sql: &str, label: &str, costs: &mut Vec<(String, f64, f64)>| {
        checkpoint(&raw);
        let before = size_mb(&path);
        let t = Instant::now();
        raw.execute_batch(sql).unwrap();
        let el = ms(t.elapsed());
        checkpoint(&raw);
        let after = size_mb(&path);
        eprintln!("{label}: CREATE {el:.0} ms, size delta {:.1} MB (db {after:.1} MB)", after - before);
        costs.push((format!("{label} CREATE INDEX"), el, after - before));
    };

    create("CREATE INDEX tmp_tel_time ON telemetry(run_id, t_ns, channel)", "T3 tmp_tel_time", &mut costs);
    run_variant(&raw, "T3", T0, id, &mut res);
    raw.execute_batch("DROP INDEX tmp_tel_time").unwrap();

    create("CREATE INDEX tmp_tel_t ON telemetry(run_id, t_ns)", "T3b tmp_tel_t", &mut costs);
    run_variant(&raw, "T3b (T0 text)", T0, id, &mut res);
    run_variant(&raw, "T3b (ORDER BY t_ns)", T3B2, id, &mut res);
    raw.execute_batch("DROP INDEX tmp_tel_t").unwrap();

    create("CREATE INDEX tmp_tel_cover ON telemetry(run_id, t_ns, channel, value)", "T4 tmp_tel_cover", &mut costs);
    run_variant(&raw, "T4", T0, id, &mut res);

    // T5: link_health query on an existing channel.
    {
        let sql = "SELECT MAX(value) FROM telemetry WHERE run_id = ?1 AND channel = 'amd.core0_power'";
        let lines = plan(&raw, sql, id);
        for l in &lines {
            eprintln!("EXPLAIN [T5] {l}");
        }
        let mut times = [0f64; 2];
        for t in times.iter_mut() {
            let s = Instant::now();
            let m: Option<f64> = raw.query_row(sql, [id], |r| r.get(0)).unwrap();
            std::hint::black_box(m);
            *t = ms(s.elapsed());
        }
        eprintln!("T5: run1 {:.0} ms, run2 {:.0} ms", times[0], times[1]);
        res.push(ReadRes { name: "T5 link_health MAX (cover idx)".into(), plan: lines.join("; "), r1: times[0], r2: times[1], viol: 0 });
    }

    // 3g: end-to-end with covering index.
    api_reads(&store, id, &raw, "cover", &mut api);
    raw.execute_batch("DROP INDEX tmp_tel_cover").unwrap();

    // T6: bigger temp/cache.
    raw.execute_batch("PRAGMA temp_store=MEMORY; PRAGMA cache_size=-262144;").unwrap();
    run_variant(&raw, "T6 (temp MEM, cache 256MB)", T0, id, &mut res);
    raw.execute_batch("PRAGMA temp_store=DEFAULT; PRAGMA cache_size=-2000;").unwrap();

    // I0: iteration read.
    {
        let lines = plan(&raw, I0, id);
        for l in &lines {
            eprintln!("EXPLAIN [I0] {l}");
        }
        let r1 = iter_read(&raw, I0, id);
        let r2 = iter_read(&raw, I0, id);
        eprintln!("I0: run1 {r1:.0} ms, run2 {r2:.0} ms");
        res.push(ReadRes { name: "I0 iterations read".into(), plan: lines.join("; "), r1, r2, viol: 0 });
    }

    // I1 lean 7-column read, I2 index-only read, I3 step-only on the I0 SQL (I0 - I3 = rusqlite `get` overhead only).
    {
        let lines = plan(&raw, I1, id);
        for l in &lines {
            eprintln!("EXPLAIN [I1] {l}");
        }
        let (r1, r2) = (iter_read_lean(&raw, I1, id), iter_read_lean(&raw, I1, id));
        eprintln!("I1: run1 {r1:.0} ms, run2 {r2:.0} ms");
        res.push(ReadRes { name: "I1 iter_read_lean (7 cols)".into(), plan: lines.join("; "), r1, r2, viol: 0 });

        let lines = plan(&raw, I2, id);
        for l in &lines {
            eprintln!("EXPLAIN [I2] {l}");
        }
        assert!(lines.iter().any(|l| l.contains("COVERING INDEX")), "{lines:?}");
        let (r1, r2) = (iter_index_only(&raw, I2, id), iter_index_only(&raw, I2, id));
        eprintln!("I2: run1 {r1:.0} ms, run2 {r2:.0} ms");
        res.push(ReadRes { name: "I2 iter_index_only (3 cols)".into(), plan: lines.join("; "), r1, r2, viol: 0 });

        let lines = plan(&raw, I0, id);
        let (r1, r2) = (iter_step_only(&raw, I0, id), iter_step_only(&raw, I0, id));
        eprintln!("I3: run1 {r1:.0} ms, run2 {r2:.0} ms");
        res.push(ReadRes { name: "I3 iter_step_only (I0-I3=get)".into(), plan: lines.join("; "), r1, r2, viol: 0 });
    }

    // Step 5 tables (reads).
    eprintln!("\n=== READS (run B: {tel_rows} telemetry rows, {it_rows} iteration rows) ===");
    eprintln!("{:<30} | {:>9} | {:>9} | {:>5} | plan", "variant", "run1 ms", "run2 ms", "viol");
    for r in &res {
        eprintln!("{:<30} | {:>9.0} | {:>9.0} | {:>5} | {}", r.name, r.r1, r.r2, r.viol, r.plan);
    }
    eprintln!("\n=== PUBLIC API (run1 / run2) ===");
    for (n, a, b) in &api {
        eprintln!("{n:<40} | {a:>9.0} | {b:>9.0}");
    }
    drop(raw);
    drop(store);
    cleanup(&path);

    // Step 4: index write cost.
    if do_insert {
        let variants: [(&str, Option<&str>); 4] = [
            ("control (no extra index)", None),
            ("tmp_tel_cover", Some("CREATE INDEX tmp_tel_cover ON telemetry(run_id, t_ns, channel, value)")),
            ("tmp_tel_time", Some("CREATE INDEX tmp_tel_time ON telemetry(run_id, t_ns, channel)")),
            ("tmp_tel_t", Some("CREATE INDEX tmp_tel_t ON telemetry(run_id, t_ns)")),
        ];
        for (name, ddl) in variants {
            let p = tmp_db();
            let mut s = Store::open(&p).unwrap();
            if let Some(d) = ddl {
                let c = rusqlite::Connection::open(&p).unwrap();
                c.execute_batch(d).unwrap();
            }
            let r = record_run(&mut s, &names, ticks, iters);
            let c = rusqlite::Connection::open(&p).unwrap();
            checkpoint(&c);
            let sz = size_mb(&p);
            eprintln!("STEP4 {name}: insert phase {:.0} ms; Finished record() {:.0} ms; DB {sz:.1} MB", ms(r.insert), ms(r.finish));
            costs.push((format!("insert phase [{name}]"), ms(r.insert), sz));
            costs.push((format!("Finished record() [{name}]"), ms(r.finish), sz));
            drop(c);
            drop(s);
            cleanup(&p);
        }
        let ctl = costs.iter().find(|c| c.0 == "insert phase [control (no extra index)]").map(|c| c.1).unwrap();
        let ctlf = costs.iter().find(|c| c.0 == "Finished record() [control (no extra index)]").map(|c| c.1).unwrap();
        let extra: Vec<(String, f64, f64)> = costs
            .iter()
            .filter(|c| c.0.starts_with("insert phase [tmp_"))
            .map(|c| (format!("index write cost {}", c.0), c.1 - ctl, 0.0))
            .chain(
                costs
                    .iter()
                    .filter(|c| c.0.starts_with("Finished record() [tmp_"))
                    .map(|c| (format!("Finished delta {}", c.0), c.1 - ctlf, 0.0)),
            )
            .collect();
        costs.extend(extra);
    }
    eprintln!("\n=== COSTS ===");
    eprintln!("{:<50} | {:>10} | {:>9}", "item", "ms", "size MB");
    for (n, m, s) in &costs {
        eprintln!("{n:<50} | {m:>10.0} | {s:>9.1}");
    }
}
