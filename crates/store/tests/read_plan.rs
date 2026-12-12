//! Read-path measurement for telemetry/iterations (decision input for the telemetry index fix). Measurement only.
use engine::{IterationRecord, LogicalProcessor, Pinning, RepeatSummary, RunEvent, RunSpec, RunStatus, RunSummary};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use store::{StoreError, Store};
use telemetry::Reading;
use workload_api::{CONTRACT_VERSION, Descriptor, Metric, Mode, Requirements, WorkloadClass};

const MS: u64 = 1_000_000;

fn descriptor() -> Descriptor {
    Descriptor {
        id: "cpu.mock".into(),
        version: "1".into(),
        class: WorkloadClass::Cpu,
        name: "mock".into(),
        description: "mock".into(),
        stresses: Vec::new(),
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
        repeats: vec![RepeatSummary { repeat: 0, wall_ns: 1, busy_ns: 1, ops: 1, bytes: 0, ops_per_sec: 1.0, iterations: 1, errors: 0, parts: Vec::new(), skipped_parts: Vec::new() }],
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
    insert_tel: Duration,
    insert_iter: Duration,
    finish: Duration,
}

/// Record one run: `ticks` telemetry ticks x 83 channels, `iters` iterations x 16 workers (0 = none).
fn record_run(store: &mut Store, names: &[String], ticks: u64, iters: u64, extra: &[Metric]) -> Rec {
    try_record_run(store, names, ticks, iters, extra).unwrap()
}

/// Extra metrics whose serialized JSON is at least `target` bytes (empty when 0).
fn extra_metrics(target: u64) -> Vec<Metric> {
    let mut v = Vec::new();
    if target == 0 {
        return v;
    }
    let mut k = 0u32;
    while (serde_json::to_string(&v).unwrap().len() as u64) < target {
        v.push(Metric { name: format!("bench_metric_{k:03}"), unit: "u".into(), value: 1234.5678 + k as f64 });
        k += 1;
    }
    v
}

fn try_record_run(
    store: &mut Store,
    names: &[String],
    ticks: u64,
    iters: u64,
    extra: &[Metric],
) -> Result<Rec, StoreError> {
    let t0 = Instant::now();
    let mut rec = store.recorder();
    let id = rec.record(&started())?.unwrap();
    for k in 0..ticks {
        let readings = names
            .iter()
            .enumerate()
            .map(|(c, n)| Reading { channel: n.clone(), value: 1000.0 + (c as u64 * 7 + k % 13) as f64 })
            .collect();
        rec.record(&RunEvent::Telemetry { t_ns: k * 1000 * MS, readings })?;
    }
    let insert_tel = t0.elapsed();
    let t1 = Instant::now();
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
                extra: extra.to_vec(),
                lp: lp(w as u8 * 2),
            }))?;
        }
    }
    let insert_iter = t1.elapsed();
    let insert = t0.elapsed();
    let t = Instant::now();
    rec.record(&finished())?;
    let finish = t.elapsed();
    rec.finish()?;
    Ok(Rec { id, insert, insert_tel, insert_iter, finish })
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

/// Used (non-free) pages in MB: unaffected by freelist reuse, unlike the file size.
fn used_mb(raw: &rusqlite::Connection) -> f64 {
    let pc: i64 = raw.query_row("PRAGMA page_count", [], |r| r.get(0)).unwrap();
    let fc: i64 = raw.query_row("PRAGMA freelist_count", [], |r| r.get(0)).unwrap();
    let ps: i64 = raw.query_row("PRAGMA page_size", [], |r| r.get(0)).unwrap();
    (pc - fc) as f64 * ps as f64 / 1_048_576.0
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

/// Order-sensitive checksum read. `lean` = 7-column scan shape, else the 10-column read shape. Returns (ms, rows, checksum).
fn iter_ck(raw: &rusqlite::Connection, sql: &str, id: i64, lean: bool) -> (f64, u64, u64) {
    let t = Instant::now();
    let mut st = raw.prepare(sql).unwrap();
    let mut rows = st.query([id]).unwrap();
    let (mut n, mut h) = (0u64, 0u64);
    let mix = |h: u64, v: u64| h.rotate_left(5).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ v;
    while let Some(r) = rows.next().unwrap() {
        n += 1;
        if lean {
            for c in 0..5 {
                h = mix(h, r.get::<_, i64>(c).unwrap() as u64);
            }
            h = mix(h, r.get::<_, Option<i64>>(5).unwrap().unwrap_or(0) as u64);
            h = mix(h, r.get::<_, Option<i64>>(6).unwrap().unwrap_or(0) as u64);
        } else {
            for c in 0..7 {
                h = mix(h, r.get::<_, i64>(c).unwrap() as u64);
            }
            let extra: Option<String> = r.get(7).unwrap();
            h = mix(h, extra.map_or(0, |s| s.len() as u64));
            h = mix(h, r.get::<_, Option<i64>>(8).unwrap().unwrap_or(0) as u64);
            h = mix(h, r.get::<_, Option<i64>>(9).unwrap().unwrap_or(0) as u64);
        }
    }
    std::hint::black_box(h);
    (ms(t.elapsed()), n, h)
}

/// Plan + two timed checksum reads; asserts rows/checksum against `expect` when given. Returns (rows, checksum).
fn iter_variant(raw: &rusqlite::Connection, name: &str, sql: &str, id: i64, lean: bool, expect: Option<(u64, u64)>, out: &mut Vec<ReadRes>) -> (u64, u64) {
    let lines = plan(raw, sql, id);
    for l in &lines {
        eprintln!("EXPLAIN [{name}] {l}");
    }
    let dec = |s: &str| if lean { iter_read_lean(raw, s, id) } else { iter_read(raw, s, id) };
    let (r1, r2) = (dec(sql), dec(sql));
    // Separate untimed pass for the row-count / checksum assert.
    let (_, n, h) = iter_ck(raw, sql, id, lean);
    if let Some(e) = expect {
        assert_eq!((n, h), e, "{name}: rows/checksum differ from baseline");
    }
    eprintln!("{name}: run1 {r1:.0} ms, run2 {r2:.0} ms, rows {n}");
    out.push(ReadRes { name: name.into(), plan: lines.join("; "), r1, r2, viol: 0 });
    (n, h)
}

const ITER_COLS: &str = "run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, bytes, extra_json, lp_group, lp_number";
const COVER_COLS: &str = "run_id, repeat, worker, idx, t_start_ns, duration_ns, ops, lp_group, lp_number";
const ITER_TABLE_BODY: &str = "run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE, repeat INTEGER NOT NULL, worker INTEGER NOT NULL, idx INTEGER NOT NULL, t_start_ns INTEGER NOT NULL, duration_ns INTEGER NOT NULL, ops INTEGER NOT NULL, bytes INTEGER NOT NULL, extra_json TEXT, lp_group INTEGER, lp_number INTEGER, PRIMARY KEY(run_id, repeat, worker, idx)";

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
    let only_iter = std::env::var("SB_READ_PLAN_ONLY_ITER").map(|v| v == "1").unwrap_or(false);
    let extra_target = env_u64("SB_READ_PLAN_EXTRA_BYTES", 0);
    let extra = extra_metrics(extra_target);
    let extra_len = if extra.is_empty() { 0 } else { serde_json::to_string(&extra).unwrap().len() };
    let names = channel_names();
    eprintln!(
        "config: iterations {} (x16 workers = {} per worker), ticks {ticks}, insert step {do_insert}, only_iter {only_iter}, extra bytes target {extra_target} actual {extra_len}",
        iters * 16,
        iters
    );

    // Step 1: three runs in one DB.
    let path = tmp_db();
    let mut store = Store::open(&path).unwrap();
    let _a = record_run(&mut store, &names, 5_000, 0, &extra);
    let b = record_run(&mut store, &names, ticks, iters, &extra);
    let _c = record_run(&mut store, &names, 5_000, 0, &extra);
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
    if !only_iter {
        run_variant(&raw, "T0", T0, id, &mut res);
        run_variant(&raw, "T1", T1, id, &mut res);
        run_variant(&raw, "T2", T2, id, &mut res);
    }

    let create = |sql: &str, label: &str, costs: &mut Vec<(String, f64, f64)>| {
        checkpoint(&raw);
        let before = size_mb(&path);
        let ub = used_mb(&raw);
        let t = Instant::now();
        raw.execute_batch(sql).unwrap();
        let el = ms(t.elapsed());
        checkpoint(&raw);
        let after = size_mb(&path);
        let ua = used_mb(&raw);
        eprintln!("{label}: CREATE {el:.0} ms, file size delta {:.1} MB (db {after:.1} MB), used-pages delta {:.1} MB", after - before, ua - ub);
        costs.push((format!("{label} CREATE INDEX"), el, after - before));
        costs.push((format!("{label} used-pages delta"), 0.0, ua - ub));
    };

    create("CREATE INDEX tmp_tel_time ON telemetry(run_id, t_ns, channel)", "T3 tmp_tel_time", &mut costs);
    if !only_iter {
        run_variant(&raw, "T3", T0, id, &mut res);
    }
    raw.execute_batch("DROP INDEX tmp_tel_time").unwrap();

    create("CREATE INDEX tmp_tel_t ON telemetry(run_id, t_ns)", "T3b tmp_tel_t", &mut costs);
    if !only_iter {
        run_variant(&raw, "T3b (T0 text)", T0, id, &mut res);
        run_variant(&raw, "T3b (ORDER BY t_ns)", T3B2, id, &mut res);
    }
    raw.execute_batch("DROP INDEX tmp_tel_t").unwrap();

    create("CREATE INDEX tmp_tel_cover ON telemetry(run_id, t_ns, channel, value)", "T4 tmp_tel_cover", &mut costs);
    if !only_iter {
        run_variant(&raw, "T4", T0, id, &mut res);
    }

    // T5: link_health query on an existing channel.
    if !only_iter {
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
    if !only_iter {
        api_reads(&store, id, &raw, "cover", &mut api);
    }
    raw.execute_batch("DROP INDEX tmp_tel_cover").unwrap();

    // T6: bigger temp/cache.
    if !only_iter {
        raw.execute_batch("PRAGMA temp_store=MEMORY; PRAGMA cache_size=-262144;").unwrap();
        run_variant(&raw, "T6 (temp MEM, cache 256MB)", T0, id, &mut res);
        raw.execute_batch("PRAGMA temp_store=DEFAULT; PRAGMA cache_size=-2000;").unwrap();
    }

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

    // Baseline row count / checksums for the new variants (timings not recorded).
    let (_, bn1, bh1) = iter_ck(&raw, I1, id, true);
    let (_, bn0, bh0) = iter_ck(&raw, I0, id, false);
    let base_lean = (bn1, bh1);
    let base_full = (bn0, bh0);

    // I4: covering index (note: generator writes extra_json NULL / bytes 0, so the covering benefit is a LOWER bound for mem/gpu/storage rows).
    {
        let ddl = format!("CREATE INDEX tmp_iter_cover ON iterations({COVER_COLS})");
        create(&ddl, "I4 tmp_iter_cover", &mut costs);
        let (_, _) = iter_variant(&raw, "I4 scan SQL (cover)", I1, id, true, Some(base_lean), &mut res);
        let lines = plan(&raw, I1, id);
        if !lines.iter().any(|l| l.contains("COVERING INDEX tmp_iter_cover")) {
            eprintln!("I4 FINDING: planner does NOT use COVERING INDEX tmp_iter_cover for ITERATION_SCAN_SQL: {lines:?}");
            let forced = I1.replace("FROM iterations", "FROM iterations INDEXED BY tmp_iter_cover");
            iter_variant(&raw, "I4 scan SQL INDEXED BY", &forced, id, true, Some(base_lean), &mut res);
        }
        iter_variant(&raw, "I4 read SQL (cover idx)", I0, id, false, Some(base_full), &mut res);
        raw.execute("UPDATE runs SET derived_json = NULL", []).unwrap();
        let (a, b) = timed2("iter_cover raw scan read", &|| {
            iter_read_lean(&raw, I1, id);
        });
        api.push(("iter_cover raw scan read".into(), a, b));
        let (a, b) = timed2("iter_cover repeat_points (NULL scan)", &|| {
            assert!(store.repeat_points(id).unwrap().repeats[0].clock.is_ok());
        });
        api.push(("iter_cover repeat_points scan".into(), a, b));
        let (a, b) = timed2("iter_cover core_map (NULL scan)", &|| {
            assert!(store.core_map(id).unwrap().is_some());
        });
        api.push(("iter_cover core_map scan".into(), a, b));
        raw.execute_batch("DROP INDEX tmp_iter_cover").unwrap();
    }

    // I5: clustered (WITHOUT ROWID) copy.
    {
        checkpoint(&raw);
        let before = size_mb(&path);
        let ub = used_mb(&raw);
        let t = Instant::now();
        raw.execute_batch(&format!("CREATE TABLE tmp_iter_wr({}) WITHOUT ROWID", ITER_TABLE_BODY.replace(" REFERENCES runs(id) ON DELETE CASCADE", ""))).unwrap();
        let ins = raw.execute(&format!("INSERT INTO tmp_iter_wr SELECT {ITER_COLS} FROM iterations"), []);
        let el = ms(t.elapsed());
        match ins {
            Err(e) => eprintln!("I5 SKIPPED: copy into tmp_iter_wr failed (UNIQUE or other): {e}"),
            Ok(_) => {
                checkpoint(&raw);
                let after = size_mb(&path);
                let ud = used_mb(&raw) - ub;
                eprintln!("I5 tmp_iter_wr: CREATE+copy {el:.0} ms, file size delta {:.1} MB (db {after:.1} MB), used-pages delta {ud:.1} MB", after - before);
                costs.push(("I5 tmp_iter_wr CREATE+copy".into(), el, after - before));
                costs.push(("I5 tmp_iter_wr used-pages delta".into(), 0.0, ud));
                let scan = I1.replace("FROM iterations", "FROM tmp_iter_wr");
                let read = I0.replace("FROM iterations", "FROM tmp_iter_wr");
                iter_variant(&raw, "I5 scan SQL (clustered)", &scan, id, true, Some(base_lean), &mut res);
                iter_variant(&raw, "I5 read SQL (clustered)", &read, id, false, Some(base_full), &mut res);
            }
        }
        raw.execute_batch("DROP TABLE IF EXISTS tmp_iter_wr").unwrap();
        checkpoint(&raw);
    }

    // I6 informational: rowid order (not order-compatible with the scan consumers).
    {
        let sql = "SELECT repeat, worker, t_start_ns, duration_ns, ops, lp_group, lp_number FROM iterations WHERE run_id = ?1 ORDER BY rowid";
        let lines = plan(&raw, sql, id);
        for l in &lines {
            eprintln!("EXPLAIN [I6] {l}");
        }
        let (r1, r2) = (iter_read_lean(&raw, sql, id), iter_read_lean(&raw, sql, id));
        eprintln!("I6: run1 {r1:.0} ms, run2 {r2:.0} ms");
        res.push(ReadRes { name: "I6 ORDER BY rowid (info)".into(), plan: lines.join("; "), r1, r2, viol: 0 });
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
        let cover_ddl = format!("CREATE INDEX tmp_iter_cover ON iterations({COVER_COLS})");
        let replace_ddl = format!("DROP INDEX iterations_by_run; CREATE INDEX iterations_by_run ON iterations({COVER_COLS})");
        let clustered_ddl = format!("DROP TABLE iterations; CREATE TABLE iterations({ITER_TABLE_BODY}) WITHOUT ROWID");
        let variants: [(&str, Option<&str>); 4] = [
            ("control", None),
            ("iter_cover_add", Some(&cover_ddl)),
            ("iter_cover_replace", Some(&replace_ddl)),
            ("iter_clustered", Some(&clustered_ddl)),
        ];
        // (name, iteration-phase ms, Finished ms, DB MB)
        let mut s4: Vec<(&str, f64, f64, f64)> = Vec::new();
        for (name, ddl) in variants {
            let p = tmp_db();
            let mut s = Store::open(&p).unwrap();
            if let Some(d) = ddl {
                let c = rusqlite::Connection::open(&p).unwrap();
                c.execute_batch(d).unwrap();
            }
            match try_record_run(&mut s, &names, ticks, iters, &extra) {
                Err(e) => {
                    eprintln!("STEP4 {name}: FAILED recording: {e:?}");
                    costs.push((format!("FAILED recording [{name}]"), 0.0, 0.0));
                }
                Ok(r) => {
                    let c = rusqlite::Connection::open(&p).unwrap();
                    checkpoint(&c);
                    let sz = size_mb(&p);
                    let (avg_extra, n_rows): (Option<f64>, i64) = c
                        .query_row(
                            "SELECT AVG(length(extra_json)), COUNT(*) FROM iterations WHERE run_id = ?1",
                            [r.id],
                            |row| Ok((row.get(0)?, row.get(1)?)),
                        )
                        .unwrap();
                    let page_size: i64 = c.query_row("PRAGMA page_size", [], |row| row.get(0)).unwrap();
                    eprintln!(
                        "STEP4 {name}: avg extra_json {:.1} B over {n_rows} rows; page_size {page_size}",
                        avg_extra.unwrap_or(0.0)
                    );
                    eprintln!(
                        "STEP4 {name}: telemetry phase {:.0} ms; iteration phase {:.0} ms; insert total {:.0} ms; Finished record() {:.0} ms; DB {sz:.1} MB; avg extra_json {:.1} B",
                        ms(r.insert_tel),
                        ms(r.insert_iter),
                        ms(r.insert),
                        ms(r.finish),
                        avg_extra.unwrap_or(0.0)
                    );
                    costs.push((format!("insert total [{name}]"), ms(r.insert), sz));
                    costs.push((format!("iteration phase [{name}]"), ms(r.insert_iter), sz));
                    costs.push((format!("Finished record() [{name}]"), ms(r.finish), sz));
                    s4.push((name, ms(r.insert_iter), ms(r.finish), sz));
                    for (tag, sql) in [("scan SQL", I1), ("read SQL", I0)] {
                        for l in plan(&c, sql, r.id) {
                            eprintln!("STEP4 EXPLAIN [{name}] [{tag}] {l}");
                        }
                    }
                    let (a, b) = timed2(&format!("STEP4 {name} raw scan read"), &|| {
                        iter_read_lean(&c, I1, r.id);
                    });
                    costs.push((format!("STEP4 raw scan read run1/run2 [{name}]"), a, b));
                    let (a, b) = timed2(&format!("STEP4 {name} for_each_iteration(no-op)"), &|| {
                        s.for_each_iteration(r.id, |_r| Ok::<(), StoreError>(())).unwrap();
                    });
                    costs.push((format!("STEP4 for_each_iteration run1/run2 [{name}]"), a, b));
                    let (a, b) = timed2(&format!("STEP4 {name} json full read"), &|| {
                        let _: (i64, Option<i64>) = c
                            .query_row(
                                "SELECT COUNT(*), SUM(length(extra_json)) FROM iterations WHERE run_id = ?1",
                                [r.id],
                                |row| Ok((row.get(0)?, row.get(1)?)),
                            )
                            .unwrap();
                    });
                    costs.push((format!("STEP4 page_kind-like json read run1/run2 [{name}]"), a, b));
                }
            }
            drop(s);
            cleanup(&p);
        }
        if let Some(&(_, ci, cf, cs)) = s4.iter().find(|v| v.0 == "control") {
            for &(n, i, f, sz) in s4.iter().filter(|v| v.0 != "control") {
                costs.push((format!("iteration phase delta vs control [{n}]"), i - ci, sz - cs));
                costs.push((format!("Finished delta vs control [{n}]"), f - cf, 0.0));
            }
        }
    }
    eprintln!("\n=== COSTS ===");
    eprintln!("{:<50} | {:>10} | {:>9}", "item", "ms", "size MB");
    for (n, m, s) in &costs {
        eprintln!("{n:<50} | {m:>10.0} | {s:>9.1}");
    }
}
