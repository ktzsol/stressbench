//! Manual perf sanity report (ignored by default; run in release with --nocapture).
use std::time::Instant;
use workload_api::{CancelToken, VerifyLevel, VerifyOutcome, WorkerCtx};

#[test]
#[ignore]
fn defaults_report() {
    let ctx = WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() };
    let mut cases: Vec<(&str, Option<&str>)> = vec![("mem.bandwidth", Some("read")), ("mem.bandwidth", Some("write")), ("mem.bandwidth", Some("copy")), ("mem.bandwidth", Some("write_nt")), ("mem.bandwidth", Some("copy_nt")), ("mem.latency", None)];
    for (id, kernel) in cases.drain(..) {
        let factories = workloads_mem::factories();
        let f = factories.iter().find(|f| f.descriptor().id == id).expect("factory");
        let mut params = f.descriptor().default_params;
        if let Some(k) = kernel {
            params["kernel"] = serde_json::json!(k);
        }
        let mut w = f.create();
        w.prepare(&ctx, &params).expect("prepare");
        w.run_iteration(&ctx).expect("warmup");
        let mut times = Vec::new();
        let mut bytes = 0u64;
        let mut lat = Vec::new();
        let mut pages = f64::NAN;
        for _ in 0..5 {
            let t = Instant::now();
            let r = w.run_iteration(&ctx).expect("iter");
            times.push(t.elapsed().as_secs_f64());
            bytes = r.bytes;
            for m in &r.extra {
                if m.name == "latency" {
                    lat.push(m.value);
                } else if m.name == "large_pages" {
                    pages = m.value;
                }
            }
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = times[times.len() / 2];
        let mibs = bytes as f64 / 1048576.0 / med;
        let lat_s = if lat.is_empty() { String::new() } else { format!(" latency={:.1} ns/load", lat[lat.len() / 2]) };
        eprintln!("{id} {} large_pages={pages} median={:.2} ms/iter {:.0} MiB/s{lat_s}", kernel.unwrap_or("-"), med * 1000.0, mibs);
        assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass, "{id} verify");
        w.teardown();
    }
}

/// mem.stability with an explicit 512 MiB buffer (the defaults would derive a share of all RAM): one warmup iteration,
/// then 10 timed iterations (one full test cycle for the `cycle` case; each fixed test runs 2-3 full tests).
#[test]
#[ignore]
fn pattern_report() {
    let ctx = WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() };
    for test in ["moving_inversions", "random", "address"] {
        let factories = workloads_mem::factories();
        let f = factories.iter().find(|f| f.descriptor().id == "mem.stability").expect("factory");
        let mut w = f.create();
        w.prepare(&ctx, &serde_json::json!({ "size_mib": 512, "test": test })).expect("prepare");
        w.run_iteration(&ctx).expect("warmup");
        let (mut secs, mut mib, mut pages) = (0.0, 0.0, f64::NAN);
        let mut per_phase = Vec::new();
        for _ in 0..10 {
            let t = Instant::now();
            let r = w.run_iteration(&ctx).expect("iter");
            let s = t.elapsed().as_secs_f64();
            secs += s;
            mib += r.bytes as f64 / 1048576.0;
            per_phase.push(format!("{:.0}", r.bytes as f64 / 1048576.0 / s));
            pages = r.extra.iter().find(|m| m.name == "large_pages").map_or(pages, |m| m.value);
        }
        eprintln!(
            "mem.stability {test} large_pages={pages} {:.1} ms/iter {:.0} MiB/s (per iteration MiB/s: {})",
            secs * 100.0,
            mib / secs,
            per_phase.join(" ")
        );
        assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass, "{test} verify");
        w.teardown();
    }
}
