//! `mem.latency`: DRAM pointer chase around one random cycle through every 64-byte line of a per-worker buffer.
use crate::common::{
    alloc_buffer, budget_shortfall, check_budget, large_pages_metric, numa_metrics, numa_mode, page_policy, param_u64,
    placement, worker_state, xorshift64star,
};
use platform::MemBuffer;
use serde_json::{Value, json};
use std::hint::black_box;
use std::time::Instant;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const DEFAULT_SIZE_MIB: u64 = 256;
const MAX_SIZE_MIB: u64 = 16384;
const DEFAULT_HOPS: u64 = 1_000_000;
const MAX_HOPS: u64 = 2_147_483_648;
/// u64 words per 64-byte line.
const WORDS_PER_LINE: usize = 8;

/// Factory for the memory-latency workload.
pub struct LatencyFactory;

impl WorkloadFactory for LatencyFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "mem.latency".into(),
            version: "1.1.0".into(),
            class: WorkloadClass::Memory,
            name: "Memory Latency".into(),
            description: "Dependent random reads to measure memory latency.".into(),
            stresses: vec!["RAM latency".to_string(), "memory controller".to_string(), "Infinity Fabric / uncore".to_string(), "high clocks".to_string(), "moderate heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["size_mib", "hops", "pages", "numa"],
                "properties": {
                    "size_mib": { "type": "integer", "minimum": 1, "maximum": MAX_SIZE_MIB, "default": DEFAULT_SIZE_MIB },
                    "hops": { "type": "integer", "minimum": 1, "maximum": MAX_HOPS, "default": DEFAULT_HOPS },
                    "pages": {
                        "type": "string",
                        "enum": ["auto", "large", "normal"],
                        "default": "auto",
                        "description": "Page size; large needs the \"Lock pages in memory\" right and a new sign-in"
                    },
                    "numa": {
                        "type": "string",
                        "enum": ["auto", "local", "remote"],
                        "default": "auto",
                        "description": "RAM placement: auto, the worker's NUMA node (local) or the next one (remote)"
                    }
                }
            }),
            default_params: json!({ "size_mib": DEFAULT_SIZE_MIB, "hops": DEFAULT_HOPS, "pages": "auto", "numa": "auto" }),
            ops_unit: "loads".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Latency::default())
    }

    fn preflight(&self, params: &Value, workers: u32) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let size_mib = param_u64(params, "size_mib", DEFAULT_SIZE_MIB, 1, MAX_SIZE_MIB)?;
        match budget_shortfall(size_mib << 20, workers, platform::total_physical_memory()) {
            Some(msg) => Err(WlError::new(ErrorKind::Resource, msg)),
            None => Ok(()),
        }
    }
}

/// Follow `hops` links from line `start`. An out-of-range index (a corrupted load) yields `None`.
#[inline(never)]
fn chase(words: &[u64], start: u64, hops: u64) -> Option<u64> {
    let words = black_box(words);
    let mut idx = start;
    for _ in 0..hops {
        idx = *words.get(usize::try_from(idx).ok()?.checked_mul(WORDS_PER_LINE)?)?;
    }
    black_box(Some(idx))
}

#[derive(Default)]
struct Latency {
    buf: Option<MemBuffer>,
    lines: u64,
    hops: u64,
    cursor: u64,
    pending_errors: u64,
    /// (start line, expected rank, got rank or None for out of range)
    first_bad: Option<(u64, u64, Option<u64>)>,
    extra_base: Vec<Metric>,
}

impl Workload for Latency {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let size_mib = param_u64(params, "size_mib", DEFAULT_SIZE_MIB, 1, MAX_SIZE_MIB)?;
        let hops = param_u64(params, "hops", DEFAULT_HOPS, 1, MAX_HOPS)?;
        let policy = page_policy(params)?;
        let place = placement(numa_mode(params)?)?;
        check_budget(size_mib << 20, ctx.worker_count, platform::total_physical_memory())?;
        // prepare runs on the pinned worker thread, so first-touch places the pages near this core.
        let mut buf = alloc_buffer((size_mib << 20) as usize, policy, place.mem_node)?;
        let lines = (buf.len_bytes() / 64) as u32;
        let mut ord: Vec<u32> = Vec::new();
        ord.try_reserve_exact(lines as usize)
            .map_err(|e| WlError::new(ErrorKind::Resource, format!("buffer allocation failed: {e}")))?;
        ord.extend(0..lines);
        let mut state = worker_state(ctx, 0x3E3B_0000_0000_0002);
        for i in (1..lines as usize).rev() {
            let j = (xorshift64star(&mut state) % (i as u64 + 1)) as usize;
            ord.swap(i, j);
        }
        let words = buf.as_mut_slice();
        for k in 0..lines as usize {
            let line = ord[k] as usize * WORDS_PER_LINE;
            words[line] = u64::from(ord[(k + 1) % lines as usize]);
            words[line + 1] = k as u64;
        }
        self.cursor = u64::from(ord[0]);
        drop(ord);
        // Pages are resident now; sample the residency once.
        let mut extra_base = vec![large_pages_metric(&buf)];
        extra_base.extend(numa_metrics(&buf, &place));
        self.extra_base = extra_base;
        self.buf = Some(buf);
        self.lines = u64::from(lines);
        self.hops = hops;
        self.pending_errors = 0;
        self.first_bad = None;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let buf = self.buf.as_ref().ok_or_else(|| WlError::new(ErrorKind::Resource, "buffer not prepared"))?;
        let words = buf.as_slice();
        let start = self.cursor;
        let r0 = words[start as usize * WORDS_PER_LINE + 1];
        let t = Instant::now();
        let end = chase(words, start, self.hops);
        let ns = t.elapsed().as_nanos() as f64;
        let expected = (r0 % self.lines + self.hops % self.lines) % self.lines;
        let valid_end = end.filter(|&e| e < self.lines);
        let got = valid_end.map(|e| words[e as usize * WORDS_PER_LINE + 1]);
        if r0 >= self.lines || got != Some(expected) {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some((start, expected, got));
            }
        }
        // On a mismatch this resyncs: every line is on the cycle, so any in-range end is a valid start.
        self.cursor = valid_end.unwrap_or(0);
        Ok(IterationResult {
            ops: self.hops,
            bytes: self.hops * 64,
            extra: std::iter::once(Metric { name: "latency".into(), unit: "ns".into(), value: ns / self.hops as f64 })
                .chain(self.extra_base.iter().cloned())
                .collect(),
        })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let out = if self.pending_errors == 0 {
            VerifyOutcome::Pass
        } else {
            let (s, r, x) = self.first_bad.unwrap_or((0, 0, None));
            let got = x.map_or_else(|| "out of range".to_string(), |v| v.to_string());
            VerifyOutcome::Fail {
                errors: self.pending_errors,
                detail: format!(
                    "chase mismatch in {} iteration(s): first from line {s} expected rank {r}, got {got}",
                    self.pending_errors
                ),
            }
        };
        self.pending_errors = 0;
        self.first_bad = None;
        out
    }

    fn teardown(&mut self) {
        self.buf = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn make(hops: u64) -> Latency {
        let mut w = Latency::default();
        w.prepare(&ctx(), &json!({ "size_mib": 1, "hops": hops, "pages": "normal" })).expect("prepare");
        w
    }

    const LINES: u64 = 16384;

    impl Latency {
        fn words(&mut self) -> &mut [u64] {
            self.buf.as_mut().unwrap().as_mut_slice()
        }
        /// Line at rank `r` of the cycle, found by walking from the line of rank 0.
        fn line_of_rank(&mut self, r: u64) -> u64 {
            let words = self.words();
            let mut idx = (0..LINES).find(|&l| words[l as usize * 8 + 1] == 0).unwrap();
            for _ in 0..r {
                idx = words[idx as usize * 8];
            }
            idx
        }
    }

    #[test]
    fn single_cycle_covers_every_line() {
        let mut w = make(10);
        let words = w.words();
        for start in [0u64, 1, 777, LINES - 1] {
            assert_eq!(chase(words, start, LINES), Some(start));
        }
        let mut seen = vec![false; LINES as usize];
        let mut idx = 0u64;
        for _ in 0..LINES {
            assert!(!seen[idx as usize]);
            seen[idx as usize] = true;
            idx = words[idx as usize * 8];
        }
        assert_eq!(idx, 0);
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn iterations_advance_and_pass() {
        let c = ctx();
        let mut w = make(1000);
        let mut last = w.cursor;
        for _ in 0..5 {
            let r = w.run_iteration(&c).expect("iter");
            assert_eq!(r.ops, 1000);
            assert_eq!(r.bytes, 64_000);
            assert_eq!(r.extra[0].name, "latency");
            assert_eq!(r.extra[1].name, "large_pages");
            assert_ne!(w.cursor, last);
            last = w.cursor;
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn hops_wrap_around_cycle() {
        let c = ctx();
        let mut w = make(LINES + 7);
        for _ in 0..3 {
            w.run_iteration(&c).expect("iter");
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn swapped_link_fails_then_recovers() {
        let c = ctx();
        let mut w = make(1000);
        let cur = w.cursor as usize;
        let r0 = w.words()[cur * 8 + 1];
        let victim = w.line_of_rank((r0 + 1) % LINES);
        let other = w.line_of_rank((r0 + 5) % LINES);
        w.words()[victim as usize * 8] = other;
        w.run_iteration(&c).expect("iter");
        assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors: 1, .. }));
        w.run_iteration(&c).expect("iter after corruption");
    }

    #[test]
    fn out_of_range_link_fails_and_resets_cursor() {
        let c = ctx();
        let mut w = make(1000);
        let cur = w.cursor as usize;
        let r0 = w.words()[cur * 8 + 1];
        let victim = w.line_of_rank((r0 + 1) % LINES);
        w.words()[victim as usize * 8] = u64::MAX;
        w.run_iteration(&c).expect("iter");
        assert_eq!(w.cursor, 0);
        assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors: 1, .. }));
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn numa_modes_and_extras() {
        let c = ctx();
        for mode in ["auto", "local"] {
            let mut w = Latency::default();
            w.prepare(&c, &json!({ "size_mib": 1, "hops": 100, "pages": "normal", "numa": mode })).expect(mode);
            let r = w.run_iteration(&c).expect("iter");
            assert_eq!(r.extra[0].name, "latency");
            assert_eq!(r.extra[1].name, "large_pages");
            if platform::numa_node_of(platform::current_processor()).is_some() {
                let pct = r.extra.iter().find(|m| m.name == "numa_local_pct").expect("numa_local_pct");
                assert!((0.0..=100.0).contains(&pct.value));
            }
        }
        let r = Latency::default().prepare(&c, &json!({ "size_mib": 1, "hops": 100, "pages": "normal", "numa": "remote" }));
        if platform::numa_node_count() < 2 {
            assert_eq!(r.expect_err("single node").kind, ErrorKind::Unsupported);
        } else {
            r.expect("remote");
        }
        let e = Latency::default().prepare(&c, &json!({ "numa": "far" })).expect_err("config");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    #[test]
    fn bad_params_rejected() {
        for p in [json!({ "pages": "x" }), json!({ "size_mib": 0 }), json!({ "hops": 0 }), json!(1)] {
            let e = Latency::default().prepare(&ctx(), &p).expect_err("config");
            assert_eq!(e.kind, ErrorKind::Config, "{p}");
        }
    }
}
