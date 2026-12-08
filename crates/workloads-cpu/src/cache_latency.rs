//! `cpu.cache-latency`: dependent pointer chase over a single-cycle random permutation, one slot per 64-byte line.
//!
//! The buffer is per worker, so an all-core run at the default 8 MiB x 32 workers exceeds L3. That is
//! intended; use the `size_kib` param to choose the cache level.
use crate::common::{param_u64, worker_state, xorshift64star};
use serde_json::{Value, json};
use std::hint::black_box;
use std::time::Instant;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const DEFAULT_SIZE_KIB: u64 = 8192;
const DEFAULT_HOPS: u64 = 2_000_000;
const MAX_SIZE_KIB: u64 = 1_048_576;
const MAX_HOPS: u64 = 2_147_483_648;
/// u32 slots per 64-byte line.
const SLOTS_PER_LINE: usize = 16;

/// Factory for the cache-latency workload.
pub struct CacheLatencyFactory;

impl WorkloadFactory for CacheLatencyFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "cpu.cache-latency".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "Cache/memory load latency".into(),
            description: "Times how fast the CPU reads from its caches and RAM. A light load that can expose unstable undervolts.".into(),
            stresses: vec!["L3 cache".to_string(), "RAM latency".to_string(), "high clocks".to_string(), "moderate heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["size_kib", "hops"],
                "properties": {
                    "size_kib": { "type": "integer", "minimum": 4, "maximum": MAX_SIZE_KIB, "default": DEFAULT_SIZE_KIB },
                    "hops": { "type": "integer", "minimum": 1, "maximum": MAX_HOPS, "default": DEFAULT_HOPS }
                }
            }),
            default_params: json!({ "size_kib": DEFAULT_SIZE_KIB, "hops": DEFAULT_HOPS }),
            ops_unit: "loads".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(CacheLatency::default())
    }
}

/// Follow `hops` links from slot 0. An out-of-range index (a corrupted load) yields `u32::MAX`.
#[inline(never)]
fn chase(next: &[u32], hops: u64) -> u32 {
    let next = black_box(next);
    let mut idx = 0u32;
    for _ in 0..hops {
        match next.get(idx as usize * SLOTS_PER_LINE) {
            Some(&n) => idx = n,
            None => return u32::MAX,
        }
    }
    black_box(idx)
}

fn alloc<T>(len: usize) -> Result<Vec<T>, WlError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| WlError::new(ErrorKind::Resource, format!("buffer allocation failed: {e}")))?;
    Ok(v)
}

#[derive(Default)]
struct CacheLatency {
    next: Vec<u32>,
    hops: u64,
    golden: u32,
    pending_errors: u64,
    first_bad: Option<u32>,
}

impl Workload for CacheLatency {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let kib = param_u64(params, "size_kib", DEFAULT_SIZE_KIB, 4, MAX_SIZE_KIB)?;
        let hops = param_u64(params, "hops", DEFAULT_HOPS, 1, MAX_HOPS)?;
        let lines = (kib * 1024 / 64) as usize;
        let mut state = worker_state(ctx, 0xCAC4_0000_0000_0004);
        // Sattolo's algorithm: a uniformly random single-cycle permutation.
        let mut p: Vec<u32> = alloc(lines)?;
        p.extend(0..lines as u32);
        for i in (1..lines).rev() {
            let j = (xorshift64star(&mut state) % i as u64) as usize;
            p.swap(i, j);
        }
        let mut next: Vec<u32> = alloc(lines * SLOTS_PER_LINE)?;
        next.resize(lines * SLOTS_PER_LINE, 0);
        for (i, &t) in p.iter().enumerate() {
            next[i * SLOTS_PER_LINE] = t;
        }
        drop(p);
        self.hops = hops;
        self.golden = chase(&next, hops);
        self.next = next;
        self.pending_errors = 0;
        self.first_bad = None;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let t = Instant::now();
        let h = chase(&self.next, self.hops);
        let ns = t.elapsed().as_nanos() as f64;
        if h != self.golden {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(h);
            }
        }
        Ok(IterationResult {
            ops: self.hops,
            bytes: self.hops * 64,
            extra: vec![Metric { name: "latency".into(), unit: "ns".into(), value: ns / self.hops as f64 }],
        })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let out = if self.pending_errors == 0 {
            VerifyOutcome::Pass
        } else {
            VerifyOutcome::Fail {
                errors: self.pending_errors,
                detail: format!(
                    "chase mismatch in {} iteration(s): expected {}, first bad {}",
                    self.pending_errors,
                    self.golden,
                    self.first_bad.unwrap_or(0)
                ),
            }
        };
        self.pending_errors = 0;
        self.first_bad = None;
        out
    }

    fn teardown(&mut self) {
        self.next = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    // 4 KiB = 64 lines; 500 hops is not a whole number of laps.
    fn small() -> Value {
        json!({ "size_kib": 4, "hops": 500 })
    }

    fn make(worker: u32) -> CacheLatency {
        let mut w = CacheLatency::default();
        w.prepare(&ctx(worker), &small()).expect("prepare");
        w
    }

    impl CacheLatency {
        /// Swap the targets of two slots (still a valid permutation).
        fn corrupt(&mut self) {
            self.next.swap(0, 5 * SLOTS_PER_LINE);
        }
    }

    #[test]
    fn same_seed_same_golden() {
        assert_eq!(make(0).golden, make(0).golden);
    }

    #[test]
    fn different_worker_different_golden() {
        // A single-cycle permutation visited a whole number of laps ends at slot 0 for every
        // seed, so compare the permutations themselves.
        assert_ne!(make(0).next, make(1).next);
    }

    #[test]
    fn iteration_then_verify_passes() {
        let mut w = make(0);
        let c = ctx(0);
        let r = w.run_iteration(&c).expect("iter");
        assert_eq!(r.ops, 500);
        assert_eq!(r.bytes, 500 * 64);
        assert_eq!(r.extra[0].name, "latency");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn corruption_fails_verify() {
        let mut w = make(0);
        let c = ctx(0);
        w.corrupt();
        w.run_iteration(&c).expect("iter");
        assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors: 1, .. }));
    }

    #[test]
    fn errors_are_sticky_until_verify() {
        let mut w = make(0);
        let c = ctx(0);
        w.run_iteration(&c).expect("iter 1");
        w.corrupt();
        w.run_iteration(&c).expect("iter 2");
        w.corrupt(); // restore
        w.run_iteration(&c).expect("iter 3");
        w.run_iteration(&c).expect("iter 4");
        assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors: 1, .. }));
        w.run_iteration(&c).expect("iter 5");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn kat_v1_golden() {
        // Changing this value requires bumping the descriptor version.
        let mut w = CacheLatency::default();
        w.prepare(&ctx(0), &json!({ "size_kib": 4, "hops": 37 })).expect("prepare");
        assert_eq!(w.golden, 52);
    }

    #[test]
    fn bad_params_rejected() {
        let mut w = CacheLatency::default();
        let e = w.prepare(&ctx(0), &json!({ "hops": "x" })).expect_err("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!({ "size_kib": 1 })).expect_err("range");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!(5)).expect_err("shape");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `SIZE_KIB=.. HOPS=.. cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let mut w = CacheLatency::default();
        let kib: u64 = std::env::var("SIZE_KIB").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_SIZE_KIB);
        let hops: u64 = std::env::var("HOPS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_HOPS);
        w.prepare(&ctx(0), &json!({ "size_kib": kib, "hops": hops })).expect("prepare");
        let c = ctx(0);
        let n = 10;
        let t = std::time::Instant::now();
        let mut lat = 0.0;
        for _ in 0..n {
            lat = w.run_iteration(&c).expect("iter").extra[0].value;
        }
        println!(
            "cache-latency size_kib={kib} hops={hops} ms/iter={:.2} latency_ns={lat:.2}",
            t.elapsed().as_secs_f64() * 1000.0 / f64::from(n)
        );
    }
}
