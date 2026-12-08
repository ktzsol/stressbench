//! `cpu.sort`: branchy integer sort of a per-worker array, verified by folding the sorted output.
use crate::common::{FOLD_INIT, fold, param_u64, worker_state, xorshift64star};
use serde_json::{Value, json};
use std::hint::black_box;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const DEFAULT_ELEMENTS: u64 = 65536;
const DEFAULT_ROUNDS: u64 = 110;
const MAX_ELEMENTS: u64 = 67_108_864;
const MAX_ROUNDS: u64 = 65536;

/// Factory for the sort workload.
pub struct SortFactory;

impl WorkloadFactory for SortFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "cpu.sort".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "Integer sort".into(),
            description: "Sorts large lists of numbers over and over, like everyday apps do, checked for errors.".into(),
            stresses: vec!["CPU cores".to_string(), "branch prediction".to_string(), "L2 cache".to_string(), "high heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["elements", "rounds"],
                "properties": {
                    "elements": { "type": "integer", "minimum": 16, "maximum": MAX_ELEMENTS, "default": DEFAULT_ELEMENTS },
                    "rounds": { "type": "integer", "minimum": 1, "maximum": MAX_ROUNDS, "default": DEFAULT_ROUNDS }
                }
            }),
            default_params: json!({ "elements": DEFAULT_ELEMENTS, "rounds": DEFAULT_ROUNDS }),
            ops_unit: "elements".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Sort::default())
    }
}

#[inline(never)]
fn kernel(src: &[u32], work: &mut [u32], rounds: u32) -> u64 {
    let src = black_box(src);
    let mut acc = FOLD_INIT;
    for _ in 0..rounds {
        work.copy_from_slice(src);
        work.sort_unstable();
        for (i, &v) in black_box(&*work).iter().enumerate() {
            acc = fold(acc, u64::from(v) | ((i as u64) << 32));
        }
    }
    black_box(acc)
}

fn alloc_u32(len: usize) -> Result<Vec<u32>, WlError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| WlError::new(ErrorKind::Resource, format!("buffer allocation failed: {e}")))?;
    Ok(v)
}

#[derive(Default)]
struct Sort {
    src: Vec<u32>,
    work: Vec<u32>,
    rounds: u32,
    golden: u64,
    pending_errors: u64,
    first_bad: Option<u64>,
}

impl Workload for Sort {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let elements = param_u64(params, "elements", DEFAULT_ELEMENTS, 16, MAX_ELEMENTS)? as usize;
        let rounds = param_u64(params, "rounds", DEFAULT_ROUNDS, 1, MAX_ROUNDS)?;
        let mut state = worker_state(ctx, 0x5027_0000_0000_0003);
        let mut src = alloc_u32(elements)?;
        src.extend((0..elements).map(|_| xorshift64star(&mut state) as u32));
        let mut work = alloc_u32(elements)?;
        work.resize(elements, 0);
        self.rounds = rounds as u32;
        self.golden = kernel(&src, &mut work, self.rounds);
        self.src = src;
        self.work = work;
        self.pending_errors = 0;
        self.first_bad = None;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let h = kernel(&self.src, &mut self.work, self.rounds);
        if h != self.golden {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(h);
            }
        }
        let n = self.src.len() as u64;
        let rounds = u64::from(self.rounds);
        Ok(IterationResult { ops: rounds * n, bytes: rounds * n * 4, extra: Vec::new() })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let out = if self.pending_errors == 0 {
            VerifyOutcome::Pass
        } else {
            VerifyOutcome::Fail {
                errors: self.pending_errors,
                detail: format!(
                    "sort mismatch in {} iteration(s): expected {:#018x}, first bad {:#018x}",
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
        self.src = Vec::new();
        self.work = Vec::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn small() -> Value {
        json!({ "elements": 256, "rounds": 2 })
    }

    fn make(worker: u32) -> Sort {
        let mut w = Sort::default();
        w.prepare(&ctx(worker), &small()).expect("prepare");
        w
    }

    impl Sort {
        fn corrupt(&mut self) {
            self.src[0] ^= 1;
        }
    }

    #[test]
    fn same_seed_same_golden() {
        assert_eq!(make(0).golden, make(0).golden);
    }

    #[test]
    fn different_worker_different_golden() {
        assert_ne!(make(0).golden, make(1).golden);
    }

    #[test]
    fn iteration_then_verify_passes() {
        let mut w = make(0);
        let c = ctx(0);
        let r = w.run_iteration(&c).expect("iter");
        assert_eq!(r.ops, 256 * 2);
        assert_eq!(r.bytes, 256 * 2 * 4);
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
        assert_eq!(make(0).golden, 11_251_459_588_401_405_271);
    }

    #[test]
    fn bad_params_rejected() {
        let mut w = Sort::default();
        let e = w.prepare(&ctx(0), &json!({ "rounds": "x" })).expect_err("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!({ "elements": 8 })).expect_err("range");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!(5)).expect_err("shape");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `ROUNDS=.. cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let mut w = Sort::default();
        let rounds: u64 = std::env::var("ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_ROUNDS);
        w.prepare(&ctx(0), &json!({ "rounds": rounds })).expect("prepare");
        let c = ctx(0);
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            w.run_iteration(&c).expect("iter");
        }
        println!("sort rounds={rounds} ms/iter={:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(n));
    }
}
