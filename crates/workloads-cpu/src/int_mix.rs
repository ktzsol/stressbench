//! `cpu.int-mix`: eight independent integer lanes mixing multiply, rotate, popcount and a 64-bit divide.
use crate::common::{FOLD_INIT, fold, param_u64, worker_state, xorshift64star};
use serde_json::{Value, json};
use std::hint::black_box;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const LANES: usize = 8;
const DEFAULT_STEPS: u64 = 3_700_000;
const MAX_STEPS: u64 = 1_073_741_824;

/// Factory for the int-mix workload.
pub struct IntMixFactory;

impl WorkloadFactory for IntMixFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "cpu.int-mix".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "Integer mix".into(),
            description: "Integer math and division on every core. Checks stability beyond simple math.".into(),
            stresses: vec!["CPU cores".to_string(), "integer math and division".to_string(), "high heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["steps"],
                "properties": {
                    "steps": { "type": "integer", "minimum": 1, "maximum": MAX_STEPS, "default": DEFAULT_STEPS }
                }
            }),
            default_params: json!({ "steps": DEFAULT_STEPS }),
            ops_unit: "lane-steps".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(IntMix::default())
    }
}

#[inline(never)]
fn kernel(seed: &[u64; LANES], steps: u32) -> u64 {
    let mut l = *black_box(seed);
    for _ in 0..steps {
        for i in 0..LANES {
            let x = l[i];
            let d = (l[(i + 1) % LANES] >> 40) | 1;
            let y = x.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ x.rotate_left(23);
            l[i] = y.wrapping_add(x / d) ^ u64::from(y.count_ones()) ^ (y >> 31);
        }
    }
    let mut acc = FOLD_INIT;
    for v in l {
        acc = fold(acc, v);
    }
    black_box(acc)
}

#[derive(Default)]
struct IntMix {
    seed: [u64; LANES],
    steps: u32,
    golden: u64,
    pending_errors: u64,
    first_bad: Option<u64>,
}

impl Workload for IntMix {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let steps = param_u64(params, "steps", DEFAULT_STEPS, 1, MAX_STEPS)?;
        let mut state = worker_state(ctx, 0x1A7E_0000_0000_0002);
        let mut seed = [0u64; LANES];
        for s in &mut seed {
            *s = xorshift64star(&mut state);
        }
        self.steps = steps as u32;
        self.golden = kernel(&seed, self.steps);
        self.seed = seed;
        self.pending_errors = 0;
        self.first_bad = None;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let h = kernel(&self.seed, self.steps);
        if h != self.golden {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(h);
            }
        }
        Ok(IterationResult { ops: u64::from(self.steps) * LANES as u64, bytes: 0, extra: Vec::new() })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let out = if self.pending_errors == 0 {
            VerifyOutcome::Pass
        } else {
            VerifyOutcome::Fail {
                errors: self.pending_errors,
                detail: format!(
                    "lane state mismatch in {} iteration(s): expected {:#018x}, first bad {:#018x}",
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
        self.seed = [0; LANES];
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
        json!({ "steps": 200 })
    }

    fn make(worker: u32) -> IntMix {
        let mut w = IntMix::default();
        w.prepare(&ctx(worker), &small()).expect("prepare");
        w
    }

    impl IntMix {
        fn corrupt(&mut self) {
            self.seed[0] ^= 1;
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
        assert_eq!(r.ops, 200 * 8);
        assert_eq!(r.bytes, 0);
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
        assert_eq!(make(0).golden, 1_829_692_660_870_984_330);
    }

    #[test]
    fn bad_params_rejected() {
        let mut w = IntMix::default();
        let e = w.prepare(&ctx(0), &json!({ "steps": "x" })).expect_err("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!({ "steps": 0 })).expect_err("range");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!(5)).expect_err("shape");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `STEPS=.. cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let mut w = IntMix::default();
        let steps = std::env::var("STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_STEPS);
        w.prepare(&ctx(0), &json!({ "steps": steps })).expect("prepare");
        let c = ctx(0);
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            w.run_iteration(&c).expect("iter");
        }
        println!("int-mix steps={steps} ms/iter={:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(n));
    }
}
