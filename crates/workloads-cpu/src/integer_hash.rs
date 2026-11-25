//! `cpu.integer-hash`: deterministic, self-verifying integer hash over a buffer.
use serde_json::{Value, json};
use std::hint::black_box;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const DEFAULT_BUFFER_KIB: u64 = 256;
const DEFAULT_ROUNDS: u64 = 1500;
const MAX_BUFFER_KIB: u64 = 65536;
const MAX_ROUNDS: u64 = 65536;

/// Factory for the integer-hash workload.
pub struct IntegerHashFactory;

impl WorkloadFactory for IntegerHashFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "cpu.integer-hash".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "Integer hash".into(),
            description: "Serial integer multiply/xor hash over a per-worker buffer; the result is compared with a golden value to detect faults.".into(),
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "properties": {
                    "buffer_kib": { "type": "integer", "minimum": 4, "maximum": MAX_BUFFER_KIB, "default": DEFAULT_BUFFER_KIB },
                    "rounds": { "type": "integer", "minimum": 1, "maximum": MAX_ROUNDS, "default": DEFAULT_ROUNDS }
                }
            }),
            default_params: json!({ "buffer_kib": DEFAULT_BUFFER_KIB, "rounds": DEFAULT_ROUNDS }),
            ops_unit: "words".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(IntegerHash::default())
    }
}

fn xorshift64star(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

#[inline(never)]
fn kernel(buf: &[u64], rounds: u32) -> u64 {
    let buf = black_box(buf);
    let mut acc: u64 = 0xCBF2_9CE4_8422_2325;
    for r in 0..rounds {
        let rot = r % 64;
        for &w in buf {
            acc = (acc ^ w.rotate_left(rot)).wrapping_mul(0x100_0000_01B3) ^ (acc >> 29);
        }
    }
    black_box(acc)
}

fn param_u64(params: &Value, key: &str, default: u64, min: u64, max: u64) -> Result<u64, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be a non-negative integer")))?;
            if n < min || n > max {
                return Err(WlError::new(ErrorKind::Config, format!("{key} must be in {min}..={max}")));
            }
            Ok(n)
        }
    }
}

#[derive(Default)]
struct IntegerHash {
    buf: Vec<u64>,
    rounds: u32,
    golden: u64,
    pending_errors: u64,
    first_bad: Option<u64>,
}

impl Workload for IntegerHash {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let kib = param_u64(params, "buffer_kib", DEFAULT_BUFFER_KIB, 4, MAX_BUFFER_KIB)?;
        let rounds = param_u64(params, "rounds", DEFAULT_ROUNDS, 1, MAX_ROUNDS)?;
        let words = (kib * 1024 / 8) as usize;
        let mut state = ctx.seed ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(u64::from(ctx.worker_index) + 1);
        if state == 0 {
            state = 0xD1B5_4A32_D192_ED03;
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(words)
            .map_err(|e| WlError::new(ErrorKind::Resource, format!("buffer allocation failed: {e}")))?;
        buf.extend((0..words).map(|_| xorshift64star(&mut state)));
        self.rounds = rounds as u32;
        self.golden = kernel(&buf, self.rounds);
        self.buf = buf;
        self.pending_errors = 0;
        self.first_bad = None;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let h = kernel(&self.buf, self.rounds);
        if h != self.golden {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(h);
            }
        }
        let words = self.buf.len() as u64;
        let rounds = u64::from(self.rounds);
        Ok(IterationResult { ops: words * rounds, bytes: words * 8 * rounds, extra: Vec::new() })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let out = if self.pending_errors == 0 {
            VerifyOutcome::Pass
        } else {
            VerifyOutcome::Fail {
                errors: self.pending_errors,
                detail: format!(
                    "hash mismatch in {} iteration(s): expected {:#018x}, first bad {:#018x}",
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
        self.buf = Vec::new();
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
        json!({ "buffer_kib": 4, "rounds": 2 })
    }

    fn make(worker: u32) -> IntegerHash {
        let mut w = IntegerHash::default();
        w.prepare(&ctx(worker), &small()).expect("prepare");
        w
    }

    impl IntegerHash {
        fn corrupt(&mut self) {
            self.buf[0] ^= 1;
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
        assert_eq!(r.ops, 512 * 2);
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
        let golden = make(0).golden;
        assert_eq!(golden, 2_530_903_130_938_288_961);
    }

    #[test]
    fn bad_params_rejected() {
        let mut w = IntegerHash::default();
        let e = w.prepare(&ctx(0), &json!({ "rounds": "x" })).expect_err("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!({ "rounds": 0 })).expect_err("range");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let mut w = IntegerHash::default();
        let rounds = std::env::var("ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_ROUNDS);
        w.prepare(&ctx(0), &json!({ "rounds": rounds })).expect("prepare");
        let c = ctx(0);
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            w.run_iteration(&c).expect("iter");
        }
        println!("rounds={rounds} ms/iter={:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(n));
    }
}
