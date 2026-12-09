//! `cpu.clock` method `mix`: eight independent integer lanes mixing multiply, rotate, popcount and a 64-bit divide.
use crate::common::{FOLD_INIT, MethodResult, fold, param_u64, worker_state, xorshift64star};
use serde_json::Value;
use std::hint::black_box;
use workload_api::{WlError, WorkerCtx};

const LANES: usize = 8;
pub(crate) const DEFAULT_STEPS: u64 = 3_700_000;
pub(crate) const MAX_STEPS: u64 = 1_073_741_824;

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

/// Per-worker state of the mix method.
#[derive(Default)]
pub(crate) struct MixState {
    seed: [u64; LANES],
    steps: u32,
    pub(crate) golden: u64,
    pending_errors: u64,
    first_bad: Option<u64>,
}

impl MixState {
    /// Reads `mix_steps`, seeds the lanes and computes the golden value.
    pub(crate) fn prepare(ctx: &WorkerCtx, params: &Value) -> Result<Self, WlError> {
        let steps = param_u64(params, "mix_steps", DEFAULT_STEPS, 1, MAX_STEPS)?;
        let mut state = worker_state(ctx, 0x1A7E_0000_0000_0002);
        let mut seed = [0u64; LANES];
        for s in &mut seed {
            *s = xorshift64star(&mut state);
        }
        let steps = steps as u32;
        let golden = kernel(&seed, steps);
        Ok(Self { seed, steps, golden, pending_errors: 0, first_bad: None })
    }

    /// One pass of the kernel, compared with the golden value.
    pub(crate) fn run(&mut self) -> MethodResult {
        let h = kernel(&self.seed, self.steps);
        let ok = h == self.golden;
        if !ok {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(h);
            }
        }
        MethodResult { ops: u64::from(self.steps) * LANES as u64, bytes: 0, extra: Vec::new(), ok }
    }

    /// Test hook: damage the input so the next pass mismatches the golden value.
    #[cfg(test)]
    pub(crate) fn corrupt(&mut self) {
        self.seed[0] ^= 1;
    }

    /// The mismatches since the last call (count and detail text), or None; resets the counters.
    pub(crate) fn take_failure(&mut self) -> Option<(u64, String)> {
        if self.pending_errors == 0 {
            return None;
        }
        let out = (
            self.pending_errors,
            format!(
                "lane state mismatch in {} iteration(s): expected {:#018x}, first bad {:#018x}",
                self.pending_errors,
                self.golden,
                self.first_bad.unwrap_or(0)
            ),
        );
        self.pending_errors = 0;
        self.first_bad = None;
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use workload_api::{CancelToken, ErrorKind};

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn small() -> Value {
        json!({ "mix_steps": 200 })
    }

    fn make(worker: u32) -> MixState {
        MixState::prepare(&ctx(worker), &small()).expect("prepare")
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
        let r = w.run();
        assert_eq!(r.ops, 200 * 8);
        assert_eq!(r.bytes, 0);
        assert!(r.ok);
        assert!(w.take_failure().is_none());
    }

    #[test]
    fn corruption_fails_verify() {
        let mut w = make(0);
        w.corrupt();
        assert!(!w.run().ok);
        assert!(matches!(w.take_failure(), Some((1, _))));
    }

    #[test]
    fn errors_are_sticky_until_verify() {
        let mut w = make(0);
        w.run();
        w.corrupt();
        w.run();
        w.corrupt(); // restore
        w.run();
        w.run();
        assert!(matches!(w.take_failure(), Some((1, _))));
        w.run();
        assert!(w.take_failure().is_none());
    }

    #[test]
    fn kat_v1_golden() {
        // Changing this value requires bumping the descriptor version.
        assert_eq!(make(0).golden, 1_829_692_660_870_984_330);
    }

    #[test]
    fn bad_params_rejected() {
        let e = MixState::prepare(&ctx(0), &json!({ "mix_steps": "x" })).err().expect("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = MixState::prepare(&ctx(0), &json!({ "mix_steps": 0 })).err().expect("range");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `STEPS=.. cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let steps = std::env::var("STEPS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_STEPS);
        let mut w = MixState::prepare(&ctx(0), &json!({ "mix_steps": steps })).expect("prepare");
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            w.run();
        }
        println!("mix steps={steps} ms/iter={:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(n));
    }
}
