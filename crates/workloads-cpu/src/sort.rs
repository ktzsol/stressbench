//! `cpu.clock` method `sort`: branchy integer sort of a per-worker array, verified by folding the sorted output.
use crate::common::{FOLD_INIT, MethodResult, fold, param_u64, worker_state, xorshift64star};
use serde_json::Value;
use std::hint::black_box;
use workload_api::{ErrorKind, WlError, WorkerCtx};

pub(crate) const DEFAULT_ELEMENTS: u64 = 65536;
pub(crate) const DEFAULT_ROUNDS: u64 = 110;
pub(crate) const MAX_ELEMENTS: u64 = 67_108_864;
pub(crate) const MAX_ROUNDS: u64 = 65536;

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

/// Per-worker state of the sort method.
#[derive(Default)]
pub(crate) struct SortState {
    src: Vec<u32>,
    work: Vec<u32>,
    rounds: u32,
    pub(crate) golden: u64,
    pending_errors: u64,
    first_bad: Option<u64>,
}

impl SortState {
    /// Reads `sort_elements` and `sort_rounds`, fills the array and computes the golden value.
    pub(crate) fn prepare(ctx: &WorkerCtx, params: &Value) -> Result<Self, WlError> {
        let elements = param_u64(params, "sort_elements", DEFAULT_ELEMENTS, 16, MAX_ELEMENTS)? as usize;
        let rounds = param_u64(params, "sort_rounds", DEFAULT_ROUNDS, 1, MAX_ROUNDS)?;
        let mut state = worker_state(ctx, 0x5027_0000_0000_0003);
        let mut src = alloc_u32(elements)?;
        src.extend((0..elements).map(|_| xorshift64star(&mut state) as u32));
        let mut work = alloc_u32(elements)?;
        work.resize(elements, 0);
        let rounds = rounds as u32;
        let golden = kernel(&src, &mut work, rounds);
        Ok(Self { src, work, rounds, golden, pending_errors: 0, first_bad: None })
    }

    /// One pass of the kernel, compared with the golden value.
    pub(crate) fn run(&mut self) -> MethodResult {
        let h = kernel(&self.src, &mut self.work, self.rounds);
        let ok = h == self.golden;
        if !ok {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(h);
            }
        }
        let n = self.src.len() as u64;
        let rounds = u64::from(self.rounds);
        MethodResult { ops: rounds * n, bytes: rounds * n * 4, extra: Vec::new(), ok }
    }

    /// Test hook: damage the input so the next pass mismatches the golden value.
    #[cfg(test)]
    pub(crate) fn corrupt(&mut self) {
        self.src[0] ^= 1;
    }

    /// The mismatches since the last call (count and detail text), or None; resets the counters.
    pub(crate) fn take_failure(&mut self) -> Option<(u64, String)> {
        if self.pending_errors == 0 {
            return None;
        }
        let out = (
            self.pending_errors,
            format!(
                "sort mismatch in {} iteration(s): expected {:#018x}, first bad {:#018x}",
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
    use workload_api::CancelToken;

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn small() -> Value {
        json!({ "sort_elements": 256, "sort_rounds": 2 })
    }

    fn make(worker: u32) -> SortState {
        SortState::prepare(&ctx(worker), &small()).expect("prepare")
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
        assert_eq!(r.ops, 256 * 2);
        assert_eq!(r.bytes, 256 * 2 * 4);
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
        assert_eq!(make(0).golden, 11_251_459_588_401_405_271);
    }

    #[test]
    fn bad_params_rejected() {
        let e = SortState::prepare(&ctx(0), &json!({ "sort_rounds": "x" })).err().expect("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = SortState::prepare(&ctx(0), &json!({ "sort_elements": 8 })).err().expect("range");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `ROUNDS=.. cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let rounds: u64 = std::env::var("ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_ROUNDS);
        let mut w = SortState::prepare(&ctx(0), &json!({ "sort_rounds": rounds })).expect("prepare");
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            w.run();
        }
        println!("sort rounds={rounds} ms/iter={:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(n));
    }
}
