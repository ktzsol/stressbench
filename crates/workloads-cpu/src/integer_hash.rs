//! `cpu.clock` method `hash`: a serial xor, rotate and multiply chain over a buffer, checked against a golden value.
use crate::common::{MethodResult, param_u64, xorshift64star};
use serde_json::Value;
use std::hint::black_box;
use workload_api::{ErrorKind, WlError, WorkerCtx};

pub(crate) const DEFAULT_BUFFER_KIB: u64 = 256;
pub(crate) const DEFAULT_ROUNDS: u64 = 1500;
pub(crate) const MAX_BUFFER_KIB: u64 = 65536;
pub(crate) const MAX_ROUNDS: u64 = 65536;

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

/// Per-worker state of the hash method.
#[derive(Default)]
pub(crate) struct HashState {
    buf: Vec<u64>,
    rounds: u32,
    pub(crate) golden: u64,
    pending_errors: u64,
    first_bad: Option<u64>,
}

impl HashState {
    /// Reads `hash_buffer_kib` and `hash_rounds`, fills the buffer and computes the golden value.
    pub(crate) fn prepare(ctx: &WorkerCtx, params: &Value) -> Result<Self, WlError> {
        let kib = param_u64(params, "hash_buffer_kib", DEFAULT_BUFFER_KIB, 4, MAX_BUFFER_KIB)?;
        let rounds = param_u64(params, "hash_rounds", DEFAULT_ROUNDS, 1, MAX_ROUNDS)?;
        let words = (kib * 1024 / 8) as usize;
        let mut state = ctx.seed ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(u64::from(ctx.worker_index) + 1);
        if state == 0 {
            state = 0xD1B5_4A32_D192_ED03;
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(words)
            .map_err(|e| WlError::new(ErrorKind::Resource, format!("buffer allocation failed: {e}")))?;
        buf.extend((0..words).map(|_| xorshift64star(&mut state)));
        let rounds = rounds as u32;
        let golden = kernel(&buf, rounds);
        Ok(Self { buf, rounds, golden, pending_errors: 0, first_bad: None })
    }

    /// One pass of the kernel, compared with the golden value.
    pub(crate) fn run(&mut self) -> MethodResult {
        let h = kernel(&self.buf, self.rounds);
        let ok = h == self.golden;
        if !ok {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(h);
            }
        }
        let words = self.buf.len() as u64;
        let rounds = u64::from(self.rounds);
        MethodResult { ops: words * rounds, bytes: words * 8 * rounds, extra: Vec::new(), ok }
    }

    /// Test hook: damage the input so the next pass mismatches the golden value.
    #[cfg(test)]
    pub(crate) fn corrupt(&mut self) {
        self.buf[0] ^= 1;
    }

    /// The mismatches since the last call (count and detail text), or None; resets the counters.
    pub(crate) fn take_failure(&mut self) -> Option<(u64, String)> {
        if self.pending_errors == 0 {
            return None;
        }
        let out = (
            self.pending_errors,
            format!(
                "hash mismatch in {} iteration(s): expected {:#018x}, first bad {:#018x}",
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
        json!({ "hash_buffer_kib": 4, "hash_rounds": 2 })
    }

    fn make(worker: u32) -> HashState {
        HashState::prepare(&ctx(worker), &small()).expect("prepare")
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
        assert_eq!(r.ops, 512 * 2);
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
        let golden = make(0).golden;
        assert_eq!(golden, 2_530_903_130_938_288_961);
    }

    #[test]
    fn bad_params_rejected() {
        let e = HashState::prepare(&ctx(0), &json!({ "hash_rounds": "x" })).err().expect("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = HashState::prepare(&ctx(0), &json!({ "hash_rounds": 0 })).err().expect("range");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let rounds = std::env::var("ROUNDS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_ROUNDS);
        let mut w = HashState::prepare(&ctx(0), &json!({ "hash_rounds": rounds })).expect("prepare");
        let n = 10;
        let t = std::time::Instant::now();
        for _ in 0..n {
            w.run();
        }
        println!("rounds={rounds} ms/iter={:.2}", t.elapsed().as_secs_f64() * 1000.0 / f64::from(n));
    }
}
