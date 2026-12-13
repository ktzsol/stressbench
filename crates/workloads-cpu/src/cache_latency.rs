//! `cpu.clock` method `chase`: dependent pointer chase over a single-cycle random permutation, one slot per
//! 64-byte line.
//!
//! The buffer is per worker, so an all-core run at the default 8 MiB x 32 workers exceeds L3. That is
//! intended; use the `chase_size_kib` param to choose the cache level.
use crate::common::{MethodResult, param_u64, worker_state, xorshift64star};
use serde_json::Value;
use std::hint::black_box;
use std::time::Instant;
use workload_api::{ErrorKind, Metric, WlError, WorkerCtx};

pub(crate) const DEFAULT_SIZE_KIB: u64 = 8192;
pub(crate) const DEFAULT_HOPS: u64 = 2_000_000;
pub(crate) const MAX_SIZE_KIB: u64 = 1_048_576;
pub(crate) const MAX_HOPS: u64 = 2_147_483_648;
/// u32 slots per 64-byte line.
const SLOTS_PER_LINE: usize = 16;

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

/// Per-worker state of the chase method.
#[derive(Default)]
pub(crate) struct ChaseState {
    next: Vec<u32>,
    hops: u64,
    /// `hops` is a whole number of laps of the single-cycle permutation. A full lap always ends on slot 0, so
    /// the golden after `hops` hops would be 0 for every permutation and verify nothing (an all-zero buffer
    /// would pass). In this mode the chase stops one hop short, its end (the predecessor of slot 0) is the
    /// golden, and the last hop is checked inline. The default params are not whole laps and take the plain path.
    whole_laps: bool,
    pub(crate) golden: u32,
    pending_errors: u64,
    first_bad: Option<u32>,
}

impl ChaseState {
    /// Reads `chase_size_kib` and `chase_hops`, builds the permutation and computes the golden value.
    pub(crate) fn prepare(ctx: &WorkerCtx, params: &Value) -> Result<Self, WlError> {
        let kib = param_u64(params, "chase_size_kib", DEFAULT_SIZE_KIB, 4, MAX_SIZE_KIB)?;
        let hops = param_u64(params, "chase_hops", DEFAULT_HOPS, 1, MAX_HOPS)?;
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
        let whole_laps = hops % lines as u64 == 0;
        let golden = chase(&next, if whole_laps { hops - 1 } else { hops });
        Ok(Self { next, hops, whole_laps, golden, pending_errors: 0, first_bad: None })
    }

    /// One chase, compared with the golden value; reports the per-load latency.
    pub(crate) fn run(&mut self) -> MethodResult {
        let n = if self.whole_laps { self.hops - 1 } else { self.hops };
        let t = Instant::now();
        let h = chase(&self.next, n);
        let last = if self.whole_laps {
            (h as usize).checked_mul(SLOTS_PER_LINE).and_then(|i| self.next.get(i)).copied()
        } else {
            Some(0)
        };
        let ns = t.elapsed().as_nanos() as f64;
        let ok = h == self.golden && last == Some(0);
        if !ok {
            self.pending_errors += 1;
            if self.first_bad.is_none() {
                self.first_bad = Some(if h != self.golden { h } else { last.unwrap_or(u32::MAX) });
            }
        }
        MethodResult {
            ops: self.hops,
            bytes: self.hops * 64,
            extra: vec![Metric { name: "latency".into(), unit: "ns".into(), value: ns / self.hops as f64 }],
            ok,
        }
    }

    /// Test hook: damage the input so the next pass mismatches the golden value.
    #[cfg(test)]
    pub(crate) fn corrupt(&mut self) {
        self.next.swap(0, 5 * SLOTS_PER_LINE);
    }

    /// The mismatches since the last call (count and detail text), or None; resets the counters.
    pub(crate) fn take_failure(&mut self) -> Option<(u64, String)> {
        if self.pending_errors == 0 {
            return None;
        }
        let out = (
            self.pending_errors,
            format!(
                "chase mismatch in {} iteration(s): expected {}, first bad {}",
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

    // 4 KiB = 64 lines; 500 hops is not a whole number of laps.
    fn small() -> Value {
        json!({ "chase_size_kib": 4, "chase_hops": 500 })
    }

    fn make(worker: u32) -> ChaseState {
        ChaseState::prepare(&ctx(worker), &small()).expect("prepare")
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
        let r = w.run();
        assert_eq!(r.ops, 500);
        assert_eq!(r.bytes, 500 * 64);
        assert_eq!(r.extra[0].name, "latency");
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
        let w = ChaseState::prepare(&ctx(0), &json!({ "chase_size_kib": 4, "chase_hops": 37 })).expect("prepare");
        assert_eq!(w.golden, 52);
    }

    // 4 KiB = 64 lines; 128 hops is exactly two laps.
    fn laps() -> Value {
        json!({ "chase_size_kib": 4, "chase_hops": 128 })
    }

    fn make_laps(worker: u32) -> ChaseState {
        ChaseState::prepare(&ctx(worker), &laps()).expect("prepare")
    }

    #[test]
    fn whole_laps_golden_depends_on_permutation() {
        let (a, b) = (make_laps(0).golden, make_laps(1).golden);
        assert_ne!(a, b);
        assert_ne!(a, 0);
        assert_ne!(b, 0);
    }

    #[test]
    fn whole_laps_iteration_passes() {
        let mut w = make_laps(0);
        let r = w.run();
        assert!(r.ok);
        assert_eq!(r.ops, 128);
        assert_eq!(r.bytes, 128 * 64);
        assert!(w.take_failure().is_none());
    }

    #[test]
    fn whole_laps_corruption_fails_verify() {
        let mut w = make_laps(0);
        w.corrupt();
        assert!(!w.run().ok);
        assert!(matches!(w.take_failure(), Some((1, _))));
    }

    #[test]
    fn whole_laps_zeroed_buffer_fails_verify() {
        let mut w = make_laps(0);
        w.next.fill(0);
        // The old whole-lap golden: every slot points to 0, so the chase ends on 0. This is the hole being closed.
        assert_eq!(chase(&w.next, 128), 0);
        assert!(!w.run().ok);
        assert!(matches!(w.take_failure(), Some((1, _))));
    }

    #[test]
    fn whole_laps_kat() {
        // Changing this value requires bumping the descriptor version.
        assert_eq!(make_laps(0).golden, 61);
    }

    #[test]
    fn default_params_are_not_whole_laps() {
        assert_ne!(DEFAULT_HOPS % (DEFAULT_SIZE_KIB * 1024 / 64), 0);
    }

    #[test]
    fn bad_params_rejected() {
        let e = ChaseState::prepare(&ctx(0), &json!({ "chase_hops": "x" })).err().expect("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = ChaseState::prepare(&ctx(0), &json!({ "chase_size_kib": 1 })).err().expect("range");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    /// Throwaway calibration: `SIZE_KIB=.. HOPS=.. cargo test -p workloads-cpu --release -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn calibrate() {
        let kib: u64 = std::env::var("SIZE_KIB").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_SIZE_KIB);
        let hops: u64 = std::env::var("HOPS").ok().and_then(|s| s.parse().ok()).unwrap_or(DEFAULT_HOPS);
        let mut w =
            ChaseState::prepare(&ctx(0), &json!({ "chase_size_kib": kib, "chase_hops": hops })).expect("prepare");
        let n = 10;
        let t = std::time::Instant::now();
        let mut lat = 0.0;
        for _ in 0..n {
            lat = w.run().extra[0].value;
        }
        println!(
            "chase size_kib={kib} hops={hops} ms/iter={:.2} latency_ns={lat:.2}",
            t.elapsed().as_secs_f64() * 1000.0 / f64::from(n)
        );
    }
}
