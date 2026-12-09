//! `cpu.clock`: light, self-verifying integer loads that hold the cores at their top boost clock, selected by the
//! `method` param (hash, mix, sort, chase) or run in turn (cycle).
use crate::cache_latency::{self, ChaseState};
use crate::common::{MethodResult, param_str, param_u64};
use crate::int_mix::{self, MixState};
use crate::integer_hash::{self, HashState};
use crate::sort::{self, SortState};
use serde_json::{Value, json};
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const METHODS: [&str; 5] = ["hash", "mix", "sort", "chase", "cycle"];
const DEFAULT_METHOD: &str = "cycle";

/// The scalar methods cycle mode runs, in order, one per [`CYCLE_SLOT`] on every worker at once.
const ORDER: [Method; 4] = [Method::Hash, Method::Mix, Method::Sort, Method::Chase];

/// Length of one cycle-mode slot: every worker runs `ORDER[slot % 4]` in it. Lockstep matters because the weights
/// hold only when every thread runs the same method: methods scale very differently with SMT siblings and shared
/// L3/memory (hash x1.85 from SMT, mix and chase x1.0 on a 9950X3D), so workers drifting through methods (the old
/// one-per-iteration order) ran every method faster than its weight assumed and read ~30% high.
const CYCLE_SLOT: Duration = Duration::from_secs(1);

/// Cycle-mode op weights, indexed like [`ORDER`]: reference ops/s of `hash` divided by that method's ops/s on the
/// reference system with every thread running the method (mix and sort: the row ratios 3.318e10 / 8.803e9 and
/// / 2.640e9; chase: hash 32.6 G words/s over chase 910 M loads/s measured back to back on 2026-12-09, within 2%
/// of the row ratio 3.318e10 / 9.080e8), so one "hash-word" is the work the reference system does in the time it
/// hashes one word. Changing these changes cycle results: bump the descriptor version.
const CYCLE_WEIGHT: [f64; 4] = [1.0, 3.769, 12.568, 35.82];

/// The method of the cycle slot `since_epoch` falls in.
fn cycle_method(since_epoch: Duration) -> Method {
    ORDER[((since_epoch.as_nanos() / CYCLE_SLOT.as_nanos()) % ORDER.len() as u128) as usize]
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Method {
    Hash,
    Mix,
    Sort,
    Chase,
}

impl Method {
    fn parse(s: &str) -> Option<Method> {
        match s {
            "hash" => Some(Method::Hash),
            "mix" => Some(Method::Mix),
            "sort" => Some(Method::Sort),
            "chase" => Some(Method::Chase),
            _ => None,
        }
    }

    fn weight(self) -> f64 {
        CYCLE_WEIGHT[ORDER.iter().position(|m| *m == self).unwrap_or(0)]
    }
}

/// Factory for the clock workload.
pub struct ClockFactory;

impl WorkloadFactory for ClockFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "cpu.clock".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "CPU Clock".into(),
            description: "Finds out whether each core stays stable at its top boost clock under light integer loads, \
                          where per-core undervolts usually fail first. Errors mean that core's undervolt or Curve \
                          Optimizer step is too aggressive: loosen it. A low score means boost is held back by the \
                          power plan, temperature or power limits. Per-core top boost needs core-cycle pinning (the \
                          GUI selects it for CPU Clock). Methods: hash (serial xor, rotate and multiply chain), mix \
                          (multiply, popcount and 64-bit divide lanes), sort (branchy sort), chase (dependent pointer \
                          chase through L2/L3) and cycle (all four in turn, every worker on the same method, \
                          switching each second). Every result is checked against a golden value."
                .into(),
            stresses: vec![
                "CPU cores".to_string(),
                "high clocks".to_string(),
                "integer math and division".to_string(),
                "branch prediction".to_string(),
                "L2/L3 cache".to_string(),
                "high heat".to_string(),
            ],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": [
                    "method", "hash_buffer_kib", "hash_rounds", "mix_steps", "sort_elements", "sort_rounds",
                    "chase_size_kib", "chase_hops"
                ],
                "x-variant": {
                    "param": "method",
                    "units": {
                        "hash": "words", "mix": "lane-steps", "sort": "elements", "chase": "loads", "cycle": "hash-words"
                    }
                },
                "properties": {
                    "method": {
                        "type": "string", "enum": METHODS, "default": DEFAULT_METHOD,
                        "description": "Load: hash, mix, sort, chase, or cycle (all four in turn)"
                    },
                    "hash_buffer_kib": {
                        "type": "integer", "minimum": 4, "maximum": integer_hash::MAX_BUFFER_KIB,
                        "default": integer_hash::DEFAULT_BUFFER_KIB,
                        "description": "hash: buffer per worker in KiB"
                    },
                    "hash_rounds": {
                        "type": "integer", "minimum": 1, "maximum": integer_hash::MAX_ROUNDS,
                        "default": integer_hash::DEFAULT_ROUNDS,
                        "description": "hash: passes over the buffer per iteration"
                    },
                    "mix_steps": {
                        "type": "integer", "minimum": 1, "maximum": int_mix::MAX_STEPS,
                        "default": int_mix::DEFAULT_STEPS,
                        "description": "mix: steps of the eight lanes per iteration"
                    },
                    "sort_elements": {
                        "type": "integer", "minimum": 16, "maximum": sort::MAX_ELEMENTS,
                        "default": sort::DEFAULT_ELEMENTS,
                        "description": "sort: array length (32-bit values)"
                    },
                    "sort_rounds": {
                        "type": "integer", "minimum": 1, "maximum": sort::MAX_ROUNDS, "default": sort::DEFAULT_ROUNDS,
                        "description": "sort: sorts per iteration"
                    },
                    "chase_size_kib": {
                        "type": "integer", "minimum": 4, "maximum": cache_latency::MAX_SIZE_KIB,
                        "default": cache_latency::DEFAULT_SIZE_KIB,
                        "description": "chase: buffer per worker in KiB (picks the cache level)"
                    },
                    "chase_hops": {
                        "type": "integer", "minimum": 1, "maximum": cache_latency::MAX_HOPS,
                        "default": cache_latency::DEFAULT_HOPS,
                        "description": "chase: dependent loads per iteration"
                    }
                }
            }),
            default_params: json!({
                "method": DEFAULT_METHOD,
                "hash_buffer_kib": integer_hash::DEFAULT_BUFFER_KIB,
                "hash_rounds": integer_hash::DEFAULT_ROUNDS,
                "mix_steps": int_mix::DEFAULT_STEPS,
                "sort_elements": sort::DEFAULT_ELEMENTS,
                "sort_rounds": sort::DEFAULT_ROUNDS,
                "chase_size_kib": cache_latency::DEFAULT_SIZE_KIB,
                "chase_hops": cache_latency::DEFAULT_HOPS
            }),
            ops_unit: "hash-words".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Clock::default())
    }
}

#[derive(Default)]
struct Clock {
    /// The one method this run uses; None = cycle (all four).
    single: Option<Method>,
    /// Start of this worker's cycle slots, anchored at the first cycle-mode `run_iteration`. The engine starts every
    /// worker of a repeat through one gate, so all workers' slots line up and each repeat starts at hash.
    epoch: Option<Instant>,
    hash: Option<HashState>,
    mix: Option<MixState>,
    sort: Option<SortState>,
    chase: Option<ChaseState>,
}

fn not_prepared() -> WlError {
    WlError::new(ErrorKind::Internal, "cpu.clock: run_iteration before a successful prepare")
}

impl Clock {
    fn run_method(&mut self, m: Method) -> Result<MethodResult, WlError> {
        Ok(match m {
            Method::Hash => self.hash.as_mut().ok_or_else(not_prepared)?.run(),
            Method::Mix => self.mix.as_mut().ok_or_else(not_prepared)?.run(),
            Method::Sort => self.sort.as_mut().ok_or_else(not_prepared)?.run(),
            Method::Chase => self.chase.as_mut().ok_or_else(not_prepared)?.run(),
        })
    }

    /// One iteration of `m` in cycle mode, with ops weighted into hash-words.
    fn run_cycle(&mut self, m: Method) -> Result<IterationResult, WlError> {
        let r = self.run_method(m)?;
        // Cycle mode: ops in hash-words, bytes as counted, no latency metric (it would cover a quarter of the
        // iterations).
        let ops = (r.ops as f64 * m.weight()).round() as u64;
        Ok(IterationResult { ops, bytes: r.bytes, extra: Vec::new() })
    }
}

impl Workload for Clock {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let method = param_str(params, "method", DEFAULT_METHOD, &METHODS)?;
        // Every numeric param is validated whichever method runs, so a bad value never hides behind the method.
        param_u64(params, "hash_buffer_kib", integer_hash::DEFAULT_BUFFER_KIB, 4, integer_hash::MAX_BUFFER_KIB)?;
        param_u64(params, "hash_rounds", integer_hash::DEFAULT_ROUNDS, 1, integer_hash::MAX_ROUNDS)?;
        param_u64(params, "mix_steps", int_mix::DEFAULT_STEPS, 1, int_mix::MAX_STEPS)?;
        param_u64(params, "sort_elements", sort::DEFAULT_ELEMENTS, 16, sort::MAX_ELEMENTS)?;
        param_u64(params, "sort_rounds", sort::DEFAULT_ROUNDS, 1, sort::MAX_ROUNDS)?;
        param_u64(params, "chase_size_kib", cache_latency::DEFAULT_SIZE_KIB, 4, cache_latency::MAX_SIZE_KIB)?;
        param_u64(params, "chase_hops", cache_latency::DEFAULT_HOPS, 1, cache_latency::MAX_HOPS)?;
        let single = Method::parse(method);
        let wants = |m: Method| single.is_none_or(|s| s == m);
        self.teardown();
        let hash = if wants(Method::Hash) { Some(HashState::prepare(ctx, params)?) } else { None };
        let mix = if wants(Method::Mix) { Some(MixState::prepare(ctx, params)?) } else { None };
        let sort = if wants(Method::Sort) { Some(SortState::prepare(ctx, params)?) } else { None };
        let chase = if wants(Method::Chase) { Some(ChaseState::prepare(ctx, params)?) } else { None };
        self.single = single;
        self.epoch = None; // prepare runs before the engine's start gate, so it must not anchor the slots
        self.hash = hash;
        self.mix = mix;
        self.sort = sort;
        self.chase = chase;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        match self.single {
            Some(m) => {
                let r = self.run_method(m)?;
                Ok(IterationResult { ops: r.ops, bytes: r.bytes, extra: r.extra })
            }
            None => {
                // An iteration that starts in a slot runs that slot's method to its end (no splitting, no waiting).
                let epoch = *self.epoch.get_or_insert_with(Instant::now);
                let m = cycle_method(epoch.elapsed());
                self.run_cycle(m)
            }
        }
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let failures = [
            self.hash.as_mut().and_then(HashState::take_failure),
            self.mix.as_mut().and_then(MixState::take_failure),
            self.sort.as_mut().and_then(SortState::take_failure),
            self.chase.as_mut().and_then(ChaseState::take_failure),
        ];
        let mut errors = 0;
        let mut details = Vec::new();
        for (n, detail) in failures.into_iter().flatten() {
            errors += n;
            details.push(detail);
        }
        if errors == 0 { VerifyOutcome::Pass } else { VerifyOutcome::Fail { errors, detail: details.join("; ") } }
    }

    fn teardown(&mut self) {
        self.hash = None;
        self.mix = None;
        self.sort = None;
        self.chase = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    /// Small params for every method, so tests are fast.
    fn small(method: &str) -> Value {
        json!({
            "method": method,
            "hash_buffer_kib": 4, "hash_rounds": 2,
            "mix_steps": 200,
            "sort_elements": 256, "sort_rounds": 2,
            "chase_size_kib": 4, "chase_hops": 37
        })
    }

    fn make(method: &str) -> Clock {
        let mut w = Clock::default();
        w.prepare(&ctx(0), &small(method)).expect("prepare");
        w
    }

    fn weighted(ops: u64, m: Method) -> u64 {
        (ops as f64 * m.weight()).round() as u64
    }

    #[test]
    fn each_method_reproduces_its_kat_golden() {
        // The goldens of the pre-merge workloads; changing one requires bumping the descriptor version.
        assert_eq!(make("hash").hash.expect("hash").golden, 2_530_903_130_938_288_961);
        assert_eq!(make("mix").mix.expect("mix").golden, 1_829_692_660_870_984_330);
        assert_eq!(make("sort").sort.expect("sort").golden, 11_251_459_588_401_405_271);
        assert_eq!(make("chase").chase.expect("chase").golden, 52);
        // cycle prepares all four with the same goldens
        let c = make("cycle");
        assert_eq!(c.hash.expect("hash").golden, 2_530_903_130_938_288_961);
        assert_eq!(c.mix.expect("mix").golden, 1_829_692_660_870_984_330);
        assert_eq!(c.sort.expect("sort").golden, 11_251_459_588_401_405_271);
        assert_eq!(c.chase.expect("chase").golden, 52);
    }

    #[test]
    fn single_method_prepares_only_that_method() {
        let w = make("sort");
        assert!(w.hash.is_none() && w.mix.is_none() && w.sort.is_some() && w.chase.is_none());
    }

    #[test]
    fn cycle_method_follows_the_slots() {
        let ms = Duration::from_millis;
        assert_eq!(cycle_method(ms(0)), Method::Hash);
        assert_eq!(cycle_method(ms(999)), Method::Hash);
        assert_eq!(cycle_method(ms(1000)), Method::Mix);
        assert_eq!(cycle_method(ms(2500)), Method::Sort);
        assert_eq!(cycle_method(ms(3999)), Method::Chase);
        assert_eq!(cycle_method(ms(4000)), Method::Hash);
        assert_eq!(cycle_method(Duration::from_secs(4 * 1000 + 1)), Method::Mix);
    }

    #[test]
    fn cycle_weights_each_method() {
        let c = ctx(0);
        let mut cycle = make("cycle");
        let mut single: Vec<IterationResult> = Vec::new();
        for m in ["hash", "mix", "sort", "chase"] {
            single.push(make(m).run_iteration(&c).expect("single"));
        }
        for k in 0..4 {
            let r = cycle.run_cycle(ORDER[k]).expect("iter");
            assert_eq!(r.ops, weighted(single[k].ops, ORDER[k]), "method {k}");
            assert_eq!(r.bytes, single[k].bytes, "method {k}");
            assert!(r.extra.is_empty(), "method {k}");
        }
        assert_eq!(cycle.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        // hash is unweighted, the others are scaled
        assert_eq!(single[0].ops, 512 * 2);
        assert_eq!(weighted(single[1].ops, Method::Mix), (200.0 * 8.0 * 3.769_f64).round() as u64);
        assert_eq!(weighted(single[3].ops, Method::Chase), (37.0 * 35.82_f64).round() as u64);
    }

    #[test]
    fn cycle_run_iteration_starts_at_hash_and_follows_the_slot() {
        let c = ctx(0);
        let mut single: Vec<IterationResult> = Vec::new();
        for m in ["hash", "mix", "sort", "chase"] {
            single.push(make(m).run_iteration(&c).expect("single"));
        }
        let mut cycle = make("cycle");
        assert!(cycle.epoch.is_none(), "prepare must not anchor the slots");
        let r = cycle.run_iteration(&c).expect("first");
        assert!(cycle.epoch.is_some());
        assert_eq!(r.ops, weighted(single[0].ops, Method::Hash), "first slot is hash");
        // The slot can change while the iteration starts, so accept the method read just before or just after.
        let epoch = cycle.epoch.expect("epoch");
        let before = cycle_method(epoch.elapsed());
        let r = cycle.run_iteration(&c).expect("second");
        let after = cycle_method(epoch.elapsed());
        let ok = |m: Method| {
            let k = ORDER.iter().position(|o| *o == m).expect("in order");
            r.ops == weighted(single[k].ops, m)
        };
        assert!(ok(before) || ok(after), "ops {} match neither {before:?} nor {after:?}", r.ops);
        // Re-preparing starts a new repeat: the epoch is cleared.
        cycle.prepare(&c, &small("cycle")).expect("prepare");
        assert!(cycle.epoch.is_none());
    }

    #[test]
    fn single_method_ops_are_unweighted() {
        let c = ctx(0);
        let r = make("mix").run_iteration(&c).expect("iter");
        assert_eq!(r.ops, 200 * 8);
        let r = make("sort").run_iteration(&c).expect("iter");
        assert_eq!(r.ops, 256 * 2);
        assert_eq!(r.bytes, 256 * 2 * 4);
        let r = make("chase").run_iteration(&c).expect("iter");
        assert_eq!(r.ops, 37);
        assert_eq!(r.extra[0].name, "latency");
    }

    #[test]
    fn unknown_method_is_a_config_error() {
        let mut w = Clock::default();
        let e = w.prepare(&ctx(0), &json!({ "method": "fft" })).expect_err("method");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!({ "method": 3 })).expect_err("type");
        assert_eq!(e.kind, ErrorKind::Config);
        let e = w.prepare(&ctx(0), &json!(5)).expect_err("shape");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    #[test]
    fn every_numeric_param_is_validated_whatever_the_method() {
        let keys = [
            "hash_buffer_kib", "hash_rounds", "mix_steps", "sort_elements", "sort_rounds", "chase_size_kib", "chase_hops",
        ];
        for key in keys {
            let mut p = small("hash");
            p[key] = json!(0);
            let e = Clock::default().prepare(&ctx(0), &p).expect_err(key);
            assert_eq!(e.kind, ErrorKind::Config, "{key}");
        }
    }

    #[test]
    fn corruption_is_reported_per_method_and_resets() {
        let c = ctx(0);
        let mut w = make("cycle");
        w.mix.as_mut().expect("mix").corrupt();
        w.sort.as_mut().expect("sort").corrupt();
        for m in ORDER {
            w.run_cycle(m).expect("iter");
        }
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 2);
                assert!(detail.contains("lane state mismatch") && detail.contains("sort mismatch"), "{detail}");
                assert!(detail.contains("; "), "{detail}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn single_method_failure_detail_is_the_method_text() {
        let c = ctx(0);
        let mut w = make("hash");
        w.hash.as_mut().expect("hash").corrupt();
        w.run_iteration(&c).expect("iter");
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors: 1, detail } => {
                assert!(detail.starts_with("hash mismatch in 1 iteration(s)"), "{detail}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn descriptor_declares_the_method_variants() {
        let d = ClockFactory.descriptor();
        let sel = d.variant_selector().expect("valid").expect("selector");
        assert_eq!(sel.param, "method");
        assert_eq!(sel.default, "cycle");
        assert_eq!(d.ops_unit_for(&json!({})), "hash-words");
        assert_eq!(d.ops_unit_for(&json!({ "method": "chase" })), "loads");
        assert_eq!(d.ops_unit_for(&json!({ "method": "hash" })), "words");
    }
}
