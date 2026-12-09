//! `mem.stability`: clean-room DRAM pattern tester (moving inversions, random data, own-address), checked inline.
use crate::common::{
    alloc_buffer, check_budget, large_pages_metric, numa_metrics, numa_mode, page_policy, param_str, param_u64,
    per_worker_mib, placement, worker_state, xorshift64star,
};
use crate::nt;
use platform::MemBuffer;
use serde_json::{Value, json};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const MAX_SIZE_MIB: u64 = 16384;
const DEFAULT_MEMORY_PCT: u64 = 50;
const MAX_MEMORY_PCT: u64 = 75;
/// Most words swept by one iteration: 512 MiB.
const CHUNK_WORDS: usize = (512 << 20) / 8;

/// Factory for the memory pattern tester.
pub(crate) struct PatternFactory;

impl WorkloadFactory for PatternFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "mem.stability".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Memory,
            name: "Memory Stability".into(),
            description: "Finds out whether RAM returns bit errors after tuning. Any error means the memory is \
                          unstable: loosen the timings or raise the voltage, then retest one DIMM per slot to find a \
                          bad module. Tests: moving inversions (71 patterns), random data and each word's own \
                          address, written with non-temporal stores and every word checked; cycle runs them in turn. \
                          Not a benchmark (no score)."
                .into(),
            stresses: vec!["RAM stability".to_string(), "memory controller".to_string(), "Infinity Fabric / uncore".to_string(), "moderate heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["test", "memory_pct", "size_mib", "pages", "numa"],
                "properties": {
                    "test": { "type": "string", "enum": ["cycle", "moving_inversions", "random", "address"], "default": "cycle",
                        "enumDescriptions": [
                            "Default. Moving inversions, random and address in turn; the general check.",
                            "Fixed patterns, then inverted. Finds stuck or interfering bits; 71 rounds for all.",
                            "Fresh random data each round. Best for rare errors from overclocks or tight timings.",
                            "Each word holds its own offset. Finds data landing in the wrong place."
                        ] },
                    "memory_pct": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_MEMORY_PCT,
                        "default": DEFAULT_MEMORY_PCT,
                        "description": "Share of RAM to test, all workers together; ignored if size_mib > 0"
                    },
                    "size_mib": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": MAX_SIZE_MIB,
                        "default": 0,
                        "description": "Buffer per worker in MiB; 0 = use memory_pct"
                    },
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
            default_params: json!({ "test": "cycle", "memory_pct": DEFAULT_MEMORY_PCT, "size_mib": 0, "pages": "auto", "numa": "auto" }),
            ops_unit: "MiB".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Pattern::default())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Test {
    #[default]
    MovingInversions,
    Random,
    Address,
}

impl Test {
    fn code(self) -> f64 {
        match self {
            Test::MovingInversions => 0.0,
            Test::Random => 1.0,
            Test::Address => 2.0,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Test::MovingInversions => "moving_inversions",
            Test::Random => "random",
            Test::Address => "address",
        }
    }

    fn phases(self) -> u32 {
        match self {
            Test::MovingInversions => 4,
            Test::Random | Test::Address => 3,
        }
    }

    fn after(self) -> Test {
        match self {
            Test::MovingInversions => Test::Random,
            Test::Random => Test::Address,
            Test::Address => Test::MovingInversions,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Fill,
    CheckStore,
    Check,
}

/// One sweep: what to do, in which direction, and whether the expected / stored values are the inverted pattern.
#[derive(Clone, Copy, Debug)]
struct Step {
    kind: Kind,
    desc: bool,
    inv_expect: bool,
    inv_next: bool,
}

fn step_of(test: Test, phase: u32) -> Step {
    let s = |kind, desc, inv_expect, inv_next| Step { kind, desc, inv_expect, inv_next };
    match (test, phase) {
        (Test::MovingInversions, 0) | (Test::Random, 0) | (Test::Address, 0) => s(Kind::Fill, false, false, false),
        (Test::MovingInversions, 1) | (Test::Random, 1) => s(Kind::CheckStore, false, false, true),
        (Test::MovingInversions, 2) => s(Kind::CheckStore, true, true, false),
        (Test::MovingInversions, _) => s(Kind::Check, false, false, false),
        (Test::Random, _) => s(Kind::Check, true, true, false),
        (Test::Address, 1) => s(Kind::CheckStore, true, false, true),
        (Test::Address, _) => s(Kind::Check, false, true, false),
    }
}

/// Moving-inversion pattern `k`: seven fixed patterns, then a walking one (the inversion phases cover the complements).
fn mi_pattern(k: u64) -> u64 {
    const BASE: [u64; 7] = [
        0x0,
        0x5555_5555_5555_5555,
        0x3333_3333_3333_3333,
        0x0F0F_0F0F_0F0F_0F0F,
        0x00FF_00FF_00FF_00FF,
        0x0000_FFFF_0000_FFFF,
        0x0000_0000_FFFF_FFFF,
    ];
    let j = k % 71;
    if j < 7 { BASE[j as usize] } else { 1u64 << (j - 7) }
}

/// SplitMix64 finalizer.
fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Read-only checking sweep over `words`, ascending or descending; indices are relative to `words`.
fn check(words: &[u64], descending: bool, expect: impl Fn(usize) -> u64, mut on_err: impl FnMut(usize, u64, u64)) {
    let mut visit = |i: usize, got: u64| {
        let e = expect(i);
        if got != e {
            on_err(i, e, got);
        }
    };
    if descending {
        for (i, &w) in words.iter().enumerate().rev() {
            visit(i, w);
        }
    } else {
        for (i, &w) in words.iter().enumerate() {
            visit(i, w);
        }
    }
}

/// Run one step over the chunk `sub`, whose first word has absolute index `base`; `val` maps absolute index to value.
fn exec(sub: &mut [u64], base: usize, step: Step, val: impl Fn(usize) -> u64, rec: &mut impl FnMut(usize, u64, u64)) {
    let mask = |inv: bool| if inv { u64::MAX } else { 0 };
    let (me, mn) = (mask(step.inv_expect), mask(step.inv_next));
    match step.kind {
        Kind::Fill => nt::fill_nt(sub, |j| val(base + j)),
        Kind::CheckStore => nt::check_store_nt(
            sub,
            step.desc,
            |j| val(base + j) ^ me,
            |j| val(base + j) ^ mn,
            |j, e, g| rec(base + j, e, g),
        ),
        Kind::Check => check(sub, step.desc, |j| val(base + j) ^ me, |j, e, g| rec(base + j, e, g)),
    }
}

#[derive(Default)]
struct Pattern {
    buf: Option<MemBuffer>,
    size_mib: u64,
    /// `None` = cycle through all tests.
    fixed: Option<Test>,
    /// Most words swept per iteration.
    chunk_words: usize,
    test: Test,
    phase: u32,
    /// Words of the current phase already swept.
    done_words: usize,
    mi_round: u64,
    rnd_round: u64,
    addr_round: u64,
    rng: u64,
    /// MI pattern, Random seed or Address mask of the test in progress.
    cur_pattern: u64,
    errors: u64,
    flipped_bits: u64,
    bit_mask: u64,
    /// (test, phase, byte offset, expected, got)
    first: Option<(Test, u32, u64, u64, u64)>,
    extra_base: Vec<Metric>,
}

impl Pattern {
    fn begin_test(&mut self) {
        self.cur_pattern = match self.test {
            Test::MovingInversions => mi_pattern(self.mi_round),
            Test::Random => xorshift64star(&mut self.rng),
            Test::Address => {
                if self.addr_round.is_multiple_of(2) {
                    0
                } else {
                    u64::MAX
                }
            }
        };
    }

    /// Advance past a finished phase, and past a finished test.
    fn advance_phase(&mut self) {
        self.done_words = 0;
        self.phase += 1;
        if self.phase < self.test.phases() {
            return;
        }
        match self.test {
            Test::MovingInversions => self.mi_round += 1,
            Test::Random => self.rnd_round += 1,
            Test::Address => self.addr_round += 1,
        }
        self.test = self.fixed.unwrap_or_else(|| self.test.after());
        self.phase = 0;
        self.begin_test();
    }
}

impl Workload for Pattern {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let fixed = match param_str(params, "test", "cycle", &["cycle", "moving_inversions", "random", "address"])? {
            "moving_inversions" => Some(Test::MovingInversions),
            "random" => Some(Test::Random),
            "address" => Some(Test::Address),
            _ => None,
        };
        let memory_pct = param_u64(params, "memory_pct", DEFAULT_MEMORY_PCT, 1, MAX_MEMORY_PCT)?;
        let mut size_mib = param_u64(params, "size_mib", 0, 0, MAX_SIZE_MIB)?;
        let policy = page_policy(params)?;
        let numa = numa_mode(params)?;
        if size_mib == 0 {
            size_mib = per_worker_mib(platform::total_physical_memory(), memory_pct, ctx.worker_count)?;
        }
        check_budget(size_mib << 20, ctx.worker_count, platform::total_physical_memory())?;
        let place = placement(numa)?;
        // prepare runs on the pinned worker thread, so first-touch places the pages near this core.
        let mut buf = alloc_buffer((size_mib << 20) as usize, policy, place.mem_node)?;
        // Pre-fault outside the timed region: normal pages are demand-zero.
        buf.as_mut_slice().fill(0);
        let mut extra_base = vec![
            large_pages_metric(&buf),
            Metric { name: "buffer_mib".into(), unit: "MiB".into(), value: size_mib as f64 },
        ];
        extra_base.extend(numa_metrics(&buf, &place));
        self.extra_base = extra_base;
        self.buf = Some(buf);
        self.size_mib = size_mib;
        self.fixed = fixed;
        self.chunk_words = CHUNK_WORDS;
        self.rng = worker_state(ctx, 0x3E3B_0000_0000_0003);
        self.test = fixed.unwrap_or(Test::MovingInversions);
        self.phase = 0;
        self.done_words = 0;
        self.mi_round = 0;
        self.rnd_round = 0;
        self.addr_round = 0;
        self.errors = 0;
        self.flipped_bits = 0;
        self.bit_mask = 0;
        self.first = None;
        self.begin_test();
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let buf = self.buf.as_mut().ok_or_else(|| WlError::new(ErrorKind::Resource, "buffer not prepared"))?;
        let words = buf.as_mut_slice();
        let n = words.len();
        let c = self.chunk_words.min(n - self.done_words);
        let step = step_of(self.test, self.phase);
        let base = if step.desc { n - self.done_words - c } else { self.done_words };
        let (test, phase, p) = (self.test, self.phase, self.cur_pattern);
        let (mut errors, mut flipped, mut mask, mut first) = (0u64, 0u64, 0u64, None);
        let mut rec = |i: usize, expected: u64, got: u64| {
            errors += 1;
            let x = expected ^ got;
            flipped += u64::from(x.count_ones());
            mask |= x;
            first.get_or_insert((test, phase, (i * 8) as u64, expected, got));
        };
        let sub = &mut words[base..base + c];
        match test {
            Test::MovingInversions if step.kind == Kind::Fill => nt::fill_nt_splat(sub, p),
            Test::MovingInversions => exec(sub, base, step, |_| p, &mut rec),
            Test::Random => exec(sub, base, step, |i| mix(p.wrapping_add(i as u64)), &mut rec),
            Test::Address => exec(sub, base, step, |i| (i as u64 * 8) ^ p, &mut rec),
        }
        self.errors += errors;
        self.flipped_bits += flipped;
        self.bit_mask |= mask;
        if self.first.is_none() {
            self.first = first;
        }
        let factor: u64 = if step.kind == Kind::CheckStore { 2 } else { 1 };
        let bytes = (c as u64 * 8) * factor;
        self.done_words += c;
        if self.done_words >= n {
            self.advance_phase();
        }
        let mut extra = vec![Metric { name: "pattern_test".into(), unit: "id".into(), value: test.code() }];
        extra.extend(self.extra_base.iter().cloned());
        Ok(IterationResult { ops: bytes >> 20, bytes, extra })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        // Inline checking already covered every word, so the level does not matter and the buffer is not rescanned.
        let out = match self.first {
            Some((test, phase, off, e, g)) if self.errors > 0 => VerifyOutcome::Fail {
                errors: self.errors,
                detail: format!(
                    "{} word error(s), {} flipped bit(s), bit mask {:#018x}; first in {} phase {} at buffer offset {:#x}: expected {:#018x}, got {:#018x}",
                    self.errors,
                    self.flipped_bits,
                    self.bit_mask,
                    test.name(),
                    phase,
                    off,
                    e,
                    g
                ),
            },
            _ => VerifyOutcome::Pass,
        };
        self.errors = 0;
        self.flipped_bits = 0;
        self.bit_mask = 0;
        self.first = None;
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

    #[test]
    fn test_option_hints_match_the_enum() {
        let schema = PatternFactory.descriptor().params_schema;
        let test = &schema["properties"]["test"];
        let opts = test["enum"].as_array().unwrap();
        let hints = test["enumDescriptions"].as_array().unwrap();
        assert_eq!(hints.len(), opts.len());
        assert!(hints.iter().all(|h| h.as_str().is_some_and(|s| !s.is_empty())));
    }

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn small(test: &str) -> Value {
        json!({ "size_mib": 1, "pages": "normal", "test": test })
    }

    fn make(test: &str) -> Pattern {
        let mut w = Pattern::default();
        w.prepare(&ctx(), &small(test)).expect("prepare");
        w
    }

    fn words(w: &mut Pattern) -> &mut [u64] {
        w.buf.as_mut().unwrap().as_mut_slice()
    }

    fn metric(r: &IterationResult, name: &str) -> f64 {
        r.extra.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("metric {name}")).value
    }

    fn fail_parts(o: VerifyOutcome) -> (u64, String) {
        match o {
            VerifyOutcome::Fail { errors, detail } => (errors, detail),
            VerifyOutcome::Pass => panic!("expected Fail"),
        }
    }

    /// Run iterations (verifying each) until the machine sits at the start of (test, phase).
    fn run_until(w: &mut Pattern, test: Test, phase: u32) {
        let c = ctx();
        for _ in 0..100_000 {
            if w.test == test && w.phase == phase && w.done_words == 0 {
                return;
            }
            w.run_iteration(&c).expect("iter");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        }
        panic!("state not reached");
    }

    /// Run iterations (no verify) until the current phase is over.
    fn finish_phase(w: &mut Pattern) {
        let c = ctx();
        let (t, p) = (w.test, w.phase);
        while w.test == t && w.phase == p {
            w.run_iteration(&c).expect("iter");
        }
    }

    #[test]
    fn mi_pattern_table() {
        let base = [
            0x0,
            0x5555_5555_5555_5555,
            0x3333_3333_3333_3333,
            0x0F0F_0F0F_0F0F_0F0F,
            0x00FF_00FF_00FF_00FF,
            0x0000_FFFF_0000_FFFF,
            0x0000_0000_FFFF_FFFF,
        ];
        for (k, &b) in base.iter().enumerate() {
            assert_eq!(mi_pattern(k as u64), b);
        }
        assert_eq!(mi_pattern(7), 1);
        assert_eq!(mi_pattern(70), 1 << 63);
        assert_eq!(mi_pattern(71), 0);
    }

    #[test]
    fn mix_is_deterministic_and_spreads() {
        assert_eq!(mix(5), mix(5));
        for i in 0..1000u64 {
            assert_ne!(mix(i), mix(i + 1));
        }
    }

    #[test]
    fn cycle_sequence() {
        let c = ctx();
        let mut w = make("cycle");
        let mut tests = Vec::new();
        let mut ops = Vec::new();
        for _ in 0..10 {
            let r = w.run_iteration(&c).expect("iter");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            tests.push(metric(&r, "pattern_test") as u32);
            ops.push(r.ops);
            assert_eq!(r.bytes >> 20, r.ops);
            assert_eq!(metric(&r, "large_pages"), 0.0);
            assert_eq!(metric(&r, "buffer_mib"), 1.0);
        }
        assert_eq!(tests, [0, 0, 0, 0, 1, 1, 1, 2, 2, 2]);
        assert_eq!(ops, [1, 2, 2, 1, 1, 2, 1, 1, 2, 1]);
        assert_eq!((w.test, w.phase, w.mi_round), (Test::MovingInversions, 0, 1));
        assert_eq!(w.cur_pattern, mi_pattern(1));
        let r = w.run_iteration(&c).expect("iter");
        assert_eq!(metric(&r, "pattern_test"), 0.0);
        assert_eq!(w.verify(&c, VerifyLevel::Quick), VerifyOutcome::Pass);
    }

    #[test]
    fn chunked_cycle_passes() {
        let c = ctx();
        let mut w = make("cycle");
        w.chunk_words = 1000;
        let mut seq = Vec::new();
        for _ in 0..(10 * 132) {
            let r = w.run_iteration(&c).expect("iter");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            seq.push(metric(&r, "pattern_test") as u32);
        }
        let want: Vec<u32> = [(0, 4), (1, 3), (2, 3)].iter().flat_map(|&(t, n)| std::iter::repeat_n(t, n * 132)).collect();
        assert_eq!(seq, want);
        assert_eq!((w.test, w.phase, w.done_words), (Test::MovingInversions, 0, 0));
    }

    #[test]
    fn chunk_boundary_errors() {
        let c = ctx();
        let mut w = make("cycle");
        w.chunk_words = 1000;
        run_until(&mut w, Test::MovingInversions, 1);
        for i in [999usize, 1000, 130072] {
            words(&mut w)[i] ^= 1 << 7;
        }
        finish_phase(&mut w);
        let (errors, detail) = fail_parts(w.verify(&c, VerifyLevel::Full));
        assert_eq!(errors, 3);
        assert!(detail.contains("offset 0x1f38"), "{detail}");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);

        run_until(&mut w, Test::Address, 1);
        for i in [131071usize, 130071, 5] {
            words(&mut w)[i] ^= 1 << 9;
        }
        finish_phase(&mut w);
        let (errors, detail) = fail_parts(w.verify(&c, VerifyLevel::Full));
        assert_eq!(errors, 3);
        assert!(detail.contains("offset 0xffff8"), "{detail}");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn fixed_tests_repeat() {
        let c = ctx();
        for (name, code) in [("random", 1.0), ("address", 2.0), ("moving_inversions", 0.0)] {
            let mut w = make(name);
            for _ in 0..6 {
                let r = w.run_iteration(&c).expect("iter");
                assert_eq!(metric(&r, "pattern_test"), code, "{name}");
                assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{name}");
            }
        }
    }

    #[test]
    fn fault_injection_per_test() {
        let c = ctx();
        for name in ["moving_inversions", "random", "address"] {
            let mut w = make(name);
            w.run_iteration(&c).expect("phase 0");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
            words(&mut w)[1000] ^= 1 << 5;
            w.run_iteration(&c).expect("phase 1");
            let (errors, detail) = fail_parts(w.verify(&c, VerifyLevel::Full));
            assert_eq!(errors, 1, "{name}");
            assert!(detail.contains("offset 0x1f40"), "{name}: {detail}");
            assert!(detail.contains("bit mask 0x0000000000000020"), "{name}: {detail}");
            assert!(detail.contains(name), "{name}: {detail}");
            assert!(detail.contains("1 flipped bit(s)"), "{name}: {detail}");
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{name}");
        }
    }

    #[test]
    fn mi_check_only_phase_reports() {
        let c = ctx();
        let mut w = make("moving_inversions");
        for _ in 0..3 {
            w.run_iteration(&c).expect("iter");
        }
        words(&mut w)[777] ^= 1 << 40;
        w.run_iteration(&c).expect("phase 3");
        let (errors, detail) = fail_parts(w.verify(&c, VerifyLevel::Full));
        assert_eq!(errors, 1);
        assert!(detail.contains("phase 3"), "{detail}");
        assert!(detail.contains(&format!("offset {:#x}", 777 * 8)), "{detail}");
    }

    #[test]
    fn first_error_follows_direction() {
        let c = ctx();
        // MI phase 1 is ascending: word 100 is visited first.
        let mut w = make("moving_inversions");
        w.run_iteration(&c).expect("phase 0");
        words(&mut w)[100] ^= 1;
        words(&mut w)[5000] ^= 1;
        w.run_iteration(&c).expect("phase 1");
        let (errors, detail) = fail_parts(w.verify(&c, VerifyLevel::Full));
        assert_eq!(errors, 2);
        assert!(detail.contains(&format!("offset {:#x}", 100 * 8)), "{detail}");
        // Address phase 1 is descending: word 5000 is visited first.
        let mut w = make("address");
        w.run_iteration(&c).expect("phase 0");
        words(&mut w)[100] ^= 1;
        words(&mut w)[5000] ^= 1;
        w.run_iteration(&c).expect("phase 1");
        let (errors, detail) = fail_parts(w.verify(&c, VerifyLevel::Full));
        assert_eq!(errors, 2);
        assert!(detail.contains(&format!("offset {:#x}", 5000 * 8)), "{detail}");
    }

    #[test]
    fn bad_params_rejected() {
        let c = ctx();
        for p in [
            json!({ "test": "walking" }),
            json!({ "memory_pct": 0 }),
            json!({ "memory_pct": 76 }),
            json!({ "size_mib": 16385 }),
            json!({ "pages": "huge" }),
            json!({ "numa": "far" }),
            json!(5),
        ] {
            let e = Pattern::default().prepare(&c, &p).expect_err("config");
            assert_eq!(e.kind, ErrorKind::Config, "{p}");
        }
    }

    #[test]
    fn numa_remote_needs_two_nodes() {
        let r = Pattern::default().prepare(&ctx(), &json!({ "size_mib": 1, "pages": "normal", "numa": "remote" }));
        if platform::numa_node_count() < 2 {
            assert_eq!(r.expect_err("single node").kind, ErrorKind::Unsupported);
        } else {
            r.expect("remote");
        }
        let mut w = Pattern::default();
        w.prepare(&ctx(), &json!({ "size_mib": 1, "pages": "normal", "numa": "local" })).expect("local");
    }
}
