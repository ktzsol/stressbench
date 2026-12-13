//! `mem.bandwidth`: streaming read / write / copy over a per-worker buffer, self-verifying.
use crate::common::{
    alloc_buffer, budget_shortfall, check_budget, large_pages_metric, numa_metrics, numa_mode, page_policy, param_str,
    param_u64, placement, worker_state, xorshift64star,
};
use crate::nt;
use platform::MemBuffer;
use serde_json::{Value, json};
use std::hint::black_box;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const DEFAULT_SIZE_MIB: u64 = 256;
const MAX_SIZE_MIB: u64 = 16384;
const DEFAULT_PASSES: u64 = 4;
const MAX_PASSES: u64 = 1000;
/// One word per 4 KiB page.
const QUICK_STRIDE: usize = 512;

/// Factory for the memory-bandwidth workload.
pub struct BandwidthFactory;

impl WorkloadFactory for BandwidthFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "mem.bandwidth".into(),
            version: "1.1.0".into(),
            class: WorkloadClass::Memory,
            name: "Memory Bandwidth".into(),
            description: "Streaming reads and writes to maximize memory bandwidth.".into(),
            stresses: vec!["RAM bandwidth".to_string(), "memory controller".to_string(), "Infinity Fabric / uncore".to_string(), "moderate heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["kernel", "size_mib", "passes", "pages", "numa"],
                "x-variant": {
                    "param": "kernel",
                    "units": { "read": "MiB", "write": "MiB", "copy": "MiB", "write_nt": "MiB", "copy_nt": "MiB" }
                },
                "properties": {
                    "kernel": { "type": "string", "enum": ["read", "write", "copy", "write_nt", "copy_nt"], "default": "read" },
                    "size_mib": { "type": "integer", "minimum": 1, "maximum": MAX_SIZE_MIB, "default": DEFAULT_SIZE_MIB },
                    "passes": { "type": "integer", "minimum": 1, "maximum": MAX_PASSES, "default": DEFAULT_PASSES },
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
            default_params: json!({ "kernel": "read", "size_mib": DEFAULT_SIZE_MIB, "passes": DEFAULT_PASSES, "pages": "auto", "numa": "auto" }),
            ops_unit: "MiB".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Bandwidth::default())
    }

    fn preflight(&self, params: &Value, workers: u32) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let size_mib = param_u64(params, "size_mib", DEFAULT_SIZE_MIB, 1, MAX_SIZE_MIB)?;
        match budget_shortfall(size_mib << 20, workers, platform::total_physical_memory()) {
            Some(msg) => Err(WlError::new(ErrorKind::Resource, msg)),
            None => Ok(()),
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
enum Kernel {
    #[default]
    Read,
    Write,
    Copy,
    WriteNt,
    CopyNt,
}

/// Sum of all words using 8 independent wrapping-add lanes.
fn sum_words(words: &[u64]) -> u64 {
    let mut lanes = [0u64; 8];
    let (chunks, rem) = words.as_chunks::<8>();
    for c in chunks {
        for (l, &w) in lanes.iter_mut().zip(c) {
            *l = l.wrapping_add(w);
        }
    }
    let mut s = 0u64;
    for l in lanes {
        s = s.wrapping_add(l);
    }
    for &w in rem {
        s = s.wrapping_add(w);
    }
    black_box(s)
}

#[derive(Default)]
struct Bandwidth {
    buf: Option<MemBuffer>,
    kernel: Kernel,
    size_mib: u64,
    passes: u64,
    golden: u64,
    pending_errors: u64,
    first_mismatch: Option<(u64, u64)>,
    pattern_state: u64,
    last_pattern: Option<u64>,
    flip: bool,
    extra_base: Vec<Metric>,
}

impl Workload for Bandwidth {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let kernel = match param_str(params, "kernel", "read", &["read", "write", "copy", "write_nt", "copy_nt"])? {
            "write" => Kernel::Write,
            "copy" => Kernel::Copy,
            "write_nt" => Kernel::WriteNt,
            "copy_nt" => Kernel::CopyNt,
            _ => Kernel::Read,
        };
        let size_mib = param_u64(params, "size_mib", DEFAULT_SIZE_MIB, 1, MAX_SIZE_MIB)?;
        let passes = param_u64(params, "passes", DEFAULT_PASSES, 1, MAX_PASSES)?;
        let policy = page_policy(params)?;
        let place = placement(numa_mode(params)?)?;
        check_budget(size_mib << 20, ctx.worker_count, platform::total_physical_memory())?;
        // prepare runs on the pinned worker thread, so first-touch places the pages near this core.
        let mut buf = alloc_buffer((size_mib << 20) as usize, policy, place.mem_node)?;
        let mut state = worker_state(ctx, 0x3E3B_0000_0000_0001);
        let mut golden = 0;
        let mut pattern_state = 0;
        match kernel {
            Kernel::Read => {
                for w in buf.as_mut_slice() {
                    *w = xorshift64star(&mut state);
                }
                golden = sum_words(buf.as_slice());
            }
            Kernel::Write | Kernel::WriteNt => {
                // Pre-fault outside the timed region: normal pages are demand-zero.
                let v = xorshift64star(&mut state);
                buf.as_mut_slice().fill(v);
                pattern_state = state;
            }
            Kernel::Copy | Kernel::CopyNt => {
                let half = buf.as_slice().len() / 2;
                let (a, b) = buf.as_mut_slice().split_at_mut(half);
                for w in a.iter_mut() {
                    *w = xorshift64star(&mut state);
                }
                b[..half].copy_from_slice(a);
                golden = sum_words(a);
            }
        }
        // Pages are resident now; sample the residency once.
        let mut extra_base = vec![large_pages_metric(&buf)];
        extra_base.extend(numa_metrics(&buf, &place));
        self.extra_base = extra_base;
        self.buf = Some(buf);
        self.kernel = kernel;
        self.size_mib = size_mib;
        self.passes = passes;
        self.golden = golden;
        self.pending_errors = 0;
        self.first_mismatch = None;
        self.pattern_state = pattern_state;
        self.last_pattern = None;
        self.flip = false;
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let buf = self.buf.as_mut().ok_or_else(|| WlError::new(ErrorKind::Resource, "buffer not prepared"))?;
        for _ in 0..self.passes {
            match self.kernel {
                Kernel::Read => {
                    let got = sum_words(black_box(buf.as_slice()));
                    if got != self.golden {
                        self.pending_errors += 1;
                        if self.first_mismatch.is_none() {
                            self.first_mismatch = Some((self.golden, got));
                        }
                    }
                }
                Kernel::Write => {
                    let pattern = xorshift64star(&mut self.pattern_state);
                    buf.as_mut_slice().fill(pattern);
                    black_box(buf.as_slice());
                    self.last_pattern = Some(pattern);
                }
                Kernel::WriteNt => {
                    let pattern = xorshift64star(&mut self.pattern_state);
                    nt::fill_nt_splat(buf.as_mut_slice(), pattern);
                    black_box(buf.as_slice());
                    self.last_pattern = Some(pattern);
                }
                Kernel::Copy => {
                    let half = buf.as_slice().len() / 2;
                    let (a, b) = buf.as_mut_slice().split_at_mut(half);
                    let b = &mut b[..half];
                    if self.flip {
                        a.copy_from_slice(b);
                    } else {
                        b.copy_from_slice(a);
                    }
                    self.flip = !self.flip;
                    black_box(&*a);
                }
                Kernel::CopyNt => {
                    let half = buf.as_slice().len() / 2;
                    let (a, b) = buf.as_mut_slice().split_at_mut(half);
                    let b = &mut b[..half];
                    if self.flip {
                        nt::copy_nt(a, b);
                    } else {
                        nt::copy_nt(b, a);
                    }
                    self.flip = !self.flip;
                    black_box(&*a);
                }
            }
        }
        Ok(IterationResult {
            ops: self.size_mib * self.passes,
            bytes: buf.len_bytes() as u64 * self.passes,
            extra: self.extra_base.clone(),
        })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
        let Some(buf) = self.buf.as_ref() else { return VerifyOutcome::Pass };
        let words = buf.as_slice();
        let stride = if level == VerifyLevel::Full { 1 } else { QUICK_STRIDE };
        let mut errors = 0u64;
        let mut detail = String::new();
        match self.kernel {
            Kernel::Read => {
                errors = self.pending_errors;
                if let Some((g, x)) = self.first_mismatch {
                    detail = format!("{errors} pass(es) checksum mismatch: expected {g:#x}, first got {x:#x}");
                }
            }
            Kernel::Write | Kernel::WriteNt => {
                if let Some(p) = self.last_pattern.take() {
                    let mut first = None;
                    for i in (0..words.len()).step_by(stride) {
                        if words[i] != p {
                            errors += 1;
                            first.get_or_insert((i, words[i]));
                        }
                    }
                    if let Some((i, got)) = first {
                        detail = format!("{errors} word(s) != {p:#x}, first at byte offset {}: {got:#x}", i * 8);
                    }
                }
            }
            Kernel::Copy | Kernel::CopyNt => {
                let half = words.len() / 2;
                let (a, b) = (&words[..half], &words[half..2 * half]);
                let mut first = None;
                for i in (0..half).step_by(stride) {
                    if a[i] != b[i] {
                        errors += 1;
                        first.get_or_insert(i);
                    }
                }
                let mut sum_bad = false;
                if level == VerifyLevel::Full && sum_words(a) != self.golden {
                    errors += 1;
                    sum_bad = true;
                }
                if errors > 0 {
                    detail = match first {
                        Some(i) => format!("{errors} mismatch(es), first at byte offset {}", i * 8),
                        None => String::new(),
                    };
                    if sum_bad {
                        detail.push_str(&format!("{}checksum of half A != golden", if detail.is_empty() { "" } else { "; " }));
                    }
                }
            }
        }
        self.pending_errors = 0;
        self.first_mismatch = None;
        if errors > 0 { VerifyOutcome::Fail { errors, detail } } else { VerifyOutcome::Pass }
    }

    fn teardown(&mut self) {
        self.buf = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn params(kernel: &str) -> Value {
        json!({ "kernel": kernel, "size_mib": 1, "passes": 1, "pages": "normal" })
    }

    fn make(kernel: &str) -> Bandwidth {
        let mut w = Bandwidth::default();
        w.prepare(&ctx(0), &params(kernel)).expect("prepare");
        w
    }

    fn is_fail(o: &VerifyOutcome) -> bool {
        matches!(o, VerifyOutcome::Fail { .. })
    }

    #[test]
    fn each_kernel_passes() {
        let c = ctx(0);
        for k in ["read", "write", "copy", "write_nt", "copy_nt"] {
            let mut w = make(k);
            let r = w.run_iteration(&c).expect("iter");
            assert_eq!(r.ops, 1, "{k}");
            assert_eq!(r.bytes, 1 << 20, "{k}");
            assert_eq!(r.extra[0].name, "large_pages");
            assert_eq!(r.extra[0].value, 0.0);
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "{k}");
            assert_eq!(w.verify(&c, VerifyLevel::Quick), VerifyOutcome::Pass, "{k}");
        }
    }

    #[test]
    fn multi_pass_and_copy_flip() {
        let c = ctx(0);
        let mut w = Bandwidth::default();
        w.prepare(&c, &json!({ "kernel": "copy", "size_mib": 1, "passes": 3, "pages": "normal" })).expect("prepare");
        let r = w.run_iteration(&c).expect("iter");
        assert_eq!(r.ops, 3);
        assert_eq!(r.bytes, 3 << 20);
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.run_iteration(&c).expect("iter");
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn read_corruption_fails_then_resets() {
        let c = ctx(0);
        let mut w = make("read");
        w.buf.as_mut().unwrap().as_mut_slice()[1234] ^= 1;
        w.run_iteration(&c).expect("iter");
        assert!(is_fail(&w.verify(&c, VerifyLevel::Full)));
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn write_corruption_fails_then_resets() {
        let c = ctx(0);
        let mut w = make("write");
        w.run_iteration(&c).expect("iter");
        w.buf.as_mut().unwrap().as_mut_slice()[777] ^= 1;
        assert!(is_fail(&w.verify(&c, VerifyLevel::Full)));
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn write_nt_corruption_fails_then_resets() {
        let c = ctx(0);
        let mut w = make("write_nt");
        w.run_iteration(&c).expect("iter");
        w.buf.as_mut().unwrap().as_mut_slice()[777] ^= 1;
        assert!(is_fail(&w.verify(&c, VerifyLevel::Full)));
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn copy_nt_corruption_fails() {
        let c = ctx(0);
        let mut w = make("copy_nt");
        w.run_iteration(&c).expect("iter");
        let half = w.buf.as_ref().unwrap().as_slice().len() / 2;
        w.buf.as_mut().unwrap().as_mut_slice()[half + 1024] ^= 1;
        assert!(is_fail(&w.verify(&c, VerifyLevel::Quick)));
        assert!(is_fail(&w.verify(&c, VerifyLevel::Full)));
        w.buf.as_mut().unwrap().as_mut_slice()[half + 1024] ^= 1;
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn numa_modes() {
        let c = ctx(0);
        for mode in ["auto", "local"] {
            let mut w = Bandwidth::default();
            w.prepare(&c, &json!({ "size_mib": 1, "passes": 1, "pages": "normal", "numa": mode })).expect(mode);
        }
        let r = Bandwidth::default().prepare(&c, &json!({ "size_mib": 1, "passes": 1, "pages": "normal", "numa": "remote" }));
        if platform::numa_node_count() < 2 {
            assert_eq!(r.expect_err("single node").kind, ErrorKind::Unsupported);
        } else {
            r.expect("remote");
        }
        let e = Bandwidth::default().prepare(&c, &json!({ "numa": "far" })).expect_err("config");
        assert_eq!(e.kind, ErrorKind::Config);
    }

    #[test]
    fn extras_carry_numa_metrics() {
        let c = ctx(0);
        let mut w = make("write");
        let r = w.run_iteration(&c).expect("iter");
        assert_eq!(r.extra[0].name, "large_pages");
        if platform::numa_node_of(platform::current_processor()).is_some() {
            let pct = r.extra.iter().find(|m| m.name == "numa_local_pct").expect("numa_local_pct");
            assert!((0.0..=100.0).contains(&pct.value));
            assert!(r.extra.iter().any(|m| m.name == "numa_node"));
        }
    }

    #[test]
    fn copy_corruption_fails_then_resets() {
        let c = ctx(0);
        let mut w = make("copy");
        w.run_iteration(&c).expect("iter");
        let half = w.buf.as_ref().unwrap().as_slice().len() / 2;
        w.buf.as_mut().unwrap().as_mut_slice()[half + 1024] ^= 1; // B[1024]
        assert!(is_fail(&w.verify(&c, VerifyLevel::Quick)));
        assert!(is_fail(&w.verify(&c, VerifyLevel::Full)));
        // Not reset by verify: the buffer itself is still corrupt; repair and re-check.
        w.buf.as_mut().unwrap().as_mut_slice()[half + 1024] ^= 1;
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        w.buf.as_mut().unwrap().as_mut_slice()[3] ^= 1; // A[3]: Full catches it, Quick does not
        assert_eq!(w.verify(&c, VerifyLevel::Quick), VerifyOutcome::Pass);
        assert!(is_fail(&w.verify(&c, VerifyLevel::Full)));
    }

    #[test]
    fn bad_params_rejected() {
        let c = ctx(0);
        for p in [
            json!({ "kernel": "nt" }),
            json!({ "pages": "huge" }),
            json!({ "size_mib": 0 }),
            json!({ "size_mib": 99999 }),
            json!({ "passes": 0 }),
            json!(5),
        ] {
            let e = Bandwidth::default().prepare(&c, &p).expect_err("config");
            assert_eq!(e.kind, ErrorKind::Config, "{p}");
        }
    }
}
