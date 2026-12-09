//! `gpu.pcie`: host-to-device, device-to-host and simultaneous both-direction copy bandwidth (Vulkan transfer queue
//! work) through system-memory staging buffers, content-verified. Staging buffers are proven not to be DEVICE_LOCAL
//! (otherwise the copies would never cross PCIe), so a degraded link (lower generation or width) shows up as a
//! throughput drop in the headline and in the per-direction `result.*` metrics.
//!
//! Each iteration: untimed setup (zero both device buffers, poison one slice of the readback buffer), `reps` timed
//! rounds of H2D, D2H and bidirectional copies, then an untimed content check of one rotating sixteenth of the final
//! contents of each copy path. Verification is amortized because the engine headline is total ops over total
//! iteration wall time. The two copies of the bidirectional phase share one queue, so a driver may serialize them.
use crate::DEVICE_TEXT;
use crate::chain::{self, param_i64, param_u64};
use crate::vk::{BufCopy, BufKind, Buffer, Gpu};
use serde_json::{Value, json};
use std::ops::Range;
use std::time::{Duration, Instant};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome,
    WlError, WorkerCtx, Workload, WorkloadClass, WorkloadFactory,
};

const MIN_SIZE_MIB: u64 = 16;
const MAX_SIZE_MIB: u64 = 2048;
const DEFAULT_SIZE_MIB: u64 = 256;
const MAX_REPS: u64 = 64;
const DEFAULT_REPS: u64 = 16;
const HEADROOM_BYTES: u64 = 64 << 20;
/// The content check covers one `PARTS`-th of the buffer per iteration.
const PARTS: u64 = 16;

pub(crate) struct PcieFactory;

impl WorkloadFactory for PcieFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "gpu.pcie".into(),
            version: "0.1.0".into(),
            class: WorkloadClass::Gpu,
            name: "GPU PCIe Link".into(),
            description: "Use it to check that the PCIe link runs at full speed and moves data intact. A low rate \
                          points to a card that is not fully seated, the wrong slot, a riser or the BIOS link setting \
                          (see `stressbench pcie`). Errors point to a link or riser fault. Copies host to device, \
                          device to host and both at once through system memory and checks every copy."
                .into(),
            stresses: vec!["PCIe link".to_string(), "RAM to VRAM copies".to_string(), "light heat".to_string()],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["size_mib", "reps", "device"],
                "properties": {
                    "size_mib": {
                        "type": "integer", "minimum": MIN_SIZE_MIB, "maximum": MAX_SIZE_MIB, "default": DEFAULT_SIZE_MIB,
                        "description": "Copy size in MiB"
                    },
                    "reps": {
                        "type": "integer", "minimum": 1, "maximum": MAX_REPS, "default": DEFAULT_REPS,
                        "description": "Timed rounds per iteration"
                    },
                    "device": {
                        "type": "integer", "minimum": -1, "maximum": 15, "default": -1,
                        "description": DEVICE_TEXT
                    }
                }
            }),
            default_params: json!({ "size_mib": DEFAULT_SIZE_MIB, "reps": DEFAULT_REPS, "device": -1 }),
            ops_unit: "MiB".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Pcie { state: None })
    }
}

/// Validated workload parameters.
#[derive(Debug, PartialEq, Eq)]
struct Params {
    size_mib: u64,
    reps: u32,
    device: i64,
}

fn parse(params: &Value) -> Result<Params, WlError> {
    if !params.is_object() {
        return Err(WlError::new(ErrorKind::Config, "params must be a JSON object"));
    }
    let size_mib = param_u64(params, "size_mib", DEFAULT_SIZE_MIB, MIN_SIZE_MIB, MAX_SIZE_MIB)?;
    let reps = param_u64(params, "reps", DEFAULT_REPS, 1, MAX_REPS)?;
    let device = param_i64(params, "device", -1, -1, 15)?;
    Ok(Params { size_mib, reps: reps as u32, device })
}

/// Deterministic, non-constant test data: a splitmix64-style mix of (seed, index).
fn pattern(seed: u64, words: usize) -> Vec<u32> {
    (0..words as u64)
        .map(|i| {
            let mut z = seed.wrapping_add(i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) as u32
        })
        .collect()
}

/// Slice `iteration % PARTS` of `PARTS` near-equal parts of `0..words`; the last part takes the remainder.
fn check_range(words: u64, iteration: u64) -> Range<u64> {
    let part = iteration % PARTS;
    let base = words / PARTS;
    let start = part * base;
    let end = if part == PARTS - 1 { words } else { start + base };
    start..end
}

/// Fill value that marks "the copy has not landed yet".
fn poison(iteration: u64) -> u32 {
    0xDEAD_BEEF ^ (iteration as u32).rotate_left(7)
}

#[derive(Debug, PartialEq, Eq)]
struct SliceCheck {
    mismatches: u64,
    /// Every word still holds the poison: the copy did not land at all.
    stale: bool,
    /// First mismatch as (word index, expected, got).
    first: Option<(u64, u32, u32)>,
}

fn compare_slice(expected: &[u32], got: &[u32], base: u64, poison: u32) -> SliceCheck {
    let mut mismatches = 0u64;
    let mut first = None;
    for (i, (&e, &g)) in expected.iter().zip(got).enumerate() {
        if e != g {
            mismatches += 1;
            if first.is_none() {
                first = Some((base + i as u64, e, g));
            }
        }
    }
    let stale = !got.is_empty()
        && got.iter().all(|&g| g == poison)
        && !expected.iter().all(|&e| e == poison);
    SliceCheck { mismatches, stale, first }
}

/// GB/s (1e9 bytes per second); 0.0 when no time was measured.
fn gbs(bytes: u64, ns: u128) -> f64 {
    if ns == 0 {
        return 0.0;
    }
    bytes as f64 / ns as f64
}

fn copy_timeout(size_mib: u64) -> Duration {
    Duration::from_secs(5) + Duration::from_millis(size_mib * 10)
}

fn metric(name: &str, unit: &str, value: f64) -> Metric {
    Metric { name: name.into(), unit: unit.into(), value }
}

struct Prepared {
    gpu: Gpu,
    up: Buffer,
    rb: Buffer,
    dev_a: Buffer,
    dev_b: Buffer,
    host: Vec<u32>,
    scratch: Vec<u32>,
    params: Params,
    timeout: Duration,
    iteration: u64,
    errors: u64,
    first_failure: Option<String>,
}

impl Prepared {
    /// Copies `dev` into the readback buffer and compares the rotating slice with the host pattern.
    fn check_slice(&mut self, which: &str, r: &Range<u64>, poison: u32) -> Result<(), WlError> {
        let len = (r.end - r.start) as usize;
        let got = &mut self.scratch[..len];
        self.gpu.read_at(&self.rb, r.start, got)?;
        let c = compare_slice(&self.host[r.start as usize..r.end as usize], got, r.start, poison);
        if c.stale {
            self.errors += len as u64;
            self.first_failure.get_or_insert_with(|| {
                format!("phase {which}: stale: copy did not land (slice still poisoned)")
            });
        } else if c.mismatches > 0 {
            self.errors += c.mismatches;
            if let Some((idx, e, g)) = c.first {
                self.first_failure
                    .get_or_insert_with(|| format!("phase {which} word {idx}: expected {e:#010x}, got {g:#010x}"));
            }
        }
        Ok(())
    }
}

struct Pcie {
    state: Option<Prepared>,
}

impl Workload for Pcie {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let p = parse(params)?;
        let mut gpu = Gpu::open(u32::try_from(p.device).ok())?;
        let size_bytes = p.size_mib << 20;
        let max_alloc = gpu.info().max_memory_allocation_size;
        if size_bytes > max_alloc {
            return Err(WlError::new(
                ErrorKind::Config,
                format!(
                    "size_mib {} ({size_bytes} bytes) exceeds the device's maxMemoryAllocationSize ({max_alloc} bytes)",
                    p.size_mib
                ),
            ));
        }
        if let Some(b) = gpu.vram_budget() {
            let free = b.budget_bytes.saturating_sub(b.usage_bytes);
            if free < 2 * size_bytes + HEADROOM_BYTES {
                return Err(WlError::new(
                    ErrorKind::Config,
                    format!(
                        "need 2 \u{d7} size_mib of free VRAM ({} MiB free); lower size_mib",
                        free >> 20
                    ),
                ));
            }
        }
        let up = gpu.buffer(size_bytes, BufKind::Upload)?;
        let rb = gpu.buffer(size_bytes, BufKind::Readback)?;
        let dev_a = gpu.buffer(size_bytes, BufKind::Device)?;
        let dev_b = gpu.buffer(size_bytes, BufKind::Device)?;
        if up.device_local() || rb.device_local() {
            return Err(WlError::new(
                ErrorKind::Unsupported,
                "no system-memory staging memory type (integrated / UMA GPU?): copies would not cross PCIe",
            ));
        }
        let words = (size_bytes / 4) as usize;
        let host = pattern(ctx.seed, words);
        gpu.write(&up, &host)?;
        let timeout = copy_timeout(p.size_mib);
        // Warm-up (untimed, unverified): first-use driver and page-in costs must not land in the headline.
        gpu.transfer(&[], &[BufCopy { src: &up, dst: &dev_a }], timeout)?;
        gpu.transfer(&[], &[BufCopy { src: &dev_a, dst: &rb }], timeout)?;
        gpu.transfer(&[], &[BufCopy { src: &up, dst: &dev_b }, BufCopy { src: &dev_a, dst: &rb }], timeout)?;
        let last = check_range(words as u64, PARTS - 1);
        let max_slice = last.end - last.start;
        self.state = Some(Prepared {
            gpu,
            up,
            rb,
            dev_a,
            dev_b,
            host,
            scratch: vec![0; max_slice as usize],
            params: p,
            timeout,
            iteration: 0,
            errors: 0,
            first_failure: None,
        });
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let s = self.state.as_mut().ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        let k = s.iteration;
        let timeout = s.timeout;
        let size_bytes = s.params.size_mib << 20;
        let words = size_bytes / 4;
        let reps = u64::from(s.params.reps);
        // (a) untimed setup
        s.gpu.transfer(&[&s.dev_a, &s.dev_b], &[], timeout)?;
        let r = check_range(words, k);
        s.gpu.fill_at(&s.rb, r.start, r.end - r.start, poison(k))?;
        // (b) timed rounds
        let (mut h2d, mut d2h, mut bidir) = (0u128, 0u128, 0u128);
        for _ in 0..reps {
            let t = Instant::now();
            s.gpu.transfer(&[], &[BufCopy { src: &s.up, dst: &s.dev_a }], timeout)?;
            h2d += t.elapsed().as_nanos();
            let t = Instant::now();
            s.gpu.transfer(&[], &[BufCopy { src: &s.dev_a, dst: &s.rb }], timeout)?;
            d2h += t.elapsed().as_nanos();
            let t = Instant::now();
            s.gpu.transfer(
                &[],
                &[BufCopy { src: &s.up, dst: &s.dev_b }, BufCopy { src: &s.dev_a, dst: &s.rb }],
                timeout,
            )?;
            bidir += t.elapsed().as_nanos();
        }
        // (c) check 1: the dev_a path (H2D, D2H and the bidirectional D2H all leave the same content in rb).
        s.check_slice("dev_a", &r, poison(k))?;
        // (d) check 2: the bidirectional H2D path (dev_b).
        let p2 = poison(k) ^ 1;
        s.gpu.fill_at(&s.rb, r.start, r.end - r.start, p2)?;
        s.gpu.transfer(&[], &[BufCopy { src: &s.dev_b, dst: &s.rb }], timeout)?;
        s.check_slice("dev_b", &r, p2)?;
        s.iteration += 1;
        let checked_mib = ((r.end - r.start) * 4 * 2) as f64 / (1u64 << 20) as f64;
        let bytes = reps * 4 * size_bytes;
        Ok(IterationResult {
            ops: bytes >> 20,
            bytes,
            extra: vec![
                metric("result.h2d_gbs", "GB/s", gbs(reps * size_bytes, h2d)),
                metric("result.d2h_gbs", "GB/s", gbs(reps * size_bytes, d2h)),
                metric("result.bidir_gbs", "GB/s", gbs(reps * 2 * size_bytes, bidir)),
                metric("size_mib", "MiB", s.params.size_mib as f64),
                metric("reps", "count", reps as f64),
                metric("checked_mib", "MiB", checked_mib),
            ],
        })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let Some(s) = self.state.as_mut() else { return VerifyOutcome::Pass };
        let errors = std::mem::take(&mut s.errors);
        let detail = s.first_failure.take();
        if errors == 0 {
            return VerifyOutcome::Pass;
        }
        VerifyOutcome::Fail {
            errors,
            detail: detail.unwrap_or_else(|| format!("{errors} word error(s); none recorded")),
        }
    }

    fn teardown(&mut self) {
        self.state = None;
    }

    fn describe(&self) -> Option<Value> {
        Some(chain::describe_gpu(self.state.as_ref()?.gpu.info()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED_1234_ABCD_0001, cancel: CancelToken::new() }
    }

    fn metric_of(r: &IterationResult, name: &str) -> f64 {
        r.extra.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("metric {name}")).value
    }

    #[test]
    fn parse_defaults() {
        let p = parse(&json!({})).unwrap();
        assert_eq!(p, Params { size_mib: 256, reps: 16, device: -1 });
        assert_eq!(parse(&PcieFactory.descriptor().default_params).unwrap(), p);
    }

    #[test]
    fn parse_rejects_bad_values() {
        for bad in [
            json!({ "size_mib": 8 }),
            json!({ "size_mib": 2049 }),
            json!({ "reps": 0 }),
            json!({ "reps": 65 }),
            json!({ "device": 16 }),
            json!(5),
        ] {
            assert_eq!(parse(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
    }

    #[test]
    fn pattern_is_deterministic_and_seeded() {
        let a = pattern(1, 4096);
        assert_eq!(a, pattern(1, 4096));
        assert_ne!(a, pattern(2, 4096));
        assert!(a.iter().any(|&w| w != a[0]));
    }

    #[test]
    fn check_range_covers_exactly_once() {
        for words in [16u64, 17, 1_000_003, (64 << 20) / 4] {
            let mut next = 0;
            for k in 0..PARTS {
                let r = check_range(words, k);
                assert_eq!(r.start, next, "words {words} k {k}");
                assert!(r.end >= r.start);
                next = r.end;
                assert_eq!(check_range(words, k + PARTS), r);
            }
            assert_eq!(next, words);
        }
    }

    #[test]
    fn poison_varies_by_iteration() {
        assert_eq!(poison(0), 0xDEAD_BEEF);
        assert_ne!(poison(0), poison(1));
    }

    #[test]
    fn compare_slice_cases() {
        let e = [1u32, 2, 3, 4];
        let clean = compare_slice(&e, &e, 100, 0xDEAD_BEEF);
        assert_eq!(clean, SliceCheck { mismatches: 0, stale: false, first: None });
        let got = [1u32, 2, 9, 4];
        let bad = compare_slice(&e, &got, 100, 0xDEAD_BEEF);
        assert_eq!(bad, SliceCheck { mismatches: 1, stale: false, first: Some((102, 3, 9)) });
        let all_poison = [0xDEAD_BEEFu32; 4];
        let st = compare_slice(&e, &all_poison, 0, 0xDEAD_BEEF);
        assert!(st.stale);
        assert_eq!(st.mismatches, 4);
        // Expected content equal to the poison cannot be told apart from "stale".
        let same = compare_slice(&all_poison, &all_poison, 0, 0xDEAD_BEEF);
        assert!(!same.stale);
        assert_eq!(same.mismatches, 0);
    }

    #[test]
    fn rate_and_timeout_helpers() {
        assert!((gbs(1_000_000_000, 1_000_000_000) - 1.0).abs() < 1e-12);
        assert_eq!(gbs(5, 0), 0.0);
        assert_eq!(copy_timeout(256), Duration::from_millis(7560));
    }

    #[test]
    #[ignore = "needs a Vulkan GPU"]
    fn live_three_iterations_pass() {
        let mut w = PcieFactory.create();
        w.prepare(&ctx(), &json!({ "size_mib": 64, "reps": 1 })).unwrap();
        for _ in 0..3 {
            let r = w.run_iteration(&ctx()).unwrap();
            assert!(metric_of(&r, "result.h2d_gbs") > 1.0, "{:?}", r.extra);
            assert!(metric_of(&r, "result.d2h_gbs") > 1.0, "{:?}", r.extra);
            assert_eq!(r.bytes, 4 * (64 << 20));
        }
        assert_eq!(w.verify(&ctx(), VerifyLevel::Full), VerifyOutcome::Pass);
        let d = w.describe().expect("describe");
        assert!(d.get("pci_bus_id").is_some(), "{d}");
        w.teardown();
    }
}
