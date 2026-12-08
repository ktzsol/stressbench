//! Reference Stressbench plugin: one CPU workload (`cpu.sample.xorshift`). The workload logic here is
//! safe; every `unsafe` ABI shim lives in `export.rs`.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]
#![warn(clippy::undocumented_unsafe_blocks)]

#[allow(unsafe_code)]
mod export;

use plugin_abi::{SB_KIND_CONFIG, SB_OUTCOME_FAIL, SB_OUTCOME_PASS};
use serde_json::{Value, json};

/// Workload id.
pub(crate) const WORKLOAD_ID: &str = "cpu.sample.xorshift";
const FALLBACK_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Descriptor JSON (without `contract_version`; the host stamps it).
pub(crate) fn descriptor_json() -> String {
    json!({
        "id": WORKLOAD_ID,
        "version": "1.0.0",
        "class": "cpu",
        "name": "Sample xorshift (plugin)",
        "description": "Reference plugin workload: fills a buffer with an xorshift64 sequence, then recomputes and compares it.",
        "stresses": ["CPU cores", "integer math"],
        "params_schema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": false,
            "properties": {
                "words": {"type": "integer", "minimum": 1024, "maximum": 16_777_216, "default": 65_536},
                "inject_errors": {"type": "integer", "minimum": 0, "default": 0},
                "fail_prepare": {"type": "boolean", "default": false}
            }
        },
        "default_params": {"words": 65_536, "inject_errors": 0, "fail_prepare": false},
        "ops_unit": "words",
        "requirements": {"needs_admin": false, "needs_pawnio": false, "cpu_features": []}
    })
    .to_string()
}

fn xorshift64(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

/// Result of one iteration.
pub(crate) struct Iter {
    pub ops: u64,
    pub bytes: u64,
    pub extra_json: String,
}

/// Workload state (one per worker).
pub(crate) struct Sample {
    words: usize,
    inject_errors: u64,
    seed: u64,
    buf: Vec<u64>,
    errors_since_verify: u64,
    cancelled_at_prepare: bool,
    iteration: u64,
}

impl Sample {
    pub(crate) fn new() -> Self {
        Sample { words: 65_536, inject_errors: 0, seed: 0, buf: Vec::new(), errors_since_verify: 0, cancelled_at_prepare: false, iteration: 0 }
    }

    /// `cancelled` is the result of polling the host's cancel callback during prepare.
    pub(crate) fn prepare(&mut self, params_json: &str, seed: u64, cancelled: bool) -> Result<(), (u32, String)> {
        let p: Value = serde_json::from_str(params_json).map_err(|e| (SB_KIND_CONFIG, format!("invalid params JSON: {e}")))?;
        if p.get("fail_prepare").and_then(Value::as_bool).unwrap_or(false) {
            return Err((SB_KIND_CONFIG, "fail_prepare was set".into()));
        }
        let words = p.get("words").and_then(Value::as_u64).unwrap_or(65_536);
        if !(1024..=16_777_216).contains(&words) {
            return Err((SB_KIND_CONFIG, format!("words {words} out of range 1024..=16777216")));
        }
        self.words = words as usize;
        self.inject_errors = p.get("inject_errors").and_then(Value::as_u64).unwrap_or(0);
        self.seed = seed;
        self.cancelled_at_prepare = cancelled;
        self.buf = vec![0; self.words];
        self.errors_since_verify = 0;
        self.iteration = 0;
        Ok(())
    }

    pub(crate) fn run_iteration(&mut self) -> Iter {
        let mut x = self.seed ^ self.iteration;
        if x == 0 {
            x = FALLBACK_SEED;
        }
        self.iteration += 1;
        let start = x;
        let mut checksum = 0u64;
        for w in self.buf.iter_mut() {
            x = xorshift64(x);
            *w = x;
            checksum ^= x;
        }
        let mut y = start;
        let mut mismatches = 0u64;
        for w in std::hint::black_box(&self.buf) {
            y = xorshift64(y);
            if *w != y {
                mismatches += 1;
            }
        }
        self.errors_since_verify += mismatches + self.inject_errors;
        let extra = json!([{"name": "sample.checksum_low", "unit": "", "value": (checksum & 0xFFFF) as f64}]);
        Iter { ops: self.words as u64, bytes: self.words as u64 * 8, extra_json: extra.to_string() }
    }

    /// Returns (outcome, errors, detail) and resets the fault counter.
    pub(crate) fn verify(&mut self) -> (u32, u64, String) {
        let e = std::mem::take(&mut self.errors_since_verify);
        if e == 0 { (SB_OUTCOME_PASS, 0, String::new()) } else { (SB_OUTCOME_FAIL, e, format!("{e} mismatches")) }
    }

    pub(crate) fn teardown(&mut self) {
        self.buf = Vec::new();
    }

    pub(crate) fn describe_json(&self) -> String {
        json!({"sample": true, "cancelled_at_prepare": self.cancelled_at_prepare}).to_string()
    }
}
