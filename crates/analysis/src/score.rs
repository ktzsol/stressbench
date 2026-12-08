//! Score arithmetic and the frozen reference table. A run's score is its mean ops/s divided by the reference ops/s of
//! the same (workload, version), times 10,000: linear in the work done. Pure; the run-level rules (what counts as a
//! scorable run) live in `store::score`.

/// Score of a run that matches the reference system's throughput.
pub const SCORE_SCALE: f64 = 10_000.0;

/// One line, user-facing: the hardware the reference values were measured on.
pub const REFERENCE_SYSTEM: &str =
    "AMD Ryzen 9 9950X3D, 32 GB DDR5-6000, NVIDIA GeForce RTX 5080, Samsung 990 PRO 2 TB (Windows 11)";

/// Tooltip / help text, shown next to every score.
pub const SCORE_HELP: &str = "Score = work done per second relative to a fixed reference system, × 10,000. \
    It is linear in work: twice the throughput gives twice the score. 10,000 = the reference system \
    at default settings. Runs at other settings, with errors or unfinished are scored too and marked *, \
    so scores stay comparable and the marked ones can be read with care.";

/// The frozen reference measurement of one (workload, version).
#[derive(Debug, Clone, Copy)]
pub struct Reference {
    /// Workload id.
    pub workload_id: &'static str,
    /// `Descriptor.version` the reference was measured with.
    pub version: &'static str,
    /// Reference mean ops/s (score 10,000).
    pub ops_per_sec: f64,
    /// The reference run's resolved params (JSON object).
    pub params_json: &'static str,
    /// Keys that do not change throughput, e.g. "dir", "device".
    pub ignore_params: &'static [&'static str],
}

const GPU_IGNORE: &[&str] = &["device"];
const STORAGE_IGNORE: &[&str] = &["dir"];

/// Reference values measured on `REFERENCE_SYSTEM` (bench, 3 repeats x 20 s, default params, all with 0 errors).
/// Frozen: re-measure and change the version row when a workload's throughput semantics change.
pub static REFERENCES: &[Reference] = &[
    Reference {
        workload_id: "cpu.fft",
        version: "1.0.0",
        ops_per_sec: 5.632e11,
        params_json: r#"{"isa":"auto","rounds":1400,"size_log2":13}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "cpu.integer-hash",
        version: "1.0.0",
        ops_per_sec: 3.318e10,
        params_json: r#"{"buffer_kib":256,"rounds":1500}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "cpu.int-mix",
        version: "1.0.0",
        ops_per_sec: 8.803e9,
        params_json: r#"{"steps":3700000}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "cpu.sort",
        version: "1.0.0",
        ops_per_sec: 2.640e9,
        params_json: r#"{"elements":65536,"rounds":110}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "cpu.cache-latency",
        version: "1.0.0",
        ops_per_sec: 7.656e8,
        params_json: r#"{"hops":2000000,"size_kib":8192}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.bandwidth",
        version: "1.1.0",
        ops_per_sec: 7.839e4,
        params_json: r#"{"kernel":"read","numa":"auto","pages":"auto","passes":4,"size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.latency",
        version: "1.1.0",
        ops_per_sec: 3.607e8,
        params_json: r#"{"hops":1000000,"numa":"auto","pages":"auto","size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "gpu.fp32",
        version: "0.2.0",
        ops_per_sec: 4.013e13,
        params_json: r#"{"device":-1,"elements":4194304,"inner_iters":1024,"target_ms":50}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.fp16",
        version: "0.1.0",
        ops_per_sec: 4.813e13,
        params_json: r#"{"device":-1,"elements":8388608,"inner_iters":1024,"target_ms":50}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.int",
        version: "0.1.0",
        ops_per_sec: 4.540e13,
        params_json: r#"{"device":-1,"elements":4194304,"inner_iters":1024,"target_ms":50}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.raster",
        version: "0.1.0",
        ops_per_sec: 4.610e9,
        params_json: r#"{"detail":48,"device":-1,"height":1080,"objects":1024,"shade_iters":16,"target_ms":100,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.raster.d3d12",
        version: "0.1.0",
        ops_per_sec: 4.673e9,
        params_json: r#"{"detail":48,"device":-1,"height":1080,"objects":1024,"shade_iters":16,"target_ms":100,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.rt.d3d12",
        version: "0.1.0",
        ops_per_sec: 1.116e10,
        params_json: r#"{"detail":64,"device":-1,"height":1080,"objects":4096,"rays":4,"target_ms":100,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "storage.seq",
        version: "0.1.0",
        ops_per_sec: 7.075e3,
        params_json: r#"{"block_kib":1024,"check":"full","dir":"","file_mib":1024,"kernel":"read","qd":8,"write_through":false}"#,
        ignore_params: STORAGE_IGNORE,
    },
    Reference {
        workload_id: "storage.random",
        version: "0.1.0",
        ops_per_sec: 2.010e5,
        params_json: r#"{"block_kib":4,"check":"full","dir":"","file_mib":1024,"kernel":"read","ops":65536,"qd":32,"read_pct":70,"write_through":false}"#,
        ignore_params: STORAGE_IGNORE,
    },
];

/// Workloads that are tests or stressors, never scored.
pub const NOT_BENCHMARKS: &[&str] = &["mem.pattern", "gpu.vram", "gpu.power", "gpu.pcie", "storage.slc", "sys.combined"];

/// The reference for exactly this workload id and version.
pub fn reference(workload_id: &str, version: &str) -> Option<&'static Reference> {
    REFERENCES.iter().find(|r| r.workload_id == workload_id && r.version == version)
}

/// True when some version of the workload has a reference.
pub fn has_any_reference(workload_id: &str) -> bool {
    REFERENCES.iter().any(|r| r.workload_id == workload_id)
}

/// Score of a throughput against a reference: `ops_per_sec / r.ops_per_sec * SCORE_SCALE`.
pub fn score(ops_per_sec: f64, r: &Reference) -> f64 {
    ops_per_sec / r.ops_per_sec * SCORE_SCALE
}

/// Geometric mean `exp(mean(ln x))`; `None` for an empty slice or any value that is not finite or is `<= 0`.
pub fn geomean(xs: &[f64]) -> Option<f64> {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return None;
    }
    Some((xs.iter().map(|x| x.ln()).sum::<f64>() / xs.len() as f64).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geomean_cases() {
        assert!((geomean(&[1.0, 100.0]).unwrap() - 10.0).abs() < 1e-9);
        assert!((geomean(&[5.0]).unwrap() - 5.0).abs() < 1e-9);
        assert_eq!(geomean(&[]), None);
        assert_eq!(geomean(&[1.0, 0.0]), None);
        assert_eq!(geomean(&[1.0, -2.0]), None);
        assert_eq!(geomean(&[1.0, f64::NAN]), None);
        assert_eq!(geomean(&[1.0, f64::INFINITY]), None);
    }

    #[test]
    fn reference_is_an_exact_match_on_id_and_version() {
        let r = reference("cpu.fft", "1.0.0").unwrap();
        assert_eq!(r.workload_id, "cpu.fft");
        assert!(reference("cpu.fft", "1.0.1").is_none());
        assert!(reference("cpu.fft", "").is_none());
        assert!(reference("cpu.nope", "1.0.0").is_none());
        assert!(has_any_reference("cpu.fft"));
        assert!(!has_any_reference("cpu.nope"));
        // gpu.rt (Vulkan) deliberately has no reference; the D3D12 variant does.
        assert!(!has_any_reference("gpu.rt"));
        assert!(has_any_reference("gpu.rt.d3d12"));
    }

    #[test]
    fn score_is_linear_and_ten_thousand_at_reference() {
        let r = reference("cpu.sort", "1.0.0").unwrap();
        assert!((score(r.ops_per_sec, r) - SCORE_SCALE).abs() < 1e-9);
        assert!((score(r.ops_per_sec * 2.0, r) - 2.0 * SCORE_SCALE).abs() < 1e-9);
        assert_eq!(score(0.0, r), 0.0);
    }

    #[test]
    fn references_are_sane() {
        for r in REFERENCES {
            assert!(r.ops_per_sec.is_finite() && r.ops_per_sec > 0.0, "{} ops_per_sec", r.workload_id);
            assert!(r.params_json.starts_with('{') && r.params_json.ends_with('}'), "{} params_json", r.workload_id);
            assert!(!NOT_BENCHMARKS.contains(&r.workload_id), "{} is in NOT_BENCHMARKS", r.workload_id);
            assert!(!r.version.is_empty());
        }
        // (id, version) pairs are unique.
        for (i, a) in REFERENCES.iter().enumerate() {
            for b in &REFERENCES[i + 1..] {
                assert!(a.workload_id != b.workload_id || a.version != b.version, "duplicate {}", a.workload_id);
            }
        }
    }

    #[test]
    fn reference_system_is_one_line() {
        assert!(!REFERENCE_SYSTEM.is_empty() && !REFERENCE_SYSTEM.contains('\n'));
        assert!(SCORE_HELP.contains("10,000"));
    }
}
