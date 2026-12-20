//! Score arithmetic and the frozen reference table. A run's score is its mean ops/s divided by the reference ops/s of
//! the same (workload, version, variant), times 10,000: linear in the work done. A workload that declares a variant
//! selector param is scored against the row of the variant the run used; any other workload has variant "". Pure; the
//! run-level rules (what counts as a scorable run) live in `store::score`.

/// Score of a run that matches the reference system's throughput.
pub const SCORE_SCALE: f64 = 10_000.0;

/// One line, user-facing: the hardware the reference values were measured on.
pub const REFERENCE_SYSTEM: &str =
    "AMD Ryzen 9 9950X3D, 32 GB DDR5-6000, NVIDIA GeForce RTX 5080, Samsung 990 PRO 2 TB (Windows 11)";

/// Tooltip / help text, shown next to every score.
pub const SCORE_HELP: &str = "Score = work done per second relative to a fixed reference system, × 10,000. \
    It is linear in work: twice the throughput gives twice the score. 10,000 = the reference system \
    running the workload at its default settings. Runs at other settings, with errors or unfinished are scored \
    too and marked *, so scores stay comparable and the marked ones can be read with care.";

/// The frozen reference measurement of one (workload, version, variant).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reference {
    /// Workload id.
    pub workload_id: &'static str,
    /// `Descriptor.version` the reference was measured with.
    pub version: &'static str,
    /// The selector value this row was measured at; "" for a workload that declares no selector.
    pub variant: &'static str,
    /// Reference mean ops/s (score 10,000).
    pub ops_per_sec: f64,
    /// The reference run's resolved params (JSON object).
    pub params_json: &'static str,
    /// Keys that do not change throughput, e.g. "dir", "device".
    pub ignore_params: &'static [&'static str],
}

const GPU_IGNORE: &[&str] = &["device"];
const STORAGE_IGNORE: &[&str] = &["dir"];
/// cpu.clock rows: the numeric params of the methods the row does not run (never `method`, which picks the row).
const CLOCK_IGNORE_HASH: &[&str] = &["chase_hops", "chase_size_kib", "mix_steps", "sort_elements", "sort_rounds"];
const CLOCK_IGNORE_MIX: &[&str] =
    &["chase_hops", "chase_size_kib", "hash_buffer_kib", "hash_rounds", "sort_elements", "sort_rounds"];
const CLOCK_IGNORE_SORT: &[&str] = &["chase_hops", "chase_size_kib", "hash_buffer_kib", "hash_rounds", "mix_steps"];
const CLOCK_IGNORE_CHASE: &[&str] = &["hash_buffer_kib", "hash_rounds", "mix_steps", "sort_elements", "sort_rounds"];

/// Reference values measured on `REFERENCE_SYSTEM` (bench, 3 repeats x 20 s, default params, all with 0 errors).
/// Frozen: re-measure and change the version row when a workload's throughput semantics change.
///
/// cpu.clock cycle and chase, mem.bandwidth write/copy/write_nt/copy_nt, gpu.raster and gpu.ray rows: measured
/// 2026-12-09 on the reference system as the user runs it (GPU tune, PBO Curve Optimizer -25/-20 per CCD, manual
/// memory tune), not at stock; values as measured. The cpu.clock cycle row was re-measured the same day after cycle
/// mode switched to lockstep (every worker on the same method, one method per second). The cpu.clock chase row
/// replaced an older one (7.656e8) that ran ~18% below the reference system. The gpu.ray vulkan row was re-measured
/// the same day after prepare began warming NVIDIA Vulkan devices up (1.409e10 before: a blend of slow and fast
/// phases).
///
/// cpu.memory row: measured 2026-12-10 on the reference system as the user runs it (same tune as above), 32 threads;
/// values as measured.
///
/// gpu.bandwidth row: measured 2026-12-19 on the reference system as the user runs it (same GPU tune as above) with
/// the live test `bandwidth_measure_repeats` (release build, no validation): 3 repeats x 20 s of the default params
/// (automatic working set, 1024 MiB here), MiB/s = sum(ops) / sum(iteration wall seconds), the engine's formula; the
/// repeats were 9.395e5, 9.423e5 and 9.395e5 (mean 9.404e5, spread 0.30 %). Value as measured.
///
/// gpu.mixed row: measured 2026-12-19 on the reference system as the user runs it (same GPU tune as above) with the
/// live test `mixed_measure_repeats` (release build, no debug layer): 3 repeats x 20 s of the default params
/// (1920x1080, detail 1536, 2 objects, 1024 MiB of texels, 2 rays), pixel/s = sum(ops) / sum(iteration wall
/// seconds), the engine's formula; the repeats were 3.552e8, 3.513e8 and 3.553e8 (mean 3.539e8, spread 1.14 %).
/// Value as measured.
///
/// bench.* rows (the parts no workload row covers): measured 2026-12-11 on the reference system as the user runs it
/// (same tune as above), as the 3-repeat mean of one `stressbench bench` run each; values as measured. bench.cpu
/// `single` is the cpu.clock cycle workload on one worker; bench.storage `seq_write` and `rand_write` are the
/// storage.throughput and storage.responsiveness write kernels on the default folder (temp), the same files and block
/// sizes as the read rows. Their params are "{}": the benchmark fixes the settings.
pub static REFERENCES: &[Reference] = &[
    Reference {
        workload_id: "cpu.heat",
        version: "1.0.0",
        variant: "",
        ops_per_sec: 5.632e11,
        params_json: r#"{"isa":"auto","rounds":1400,"size_log2":13}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "cpu.clock",
        version: "1.0.0",
        variant: "hash",
        ops_per_sec: 3.318e10,
        params_json: r#"{"chase_hops":2000000,"chase_size_kib":8192,"hash_buffer_kib":256,"hash_rounds":1500,"method":"hash","mix_steps":3700000,"sort_elements":65536,"sort_rounds":110}"#,
        ignore_params: CLOCK_IGNORE_HASH,
    },
    Reference {
        workload_id: "cpu.clock",
        version: "1.0.0",
        variant: "mix",
        ops_per_sec: 8.803e9,
        params_json: r#"{"chase_hops":2000000,"chase_size_kib":8192,"hash_buffer_kib":256,"hash_rounds":1500,"method":"mix","mix_steps":3700000,"sort_elements":65536,"sort_rounds":110}"#,
        ignore_params: CLOCK_IGNORE_MIX,
    },
    Reference {
        workload_id: "cpu.clock",
        version: "1.0.0",
        variant: "sort",
        ops_per_sec: 2.640e9,
        params_json: r#"{"chase_hops":2000000,"chase_size_kib":8192,"hash_buffer_kib":256,"hash_rounds":1500,"method":"sort","mix_steps":3700000,"sort_elements":65536,"sort_rounds":110}"#,
        ignore_params: CLOCK_IGNORE_SORT,
    },
    Reference {
        workload_id: "cpu.clock",
        version: "1.0.0",
        variant: "chase",
        ops_per_sec: 9.080e8,
        params_json: r#"{"chase_hops":2000000,"chase_size_kib":8192,"hash_buffer_kib":256,"hash_rounds":1500,"method":"chase","mix_steps":3700000,"sort_elements":65536,"sort_rounds":110}"#,
        ignore_params: CLOCK_IGNORE_CHASE,
    },
    Reference {
        workload_id: "cpu.clock",
        version: "1.0.0",
        variant: "cycle",
        ops_per_sec: 3.300e10,
        params_json: r#"{"chase_hops":2000000,"chase_size_kib":8192,"hash_buffer_kib":256,"hash_rounds":1500,"method":"cycle","mix_steps":3700000,"sort_elements":65536,"sort_rounds":110}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "cpu.memory",
        version: "1.0.0",
        variant: "",
        ops_per_sec: 7.340e7,
        params_json: r#"{"records":65536,"size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.bandwidth",
        version: "1.1.0",
        variant: "read",
        ops_per_sec: 7.839e4,
        params_json: r#"{"kernel":"read","numa":"auto","pages":"auto","passes":4,"size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.bandwidth",
        version: "1.1.0",
        variant: "write",
        ops_per_sec: 4.152e4,
        params_json: r#"{"kernel":"write","numa":"auto","pages":"auto","passes":4,"size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.bandwidth",
        version: "1.1.0",
        variant: "copy",
        ops_per_sec: 9.119e4,
        params_json: r#"{"kernel":"copy","numa":"auto","pages":"auto","passes":4,"size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.bandwidth",
        version: "1.1.0",
        variant: "write_nt",
        ops_per_sec: 9.907e4,
        params_json: r#"{"kernel":"write_nt","numa":"auto","pages":"auto","passes":4,"size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.bandwidth",
        version: "1.1.0",
        variant: "copy_nt",
        ops_per_sec: 9.193e4,
        params_json: r#"{"kernel":"copy_nt","numa":"auto","pages":"auto","passes":4,"size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "mem.latency",
        version: "1.1.0",
        variant: "",
        ops_per_sec: 3.607e8,
        params_json: r#"{"hops":1000000,"numa":"auto","pages":"auto","size_mib":256}"#,
        ignore_params: &[],
    },
    Reference {
        workload_id: "gpu.compute",
        version: "0.3.0",
        variant: "fp32",
        ops_per_sec: 4.013e13,
        params_json: r#"{"device":-1,"elements":4194304,"inner_iters":1024,"math":"fp32","target_ms":50}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.compute",
        version: "0.3.0",
        variant: "fp16",
        ops_per_sec: 4.813e13,
        params_json: r#"{"device":-1,"elements":4194304,"inner_iters":1024,"math":"fp16","target_ms":50}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.compute",
        version: "0.3.0",
        variant: "int32",
        ops_per_sec: 4.540e13,
        params_json: r#"{"device":-1,"elements":4194304,"inner_iters":1024,"math":"int32","target_ms":50}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.raster",
        version: "0.2.0",
        variant: "d3d12",
        ops_per_sec: 4.533e8,
        params_json: r#"{"api":"d3d12","detail":48,"device":-1,"height":1080,"objects":1024,"shade_iters":300,"target_ms":100,"visible":false,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.raster",
        version: "0.2.0",
        variant: "vulkan",
        ops_per_sec: 4.434e8,
        params_json: r#"{"api":"vulkan","detail":48,"device":-1,"height":1080,"objects":1024,"shade_iters":300,"target_ms":100,"visible":false,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.ray",
        version: "0.2.0",
        variant: "d3d12",
        ops_per_sec: 9.989e9,
        params_json: r#"{"api":"d3d12","detail":64,"device":-1,"height":1080,"objects":4096,"rays":15,"target_ms":100,"visible":false,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.ray",
        version: "0.2.0",
        variant: "vulkan",
        ops_per_sec: 1.628e10,
        params_json: r#"{"api":"vulkan","detail":64,"device":-1,"height":1080,"objects":4096,"rays":15,"target_ms":100,"visible":false,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.bandwidth",
        version: "0.1.0",
        variant: "",
        ops_per_sec: 9.404e5,
        params_json: r#"{"device":-1,"size_mib":0}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "gpu.mixed",
        version: "0.1.0",
        variant: "",
        ops_per_sec: 3.539e8,
        params_json: r#"{"detail":1536,"device":-1,"height":1080,"objects":2,"rays":2,"shade_iters":64,"target_ms":100,"texture_mib":1024,"width":1920}"#,
        ignore_params: GPU_IGNORE,
    },
    Reference {
        workload_id: "storage.throughput",
        version: "0.1.0",
        variant: "",
        ops_per_sec: 7.075e3,
        params_json: r#"{"block_kib":1024,"check":"full","dir":"","file_mib":1024,"kernel":"read","qd":8,"write_through":false}"#,
        ignore_params: STORAGE_IGNORE,
    },
    Reference {
        workload_id: "storage.responsiveness",
        version: "0.1.0",
        variant: "",
        ops_per_sec: 2.010e5,
        params_json: r#"{"block_kib":4,"check":"full","dir":"","file_mib":1024,"kernel":"read","ops":65536,"qd":32,"read_pct":70,"write_through":false}"#,
        ignore_params: STORAGE_IGNORE,
    },
    Reference {
        workload_id: "bench.cpu",
        version: "1.0.0",
        variant: "single",
        ops_per_sec: 2.202e9,
        params_json: "{}",
        ignore_params: &[],
    },
    Reference {
        workload_id: "bench.storage",
        version: "1.0.0",
        variant: "seq_write",
        ops_per_sec: 6.401e3,
        params_json: "{}",
        ignore_params: &[],
    },
    Reference {
        workload_id: "bench.storage",
        version: "1.0.0",
        variant: "rand_write",
        ops_per_sec: 1.665e5,
        params_json: "{}",
        ignore_params: &[],
    },
];

/// Workloads that are tests or stressors, never scored.
pub const NOT_BENCHMARKS: &[&str] =
    &["mem.stability", "gpu.vram", "gpu.heat", "gpu.pcie", "storage.sustained", "sys.power"];

/// Mirror of a built-in descriptor's variant selector (params_schema "x-variant"); scoring runs at read time
/// without descriptors. The cli test `every_builtin_benchmark_has_a_current_reference` checks it equals the
/// descriptor's declaration.
#[derive(Debug, Clone, Copy)]
pub struct VariantSelector {
    /// Workload id that declares the selector.
    pub workload_id: &'static str,
    /// Name of the selector param.
    pub param: &'static str,
    /// The default variant (`default_params[param]`).
    pub default: &'static str,
    /// Every declared variant with its ops unit, in the descriptor's enum order.
    pub variants: &'static [(&'static str, &'static str)],
}

impl VariantSelector {
    /// The ops unit of `variant`; None when it is not declared.
    pub fn unit(&self, variant: &str) -> Option<&'static str> {
        self.variants.iter().find(|(v, _)| *v == variant).map(|(_, u)| *u)
    }
}

/// Built-in workloads that declare a variant selector: gpu.compute (`math`), gpu.raster and gpu.ray (`api`).
pub static VARIANT_SELECTORS: &[VariantSelector] = &[
    // cpu.clock (`method`) and mem.bandwidth (`kernel`):
    VariantSelector {
        workload_id: "cpu.clock",
        param: "method",
        default: "cycle",
        variants: &[
            ("hash", "words"),
            ("mix", "lane-steps"),
            ("sort", "elements"),
            ("chase", "loads"),
            ("cycle", "hash-words"),
        ],
    },
    VariantSelector {
        workload_id: "mem.bandwidth",
        param: "kernel",
        default: "read",
        variants: &[("read", "MiB"), ("write", "MiB"), ("copy", "MiB"), ("write_nt", "MiB"), ("copy_nt", "MiB")],
    },
    VariantSelector {
        workload_id: "gpu.compute",
        param: "math",
        default: "fp32",
        variants: &[("fp32", "FLOP"), ("fp16", "FLOP"), ("int32", "IOP")],
    },
    VariantSelector {
        workload_id: "gpu.raster",
        param: "api",
        default: "d3d12",
        variants: &[("d3d12", "pixel"), ("vulkan", "pixel")],
    },
    VariantSelector {
        workload_id: "gpu.ray",
        param: "api",
        default: "d3d12",
        variants: &[("d3d12", "ray"), ("vulkan", "ray")],
    },
];

/// The mirrored selector of a workload, if it declares one.
pub fn selector(workload_id: &str) -> Option<&'static VariantSelector> {
    VARIANT_SELECTORS.iter().find(|s| s.workload_id == workload_id)
}

/// How a run's reference was found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RefLookup {
    /// The row for exactly this id, version and variant ("" for a workload without a selector).
    Exact(&'static Reference),
    /// The run's variant has no row (or is unknown); the default variant's row, which is in the same unit.
    DefaultVariant(&'static Reference),
    /// No usable reference.
    Missing,
}

/// The reference of a run: `variant` is the run's selector value, None when it is unknown (params missing or
/// unparsable); it is ignored for a workload without a selector.
pub fn lookup(workload_id: &str, version: &str, variant: Option<&str>) -> RefLookup {
    lookup_in(REFERENCES, VARIANT_SELECTORS, workload_id, version, variant)
}

/// `lookup` over explicit tables (tests use test-only tables). First matching rule wins:
/// a workload without a selector uses its row with variant ""; with a selector, the run's variant row, else the
/// default variant's row when the run's variant is declared and has the default's unit; with an unknown variant, the
/// default variant's row when every declared variant has the default's unit. Never a reference in another unit.
pub fn lookup_in(
    refs: &'static [Reference],
    selectors: &'static [VariantSelector],
    workload_id: &str,
    version: &str,
    variant: Option<&str>,
) -> RefLookup {
    let row = |variant: &str| {
        refs.iter().find(|r| r.workload_id == workload_id && r.version == version && r.variant == variant)
    };
    let Some(sel) = selectors.iter().find(|s| s.workload_id == workload_id) else {
        return row("").map_or(RefLookup::Missing, RefLookup::Exact);
    };
    let default_unit = sel.unit(sel.default);
    match variant {
        Some(v) => {
            if let Some(r) = row(v) {
                return RefLookup::Exact(r);
            }
            let same_unit = v != sel.default && sel.unit(v).is_some() && sel.unit(v) == default_unit;
            match row(sel.default) {
                Some(r) if same_unit => RefLookup::DefaultVariant(r),
                _ => RefLookup::Missing,
            }
        }
        None => {
            let all_same = default_unit.is_some() && sel.variants.iter().all(|(_, u)| Some(*u) == default_unit);
            match row(sel.default) {
                Some(r) if all_same => RefLookup::DefaultVariant(r),
                _ => RefLookup::Missing,
            }
        }
    }
}

/// The row for exactly (id, version, variant).
pub fn reference_variant(workload_id: &str, version: &str, variant: &str) -> Option<&'static Reference> {
    REFERENCES.iter().find(|r| r.workload_id == workload_id && r.version == version && r.variant == variant)
}

/// The reference for exactly this workload id and version of a workload without a selector
/// (`reference_variant(id, version, "")`).
pub fn reference(workload_id: &str, version: &str) -> Option<&'static Reference> {
    reference_variant(workload_id, version, "")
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
        let r = reference("cpu.heat", "1.0.0").unwrap();
        assert_eq!(r.workload_id, "cpu.heat");
        assert!(reference("cpu.heat", "1.0.1").is_none());
        assert!(reference("cpu.heat", "").is_none());
        assert!(reference("cpu.nope", "1.0.0").is_none());
        assert!(has_any_reference("cpu.heat"));
        assert!(!has_any_reference("cpu.nope"));
        for id in ["gpu.raster", "gpu.ray", "gpu.compute"] {
            assert!(has_any_reference(id), "{id}");
        }
    }

    #[test]
    fn gpu_lineup_references() {
        // Raster and ray: every api resolves to its own 0.2.0 row; an unknown api falls back to the d3d12 row (both
        // apis share one unit); the retired 0.1.0 has no row.
        for (id, unit) in [("gpu.raster", "pixel"), ("gpu.ray", "ray")] {
            for api in ["d3d12", "vulkan"] {
                let want = reference_variant(id, "0.2.0", api).expect(api);
                assert_eq!(lookup(id, "0.2.0", Some(api)), RefLookup::Exact(want), "{id} {api}");
                assert_eq!(lookup(id, "0.1.0", Some(api)), RefLookup::Missing, "{id} 0.1.0 {api}");
            }
            let d3d12 = reference_variant(id, "0.2.0", "d3d12").expect("d3d12");
            assert_eq!(lookup(id, "0.2.0", None), RefLookup::DefaultVariant(d3d12), "{id}");
            assert_eq!(lookup(id, "0.1.0", None), RefLookup::Missing, "{id}");
            let sel = selector(id).expect("selector");
            assert_eq!((sel.param, sel.default), ("api", "d3d12"));
            assert_eq!((sel.unit("d3d12"), sel.unit("vulkan")), (Some(unit), Some(unit)));
        }
        // gpu.compute: every math resolves to its own row, in its own unit.
        let sel = selector("gpu.compute").expect("selector");
        assert_eq!((sel.param, sel.default), ("math", "fp32"));
        for (variant, unit, ops) in [("fp32", "FLOP", 4.013e13), ("fp16", "FLOP", 4.813e13), ("int32", "IOP", 4.540e13)] {
            let want = reference_variant("gpu.compute", "0.3.0", variant).expect(variant);
            assert_eq!(lookup("gpu.compute", "0.3.0", Some(variant)), RefLookup::Exact(want), "{variant}");
            assert_eq!(sel.unit(variant), Some(unit), "{variant}");
            assert_eq!(want.ops_per_sec, ops, "{variant}");
        }
        // An unknown math, or an unknown variant, has no row to borrow (units differ across the variants).
        assert_eq!(lookup("gpu.compute", "0.3.0", None), RefLookup::Missing);
        assert_eq!(lookup("gpu.compute", "0.3.0", Some("bf16")), RefLookup::Missing);
        // A stale version never matches.
        assert_eq!(lookup("gpu.compute", "0.2.0", Some("fp32")), RefLookup::Missing);
        // The removed ids have no row.
        for old in ["gpu.fp32", "gpu.fp16", "gpu.int", "gpu.raster.d3d12", "gpu.rt.d3d12"] {
            assert!(!has_any_reference(old), "{old}");
        }
    }

    #[test]
    fn cpu_clock_and_mem_bandwidth_lookups() {
        // Each cpu.clock method, cycle included, has its own row in its own unit; an unknown method has none.
        let sel = selector("cpu.clock").expect("selector");
        assert_eq!((sel.param, sel.default), ("method", "cycle"));
        for (variant, unit, ops) in [
            ("hash", "words", 3.318e10),
            ("mix", "lane-steps", 8.803e9),
            ("sort", "elements", 2.640e9),
            ("chase", "loads", 9.080e8),
        ] {
            let want = reference_variant("cpu.clock", "1.0.0", variant).expect(variant);
            assert_eq!(lookup("cpu.clock", "1.0.0", Some(variant)), RefLookup::Exact(want), "{variant}");
            assert_eq!((sel.unit(variant), want.ops_per_sec), (Some(unit), ops), "{variant}");
            assert!(!want.ignore_params.contains(&"method"), "{variant}");
        }
        assert_eq!(sel.unit("cycle"), Some("hash-words"));
        let cycle = reference_variant("cpu.clock", "1.0.0", "cycle").expect("cycle");
        assert_eq!(lookup("cpu.clock", "1.0.0", Some("cycle")), RefLookup::Exact(cycle));
        assert_eq!(cycle.ops_per_sec, 3.300e10);
        assert!(cycle.ignore_params.is_empty()); // cycle runs all four methods, so every param counts
        // An unknown method has no row to borrow: the units differ across the methods.
        assert_eq!(lookup("cpu.clock", "1.0.0", None), RefLookup::Missing);
        assert_eq!(lookup("cpu.clock", "1.0.0", Some("fft")), RefLookup::Missing);
        assert_eq!(lookup("cpu.clock", "0.9.0", Some("hash")), RefLookup::Missing);
        // The mix and sort cycle weights are the reference ops/s of hash divided by each method's (see workloads-cpu).
        // The chase weight there (35.82) is a back-to-back hash/chase ratio, within 2% of this row ratio.
        for (variant, weight) in [("mix", 3.769), ("sort", 12.568), ("chase", 36.542)] {
            let r = reference_variant("cpu.clock", "1.0.0", variant).expect(variant);
            let w = reference_variant("cpu.clock", "1.0.0", "hash").expect("hash").ops_per_sec / r.ops_per_sec;
            assert!((w - weight).abs() < 0.001, "{variant}: {w}");
        }
        // mem.bandwidth: every kernel has its own row; an unknown kernel falls back to read (all share MiB).
        let sel = selector("mem.bandwidth").expect("selector");
        assert_eq!((sel.param, sel.default), ("kernel", "read"));
        let read = reference_variant("mem.bandwidth", "1.1.0", "read").expect("read");
        for k in ["read", "write", "copy", "write_nt", "copy_nt"] {
            let want = reference_variant("mem.bandwidth", "1.1.0", k).expect(k);
            assert_eq!(lookup("mem.bandwidth", "1.1.0", Some(k)), RefLookup::Exact(want), "{k}");
        }
        assert_eq!(lookup("mem.bandwidth", "1.1.0", None), RefLookup::DefaultVariant(read));
        assert_eq!(lookup("mem.bandwidth", "1.1.0", Some("nope")), RefLookup::Missing);
        // The removed ids have no row.
        for tail in ["integer-hash", "int-mix", "sort", "cache-latency"] {
            let old = format!("cpu.{tail}"); // built from parts: the old ids never appear as literals
            assert!(!has_any_reference(&old), "{old}");
        }
    }

    #[test]
    fn score_is_linear_and_ten_thousand_at_reference() {
        let r = reference("cpu.heat", "1.0.0").unwrap();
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
        // (id, version, variant) triples are unique.
        for (i, a) in REFERENCES.iter().enumerate() {
            for b in &REFERENCES[i + 1..] {
                let same = a.workload_id == b.workload_id && a.version == b.version && a.variant == b.variant;
                assert!(!same, "duplicate {} v{} variant {:?}", a.workload_id, a.version, a.variant);
            }
        }
        // A row of a benchmark id (`bench.*`) names one of the benchmark's part keys, at the benchmark's version and
        // with no params to compare.
        for r in REFERENCES.iter().filter(|r| crate::bench::is_benchmark(r.workload_id)) {
            let def = crate::bench::bench_def(r.workload_id).unwrap_or_else(|| panic!("{} is not a benchmark", r.workload_id));
            assert_eq!(r.version, def.version, "{} row version", r.workload_id);
            assert!(def.parts.iter().any(|p| p.key == r.variant), "{} has no part {:?}", r.workload_id, r.variant);
            assert_eq!(r.params_json, "{}", "{} {}", r.workload_id, r.variant);
            assert!(r.ignore_params.is_empty(), "{} {}", r.workload_id, r.variant);
        }
        // A row names a variant exactly when its workload declares a selector, and the variant is a declared one.
        for r in REFERENCES.iter().filter(|r| !crate::bench::is_benchmark(r.workload_id)) {
            match selector(r.workload_id) {
                None => assert_eq!(r.variant, "", "{} declares no selector but its row has a variant", r.workload_id),
                Some(sel) => {
                    let declared = sel.unit(r.variant).is_some();
                    assert!(declared, "{} row variant {:?} is not declared", r.workload_id, r.variant);
                    assert!(
                        !r.ignore_params.contains(&sel.param),
                        "{} ignores its selector param {}",
                        r.workload_id,
                        sel.param
                    );
                }
            }
        }
        for (i, s) in VARIANT_SELECTORS.iter().enumerate() {
            let unique = VARIANT_SELECTORS[i + 1..].iter().all(|o| o.workload_id != s.workload_id);
            assert!(unique, "duplicate {}", s.workload_id);
            assert!(!s.param.is_empty(), "{} param", s.workload_id);
            assert!(s.unit(s.default).is_some(), "{} default is not a declared variant", s.workload_id);
            assert!(!s.variants.is_empty(), "{} variants", s.workload_id);
            for (j, (v, _)) in s.variants.iter().enumerate() {
                assert!(s.variants[j + 1..].iter().all(|(o, _)| o != v), "{} lists variant {v} twice", s.workload_id);
            }
        }
    }

    static TEST_SELECTORS: &[VariantSelector] = &[
        VariantSelector {
            workload_id: "x.variant",
            param: "math",
            default: "fp32",
            variants: &[("fp32", "FLOP"), ("fp16", "FLOP"), ("bf16", "FLOP"), ("int32", "IOP")],
        },
        VariantSelector {
            workload_id: "x.same",
            param: "api",
            default: "d3d12",
            variants: &[("d3d12", "frames"), ("vulkan", "frames")],
        },
    ];

    const fn test_row(id: &'static str, variant: &'static str, ops_per_sec: f64) -> Reference {
        Reference { workload_id: id, version: "1.0.0", variant, ops_per_sec, params_json: "{}", ignore_params: &[] }
    }

    static TEST_REFS: &[Reference] = &[
        test_row("x.variant", "fp32", 1.0e12),
        test_row("x.variant", "fp16", 2.0e12),
        test_row("x.same", "d3d12", 1.0e3),
        test_row("cpu.plain", "", 5.0),
    ];

    fn test_lookup(id: &str, version: &str, variant: Option<&str>) -> RefLookup {
        lookup_in(TEST_REFS, TEST_SELECTORS, id, version, variant)
    }

    fn test_row_of(id: &str, variant: &str) -> &'static Reference {
        TEST_REFS.iter().find(|r| r.workload_id == id && r.variant == variant).unwrap()
    }

    #[test]
    fn variant_lookup_exact_hit() {
        assert_eq!(test_lookup("x.variant", "1.0.0", Some("fp16")), RefLookup::Exact(test_row_of("x.variant", "fp16")));
        assert_eq!(test_lookup("x.variant", "1.0.0", Some("fp32")), RefLookup::Exact(test_row_of("x.variant", "fp32")));
        assert_eq!(test_lookup("x.variant", "9.9.9", Some("fp32")), RefLookup::Missing);
    }

    #[test]
    fn variant_lookup_same_unit_falls_back_to_default() {
        assert_eq!(
            test_lookup("x.variant", "1.0.0", Some("bf16")),
            RefLookup::DefaultVariant(test_row_of("x.variant", "fp32"))
        );
        assert_eq!(
            test_lookup("x.same", "1.0.0", Some("vulkan")),
            RefLookup::DefaultVariant(test_row_of("x.same", "d3d12"))
        );
    }

    #[test]
    fn variant_lookup_different_unit_has_no_reference() {
        assert_eq!(test_lookup("x.variant", "1.0.0", Some("int32")), RefLookup::Missing);
        // Not a declared variant: no unit, so no reference.
        assert_eq!(test_lookup("x.variant", "1.0.0", Some("fp64")), RefLookup::Missing);
        assert_eq!(test_lookup("x.same", "1.0.0", Some("metal")), RefLookup::Missing);
    }

    #[test]
    fn variant_lookup_unknown_variant() {
        // Units differ across variants: an unknown variant cannot be scored.
        assert_eq!(test_lookup("x.variant", "1.0.0", None), RefLookup::Missing);
        // Every variant shares the default's unit: the default row applies.
        assert_eq!(test_lookup("x.same", "1.0.0", None), RefLookup::DefaultVariant(test_row_of("x.same", "d3d12")));
    }

    #[test]
    fn variant_lookup_without_selector_is_unchanged() {
        let want = reference("cpu.heat", "1.0.0").unwrap();
        assert_eq!(lookup("cpu.heat", "1.0.0", Some("anything")), RefLookup::Exact(want));
        assert_eq!(lookup("cpu.heat", "1.0.0", None), RefLookup::Exact(want));
        assert_eq!(lookup("cpu.heat", "9.9.9", Some("anything")), RefLookup::Missing);
        assert_eq!(test_lookup("cpu.plain", "1.0.0", Some("fp32")), RefLookup::Exact(test_row_of("cpu.plain", "")));
        // reference() only sees rows without a variant.
        assert!(reference("cpu.heat", "1.0.0").is_some());
        assert!(reference_variant("cpu.heat", "1.0.0", "fp32").is_none());
    }

    #[test]
    fn reference_system_is_one_line() {
        assert!(!REFERENCE_SYSTEM.is_empty() && !REFERENCE_SYSTEM.contains('\n'));
        assert!(SCORE_HELP.contains("10,000"));
        assert!(SCORE_HELP.contains("relative to a fixed reference system"));
        assert!(SCORE_HELP.contains("running the workload at its default settings"), "{SCORE_HELP}");
    }
}
