//! The four fixed benchmarks (`bench.cpu`, `bench.memory`, `bench.gpu`, `bench.storage`): which existing workload
//! kernels each runs, in which order, with which settings. Pure data; the composite workload that runs a definition
//! lives in `workloads-sys` and the scoring in `store::score`. This table is the single source of both.

/// Measured window of one part, in seconds.
pub const PART_SECS: u64 = 20;
/// Repeats of a benchmark run.
pub const BENCH_REPEATS: u32 = 3;
/// Per part: its measured window plus preparation, verification and teardown. The run duration of a benchmark is the
/// sum over its parts, a cap rather than a target: a pass ends when its last part is done.
pub const PART_ALLOWANCE_SECS: u64 = 60;

/// How many workers run a part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PartThreads {
    /// Every worker of the run (a workload that runs one worker anyway, such as a GPU or storage one, stays at one).
    All,
    /// One worker; the others idle through the part.
    Single,
}

/// One part of a benchmark: an existing workload run with fixed settings for `PART_SECS`.
#[derive(Debug, Clone, Copy)]
pub struct BenchPart {
    /// Stable id of the part, also the `PartSummary.part` label.
    pub key: &'static str,
    /// Display name.
    pub name: &'static str,
    /// Sub-workload that runs.
    pub workload_id: &'static str,
    /// Its `Descriptor.version` this benchmark was defined with.
    pub version: &'static str,
    /// JSON object merged over the sub-workload's default params ("{}" = defaults).
    pub params_json: &'static str,
    /// Workers that run the part.
    pub threads: PartThreads,
    /// Throughput unit of the part (what `Descriptor::ops_unit_for` gives for those params).
    pub unit: &'static str,
    /// (workload_id, version, variant) of the row in `analysis::score::REFERENCES` the part is scored against.
    pub reference: (&'static str, &'static str, &'static str),
    /// One line: why this part is in the mix (shown in the docs).
    pub reason: &'static str,
}

/// A headline score of a benchmark: the geometric mean of the scores of a group of its parts.
#[derive(Debug, Clone, Copy)]
pub struct BenchGroup {
    /// Stable id of the group.
    pub key: &'static str,
    /// Display name.
    pub name: &'static str,
    /// Keys of the parts in the group.
    pub parts: &'static [&'static str],
    /// Whether this headline counts in the overall score. A headline outside it is scored and shown on its own;
    /// a run without its parts keeps its overall score, so such a headline can be added without a version bump.
    pub in_overall: bool,
}

/// A benchmark.
#[derive(Debug, Clone, Copy)]
pub struct BenchDef {
    /// Workload id, "bench.<x>".
    pub id: &'static str,
    /// Display name.
    pub name: &'static str,
    /// Version; bump when the parts that count in the overall score or their settings change (adding a headline
    /// outside the overall needs no bump).
    pub version: &'static str,
    /// One-sentence tooltip.
    pub description: &'static str,
    /// The parts, in run order.
    pub parts: &'static [BenchPart],
    /// The headline scores, in display order; every part is in exactly one group.
    pub groups: &'static [BenchGroup],
    /// The one run param the benchmark takes and hands to every sub-workload: "device" (gpu) or "dir" (storage).
    pub forward_param: Option<&'static str>,
}

#[allow(clippy::too_many_arguments)]
const fn part(
    key: &'static str,
    name: &'static str,
    workload_id: &'static str,
    version: &'static str,
    params_json: &'static str,
    threads: PartThreads,
    unit: &'static str,
    reference: (&'static str, &'static str, &'static str),
    reason: &'static str,
) -> BenchPart {
    BenchPart { key, name, workload_id, version, params_json, threads, unit, reference, reason }
}

const CPU_PARTS: &[BenchPart] = &[
    part(
        "single", "Single thread", "cpu.clock", "1.0.0", "{}", PartThreads::Single, "hash-words",
        ("bench.cpu", "1.0.0", "single"),
        "One core at its highest clock: how fast a single thread runs, the load most programs put on a CPU.",
    ),
    part(
        "integer", "Integer", "cpu.clock", "1.0.0", "{}", PartThreads::All, "hash-words",
        ("cpu.clock", "1.0.0", "cycle"),
        "Every core on hashing, sorting and pointer chasing: multi-core integer and branch-heavy throughput.",
    ),
    part(
        "vector", "Vector", "cpu.heat", "1.0.0", "{}", PartThreads::All, "flop", ("cpu.heat", "1.0.0", ""),
        "Every core on wide floating-point SIMD math: peak vector throughput and how the clocks hold under power limits.",
    ),
    part(
        "memory", "Memory", "cpu.memory", "1.0.0", "{}", PartThreads::All, "records", ("cpu.memory", "1.0.0", ""),
        "Every core working through a large in-memory dataset: how the caches and RAM feed the cores under CPU load.",
    ),
];

const MEMORY_PARTS: &[BenchPart] = &[
    part(
        "read", "Read", "mem.bandwidth", "1.1.0", r#"{"kernel":"read"}"#, PartThreads::All, "MiB",
        ("mem.bandwidth", "1.1.0", "read"),
        "Streaming reads from RAM: how fast the memory delivers data to the cores.",
    ),
    part(
        "write", "Write", "mem.bandwidth", "1.1.0", r#"{"kernel":"write"}"#, PartThreads::All, "MiB",
        ("mem.bandwidth", "1.1.0", "write"),
        "Streaming writes to RAM: how fast the cores can fill memory.",
    ),
    part(
        "copy", "Copy", "mem.bandwidth", "1.1.0", r#"{"kernel":"copy"}"#, PartThreads::All, "MiB",
        ("mem.bandwidth", "1.1.0", "copy"),
        "Reads and writes at once: the mixed traffic of moving blocks of data around in RAM.",
    ),
    part(
        "latency", "Latency", "mem.latency", "1.1.0", "{}", PartThreads::All, "loads", ("mem.latency", "1.1.0", ""),
        "Dependent random reads: how long the cores wait for a single value from RAM.",
    ),
];

const GPU_PARTS: &[BenchPart] = &[
    part(
        "compute", "Compute", "gpu.compute", "0.3.0", r#"{"math":"fp32"}"#, PartThreads::All, "FLOP",
        ("gpu.compute", "0.3.0", "fp32"),
        "Single-precision shader math with no graphics work: the raw arithmetic throughput of the GPU.",
    ),
    part(
        "raster", "Raster", "gpu.raster", "0.2.0", r#"{"api":"d3d12"}"#, PartThreads::All, "pixel",
        ("gpu.raster", "0.2.0", "d3d12"),
        "A game-like DirectX 12 scene drawn with the 3D pipeline: how fast the GPU renders conventional graphics.",
    ),
    part(
        "ray", "Ray tracing", "gpu.ray", "0.2.0", r#"{"api":"d3d12"}"#, PartThreads::All, "ray",
        ("gpu.ray", "0.2.0", "d3d12"),
        "A DirectX 12 ray-traced scene: how fast the GPU's ray-tracing units trace rays.",
    ),
    part(
        "vram", "VRAM bandwidth", "gpu.bandwidth", "0.1.0", "{}", PartThreads::All, "MiB",
        ("gpu.bandwidth", "0.1.0", ""),
        "A large block of VRAM read and written in place: how fast the GPU's memory moves data.",
    ),
    part(
        "mixed", "3D mixed", "gpu.mixed", "0.1.0", "{}", PartThreads::All, "pixel", ("gpu.mixed", "0.1.0", ""),
        "A 3D scene drawn and ray traced from over 1 GiB of data: how fast the GPU renders with its memory loaded.",
    ),
];

const STORAGE_PARTS: &[BenchPart] = &[
    part(
        "seq_read", "Sequential read", "storage.throughput", "0.1.0", "{}", PartThreads::All, "MiB",
        ("storage.throughput", "0.1.0", ""),
        "Large sequential reads: the speed of copying big files off the drive.",
    ),
    part(
        "rand_read", "Random read", "storage.responsiveness", "0.1.0", "{}", PartThreads::All, "IO",
        ("storage.responsiveness", "0.1.0", ""),
        "Small random reads at a deep queue: the I/O rate behind loading programs and games.",
    ),
    part(
        "seq_write", "Sequential write", "storage.throughput", "0.1.0", r#"{"kernel":"write"}"#, PartThreads::All, "MiB",
        ("bench.storage", "1.0.0", "seq_write"),
        "Large sequential writes: the speed of saving big files to the drive.",
    ),
    part(
        "rand_write", "Random write", "storage.responsiveness", "0.1.0", r#"{"kernel":"write"}"#, PartThreads::All, "IO",
        ("bench.storage", "1.0.0", "rand_write"),
        "Small random writes at a deep queue: the I/O rate of databases, logs and installers.",
    ),
];

const fn group(key: &'static str, name: &'static str, parts: &'static [&'static str]) -> BenchGroup {
    BenchGroup { key, name, parts, in_overall: true }
}

/// A headline outside the overall score (`BenchGroup::in_overall` false).
const fn extra_group(key: &'static str, name: &'static str, parts: &'static [&'static str]) -> BenchGroup {
    BenchGroup { key, name, parts, in_overall: false }
}

const CPU_GROUPS: &[BenchGroup] =
    &[group("single", "Single-thread", &["single"]), group("multi", "Multi-thread", &["integer", "vector", "memory"])];
const MEMORY_GROUPS: &[BenchGroup] =
    &[group("bandwidth", "Bandwidth", &["read", "write", "copy"]), group("latency", "Latency", &["latency"])];
const GPU_GROUPS: &[BenchGroup] = &[
    group("compute", "Compute", &["compute"]),
    group("raster", "Raster", &["raster"]),
    group("ray", "Ray tracing", &["ray"]),
    extra_group("vram", "VRAM", &["vram"]),
    extra_group("mixed", "3D mixed", &["mixed"]),
];
const STORAGE_GROUPS: &[BenchGroup] = &[
    group("sequential", "Sequential", &["seq_read", "seq_write"]),
    group("random", "Random", &["rand_read", "rand_write"]),
];

/// The four benchmarks, in the order cpu, memory, gpu, storage.
pub static BENCHMARKS: &[BenchDef] = &[
    BenchDef {
        id: "bench.cpu",
        name: "CPU",
        version: "1.0.0",
        description: "Single-thread, integer, vector and memory loads in turn to rate the whole CPU.",
        parts: CPU_PARTS,
        groups: CPU_GROUPS,
        forward_param: None,
    },
    BenchDef {
        id: "bench.memory",
        name: "Memory",
        version: "1.0.0",
        description: "Read, write, copy and random-access loads in turn to rate memory speed.",
        parts: MEMORY_PARTS,
        groups: MEMORY_GROUPS,
        forward_param: None,
    },
    BenchDef {
        id: "bench.gpu",
        name: "GPU",
        version: "1.0.0",
        description: "Compute, raster, ray-tracing, VRAM and 3D mixed loads to rate the whole GPU.",
        parts: GPU_PARTS,
        groups: GPU_GROUPS,
        forward_param: Some("device"),
    },
    BenchDef {
        id: "bench.storage",
        name: "Storage",
        version: "1.0.0",
        description: "Sequential and random reads and writes in turn to rate the whole drive.",
        parts: STORAGE_PARTS,
        groups: STORAGE_GROUPS,
        forward_param: Some("dir"),
    },
];

/// The definition of a benchmark id.
pub fn bench_def(workload_id: &str) -> Option<&'static BenchDef> {
    BENCHMARKS.iter().find(|d| d.id == workload_id)
}

/// True for the id of one of the four benchmarks (`BENCHMARKS`); a plugin id that merely starts with "bench." is not
/// one.
pub fn is_benchmark(workload_id: &str) -> bool {
    bench_def(workload_id).is_some()
}

/// The id prefix of the workload family an id belongs to, dot included: "bench.cpu" is "cpu.", "bench.memory" is
/// "mem.", "bench.gpu" is "gpu.", "bench.storage" is "storage."; any other id gives its own prefix ("gpu.raster" is
/// "gpu."), and an id without a dot is returned whole.
pub fn family_prefix(workload_id: &str) -> &str {
    match workload_id {
        "bench.cpu" => "cpu.",
        "bench.memory" => "mem.",
        "bench.gpu" => "gpu.",
        "bench.storage" => "storage.",
        _ => workload_id.split_once('.').map_or(workload_id, |(family, _)| &workload_id[..=family.len()]),
    }
}

/// Run duration of a benchmark: the allowance of every part.
pub fn run_duration_secs(def: &BenchDef) -> u64 {
    def.parts.len() as u64 * PART_ALLOWANCE_SECS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_benchmarks_in_order() {
        let ids: Vec<&str> = BENCHMARKS.iter().map(|d| d.id).collect();
        assert_eq!(ids, ["bench.cpu", "bench.memory", "bench.gpu", "bench.storage"]);
        for d in BENCHMARKS {
            assert!(is_benchmark(d.id));
            assert_eq!(bench_def(d.id).map(|b| b.id), Some(d.id));
            assert!(d.description.chars().count() <= 80 && d.description.ends_with('.'), "{}", d.id);
            let mut keys: Vec<&str> = d.parts.iter().map(|p| p.key).collect();
            keys.sort_unstable();
            keys.dedup();
            assert_eq!(keys.len(), d.parts.len(), "{}: duplicate part key", d.id);
            for p in d.parts {
                let v: serde_json::Value = serde_json::from_str(p.params_json).expect(p.key);
                assert!(v.is_object(), "{}", p.key);
                assert!(!p.reason.is_empty() && !p.reason.contains('\n'), "{}", p.key);
            }
        }
        assert_eq!(bench_def("cpu.heat").map(|b| b.id), None);
        assert!(!is_benchmark("cpu.heat"));
        assert!(!is_benchmark("bench.x"));
        assert!(!is_benchmark("bench."));
    }

    #[test]
    fn groups_cover_every_part_exactly_once() {
        let flat: Vec<String> = BENCHMARKS
            .iter()
            .flat_map(|d| d.groups.iter().map(move |g| format!("{}/{}/{}: {}", d.id, g.key, g.name, g.parts.join(","))))
            .collect();
        assert_eq!(
            flat,
            [
                "bench.cpu/single/Single-thread: single",
                "bench.cpu/multi/Multi-thread: integer,vector,memory",
                "bench.memory/bandwidth/Bandwidth: read,write,copy",
                "bench.memory/latency/Latency: latency",
                "bench.gpu/compute/Compute: compute",
                "bench.gpu/raster/Raster: raster",
                "bench.gpu/ray/Ray tracing: ray",
                "bench.gpu/vram/VRAM: vram",
                "bench.gpu/mixed/3D mixed: mixed",
                "bench.storage/sequential/Sequential: seq_read,seq_write",
                "bench.storage/random/Random: rand_read,rand_write",
            ]
        );
        for d in BENCHMARKS {
            let mut grouped: Vec<&str> = d.groups.iter().flat_map(|g| g.parts.iter().copied()).collect();
            let n = grouped.len();
            grouped.sort_unstable();
            grouped.dedup();
            assert_eq!(grouped.len(), n, "{}: a part is in two groups", d.id);
            let mut parts: Vec<&str> = d.parts.iter().map(|p| p.key).collect();
            parts.sort_unstable();
            assert_eq!(grouped, parts, "{}: groups must cover exactly the parts", d.id);
            let mut keys: Vec<&str> = d.groups.iter().map(|g| g.key).collect();
            keys.sort_unstable();
            keys.dedup();
            assert_eq!(keys.len(), d.groups.len(), "{}: duplicate group key", d.id);
        }
    }

    #[test]
    fn forward_params_and_threads() {
        let fwd: Vec<Option<&str>> = BENCHMARKS.iter().map(|d| d.forward_param).collect();
        assert_eq!(fwd, [None, None, Some("device"), Some("dir")]);
        let single: Vec<(&str, &str)> = BENCHMARKS
            .iter()
            .flat_map(|d| d.parts.iter().filter(|p| p.threads == PartThreads::Single).map(|p| (d.id, p.key)))
            .collect();
        assert_eq!(single, [("bench.cpu", "single")]);
    }

    #[test]
    fn family_prefixes() {
        assert_eq!(family_prefix("bench.cpu"), "cpu.");
        assert_eq!(family_prefix("bench.memory"), "mem.");
        assert_eq!(family_prefix("bench.gpu"), "gpu.");
        assert_eq!(family_prefix("bench.storage"), "storage.");
        assert_eq!(family_prefix("gpu.raster"), "gpu.");
        assert_eq!(family_prefix("cpu.heat"), "cpu.");
        assert_eq!(family_prefix("mem.bandwidth"), "mem.");
        assert_eq!(family_prefix("storage.throughput"), "storage.");
        assert_eq!(family_prefix("sys.power"), "sys.");
        assert_eq!(family_prefix("custom"), "custom");
        assert_eq!(family_prefix("acme.x.y"), "acme.");
    }

    #[test]
    fn durations() {
        assert_eq!(run_duration_secs(&BENCHMARKS[0]), 240);
        assert_eq!(run_duration_secs(&BENCHMARKS[2]), 5 * PART_ALLOWANCE_SECS);
        assert_eq!(run_duration_secs(&BENCHMARKS[2]), 300);
    }

    #[test]
    fn only_the_vram_and_mixed_headlines_of_the_gpu_benchmark_are_outside_the_overall() {
        for d in BENCHMARKS {
            assert!(d.groups.iter().any(|g| g.in_overall), "{}: no headline counts in the overall", d.id);
            let outside: Vec<&str> = d.groups.iter().filter(|g| !g.in_overall).map(|g| g.key).collect();
            let expected: &[&str] = if d.id == "bench.gpu" { &["vram", "mixed"] } else { &[] };
            assert_eq!(outside, expected, "{}", d.id);
        }
        assert_eq!(bench_def("bench.gpu").map(|d| d.version), Some("1.0.0"));
    }
}
