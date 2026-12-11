# Fixed benchmarks

Stressbench ships four fixed benchmarks: `bench.cpu`, `bench.memory`, `bench.gpu` and `bench.storage`. Each runs a
fixed mix of the built-in workloads in one run, one part after the other, and gives one score. They have no options
to tune: the mix, the settings and the order are part of the benchmark, so two runs of the same benchmark version
measure the same thing. Use a workload from [workloads.md](workloads.md) when you want to choose the load yourself.

List them with `stressbench list` (they are a group of their own below the workloads), print the parts of one with
`stressbench describe <id>`, and run one with `stressbench bench <cpu|memory|gpu|storage>`.

## How a benchmark is scored

Each part runs for 20 seconds, and the whole sequence runs three times (three repeats). A part's score is its mean
throughput over the repeats divided by a frozen reference throughput, times 10,000, so a part that matches the
reference scores 10,000. The score of a repeat is the geometric mean of its part scores, and the score of the run is
the mean over the three repeats. The geometric mean means a part that is twice as fast raises the score by the same
factor wherever it sits in the mix, and no single part dominates because of its unit.

The same caveats as for any score apply: a run with verification errors, a run on custom settings and a run whose
parts have no reference are marked as such, and `show` and `report run` print the per-part throughput and score next
to the benchmark's score. The scores compare runs of the same benchmark version on one machine over time. They are not
comparable with the numbers of other benchmark programs.

A benchmark fails as a whole if one of its parts cannot start (for example no DirectX 12 GPU), and the error names
the part. Every part checks its own output as the workloads do.

## CPU

### `bench.cpu` — CPU

Single-thread, integer, vector and memory loads in turn to rate the whole CPU.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `single` | `cpu.clock`, default settings | one | One core at its highest clock: how fast a single thread runs, the load most programs put on a CPU. |
| `integer` | `cpu.clock`, default settings | all cores | Every core on hashing, sorting and pointer chasing: multi-core integer and branch-heavy throughput. |
| `vector` | `cpu.heat`, default settings | all cores | Every core on wide floating-point SIMD math: peak vector throughput and how the clocks hold under power limits. |
| `memory` | `cpu.memory`, default settings | all cores | Every core working through a large in-memory dataset: how the caches and RAM feed the cores under CPU load. |

The parts run in this order. Expected duration: 4 parts x 20 s x 3 repeats = 4 minutes plus preparation, about
4 min 10 s in total. Run it with:

```
stressbench bench cpu
```

## Memory

### `bench.memory` — Memory

Read, write, copy and random-access loads in turn to rate memory speed.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `read` | `mem.bandwidth`, `kernel=read` | all cores | Streaming reads from RAM: how fast the memory delivers data to the cores. |
| `write` | `mem.bandwidth`, `kernel=write` | all cores | Streaming writes to RAM: how fast the cores can fill memory. |
| `copy` | `mem.bandwidth`, `kernel=copy` | all cores | Reads and writes at once: the mixed traffic of moving blocks of data around in RAM. |
| `latency` | `mem.latency`, default settings | all cores | Dependent random reads: how long the cores wait for a single value from RAM. |

The parts run in this order. Expected duration: 4 parts x 20 s x 3 repeats = 4 minutes plus preparation, about
4 min 25 s in total. Run it with:

```
stressbench bench memory
```

## GPU

### `bench.gpu` — GPU

Compute, raster and ray-tracing loads in turn to rate the whole GPU.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `compute` | `gpu.compute`, `math=fp32` | one | Single-precision shader math with no graphics work: the raw arithmetic throughput of the GPU. |
| `raster` | `gpu.raster`, `api=d3d12` | one | A game-like DirectX 12 scene drawn with the 3D pipeline: how fast the GPU renders conventional graphics. |
| `ray` | `gpu.ray`, `api=d3d12` | one | A DirectX 12 ray-traced scene: how fast the ray-tracing units and VRAM trace rays. |

The parts run in this order. Expected duration: 3 parts x 20 s x 3 repeats = 3 minutes plus preparation, about
3 min 5 s in total.

Requirements: a GPU with DirectX 12 and ray-tracing support. Without it the run fails and the error names the part
that could not start. `--device <n>` picks the GPU (0 to 15; the default is the first adapter) and applies to every
part.

```
stressbench bench gpu
```

## Storage

### `bench.storage` — Storage

Sequential and random reads and writes in turn to rate the whole drive.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `seq_read` | `storage.throughput`, default settings | one | Large sequential reads: the speed of copying big files off the drive. |
| `rand_read` | `storage.responsiveness`, default settings | one | Small random reads at a deep queue: the I/O rate behind loading programs and games. |
| `seq_write` | `storage.throughput`, `kernel=write` | one | Large sequential writes: the speed of saving big files to the drive. |
| `rand_write` | `storage.responsiveness`, `kernel=write` | one | Small random writes at a deep queue: the I/O rate of databases, logs and installers. |

The parts run in this order. Expected duration: 4 parts x 20 s x 3 repeats = 4 minutes plus preparation, about
4 min 10 s in total.

Requirements: free space on the drive under test, as for the storage workloads. The write parts write real data to
the chosen drive and the test files are removed afterwards. `--dir <path>` picks the folder (and so the drive); the
default is the temp folder. The result describes the drive, the folder's file system and the
current load on it, so run it on an otherwise idle drive.

```
stressbench bench storage
```
