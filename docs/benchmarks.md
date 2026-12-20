# Fixed benchmarks

Stressbench ships four fixed benchmarks: `bench.cpu`, `bench.memory`, `bench.gpu` and `bench.storage`. Each runs a
fixed mix of the built-in workloads in one run, one part after the other, and gives several headline scores. They have
no options to tune: the mix, the settings and the order are part of the benchmark, so two runs of the same benchmark
version measure the same thing. Use a workload from [workloads.md](workloads.md) when you want to choose the load
yourself.

List them with `stressbench list` (they are a group of their own below the workloads), print the parts of one with
`stressbench describe <id>`, and run one with `stressbench bench <cpu|memory|gpu|storage>`.

## How a benchmark is scored

Each part runs for 20 seconds, and the whole sequence runs three times (three repeats). A part's score is its mean
throughput over the repeats divided by a frozen reference throughput, times 10,000, so a part that matches the
reference scores 10,000.

A benchmark leads with its **headline scores**. Each headline covers a group of parts that belong together (the groups
are listed with each benchmark below). The headline of a repeat is the geometric mean of the scores of its parts, and
the headline of the run is the mean over the three repeats. The geometric mean means a part that is twice as fast
raises the headline by the same factor wherever it sits in the group, and no single part dominates because of its
unit.

The **overall score** comes second. It is the geometric mean of the headline scores of a repeat, averaged over the
repeats, and it exists only when every part that counts in it ran. It is shown after the headlines (`Overall:`) and
is the `score` of the run in the JSON output and in the CSV export. A benchmark whose groups are single parts has an
overall score equal to the geometric mean of its part scores.

A headline can be **outside the overall score**: it is scored and shown on its own, but the overall score is the
geometric mean of the other headlines only. Today those are the VRAM and 3D mixed headlines of the GPU benchmark.
Every output that shows one next to the overall score says so ("VRAM: 10,120 (not in the overall score)"). Because the
overall score does not contain them, a run without one (a run stored before the headline existed, or a GPU that cannot
run its part) still has the same overall score, and adding such a headline does not change the benchmark's version.

A run ends with one line per headline (`<Name>: <score> ±<interval>%`), the overall score when there is one, and the
table of parts with their throughput in each part's own unit and their score. The same caveats as for any score
apply: a run with verification errors, an incomplete run and a run on custom settings are marked with a `*` and a
caveats line, and a part without a reference is listed as such. The scores compare runs of the same benchmark version
on one machine over time. They are not comparable with the numbers of other benchmark programs.

**Not supported.** A part that the hardware cannot run (for example ray tracing on a GPU without DirectX Raytracing
tier 1.1) is skipped and reads "not supported" in the part table. The headline that contains it reads "not supported"
too, the other headlines are scored as usual, and the run has no overall score (the exception is a headline outside
the overall score, such as VRAM or 3D mixed: their parts can be skipped and the overall score stays). When every part
is not supported, the run shows the one line "This benchmark is not supported on this hardware" in place of the
scores. When every headline is not supported but some part ran, each headline reads "not supported", there is no
overall score, and the part table is shown with the results of the parts that ran; there is no one-line message then.
`history` and `track` show "not supported" as soon as every headline is. A run with unsupported parts, some or all,
still ends "Completed" (exit code 0). Any other reason a part cannot start (for example a missing folder or no space
on the drive) still fails the run, and the error names the part. Every part checks its own output as the workloads do.

**Comparing benchmark runs.** The summed throughput of a benchmark adds different units and means nothing, so
`stressbench compare` masks it ("mixed units") and compares each headline score on its own: one row per headline, one
column per label, and the change against the baseline with the usual significance mark. `regress` gives one verdict per
headline score (never one for the summed throughput or the overall score): each label is compared with the best earlier
one, and a headline a label could not run reads "skipped (not supported)", and one with no score for another reason
reads "no score (<reason>)" and has no verdict. `track` shows the headline scores of the
latest run and a trend with its own verdict for each headline score, and draws no ops/s trend for a benchmark.

## In the app

The **Bench** page of the app lists the four benchmarks (CPU, Memory, GPU, Storage). The **Stress** page is where the 16
workloads and the suites run; it does not list the benchmarks. Pick a benchmark, read the one-sentence description and
the rough length ("About n min"), and press Start. A benchmark has no settings to tune, so the page asks only for what
the hardware needs:

- **GPU**: which GPU to run on, offered only on a machine with more than one GPU (the GPU benchmark).
- **Drive to test**: which drive the temporary test file goes to, offered only on a machine with more than one drive
  (the Storage benchmark). The page always shows the folder the file goes to.
- **Stop on error**: on by default and remembered between launches. The benchmark ends at the first error (a failed
  result check, a workload error or a counted hardware error) and is saved as Failed, with a failure that names the
  error ("Stopped on error: ..."). Off, the benchmark runs to the end and counts the errors; the CLI `bench` command
  always does that.
- **Save run to history**: on by default, the same setting as on the Stress page.

The optional **Label** names the hardware configuration so History (with its Compare page) can tell runs of the same
benchmark apart. It changes nothing about the run, and the Stress page uses the same Label field.

While a benchmark runs, the page shows the live monitor. When the run ends, the header shows the headline scores one
tile each, then the overall score when every part that counts in it ran, then a table of the parts with their result
in the part's own unit and their score. A headline whose part the hardware cannot run reads "not supported". The tile
of a headline outside the overall score (VRAM, 3D mixed) carries the note "not in the overall score". When no part can
run, the page shows the one line "This benchmark is not supported on this hardware" instead. History (with its Compare
page) and Track show a benchmark by the same headline scores; the Compare page adds a verdict per headline score (its
exported report carries them too) and Track a trend per headline score. The History list shows the headlines that
count in the overall score; a headline outside it (VRAM, 3D mixed) is in the row's hover text and in the run's detail.
Only one run is active at a time: while a benchmark runs the Stress page's Start is disabled, and while a stress run or
a suite runs the Bench page's Start is disabled; each page's Stop stops its own run.

## CPU

### `bench.cpu` — CPU

Single-thread, integer, vector and memory loads in turn to rate the whole CPU.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `single` | `cpu.clock`, default settings | single | One core at its highest clock: how fast a single thread runs, the load most programs put on a CPU. |
| `integer` | `cpu.clock`, default settings | all | Every core on hashing, sorting and pointer chasing: multi-core integer and branch-heavy throughput. |
| `vector` | `cpu.heat`, default settings | all | Every core on wide floating-point SIMD math: peak vector throughput and how the clocks hold under power limits. |
| `memory` | `cpu.memory`, default settings | all | Every core working through a large in-memory dataset: how the caches and RAM feed the cores under CPU load. |

| Headline | Parts |
|---|---|
| Single-thread | `single` |
| Multi-thread | `integer`, `vector`, `memory` |

The parts run in this order. Expected duration: 4 parts x 20 s x 3 repeats = 4 minutes plus preparation, about
4 min 10 s in total.

Memory requirement: the `memory` part (`cpu.memory`) uses 256 MiB per thread, on every thread. All threads together
must fit in 75% of the RAM that Windows reports as usable (a total exactly at the limit passes). For example, 24 threads
need 6 GiB, and an 8 GB machine reports a little under 8 GiB usable, so it allows less than 6 GiB: the part does not fit
and the run fails. The benchmark checks this before its first part starts, so it fails at once, before any part
runs. The error names the part in brackets, then reads "Not enough memory:" with the memory the run needs (threads x
256 MiB), the most it may use (75%) and the RAM in the machine, and says the benchmark's settings are fixed and cannot
be lowered.

Run it with:

```
stressbench bench cpu
```

## Memory

### `bench.memory` — Memory

Read, write, copy and random-access loads in turn to rate memory speed.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `read` | `mem.bandwidth`, `kernel=read` | all | Streaming reads from RAM: how fast the memory delivers data to the cores. |
| `write` | `mem.bandwidth`, `kernel=write` | all | Streaming writes to RAM: how fast the cores can fill memory. |
| `copy` | `mem.bandwidth`, `kernel=copy` | all | Reads and writes at once: the mixed traffic of moving blocks of data around in RAM. |
| `latency` | `mem.latency`, default settings | all | Dependent random reads: how long the cores wait for a single value from RAM. |

| Headline | Parts |
|---|---|
| Bandwidth | `read`, `write`, `copy` |
| Latency | `latency` |

The parts run in this order. Expected duration: 4 parts x 20 s x 3 repeats = 4 minutes plus preparation, about
4 min 25 s in total.

Memory requirement: each part (`mem.bandwidth` and `mem.latency`) uses 256 MiB per thread, on every thread. All threads
together must fit in 75% of the RAM that Windows reports as usable (a total exactly at the limit passes). For example,
24 threads need 6 GiB, and an 8 GB machine reports a little under 8 GiB usable, so it allows less than 6 GiB and the run
does not fit: the benchmark checks this before its first part starts, so it fails at once, before any part runs. The
error names the part in brackets, then reads "Not enough memory:" with the memory the run needs (threads x 256 MiB), the
most it may use (75%) and the RAM in the machine, and says the benchmark's settings are fixed and cannot be lowered.

Run it with:

```
stressbench bench memory
```

## GPU

### `bench.gpu` — GPU

Compute, raster, ray-tracing, VRAM and 3D mixed loads to rate the whole GPU.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `compute` | `gpu.compute`, `math=fp32` | all (this load runs one worker) | Single-precision shader math with no graphics work: the raw arithmetic throughput of the GPU. |
| `raster` | `gpu.raster`, `api=d3d12` | all (this load runs one worker) | A game-like DirectX 12 scene drawn with the 3D pipeline: how fast the GPU renders conventional graphics. |
| `ray` | `gpu.ray`, `api=d3d12` | all (this load runs one worker) | A DirectX 12 ray-traced scene: how fast the GPU's ray-tracing units trace rays. |
| `vram` | `gpu.bandwidth`, default settings | all (this load runs one worker) | A large block of VRAM read and written in place: how fast the GPU's memory moves data. |
| `mixed` | `gpu.mixed`, default settings | all (this load runs one worker) | A 3D scene drawn and ray traced from over 1 GiB of data: how fast the GPU renders with its memory loaded. |

| Headline | Parts |
|---|---|
| Compute | `compute` |
| Raster | `raster` |
| Ray tracing | `ray` |
| VRAM | `vram` |
| 3D mixed | `mixed` |

The VRAM and 3D mixed headlines are each scored on their own and are **not part of the overall score**: the overall
score of the GPU benchmark is the geometric mean of Compute, Raster and Ray tracing, as it was before those two parts
existed, so a run stored earlier still has the same overall score and compares with a new one. A GPU that cannot run
one of those parts, and a run stored without it, still has an overall score; that headline reads "not supported" or
"—". 3D mixed is one scene that is rasterised and ray traced together from about 1.4 GiB of geometry, ray-tracing
structure and texture data, so its score follows both the GPU's rendering speed and its memory speed.

The parts run in this order. Expected duration: 5 parts x 20 s x 3 repeats = 5 minutes plus preparation, about
5 min 10 s in total.

Requirements: a GPU that can run the Compute, Raster and Ray tracing parts for an overall score. The Compute part
needs Vulkan (`gpu.compute` runs on Vulkan only), the Raster and Ray tracing parts need DirectX 12, and the Ray
tracing part needs a GPU with ray-tracing support (DirectX Raytracing tier 1.1). The VRAM part needs Vulkan
(`gpu.bandwidth` runs on Vulkan only) and a GPU with at least 512 MiB of VRAM; it also needs 512 MiB of that VRAM to
be free when it starts, and a run on a GPU whose VRAM is taken by other programs fails with a resource error that
names the part. The 3D mixed part needs Direct3D 12 with DirectX Raytracing tier 1.1 and a GPU with about 1.7 GiB of
VRAM (in practice a 4 GB card or larger; below that the part is "not supported" and skipped); it also needs that
much VRAM free when it starts, and a run on a GPU whose VRAM is taken by other programs fails with a resource error
that says to close programs that use the GPU (the same behaviour the VRAM part has). A part the GPU cannot run is
skipped and reads "not supported", and so does the headline it belongs to; the other parts still run and the run ends
"Completed" (exit code 0). There is no overall score then, unless the skipped part is the VRAM or the 3D mixed one:
the overall score contains neither. When every part is not supported, the run shows "This benchmark is not supported
on this hardware" instead of scores. The default GPU is the first one in Windows high-performance order, and
`--device <n>` picks another (0 to 15, in the same order). Every part runs on that one GPU, so the scores describe one
device. The run records the GPU's name and PCI id like a GPU workload does, so a comparison with a `gpu.*` run on the
same GPU sees the same device.

```
stressbench bench gpu
```

## Storage

### `bench.storage` — Storage

Sequential and random reads and writes in turn to rate the whole drive.

| Part | Load and settings | Threads | Why it is in the mix |
|---|---|---|---|
| `seq_read` | `storage.throughput`, default settings | all (this load runs one worker) | Large sequential reads: the speed of copying big files off the drive. |
| `rand_read` | `storage.responsiveness`, default settings | all (this load runs one worker) | Small random reads at a deep queue: the I/O rate behind loading programs and games. |
| `seq_write` | `storage.throughput`, `kernel=write` | all (this load runs one worker) | Large sequential writes: the speed of saving big files to the drive. |
| `rand_write` | `storage.responsiveness`, `kernel=write` | all (this load runs one worker) | Small random writes at a deep queue: the I/O rate of databases, logs and installers. |

| Headline | Parts |
|---|---|
| Sequential | `seq_read`, `seq_write` |
| Random | `rand_read`, `rand_write` |

The parts run in this order. Expected duration: 4 parts x 20 s x 3 repeats = 4 minutes plus preparation, about
4 min 10 s in total.

Requirements: free space on the drive under test, as for the storage workloads. The write parts write real data to
the chosen drive and the test files are removed afterwards. `--dir <path>` picks the folder (and so the drive); the
default is the temp folder. The result describes the drive, the folder's file system and the
current load on it, so run it on an otherwise idle drive.

```
stressbench bench storage
```
