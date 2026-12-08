# Built-in workloads

Stressbench ships its built-in workloads in four classes: CPU, memory, GPU and storage. List them with
`stressbench list` and print one descriptor with `stressbench describe <id>`. Workload versions are not listed here.
`stressbench list` shows them. A fifth group, system workloads, combines the others.

## How workloads verify results

Every workload checks its own output. Each iteration's result is compared with a golden or analytic expected value.
A mismatch is a verification failure. It is reported as an error, not as a slower score. Use `--verify-every N` on
`stressbench run` to verify after every Nth iteration (the default is every iteration).

Each workload reports throughput in its own unit (the `ops_unit` field of `describe`). Throughput values from
different workloads are not comparable with each other.

## What each workload stresses

Each entry has a **Stresses** line: the parts of the PC the workload loads hardest, most important first, then a rough
heat level (light, moderate, high or maximum). CPU heat levels compare CPU workloads, GPU heat levels compare GPU
workloads, and drive heat compares storage workloads. They come from the code and, where available, from test runs on
a Ryzen 9 9950X3D with an RTX 5080, so your hardware may rank them differently. "High clocks" means the load is light
enough per core that the CPU runs near its top boost clock, which is where unstable undervolts and Curve Optimizer
settings tend to fail. `stressbench describe <id>` prints the same tags in its `stresses` field.

## Setting parameters

Every workload has parameters with defaults. Override them with `-p key=value` (repeatable) or load a JSON object
with `--params-file <file>`:

```
stressbench run cpu.fft -p size_log2=14 -p rounds=800 --duration 10s --no-store
```

Unknown parameters and out-of-range values are rejected. The tables below list the type, default and allowed range
of each parameter, as reported by `stressbench describe`.

## CPU

### `cpu.cache-latency` — Cache/memory load latency

Dependent pointer chase through a random single-cycle permutation, one slot per cache line; the final index is
compared with a golden value.

Stresses: L3 cache · RAM latency · high clocks · moderate heat.

Throughput unit: `loads`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `size_kib` | integer | `8192` | 4 to 1048576 |  |
| `hops` | integer | `2000000` | 1 to 2147483648 |  |

### `cpu.fft` — FFT (FP SIMD)

Forward/inverse radix-2 FFT round-trips in f64 with runtime SSE2/AVX2/AVX-512 dispatch; the output is compared bit-
for-bit with a golden result.

Stresses: CPU cores · floating-point SIMD (SSE2/AVX2/AVX-512) · L2 cache · maximum heat.

Throughput unit: `flop`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `isa` | string | `auto` | `auto`, `sse2`, `avx2`, `avx512` |  |
| `size_log2` | integer | `13` | 4 to 22 |  |
| `rounds` | integer | `1400` | 1 to 65536 |  |

### `cpu.int-mix` — Integer mix

Eight-lane integer multiply/rotate/popcount/divide mix; the folded lane state is compared with a golden value to
detect faults.

Stresses: CPU cores · integer math and division · high heat.

Throughput unit: `lane-steps`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `steps` | integer | `3700000` | 1 to 1073741824 |  |

### `cpu.integer-hash` — Integer hash

Serial integer multiply/xor hash over a per-worker buffer; the result is compared with a golden value to detect
faults.

Stresses: CPU cores · integer math · L2 cache · high heat.

Throughput unit: `words`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `buffer_kib` | integer | `256` | 4 to 65536 |  |
| `rounds` | integer | `1500` | 1 to 65536 |  |

### `cpu.sort` — Integer sort

Repeatedly sorts a per-worker array of random u32 values (branch-heavy); the folded sorted output is compared with a
golden value.

Stresses: CPU cores · branch prediction · L2 cache · high heat.

Throughput unit: `elements`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `elements` | integer | `65536` | 16 to 67108864 |  |
| `rounds` | integer | `110` | 1 to 65536 |  |

## Memory

Memory workloads allocate a buffer per worker. `size_mib` and `memory_pct` decide how much memory is used. Close other
applications before running `mem.pattern`. Large pages (`pages=large`) need the Windows "Lock pages in memory" right
and a new logon after it is granted.

### `mem.bandwidth` — Memory bandwidth

Streaming memory bandwidth over a per-worker buffer. read: 64-bit loads summed and checked against a golden checksum.
write: slice fill with regular stores (write-allocate, so DRAM traffic can exceed the reported bytes). copy: the
platform memcpy, whose store type (regular or non-temporal) is not controlled. write_nt / copy_nt use explicit 128-bit
non-temporal stores (no write-allocate, so DRAM traffic matches the reported bytes). Write verification only checks
the most recent pass's pattern. numa places the buffer on the worker CPU's NUMA node (local) or the next node
(remote); the numa_node, numa_local_pct and bad_pages metrics come from sampled page residency via QueryWorkingSetEx
(buffer offsets, not physical addresses).

Stresses: RAM bandwidth · memory controller · Infinity Fabric / uncore · moderate heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `kernel` | string | `read` | `read`, `write`, `copy`, `write_nt`, `copy_nt` |  |
| `size_mib` | integer | `256` | 1 to 16384 |  |
| `passes` | integer | `4` | 1 to 1000 |  |
| `pages` | string | `auto` | `auto`, `large`, `normal` | auto falls back to normal pages; large requires the Lock pages in memory right and a re-logon |
| `numa` | string | `auto` | `auto`, `local`, `remote` | auto = OS first-touch placement; local/remote prefer the worker CPU's NUMA node or the next node |

### `mem.latency` — Memory latency

Dependent pointer chase around one random cycle through every 64-byte line of a per-worker buffer (large pages by
default to keep TLB misses out). The walk continues across iterations so the whole buffer is covered, and each line
stores its rank in the cycle so every iteration's end point is checked. numa places the buffer on the worker CPU's
NUMA node (local) or the next node (remote); the numa_node, numa_local_pct and bad_pages metrics come from sampled
page residency via QueryWorkingSetEx (buffer offsets, not physical addresses).

Stresses: RAM latency · memory controller · Infinity Fabric / uncore · high clocks · moderate heat.

Throughput unit: `loads`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `size_mib` | integer | `256` | 1 to 16384 |  |
| `hops` | integer | `1000000` | 1 to 2147483648 |  |
| `pages` | string | `auto` | `auto`, `large`, `normal` | auto falls back to normal pages; large requires the Lock pages in memory right and a re-logon |
| `numa` | string | `auto` | `auto`, `local`, `remote` | auto = OS first-touch placement; local/remote prefer the worker CPU's NUMA node or the next node |

### `mem.pattern` — Memory pattern test

Clean-room pattern tester in the TM5/Karhu class; no compatibility or score parity with those tools is claimed. Tests:
moving inversions over fixed and walking-one 64-bit patterns, random data from a per-round seed, and own-address.
Every word is checked inline; all writes use non-temporal stores and the buffers are far larger than the caches, so
the test exercises DRAM rather than cache. Errors report buffer offsets (not physical addresses), expected/got values
and the flipped-bit mask, plus the worker CPU in the verify event. One iteration sweeps one phase over at most 512 MiB
of the buffer (a full cycle is 10 phases per buffer), so under all-core load an iteration can take about 0.1-1 s. The
default tests 50% of RAM, so close other applications, and prefer large pages (normal 4 KiB pages can be paged out
under memory pressure).

Stresses: RAM stability · memory controller · Infinity Fabric / uncore · moderate heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `test` | string | `cycle` | `cycle`, `moving_inversions`, `random`, `address` |  |
| `memory_pct` | integer | `50` | 1 to 75 | share of physical memory tested across all workers; ignored when size_mib > 0 |
| `size_mib` | integer | `0` | 0 to 16384 | per-worker buffer; 0 = derive from memory_pct |
| `pages` | string | `auto` | `auto`, `large`, `normal` | auto falls back to normal pages; large requires the Lock pages in memory right and a re-logon |
| `numa` | string | `auto` | `auto`, `local`, `remote` | auto = OS first-touch placement; local/remote prefer the worker CPU's NUMA node or the next node |

`test` options:

- `cycle`: Moving inversions, random and address in turn. Default: the general check, for a short run or a long soak.
- `moving_inversions`: One bit pattern per round (zeros, alternating, stripes, then a walking bit), written, checked and inverted going up and down memory. Finds stuck bits and neighbouring bits that disturb each other; all 71 patterns take 71 rounds.
- `random`: Fresh random data every round, checked and then inverted. Closest to real use; best for hunting rare errors from memory overclocks or tight timings.
- `address`: Each word holds its own offset, inverted on alternate rounds. Finds addressing faults (data landing in the wrong place).

## GPU

GPU workloads use Vulkan compute or graphics. The workloads with the `.d3d12` suffix use Direct3D 12 instead. All
GPU workloads run one worker. The `device` parameter picks the GPU. With the default of `-1` the Vulkan workloads use
the first discrete GPU, or the first usable device if there is none. The D3D12 workloads use the first
(highest-performance) adapter. `gpu.fp16` needs the Vulkan `shaderFloat16` feature. `gpu.rt` uses
`VK_KHR_ray_query` and `gpu.rt.d3d12` uses DXR 1.1 inline ray queries, so they need a GPU and driver that support
them. `gpu.raster` uses Vulkan 1.3 dynamic rendering. GPU load is not a substitute for the vendor's own diagnostics.

### `gpu.fp16` — GPU FP16 FMA

Coupled logistic-map FP16 (packed half2) multiply/FMA chains on the GPU (Vulkan compute, needs shaderFloat16). Every
iteration's result is read back and compared bit-for-bit with a golden captured at prepare, which also checks that two
identical runs agree. GPU workloads always run one worker.

Stresses: GPU shader cores · FP16 math · moderate GPU heat.

Throughput unit: `FLOP`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `elements` | integer | `8388608` | 8192 to 67108864 | Total half-precision values (a multiple of 2048) |
| `inner_iters` | integer | `1024` | 1 to 65536 | Coupled logistic-map steps per dispatch |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |
| `target_ms` | integer | `50` | 10 to 250 | GPU time per submit, set by calibration |

### `gpu.fp32` — GPU FP32 FMA

Chaotic logistic-map FP32 multiply/FMA chains on the GPU (Vulkan compute). The result of every iteration is read back
and compared bit-for-bit with a golden captured at prepare, which also checks that two identical runs agree. GPU
workloads always run one worker.

Stresses: GPU shader cores · FP32 math · moderate GPU heat.

Throughput unit: `FLOP`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `elements` | integer | `4194304` | 4096 to 33554432 | Total floats (a multiple of 1024) |
| `inner_iters` | integer | `1024` | 1 to 65536 | Logistic-map steps per dispatch |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |
| `target_ms` | integer | `50` | 10 to 250 | GPU time per submit, set by calibration |

### `gpu.int` — GPU INT32 hash

Bijective 32-bit integer hash chains (shift/xor/multiply) on the GPU (Vulkan compute). Every iteration's result is
read back and compared bit-for-bit with a golden captured at prepare, which also checks that two identical runs agree.
GPU workloads always run one worker.

Stresses: GPU shader cores · integer math · moderate GPU heat.

Throughput unit: `IOP`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `elements` | integer | `4194304` | 4096 to 33554432 | Total 32-bit words (a multiple of 1024) |
| `inner_iters` | integer | `1024` | 1 to 65536 | Hash steps per dispatch |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |
| `target_ms` | integer | `50` | 10 to 250 | GPU time per submit, set by calibration |

### `gpu.power` — GPU power virus

Sustained maximum-power GPU load (Vulkan compute): FP32 FMA chains, INT32 hash steps and random reads from a large
VRAM buffer of random data, all in one kernel. The full state is compared with a golden held in GPU memory by a check
pass after every iteration; only a small error report is read back. GPU workloads always run one worker.

Stresses: GPU power delivery · GPU cooling · GPU shader cores · maximum GPU heat.

Throughput unit: `FLOP`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `vram_mib` | integer | `512` | 16 to 2048 | Size of the random-read VRAM buffer in MiB (a power of two) |
| `lanes` | integer | `1048576` | 16384 to 16777216 | GPU invocations (a multiple of 256); each owns 8 state words |
| `alu_steps` | integer | `1536` | 1 to 4096 | FP32 FMA steps per memory-load round |
| `inner_iters` | integer | `8` | 1 to 65536 | Memory-load rounds per dispatch |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |
| `target_ms` | integer | `100` | 10 to 250 | GPU time per submit, set by calibration |

### `gpu.raster` — GPU raster scene

Offscreen rasterization load (Vulkan 1.3 dynamic rendering): an animated grid of procedurally generated tori with
depth testing and a Blinn-Phong pixel shader with extra procedural ALU work, rendered frame after frame without a
window. The color logic op is XOR, so the final image accumulates every fragment of every frame; it is compared with a
golden held in GPU memory by a check pass after every iteration and only a small error report is read back. GPU
workloads always run one worker.

Each iteration also records the GPU time of every frame as a frame-time histogram (metrics `ft_min_ms`,
`ft_max_ms`, `ft_first_ms`, `ft_hist_<i>`; log buckets, 8 per octave from 1 µs) when the GPU supports
timestamps; frames are rendered offscreen back to back, so this is GPU render time per frame, not display frame
pacing.

Stresses: GPU 3D pipeline · GPU shader cores · game-like load · high GPU heat.

Throughput unit: `pixel`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `width` | integer | `1920` | 64 to 7680 | Render target width in pixels |
| `height` | integer | `1080` | 64 to 4320 | Render target height in pixels |
| `objects` | integer | `1024` | 1 to 65536 | Torus instances on a cube grid |
| `detail` | integer | `48` | 3 to 256 | Torus tessellation: detail x detail quads (2 * detail^2 triangles per object) |
| `shade_iters` | integer | `16` | 0 to 256 | Procedural ALU rounds per fragment |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |
| `target_ms` | integer | `100` | 10 to 250 | GPU time per submit, set by calibration |

### `gpu.raster.d3d12` — GPU raster scene (D3D12)

Offscreen rasterization load (Direct3D 12 graphics pipeline): an animated grid of procedurally generated tori with
depth testing and a Blinn-Phong pixel shader with extra procedural ALU work, rendered frame after frame without a
window. The XOR logic op runs on an R8G8B8A8_UINT render target. The color logic op is XOR, so the final image
accumulates every fragment of every frame; it is compared with a golden held in GPU memory by a check pass after every
iteration and only a small error report is read back. GPU workloads always run one worker.

Each iteration also records the GPU time of every frame as a frame-time histogram (metrics `ft_min_ms`,
`ft_max_ms`, `ft_first_ms`, `ft_hist_<i>`; log buckets, 8 per octave from 1 µs) when the GPU supports
timestamps; frames are rendered offscreen back to back, so this is GPU render time per frame, not display frame
pacing.

Stresses: GPU 3D pipeline · GPU shader cores · game-like load · high GPU heat.

Throughput unit: `pixel`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `width` | integer | `1920` | 64 to 7680 | Render target width in pixels |
| `height` | integer | `1080` | 64 to 4320 | Render target height in pixels |
| `objects` | integer | `1024` | 1 to 65536 | Torus instances on a cube grid |
| `detail` | integer | `48` | 3 to 256 | Torus tessellation: detail x detail quads (2 * detail^2 triangles per object) |
| `shade_iters` | integer | `16` | 0 to 256 | Procedural ALU rounds per fragment |
| `device` | integer | `-1` | -1 to 15 | D3D12 adapter index in DXGI high-performance order, software adapters skipped (-1 = auto: the first, i.e. highest-performance, adapter) |
| `target_ms` | integer | `100` | 10 to 250 | GPU time per submit, set by calibration |

### `gpu.rt` — GPU ray query

Ray-tracing load (VK_KHR_ray_query in a compute shader, no window): a device-built acceleration structure of
instanced, procedurally generated tori is traced with an orthographic camera, one thread per pixel, with several data-
dependent rays per pixel per frame; every hit is folded into a per-pixel hash. The result of each iteration is
compared with a golden held in GPU memory by a check pass and only a small error report is read back. Throughput is
reported in rays. GPU workloads always run one worker.

Each iteration also records the GPU time of every frame as a frame-time histogram (metrics `ft_min_ms`,
`ft_max_ms`, `ft_first_ms`, `ft_hist_<i>`; log buckets, 8 per octave from 1 µs) when the GPU supports
timestamps; frames are rendered offscreen back to back, so this is GPU render time per frame, not display frame
pacing.

Stresses: GPU ray-tracing units · VRAM access · high GPU heat.

Throughput unit: `ray`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `width` | integer | `1920` | 64 to 7680 | Image width in pixels (one thread per pixel) |
| `height` | integer | `1080` | 64 to 4320 | Image height in pixels |
| `rays` | integer | `4` | 1 to 64 | Rays per pixel per frame, including the primary ray |
| `objects` | integer | `4096` | 1 to 262144 | Torus instances on a square grid |
| `detail` | integer | `64` | 3 to 512 | Torus tessellation: detail x detail quads (2 * detail^2 triangles per torus) |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |
| `target_ms` | integer | `100` | 10 to 2000 | GPU time per submit, set by calibration |

### `gpu.rt.d3d12` — GPU ray query (D3D12)

Ray-tracing load (DXR 1.1 inline ray queries in a compute shader, no window): a device-built acceleration structure of
instanced, procedurally generated tori is traced with an orthographic camera, one thread per pixel, with several data-
dependent rays per pixel per frame; every hit is folded into a per-pixel hash. The result of each iteration is
compared with a golden held in GPU memory by a check pass and only a small error report is read back. Throughput is
reported in rays. GPU workloads always run one worker.

Each iteration also records the GPU time of every frame as a frame-time histogram (metrics `ft_min_ms`,
`ft_max_ms`, `ft_first_ms`, `ft_hist_<i>`; log buckets, 8 per octave from 1 µs) when the GPU supports
timestamps; frames are rendered offscreen back to back, so this is GPU render time per frame, not display frame
pacing.

Stresses: GPU ray-tracing units · VRAM access · high GPU heat.

Throughput unit: `ray`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `width` | integer | `1920` | 64 to 7680 | Image width in pixels (one thread per pixel) |
| `height` | integer | `1080` | 64 to 4320 | Image height in pixels |
| `rays` | integer | `4` | 1 to 64 | Rays per pixel per frame, including the primary ray |
| `objects` | integer | `4096` | 1 to 262144 | Torus instances on a square grid |
| `detail` | integer | `64` | 3 to 512 | Torus tessellation: detail x detail quads (2 * detail^2 triangles per torus) |
| `device` | integer | `-1` | -1 to 15 | D3D12 adapter index in DXGI high-performance order, software adapters skipped (-1 = auto: the first, i.e. highest-performance, adapter) |
| `target_ms` | integer | `100` | 10 to 2000 | GPU time per submit, set by calibration |

### `gpu.vram` — GPU VRAM pattern test

Clean-room VRAM pattern test (Vulkan compute); no compatibility or score parity with other GPU memory testers is
claimed. Fills most of the free VRAM budget with solid, checkerboard, walking-one, random and own-address patterns,
each followed by its inversion. Every word is checked on the GPU against its computed expected value in the same pass
that writes the next pattern, so each pass reads and writes all tested VRAM once; one iteration sweeps about 50 ms
worth of VRAM chunks of the current pass. Errors report the offset in the tested VRAM (not a physical address),
expected/got and the flipped bits. Only errors that escape the memory's own ECC/EDC and retry are visible. Close other
GPU applications first: VRAM used by others shrinks the budget, and Windows can page an over-committed allocation to
system memory. GPU workloads always run one worker.

Stresses: VRAM stability · GPU memory controller · moderate GPU heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `test` | string | `cycle` | `cycle`, `solid`, `checker`, `walking`, `random`, `address` | Pattern test to run; cycle = all five in turn |
| `vram_pct` | integer | `80` | 1 to 95 | Share of the free VRAM budget (driver budget minus current usage) to test; ignored when size_mib > 0 |
| `size_mib` | integer | `0` | 0 to 262144 | MiB of VRAM to test; 0 = derive from vram_pct |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |

`test` options:

- `cycle`: All five patterns in turn. Default: the general check, for a short run or a long soak.
- `solid`: All zeros, then all ones. Finds bits stuck at 0 or 1.
- `checker`: Alternating 0101/1010 bits. Finds neighbouring bits that disturb each other.
- `walking`: One set bit per word, its position shifting by word and by round. Finds faulty individual data lines; a full sweep of all 32 positions takes 32 rounds.
- `random`: Fresh random data every round. Closest to real use; best for hunting rare overclock or undervolt errors.
- `address`: Each word holds its own index. Finds addressing faults (data landing in the wrong place).

### `gpu.pcie` — PCIe copy bandwidth

Measures host to device, device to host and simultaneous both-direction copy bandwidth (Vulkan) between system-memory
staging buffers and VRAM, and verifies that the copied data arrives intact. The staging buffers are required to be
system memory (not DEVICE_LOCAL), so every copy crosses the PCIe link; on an integrated/UMA GPU the workload fails
with an Unsupported error because nothing would cross a bus. The bidirectional phase is one submission with both
copies; the driver or copy engine may serialize them on a single queue. A degraded link (lower generation or width)
shows up as a throughput drop. The headline MiB/s is the whole-iteration rate and includes the content check; the
exact per-direction rates are in the iteration metrics `result.h2d_gbs`, `result.d2h_gbs` and `result.bidir_gbs`
(GB/s). The check validates the final contents of each copy path, one sixteenth of the buffer per iteration
(rotating slice), not every rep. To read the current link state use `stressbench pcie`. GPU workloads always run one
worker.

Stresses: PCIe link · RAM to VRAM copies · light heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `size_mib` | integer | `256` | 16 to 2048 | Bytes per copy, in MiB |
| `reps` | integer | `16` | 1 to 64 | Timed rounds per iteration |
| `device` | integer | `-1` | -1 to 15 | Vulkan device index in enumeration order (-1 = auto: first discrete GPU, else the first usable device) |

## System

System workloads load several components at once by delegating to the workloads above.

### `sys.combined` — Combined CPU + memory + GPU load

Loads the CPU, the memory and the GPU at the same time. Single-component tests can miss power-supply and
voltage-regulator transients that only appear when all of them draw load together. Every engine worker gets a role:
worker 0 hosts the GPU workload (its host thread; the GPU is driven from that one thread) when `gpu_workload` is not
`none`, the next `mem_threads` workers run the memory workload (sharing its memory budget, as if the run had only
that many workers), and all remaining workers run the CPU workload. The run needs at least GPU + `mem_threads` + 1
workers; the default thread count is all logical processors. Each role delegates to an existing built-in workload, so
its checks, errors and iteration metrics are those of the sub-workload; verification failures and workload errors are
prefixed with `[<role> <workload id>]`.

The sub-workload parameters go into `cpu_params`, `mem_params` and `gpu_params`. They are validated against the chosen
sub-workload's schema (see its section above); omitted keys use the sub-workload's defaults. The parameters are given
as JSON objects, so a params file is easier than `-p` when quoting (PowerShell): the examples below use both.
The GPU device is set with `gpu_device` (passed to the GPU sub-workload as its `device` parameter; its meaning depends on the backend, see that workload), not with `gpu_params.device` (which is rejected).

Stresses: CPU cores · RAM · GPU · power supply (PSU) · maximum heat.

Throughput unit: `mixed`.

The run total adds up different units (shown as ops/s live and in History). Reports and the History run detail add a
per-role throughput table (role, workload, unit, workers, mean, CV) computed from each role's workers (the `worker`
column of the iteration records). The worker-to-role map, each role's unit, version and the resolved sub-parameters are
stored in the run's workload info (`roles[]` under the `workload` key of the run's devices). With pinning, the GPU
worker's host thread is pinned like any other worker. A run with a GPU role gets the same PCIe link health line as a
`gpu.*` run, for the stressed GPU.

Failure modes:

- Too few workers (`--threads` below GPU + `mem_threads` + 1, `--pin core-cycle` which runs one worker, or a very
  small machine) is reported only when the run starts, not by `suite validate` or the pre-flight check.
- A machine without a usable Vulkan device fails on the defaults (the GPU role cannot prepare). Use
  `-p gpu_workload=none` to run the CPU and memory roles only.

Limitations:

- The run total of a `sys.*` run has no reference clock: the clock MHz and ops-per-MHz columns are omitted, and a drop
  of the mixed total points to the per-role drift lines (History and the run report; the live view shows the run
  total only). Per-role drift classifies a drop with the CPU role's effective clock (pinned runs only: it is the active
  clock of the cores the CPU role's workers ran on) and the GPU role's NVML clock; the memory role has no reference
  clock. A pinned `sys.*` run with a CPU role gets a per-core quality map of the CPU role's workers; cores used only
  by the other roles show no iterations. When CPU-role workers share SMT siblings with another role's workers, the per-core
  clock and power telemetry reflects both roles.
- Compare and regression use the run total of all roles, so a change in one role is diluted by the others. The
  configuration key uses each role's resolved sub-parameters (an omitted sub-parameter equals its default set
  explicitly), the stressed GPU's identity (`gpu_device` itself is not compared) and the memory role's effective page
  kind.

Example with a params file (`sys.json`):

```
{ "mem_threads": 4, "gpu_device": 1, "cpu_params": { "size_log2": 14 }, "mem_params": { "memory_pct": 25 } }
```

```
stressbench run sys.combined --params-file sys.json --duration 10m
stressbench run sys.combined -p mem_threads=4 -p gpu_device=1 --duration 10m
stressbench run sys.combined -p gpu_workload=none --threads 8 --duration 60s
```

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `cpu_workload` | string | `cpu.fft` | any `cpu.*` workload | CPU sub-workload run by the CPU workers |
| `mem_workload` | string | `mem.pattern` | any `mem.*` workload | Memory sub-workload run by the memory workers |
| `gpu_workload` | string | `gpu.power` | any `gpu.*` workload, `none` | GPU sub-workload run by the GPU host worker; `none` disables the GPU role |
| `mem_threads` | integer | `2` | 0 to 256 | Workers running the memory workload; 0 disables the memory role |
| `gpu_device` | integer | `-1` | -1 to 15 | Device index passed to the GPU sub-workload as its `device` parameter (its meaning depends on the backend; see that workload; -1 = auto) |
| `cpu_params` | object | `{}` | the chosen CPU workload's parameters | Params of the CPU sub-workload (omitted keys use its defaults) |
| `mem_params` | object | `{}` | the chosen memory workload's parameters | Params of the memory sub-workload (omitted keys use its defaults) |
| `gpu_params` | object | `{}` | the chosen GPU workload's parameters, without `device` | Params of the GPU sub-workload (omitted keys use its defaults) |

## Storage

Storage workloads create a test file in the directory given by the `dir` parameter. The default (empty) uses the
temp directory, so the drive that holds it is the one tested. Point `dir` at a folder on the drive you want to test.
In the GUI, pick the drive under "Drive to test" (it shows each drive letter's physical drive, bus and free space; the
drive holding the temp folder uses the temp folder, other drives get the test file in their root folder); `dir` still
accepts any folder.
The file is deleted when the workload closes. `file_mib` is per worker, and the engine defaults storage workloads to
one worker. Write kernels consume drive endurance. Make sure the drive has enough free space for `file_mib`.

### `storage.random` — Random storage I/O

File-based unbuffered random I/O: each iteration issues ops block-sized reads and/or writes at random aligned offsets
of the test file at queue depth qd (kernel read, write or mixed with read_pct). Every 4 KiB chunk carries a header
(file offset + write generation + seed) so misdirected, lost and stale writes are detected, plus a payload checked
unless check=header. To keep results race-free an iteration draws its writes first and reads only from blocks not
written in that iteration (a read that cannot find such a block in 8 draws is dropped, so the reported op count can be
lower than ops in mixed mode). The prefill writes the whole file at the start of every bench repeat (prepare runs per
repeat). file_mib (default 1024) is PER WORKER: threads > 1 multiplies disk use and writes (the engine defaults
storage to 1 worker). Writes consume drive endurance. The test file is deleted on close. Write verification re-reads
the blocks written since the last verify; the read-back may be served from the drive's own cache.

Stresses: SSD random access (IOPS) · drive controller · moderate drive heat.

Throughput unit: `IO`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `dir` | string | (empty) |  | directory for the test file; empty = the temp directory |
| `kernel` | string | `read` | `read`, `write`, `mixed` |  |
| `read_pct` | integer | `70` | 0 to 100 | percentage of reads for kernel=mixed |
| `block_kib` | integer | `4` | 4 to 1024 |  |
| `qd` | integer | `32` | 1 to 256 | queue depth |
| `file_mib` | integer | `1024` | 8 to 1048576 | test file size per worker in MiB |
| `ops` | integer | `65536` | 1 to 10000000 | I/Os per iteration |
| `check` | string | `full` | `full`, `header` | read verification: every payload word, or only the per-4 KiB headers |
| `write_through` | boolean | false |  | forced unit access on writes (slower on drives with volatile caches) |

### `storage.seq` — Sequential storage I/O

File-based unbuffered sequential I/O: each iteration is one pass over the whole test file in block_kib blocks at queue
depth qd, read or write. Every 4 KiB chunk carries a header (file offset + write generation + seed) so misdirected,
lost and stale writes are detected, plus a payload checked unless check=header. The prefill writes the whole file at
the start of every bench repeat (prepare runs per repeat). file_mib (default 1024) is PER WORKER: threads > 1
multiplies disk use and writes (the engine defaults storage to 1 worker). Writes consume drive endurance (file_mib per
pass). The test file is deleted on close. Write verification re-reads the blocks written since the last verify; the
read-back may be served from the drive's own cache.

Stresses: SSD sequential speed · drive controller · moderate drive heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `dir` | string | (empty) |  | directory for the test file; empty = the temp directory |
| `kernel` | string | `read` | `read`, `write` |  |
| `block_kib` | integer | `1024` | 4 to 65536 |  |
| `qd` | integer | `8` | 1 to 256 | queue depth |
| `file_mib` | integer | `1024` | 8 to 1048576 | test file size per worker in MiB |
| `check` | string | `full` | `full`, `header` | read verification: every payload word, or only the per-4 KiB headers |
| `write_through` | boolean | false |  | forced unit access on writes (slower on drives with volatile caches) |

### `storage.slc` — SLC cache cliff

Writes a large test file that is NOT prefilled sequentially exactly ONCE, in window_mib windows (one iteration per
window), and records the MiB/s of every window to find the SLC-cache cliff: the first sustained drop (confirm
consecutive windows) below drop_pct percent of the plateau, where the plateau is the maximum median of the last three
windows, first set at the 3rd window, so caches smaller than three windows are missed (use a smaller window_mib).
After the write pass the remaining iterations only read the file back, verifying everything (no further endurance
use). The results are the result.* metrics of the latest iteration (plateau_mibs, cliff_detected, cliff_gib,
post_cliff_mibs, write_pass_complete, first_pass_gib); the engine's headline MiB/s mixes write windows and read-back
windows, so it is NOT the write speed. Use --repeats 1 or stress mode: each repeat re-creates the file, with a cache
drained by the previous repeat. During the write pass verification re-reads only 1 in 64 blocks; full verification
needs one complete read-back pass (for example --iterations = 2 x file_mib / window_mib). file_mib (default 65536 = 64
GiB) is written once per repeat and counts against drive endurance. Idle the drive first, since SLC caches recover
when idle; dynamic SLC caches scale with free space, so a cliff may not appear within file_mib. Runs with one worker
only (the drive's cache is shared). The file is created with SetFileValidData when the process is elevated
(SeManageVolumePrivilege), which skips zeroing: not-yet-written ranges then hold stale disk contents. The workload
never reads a block it did not write and the file is deleted on close, but after a crash or power loss it survives in
the temp directory (user-ACL'd) with that stale data in its unwritten tail. result.valid_data_preset = 1 confirms the
preset was applied; 0 means it was not (not elevated, or the file system refused), which can roughly halve the
measured write speed, so plateau and cliff results are then not representative.

Stresses: SSD write cache (SLC) · sustained writes · high drive heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `dir` | string | (empty) |  | directory for the test file; empty = the temp directory |
| `file_mib` | integer | `65536` | 8 to 1048576 | test file size per worker in MiB |
| `kernel` | string | `write` | `write` |  |
| `block_kib` | integer | `1024` | 4 to 65536 |  |
| `qd` | integer | `8` | 1 to 256 | queue depth |
| `window_mib` | integer | `1024` | 16 to 16384 | MiB written per iteration (one measurement window) |
| `drop_pct` | integer | `70` | 10 to 95 | cliff threshold: window MiB/s below this percent of the plateau |
| `confirm` | integer | `3` | 1 to 20 | consecutive windows below the threshold to confirm the cliff |
| `check` | string | `full` | `full`, `header` | read verification: every payload word, or only the per-4 KiB headers |
| `write_through` | boolean | false |  | forced unit access on writes (slower on drives with volatile caches) |

## Plugin workloads

Plugins can add workloads. Plugin workload ids have the form `<class>.<vendor>.<name>`. They appear in
`stressbench list` and in the GUI Run picker when the plugin is loaded. See [plugins.md](plugins.md).
