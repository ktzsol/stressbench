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
stressbench run cpu.heat -p size_log2=14 -p rounds=800 --duration 10s --no-store
```

Unknown parameters and out-of-range values are rejected. The tables below list the type, default and allowed range
of each parameter, as reported by `stressbench describe`.

## CPU

Three CPU workloads: `cpu.heat` loads every core with floating-point SIMD math to the CPU's peak power and heat,
`cpu.clock` runs light integer loads that keep each core at its top boost clock, and `cpu.memory` runs
application-style work on a large working set, loading the cores and RAM together.

### `cpu.clock` — CPU Clock

Use it to find out whether each core stays stable at its top boost clock under light integer loads, where per-core
undervolts usually fail first. Errors mean that core's undervolt or Curve Optimizer step is too aggressive: loosen it.
A low score means boost is held back by the power plan, temperature or power limits. Per-core top boost needs
core-cycle pinning (`--pin core-cycle`, or Cores: Core cycle in the GUI; by default it runs on all cores). Every result
is checked against a golden value, so a core that computes wrongly is reported as an error.

The `method` parameter picks the load:

- `hash`: a serial xor, rotate and multiply hash over a per-worker buffer (`hash_buffer_kib`, `hash_rounds`).
- `mix`: eight independent integer lanes mixing multiply, rotate, popcount and a 64-bit divide (`mix_steps`).
- `sort`: repeated branchy sorts of a per-worker array of random u32 values (`sort_elements`, `sort_rounds`).
- `chase`: a dependent pointer chase through a random single-cycle permutation, one slot per cache line, sized with
  `chase_size_kib` to sit in L2, L3 or RAM (`chase_hops`). It also reports the per-load latency as the `latency`
  metric.
- `cycle` (the default): all four in turn, every worker on the same method at the same time, switching each second (an
  iteration that started runs to its end).

Only the parameters of the chosen method are used; the others are still validated but ignored (cycle uses all of
them). The Stresses line is the union over the methods.

Stresses: CPU cores · high clocks · integer math and division · branch prediction · L2/L3 cache · high heat.

Throughput unit: per method `words` (hash), `lane-steps` (mix), `elements` (sort), `loads` (chase) and `hash-words`
(cycle). A hash-word is the work the reference system does in the time it hashes one word: cycle counts each method's
operations times 1 / 3.769 / 12.568 / 35.82 (hash / mix / sort / chase), measured with every thread on the method, so
the four methods add up to one comparable number. The chase weight is a hash/chase ratio measured back to back on
2026-12-09 (the two reference rows give 36.5). The basis holds at the default thread count on the reference system
(every logical processor running; other CPUs have their own method ratios, so there cycle tracks hash only
approximately). With fewer threads, or with core-cycle pinning (one thread), the methods scale differently (hash gains
much more from SMT than mix or chase), so a cycle result is then still comparable with other cycle runs at the same
settings but no longer equals a hash rate. Each method gets equal time when the repeat length is a multiple of 4 s
(each repeat starts at `hash`); other lengths favour the earlier methods. Scores are per method: every method,
`cycle` included, is scored against its own reference.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `method` | string | `cycle` | `hash`, `mix`, `sort`, `chase`, `cycle` | Load: hash, mix, sort, chase, or cycle (all four in turn) |
| `hash_buffer_kib` | integer | `256` | 4 to 65536 | hash: buffer per worker in KiB |
| `hash_rounds` | integer | `1500` | 1 to 65536 | hash: passes over the buffer per iteration |
| `mix_steps` | integer | `3700000` | 1 to 1073741824 | mix: steps of the eight lanes per iteration |
| `sort_elements` | integer | `65536` | 16 to 67108864 | sort: array length (32-bit values) |
| `sort_rounds` | integer | `110` | 1 to 65536 | sort: sorts per iteration |
| `chase_size_kib` | integer | `8192` | 4 to 1048576 | chase: buffer per worker in KiB (picks the cache level) |
| `chase_hops` | integer | `2000000` | 1 to 2147483648 | chase: dependent loads per iteration |

### `cpu.heat` — CPU Heat

Use it to find out whether cooling, power limits and an undervolt hold at the CPU's peak power and heat. Errors mean the
undervolt or Curve Optimizer is too aggressive: back it off and retest. Throttling or a low score points to cooling:
check the cooler mount, paste and fan curve.

Forward/inverse radix-2 FFT round-trips in f64 on every thread, with runtime SSE2/AVX2/AVX-512 dispatch (`isa`) and a
size that stays in L2; the output is compared bit-for-bit with a golden result.

Stresses: CPU cores · floating-point SIMD (SSE2/AVX2/AVX-512) · L2 cache · maximum heat.

Throughput unit: `flop`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `isa` | string | `auto` | `auto`, `sse2`, `avx2`, `avx512` |  |
| `size_log2` | integer | `13` | 4 to 22 |  |
| `rounds` | integer | `1400` | 1 to 65536 |  |

### `cpu.memory` — CPU + Memory

Use it to find out whether the CPU and memory hold up together under application-style work. It catches errors that
appear only when the cores and RAM are loaded together, for example an undervolt plus a memory tune that each passed
their own test. Errors mean one of the two is too aggressive: run `cpu.clock` and `mem.stability` to tell which part.
The GUI lists it under System.

Every thread works on its own working set (`size_mib`, 256 MiB by default) and repeats one pipeline over `records`
records: generate the records, run a floating-point pass over them, sort them by key, join them against a large hash
table (each record reads, checks and rewrites four table slots: two anywhere in the table and two in its first 1/64),
write them out as a byte stream, compress that stream into an in-memory log and decode an older log entry. The table
takes 3/4 of the working set or more and the log the rest, at most 64 entries. The memory uses ordinary 4 KiB pages. The
table and the log are built before timing starts, so setup does not count toward throughput. Every stage is checked:
each table slot carries a check word that is verified on every access, the sort is checked for order and for an
unchanged content checksum, the numeric stage is compared with results computed at the start, and each log entry's
checksum is compared when the entry is decoded later.

Every thread needs its own working set: threads x `size_mib` must fit in 75% of RAM, otherwise the run stops before it
starts. Lower `--threads` or `size_mib`.

Stresses: CPU cores · RAM · L2/L3 cache · integer and floating-point math · branch prediction · high heat.

Throughput unit: `records`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `size_mib` | integer | `256` | 16 to 16384 | Working set per thread in MiB |
| `records` | integer | `65536` | 1024 to 1048576 | Records per iteration |

## Memory

Memory workloads allocate a buffer per worker. `size_mib` and `memory_pct` decide how much memory is used. Close other
applications before running `mem.stability`. Large pages (`pages=large`) need the Windows "Lock pages in memory" right
and a new logon after it is granted.

### `mem.bandwidth` — Memory Bandwidth

Use it to measure how fast data moves between the CPU and RAM, to compare EXPO/XMP profiles, FCLK and channel setups. A
low result: check that the memory profile is enabled and the DIMMs sit in the recommended slots. A checksum error means
unstable memory: run `mem.stability`. Each kernel is scored against its own reference. The references for the
`cpu.clock` `cycle` and `chase` methods, the `mem.bandwidth` `write`, `copy`, `write_nt` and `copy_nt` kernels,
`gpu.raster` and `gpu.ray` were measured on the reference system with the owner's tuning (GPU tune, PBO Curve
Optimizer -25/-20 per CCD, manual memory tune), not at stock.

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
| `pages` | string | `auto` | `auto`, `large`, `normal` | Page size; large needs the "Lock pages in memory" right and a new sign-in |
| `numa` | string | `auto` | `auto`, `local`, `remote` | RAM placement: auto, the worker's NUMA node (local) or the next one (remote) |

### `mem.latency` — Memory Latency

Use it to measure how long the CPU waits for each RAM read, in nanoseconds, to compare timings and gear modes. A high
result: check the timings, gear mode and FCLK. A rank-check error means unstable memory: run `mem.stability`.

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
| `pages` | string | `auto` | `auto`, `large`, `normal` | Page size; large needs the "Lock pages in memory" right and a new sign-in |
| `numa` | string | `auto` | `auto`, `local`, `remote` | RAM placement: auto, the worker's NUMA node (local) or the next one (remote) |

### `mem.stability` — Memory Stability

Use it to find out whether RAM returns bit errors after tuning. Any error means the memory is unstable: loosen the
timings or raise the voltage, then retest one DIMM per slot to find a bad module. It is a test, not a benchmark: it has
no score.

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
| `memory_pct` | integer | `50` | 1 to 75 | Share of RAM to test, all workers together; ignored if size_mib > 0 |
| `size_mib` | integer | `0` | 0 to 16384 | Buffer per worker in MiB; 0 = use memory_pct |
| `pages` | string | `auto` | `auto`, `large`, `normal` | Page size; large needs the "Lock pages in memory" right and a new sign-in |
| `numa` | string | `auto` | `auto`, `local`, `remote` | RAM placement: auto, the worker's NUMA node (local) or the next one (remote) |

`test` options:

- `cycle`: Default. Moving inversions, random and address in turn; the general check.
- `moving_inversions`: Fixed patterns, then inverted. Finds stuck or interfering bits; 71 rounds for all.
- `random`: Fresh random data each round. Best for rare errors from overclocks or tight timings.
- `address`: Each word holds its own offset. Finds data landing in the wrong place.

## GPU

Eight GPU workloads cover the shader cores, heat and power, 3D rendering, ray tracing, a mixed raster and ray-traced
scene, VRAM stability, VRAM bandwidth and the PCIe link. All of them run one worker. The `device` parameter picks the
GPU by its position in the Windows high-performance order (Direct3D's adapter order: the fastest GPU first, software
adapters skipped), the same GPU in both graphics APIs. With the default of `-1` the workload uses the first GPU it can
run on. GPU load is not a substitute for the vendor's own diagnostics.

`gpu.compute`, `gpu.heat`, `gpu.vram`, `gpu.bandwidth` and `gpu.pcie` use Vulkan compute only. `gpu.raster` and
`gpu.ray` take an `api` parameter: `d3d12` (DirectX 12, the default) or `vulkan`. There is no fallback: if the API you
chose cannot run on the machine, `prepare` fails with an Unsupported error that names the other API to try
(`api=vulkan`). Vulkan 1.3 dynamic rendering is needed for `gpu.raster`, and the ray query extensions
(`VK_KHR_ray_query`) or DXR 1.1 inline ray queries for `gpu.ray`. `gpu.mixed` runs on DirectX 12 only (DXR 1.1 and
logic ops in the output merger) and has no `api` parameter; on a machine without that it is Unsupported.

The default raster and ray scenes render at 1920x1080 and are sized for about 60 FPS on a budget GPU (RTX 4060
class; estimated by scaling from the reference RTX 5080, where they run at about 215 FPS (raster) and about 320
(D3D12) to 520 (Vulkan) FPS (ray)). Faster GPUs are not capped and run at a higher frame rate. On a slower GPU
lower `width` and `height` or the scene knobs; when a frame is too slow, the `prepare` error says which knobs to lower.

### `gpu.compute` — GPU Compute

Use it to check that the shader cores are stable and fast at raw math. Any error means the core overclock or undervolt
is unstable: lower the core offset or undo the undervolt. A low score next to the reference or your history: check
clocks, power limit and temperatures. Runs long math chains on every shader core and compares every result bit for bit
with a stored golden.

The `math` parameter picks the chain. `fp32` runs chaotic logistic-map multiply/FMA chains on 32-bit floats. `fp16`
runs coupled logistic-map chains on packed half-precision pairs (needs the Vulkan `shaderFloat16` feature). `int32`
runs bijective 32-bit integer hash chains (shift, xor, multiply). Every iteration's result is read back and compared
bit for bit with a golden captured at prepare, which also checks that two identical runs agree. Each `math` has its own
reference score and its own unit.

Stresses: GPU shader cores · FP32, FP16 or INT32 math · moderate GPU heat.

Throughput unit: `FLOP` (`IOP` for `math=int32`).

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `math` | string | `fp32` | `fp32`, `fp16`, `int32` | Math type |
| `elements` | integer | `4194304` | 4096 to 33554432 | Work size in 32-bit values (fp16 packs two halves in each), a multiple of 1024 |
| `inner_iters` | integer | `1024` | 1 to 65536 | Math steps per dispatch |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |
| `target_ms` | integer | `50` | 10 to 250 | Target GPU time per batch, in ms |

`math` options:

- `fp32`: Default. 32-bit float multiply-add.
- `fp16`: Packed half-precision multiply-add (needs shaderFloat16).
- `int32`: 32-bit integer hash.

### `gpu.heat` — GPU Heat

Use it to check that cooling and power delivery hold the GPU at maximum power. Errors mean the GPU is unstable at full
power: back off the overclock or undervolt, or check the power supply. Clocks that fall as temperatures rise point to
cooling or the power limit. Mixes FP32 multiply-add chains, INT32 hash chains and random VRAM reads in one kernel and
checks the results on the GPU every pass.

The load is a sustained maximum-power Vulkan compute kernel. The full state is compared with a golden held in GPU
memory by a check pass after every iteration; only a small error report is read back. It is the GPU workload that
`sys.power` runs by default.

Stresses: GPU power delivery · GPU cooling · GPU shader cores · maximum GPU heat.

Throughput unit: `FLOP`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `vram_mib` | integer | `512` | 16 to 2048 | Size of the VRAM read buffer in MiB (a power of two) |
| `lanes` | integer | `1048576` | 16384 to 16777216 | GPU threads (a multiple of 256) |
| `alu_steps` | integer | `1536` | 1 to 4096 | Math steps per memory round |
| `inner_iters` | integer | `8` | 1 to 65536 | Memory rounds per dispatch |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |
| `target_ms` | integer | `100` | 10 to 250 | Target GPU time per batch, in ms |

### `gpu.raster` — GPU Raster

Use it to check that the GPU is stable and fast under a game-like 3D load. Errors mean the core overclock or undervolt
fails under 3D: back off. A low score points to throttling, the power limit or the driver. A wide frame-time spread
shows stutter. Renders a scene of animated objects off-screen with depth test and lighting, and checks the image on the
GPU against a golden. Runs on DirectX 12 or Vulkan (`api`).

The scene is an animated grid of procedurally generated tori with depth testing and a Blinn-Phong pixel shader with
extra procedural ALU work, rendered frame after frame off-screen (no window unless `visible` is on). The color logic
op is XOR (on an R8G8B8A8_UINT render target in Direct3D 12), so the final image accumulates every fragment of every
frame; it is compared with a golden held in GPU memory by a check pass after every iteration and only a small error
report is read back. Every `shade_iters` round of the pixel shader feeds a quarter of each pixel's colour, so the
check covers all of them.

The default scene is 1920x1080 with 300 shading rounds and runs at about 215 FPS on the reference RTX 5080
(estimated about 60 FPS on an RTX 4060 or RX 7600). Each `api` is scored against its own reference.

Each iteration also records the GPU time of every frame as a frame-time histogram (metrics `ft_min_ms`,
`ft_max_ms`, `ft_first_ms`, `ft_hist_<i>`; log buckets, 8 per octave from 1 µs) when the GPU supports
timestamps; frames are rendered offscreen back to back, so this is GPU render time per frame, not display frame
pacing.

Visible mode (`visible`, off by default): a window shows the scene once per batch (about 1000/`target_ms` updates per
second) with the FPS (full frames per second at the current resolution) in its title. The shown frame is an extra
untimed pass outside the checked stress pass: one opaque frame without the XOR op and without the `shade_iters`
rounds, so the verification and the frame-time histogram are unchanged. Presenting adds wall time, so the score is
lower and carries the custom-settings caveat. There is no vsync cap (tearing on Direct3D 12, an IMMEDIATE or MAILBOX
present mode on Vulkan). Closing the window hides it and the run continues. Windows only; if the GPU or driver cannot
present, the run fails at prepare.

Stresses: GPU 3D pipeline · GPU shader cores · game-like load · high GPU heat.

Throughput unit: `pixel`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `api` | string | `d3d12` | `d3d12`, `vulkan` | Graphics API |
| `width` | integer | `1920` | 64 to 7680 | Render width in pixels |
| `height` | integer | `1080` | 64 to 4320 | Render height in pixels |
| `objects` | integer | `1024` | 1 to 65536 | Objects in the scene |
| `detail` | integer | `48` | 3 to 256 | Mesh detail (2 × detail² triangles per object) |
| `shade_iters` | integer | `300` | 0 to 1024 | Shading work per pixel |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |
| `target_ms` | integer | `100` | 10 to 250 | Target GPU time per batch, in ms |
| `visible` | boolean | `false` | `true`, `false` | Show the scene in a window while it runs (slower; the score gets a caveat) |

`api` options:

- `d3d12`: Default. DirectX 12 (Windows only).
- `vulkan`: Vulkan 1.3 dynamic rendering.

### `gpu.ray` — GPU Ray

Use it to check that the ray-tracing units are stable and fast. They can fail before the shader cores on an overclock or
undervolt, so errors here mean back off even when other GPU tests pass. A low score points to throttling or the power
limit. Traces several rays per pixel through a scene of objects with inline ray queries and checks the image on the GPU
against a golden. Runs on DirectX 12 or Vulkan (`api`).

The scene is a device-built acceleration structure of instanced, procedurally generated tori, traced from an
orthographic camera, one thread per pixel, with several data-dependent rays per pixel per frame (`VK_KHR_ray_query` in
a compute shader on Vulkan, DXR 1.1 inline ray queries on Direct3D 12); every hit is folded into a per-pixel hash. The
result of each iteration is compared with a golden held in GPU memory by a check pass and only a small error report is
read back. Throughput is reported in rays.

The default scene is 1920x1080 with 15 rays per pixel and runs at about 320 FPS (D3D12) and 520 FPS (Vulkan) on the
reference RTX 5080 (estimated about 60 FPS on an RTX 4060 and about 45 FPS on an RX 7600, whose ray tracing is
slower). Each `api` is scored against its own reference.

On NVIDIA GPUs the Vulkan path starts about 1.5x slower on every new device and speeds up after several seconds of
tracing (a driver effect seen on the reference RTX 5080; Direct3D 12 does not do this). So each repeat's preparation
ends by running the measured frames until the speed-up has happened (about 5-8 s at the default `target_ms`, longer
with larger `target_ms`; at most 12 s plus 50 submits; not measured, but checked like every iteration). After the
speed-up the frames per submit are re-sized to the fast speed so each submit again fills `target_ms`, except when
less of the warm-up budget is left than the speed-up took (at large `target_ms`, such as 400). The reported rate is
the steady one and does not depend on the repeat length.

Each iteration also records the GPU time of every frame as a frame-time histogram (metrics `ft_min_ms`,
`ft_max_ms`, `ft_first_ms`, `ft_hist_<i>`; log buckets, 8 per octave from 1 µs) when the GPU supports
timestamps; frames are rendered offscreen back to back, so this is GPU render time per frame, not display frame
pacing.

Visible mode (`visible`, off by default): a window shows the scene once per batch (about 1000/`target_ms` updates per
second) with the FPS (full frames per second at the current resolution and rays) in its title. The shown frame is an
extra untimed pass outside the checked stress pass: primary-hit shading with one shadow ray per pixel, so the
verification and the frame-time histogram are unchanged. On Vulkan the window is drawn by a second device on the same
GPU with its own copy of the scene, so the checked device never presents (presenting from it made NVIDIA drivers
return slightly different ray hits). Presenting adds wall time, so the score is lower and carries the custom-settings
caveat. There is no vsync cap (tearing on Direct3D 12, an IMMEDIATE or MAILBOX present mode on Vulkan). Closing the
window hides it and the run continues. Windows only; if the GPU or driver cannot present, the run fails at prepare.

Stresses: GPU ray-tracing units · high GPU heat.

Throughput unit: `ray`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `api` | string | `d3d12` | `d3d12`, `vulkan` | Graphics API |
| `width` | integer | `1920` | 64 to 7680 | Image width in pixels |
| `height` | integer | `1080` | 64 to 4320 | Image height in pixels |
| `rays` | integer | `15` | 1 to 64 | Rays per pixel per frame |
| `objects` | integer | `4096` | 1 to 262144 | Objects in the scene |
| `detail` | integer | `64` | 3 to 512 | Mesh detail (2 × detail² triangles per object) |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |
| `target_ms` | integer | `100` | 10 to 2000 | Target GPU time per batch, in ms |
| `visible` | boolean | `false` | `true`, `false` | Show the scene in a window while it runs (slower; the score gets a caveat) |

`api` options:

- `d3d12`: Default. DirectX 12 (Windows only).
- `vulkan`: Vulkan.

### `gpu.vram` — GPU VRAM Stability

Use it to check that every VRAM bit is reliable. Any error means the memory clock or overclock is unstable: lower it.
Errors at stock clocks mean a faulty card. Writes solid, checker, walking-one, random and own-address patterns and their
inverses over most free VRAM and checks them on the GPU.

This is a clean-room VRAM pattern test (Vulkan compute); no compatibility or score parity with other GPU memory testers
is claimed. It fills most of the free VRAM budget with the patterns, each followed by its inversion. Every word is
checked on the GPU against its computed expected value in the same pass that writes the next pattern, so each pass
reads and writes all tested VRAM once; one iteration sweeps about 50 ms worth of VRAM chunks of the current pass.
Errors report the offset in the tested VRAM (not a physical address), expected/got and the flipped bits. Only errors
that escape the memory's own ECC/EDC and retry are visible. Close other GPU applications first: VRAM used by others
shrinks the budget, and Windows can page an over-committed allocation to system memory.

Stresses: VRAM stability · GPU memory controller · moderate GPU heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `test` | string | `cycle` | `cycle`, `solid`, `checker`, `walking`, `random`, `address` | Test pattern |
| `vram_pct` | integer | `80` | 1 to 95 | Share of free VRAM to test, in percent; ignored if size_mib > 0 |
| `size_mib` | integer | `0` | 0 to 262144 | VRAM to test, in MiB; 0 = use vram_pct |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |

`test` options:

- `cycle`: Default. All five patterns in turn; the general check.
- `solid`: All zeros, then all ones. Finds bits stuck at 0 or 1.
- `checker`: Alternating bits. Finds neighbouring bits that disturb each other.
- `walking`: One set bit that moves each round. Finds faulty data lines; 32 rounds for all.
- `random`: Fresh random data each round. Best for rare overclock or undervolt errors.
- `address`: Each word holds its own index. Finds data landing in the wrong place.

### `gpu.bandwidth` — GPU VRAM Bandwidth

Use it to measure how fast the GPU moves data through its VRAM, and to compare a memory overclock or a card against the
reference. A low rate next to the reference or your history: check the memory clock, power limit and other programs
using the GPU. Errors mean the VRAM or its clock is unstable; `gpu.vram` remains the stability test. It streams a large
block of VRAM in place (read and write, MiB/s) and verifies every pass.

The working set is sized automatically (up to 1 GiB, at most half of the free VRAM, so the desktop keeps its memory);
256 MiB is still several times the largest GPU cache. Without `VK_EXT_memory_budget` it uses 256 MiB. Each iteration is
one submission: many passes that read and write every word of the set once, then one check pass that reads it again.
Every word has a value computed from its index and the number of passes done, so no copy of the data is kept. The
check counts every wrong word exactly on the GPU, reports the offset in the working set (not a physical address),
expected/got and the flipped bits, and rewrites a wrong word so it is counted once. The throughput counts the bytes
read and written by the passes plus the check read. Only errors that escape the memory's own ECC/EDC and retry are
visible. A GPU that never has 512 MiB of VRAM is Unsupported; too little free VRAM right now is a Resource error.

Stresses: VRAM bandwidth · GPU memory controller.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `size_mib` | integer | `0` | 0 to 2048 | Working set in MiB; 0 = automatic (up to 1024, at most half of the free VRAM) |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |

### `gpu.mixed` — GPU 3D Mixed

Use it to load the GPU the way a modern ray-traced game does: rasterisation, ray tracing and memory reads at the same
time, on data too large for the GPU caches, so the VRAM speed matters. Errors mean the core or memory overclock or
undervolt fails under a combined load: back off. A low score points to throttling, the power limit, the VRAM clock or
the driver. It renders one 3D scene off-screen, frame after frame, and checks the image on the GPU against a golden.
It runs on DirectX 12 only (DXR 1.1 inline ray queries and logic ops in the output merger); there is no `api`
parameter, and a machine without them is Unsupported. The score is a clean-room measurement of this workload and is not
comparable with the score of any other benchmark.

The scene is a room around the camera with `objects - 1` more finely tessellated, displaced spheres in it. Every
triangle is rasterised and every pixel shader invocation also traces a chain of `rays` reflection rays and one shadow
ray with `RayQuery` against the same geometry, so the rasteriser, the ray-tracing units and the memory system work
together. The pixel shader reads its colours from a large texel buffer (the primary fetch and every ray hit sample it
at scattered places) and runs `shade_iters` rounds of ALU work. Nothing in the scene is cacheable: at the default the
BLAS (the ray-tracing structure) is about 280 MiB, the triangle buffers about 80 MiB and the texels 1 GiB, far larger
than the GPU caches. On the reference RTX 5080 about 31 % of the frame time goes to reading the texels from VRAM
instead of from the cache (the rate at 1 GiB of texels against the rate at 1 MiB), and the BLAS read by the ray
traversal adds to that; the rest is raster, ray-box and ray-triangle work and shading. Its share is an estimate, not a
split of the score.

The colour logic op is XOR (on an R8G8B8A8_UINT render target), so the final image accumulates every fragment of every
frame; it is compared with a golden held in GPU memory by a check pass after every iteration and only a small error
report is read back. The golden comes from the first two complete runs in `prepare`, which must be bit-identical;
otherwise `prepare` fails with a hardware-fault error ("GPU frame not deterministic"). The shading rounds and every
ray feed the output, so the check covers all of them. Each iteration also records the GPU time of every frame as a
frame-time histogram, like `gpu.raster`.

The scene needs about 1.7 GiB of free VRAM at the default settings (the larger of the build peak and the steady state,
plus a 256 MiB margin). A GPU that can never hold it (more than its dedicated VRAM or budget) is Unsupported, and a
GPU that has too little VRAM free right now is a Resource error: close other programs or lower `texture_mib`, `detail`
or `objects`. `prepare` takes about a second. The default scene is 1920x1080 and a frame takes about 6 ms on the
reference RTX 5080 (about 3.5e8 pixels per second); a frame that would need more than 250 ms is Unsupported and the
error says which knobs to lower.

Stresses: GPU 3D pipeline · GPU ray-tracing units · VRAM speed · high GPU heat.

Throughput unit: `pixel`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `width` | integer | `1920` | 64 to 7680 | Render width in pixels |
| `height` | integer | `1080` | 64 to 4320 | Render height in pixels |
| `detail` | integer | `1536` | 16 to 4096 | Mesh detail (about 2 × detail² triangles per object) |
| `objects` | integer | `2` | 1 to 64 | Objects in the scene (the first is the room around the camera) |
| `texture_mib` | integer | `1024` | 1 to 1024 | Texture data in MiB |
| `rays` | integer | `2` | 0 to 16 | Ray-traced reflections per pixel |
| `shade_iters` | integer | `64` | 0 to 1024 | Shading work per pixel |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |
| `target_ms` | integer | `100` | 10 to 250 | Target GPU time per batch, in ms |

### `gpu.pcie` — GPU PCIe Link

Use it to check that the PCIe link runs at full speed and moves data intact. A low rate points to a card that is not
fully seated, the wrong slot, a riser or the BIOS link setting (see `stressbench pcie`). Errors point to a link or riser
fault. Copies host to device, device to host and both at once through system memory and checks every copy.

It measures host to device, device to host and simultaneous both-direction copy bandwidth (Vulkan) between system-memory
staging buffers and VRAM, and verifies that the copied data arrives intact. The staging buffers are required to be
system memory (not DEVICE_LOCAL), so every copy crosses the PCIe link; on an integrated/UMA GPU the workload fails
with an Unsupported error because nothing would cross a bus. The bidirectional phase is one submission with both
copies; the driver or copy engine may serialize them on a single queue. A degraded link (lower generation or width)
shows up as a throughput drop. The headline MiB/s is the whole-iteration rate and includes the content check; the
exact per-direction rates are in the iteration metrics `result.h2d_gbs`, `result.d2h_gbs` and `result.bidir_gbs`
(GB/s). The check validates the final contents of each copy path, one sixteenth of the buffer per iteration
(rotating slice), not every rep. To read the current link state use `stressbench pcie`.

Stresses: PCIe link · RAM to VRAM copies · light heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `size_mib` | integer | `256` | 16 to 2048 | Copy size in MiB |
| `reps` | integer | `16` | 1 to 64 | Timed rounds per iteration |
| `device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = the first GPU this workload can use) |

## System

System workloads load several components at once by delegating to the workloads above.

### `sys.power` — System Power

Use it to find out whether the power supply and the board's VRMs hold with the CPU, RAM and GPU loaded at once. A crash,
reboot or errors: run `cpu.heat`, `mem.stability` and `gpu.heat` one at a time to isolate the part; if each passes
alone, suspect the PSU. It is a test, not a benchmark: it has no score.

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

The run total adds up different units. The app's header shows the power figures (CPU + GPU power, CPU package power,
GPU power) instead; the summed rate is on the Overview's throughput graph and the Table page, and in History's "Mean"
line. Reports and the History run detail add a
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
  of the mixed total points to the per-role drift lines (History, the run report and the end of a stored CLI run, not
  with `--no-store`; the live view shows the run total on the Overview's throughput graph and the Table page only).
  Per-role drift classifies a drop with the CPU role's
  effective clock (pinned runs only: it is the active clock of the cores the CPU role's workers ran on) and the GPU
  role's NVML clock; the memory role has no reference clock. A pinned `sys.*` run with a CPU role gets a per-core
  quality map of the CPU role's workers; cores used only by the other roles show no iterations. When CPU-role workers
  share SMT siblings with another role's workers, the per-core clock and power telemetry reflects both roles.
- Compare and regression use the run total of all roles, so a change in one role is diluted by the others. The
  configuration key uses each role's resolved sub-parameters (an omitted sub-parameter equals its default set
  explicitly), the stressed GPU's identity (`gpu_device` itself is not compared) and the memory role's effective page
  kind.

Example with a params file (`sys.json`):

```
{ "mem_threads": 4, "gpu_device": 1, "cpu_params": { "size_log2": 14 }, "mem_params": { "memory_pct": 25 } }
```

```
stressbench run sys.power --params-file sys.json --duration 10m
stressbench run sys.power -p mem_threads=4 -p gpu_device=1 --duration 10m
stressbench run sys.power -p gpu_workload=none --threads 8 --duration 60s
```

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `cpu_workload` | string | `cpu.heat` | any `cpu.*` workload | CPU workload |
| `mem_workload` | string | `mem.stability` | any `mem.*` workload | Memory workload |
| `gpu_workload` | string | `gpu.heat` | any `gpu.*` workload, `none` | GPU workload (none = no GPU load) |
| `mem_threads` | integer | `2` | 0 to 256 | Memory workload threads (0 = no memory load) |
| `gpu_device` | integer | `-1` | -1 to 15 | GPU to use, in Windows high-performance order (-1 = auto) |
| `cpu_params` | object | `{}` | the chosen CPU workload's parameters | CPU workload parameters; omitted keys use defaults |
| `mem_params` | object | `{}` | the chosen memory workload's parameters | Memory workload parameters; omitted keys use defaults |
| `gpu_params` | object | `{}` | the chosen GPU workload's parameters, without `device` | GPU workload parameters, without device |

## Storage

Storage workloads create a test file in the directory given by the `dir` parameter. The default (empty) uses the
temp directory, so the drive that holds it is the one tested. Point `dir` at a folder on the drive you want to test.
In the GUI, pick the drive under "Drive to test" (it shows each drive letter's physical drive, bus and free space; the
drive holding the temp folder uses the temp folder, other drives get the test file in their root folder); `dir` still
accepts any folder.
The file is deleted when the workload closes. `file_mib` is per worker, and the engine defaults storage workloads to
one worker. Write kernels consume drive endurance. Make sure the drive has enough free space for `file_mib`.

### `storage.responsiveness` — Storage Responsiveness

Use it to measure small random reads and writes (IOPS), the speed that makes everyday use feel snappy. A low result:
check the drive temperature, or free up space on a nearly full drive. A verify error means a drive fault.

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
| `dir` | string | (empty) |  | Folder for the test file; empty = temp folder |
| `kernel` | string | `read` | `read`, `write`, `mixed` |  |
| `read_pct` | integer | `70` | 0 to 100 | Read percentage when kernel = mixed |
| `block_kib` | integer | `4` | 4 to 1024 |  |
| `qd` | integer | `32` | 1 to 256 | Queue depth (requests in flight) |
| `file_mib` | integer | `1024` | 8 to 1048576 | Test file size per worker in MiB |
| `ops` | integer | `65536` | 1 to 10000000 | I/Os per iteration |
| `check` | string | `full` | `full`, `header` | Verify every word (full) or only each 4 KiB header |
| `write_through` | boolean | false |  | Force writes to the media (slower on drives with a write cache) |

### `storage.throughput` — Storage Throughput

Use it to measure the drive's top sequential read or write speed. A low result: check the PCIe link speed and slot, or
whether the drive is hot. A verify error means a drive, cable or controller fault.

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
| `dir` | string | (empty) |  | Folder for the test file; empty = temp folder |
| `kernel` | string | `read` | `read`, `write` |  |
| `block_kib` | integer | `1024` | 4 to 65536 |  |
| `qd` | integer | `8` | 1 to 256 | Queue depth (requests in flight) |
| `file_mib` | integer | `1024` | 8 to 1048576 | Test file size per worker in MiB |
| `check` | string | `full` | `full`, `header` | Verify every word (full) or only each 4 KiB header |
| `write_through` | boolean | false |  | Force writes to the media (slower on drives with a write cache) |

### `storage.sustained` — Storage Sustained

Use it to find where the drive's fast SLC write cache runs out and how fast it writes after that. It writes 64 GiB per
repeat by default, which wears the drive. An early drop is normal for DRAM-less and QLC drives; a verify error means a
drive fault. It is a test, not a benchmark: it has no score.

Writes a large test file that is NOT prefilled sequentially exactly ONCE, in window_mib windows (one iteration per
window), and records the MiB/s of every window to find the SLC-cache cliff: the first sustained drop (confirm
consecutive windows) below drop_pct percent of the plateau, where the plateau is the maximum median of the last three
windows, first set at the 3rd window, so caches smaller than three windows are missed (use a smaller window_mib).
When the whole file is written, one untimed check reads it all back and verifies every block (no further
endurance use), and the workload ends there, even if a timed or stress run's time limit has not been reached. The
headline MiB/s is the write speed of the windows written. The results are the result.* metrics of the latest
iteration (plateau_mibs, cliff_detected, cliff_gib, post_cliff_mibs, write_pass_complete, first_pass_gib). A run
stopped, or cut by its time limit or --iterations, before the file is fully written reports the speed of what it
wrote, with write_pass_complete = 0 and without the full check. Use --repeats 1 or stress mode: each repeat
re-creates the file, with a cache drained by the previous repeat. During the write pass verification re-reads only 1
in 64 blocks; the final check re-reads all of them. file_mib (default 65536 = 64
GiB) is written once per repeat and counts against drive endurance. Idle the drive first, since SLC caches recover
when idle; dynamic SLC caches scale with free space, so a cliff may not appear within file_mib. Runs with one worker
only (the drive's cache is shared). The file is created with SetFileValidData when the process is elevated
(SeManageVolumePrivilege), which skips zeroing: not-yet-written ranges then hold stale disk contents. The workload
never reads a block it did not write and the file is deleted on close. After a crash or power loss it stays in the
test directory (the temp directory by default, which is user-ACL'd) with that stale data in its unwritten tail
until the next storage run in the same directory deletes it (a leftover that no running process holds open).
result.valid_data_preset = 1 confirms the preset was applied; 0 means it was not (not elevated, or the file system refused), which can roughly halve the
measured write speed, so plateau and cliff results are then not representative.

Stresses: SSD write cache (SLC) · sustained writes · high drive heat.

Throughput unit: `MiB`.

| Parameter | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `dir` | string | (empty) |  | Folder for the test file; empty = temp folder |
| `file_mib` | integer | `65536` | 8 to 1048576 | Test file size per worker in MiB |
| `kernel` | string | `write` | `write` |  |
| `block_kib` | integer | `1024` | 4 to 65536 |  |
| `qd` | integer | `8` | 1 to 256 | Queue depth (requests in flight) |
| `window_mib` | integer | `1024` | 16 to 16384 | MiB written per measurement |
| `drop_pct` | integer | `70` | 10 to 95 | Speed below this percent of the fast phase counts as the cliff |
| `confirm` | integer | `3` | 1 to 20 | Slow measurements in a row that confirm the cliff |
| `check` | string | `full` | `full`, `header` | Verify every word (full) or only each 4 KiB header |
| `write_through` | boolean | false |  | Force writes to the media (slower on drives with a write cache) |

## Plugin workloads

Plugins can add workloads. Plugin workload ids have the form `<class>.<vendor>.<name>`. They appear in
`stressbench list` and in the GUI Run picker when the plugin is loaded. See [plugins.md](plugins.md).
