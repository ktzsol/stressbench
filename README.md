# Stressbench

Stressbench is a Windows 11 stress and benchmark harness for the CPU, memory, GPU and storage, with hardware
sensors. Every workload verifies its own results and reports throughput. Runs are stored locally, so you can look at
history, compare configurations and find regressions.

It has a graphical interface (`stressbench-gui`) and a command-line tool (`stressbench`).

## What it does not do

- It never changes hardware settings: no clocks, voltages or fan control.
- Its numbers are not comparable with Cinebench, 3DMark or other tools. There is no score parity with them.
- It is not a substitute for vendor diagnostics.

## Requirements

- Windows 11 x64 and administrator rights. Both `stressbench.exe` and `stressbench-gui.exe` ask for elevation.
- PawnIO 2.2.0 or newer for AMD or Intel CPU sensors, DIMM SPD reads and machine-check (MCA) banks. It is optional.
  Without it Stressbench still runs, and prints a hint where a feature needs it.
- NVIDIA GPU sensors use NVML, which comes with the NVIDIA driver.
- GPU workloads use Vulkan; `gpu.raster` and `gpu.ray` run on Direct3D 12 (the default) or Vulkan (`api`). The
  ray-tracing workload needs a GPU and driver with ray query support, and `gpu.compute` with `math=fp16` needs the
  Vulkan `shaderFloat16` feature. See [docs/workloads.md](docs/workloads.md).

## Install

- Installer: installs to Program Files and can download and install PawnIO for you (the PawnIO setup is checked
  against a SHA-256 hash and is never bundled).
- Portable zip: unpack it anywhere. It does not install PawnIO, so install PawnIO yourself if you want the sensors
  above.
- The installer and the executables are not code-signed. Windows SmartScreen may show "Windows protected your PC" the
  first time: choose More info, then Run anyway.

Source code: https://github.com/ktzsol/stressbench

## Quick start

Start the GUI with `stressbench-gui`. Or use the CLI from an elevated terminal:

```
stressbench list
stressbench describe cpu.heat
stressbench run cpu.heat --duration 10s --no-store
stressbench run cpu.heat --mode bench --duration 10s --label A
stressbench run cpu.heat --mode bench --duration 10s --label B
stressbench history
stressbench compare --label A --label B
stressbench report run <id>
```

`--no-store` makes a throwaway run: nothing is written to the database. Without it, the run is stored and its id is
printed. To compare two configurations, change something on the machine between the `A` and `B` runs (a BIOS or driver
setting, for example) and keep the run options identical. `compare` groups the runs by label and refuses runs whose
options differ unless you pass `--allow-mixed`. Each label needs at least two repeats for a confidence interval, which
is why the example uses `--mode bench` (three repeats by default; `--repeats` also works). See
[docs/results.md](docs/results.md).

`stressbench report run <id>` takes the id of a stored run (see `stressbench history`). The full list of options is in
[docs/cli.md](docs/cli.md).

## Workloads

The 18 built-in workloads are listed below. Details, parameters and defaults are in [docs/workloads.md](docs/workloads.md).

| Class | Workload | What it is for |
|---|---|---|
| CPU | `cpu.clock` | Simple integer operations to maximize clock speeds. |
| CPU | `cpu.heat` | Heavy floating point operations to maximize heat. |
| CPU | `cpu.memory` | Application-style data processing to stress the CPU and memory together. |
| Memory | `mem.bandwidth` | Streaming reads and writes to maximize memory bandwidth. |
| Memory | `mem.latency` | Dependent random reads to measure memory latency. |
| Memory | `mem.stability` | Pattern writes and checks to expose RAM bit errors. |
| GPU | `gpu.compute` | Long shader math chains to maximize GPU compute throughput. |
| GPU | `gpu.heat` | Mixed shader math and VRAM reads to maximize GPU power and heat. |
| GPU | `gpu.raster` | Game-like 3D rendering to maximize rasterization throughput. |
| GPU | `gpu.ray` | Ray-traced rendering to maximize load on the ray-tracing units. |
| GPU | `gpu.vram` | Pattern writes and checks to expose VRAM bit errors. |
| GPU | `gpu.bandwidth` | Streams a large block of VRAM in place to measure memory bandwidth. |
| GPU | `gpu.mixed` | A raster and ray-traced 3D scene on data too large for the GPU caches. |
| GPU | `gpu.pcie` | Host-to-GPU and GPU-to-host copies to maximize PCIe transfer rate. |
| Storage | `storage.responsiveness` | Small random reads and writes to maximize drive IOPS. |
| Storage | `storage.sustained` | Long sequential writes to exhaust the drive's fast write cache. |
| Storage | `storage.throughput` | Large sequential reads or writes to maximize drive throughput. |
| System | `sys.power` | CPU, memory and GPU loads at once to maximize total system power draw. |

The 4 benchmarks each run a fixed mix of these loads and are described in [docs/benchmarks.md](docs/benchmarks.md).

| Hardware | Benchmark | What it is for |
|---|---|---|
| CPU | `bench.cpu` | Single-thread, integer, vector and memory loads in turn to rate the whole CPU. |
| Memory | `bench.memory` | Read, write, copy and random-access loads in turn to rate memory speed. |
| GPU | `bench.gpu` | Compute, raster, ray-tracing, VRAM and 3D mixed loads to rate the whole GPU. |
| Storage | `bench.storage` | Sequential and random reads and writes in turn to rate the whole drive. |

Plugins can add more workloads. See [docs/plugins.md](docs/plugins.md).

## Where data lives

All in `%LOCALAPPDATA%\Stressbench`:

| Item | Location |
|---|---|
| Run database | `stressbench.db` |
| GUI settings | `gui-settings.json` (beside the database) |
| Crash log | `panic.log` (beside the database) |
| Run bundles | `bundles\` |
| Reports | `reports\` |

Use `--db <path>` to work with another database file.

## Documentation

- [docs/cli.md](docs/cli.md): command-line reference.
- [docs/workloads.md](docs/workloads.md): the built-in workloads and their parameters.
- [docs/benchmarks.md](docs/benchmarks.md): the four benchmarks, their parts and how they are scored.
- [docs/suites.md](docs/suites.md): suites, named sequences of workload steps, and how to run them.
- [docs/safety.md](docs/safety.md): safety notes and abort limits.
- [docs/results.md](docs/results.md): how to read results, reports and bundles.
- [docs/plugins.md](docs/plugins.md): writing and loading workload plugins.
- [docs/building.md](docs/building.md): building from source.

## Building from source

```
cargo build --release
```

This needs Rust 1.94 or newer (edition 2024). See [docs/building.md](docs/building.md).

To build and open the GUI from the current checkout in one step, run `.\dev.cmd` (see [docs/building.md](docs/building.md)).

## Licence

Stressbench is licensed under GPL-3.0-or-later (see `LICENSE`). The workloads are clean-room implementations. The
PawnIO modules shipped with the installer are LGPL-2.1. See `packaging/THIRD-PARTY-NOTICES.txt`.
