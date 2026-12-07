# Stressbench

Stressbench is a Windows 11 stress and benchmark harness for the CPU, memory, GPU and storage, with hardware
telemetry. Every workload verifies its own results and reports throughput. Runs are stored locally, so you can look at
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
- NVIDIA GPU telemetry uses NVML, which comes with the NVIDIA driver.
- GPU workloads use Vulkan. The workloads with the `.d3d12` suffix use Direct3D 12. The ray-tracing workloads need a
  GPU and driver with ray query support, and `gpu.fp16` needs the Vulkan `shaderFloat16` feature. See
  [docs/workloads.md](docs/workloads.md).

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
stressbench describe cpu.fft
stressbench run cpu.fft --duration 10s --no-store
stressbench run cpu.fft --mode bench --duration 10s --label A
stressbench run cpu.fft --mode bench --duration 10s --label B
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

The built-in workloads are listed below. Details, parameters and defaults are in [docs/workloads.md](docs/workloads.md).

| Class | Workload | What it does |
|---|---|---|
| CPU | `cpu.cache-latency` | Dependent pointer chase through a random permutation. |
| CPU | `cpu.fft` | Forward and inverse FFT round-trips in f64 with SIMD dispatch. |
| CPU | `cpu.int-mix` | Eight-lane integer multiply, rotate, popcount and divide mix. |
| CPU | `cpu.integer-hash` | Serial integer multiply and xor hash over a buffer. |
| CPU | `cpu.sort` | Repeated sort of random u32 values. |
| Memory | `mem.bandwidth` | Streaming read, write and copy bandwidth. |
| Memory | `mem.latency` | Dependent pointer chase through a large buffer. |
| Memory | `mem.pattern` | Pattern tester with inline checking of every word. |
| GPU | `gpu.fp16` | FP16 multiply and FMA chains (Vulkan). |
| GPU | `gpu.fp32` | FP32 multiply and FMA chains (Vulkan). |
| GPU | `gpu.int` | 32-bit integer hash chains (Vulkan). |
| GPU | `gpu.power` | Sustained maximum-power load: FMA, integer hash and VRAM reads. |
| GPU | `gpu.raster`, `gpu.raster.d3d12` | Offscreen rasterization of animated tori (Vulkan, D3D12). |
| GPU | `gpu.rt`, `gpu.rt.d3d12` | Ray-tracing load with inline ray queries (Vulkan, D3D12). |
| GPU | `gpu.vram` | VRAM pattern test. |
| GPU | `gpu.pcie` | Host↔GPU copy bandwidth over PCIe (Vulkan). |
| Storage | `storage.random` | Unbuffered random file I/O with verification. |
| Storage | `storage.seq` | Unbuffered sequential file I/O with verification. |
| Storage | `storage.slc` | Finds the SLC cache cliff of a drive. |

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
- [docs/safety.md](docs/safety.md): safety notes and abort limits.
- [docs/results.md](docs/results.md): how to read results, reports and bundles.
- [docs/plugins.md](docs/plugins.md): writing and loading workload plugins.
- [docs/building.md](docs/building.md): building from source.

## Building from source

```
cargo build --release
```

This needs Rust 1.94 or newer (edition 2024). See [docs/building.md](docs/building.md).

## Licence

Stressbench is licensed under GPL-3.0-or-later (see `LICENSE`). The workloads are clean-room implementations. The
PawnIO modules shipped with the installer are LGPL-2.1. See `packaging/THIRD-PARTY-NOTICES.txt`.
