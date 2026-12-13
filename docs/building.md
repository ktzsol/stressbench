# Building from source

## Prerequisites

- Windows 11 x64. Stressbench is a Windows program: it uses Windows APIs for topology, affinity, event logs and
  Direct3D 12.
- Rust 1.94 or newer (`rust-version` in the workspace `Cargo.toml`), edition 2024. Install it with `rustup`.
- A GPU with a Vulkan driver, and for `gpu.raster` and `gpu.ray` with `api=d3d12` (their default) a Direct3D 12 GPU,
  only to run the GPU workloads and the live GPU tests. Building does not need them.
- To package (zip or installer): cargo-about (`cargo install --locked --features cli cargo-about`).
- To make the installer: Inno Setup 7 (see "Packaging").

The repository is one Cargo workspace (`crates/*`). The SQLite library is bundled. The compiled GPU shaders are
committed, so no shader compiler is needed to build.

## Build and run

```
cargo build --release
```

This produces `stressbench.exe` (the CLI) and `stressbench-gui.exe` (the GUI) in `target\release`. A debug build with
`cargo build` puts them in `target\debug`. To build only one of them:

```
cargo build --release -p cli --bin stressbench
cargo build --release -p gui --bin stressbench-gui
```

Both executables ask for administrator rights, so run them from an elevated terminal (or accept the prompt).

The workspace's `.cargo/config.toml` links the C runtime statically (`+crt-static` for `x86_64-pc-windows-msvc`), so
the executables need no Visual C++ redistributable on the target machine. Cargo reads that file only when it runs from
the repository directory or below, and a `RUSTFLAGS` environment variable replaces those flags.

AMD or Intel CPU sensors, SPD reads and machine-check polling need PawnIO and its module files. The executables look for
the module files in a `pawnio-modules` folder next to the executable. Use `--pawnio-modules <dir>`, or the environment
variable `STRESSBENCH_PAWNIO_MODULES`, to point somewhere else. The installer and the portable zip ship the modules; a
plain `cargo build` does not, so a development build reports PawnIO as unavailable and runs without those features
unless you point it at the modules.

To build the current checkout and open the GUI in one step, run `dev.cmd` from the repository root. It builds
`stressbench-gui` (release; `-DevProfile` for a debug build) and starts it, which asks for administrator rights.
`-Modules <dir>` copies the PawnIO module files from `<dir>` next to the development executable, so later runs find
them; it defaults to `STRESSBENCH_PAWNIO_MODULES`. Other arguments go to the GUI. `-NoLaunch` builds without starting
it. It refuses to start while this build's `stressbench-gui` (or an elevated copy whose path it cannot read) is running,
because cargo cannot overwrite a running executable: close the GUI first.

```
.\dev.cmd -Modules <dir with the PawnIO .bin files>
.\dev.cmd
```

A GUI started this way uses your real history database, `%LOCALAPPDATA%\Stressbench\stressbench.db`: runs are saved
to it unless you untick "Save run to history". A development build with a newer database schema migrates that file
when it opens it, and an older release then cannot open it ("database schema version N is newer than supported M").

## Tests

```
cargo test --workspace
```

Tests that need real hardware, administrator rights or the live event log are marked `#[ignore]` and do not run by
default. They are run explicitly. The live test files are in `crates/*/tests/live*.rs`:

```
cargo test -p workloads-gpu --test live_vulkan -- --ignored --nocapture --test-threads=1
cargo test -p workloads-gpu --test live_d3d12 -- --ignored --nocapture --test-threads=1
cargo test -p telemetry --test live_amd -- --ignored --test-threads=1
```

Run live GPU tests one at a time (`--test-threads=1`): parallel tests share one GPU, and the printed throughput is
meaningless otherwise. The other live test files are `crates/pawnio/tests/live.rs`,
`crates/platform/tests/live.rs`, `crates/platform/tests/live_eventlog.rs`, `crates/telemetry/tests/live_nvml.rs` and
`crates/telemetry/tests/live_whea.rs`. A few unit tests inside `src/` are `#[ignore]` as well (for example the
event-log queries in `telemetry` and `store`); run them with `-- --ignored` for that crate. Read the `ignore` reason on
a test before you run it: some need administrator rights, and some write to the event log.

### Direct3D 12 debug layer

Set `STRESSBENCH_D3D12_DEBUG=1` to turn on the D3D12 debug layer for the Direct3D 12 workloads (`gpu.raster` and
`gpu.ray` with `api=d3d12`). It needs the Windows "Graphics Tools" optional feature. Without it the variable is
ignored.

```cmd
set STRESSBENCH_D3D12_DEBUG=1
```

In PowerShell:

```powershell
$env:STRESSBENCH_D3D12_DEBUG = "1"
```

### Vulkan validation layer

Set `STRESSBENCH_VK_VALIDATION=1` to run the Vulkan workloads with the Khronos validation layer
(`VK_LAYER_KHRONOS_validation`) and a debug messenger. This is a developer switch only. The layer comes with the
LunarG Vulkan SDK and is not shipped with Stressbench. As an alternative to installing the SDK, point
`VK_ADD_LAYER_PATH` at a folder that holds `VkLayer_khronos_validation.json` and its DLL.

Unlike the Direct3D 12 switch, this one is not ignored when the layer is missing: opening a Vulkan device then fails
with a configuration error, so a validation run can never pass without validating. Any validation ERROR fails the next
GPU submit with an `Internal` error that lists the first messages. Errors raised after the last submit are printed to
stderr as "Vulkan validation errors at teardown" when the device is destroyed (visible with `--nocapture`).

```cmd
set STRESSBENCH_VK_VALIDATION=1
cargo test -p workloads-gpu -- --ignored --nocapture --test-threads=1
```

In PowerShell:

```powershell
$env:STRESSBENCH_VK_VALIDATION = "1"
cargo test -p workloads-gpu -- --ignored --nocapture --test-threads=1
```

## GPU shaders

The shaders are HLSL sources in `crates/workloads-gpu/shaders`, with the compiled SPIR-V (`.spv`) and, for the
Direct3D 12 variants, DXIL (`.dxil`) files committed next to them. The build uses the committed files. You only
regenerate them after editing an HLSL file:

```
powershell -ExecutionPolicy Bypass -File crates/workloads-gpu/shaders/regen.ps1
```

`regen.ps1` is a developer tool. It needs the DirectX Shader Compiler (`dxc`). It looks for it at
`tools\dxc\bin\x64\dxc.exe` in the repository (that folder is not committed) or at the path in the `DXC` environment
variable. The script compiles every shader, checks the SPIR-V version and that required and forbidden capabilities
appear in the disassembly, and fails if not. Commit the regenerated files with the source change.

## Packaging

`packaging\build.ps1` builds the portable zip and the installer:

```
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\build.ps1
```

It builds the two executables with `cargo build --release --locked`, downloads the PawnIO module package, checks its
SHA-256 against a pinned value (it also downloads the PawnIO setup once to check its pinned hash), stages the files
and writes the outputs to `target\packaging\out`. While staging it generates `THIRD-PARTY-RUST.txt` (crate list and
full licence texts) with cargo-about from `packaging\about.toml` and `packaging\about.hbs`; it fails on a crate licence
that is not in `accepted`. Outputs:

- `Stressbench-<version>-portable-x64.zip`
- `Stressbench-<version>-setup-x64.exe`

Parameters:

| Parameter | Meaning |
|---|---|
| `-Version` | Version string. Default: the workspace version in `Cargo.toml`. |
| `-ModulesZip` | Use a local PawnIO modules zip instead of downloading it. It must match the pinned hash. |
| `-Iscc` | Path to `ISCC.exe`. Default: the Inno Setup 7 install locations. |
| `-SkipInstaller` | Build only the portable zip. |
| `-SkipBuild` | Reuse the existing `target\release` executables. |
| `-PawnIOTest` | Test build of the installer that forces the PawnIO install task and never runs the PawnIO setup. Output goes to `target\packaging\out-test`. |
| `-PawnIOSha256Override` | Test only, with `-PawnIOTest`: a wrong hash, to exercise the failure path. |

The pins are at the top of the script: PawnIO.Modules 0.2.12 (only `AMDFamily17.bin`, `IntelMSR.bin`, `SmbusPIIX4.bin`,
`SmbusI801.bin`, `RyzenSMU.bin` and the license text are staged into `pawnio-modules`) and the PawnIO 2.2.0 setup,
each with a SHA-256.
The PawnIO setup is never staged or shipped: the installer can download it at install time, check the hash and run it.
The installer definition is `packaging\stressbench.iss`. The text files that ship with the package are
`packaging\README.txt` and `packaging\THIRD-PARTY-NOTICES.txt`.

## Repository layout

| Crate | What it is |
|---|---|
| `crates/cli` | The `stressbench` command-line tool. |
| `crates/gui` | The `stressbench-gui` application: egui building blocks and the GUI binary (also a `chart-soak` developer binary). |
| `crates/engine` | Registry, run specification, typed event stream and runner. |
| `crates/workload-api` | The workload contract shared by the engine and all workload crates. |
| `crates/workloads-cpu` | CPU workloads. |
| `crates/workloads-mem` | Memory workloads. |
| `crates/workloads-gpu` | GPU compute workloads (Vulkan and Direct3D 12). |
| `crates/workloads-storage` | File-based, unbuffered, queue-depth-driven I/O workloads that verify every byte they read. |
| `crates/telemetry` | The telemetry provider contract, the AMD and Intel (PawnIO) and NVIDIA (NVML) providers, SPD decoding, and hardware error sources (WHEA, MCA). |
| `crates/pawnio` | Minimal FFI wrapper over `PawnIOLib.dll`, the PawnIO user-mode library. |
| `crates/platform` | Windows platform layer: CPU topology, thread pinning and per-run system information. |
| `crates/store` | SQLite run store: history queries, comparison, regression, crash bookkeeping and bundles. |
| `crates/analysis` | Pure statistics: sample statistics, Welch's t-test, label grouping, progression analysis. |
| `crates/reportgen` | Markdown and self-contained HTML reports for a run and for a comparison. |
| `crates/plugin-abi` | The versioned C ABI for workload plugins, and its C header. |
| `crates/plugin-host` | The host side of the plugin ABI: loads and validates plugin DLLs. |
| `crates/plugin-sample` | The reference plugin. See [plugins.md](plugins.md). |

## Contributor rules

- **No `cargo fmt`.** The repository is formatted by hand to about 120 columns. There is no rustfmt configuration, and
  running `cargo fmt` would reformat the code. Match the surrounding style.
- **`unsafe` is allowed only in a short list of modules.** Most crates forbid or deny it. It is allowed in `pawnio`,
  `platform`, `fft.rs` (SIMD dispatch) in `workloads-cpu`, the non-temporal store kernels (`nt.rs`) in
  `workloads-mem`, `vk.rs` and `d3d12.rs` in `workloads-gpu`, `ffi.rs` in `plugin-host` and `export.rs` in
  `plugin-sample`. Every `unsafe` block carries a
  `SAFETY` comment, and most of those crates enable clippy's `undocumented_unsafe_blocks` warning.
- **Workloads are clean-room implementations.** Make no claim of compatibility or score parity with other stress-test
  or benchmark programs.
- **The program never changes hardware settings.** It reads sensors and applies load. Do not add code that changes
  clocks, voltages, fan control or other settings.
- **The engine event contract changes only additively.** A new field on an event or summary type must carry
  `#[serde(default)]`, so older stored runs and bundles still load.
- **Every workload verifies its own results.** See [workloads.md](workloads.md).
