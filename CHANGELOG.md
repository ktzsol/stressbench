# Changelog

All notable changes to Stressbench are documented here. The format follows Keep a Changelog
(https://keepachangelog.com/en/1.1.0/) and the project uses Semantic Versioning.

## [Unreleased]

### Added

- Benchmarks (`bench.*`) now work with `regress`, `track` and the GUI Compare and Track pages: one regression verdict
  and one trend per headline score (never from the summed throughput or the overall score). The exported compare
  reports (`report compare` and the GUI Compare export) carry the per-headline verdicts too.
- `cpu.memory` (CPU + Memory): an application-style workload that loads the cores and RAM together and checks every
  step; listed under System in the GUI. Its runs are scored against a reference measured on the reference system.

### Changed

- GUI run setup: workload category tabs with Suites as a tab; each workload shows only the options that matter (core
  selection in Options, no core pinning for non-CPU workloads, `storage.sustained` amount in GiB); duration chips with
  Custom; "Save run to history" and the drive folder moved under Advanced and "Other folder…".
- The GUI now always uses the automatic sensor and hardware-error sources and the default PawnIO module folder, and
  offers only temperature and power abort limits. The other sources and limits (`--telemetry`, `--hw-errors`,
  `--pawnio-modules`, `--abort-hw-errors`, `--abort-stall`, `--abort-sustain`, `--abort-channel`) remain in the CLI.
- GUI results: Compare is part of History; one Export menu; shorter run details, failure line and thermal lines; fewer
  columns in History, Compare and Track (Track uses the default window and thresholds).
- GUI text cut to labels, values and warnings throughout.

## [0.2.0] - 2026-12-10

### Upgrading from 0.1.x

- **Workload ids changed.** Most workloads were renamed or merged (see Changed below); the old ids are removed, with
  no aliases. Update saved suites and scripts that name them. Runs stored by 0.1.x keep their old ids in History;
  those ids have no reference any more, so those runs show no score.
- **Scores are not comparable with 0.1.x captures** for: `cpu.clock` (new; its default `cycle` method runs every
  worker on the same method in lockstep, and `chase` has a reference re-measured on 2026-12-09), `gpu.ray` on Vulkan
  with an NVIDIA GPU (a warm-up now runs before measuring), `mem.bandwidth` (one reference per `kernel`; `read` keeps
  its reference) and `gpu.raster` and `gpu.ray` on both APIs (new scenes, new references). `cpu.heat`, `mem.latency`,
  `gpu.compute`, `storage.throughput` and `storage.responsiveness` keep their 0.1.x references. Compare 0.2.0 scores
  only with runs made by 0.2.0.
- The database schema is unchanged (version 10): a database used by 0.1.1 opens in 0.2.0 without an upgrade step.

### Added

- **Derived FPS for GPU Raster and GPU Ray.** `gpu.raster` and `gpu.ray` now show frames per second next to their
  pixel/s and ray/s rate in the GUI live view, the History table and detail, the CLI run summary and `history` list,
  and the run and suite reports. One frame is one full render of the scene, from the run's width, height and rays. It
  is wall-clock and for display only: the stored and scored units are unchanged.

### Changed

- **Nine non-GPU workloads.** The twelve non-GPU workloads are now nine, each with a description that says what it
  checks and what to do when it fails: `cpu.heat` (was `cpu.fft`), `cpu.clock` (replaces `cpu.integer-hash`,
  `cpu.int-mix`, `cpu.sort` and `cpu.cache-latency`), `mem.bandwidth`, `mem.latency`, `mem.stability` (was
  `mem.pattern`), `storage.throughput` (was `storage.seq`), `storage.responsiveness` (was `storage.random`),
  `storage.sustained` (was `storage.slc`) and `sys.power` (was `sys.combined`). `cpu.clock` picks its load with
  `method`: `hash`, `mix`, `sort`, `chase` or `cycle` (the default: all four in turn); its parameters are prefixed
  with the method (`hash_buffer_kib`, `hash_rounds`, `mix_steps`, `sort_elements`, `sort_rounds`, `chase_size_kib`,
  `chase_hops`). Each method is scored against its own reference; `cycle` runs the four methods in turn on every
  worker at once and counts hash-words, which match the `hash` rate on the reference system with every logical
  processor running. `chase` (the `cpu.cache-latency` load) has a reference re-measured on 2026-12-09, so it scores
  about 16% lower than `cpu.cache-latency` did. `mem.bandwidth` is now scored per `kernel`: each kernel has its own
  reference. The old ids are removed, with no aliases: update saved suites and scripts. `sys.power` runs `cpu.heat`,
  `mem.stability` and `gpu.heat` by default.
- **Six GPU workloads.** The ten GPU workloads are now `gpu.compute`, `gpu.heat`, `gpu.raster`, `gpu.ray`, `gpu.vram`
  and `gpu.pcie`, each with a description that says what it checks and what to do when it fails. `gpu.compute`
  replaces `gpu.fp32`, `gpu.fp16` and `gpu.int` (pick one with `math`: `fp32`, `fp16` or `int32`; `elements` is now a
  count of 32-bit values for every `math`). `gpu.heat` replaces `gpu.power`. `gpu.raster` and `gpu.ray` replace
  `gpu.raster`, `gpu.raster.d3d12`, `gpu.rt` and `gpu.rt.d3d12`. The old ids are removed, with no aliases: update
  saved suites, scripts and `sys.combined` settings (its GPU default is now `gpu.heat`).
- `gpu.raster` and `gpu.ray`: optional `visible` window showing the scene with live FPS in its title (D3D12 and
  Vulkan). On Vulkan, `gpu.ray` draws the window with a second device on the same GPU that has its own copy of the
  scene, so the checked device never presents: presenting from it made NVIDIA drivers keep dropping that device to a
  slower ray-tracing state that returned slightly different hits, and some visible iterations failed their check. The
  frames per submit are re-sized after the warm-up in visible mode too, so its rate is close to the headless one.
- `gpu.raster` and `gpu.ray` take an `api` parameter: `d3d12` (the default) or `vulkan`. When the chosen API cannot
  run, the workload fails with an Unsupported error that names the other API; it does not fall back.
- On NVIDIA GPUs, `gpu.ray` on Vulkan ends each preparation by running the measured frames until the device's tracing
  speed has settled (not measured), so its rate does not depend on the repeat length.
- One `device` order for every GPU workload and both APIs: Windows high-performance order, so the same index is the
  same GPU in Direct3D 12 and Vulkan. The default (`-1`) is the first GPU the workload can use.
- The default raster and ray scenes render at 1920x1080 and are sized for about 60 FPS on an RTX 4060 class GPU;
  faster GPUs run at a higher frame rate. Each `api` has its own reference.
  `gpu.compute` keeps its scores, one reference per `math`. Every shading round of `gpu.raster` now reaches the
  checked image.

## [0.1.1] - 2026-12-08

### Added

- **Scores.** Benchmark runs get a score: mean throughput divided by a fixed reference measured on one reference
  system, times 10,000. Suites get a composite score (geometric mean of their steps). Scores are shown in the CLI
  (`run`, `history`, `show`, `compare`, `regress`, `track`, `suite`), in HTML and Markdown reports, in JSON and CSV
  exports and throughout the GUI. Workloads that are not benchmarks get no score.
- Scores are never hidden: runs with custom settings, errors or an unfinished status are still scored, with a caveat
  marker (`*`) and a legend explaining what differs from the reference run.
- **Human-readable units.** Throughput and sensor values are shown in their own units (for example `50.0 GiB/s`,
  `563 GFLOP/s`, `5.20 GHz`) instead of raw ops/s, in the CLI, reports and GUI.
- Every workload has a **Stresses** line (GUI, `stressbench describe`, docs/workloads.md) naming what it loads and a
  rough heat level. Plugin descriptors may set the optional `stresses` field.

### Changed

- GUI live monitor redesign: a fixed header with status, elapsed and planned time, progress, iterations, throughput,
  score and error counts, above Overview, Graphs, Table and Log pages.
- The live monitor shows the sensors that matter for the workload first (CPU sensors for CPU, memory and storage
  runs, GPU sensors for GPU runs); the rest sit under a collapsed "Other sensors" section.
- Graphs show one sensor per chart, with its limit drawn as a dashed line in the same colour, and axes in human
  units.
- History, Compare, Track and Suite views in the GUI show scores and human-unit throughput.
- The GUI sets the run duration in hours, minutes and seconds, with presets per mode (stress 15 min to 12 h, bench
  10 s to 5 min).
- Workload descriptions are short plain-language sentences; the technical detail stays in docs/workloads.md.
- The database schema is upgraded to version 10 automatically on first start (it now records the throughput unit).
  Runs stored by 0.1.0 show generic ops/s. A database opened by 0.1.1 can no longer be opened by 0.1.0.

### Fixed

- The GUI no longer opens an extra console window.
- The PawnIO install hint no longer tells portable-zip users to re-run the installer.

## [0.1.0] - 2026-12-06

First public release.

### Added

#### Workloads

- CPU workloads (`cpu.*`): `cpu.fft`, `cpu.int-mix`, `cpu.integer-hash`, `cpu.sort` and `cpu.cache-latency`.
- Memory workloads (`mem.*`): `mem.bandwidth` (read, write and copy), `mem.latency` and `mem.pattern`, a pattern
  tester that checks every word inline.
- GPU workloads (`gpu.*`) on Vulkan: `gpu.fp16`, `gpu.fp32`, `gpu.int`, `gpu.power`, `gpu.raster`, `gpu.rt`,
  `gpu.vram` and `gpu.pcie`.
- Direct3D 12 variants of the graphics workloads: `gpu.raster.d3d12` and `gpu.rt.d3d12`.
- Ray-tracing workloads use inline ray queries and need a GPU and driver that support them.
- Storage workloads (`storage.*`): `storage.random`, `storage.seq` and `storage.slc`, which finds the SLC cache cliff
  of a drive. All use unbuffered I/O and verify what they read back.
- `sys.combined` runs CPU, memory and GPU load together, with a chosen sub-workload for each role.
- Every workload verifies its own results: a wrong result is reported as a verification failure, not a slower score.
- Stress mode and bench mode. Bench mode repeats the run (three repeats by default) so results carry a confidence
  interval.
- Thread count and pinning options: none, physical cores first, chosen cores, or cycling through the cores with a
  dwell time per core.
- Idle-to-load transition schedules to look at how the system reacts to sudden load changes.
- Optional idle baseline before a run and cooldown after it, recorded with the same telemetry.
- Suites: named sequences of workloads that can be listed, shown, validated and run.

#### Telemetry and error detection

- CPU sensors on AMD and Intel CPUs (temperatures, clocks, power, voltage) through PawnIO.
- NVIDIA GPU telemetry through NVML, which comes with the NVIDIA driver.
- Hardware error detection from the Windows WHEA event log, and from the AMD Zen machine-check (MCA) banks, which are
  read-only.
- Runs that see new hardware errors end as "completed with errors" and use a distinct exit code.
- Optional abort limits: temperature, power, any named telemetry channel, hardware error count, and a stall watchdog
  for a stuck worker. A limit that can no longer be checked because its sensor was lost stops the run.
- `--stop-on-error` (on by default in stress mode) stops the run at the first verification, workload or hardware error.
- Per-core quality map of a pinned CPU run: errors, WHEA and MCA events, clock stretch and VID per core.
- DIMM SPD reading and decoding over SMBus (read-only), `stressbench spd`.
- NVMe health and SMART data for every physical drive, `stressbench nvme`.
- PCIe link state for GPUs and NVMe drives, `stressbench pcie`, also shown in the summary of GPU and storage runs.
- Interrupted runs are detected and marked the next time the database is opened, and a crash log is written to
  `panic.log`.
- Stressbench never changes hardware settings: no clocks, voltages, power limits or fan control.

#### Results, history and comparison

- Every run is stored in a local database together with its options, system information and telemetry.
- Run labels, and `stressbench history` with filters by label, workload and mode.
- `stressbench compare` groups runs by label and shows the mean, a 95% confidence interval, the change against the
  baseline and its significance. It refuses to mix runs with different options unless you ask for it.
- `stressbench regress` finds the peak before a throughput regression across labelled configurations, normalised by
  reference clock.
- `stressbench track` follows labelled baseline runs across days: drift of throughput, clock, ops/MHz and clock stretch.
- Thermal analysis, frame-time analysis and load-transition analysis of stored runs.
- HTML and Markdown reports of a run, a suite or a comparison, `stressbench report`.
- JSON and CSV export of stored runs, `stressbench export`.
- Portable run bundles (`.sbrun`): export, import and info with `stressbench bundle`. Exports redact personal data
  such as user-profile paths by default; `bundle export --no-redact` keeps it (the GUI always redacts).
- `stressbench show` and `stressbench sysinfo` print a stored run and the system information as JSON.
- `stressbench sensors` and `stressbench hw-errors` show the live sensor channels and recent hardware error events
  without starting a run.

#### GUI

- `stressbench-gui`, a native Windows application with Run, History, Compare and Track views.
- Setup form for any workload with its parameters, abort limits, telemetry and hardware error options.
- Live charts of throughput and telemetry while a run is in progress, and a Stop button.
- Per-core grid for pinned runs.
- Comparison, regression and tracking views for stored runs.
- Suite runs, report export and bundle export and import from the GUI.
- Settings are kept in `gui-settings.json` next to the database. The GUI uses the Windows system fonts.

#### CLI

- `stressbench` with the commands `list`, `describe`, `run`, `history`, `compare`, `regress`, `track`, `export`,
  `report`, `bundle`, `suite`, `sysinfo`, `show`, `cores`, `sensors`, `hw-errors`, `spd`, `nvme` and `pcie`.
- `--no-store` for throwaway runs and `--db` to use another database file.
- Parameters through `-p key=value` or a JSON params file, a fixed seed, and a duration or iteration cap.
- Documented exit codes, for example 2 for completed with errors, 3 for failed, 4 for aborted and 130 for cancelled.
- Ctrl+C stops a run cleanly and stores it as cancelled. A second Ctrl+C exits at once.
- Documentation for commands, workloads, safety, results and plugins in the `docs` folder.

#### Plugins

- Third-party workloads can be added as plugin DLLs: placed in the `plugins` folder next to the executable (only if
  that folder and the program folder are writable by administrators only), or loaded with `--plugin <absolute path>`
  on `list`, `describe` and `run`.
- A reference plugin and a written contract for plugin authors.

#### Packaging

- Windows installer that can download and install PawnIO for you, with a checked download.
- Portable zip with `stressbench.exe` and `stressbench-gui.exe`. It does not install PawnIO.
- Both executables ask for administrator rights and carry version information.
- Licence texts for all bundled Rust crates are included.

### Known limitations

- Windows 11 x64 only.
- Administrator rights are always required; both executables ask for elevation.
- PawnIO 2.2.0 or newer is needed for the CPU, SPD and MCA sensors. Without it the rest of Stressbench still works.
- The executables and the installer are not code-signed, so Windows SmartScreen may show a prompt.
- GPU telemetry covers NVIDIA through NVML only. AMD and Intel GPU telemetry is not available yet.
- Some hardware paths have not yet been verified on real hardware: Intel CPUs, DDR4 SPD over the I801 controller, and
  VID readout on Zen 4.
- MCA reads are blind under Hyper-V or virtualization-based security. WHEA is used instead.
- Scores are not comparable with Cinebench, 3DMark or other tools. Compare only runs made with Stressbench on the
  same options.

[0.2.0]: https://github.com/ktzsol/stressbench/releases/tag/v0.2.0
[0.1.1]: https://github.com/ktzsol/stressbench/releases/tag/v0.1.1
[0.1.0]: https://github.com/ktzsol/stressbench/releases/tag/v0.1.0
