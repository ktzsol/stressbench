# Changelog

All notable changes to Stressbench are documented here. The format follows Keep a Changelog
(https://keepachangelog.com/en/1.1.0/) and the project uses Semantic Versioning.

## [0.4.1] - 2026-12-20

### Added

- Run view: a Sensors menu on the Graphs and Table pages shows or hides each sensor type on both pages at once (for
  example only the CPU's active and effective clock), with 'Show all' and 'Hide all'. The choice is remembered across
  restarts (`hidden_sensors` in `gui-settings.json`) and changes only what is drawn: recording, stored runs, the
  headline figures, the Overview and reports are unaffected.

### Changed

- Stress page: each part's workload list and its Cycle follow a fixed order instead of the order of the internal
  ids: GPU runs its core loads first, then VRAM Bandwidth and VRAM Stability together, then PCIe Link; Storage runs
  Responsiveness, Throughput, then Sustained. CPU and Memory keep their order. History's workload list shows each
  part's workloads in the same order.
- Run view: the headline of a stress run is now a set of figures that fits the hardware under test instead of one
  throughput number: CPU workloads show active clock, temperature and package power, with throughput where it is a
  meaningful rate; GPU workloads show GPU clock, VRAM clock, temperature and power, with throughput where it is a
  meaningful rate and FPS where frames are rendered (now also for 3D Mixed); Memory workloads show the CPU's temperature and power, with throughput
  where it is a meaningful rate; Storage workloads show throughput and the drive temperature. While a run is going the
  figures are current readings; after it, and on a stored run's page in History, they are the mean throughput, average
  clock and power over the measured work, and peak temperature. A figure whose sensor is missing reads 'not available'.
- System Power: the headline is power (CPU + GPU power, CPU package power, GPU power) instead of a summed rate. CPU
  Clock, CPU Heat, Memory Stability, GPU Heat and GPU VRAM Stability leave their throughput off the headline as well.
  All six keep the figure on the Overview's throughput graph, the Table page and History's 'Mean' line.
- Run view: when a run loads more than one hardware part (System Power), the Overview's sensor summary, the Graphs page
  and the Table page show the sensors in one block per part, the CPU first and then the GPU, each block ordered by
  sensor type as before. Until now clocks, temperatures and powers of CPU and GPU alternated. A run that loads one part
  looks as before.
- Run view: the pages use the window width. The Table page shows its sections in as many columns as fit (one in a
  narrow window, two at the default size, more on a wide or full-screen window), the Overview's sensor summary puts the
  CPU and GPU blocks side by side when both fit, and the Graphs page shows up to six columns instead of three. The
  layout follows the window as it is resized; nothing scrolls sideways. A long sensor name on the Table page wraps onto
  a second line when its section would otherwise be too wide for two columns at the default window size.

## [0.4.0] - 2026-12-20

### Upgrading from 0.3.x

- No workload id was renamed or removed. `gpu.bandwidth` and `gpu.mixed` are new (18 workloads). Saved suites and
  scripts need no change.
- Scores are comparable with 0.3.0: every 0.3.0 reference is unchanged. The GPU benchmark's new VRAM and 3D mixed
  scores are not part of its overall score, so overall GPU benchmark scores and runs already stored stay comparable.
- The database schema (version 10) and the `.sbrun` bundle format are unchanged: a 0.3.0 database opens without an
  upgrade step.
- Compare and regress no longer pool unlabelled runs into one "(unlabelled)" group: each unlabelled run is its own
  group, named `#<run number>` (see Added). `compare --json` gives each group a `name` next to its `label` and
  `baseline_name` next to `baseline`, and adds `power` (see Added); `regress --json` gives each configuration a `name`.
- In the app, a benchmark now stops at the first error and is saved as Failed, because Stop on error is on by default
  (see Added); turn it off to run to the end and count the errors as before. The CLI `bench` command is unchanged.
- Run labels follow one rule: up to 64 characters, no control characters, not `#` followed by digits. A `--label`
  (`run`, `bench`, `suite run`) or a suite file's `label` that breaks it is refused when the run starts, and
  `suite run --label ''` means no label.

### Added

- **VRAM bandwidth benchmark.** New workload `gpu.bandwidth` streams up to 1 GiB of VRAM in place and checks every
  word; the GPU benchmark runs it as a fourth part with its own "VRAM" score. That score is not part of the overall
  score, so overall scores and runs already stored stay comparable.
- **3D mixed benchmark.** New workload `gpu.mixed` renders one scene with rasterisation and ray tracing together from
  about 1.4 GiB of geometry and texture data, so its score follows both the GPU's speed and its VRAM's; the GPU
  benchmark runs it as a fifth part with its own "3D mixed" score. That score is not part of the overall score, so
  overall scores and runs already stored stay comparable; the GPU benchmark now takes about 5 minutes. Needs Direct3D
  12 with ray tracing and 1.7 GiB of free VRAM.
- **Stress page: Cycle.** CPU, Memory, GPU and Storage have a Cycle entry (the default) that runs each of the part's
  workloads in turn (Cycles, Workload duration; default 1 × 15 min); when the run stops, the message names the
  workload.
- **Relabel stored runs.** History can set, change or clear a stored run's label, and so can
  `stressbench label <runs> --set <text>` / `--clear`. Compare and regress treat each unlabelled run as its own group
  named `#<run number>`, so labelled and unlabelled runs can be compared together; pick an unlabelled run as the
  baseline with `--baseline-run`, and name runs as `12` or `#12`.
- Bench page: a Stop on error checkbox (on by default). A benchmark stops at the first error and is saved as Failed,
  naming the error.
- History: the Filter section has status toggles (Completed … Unfinished) and hardware-part toggles (CPU, Memory, GPU,
  Storage) that hide runs; the count line reads "N of M runs" when runs are left out.
- Compare shows each group's average CPU package or GPU power and its change against the baseline under the score
  lines, in the app, `compare` and exported reports; `compare --json` adds a `power` array to each group.
- The Live overview shows the GPU core voltage (NVIDIA) next to the other GPU readings, for GPU workloads and the GPU
  benchmark.
- Stressbench has an app icon (the egui logo) in File Explorer, the taskbar, Alt-Tab, shortcuts, the installer and
  Installed apps; before, Windows showed a generic icon.

### Changed

- **Ray tracing part description.** No longer says the part measures VRAM.

## [0.3.0] - 2026-12-13

### Upgrading from 0.2.x

- No workload id was renamed or removed. `cpu.memory` is new (16 workloads), and there are four new benchmarks
  (`bench.cpu`, `bench.memory`, `bench.gpu`, `bench.storage`). Saved suites and scripts need no change.
- Scores are comparable with 0.2.0: every 0.2.0 reference is unchanged. One exception: `cpu.clock` started from the
  app ran on Core cycle in 0.2.0 and now runs on all cores, so do not compare app-started `cpu.clock` runs across the
  two versions. The CLI default (`--pin none`, all cores) is unchanged.
- The database schema (version 10) and the `.sbrun` bundle format are unchanged: a 0.2.0 database opens without an
  upgrade step.
- Compare and regress treat runs recorded with different workload versions as different configurations: they report
  "differs in workload version", and `--allow-mixed` compares them anyway. Track starts a new series when a workload's
  version changes and names each series' version. `storage.sustained` is now version 0.2.0 (see Changed), so its
  earlier runs count as a different configuration.
- The NVMe health readings of a storage run are now result metrics: `result.nvme_temp_c`,
  `result.nvme_media_errors_delta`, `result.nvme_error_log_delta` and `result.nvme_critical_warning` (they were
  `nvme_*`). Runs stored earlier keep the old names.
- Scripts: bad command-line arguments now exit 1 (was 2), and `stressbench suite list` has a new Title column after
  the id, which shifts the later columns (`suite list --json` only gains a `title` key). CLI messages say "sensors"
  where they said "telemetry", and confidence intervals read "95% CI" (see Changed).
- App settings load unchanged. Settings the app no longer offers (mode, repeats, sensor and hardware-error sources,
  module folder, hardware-error, stall and sustain abort limits) are ignored and dropped on the next save; use the CLI
  flags for them. A saved bench-mode setup opens as a Stress run.

### Added

- **Four fixed benchmarks: `bench.cpu`, `bench.memory`, `bench.gpu` and `bench.storage`.** Each runs a fixed mix of
  built-in workloads, one part after the other (20 s per part, three repeats), with nothing to tune. Run one with
  `stressbench bench <cpu|memory|gpu|storage>` or from the new Bench page in the app. Headlines: CPU Single-thread and
  Multi-thread; Memory Bandwidth and Latency; GPU Compute, Raster and Ray tracing; Storage Sequential and Random.
  See docs/benchmarks.md.
- Benchmark scoring: a part scores its mean throughput against a frozen reference (x 10,000), a headline is the
  geometric mean of its parts (averaged over the three repeats), and the overall score is the geometric mean of the
  headlines, only when every part ran. Summed throughput is never shown (`null` in JSON, empty in CSV).
- A part the hardware cannot run reads "not supported", as does its headline; the other headlines are scored, there is
  no overall score, and the run still ends Completed (exit code 0). A part that fails its check ends the run
  "Completed with errors" (exit code 2) with the scores marked `*`. Any other failure of a part fails the run (exit
  code 3), and so does reaching the time limit with parts unfinished: the message names those parts, and the parts
  that ran keep their scores, marked `*`.
- `bench.cpu` and `bench.memory` check the RAM before the first part and fail at once when it is short, naming the
  RAM needed, the 75% limit and the RAM installed.
- `stressbench bench` takes `--label`, `--no-store`, `--telemetry`, `--no-telemetry`, `--pawnio-modules`,
  `--hw-errors`, `--device` (`bench gpu`) and `--dir` (`bench storage`; a redacted bundle leaves that folder out).
  `list` shows the benchmarks as their own group, `describe bench.<x>` lists its parts and headlines, and
  `history --json` and `compare --json` carry the headline scores. `stressbench run bench.<x>` points to
  `stressbench bench <x>`.
- Benchmarks work with `regress`, `track` and the app's Compare and Track pages: one regression verdict and one trend
  per headline score (never from the summed throughput or the overall score). A label is scored only when every one
  of its runs has a score; otherwise it reads "no score (<reason>)" (`regress --json`: `no_score`). The exported
  compare reports carry the per-headline verdicts, the exported run report lists the caveats of the headline scores,
  and the overdue-baseline reminder names the benchmark.
- `track` names the benchmark runs it leaves out of a headline trend because they have no score, and why, for example
  `left out: 2 runs without a score: run 12 (no data), run 15 (not supported)`; the app's Track page names them too.
  `track --json` gives each headline trend a `left_out` list of `{run_id, reason}` and each run's headline a
  `no_score` reason; neither key appears when there is nothing to report.
- `export --format csv`: the summary CSV ends with an `unfinished_parts` column. For a benchmark that hit its time
  limit it lists the parts that did not finish, separated by `; `, with `(cut short)` after a part that stopped
  mid-measurement.
- App: a Bench page with an optional label; History shows a benchmark's headline scores without hovering.
  `stressbench-gui --smoke bench.<x>` runs a benchmark through the Bench page.
- `cpu.memory` (CPU + Memory): an application-style workload that loads the cores and RAM together and checks every
  step; listed under System in the app. Its runs are scored against a reference measured on the reference system.
- App History: a run's details open on their own page with a "← Back" button (click the run id or the workload); the
  page has an "Errors: N" line.
- App History: the run details list the run's results per repeat (storage plateau and cliff, NVMe readings, `gpu.pcie`
  rates) with the same text as the exported report. Compare shows a "Frame times" table for scene runs, one row per
  run: Median, p99, 1% low and Stutter; hover the Median cell for the full summary.
- App: soak runs have a progress bar covering idle baseline, load and cooldown. If PawnIO is missing, the Stress and
  Bench pages show one line about it above the Start bar; it is information only and never blocks a run, and it is
  highlighted when an abort temperature or power limit needs the driver.
- Exported run reports list the `result.*` values in a Results section, for example the `storage.sustained` plateau
  and cliff, the `gpu.pcie` rates and the NVMe health readings.
- NVIDIA sensors: cumulative throttle-time counters per GPU (`nvml.gpu{N}_viol_*`, in ms) from NVML violation status,
  shown in the app as "GPU · Throttle time"; unsupported ones are left out. The Board Limit and Reliability
  clock-limit reasons are kept in `clock_reasons` and reported as new `limit_board` / `limit_reliability` flags.
- "Failures by preceding idle" for runs with load transitions (idle↔load schedule): for each idle length, how many
  verify failures and workload errors came in the load windows after that idle, out of how many windows. Failures in
  the first load window or during setup are counted separately; hardware errors are not split by idle. It appears in
  the end-of-run summary of `stressbench run` and `suite run`, in exported run and suite reports (HTML and Markdown)
  and in the History run detail in the app. Databases and bundles from 0.3.0 show it with no conversion.
- Built-in suites have titles: Quick, Overnight, Transitions and Thermal, shown in the app, CLI messages and suite
  reports. Their ids (`quick-check` and so on) and the `thermal-soak` label are unchanged. `suite list` shows the
  titles in a new Title column; `suite list --json` has a `title` key.
- The app's "Import bundle" notes that dropped files only arrive from an Explorer window running as administrator.
- `dev.cmd` in a source checkout builds it and opens the app in one step.

### Changed

- The app's Run page is now two pages, Stress and Bench, which pick the hardware from the same row of tiles (the
  chosen tile highlighted); on Stress the row also has a Suites tile. Stress runs the workloads and suites in stress
  mode only (duration chips 1 min to 12 h plus Custom; no Mode or Repeats); a bench-mode run of a single workload is
  CLI only (`--mode bench`).
- Suites started from the app always run in stress mode; `stressbench suite run` still honours `mode` and `repeats`.
  Benchmarks cannot be suite steps.
- `cpu.clock` started from the app runs on all cores by default (Core cycle stays an option under Cores).
- Stress page setup: each workload shows only the options that matter (core selection in Options, no core pinning
  for non-CPU workloads, `storage.sustained` amount in GiB); "Save run to history" and the drive folder moved under
  Advanced and "Other folder…".
- The app now always uses the automatic sensor and hardware-error sources and the default PawnIO module folder, and
  offers only temperature and power abort limits. The other sources and limits (`--telemetry`, `--hw-errors`,
  `--pawnio-modules`, `--abort-hw-errors`, `--abort-stall`, `--abort-sustain`, `--abort-channel`) remain in the CLI.
- App results: Compare is part of History; one Export menu; shorter run details, failure line and thermal lines; fewer
  columns in History, Compare and Track (Track uses the default window and thresholds).
- App text cut to labels, values and warnings throughout; workload descriptions (app tooltips and
  `stressbench describe`) are one sentence each.
- CLI messages and run reports say "sensors" instead of "telemetry": startup lines, "sensors summary", soak phases,
  help texts and "needs a requested-clock sensor". The flags (`--telemetry`, `--no-telemetry`) are unchanged.
- Confidence intervals read "95% CI" everywhere: compare and regress tables, reports and docs. JSON keys are
  unchanged.
- Thermal rows name sensors in plain words: "CPU temperature / Package power" instead of `amd.tctl` /
  `amd.package_power`.
- The score note now reads "Scores are relative to the reference system: 10,000 = 'reference system' running each
  workload at its default settings" in the CLI, the app and exported reports; at the end of a `bench` run it no longer
  starts with `scores: `.
- Starting a run, a benchmark or a suite no longer freezes the app window while the sensors and the history database
  open. Importing a bundle runs in the background ("Importing…"); a second import during one is refused.
- App: History › Track loads its report in the background and shows "Loading…" until it is ready; the overdue-baseline
  reminder is also checked in the background. A suite step's time includes its idle baseline and cooldown ("+ idle
  baseline X + cooldown Y"). "Peak before regression" shows the regression's own notes when they are not already at
  the top of the page.
- Pressing Stop while a run is still starting cancels it before it begins, without an error.
- The overdue-baseline reminder in the nav bar shows up to 60 characters.
- App settings: one unreadable setting falls back to its default without resetting the others; an unreadable
  settings file is kept as `gui-settings.json.bad`.
- Live charts on a 0-100 scale (usage %, temperature) show 0, 25, 50, 75 and 100 on the side, and clock charts use one
  unit on their side scale, MHz or GHz, instead of mixing both. The Live overview no longer counts GPU fan speed and
  VRAM used as usage; both are still on the Graphs and Table pages.
- The executables link the C runtime statically, so they no longer need the Visual C++ redistributable.
- NVIDIA: `nvml.dll` is loaded only from the Windows system directory; the NVSMI-folder fallback for pre-DCH drivers
  is gone. The NVIDIA voltage reading loads `nvapi64.dll` from the folder Windows reports as its system directory,
  instead of from an environment variable.
- `storage.sustained` (version 0.2.0) writes its file once, then reads all of it back and checks it, outside the
  timing; its headline MiB/s is the write speed only. A timed or stress run ends when the file is written and checked.
  A run stopped before the file is fully written reports the speed of what it wrote, with `write_pass_complete = 0`.
- `--db` pointing at a `.sbrun` bundle opens it read-only: the file is never changed, and a read-only file also opens.
  `run`, `bench`, `suite run` and `bundle import` refuse a `.sbrun` bundle as `--db`, and a `.sbrun` file that is not
  a bundle gives an error.
- When link health says "not recorded", it says why.
- GPU stress settings that would make one dispatch run longer than 250 ms are refused for small iteration counts too
  (for example `gpu.heat` at its default), instead of risking a GPU reset. `gpu.heat`'s "too slow" error names its own
  settings: `inner_iters`, `alu_steps` or `lanes`. A slow first submit on the GPU no longer causes a false "exceeds
  250 ms" settings error; a setting that is really too slow is still refused with the same message.
- `cpu.heat`: guards around the narrow (H=4) FFT stage's optimisation barrier, plus an opt-in timing test that detects
  a compiler that defeats it. The engine's tests cover a worker thread that cannot be pinned to its core, at start and
  when moving to the next core in core-cycle mode. Machine code and scores are unchanged.
- Documentation corrected: exit code 4 (only from `run` and `suite run`), `--threads 0` per workload type, `--repeats`
  ignored in stress mode, the `suite` command, score columns in `history`, `compare` and `regress`, Room temperature
  under Advanced, Direct3D 12 as `api=d3d12`, the safety note for benchmarks, redaction of device information and the
  building notes. New documentation: the History tab's Compare page, the NVML `viol_*` throttle-time counters (ms,
  cumulative) and the `limit_board` / `limit_reliability` flags (0/1), leftover storage test files and per-drive PCIe
  link health. The README's Documentation list links docs/benchmarks.md and docs/suites.md.

### Removed

- The built-in `baseline` suite is no longer listed in the app; use the Bench page. It stays in the CLI
  (`stressbench suite run baseline`), and earlier `baseline` runs stay in History and Track.
- The light theme: the app is dark only. The theme buttons in the nav bar and following the Windows theme are gone; a
  theme value left in `gui-settings.json` is ignored.

### Fixed

- Live charts no longer show only `0` on the y axis for some value ranges (CPU + Memory records/s, %, °C and voltage
  charts); every live chart now has at least three labelled gridlines.
- Bad command-line arguments exit 1, as documented, instead of 2, also for `stressbench-gui --smoke`; `--help` and
  `--version` exit 0.
- Markdown exports escape run labels, titles, notes and table cells.
- A GPU hang while `gpu.pcie` prepares ends in a clean error instead of a possible driver or process crash.
- A GPU that faults or runs out of memory while its device is created fails the run instead of reading "not
  supported"; with `device=-1`, Direct3D 12 no longer moves on to the next adapter after such a fault.
- `stressbench spd --port N` puts the PIIX4 SMBus port back on Ctrl+C, Ctrl+Break, window close, logoff and shutdown.
- A malformed plugin table is rejected before the host reads past what the plugin declares.
- A custom duration is kept when you finish dragging or press Enter (capped at 24 h), and "Show window" for GPU Raster
  and GPU Ray is remembered between launches.
- `cpu.clock` (chase): self-verification catches a damaged buffer when the hop count is a whole number of laps
  (before, the expected value was always slot 0). Default settings and scores are unchanged.
- `gpu.vram`: the first iteration no longer includes a one-time startup delay of about 80 ms, so its first reading
  matches the rest.
- Vulkan ray tracing: a failed acceleration-structure build no longer leaks GPU memory for the rest of the process
  when the GPU had already finished the work.
- "Frame times: not available" no longer appears for a `gpu.raster` or `gpu.ray` run that never iterated (CLI and
  reports).
- Intel sensors: core temperature is checked on every core, and one unreadable optional MSR no longer drops that
  core's other readings.
- Storage tests with several workers check that there is free space for every worker's test file, not just one. An
  NVMe media-error rise is counted once per run, not once per worker. A test file left behind after a crash or power
  loss is deleted by the next storage run in the same folder.
- On a volume spread over several NVMe drives, each drive's link is checked against that drive's own maximum, so one
  slow drive is no longer hidden.
- The CLI end of a stored `sys.*` run prints each role's drift line instead of only "see per-role drift".
- Exported compare reports list the regression's notes (dropped runs, unmatched labels) once.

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

[0.4.1]: https://github.com/ktzsol/stressbench/releases/tag/v0.4.1
[0.4.0]: https://github.com/ktzsol/stressbench/releases/tag/v0.4.0
[0.3.0]: https://github.com/ktzsol/stressbench/releases/tag/v0.3.0
[0.2.0]: https://github.com/ktzsol/stressbench/releases/tag/v0.2.0
[0.1.1]: https://github.com/ktzsol/stressbench/releases/tag/v0.1.1
[0.1.0]: https://github.com/ktzsol/stressbench/releases/tag/v0.1.0
