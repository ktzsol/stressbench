# Suites

A suite is a named sequence of workload steps stored as a JSON file. This release defines the file format, five
built-in presets and the commands to list, show, validate and run suites (`suite run`, see "Running a suite").

```
stressbench suite list [--json]
stressbench suite show <name> | --file <path>
stressbench suite validate <name> | --file <path> [--plugin <dll>]
stressbench suite run <name> | --file <path> [--label L] [--ambient C] [--no-store] [--plugin <dll>]
    [--telemetry auto|pawnio|nvml|synthetic|none] [--pawnio-modules DIR] [--no-telemetry]
    [--hw-errors auto|whea|mca|none]
    [--abort-temp C] [--abort-power W] [--abort-channel ID=MAX] [--abort-hw-errors N] [--abort-stall D]
    [--abort-sustain N]
```

`suite validate` checks every step against the installed workloads without running anything: the workload must be
installed and the step's settings (parameters, durations, pinning, abort limits) must be valid. It does not check
core ids, pinning against this machine's cores or abort channels (`suite run`'s pre-flight does, before its first
step) or device presence (GPU, storage target; a missing device is detected when its step starts). It exits with an
error when a step is invalid. An optional step whose workload is not installed is reported as skipped. The four
benchmarks (`bench.cpu`, `bench.memory`, `bench.gpu`, `bench.storage`) cannot be suite steps, not even optional ones:
they have fixed settings and run from `stressbench bench <name>` or the app's Bench page.

## Where suites live

The built-in suites are part of the program. Your own suites are `*.json` files in
`%LOCALAPPDATA%\Stressbench\suites` (the folder is not created for you). Files are read in file-name order. A file that
cannot be read or parsed, or whose suite name is already taken by a built-in or an earlier file, is skipped with a
notice on stderr. Files over 1 MiB are rejected. Use `suite show quick-check` to start a copy of a preset.

## File format

JSON. Unknown fields are rejected, so a misspelt field is an error rather than silently ignored.

Durations are strings in humantime syntax such as `"20s"`, `"3m"`, `"1h 30m"` or `"250ms"`. A bare number is an error
(write `"60s"`, not `60`).

### Suite

| Field         | Type    | Default  | Meaning |
|---------------|---------|----------|---------|
| `name`        | string  | required | `^[a-z0-9][a-z0-9-]{0,63}$` |
| `description` | string  | `""`     | One line of text. |
| `label`       | string  | none     | Configuration label for every run of the suite (up to 64 characters, no control characters, not `#` followed by digits; checked when the suite runs). |
| `on_failure`  | string  | `"stop"` | `"stop"` ends the suite at the first failed step, `"continue"` runs the rest. |
| `abort`       | object  | none     | Abort limits for every step (see below). |
| `steps`       | array   | required | 1 to 256 steps, run in order. |

### Step

| Field                | Type    | Default    | Meaning |
|----------------------|---------|------------|---------|
| `name`               | string  | none       | Display title. |
| `workload`           | string  | required   | Workload id, for example `cpu.heat`. |
| `mode`               | string  | `"stress"` | `"stress"` or `"bench"`. |
| `duration`           | string  | `"60s"`    | Time per repeat. `"0s"` is allowed only with `iterations`. |
| `iterations`         | integer | none       | Per worker per repeat iteration cap. |
| `repeats`            | integer | 3 (bench), 1 (stress) | Repeats; a stress step always runs once. |
| `threads`            | integer | `0`        | Worker threads; 0 = automatic. |
| `params`             | object  | `{}`       | Workload parameters, merged over the defaults (see `docs/workloads.md`). |
| `pin`                | string  | `"none"`   | `"none"`, `"physical_first"`, `"cores"` or `"core_cycle"`. |
| `cores`              | array   | `[]`       | Core ids; only with `pin` `"cores"` or `"core_cycle"`. |
| `dwell`              | string  | `"30s"`    | Time per core with `core_cycle` (at least 100 ms). |
| `transitions`        | boolean | `false`    | Idle↔load schedule with the default load window and idle lengths (see `load`, `idle`). |
| `load`               | string  | `"250ms"`  | Load window per cycle, 10 ms to 10 min. Implies `transitions`. |
| `idle`               | array   | `["2ms","20ms","200ms","2s"]` | Idle lengths cycled after each load window, 1 to 16 strings of 1 ms to 10 min. Implies `transitions`. |
| `idle_before`        | string  | none       | Idle baseline before the step's load, with telemetry and hardware-error recording (1 ms to 1 h). Enables the soak phases. |
| `cooldown`           | string  | none       | Cooldown after the step's last repeat, recorded the same way (1 ms to 1 h). Enables the soak phases. |
| `verify_every`       | integer | `1`        | Verify after every Nth iteration. |
| `stop_on_error`      | boolean | stress: true, bench: false | Cancel the step on the first verify failure or workload error. |
| `seed`               | integer | `24301`    | Run seed. |
| `telemetry_interval` | string  | `"500ms"`  | Sampling interval, at least 50 ms. |
| `abort`              | object  | none       | Abort limits of this step. |
| `optional`           | boolean | `false`    | See below. |

`idle_before` and `cooldown` add the soak phases around a step's load, once per step and not once per repeat. The estimated
suite time includes them. The cooldown is skipped when the step's load stops early, and a hardware error during the cooldown
still counts for the step. See [results.md](results.md#soak-phases).

`optional`: an optional step is skipped when its workload or device is unavailable; errors from a step that actually
ran always count. A missing device is detected when the step starts; `suite validate` checks only that the workload is
installed and its settings are valid.

An optional step is skipped only when the workload reports the device or feature unsupported before its first iteration
(for example a GPU without a usable adapter); a missing or unwritable storage target counts as a failure.

### Abort limits

`abort` objects have the optional fields `temp_c`, `power_w`, `channels` (a list of `{"channel": "<id>", "max": <n>}`),
`hw_errors`, `stall` (a duration, at least `"1s"`) and `sustain` (consecutive samples over a ceiling, default 1). They
have the same meaning as the abort options of `stressbench run`.

A step's limits are the suite-level limits overridden by the step's own: for each of `temp_c`, `power_w`, `hw_errors`,
`stall` and `sustain`, the step value wins if it is set. Channel ceilings are combined: a step channel replaces the
suite entry with the same channel id, other step channels are added.

`best_effort` (boolean, default `false`) makes the limits set by that object best-effort: a limit whose temperature
or power channel, named channel or hardware error source does not exist on this machine is dropped with a warning
instead of refusing the run. Every field keeps the `best_effort` flag of the object that set it (suite level, step, or
the command line, which is always strict), so a step can tighten a best-effort suite limit and make it strict. `stall`
and `sustain` need no source and are never dropped. A temperature ceiling trips when a reading is at or above it for
`sustain` samples, and a watched channel that stops reporting for 5 samples aborts the step (`best_effort` only covers
sources that are missing before the suite starts).

The built-in presets set `"abort": { "stall": "5m" }` (a 5 minute hang watchdog) and no temperature or power ceiling,
because normal peak readings differ widely between machines (many Intel desktop CPUs sit at a 100 C limit under load;
GPU hotspot and memory junction sensors normally read 100-110 C). They set no hardware error limit, so the engine's
default of stopping on the first hardware error applies. To add ceilings, copy a preset into a user suite file and add an `abort`
object (use `best_effort` if the suite should also run on machines without those sensors).

## Running a suite

`stressbench suite run <name>` (or `--file <path>`) runs the steps one after another.

Pre-flight. Before the first step, every step is checked on this machine: its settings, its core ids, pinning and
thread count against this machine's cores, and its abort channels against the telemetry sources that were opened. Device
presence is not checked: a missing GPU or storage target is detected when its step starts; an optional step is then
skipped, any other step fails and follows `on_failure`. A best-effort limit whose source is missing is dropped with a
warning; a strict one (and every `--abort-*` flag, which is strict) makes the pre-flight fail. If any step is invalid
the problems are listed, nothing runs and nothing is stored (exit code 1).

Abort flags. The `--abort-*` flags (same meaning as for `stressbench run`; an unset `--abort-sustain` leaves the suite's
value) are applied over the suite's and the steps' limits, for every step.

Room temperature. `--ambient C` records the room temperature you measured (-30 to 60 °C) in every run of the suite; thermal
results then add the steady temperature over it. It is not a suite key: it belongs to the session, not the suite. °C/W and
`track` do not use it.

Steps. The steps run in order. Each is a normal stored run (unless `--no-store`) linked to the suite and carrying the
`--label` (or the suite's `label`). The telemetry and hardware error sources are opened again for every step after
the first; a warning is printed when they differ from the ones seen in the pre-flight. An optional step is skipped when
its workload is not installed or when the workload reports the device unsupported before its first iteration.

Stopping. A step that is aborted by a limit or cancelled always ends the suite; a failed step, a step the engine
refused to start and a step that completed with errors end it unless `on_failure` is `"continue"`. Steps that did not
run are listed as `not_run`. Ctrl+C cancels the running step and stops the suite; a second Ctrl+C exits at once without
finishing the suite, which is then marked interrupted the next time the store is opened.

Result. The summary lists every step with its outcome and run id. The exit code is the status of the most severe step,
with the codes of `stressbench run`: 0 completed, 2 completed with errors, 3 failed, 130 cancelled, 4 aborted. A
failed pre-flight or bad arguments exit with 1.

### In the GUI

The Stress page can run a suite too: choose the "Suites" tile, next to the workload category tiles at the top of the
form, and pick a built-in or user suite (Reload rescans the user suite folder). The step list shows each step with its
pre-check (an optional step whose workload is missing shows "skipped", an invalid step blocks Start). Start runs the
same pre-flight as `suite run`. The abort settings of a single run do not apply to suites; "Extra abort limits" in
Suite mode are added to every step like `suite run --abort-*` (strict, and a limit set there replaces the suite's
value of the same limit; only temperature and power are offered, the other limits and the sustain count keep the
suite's own or are CLI-only). Suites use the automatic sensor and hardware error sources, and "Save run to history"
under Advanced is the one of the Stress page. While the suite runs, the header shows "step k/N" and the list shows
every step's outcome and run id. Stop cancels the current step and ends the suite (the remaining steps are
`not_run`). When the suite has ended, the Export menu (HTML or Markdown) writes the suite report, the same as
`report suite`.

The Stress page has no bench mode, so a suite run from the app runs every step in stress mode, whatever the step's
`mode` and `repeats` say: a suite you made with steps written for bench mode still runs, as stress steps without
repeats. `stressbench suite run` honours `mode` and `repeats`.

### Cycle on the Stress page

Each hardware tile of the Stress page (CPU, Memory, GPU, Storage) lists "Cycle" first in its workload list, and it is
the selected entry by default (the app opens on CPU with Cycle). A cycle runs every stress workload of that part, as
listed under it, one after another, then again for each further cycle. The order is fixed per part: CPU runs CPU
Clock, then CPU Heat; Memory runs Memory Bandwidth, Memory Latency, Memory Stability; GPU runs the core loads (GPU
Compute, GPU Raster, GPU Ray, GPU 3D Mixed, GPU Heat), then the two VRAM tests (GPU VRAM Bandwidth, GPU VRAM
Stability), then GPU PCIe Link; Storage runs Storage Responsiveness, Storage Throughput, Storage Sustained. Plugin
workloads of a part come after these. "Cycles" (1 to 99, default 1) and "Workload duration" (default 15 min, the same
presets and Custom as Duration) set how many times each workload runs and for how long; the form shows the total.
System has no Cycle, because its workloads span several parts.

A cycle is an ad-hoc suite named `cycle-<part>` (for example `cycle-gpu`): it is stored as one suite with one run per
workload and cycle, so History lists each run under its workload and `report suite <id>` and the header's Export menu
write the suite report. A cycle has no suite score. The limits of the Abort limits section, the Label, Room temperature
and "Save run to history" apply to every workload; a limit that has no sensor on this PC stops the cycle before the
first workload starts, as it does for a suite. A cycle runs at most 256 workloads in total, so Cycles is limited by
the number of workloads of the part.

- **Options.** Each workload runs with the options set on its own entry of the list (for example the drive of a
  storage workload); those options are not remembered after a restart, so a cycle then uses every workload's defaults.
  Core selection, load transitions and soak phases do not apply to a cycle.
- **Unsupported workloads.** A workload this PC cannot run (for example a GPU workload without a suitable GPU) is
  skipped and the cycle goes on. It is tried once per cycle run, so a skipped workload shows as skipped in every later
  cycle without being started again. The header lists the skipped workloads, and says so when nothing ran. The first
  attempt leaves a failed run in History that keeps the workload's own message.
- **Errors.** A cycle stops at the first workload that fails, is aborted by a limit, or finds a verify or hardware
  error; the remaining steps are `not_run`. Here a verify or hardware error stops the workload as a failure ("Stopped on
  error: ..."), where a single Stress run of the same workload would finish as completed with errors. The workload's
  name is put in front of the message in square brackets, in the header ("Stopped during CPU Heat (cycle 1 of 2,
  workload 2 of 2): ..."), in the live monitor, in History and in exported reports (`[CPU Heat] Stopped on error:
  ...`).
- **Stop.** Stop cancels the running workload and ends the cycle.

## Suite report

`stressbench report suite <suite id>` writes one HTML or Markdown report for a stored suite (`suite run` prints the
suite id; `--format`, `--out` and the default file location are the same as for `report run`). It contains:

- A header: label, description, status, start and finish time, wall time, how many steps were planned, run, skipped and
  not run, and the suite uuid.
- A step table with one row per step: step number, name, workload, outcome, run id, mean ops/s, verify errors, hardware
  errors and the hottest temperature reading of the run.
- One System section (the machine is the same for every step), then for each step that ran the full run section of
  that step (configuration, parameters, throughput, per-core quality and so on), under headings that start with
  `Step <n>`. `--summary-only` leaves the System section and the run sections out.

A suite that was interrupted shows a warning with "planned N, got M" steps; steps that were never reached show
`not_run`. An optional step that was skipped at its start shows as `skipped: <reason>` in the table and has no run
section of its own. Known limit: in an interrupted suite, an optional step that was skipped at pre-flight has no stored
run, so it shows `not_run`.

## Built-in suites

The app and the command line's messages show a built-in suite by its title (Quick, Overnight, Transitions,
Thermal). The id in backticks is what `suite run` and `suite show` use, and it does not change. `suite list`
prints the title in a column after the id (empty when it equals the id), and `suite list --json` has a `title` key
next to `name`.

| Suite                            | Steps | About  | Content |
|----------------------------------|-------|--------|---------|
| Quick (`quick-check`)            | 4     | 15 min | `cpu.heat` 3 min; `mem.stability` 5 min; `gpu.compute` (FP32) 3 min (optional); `cpu.heat` core cycle, 4 min at 15 s per core. |
| Overnight (`overnight-soak`)     | 5     | 8 h    | `cpu.heat` 2 h; `mem.stability` 2 h; `cpu.clock` (method `mix`) 1 h; `gpu.compute` (FP32) 1 h (optional); `cpu.heat` core cycle 2 h at 60 s per core. |
| `baseline`                       | 6     | 6 min  | Bench, 3 repeats of 20 s each, label `baseline`, continues after a failure: `cpu.heat`, `cpu.clock` (method `hash`), `mem.bandwidth`, `mem.latency`, `gpu.compute` (FP32, optional), `gpu.vram` (optional). |
| Transitions (`transition-check`) | 2     | 13 min | Idle↔load schedule (default load 250 ms, idles 2 ms, 20 ms, 200 ms, 2 s): `cpu.heat` all threads 5 min; `cpu.clock` (method `hash`) core cycle, 8 min at 30 s per core. |
| Thermal (`thermal-soak`)         | 2     | 74 min | Label `thermal-soak`; each step 2 min idle baseline, 30 min load, 5 min cooldown: `cpu.heat`; `gpu.compute` (FP32, optional). |

`baseline` is for the command line only (`stressbench suite run baseline` runs it in bench mode as above): the app does
not list it. In the app, run the benchmarks from the Bench page (see [benchmarks.md](benchmarks.md)); earlier
`baseline` runs stay visible in History and Track.

The 4 minute core cycle of the Quick suite (`quick-check`) at 15 s per core covers 16 cores. For a CPU with more
cores, copy the preset into a user suite and raise that step's `duration`.

The 8 minute core cycle of the Transitions suite (`transition-check`) covers 16 cores (copy the preset and raise
`duration` for more). At 30 s per core each core gets about 38 load steps (one schedule cycle is about 3.2 s), about 9
of them after a 2 s idle. With the default 500 ms telemetry the per-core clock and voltage columns of its core map are mostly empty (a tick
counts only when it is at least 90% load), but verify failures and errors are still attributed to the core they ran on.

## Example

```json
{
  "name": "cpu-heat",
  "description": "Ten minutes of FFT with a temperature limit.",
  "abort": { "temp_c": 95, "sustain": 3 },
  "steps": [
    { "name": "FFT", "workload": "cpu.heat", "duration": "10m" }
  ]
}
```
