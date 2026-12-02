# Suites

A suite is a named sequence of workload steps stored as a JSON file. This release defines the file format, three
built-in presets and the commands to list, show and validate suites. Running a suite is not available yet; it arrives
in a later release.

```
stressbench suite list [--json]
stressbench suite show <name> | --file <path>
stressbench suite validate <name> | --file <path> [--plugin <dll>]
```

`suite validate` checks every step against the installed workloads without running anything: the workload must be
installed and the step's settings (parameters, durations, pinning, abort limits) must be valid. It does not check
device presence (GPU, storage target), core ids or abort channels; those are checked when the suite runs. It exits
with an error when a step is invalid. An optional step whose workload is not installed is reported as skipped.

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
| `label`       | string  | none     | Configuration label for every run of the suite. |
| `on_failure`  | string  | `"stop"` | `"stop"` ends the suite at the first failed step, `"continue"` runs the rest. |
| `abort`       | object  | none     | Abort limits for every step (see below). |
| `steps`       | array   | required | 1 to 256 steps, run in order. |

### Step

| Field                | Type    | Default    | Meaning |
|----------------------|---------|------------|---------|
| `name`               | string  | none       | Display title. |
| `workload`           | string  | required   | Workload id, for example `cpu.fft`. |
| `mode`               | string  | `"stress"` | `"stress"` or `"bench"`. |
| `duration`           | string  | `"60s"`    | Time per repeat. `"0s"` is allowed only with `iterations`. |
| `iterations`         | integer | none       | Per worker per repeat iteration cap. |
| `repeats`            | integer | 3 (bench), 1 (stress) | Repeats; a stress step always runs once. |
| `threads`            | integer | `0`        | Worker threads; 0 = automatic. |
| `params`             | object  | `{}`       | Workload parameters, merged over the defaults (see `docs/workloads.md`). |
| `pin`                | string  | `"none"`   | `"none"`, `"physical_first"`, `"cores"` or `"core_cycle"`. |
| `cores`              | array   | `[]`       | Core ids; only with `pin` `"cores"` or `"core_cycle"`. |
| `dwell`              | string  | `"30s"`    | Time per core with `core_cycle` (at least 100 ms). |
| `verify_every`       | integer | `1`        | Verify after every Nth iteration. |
| `stop_on_error`      | boolean | stress: true, bench: false | Cancel the step on the first verify failure or workload error. |
| `seed`               | integer | `24301`    | Run seed. |
| `telemetry_interval` | string  | `"500ms"`  | Sampling interval, at least 50 ms. |
| `abort`              | object  | none       | Abort limits of this step. |
| `optional`           | boolean | `false`    | See below. |

`optional`: an optional step is skipped when its workload or device is unavailable; errors from a step that actually
ran always count. Detecting a missing device happens when the suite runs (a later release); `suite validate` checks
only that the workload is installed and its settings are valid.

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

## Built-in suites

| Suite            | Steps | About  | Content |
|------------------|-------|--------|---------|
| `quick-check`    | 4     | 15 min | `cpu.fft` 3 min; `mem.pattern` 5 min; `gpu.fp32` 3 min (optional); `cpu.fft` core cycle, 4 min at 15 s per core. |
| `overnight-soak` | 5     | 8 h    | `cpu.fft` 2 h; `mem.pattern` 2 h; `cpu.int-mix` 1 h; `gpu.fp32` 1 h (optional); `cpu.fft` core cycle 2 h at 60 s per core. |
| `baseline`       | 6     | 6 min  | Bench, 3 repeats of 20 s each, label `baseline`, continues after a failure: `cpu.fft`, `cpu.integer-hash`, `mem.bandwidth`, `mem.latency`, `gpu.fp32` (optional), `gpu.vram` (optional). |

The 4 minute core cycle of `quick-check` at 15 s per core covers 16 cores. For a CPU with more cores, copy the preset
into a user suite and raise that step's `duration`.

## Example

```json
{
  "name": "cpu-heat",
  "description": "Ten minutes of FFT with a temperature limit.",
  "abort": { "temp_c": 95, "sustain": 3 },
  "steps": [
    { "name": "FFT", "workload": "cpu.fft", "duration": "10m" }
  ]
}
```
