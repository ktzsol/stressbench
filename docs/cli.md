# Command-line reference

`stressbench.exe` is the command-line interface. It needs an elevated (administrator) terminal. Run
`stressbench <command> --help` for the options of one command.

```
stressbench [--db <DB>] <command> [options]
```

Global options:

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--db` | path | `%LOCALAPPDATA%\Stressbench\stressbench.db` | Results database file. Every command accepts it. |
| `-h`, `--help` | | | Print help. |
| `-V`, `--version` | | | Print the version. |

Commands: `list`, `describe`, `run`, `bench`, `history`, `compare`, `regress`, `label`, `track`, `export`, `report`, `bundle`,
`suite`, `sysinfo`, `show`, `cores`, `sensors`, `hw-errors`, `spd`, `nvme`, `pcie`. The `stressbench-gui` arguments are
at the end.

## Exit codes

`stressbench run` and `stressbench bench` exit with a code that reflects the run status. A command that fails with an
error exits with 1.

| Code | Meaning |
|---|---|
| 0 | Completed |
| 2 | Completed with errors (verification failures or counted hardware errors were seen) |
| 3 | Failed (a workload error or prepare failure) |
| 4 | Aborted (an abort limit was reached). Comes from `run` and `suite run`, never from `bench`: a benchmark takes no abort limits |
| 130 | Cancelled |
| 1 | Command error (bad arguments, invalid parameters, and so on) |

`--help` and `--version` exit 0.

## list

List the workloads: id, version, class and name, then the fixed benchmarks as a group of their own. Plugins named
with `--plugin` are included.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--plugin` | absolute path | | Load a plugin DLL (repeatable). |

```
stressbench list
```

## describe

Print one workload descriptor as JSON: name, version, class, description, `ops_unit`, `default_params` and
`params_schema`. See [workloads.md](workloads.md). The descriptor of a benchmark (`bench.*`) adds three keys: `run`
(`repeats`, `part_seconds` and `repeat_cap_seconds`, the most one repeat may take: 60 s per part), `parts` (key, name,
workload, version, params, threads, unit and reason of each part, in run order) and `headlines` (key, name,
`in_overall` and the keys of the `parts` of each headline score, in group order).

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<ID>` | workload id | | Required. |
| `--plugin` | absolute path | | Load a plugin DLL (repeatable). |

```
stressbench describe cpu.heat
```

## run

Run a workload. The result is stored in the database unless `--no-store` is given.

```
stressbench run <ID> [options]
```

Workload and parameters:

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<ID>` | workload id | | Required. |
| `--mode` | `stress`, `bench` | `stress` | Run mode. |
| `-p`, `--param` | `key=value` | | Set a parameter (repeatable). |
| `--params-file` | path | | JSON file of parameters. |
| `--seed` | number | `24301` | Random seed. |
| `--verify-every` | N | `1` | Check results every Nth iteration. |
| `--stop-on-error` | `true`, `false` | `true` in stress mode, `false` in bench mode | Stop on the first error. |

Duration and repeats:

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--duration` | duration, e.g. `60s` | `60s` | Time per repeat. |
| `--iterations` | N | | Iteration cap per worker per repeat. |
| `--repeats` | N | 3 in bench mode, 1 in stress mode | Number of repeats. Bench mode only: a stress run always has 1 repeat and ignores the flag without a message. |

For GPU and NVMe storage runs the run summary also prints a `PCIe link ...` line (plus throughput as a percentage of the link for `gpu.pcie`); see [results.md](results.md#pcie-link-health).

Threads and affinity:

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--threads` | N | `0` | Worker threads. `0` = one per logical processor available to the program (with `--pin cores`, one per selected core; with `--pin core-cycle`, 1). Storage workloads use 1 worker for `0`, and GPU workloads always use 1 worker, whatever the value. |
| `--pin` | `none`, `physical-first`, `cores`, `core-cycle` | `none` | Pin worker threads to cores. |
| `--cores` | comma-separated core ids | all cores | Core ids for `--pin cores` and `--pin core-cycle`. Single core: `--pin cores --cores N`. |
| `--dwell` | duration | `30s` | Time per core with `--pin core-cycle`. |
| `--transitions` | flag | off | Idle↔load schedule: a load window of 250 ms, then all workers idle together for 2 ms, 20 ms, 200 ms and 2 s in turn. See [results.md](results.md#load-transitions). |
| `--load` | duration | `250ms` | Load time per cycle. Implies `--transitions`. |
| `--idle` | comma-separated durations | `2ms,20ms,200ms,2s` | Idle lengths cycled after each load window, 1 to 16 entries of 1 ms to 10 min. Implies `--transitions`. |
| `--idle-before` | duration | none | Idle baseline before the load, with telemetry and hardware-error recording but no workers. Enables the soak phases. See [results.md](results.md#soak-phases). |
| `--cooldown` | duration | none | Cooldown after the last repeat, recorded the same way. Enables the soak phases. |
| `--ambient` | °C | none | Room temperature you measured. Thermal results add the steady temperature over it; °C/W and `track` do not use it. |

The soak phases (each 1 ms to 1 h) add wall time to the run and are recorded as `soak_phase` events. Abort limits watch the baseline and
the load only; a limit cannot trip during the cooldown. The cooldown is skipped when the load stops early (Ctrl+C, an abort, a failure, or
a first error under `--stop-on-error`). Ctrl+C during the cooldown ends it early and keeps the load's status, so the exit code is the
load's (0 for Completed); the CLI then prints `cooldown cut short`. Hardware errors seen during the cooldown still count: they make the
run `CompletedWithErrors` (never `Aborted`) and, under stop-on-error, end the cooldown early. With soak phases the `sensors summary
(load phase)` covers the load only. Without sensor channels the phases record nothing, and the CLI warns.

Telemetry and hardware errors:

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--telemetry` | `auto`, `pawnio`, `nvml`, `synthetic`, `none` | `auto` | Sensor source. `auto` uses PawnIO and NVML, each best-effort. `pawnio` is the CPU provider (AMD Zen or Intel Sandy Bridge or later), `nvml` is NVIDIA only, `synthetic` is fake data. |
| `--no-telemetry` | | | Disable sensors (same as `--telemetry none`). |
| `--telemetry-interval` | duration | `500ms` | Sensor sampling interval. |
| `--pawnio-modules` | directory | | Directory holding the PawnIO module blobs. |
| `--hw-errors` | `auto`, `whea`, `mca`, `none` | `auto` | Hardware error detection. `auto` uses WHEA and MCA, each if available. |

Abort limits. See [safety.md](safety.md).

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--abort-temp` | degrees C | | Abort when any temperature channel reaches this value. |
| `--abort-power` | watts | | Abort when any measured power channel reaches this value (CPU and GPU alike). |
| `--abort-channel` | `ID=MAX` | | Abort when a sensor reaches MAX, e.g. `nvml.gpu0_temp=85` (repeatable). |
| `--abort-hw-errors` | N | | Abort once N hardware errors were detected. |
| `--abort-stall` | duration | | Abort if one iteration runs longer than this, e.g. `30s`. |
| `--abort-sustain` | N | `1` | Consecutive telemetry samples at or over a limit needed to abort. |

Storage: `run` has no storage-specific flags. Storage workloads take their settings (`dir`, `file_mib`, `kernel`, and
so on) through `-p`. See [workloads.md](workloads.md).

Plugins:

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--plugin` | absolute path | | Load a plugin DLL (repeatable). See [plugins.md](plugins.md). |

Store and label:

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--label` | text | | Label for this run (up to 64 characters, no control characters, not `#` followed by digits; blank = no label). `compare` and `regress` group runs by label. |
| `--no-store` | | | Do not store the run. |

```
stressbench run cpu.heat --duration 10s --no-store
stressbench run cpu.heat --mode bench --label baseline
stressbench run mem.bandwidth -p kernel=copy -p size_mib=512 --threads 4 --pin physical-first
```

## bench

Run one of the four fixed benchmarks: a fixed mix of workloads in one run. The run ends with one line per headline
score, the overall score when every part that counts in it ran, and a per-part table; a part the hardware cannot run
reads "not supported", and a machine on which every part is not supported prints one line, "This benchmark is not
supported on this hardware", instead. A headline outside the overall score (the VRAM and 3D mixed headlines of
`bench gpu`) says so on its line, "VRAM: 10,120 (not in the overall score)"; a GPU without the VRAM or the 3D mixed
part still has an overall score. A run with unsupported parts, some or all, still ends "Completed" (exit code 0). See
[benchmarks.md](benchmarks.md). The mix, the duration and the three repeats are fixed. The result is stored in the
database unless `--no-store` is given.

`stressbench run bench.<x>` is refused ("`bench.<x>` is a benchmark with fixed settings: use `stressbench bench <x>`"):
a benchmark has no options to tune, so it runs only through `bench`. The exit code is the one of `run`: a part whose
verification fails ends the run as "Completed with errors" (exit 2) with the scores marked `*`, while any other error
of a part fails the run (exit 3). Exit 4 never occurs, because a benchmark takes no abort limits.

```
stressbench bench <cpu|memory|gpu|storage> [options]
```

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--label` | text | | Label for this run (same rule as for `run`). `compare`, `regress` and `track` group runs by label. |
| `--no-store` | | | Do not store the run. |
| `--telemetry` | `auto`, `pawnio`, `nvml`, `synthetic`, `none` | `auto` | Sensor source, as for `run`. |
| `--no-telemetry` | | | Same as `--telemetry none`. |
| `--pawnio-modules` | path | | Directory holding the PawnIO module blobs. |
| `--hw-errors` | `auto`, `whea`, `mca`, `none` | `auto` | Hardware error detection. |
| `--device` | 0 to 15 | first GPU | `bench gpu` only: the GPU to use. |
| `--dir` | path | temp folder | `bench storage` only: the folder for the test file; its drive is the one measured. |

```
stressbench bench cpu
stressbench bench gpu --device 1 --no-store
stressbench bench storage --dir D:\bench
```

## history

Show recent runs.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--limit` | N | `20` | Maximum rows. |
| `--label` | text | | Only runs with this label. |
| `--workload` | id | | Only runs of this workload. |
| `--mode` | `stress`, `bench` | | Only runs of this mode. |
| `--json` | | | Print JSON instead of text. |

```
stressbench history --workload cpu.heat --limit 10
```

A benchmark run shows its headline scores instead of a summed rate (`Compute 10,120 · Raster 9,980 · Ray tracing n/s`;
`n/s` is not supported; "not supported" when every headline is, "—" when there is no usable headline). `--json` adds a
`headlines` array (key, name, in_overall, score, ci, note, caveats, not_supported). For a benchmark run the
`ops_per_sec` field is `null`.

## compare

Compare runs, grouped by label: mean, 95% confidence interval, change against a baseline and significance. Give run
numbers as arguments, or select runs with filters. A run without a label is compared on its own and shown as
`#<run number>`.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `[RUN_IDS]...` | run numbers | | Run numbers to compare (omit to select by filters). An unlabelled run is compared on its own and shown as `#<run number>`. `#12` is accepted too; quote it in a shell. |
| `--workload` | id | | Only runs of this workload. |
| `--label` | text | | Only runs with this label (repeatable; also sets the group order). |
| `--mode` | `stress`, `bench` | | Only runs of this mode. |
| `--baseline` | label | the first group | Baseline label. |
| `--baseline-run` | N | | Baseline: the group that holds this run (for unlabelled runs). Not with `--baseline`. |
| `--include-failed` | | | Include failed and cancelled runs. |
| `--allow-mixed` | | | Compare runs whose settings differ (mode, threads, pinning, cores or params). |
| `--json` | | | Print JSON instead of a table. |

```
stressbench compare --label A --label B
stressbench compare --workload cpu.heat --label A --label B --baseline A
stressbench compare 12 14 15 --baseline-run 12
```

`--label` and `--baseline` always mean a label; a run is named by number only through the positional run numbers and
`--baseline-run`. New labels cannot have the shape `#<number>`, so `#12` on screen means run 12 (a label of that shape
from an older version is shown as it is; relabel it with `stressbench label`).

`compare --json` gives every group a `name` (its label, or `#<run number>` for an unlabelled run) next to its `label`
(null for an unlabelled run), and `baseline_name` next to `baseline`; thermal rows carry `name` too. It includes a `notes`
array of strings (as `regress --json` does). When the compared GPU or NVMe runs saw
different PCIe links under load, one of the notes says so; `regress` and `track` add the same note.

A benchmark is compared by its headline scores: under the table, `compare` prints a headline table (one row per
headline, one column per label, and the change against the baseline), and the throughput cells of the main table read
"mixed units" because the summed throughput of different units is not compared.

For a benchmark, `compare --json` carries the headline scores and their `vs_baseline`; the summed-rate fields of each
group (`run_means[].mean`, `samples`, `stats`, `vs_baseline`) are `null`.

`compare` also prints the average power of each group (CPU package, or the GPU for GPU workloads, while the workload
ran) and its change against the baseline, in a `power:` table or as `Power (...)` rows of a benchmark's headline table;
`--json` adds a `power` array to each group. A negative change uses less power.

When a compared run has thermal results (a soak run), `compare` prints a thermal table under the comparison table, one row
per run and subject with the °C/W change against the baseline group; `--json` adds a `thermal` key with the same rows.

## regress

Find where throughput started dropping across runs, grouped by label, normalised by reference clock. The order of the
`--label` flags is the progression order. A run without a label is its own configuration, shown as `#<run number>`.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `[RUN_IDS]...` | run numbers | | Run numbers to analyse (omit to select by filters). `#12` is accepted too; quote it in a shell. |
| `--workload` | id | | Only runs of this workload. |
| `--label` | text | | Only runs with this label (repeatable; the order is the progression order). |
| `--mode` | `stress`, `bench` | | Only runs of this mode. |
| `--include-failed` | | | Include failed and cancelled runs. |
| `--allow-mixed` | | | Analyse runs whose settings differ (mode, threads, pinning, cores or params). |
| `--drop-pct` | percent | `2` | A configuration regresses when ops/s is significantly lower than the running peak by at least this many percent. |
| `--clock-tol-pct` | percent | `1` | Percent the clock may fall and still count as held. |
| `--json` | | | Print JSON instead of a table. |

```
stressbench regress --workload cpu.heat --label 4000 --label 4200 --label 4400
```

For a benchmark (`bench.*`) `regress` compares the headline scores, not the summed throughput (which adds different
units): one table per headline score with one row per label (`Config`, `n`, `score ± 95% CI`, `Δ score vs peak %`,
`verdict`) and its own summary line, under the title `Benchmark bench.cpu — headline scores of 2 configs (drop ≥ 2 %)`.
There is no overall score and no overall verdict. The verdict words are `baseline`, `insufficient data`, `improved`,
`no significant change` and `regression`; a benchmark has no reference clock, so the clock-normalised kinds do not
apply and `--clock-tol-pct` is accepted but unused. A label with a run that could not run a part of that headline reads
`skipped (not supported)` and is never the peak or a regression. A label gets a score only when every one of its runs
has one for that headline. A label without a score for another reason reads `no score (<reason>)`, with the short
reason of its first unscored run (for example `no data`): it has no verdict, is never the peak or a regression, and
never asks for more repeats. The summary line of that headline then ends with `; no score: <label> (<reason>)`, with
several labels separated by `, `. A score with caveats (errors, an incomplete run, custom settings) keeps its ` *` and
still gets a verdict; the caveat legend and the reference note are printed once under the tables. The exit code is 0
as for any other report. With `--json` the output has `workload_id`, `params` (`drop_pct`), `headlines` (per headline:
`key`, `name`, `configs` with `label`, `name`, `run_ids`, `n`, `score`, `score_caveats`, `ci95_half`, `vs_peak_pct`,
`not_supported`, `no_score` (the reason as a string, or null), `verdict` and `verdict_text`, then `overall_peak`,
`first_regression` and `peak_before_regression` with their `_label`, and `summary`), `runs`, `notes` and `mixed`. The
`verdict` key is `skipped_not_supported`, `no_score`, `regression` or the key of the other verdict words.

## label

Set or clear the label of stored runs. One call changes all the runs listed or none: an unknown run number or a label
that breaks the rule changes nothing. The label of a run's recorded settings changes with it; nothing else about the
run does.

```
stressbench label <RUNS>... (--set <LABEL> | --clear)
```

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<RUNS>...` | run numbers | | Required. Runs to label (`12` or `#12`; quote the latter in a shell). |
| `--set` | text | | The new label: up to 64 characters, no control characters, not `#` followed by digits. Surrounding spaces are trimmed; a blank label clears it. |
| `--clear` | | | Remove the label. |

Exactly one of `--set` and `--clear` is required. One line is printed per run, `run 12: label set to 'stock'` or
`run 12: label cleared`.

```
stressbench label 12 14 --set stock
stressbench label 12 --clear
```

A run bundle (`.sbrun`) opens read-only: import it into a database first. Runs that share a label are compared as one
group by `compare` and `regress`; a run without a label is compared on its own.

## track

Track runs with one label (default `baseline`) across days. The runs are split into series by workload, configuration
and hardware identity, ordered by start time, and each series is checked for drift of throughput, reference clock,
ops/MHz and clock stretch, and for runs with a soak idle baseline also of the thermal resistance (°C/W). It also prints a
"baseline overdue" reminder. It always exits 0: it is a report, not a gate.

`sys.*` runs additionally get one series per role (cpu, mem, gpu) next to the whole-run series, in the role's own unit
and split by the same whole-run configuration. The header shows the role, sub-workload and unit, for example
`sys.power [cpu: cpu.heat, ops/s]`. The cpu and gpu roles carry clock and ops/MHz; role series have no clock stretch or
°C/W, and never trigger the overdue reminder. In JSON, role series carry a `role` object. The whole-run `sys.*` ops/s sums
roles that count in different units.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--label` | text | `baseline` | Track runs with this label. |
| `--workload` | id | | Only runs of this workload. |
| `--mode` | `stress`, `bench` | | Only runs of this mode. |
| `--last` | count | `30` | Analyse only the newest N runs of each series (`0` = all). |
| `--max-age-days` | days | `7` | Remind after this many days without a run (`0` = off). |
| `--drop-pct` | percent | `2` | Percent change that counts as drift (throughput and ops/MHz). |
| `--clock-tol-pct` | percent | `1` | Clock fall, in percent, still counted as steady. |
| `--stretch-pp` | points | `1` | Clock stretch rise that counts, in percentage points. |
| `--cooling-pct` | percent | `10` | °C/W rise that counts, in percent. |
| `--min-span-days` | days | `1` | Days a series must span. |
| `--include-failed` | | | Include failed and cancelled runs. |
| `--json` | | | Print JSON instead of text. |

```
stressbench track
stressbench track --label baseline --workload cpu.heat --max-age-days 14
```

For a benchmark, a series shows the headline scores of its latest run (`latest Compute 10,120 · Ray tracing n/s`, or
`latest not supported` when every headline is) and one trend line per headline score (`Single-thread  n 5  -4.79 %
down`, or `Ray tracing  not supported` when every run of the series lacks it), followed by one verdict line per headline
(`=> Single-thread: score falling`, `stable`, `improved`, `possible drift (not significant yet)` or
`insufficient data: …`). It has no ops/s, clock or ops/MHz trend and no drift verdict of its own, because the summed
throughput adds different units. The "baseline overdue" reminder applies to a benchmark series like to any other. A
headline trend that leaves out runs without that score, such as a run with the part not supported or without data, is
followed by `left out: 2 runs without a score: run 12 (no data), …`.

In `track --json`, the series of a benchmark has `null` for each run's `point.ops_per_sec` and `point.ops_per_mhz`; its
runs carry the `headlines`, the series has no ops/s trend, and `headline_trends` lists one entry per headline (`key`,
`name`, `not_supported`, `metric` with `n` and `trend`, `verdict`, which is `null` when `not_supported`, and
`left_out`, present only when runs were left out: one `{run_id, reason}` per run without that score). Each run's
headline carries `no_score` with the reason when it has no score for a reason other than not supported. Other series
have no `headline_trends`.

## export

Export stored runs as JSON or CSV.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<RUN_IDS>...` | run ids | | Required. Runs to export. |
| `--format` | `json`, `csv` | `json` | Output format. `json` is an array, `csv` has a header line. |
| `--what` | `summary`, `repeats`, `iterations`, `telemetry` | `summary` | What to export: one row per run, repeat, iteration or sensor reading. `iterations` and `telemetry` can be large. |
| `--out` | path | stdout | Output file. |

```
stressbench export 1 2 3 --format csv --out runs.csv
```

The summed throughput of a benchmark run is left out: in the `summary` CSV its `ops_per_sec_mean`, `ops_per_sec_stddev`,
`ci95_low`, `ci95_high` and `cv_pct` cells are empty, and in the `repeats` CSV its `ops`, `ops_per_sec` and
`ops_per_mhz` cells are empty (`repeats` JSON: `null`). The `score` and `bytes` columns stay.

The `summary` CSV ends with `unfinished_parts`: for a benchmark that hit its time limit and ended Failed, the parts that
did not finish, separated by `; ` (a part cut mid-measurement reads `<name> (cut short)`); empty otherwise. JSON exports
carry the same list in the run's failure message.

## report

Write an HTML or Markdown report. It has three subcommands. See [results.md](results.md).

### report run

Report for one stored run.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<RUN_ID>` | run id | | Required. |
| `--format` | `md`, `html` | `html` | Report format. `html` is self-contained. |
| `--out` | path or `-` | a new file in `%LOCALAPPDATA%\Stressbench\reports` | Output file (`-` = stdout). The path is printed. |

```
stressbench report run 12 --format md --out -
```

### report suite

Report for one stored suite: a header, a per-step table and, for each step that ran, the run section of that step. The
suite id is printed by `suite run`. See [suites.md](suites.md#suite-report).

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<SUITE_ID>` | suite id | | Required. |
| `--summary-only` | | off | Header and step table only: no per-step run sections and no System section. |
| `--format` | `md`, `html` | `html` | Report format. `html` is self-contained. |
| `--out` | path or `-` | a new file in `%LOCALAPPDATA%\Stressbench\reports` | Output file (`-` = stdout). The path is printed. |

```
stressbench report suite 3 --format md --out -
```

### report compare

Comparison plus a clock-normalised regression report. It takes the selection and analysis options of `compare` and
`regress`. The report includes the Thermal table when a compared run has thermal results. For a benchmark the report
has the headline table, "mixed units" throughput cells like `compare`, and a "Peak before regression (headline
scores)" section with one table per headline score (the same words and rules as `regress`: no overall verdict, `skipped
(not supported)`, a ` *` on a caveated score, no clock). `--no-regress` leaves the section out.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `[RUN_IDS]...` | run numbers | | Run numbers to compare (omit to select by filters). An unlabelled run is compared on its own and shown as `#<run number>`. |
| `--workload` | id | | Only runs of this workload. |
| `--label` | text | | Only runs with this label (repeatable; also sets the group order). |
| `--mode` | `stress`, `bench` | | Only runs of this mode. |
| `--baseline` | label | the first group | Baseline label. |
| `--baseline-run` | N | | Baseline: the group that holds this run (for unlabelled runs). Not with `--baseline`. |
| `--include-failed` | | | Include failed and cancelled runs. |
| `--allow-mixed` | | | Compare runs whose settings differ (mode, threads, pinning, cores or params). |
| `--drop-pct` | percent | `2` | Regression threshold, as in `regress`. |
| `--clock-tol-pct` | percent | `1` | Reference clock tolerance, as in `regress`. |
| `--no-regress` | | | Leave the regression section out. |
| `--format` | `md`, `html` | `html` | Report format. |
| `--out` | path or `-` | a new file in `%LOCALAPPDATA%\Stressbench\reports` | Output file (`-` = stdout). The path is printed. |

```
stressbench report compare --label A --label B --format md --out compare.md
```

## bundle

Export, import or inspect run bundles (`.sbrun`). Subcommands: `export`, `import`, `info`.

To browse a bundle's runs without importing them, see "Viewing a bundle" in [results.md](results.md).

### bundle export

Write stored runs to a bundle. The bundle is redacted by default: redaction strips the storage `dir` parameter, the
PawnIO library path and the user-profile part of paths in text. The label, GPU PCI/LUID and memory part numbers are
kept.

Known limitation: `compare` keeps the full resolved parameters of a run, so a redacted storage run
(`dir = "<redacted>"`) is reported as a mixed configuration against local storage runs. Compare imported storage runs
among themselves, use `--allow-mixed`, or export with `--no-redact`.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<RUN_IDS>...` | run ids | | Required. Ids of the runs to export. |
| `-o`, `--out` | path | a new file in `%LOCALAPPDATA%\Stressbench\bundles` | Output file (must not exist). The path is printed. |
| `--no-redact` | | | Keep paths and other redacted fields. |

```
stressbench bundle export 1 2 3 --out my-runs.sbrun
```

### bundle import

Import a bundle's runs into the database. Runs already present are skipped.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<PATH>` | file | | Required. Bundle file. |

```
stressbench bundle import my-runs.sbrun
```

### bundle info

Show what a bundle holds.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<PATH>` | file | | Required. Bundle file. |
| `--json` | | | Print JSON instead of text. |

```
stressbench bundle info my-runs.sbrun
```

## suite

Run a named sequence of workload steps, or check and show one. The subcommands:

| Subcommand | What it does |
|---|---|
| `suite list` | List the built-in and user suites (`--json` for JSON). |
| `suite show` | Print one suite as JSON, by name or from a file (`--file`). |
| `suite validate` | Check a suite without running it, by name or from a file (`--file`). |
| `suite run` | Check every step, then run them in order, by name or from a file (`--file`). |

The suite file format, the flags of `suite run` and its exit codes are in [suites.md](suites.md).

```
stressbench suite list
stressbench suite run quick-check
```

## sysinfo

Print system information as JSON. It has no options besides `--db`.

```
stressbench sysinfo
```

## show

Show one stored run as JSON. For a benchmark run the JSON has a `headlines` array and a `parts` array, and the
headline scores are also printed on one line to stderr first (the JSON keys are sorted, so they do not come first).
For a benchmark run `ops_per_sec_mean` and `ops_per_sec` are `null`; the `summary` object is the stored record as it is.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<RUN_ID>` | run id | | Required. |

```
stressbench show 12
```

## cores

Per-core quality map of a stored pinned `cpu.*` run: errors, WHEA/MCA hardware errors, clock stretch and VID per core.
Prints a notice and exits 0 when the run has no map (unpinned or not a CPU workload). Details in
[results.md](results.md#per-core-quality-map).

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `<RUN_ID>` | run id | | Required. |

```
stressbench cores 12
```

The table of a benchmark run has no throughput column: its summed throughput adds different units.

## sensors

Sample the hardware sensors (AMD or Intel through PawnIO, NVIDIA through NVML) a few times and print them. It does not
run a workload.

NVIDIA GPUs also report `nvml.gpu<N>_core_voltage` (V). NVML has no voltage API, so this one is the driver-reported core
voltage read through NVAPI (`nvapi64.dll`, query only). It is absent on drivers or GPUs that do not report it.

NVIDIA GPUs also report how long the GPU was held back, as cumulative time in ms: `nvml.gpu<N>_viol_power` (power cap),
`_viol_thermal` (thermal slowdown), `_viol_sync_boost` (sync boost), `_viol_board` (board-level limit),
`_viol_low_util` (low utilisation), `_viol_reliability` (reliability limit), `_viol_total_app_clocks` (time below the
application clocks) and `_viol_total_base_clocks` (time below the base clocks). A counter the GPU does not support is
left out. Next to the 0/1 flags `nvml.gpu<N>_limit_power`, `_limit_thermal` and `_limit_hw` (power cap or brake, thermal
slowdown, hardware slowdown) are `nvml.gpu<N>_limit_board` (the board-level voltage limit, "Board Limit" in
`nvidia-smi`) and `nvml.gpu<N>_limit_reliability` (clocks lowered for the reliability of the part).

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--pawnio-modules` | directory | | Directory holding the PawnIO module blobs. |
| `--interval` | duration | `1s` | Time between samples. |
| `--count` | N | `3` | Number of printed samples (after one baseline sample). |

```
stressbench sensors --count 5 --interval 2s
```

## hw-errors

Print recent WHEA-Logger events from the System log, or with `--kernel` the decoded Kernel-WHEA/Operational event 42
entries. It does not run a workload.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--max` | N | `20` | Maximum number of events. |
| `--banks` | | | List MCA bank types instead. Needs PawnIO and elevation. |
| `--kernel` | | | List Kernel-WHEA event 42 entries instead. |
| `--pawnio-modules` | directory | | Directory with the PawnIO modules (with `--banks`). |

```
stressbench hw-errors --max 50
```

## spd

Read and decode DIMM SPD over SMBus. It is read-only and needs PawnIO and elevation. Only allow-listed page-select
writes are issued (SPD5118 MR11, EE1004 page 0/1) and page 0 is always restored. The PIIX4 port is never switched
unless `--port` is given. Interrupting the command (Ctrl+C) in the middle of a scan can leave an SPD5118 on a non-zero
page. The command then refuses to touch it (MR0/MR1 read 0) until a power cycle. The whole scan takes about 1-2
seconds.

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--pawnio-modules` | directory | | Directory holding the PawnIO module blobs. |
| `--port` | 0 to 2 | leave the port alone | Use this PIIX4 SMBus port, then restore it. |
| `--json` | | | Print JSON instead of text. |
| `--raw` | | | Add a hex dump (serial masked unless `--serial`). |
| `--serial` | | | Show the DIMM serial number. |

```
stressbench spd --json
```

## nvme

Show NVMe SMART and health data for every physical drive (read-only).

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--json` | | | Print JSON instead of text. |

```
stressbench nvme
```

## pcie

Show the PCIe link of every GPU and NVMe drive (read-only): the current link, the device's own maximum, and, for NVIDIA
GPUs, the best link the slot allows (`slot max`, from NVML).

| Flag | Value | Default | Meaning |
|---|---|---|---|
| `--json` | | | Print JSON instead of text. |

```
stressbench pcie
```

```
NVIDIA GeForce RTX 5080  current Gen1 x16  device max Gen5 x16  slot max Gen5 x16
  note: below the best link this slot allows; links slow down when idle (a gpu.* or storage.* run records the loaded link)
PhysicalDrive0 Samsung SSD 990 PRO  current Gen4 x4  device max Gen4 x4
```

Links drop speed at idle, so a link below its maximum is normal on an idle machine. Any `gpu.*` or `storage.*` run records
the link under load. For NVMe drives the host (slot) maximum is unknown, so a drive running below its device maximum may
be limited by the slot. Bus, device and function numbers are in the `--json` output; instance ids and serials never are.

## stressbench-gui

`stressbench-gui.exe` starts the graphical interface. It also needs administrator rights. It takes two optional
arguments, in any order:

```
stressbench-gui [--plugin <absolute path to dll>]... [--smoke <workload-id>]
```

| Flag | Value | Meaning |
|---|---|---|
| `--plugin` | absolute path to a DLL | Load a workload plugin (repeatable). |
| `--smoke` | workload id | Developer/test flag: start the GUI, run this workload briefly as a self-test (stress mode, 5 seconds, 2 threads, default parameters), print a `SMOKE:` result line and exit. The exit code is 0 only if the run completed with iterations and telemetry points, otherwise 1; bad arguments given together with `--smoke` exit 1, as in the CLI. A fixed benchmark id (`bench.*`) runs on the Bench page's fixed setup instead. |

The `SMOKE:` line is printed to standard output, which the release exe (a Windows-subsystem program) has no console
for: read it by redirecting the output, otherwise only the exit code is visible. Bad arguments without `--smoke` start
the GUI normally with an "arguments ignored" notice.
