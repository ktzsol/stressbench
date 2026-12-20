# Results, comparison, reports and bundles

This page explains what Stressbench stores for a run, how to compare runs and find regressions, how to write
reports, and how to move runs between machines with bundles.

## Stored runs

A run is stored in the database unless you pass `--no-store` (CLI) or clear "Save run to history" under Advanced (GUI). Each run has an
id, a UUID, the workload, the mode (`stress` or `bench`), an optional label, and a status: `completed`,
`completed_with_errors`, `failed`, `cancelled`, `aborted` or `interrupted`. A run that has not finished yet has no
status and `history` shows it as `unfinished`. See [safety.md](safety.md) for aborted and interrupted runs.

Besides the summary, a run keeps the full run options and resolved workload parameters, the system information
captured at the start (CPU, topology, firmware, memory modules, GPUs, operating system, PawnIO state), the
per-iteration timings, the telemetry readings and the run events (hardware errors, verification failures, aborts, and
the soak phase markers).

The default database is `%LOCALAPPDATA%\Stressbench\stressbench.db`. Use `--db <path>` to work with another file.

### Labels

`--label <text>` tags a run with a configuration name, for example `baseline` or `ram-6000`. A label names a group: it
is what `compare` and `regress` group by, so give every run of one configuration the same label.

The label rule is the same when a run starts and when you change a label later: surrounding spaces are trimmed, a blank
label means no label, a label has at most 64 characters, it contains no control characters (line breaks, tabs) and it
is not `#` followed by digits (`#12`): labels can no longer have that shape, because `#12` on screen means run number 12.
A label that breaks the rule is refused with a message, before the run starts.

A run without a label is compared on its own: it is its own group, named by its run number (`#12`). So labelled and
unlabelled runs can be compared together.

**Changing a label later.** A label can be set, changed or cleared on any stored run. In the GUI, open the run in
History and use "Edit label", or tick runs in the History list and use "Label (n)" to label them all at once. On the
command line:

```
stressbench label 12 14 --set stock
stressbench label 12 --clear
```

The runs are not touched otherwise; only the label (and the label recorded in the run's settings) changes. A run bundle
(`.sbrun`) opens read-only, so import it into a database first.

**Label or run number.** `--label`, `--baseline` and the GUI label field always mean a label. A run is named by its
number only through the positional run numbers (`compare 12 14`, where `#12` is also accepted but must be quoted in a
shell), `--baseline-run` and the ticks in the GUI. A label of the form `#<number>` from an older version is still
shown as it is; relabel it to remove the clash with run numbers.

### Throughput numbers

Every workload reports throughput in its own unit (`ops_unit` in `stressbench describe`): for example `flop`, `MiB`,
`loads`, `ray` or `IO`. `history` and `compare` show the throughput of a workload run as ops per second (a benchmark
shows its scores instead). These values:

- are comparable between runs of the same workload with the same parameters on the same machine,
- are not comparable between different workloads, and
- are not comparable with Cinebench, 3DMark or any other tool.

A run has one throughput value per repeat. `--mode stress` runs one repeat (it ignores `--repeats`) and `--mode bench`
runs three by default (`--repeats` changes that). The run's reported mean is the mean of its repeats.

Next to the throughput, `history`, `compare` and `regress` show a **score**: the run's mean throughput divided by the
frozen throughput of a reference system for the same workload, version and variant, times 10,000. Twice the throughput
gives twice the score, and 10,000 is the reference system running the workload at its default settings. A run with
errors, one that did not finish and one with non-default settings are still scored and marked `*`. The score is `—` for
a workload without a reference, such as a plugin. For a benchmark, see "How a benchmark is scored" in
[benchmarks.md](benchmarks.md).

### Derived FPS (GPU Raster and GPU Ray)

`gpu.raster` and `gpu.ray` show a derived FPS next to their pixel/s or ray/s rate: in the GUI run view (its FPS
figure, see "Headline figures in the app"), the History table and run detail, the CLI run summary and `history`
list, and in `report run` and suite reports. The History table and the `history` list use the short form `N FPS` (the Throughput header tooltip and a legend line below the list say
it is wall clock). One frame is one full render of the scene: FPS = pixel/s ÷ (width × height) for GPU Raster and
ray/s ÷ (width × height × rays) for GPU Ray, using the parameters the run used (shown under Parameters).

The FPS is wall-clock: it includes submission, readback and the check pass, so it differs from, and is normally lower
than, the GPU-only `avg` fps of the [frame-time analysis](#frame-time-analysis). It is derived for display only: never
stored, scored or compared. Pixel/s and ray/s remain the run's unit. It is not comparable between runs with a
different resolution or any other scene parameter (for example width, height, rays, objects or detail); the pixel/s
or ray/s rate holds up better across them, so compare that instead (it is exactly comparable only between runs
with the same parameters).

### Headline figures in the app

The GUI does not headline a stress run with one throughput number. The run view (while the run goes and after it) and
a stored run's page in History show a set of figures that fits the part the workload stresses. A benchmark keeps its
score tiles, and the CLI, History's list, Compare and Track are unchanged.

| Workload | Figures |
| --- | --- |
| `cpu.clock`, `cpu.heat` | CPU active clock, CPU temperature, CPU package power |
| `cpu.memory` | Throughput, CPU active clock, CPU temperature, CPU package power |
| `mem.bandwidth`, `mem.latency` | Throughput, CPU temperature, CPU package power |
| `mem.stability` | CPU temperature, CPU package power |
| `gpu.compute` | Throughput, GPU clock, VRAM clock, GPU temperature, GPU power |
| `gpu.heat` | GPU clock, VRAM clock, GPU temperature, GPU power |
| `gpu.raster`, `gpu.ray`, `gpu.mixed` | Throughput, FPS, GPU clock, VRAM clock, GPU temperature, GPU power |
| `gpu.bandwidth` | Throughput, VRAM clock, GPU clock, GPU temperature, GPU power |
| `gpu.vram` | VRAM clock, GPU clock, GPU temperature, GPU power |
| `gpu.pcie` | Throughput, GPU temperature, GPU power |
| `storage.throughput`, `storage.responsiveness`, `storage.sustained` | Throughput, drive temperature |
| `sys.power` | CPU + GPU power, CPU package power, GPU power |
| plugin | Throughput |

Each caption ends with a qualifier. While the run goes, every figure is "now", the current reading. After the run, and
on a stored run's page, throughput and FPS are the "mean" over the repeats (throughput with its 95 % interval),
temperatures are the "peak", the highest reading of the whole run, and every other figure is the "avg", the average
over the time the workload was doing measured work (the same rule as the power lines of Compare).

The sources: CPU active clock is the mean over the cores of the active clock; CPU temperature is Tctl on AMD and the
package temperature on Intel; CPU package power is the package power sensor; the GPU figures are the graphics clock,
memory clock, temperature and power of the GPU the run loaded. "CPU + GPU power" is the sum of the CPU package power
and the GPU power, not wall power, and is shown only when both are measured. The drive temperature is the NVMe
temperature the storage workloads read. A figure whose sensor is missing reads "not available", never 0. The FPS of
`gpu.mixed` (its pixel/s over the pixels of one frame) is shown in these figures only.

Six workloads leave their throughput off the figures because it means little on its own: `cpu.clock`, `cpu.heat`,
`mem.stability`, `gpu.heat`, `gpu.vram` and `sys.power` (whose rate adds different units). Their throughput is on the
throughput graph of the Overview page (a "Throughput (now)" or "Throughput (mean)" line above the graph), on the Table
page and in History's "Mean" line.

When a run loads more than one hardware part (`sys.power`), the Overview's sensor summary, the Graphs page and the Table
page show the sensors in one block per part, the CPU first and then the GPU, each block ordered by sensor type as
before. A run that loads one part looks as before.

The Graphs and Table pages have a Sensors menu in the tab row, next to the Log tab. It lists every sensor type of the
run (clock, effective clock, temperature, power and so on, under a CPU or GPU label when its sensors belong to more than
one part) with a checkbox. Unticking a type hides it on both pages at once: its graph card on Graphs and its rows on
Table (a table section with no visible row is left out). "Hide all" and "Show all" at the top of the menu change every
type in one click; for example "Hide all" followed by ticking the CPU's active clock and effective clock leaves just
those two. The menu stays open while you tick boxes. Its button reads "Sensors (N hidden)" while the run has N hidden types. The choice
only changes what these two pages draw: recording, stored runs, the headline figures, the Overview page, reports and
the command line are unaffected, and the Table's "Workload" section stays. It is remembered across restarts as
`hidden_sensors` in `gui-settings.json` and applies to the next run too, for the sensor types that run has. If every
type is hidden, the pages say so and point to "Show all".

The run view uses the window width. The Table page shows its sections in as many columns as the width fits (the widest
section sets the column width: one column in a narrow window, two at the default size, more on a wide or full-screen
window), the Overview's sensor summary puts the CPU and GPU blocks next to each other when both fit, and the Graphs
page shows up to six columns of 460 pixels or more. All of it follows the window as it is resized, and nothing scrolls
sideways. A long sensor name on the Table page wraps onto a second line when its section would otherwise be too wide for
two columns at the default window size.

## Looking at runs

```
stressbench history
stressbench history --workload cpu.heat --label A --limit 50
stressbench show 12
```

`history` prints one line per run: id, start time, workload, mode, status, `score <N>`, mean ops/s (with a 95% interval
when the run has at least two repeats, plus a derived `N FPS` for GPU Raster and GPU Ray runs, explained by a legend line
under the list), errors and label. For a benchmark the line has the headline scores in place of the score and the rate.
`--json` prints JSON (without the FPS). `show <id>` prints the whole run as JSON: spec,
resolved parameters, system information, per-repeat summary, `ops_per_sec` statistics, the counts of events,
iterations and telemetry readings, and a `crash` object (null unless the run was interrupted). The JSON contains
hardware identifiers of the machine (CPU model, GPU names, firmware and board strings), so look at it before you
post it.

## Comparing configurations

```
stressbench compare --label A --label B
stressbench compare --workload cpu.heat --label A --label B --baseline A
stressbench compare 3 4 7 9
```

`compare` groups the selected runs by label and prints one row per group (a run without a label is its own group,
named `#<run number>`): the number of runs, the number of
repeats `n`, verification errors, the `score`, the mean throughput, the 95% confidence interval as a percentage of the
mean (`95% CI`), the coefficient of variation (`CV`), min, max, and the change against the baseline group.

- With run numbers, those runs are compared. Without them, `--workload`, `--label` and `--mode` select runs. Repeat
  `--label` to choose groups: the order of the flags is the order of the rows.
- The baseline is the first group unless `--baseline <label>` names another one, or `--baseline-run <N>` picks the
  group that holds run N (the way to choose an unlabelled run, for example `compare 3 4 7 --baseline-run 7`). The two
  options exclude each other.
- Samples are the per-repeat throughput values, pooled across all runs of a label. Repeats within one run are
  correlated, so the interval is optimistic when a label has several runs.
- The change column shows the difference of the mean against the baseline in percent. A `*` marks a difference that is
  significant in Welch's t-test at the 95% level (p < 0.05). No `*` means the data do not show a difference, not that
  there is none.
- A group needs at least two repeats in total for an interval and a test. With fewer, the table shows `n<2` and
  prints a hint: use `--mode bench`, `--repeats`, or add runs. A single stress run has one repeat.
- Failed and cancelled runs are left out unless you pass `--include-failed`. Unfinished and interrupted runs are never
  used. The CLI prints a note for every run it drops.
- `--json` prints JSON instead of a table.
- For a benchmark (`bench.*`) the summed throughput is masked ("mixed units") and a second table lists the headline
  scores: one row per headline, one column per group, and the change of each headline against the baseline. A headline
  with a part the hardware cannot run reads "not supported". A headline that is not in the overall score (the VRAM
  and 3D mixed headlines of `bench.gpu`) says so in its row label, "VRAM (not in the overall score)". `--json` adds
  `headlines` to each group; each headline has an `in_overall` flag.
- A power table (a `Power (...)` row for a benchmark) shows each group's average CPU package or GPU power while the
  workload ran (a sensor reading, not wall power; computed from the stored telemetry, so older runs have it) and its
  change against the baseline; a negative change uses less power, and "—" means the run has no reading.

### What counts as the same configuration

All compared runs must be of one workload; otherwise `compare` stops with an error. They must also share one
configuration, built from:

- the mode (`stress` or `bench`),
- the thread count option,
- the pinning policy and the selected cores,
- the resolved workload parameters (every parameter and its effective value),
- the page kind that was actually obtained, for workloads that request `auto` pages,
- whether a hypervisor was present when the run started,
- the load transition schedule, if any (see [Load transitions](#load-transitions)), and
- for `gpu.*` workloads, the identity of the stressed GPU (name and PCI address, or the API and index when there is no
  PCI address). The `device` parameter itself is ignored; two runs on the same GPU match even if one used automatic
  selection and the other an explicit index.

The duration, seed, label and repeat count are not part of the configuration. Telemetry and BIOS or driver settings
are not either: those are what you change between labels.

If the configurations differ, `compare` refuses and lists which runs differ and in what (`mode`, `threads`,
`pinning`, `cores`, `params`, `effective page kind`, `hypervisor`, `stressed GPU`, `load schedule`). Pass `--allow-mixed` to compare
anyway. The CLI prints a `warning:` line with the differences, and differences in the table may come from the
configuration instead of the change you made. A `gpu.*` run whose GPU could not be identified counts as a different
GPU from an identified one, so comparing the two needs `--allow-mixed`.

## Finding a regression

```
stressbench regress --workload cpu.heat --label 4000 --label 4200 --label 4400
```

`regress` walks the configurations (runs sharing a label, or a single unlabelled run shown as `#<run number>`) in
order and compares each with the best result so far (the running peak). Its table has one row per configuration: the
label, `n` (repeats), the `score`, mean throughput with a 95% interval, the reference clock, throughput per MHz, the
change in throughput and in clock against the peak, and a verdict.

- **Order.** The order of the `--label` flags is the progression order. Without `--label`, groups are ordered by the
  first run id of each label or unlabelled run.
- **Regression.** A configuration regresses when its throughput is significantly lower than the running peak (Welch's
  t-test, 95%) by at least `--drop-pct` percent (default 2).
- **Reference clock.** For CPU workloads it is the active clock of the cores the workload ran on
  (`amd.core<N>_active_clock` or `intel.core<N>_active_clock` telemetry, so AMD or Intel telemetry through PawnIO is
  required), averaged over each repeat. It needs a pinned run (`--pin` other than `none`), because the cores come from
  the recorded logical processor of each iteration. For `gpu.*` workloads it is the NVML clock of the stressed GPU: the
  memory clock for `gpu.vram` and `gpu.bandwidth`, the graphics clock for the other `gpu.*` workloads. A core-clock
  throttle that slows `gpu.vram` or `gpu.bandwidth` is not seen by its memory-clock reference, so check the graphics
  clock and limit flags in the run's telemetry before trusting a same-clock verdict of either.
  For a `sys.*` run the run total has no reference clock; within-run drift uses the CPU role's effective clock
  (pinned runs) and the GPU role's NVML clock (see the sys section of the workloads reference).
- **Clock held.** The clock counts as held when it is at most `--clock-tol-pct` percent below the peak's clock
  (default 1).

The verdicts are:

| Verdict | Meaning |
|---|---|
| baseline | The first configuration with at least two repeats. |
| improved | Throughput is significantly higher than the running peak. |
| no significant change | Nothing significant. |
| REGRESSION (clock held or rose) | Throughput dropped and the clock did not: the loss is not explained by frequency. |
| regression (clock dropped) | Throughput dropped and the clock dropped by more than the tolerance. |
| regression (clock unknown) | Throughput dropped, but there is no reference clock to compare. |
| efficiency drop | Throughput did not regress, but throughput per MHz is significantly lower than the peak's by at least `--drop-pct`. |
| insufficient data | Fewer than two repeats, or no earlier peak to compare with. |
| units differ | The configurations store different throughput units (only with `--allow-mixed`, e.g. different `gpu.compute` math), so throughput is not compared across them; the summary line names no peak or regression. |

Each row's throughput is shown in its own unit ("mixed units" when that configuration's own runs differ). The line
under the table names the peak and the first regression, or says that none was detected. Notes list runs without a
reference clock and the reason (for example "unpinned or recorded before LP tracking"). Flags and defaults are in
[cli.md](cli.md). The Compare page of the GUI History tab uses the same analysis. For a benchmark the section is
"Peak before regression" too, with one table per headline score (label, repeats, score, change against the peak,
verdict: `baseline`, `insufficient data`, `improved`, `no significant change`, `regression`, `skipped (not
supported)` or `no score (<reason>)`), only the Drop threshold, and no clock; the exported report carries it as
"Peak before regression (headline scores)".

## Load transitions

With `--transitions` (or `--load` or `--idle`; suite steps use `transitions`, `load` and `idle`) a run alternates load and
idle. All workers run back-to-back iterations for the load window. Then all of them go idle together for the next
length in the idle list, and they all start again at the same moment. The idle list is cycled, so by default the load
steps follow idles of 2 ms, 20 ms, 200 ms and 2 s in turn. An undervolt or Curve Optimizer fault often shows at the load
step after an idle, and the depth of the idle matters.

The idle starts when the last worker has finished its iteration, so each idle is at least the listed length. The idle
is an engine sleep between iterations. It is not busy time, so ops/s is the throughput of the load phases. The stall
limit does not see the idle either.

During an idle the engine sleeps in steps of at most 250 ms, so a stop request is noticed within 250 ms.

The reference clock of the regression analysis is the active clock (C0 frequency), so idle time does not lower it.

In the GUI, tick **Load transitions** in the Run form and set the load window and the idle lengths in ms. The load
window and idle lengths are remembered between launches; the tick is not, so each session starts with continuous
load. The event log shows the schedule when the run starts.

The core map uses only telemetry ticks a core was busy for at least 90% of. Short gaps between a core's own
iterations count as busy, but on a scheduled run a gap of half the shortest idle or more does not. So a tick counts
only when load fills at least 90% of it: per-core clock and power come from ticks that are at least 90% load.
Voltage, like the requested clock, is sampled at the tick instant, so it can still land in a short idle. With the
default 500 ms telemetry interval and 250 ms load window, a tick counts only when the idles inside it add up to
50 ms or less, so a scheduled run has few per-core samples, and a schedule with only long idles (for example
`--idle 200ms`) has none. For per-core values on a scheduled run, use a telemetry interval well under the load
window, or idles short enough to fit inside a tick.

The live ops/s readout averages over wall-clock time, idle included, so on a scheduled run it reads below the summary
figure.

The first iteration after each idle carries an `idle_before` metric: the idle that worker measured, in ms. A verify
failure or workload error in a load window that follows an idle ends with `(load window after N ms idle)`.

When at least one verify failure or workload error came in a load window after an idle, the CLI end-of-run summary,
the exported run and suite reports and the GUI run detail show a section "Failures by preceding idle". It has one line
per idle length of the schedule, with the failures and the number of load windows that followed that idle. Failures in
the first load window or during setup are counted apart. A failure is counted in the load window where it was
detected, so with verify every N > 1 it may come from an earlier window. Hardware errors are not split by idle. The
section counts failure events, one per failed verify or workload error, so its totals can differ from the run's
"Errors" count, which adds up the errors each verify found.

Telemetry does not resolve transients. The default interval is 500 ms and the minimum 50 ms, each value is averaged
over a tick, and the sampler briefly wakes every core at each tick. So the test catches faults (verify, WHEA, crash)
at the transitions. It does not plot them. A longer telemetry interval disturbs idle cores less.

The schedule is part of the configuration key for `compare`, `regress` and `track`: runs with and without it, or with
different schedules, are not the same configuration. The core map shows no clock stretch for a scheduled run, because
the requested clock is a point sample that is often taken in the middle of an idle.

## Soak phases

With `--idle-before` and `--cooldown` (suite steps use `idle_before` and `cooldown`) a run gets an idle baseline before the
first repeat and a cooldown after the last. Telemetry and hardware-error polling run through both phases and the run clock
keeps counting, but no worker exists, so no iterations are recorded. Each phase is 1 ms to 1 h.

In the GUI, tick **Soak phases** in the run setup and set the idle baseline and cooldown in seconds; the built-in
Thermal suite (`thermal-soak`) sets both for each step. The optional **Room temperature** setting (a checkbox
and a value in the collapsed **Advanced** section of the run setup, for single runs and suites) records the room
temperature you measured; see the thermal analysis below.

The start of each phase is stored as a `soak_phase` event (`idle_baseline`, `load`, `cooldown`) with its time since run start
and the planned length. It is not an error and counts as nothing. The thermal analysis (below) uses these markers to split a run's
telemetry into baseline, load and cooldown.

- The baseline runs once before the first repeat and the cooldown once after the last, not around each repeat.
- Abort limits watch the baseline and the load only. Nothing can abort the run during the cooldown.
- The cooldown is skipped when the load stops early (cancel, abort, failure, or a first error under stop-on-error). A cancel
  during the baseline ends the run as `cancelled` with no load.
- Cancelling during the cooldown only ends the cooldown: the status stays that of the load.
- A hardware error detected during the cooldown still counts (`completed_with_errors`) and, under stop-on-error, ends the
  cooldown early. It never turns the run into `aborted`.
- A hardware error during the idle baseline counts and, under stop-on-error, ends the run before the load
  (`completed_with_errors`, no repeats).
- The reported wall time includes both phases. The per-repeat throughput, clocks and the core map use only the iterations,
  so idle-phase telemetry does not change them. The suite report's peak temperature may still include a reading from the
  cooldown; it is not clipped yet.
- `soak` is not part of the configuration key for `compare`, `regress` and `track`, because it does not change throughput.
- The CLI `sensors summary (load phase)` covers the load only; the GUI charts show everything.

Without sensor channels the phases record nothing, and the CLI and GUI warn. The run report shows a `Soak` configuration
row (`idle baseline`, `cooldown`) when the phases were set.

## Thermal analysis

For a run of a `cpu.*` or `gpu.*` workload, and for every `sys.*` run (the CPU package, plus the GPU when it has a GPU
role), Stressbench analyses the temperature of the stressed part: the CPU package (`amd.tctl`, else `intel.package_temp`, else
`synthetic.package_temp`, with the matching `*.package_power` channel when present) and the stressed GPU (the telemetry
device it was matched to: `<prefix>temp` and `<prefix>power`, never `<prefix>power_limit`). `mem.*` and `storage.*` runs
have no thermal analysis. A run without the temperature channel, or with fewer than 3 temperature samples during the load,
shows nothing.

The result is computed when the run finishes and stored with the other derived results; older runs are analysed when you
view them.

**Windows.** The load is the time from the first repeat to the end of the run (to the start of the cooldown on a soak run).
With `--idle-before` the idle baseline phase gives the baseline; without it the baseline is the median of the first 3 load
samples, labelled "load start (probably warm)" because the part was likely already warm. The cooldown phase is the soak
cooldown. A soak run stopped during the idle baseline has no load and no analysis.

**Metrics.**

- **Baseline:** median temperature (and power) over the idle phase, or the load-start fallback.
- **Steady:** the median temperature and power over the steady window, the last 20% of the load but at least 120 s (or the
  whole load when it is shorter than 120 s).
- **Rise:** steady temperature minus baseline. **Peak:** the highest temperature in the load window.
- **Steadiness:** the least-squares slope of temperature over the steady window. At most 0.3 °C/min counts as steady. A
  slope above that on a load of at least 120 s adds a warning ("still changing, run longer"); shorter runs are expected to
  still be heating and only say "NOT steady".
- **Time to steady:** seconds from the load start until the 10 s trailing median of the temperature stays within 1 °C of the
  steady temperature to the end of the load. Only given for a steady run.
- **Thermal resistance (°C/W):** rise divided by the power rise (steady power minus idle power). Needs the idle baseline and a
  power rise of at least 5 W.
- **Over ambient:** steady temperature minus the room temperature you entered with `--ambient` or the GUI **Room
  temperature** field. Shown only when entered. A warning is added when the idle baseline is more than 1 °C below the entered
  room temperature, which usually means a wrong entry. °C/W stays relative to the idle baseline and does not use it.
- **Cooldown:** the temperature at the end of the cooldown and, with the idle baseline, the time until it was back within
  2 °C of the idle temperature; otherwise the summary shows the temperature the cooldown ended at.

It appears in the run report (a `Thermal` section), the GUI History detail and the CLI summary of a stored run (`--no-store`
runs print nothing, there is nothing to read).

Caveats: temperatures and power are the sensors' readings, not wall power; AMD Tctl may include a vendor offset; °C/W needs an idle baseline (`--idle-before`) and a power rise of at least 5 W; over ambient uses the room temperature you entered, not a sensor reading. The maximum
temperature shown elsewhere (suite reports, `max_temperature`) is unchanged: it covers the whole run, including the idle and
cooldown phases.

### Comparing thermal results

`compare`, `report compare` and the Compare page of the History tab show one thermal row per compared run and
subject (baseline and steady temperature, rise, over ambient (when a room temperature was entered), time to steady,
°C/W, cooldown) under the comparison table. Only runs recorded with a soak (an idle baseline or a cooldown) get a
row. `vs baseline` is the change of °C/W against the mean °C/W of the baseline group's
steady runs for the same subject; only runs with an idle baseline have a °C/W, and a run that did not reach steady state
is marked `(not steady)`, gets no `vs baseline` and is left out of the baseline mean. Compare runs that started from the
same idle state, fan profile and room temperature. The GUI table shows the steady temperature, rise, °C/W and
vs baseline; the other values are in the hover of the steady cell.

Every `thermal-soak` run carries the label `thermal-soak` and the suite stores two workloads, so give each setup its own
label and pick the workload:

```
stressbench suite run thermal-soak --label paste-a
stressbench suite run thermal-soak --label paste-b
stressbench compare --workload cpu.heat --label paste-a --label paste-b
```

In the GUI set the suite Label on the Stress page, then compare those labels on the Compare page of the History tab. The
Compare page shows an unlabelled run as `#<run number>`; its baseline box lists every group by name.

## Frame-time analysis

Runs of `gpu.raster` and `gpu.ray` (either `api`), and `sys.*` runs whose GPU role is one of them, record the GPU
time of every frame inside each batch (per-frame GPU timestamps). The analysis is the offscreen GPU render time of those
frames: it is not display pacing or presentation, so it says nothing about vsync, swap chain or compositor behaviour.

Stressbench combines the frames of all batches of a run and reports:

- median, p95 and p99 frame time (nearest rank; the frames are kept in log buckets, so percentiles are accurate to about
  ±4.5%),
- the average frame rate (`avg`) and the 1% low: the frame rate of the mean of the slowest 1% of frames,
- stutter frames: frames slower than 2× the median, counted to bucket precision,
- the first frame of each batch is left out of all of this: it follows the gap between two batch submissions and
  differs from the rest (slower in most scenes, faster on Vulkan ray query). Its median is shown with the result, and
  the report adds an "including first frames" row.

When the fastest 1% of frames is under half the median, the per-frame timestamps of that backend are skewed (Vulkan ray
query at very small frame times shows this) and the analysis says `not resolvable` instead of printing percentiles; the
throughput of the batch stays valid. A run with no per-frame data (batches longer than 4096 frames, a device without
timestamp support, or a run recorded before frame timing existed) shows `not available`.

These are GPU-only frame times, unlike the wall-clock [derived FPS](#derived-fps-gpu-raster-and-gpu-ray) shown next
to the throughput.

The line appears in the CLI summary of a stored run, as a "Frame times" section of `report run` and in the GUI History
detail. It is computed when the run ends and stored with the other derived results; older runs are analysed when you
view them.

## PCIe link health

For a run of a `gpu.*` or NVMe `storage.*` workload, or a `sys.*` run with a GPU role, Stressbench judges the PCIe link of the stressed device. Nothing is stored for it: the verdict is recomputed whenever you view the run, so older runs show it too wherever the data was recorded. It appears in the `run` summary, the run report and the GUI History detail.

- **GPU.** The link seen under load (the highest generation and width the NVML telemetry reported during the run) is compared with the slot's best link (NVML, the lower of the GPU's and the host's capability). If the GPU supports more than the slot allows, a note says so.
- **Storage.** Each drive's link seen under load is compared with that drive's own maximum, and the run's verdict is the worst of the drive verdicts. Older runs that recorded only one link across all drives compare the worst link seen with the lowest maximum among the drives that report one. The slot's maximum is not known for NVMe, so a lower link may be a slot limit as well as a fault.
- **Idle links drop speed.** Links save power by running slow at idle, so only the maximum seen under load counts, never the first sample.
- **Below capability** is an informational warning. It never fails a run.
- **"Not recorded" is not "ok".** When no link sample or capability was recorded the line says so, and no verdict is given.

For `gpu.pcie` the report also shows each direction's mean GB/s as a percentage of the loaded link's theoretical rate. The theoretical rate uses approximate per-lane rates after line encoding, so real transfers reach about 80-90 % of it. The bidirectional figure is compared against one direction, because both copies share one queue and serialize.

`compare`, `regress` and `track` add an informational note when the runs they cover saw different PCIe links under load. The note lists each link with its runs, because a throughput difference may then come from the link (seating, BIOS setting, riser) and not from degradation. Runs without a recorded link are ignored. The link is not part of a configuration: the note never splits a `track` series, marks configurations as mixed or fails a command.

## Per-core quality map

```
stressbench cores 12
```

For a stored `cpu.*` run pinned with `--pin cores` or `--pin core-cycle`, `stressbench cores <id>` prints one row per
topology core: iterations, busy time, ops/s, verify errors, workload errors, hardware errors (WHEA/MCA), mean active
and requested clock, clock stretch, VID and power. The run report ("Per-core quality" section, HTML and Markdown) shows
the same table. In the GUI, the History run detail has a "Per-core quality" section: a grid of cores grouped by L3,
coloured by verdict, with the row's values on hover. The map is computed from the stored run when asked for; unpinned runs and non-CPU workloads have none.
A pinned `sys.*` run with a CPU role has a map of the CPU role's workers only; cores used only by the memory and GPU
roles show no iterations.
It is meant for Curve Optimizer and per-core overclock tuning. Use `--pin core-cycle` with a dwell of several telemetry
intervals so each core covers enough intervals to be measured.

Verdicts, in order of precedence:

| Verdict | Meaning |
|---|---|
| errors | Any verify failure, workload error or counted hardware error is attributed to the core. |
| suspect | The run was interrupted while this core was loaded (see below). |
| not tested | No iteration ran on the core. |
| stretched | Clock stretch is at or above 1.0 % (a heuristic threshold). |
| clean | Tested with none of the above. |

A telemetry interval counts for a core only when that core's first logical processor ran iterations for at least 90 % of
it, so intervals that straddle a core switch are left out. A channel mean is shown after at least 3 such intervals.
Stretch is `(1 - active / requested) * 100`, using the ratio of means over the covered intervals that carry both values:
how far the active clock sits below the clock the hardware P-state requested. It is measured on AMD Zen-family CPUs
(families 17h/19h/1Ah) with PawnIO telemetry and shows `n/a` elsewhere (never 0); Intel has no requested clock, so it
stays `n/a` there. A negative value means the active clock was above the requested one.

Hardware errors are attributed to a core only when they are processor-core errors with a known logical processor.
Memory, uncore and unlocated errors are listed on an "unattributed" line. A fault reported by more than one source
(WHEA-Logger, Kernel-WHEA, MCA) counts once per source, the same as the run's hardware error total. Verify errors
carry the logical processor of the worker that found them, including SMT siblings.

When a `core_cycle` run is interrupted (crash, power loss, killed process), the core that was loaded last is marked
suspect. The engine re-pins to the next core before the first iteration on it is stored, and on a hard crash the last
250 ms or so of iterations may be lost, so when the last stored core had (nearly) completed its dwell the run may
already have been on the next core in the cycle: both are then marked ("suspect core A or B"). Every repeat restarts
the cycle at its first core, so a run interrupted before any iteration was stored, or right after a new repeat started
but before any of its iterations were stored, marks the first core of the cycle instead. The recorder flushes when a
repeat starts, but a crash within the ~250 ms flush window can still lose the last iterations. Other pinned runs have no
single last-loaded core and mark none.

New telemetry channels: `amd.core<N>_req_clock` (requested clock, MHz) on all Zen families, and `amd.core<N>_vid`
(voltage ID in volts, decoded from the 8-bit VID field) on most Zen to Zen3 models (SVI2) and on Zen5 (SVI3). The VID
encoding of Van Gogh, Mendocino, Zen3+ (Rembrandt) and Zen4 is unverified, so there is no `vid` channel there. Zen to
Zen4 decoding is tested against fixtures only (no hardware). `amd.ccd<N>_temp` reports each CCD's die temperature
(Tccd) where the CPU exposes it (Zen5 desktop: verified on hardware; other Zen families follow the Linux k10temp
register map and are tested against fixtures only). Like every temperature channel it counts toward the temperature
abort limit and the run's max temperature. On Zen5 desktop (Granite Ridge, SMU PM table 0x00620205) `amd.tdc_current`
and `amd.edc_current` (A) report the SMU's TDC and EDC current, with `amd.tdc_current_limit`, `amd.edc_current_limit`
and `amd.ppt_power_limit` reporting the limits the firmware is enforcing (PBO or motherboard limits show up here as
set). They are read through the PawnIO RyzenSMU module, which only sends query messages, at most four times a second;
other CPUs and table versions get no SMU channels.

Intel CPUs (Sandy Bridge or later) expose `intel.core<N>_eff_clock`, `intel.core<N>_active_clock`,
`intel.core<N>_ratio_clock` (the current PERF_STATUS ratio, not a requested clock), `intel.core<N>_vid`,
`intel.core<N>_temp`, `intel.package_temp`, `intel.package_power`, `intel.pp0_power` and `intel.sample_ms`. Each appears
only if the CPU exposes it. This is tested against fixtures only and is not yet verified on Intel hardware.

## Longitudinal tracking

For a benchmark (`bench.*`) a series shows the headline scores of its latest run instead of a score, and a trend and
a verdict for each headline score instead of the ops/s, clock and ops/MHz lines: the summed throughput of a benchmark
adds different units. A headline falls when its score drops by at least `--drop-pct` over the span and the drop is
significant (verdict `score falling`); it reads "not supported" when no run of the series could run it. Compare the
headlines of different configurations with `compare` or `regress`.

`stressbench track` follows a baseline across days. Record a baseline run regularly with `--label baseline` (or pass
another label to `track --label`); only finished runs with that label are used.

The runs are split into series by workload, configuration (as for `compare`) and hardware identity: CPU model, BIOS
vendor, version and date, board, and the DIMM part numbers with their speed (or the total memory if the BIOS lists no
DIMMs; serial numbers are never used). A BIOS, DIMM or configuration change therefore starts a new series: it is a new
baseline, not drift. Each series is ordered by start time. A series needs at least 3 runs spanning at least 1 day
(`--min-span-days`); otherwise it only reports "insufficient data" or the short span.

Per series the report shows the total change over the span, from a least-squares fit over the days, for ops/s, the
reference clock, ops/MHz and the clock stretch (on AMD Zen-family CPU workloads with `amd.core<N>_req_clock` telemetry;
the change is in percentage points). The verdicts are:

- throughput falling at the same clock (the headline DEGRADATION), falling with a lower clock, or falling with an
  unknown clock (also used when only some runs have a clock);
- efficiency drop (ops/MHz falling), clock stretch rising, improved, stable, or a possible drift that is not significant
  yet;
- `COOLING DEGRADING: °C/W rising` or `cooling improved: °C/W falling` (see "Thermal resistance" below).

**Thermal resistance.** For runs with a soak idle baseline and a steady load, each thermal subject ("CPU package",
"GPU <name>") gets a °C/W series: the steady temperature rise over the idle baseline per added watt, so the room
temperature mostly cancels. The verdict is `COOLING DEGRADING` when °C/W rose by at least `--cooling-pct` (default 10 %)
over the span and the rise is significant; this catches dried-out paste, dust and a failing pump over weeks. Runs
without an idle baseline or without a steady state are not part of the series; they are counted as excluded ("N run(s)
without a steady idle-baseline fit"). The built-in Thermal suite (`thermal-soak`, label `thermal-soak`) produces such runs:
`stressbench track --label thermal-soak`, or the GUI Track view with the label `thermal-soak`. Values are comparable only
when each run starts from a cooled system with the same idle-before length and the same fan profile. The suite's CPU
step does this; a GPU step right after a CPU cooldown starts warmer.

The "baseline overdue" reminder appears for the newest series of each workload when its last run is older than
`--max-age-days`. Older series (orphaned by a hardware or configuration change) never remind. The reminder is advisory
only: there is no scheduler.

A `sys.*` run also gets one series per role (cpu, mem, gpu) in the role's own unit, bucketed exactly like its whole-run
series. The cpu and gpu roles carry clock and ops/MHz; the mem role shows throughput only ("clock not applicable"). Role
series have no clock stretch or °C/W and never trigger the reminder. The GUI Track tab shows them as extra series headed
`sys.power [cpu: cpu.heat, ops/s]`. The whole-run `sys.*` ops/s sums roles in mixed units.

In the GUI: the Track tab shows the same series as `stressbench track` (label and workload are editable; failed runs,
the 30-run window and the thresholds are the defaults). Each series has a chart of ops/s, clock and ops/MHz as a percentage of its first run; a benchmark series has no chart
but a table with one trend row per headline score (runs, change, trend), a falling headline in its header and a verdict
line for each other headline. "Remind
after" (default 7 days, 0 = off) is saved in `gui-settings.json`. At startup, after each run, after a bundle import and
when switching tabs, the nav bar shows "Re-run baseline: …" when a workload's newest series with the label `baseline`
is older than that (benchmark series included, named "<name> benchmark", e.g. "Re-run baseline: Memory benchmark"). Clicking it opens Track; ✕ hides it until restart. It never schedules or starts runs.

Limitations: storage runs are split by their `dir` parameter, so swapping the drive behind the same directory is not
detected.

## Reports

```
stressbench report run 12
stressbench report run 12 --format md --out run-12.md
stressbench report compare --label A --label B
stressbench report suite 3 --format md --out suite-3.md
```

`report run <id>` writes a report of one stored run: the run, the system, the configuration and parameters, and the
throughput; for `gpu.raster` / `gpu.ray` scene runs it also has a Frame times section. `report compare` writes the
comparison table and a clock-normalised regression section (leave that out with `--no-regress`); it takes the same
selection flags as `compare` and the regression thresholds of `regress`. When a compared run
has thermal results, the comparison report also contains a Thermal table.
`report suite <id>` writes one report for a stored suite: a header, a step table and the run section of each step
(`--summary-only` keeps only the header and the table).
A run report and the run section of a suite step also have a Failures by preceding idle section when the run had a
load schedule and failures after an idle.

- `--format html` (default) writes one self-contained HTML file. `--format md` writes Markdown.
- Without `--out`, the report goes to a new file in `%LOCALAPPDATA%\Stressbench\reports` and its path is printed.
  File names are `run-<id>-<time>`, `suite-<id>-<time>` and `compare-<workload>-<time>`. `--out -` writes to standard output.
- In the GUI, a run's detail page in History (click its run id or workload; "← Back" returns to the list) and the
  Compare page of the History tab have an **Export** menu (HTML, Markdown) that write into the same reports folder. An
  exported run report lists the run's `result.*` values (for example the plateau and cliff of `storage.sustained`, or
  the rates of `gpu.pcie`) per repeat in a Results section; suite reports do not.

Reports contain the system information of the run (CPU model, GPUs, firmware strings). Check a report before you share
it.

## Exporting data

```
stressbench export 1 2 3 --format csv --what repeats --out repeats.csv
```

`export` writes the selected runs as JSON (default) or CSV, to standard output or `--out`. `--what` chooses the rows:
`summary` (one per run, default), `repeats`, `iterations` (one per iteration) or `telemetry` (one per reading). The
last two can be large. Repeat rows also carry the repeat's reference clock (`ref_clock_mhz` mean, min, max and sample
count; the effective core clock for CPU workloads, the NVML graphics or memory clock for GPU workloads),
`no_clock_reason` when there is none, and `ops_per_mhz` (in JSON: a `clock` object with `mean_mhz`, `min_mhz`,
`max_mhz` and `samples`). Memory and storage rows report the effective clock of the worker cores, which is not a
throughput reference for those workloads. Composite (`sys.*`) rows have `no_clock_reason` = `mixed_workload`;
per-role clocks are not exported.

The `summary` CSV ends with `unfinished_parts`: for a benchmark that hit its time limit and ended Failed, the parts that
did not finish, separated by `; ` (a part cut mid-measurement reads `<name> (cut short)`); empty otherwise.

## Bundles

A bundle is a single `.sbrun` file that carries finished runs from one database to another, for example to share a
result or a problem report. It is a normal Stressbench database file plus a small metadata table, so it holds the
complete runs: summary, parameters, system information, iterations, telemetry readings and events.

```
stressbench bundle export 12 13 --out my-runs.sbrun
stressbench bundle info my-runs.sbrun
stressbench bundle import my-runs.sbrun
```

- `bundle export` writes a new file. It refuses to overwrite an existing file. Without `--out` the file goes to a new
  name in `%LOCALAPPDATA%\Stressbench\bundles` and its path is printed. Only finished runs can be exported.
- `bundle info` shows the bundle version, creation time, application version, whether it is redacted and the runs it
  holds. `--json` prints JSON.
- `bundle import` copies the bundle's runs into the database in one transaction. Runs get new local ids. A run whose
  UUID is already in the database is skipped, so importing the same bundle twice does nothing the second time. Runs
  without a final status in the bundle are skipped. The bundle is checked first and imported from a temporary copy, so
  the file itself is never written.

### What redaction removes and what it keeps

A bundle is redacted by default. Redaction strips:

- the value of every `dir` parameter (the storage test directory) in the run options and resolved parameters, replaced
  by `<redacted>`, and also in the device information;
- the PawnIO library path in the system information, replaced by `<redacted>`;
- the user-profile part of Windows paths in the stored text (run options, parameters, channel list, summary, system
  information, affinity, devices, crash report, events and per-iteration extra data). Your profile folder, and any
  path that starts with a drive letter and a `Users` folder, become `%USERPROFILE%`.

Redaction keeps everything else. In particular the bundle still contains the label, the workload parameters, the CPU
model, topology and firmware strings, memory module part numbers, GPU names and PCI and LUID identifiers, the
operating system version, the telemetry readings and the timings. Free text typed into a label or a parameter is kept
as typed. A redacted bundle is therefore not anonymous. Read `bundle info --json` and the contents before you publish
one.

Two other changes apply to every bundle, redacted or not: the process id and creation time of the process that ran
the job are dropped, and a crash report is marked as already post-mortem checked, so the receiving machine never
searches its own event log for a foreign run.

`bundle export --no-redact` keeps paths and other redacted fields as stored. The GUI always redacts; use the CLI for
an unredacted bundle.

One effect of redaction: compare keeps the full resolved parameters, so a redacted storage run (`dir` is
`<redacted>`) is a different configuration from a local storage run with a real `dir`. Compare imported storage runs
among themselves, pass `--allow-mixed`, or export with `--no-redact`.

### Viewing a bundle

Every command takes `--db <path>`, and a bundle is a database, so you can browse one without importing it:

```
stressbench --db my-runs.sbrun history
stressbench --db my-runs.sbrun show 1
stressbench --db my-runs.sbrun compare --label A --label B
```

Run ids are the ids inside the bundle (`bundle info` lists them). Two warnings:

- Opening a bundle this way modifies the file. The first open switches the database to WAL journal mode, which is
  stored in the file, so the file changes (its hash changes) even though no run is touched. Work on a copy if the
  original must stay byte-identical, for example when you have published its checksum.
- Do not run commands that write against a bundle: a `run` without `--no-store` would store a new run in the bundle
  file, and `bundle import` would import into it. Use `--no-store` and keep bundles read-only in practice.

`bundle info` and `bundle import` read a bundle without changing it.

### In the GUI

- **Save bundle**: in the History view, the Export menu of a run's detail page has "Save bundle", and the run list has
  "Save bundle (n)" for the runs you ticked. The file goes to the bundles folder, redacted.
- **Import**: drop one or more `.sbrun` files on the window, paste a path into the "Import bundle" section of the
  History view ("Open bundles folder" opens the folder). Dropping from Explorer works only when Explorer
  also runs as administrator, because the GUI runs elevated.
