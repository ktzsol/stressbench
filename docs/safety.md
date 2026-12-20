# Safety

Stress tests run hardware at full load. This page describes what Stressbench does to protect the machine, what it
cannot do, and how runs end. It makes no recommendation for specific temperature or power values: the right limits
depend on your cooler, power supply and parts.

## What Stressbench does and does not do

- It never changes hardware settings: no clocks, voltages, power limits or fan control. It only loads the hardware and
  reads sensors.
- Every workload verifies its own results. A wrong result is reported as a verification failure, not a slower score.
  See [workloads.md](workloads.md).
- Abort limits are off by default. Without them nothing stops a run except its duration, an error (see
  `--stop-on-error` below) or you.
- Storage workloads write to your drives, and some are large. See "Storage workloads" below.
- It is not a substitute for vendor diagnostics, and it cannot protect hardware that is already failing.

## Abort limits

An abort limit stops a run automatically when a reading reaches a ceiling. All limits are optional and independent;
the first one reached stops the run.

| Flag | Unit | What it watches |
|---|---|---|
| `--abort-temp` | degrees C | Every temperature channel. |
| `--abort-power` | watts | Every measured power channel, CPU and GPU alike. Configured limits (such as an NVIDIA power limit) are not measurements and are excluded. |
| `--abort-channel ID=MAX` | the channel's unit | One named telemetry channel (repeatable), for example to guard a single GPU. |
| `--abort-hw-errors` | count | Counted hardware errors (see "Hardware error detection"). |
| `--abort-stall` | duration, at least `1s` | Watchdog: one iteration of one worker running longer than this. |
| `--abort-sustain` | samples, default `1` | Consecutive telemetry samples at or over a temperature, power or channel limit needed to abort. |

Examples (the numbers are placeholders, not recommendations):

```
stressbench run cpu.heat --abort-temp <C>
stressbench run gpu.compute --abort-power <W> --abort-sustain 3
stressbench run cpu.heat --abort-channel <ID>=<MAX>
```

Channel ids come from telemetry. The "sensors summary" at the end of a run lists them (per-core channels are
grouped into one line), and `stressbench sensors` prints every channel id with its reading (it samples the sensors a
few times).

Details:

- Temperature, power and channel limits are checked once per telemetry sample (`--telemetry-interval`, default
  `500ms`). `--abort-sustain N` requires N samples in a row at or over the limit, so a brief spike does not stop the
  run. A sample below the limit resets the count.
- `--abort-stall` covers one `run_iteration` call only. Choose a value above your longest iteration. After a stall
  abort a stuck worker may not stop. The run waits about 10 seconds for it, then abandons it and prints a warning.
  Restart Stressbench before the next run in that case.
- `--abort-hw-errors N` replaces "stop at the first hardware error": the run continues until N counted errors have
  been seen. Verification and workload errors still follow `--stop-on-error`.
- Every limit must be a finite number above zero, `--abort-hw-errors` at least 1 and `--abort-sustain` at least 1.

### Limits need their data source

A limit is only accepted when something can supply the data. If not, the run does not start: the command prints an
error and exits with code 1. For example:

- `--abort-temp` needs a temperature channel, and `--abort-power` a measured power channel. Both need telemetry, so
  they fail with `--telemetry none` or when no sensor provider opened.
- `--abort-channel` needs a channel with that id from the active telemetry.
- `--abort-hw-errors` needs an active hardware error source (not `--hw-errors none`).

### Fail-closed behaviour

While a temperature, power or channel limit is guarding the run, losing the sensor also stops the run. If a guarded
channel gives no reading for 5 samples in a row, or the telemetry provider stops, the run aborts with a "telemetry
lost" reason. A limit that can no longer be checked is treated as a reason to stop, not as a pass.

### What you see when a limit trips

- The CLI prints an `ABORT:` line on stderr as soon as it trips, for example `ABORT: <channel> reached <value> (limit
  <limit>)`.
- The summary prints `status: Aborted` and an `aborted:` line with the same detail.
- `stressbench run` exits with code 4. See the exit-code table in [cli.md](cli.md).
- A stored run has the status `aborted`. The reason (kind, channel, limit, observed value, detail) is part of
  the stored summary; `stressbench show <id>` prints it.

### In the GUI

The setup form has a collapsed "Abort limits" section under Advanced (its title shows how many are on). It has rows
for temperature and power. The other limits (hardware error count, iteration stall, sustain samples and
`--abort-channel`) are CLI only, and the GUI always uses the automatic sensor and hardware error sources. The settings
are kept in `gui-settings.json`.

### Benchmarks

`stressbench bench` takes no abort limits and no `--stop-on-error`: a benchmark has fixed settings, and the run goes
to the end and counts the errors. The GUI Bench page takes no abort limits either, but it has a **Stop on error**
checkbox, on by default. With it on, the benchmark ends at the first error (a failed result check, a workload error or
a counted hardware error) and is saved as Failed, with a failure that names the error ("Stopped on error: ..."). With
it off, the benchmark runs to the end like the CLI one. A benchmark loads the hardware at
full load for several minutes (about 3 to 4.5 minutes, depending on the benchmark; see [benchmarks.md](benchmarks.md)),
and nothing stops it on a temperature or power reading. Watch the temperatures yourself, or first run a stress test
with abort limits on the same machine.

`bench storage` writes test files to the folder you choose (`--dir`, or the drive you pick on the Bench page; the temp
folder by default), like the storage workloads. It removes them afterwards, and a crash can leave one behind. See
"Storage workloads" below for the free space and endurance notes.

## Hardware error detection

During a run Stressbench watches for hardware errors from two sources. `--hw-errors` chooses them: `auto` (both, each
if available), `whea`, `mca` or `none`.

- **WHEA**: events from the Windows Hardware Error Architecture (`Microsoft-Windows-WHEA-Logger` in the System log),
  delivered while the run is active. Needs no PawnIO. WHEA also watches event 42 of
  `Microsoft-Windows-Kernel-WHEA/Operational`, which carries WHEA's own event log entries. Only error-condition entries
  count: memory page/row offlining, the bad-page limit being reached, cleared poison, recovery attempts, SRAR (an
  error that requires action), corrected-error storms (CMCI switched to polling), dropped corrected errors and
  uncorrected MCA bank hits. Boot and configuration entries are informational,
  and PCIe entries are reported but never fail a run. If that channel is unavailable the run continues with
  WHEA-Logger only.
- **MCA**: on AMD Zen CPUs, the machine-check banks are polled read-only through PawnIO. Without PawnIO it is
  unavailable and the run continues with WHEA only; the CLI prints `hw-errors: whea on, mca off` (the PawnIO
  install hint is printed once per command, after the first PawnIO failure).

At the start the CLI prints which sources are active. At the end the summary lists the number of hardware errors, how
many were memory errors, and the sources.

An error counts toward the run when it is new (not present before the run started), not informational, and not a
PCIe or PCI bus event. Pre-existing and bus events are still printed (for example `HW (pre-existing)`) but do not
change the run's status. A run with counted hardware errors ends as "completed with errors" (exit code 2).

### Under a hypervisor

On a machine with a hypervisor (Hyper-V, or Windows virtualization-based security), the MCA banks are virtualized and
their reads are likely all zero. Stressbench detects this: the start line reports MCA as `virtualized: hypervisor
present, likely blind`, and `stressbench hw-errors --banks` prints a note. WHEA is the reliable source there. In that
state, WHEA processor events 18 and 19 are not reclassified as memory errors.

### `--stop-on-error`

`--stop-on-error` takes `true` or `false` and means "stop on the first error". The default is `true` in stress mode
and `false` in bench mode. The first error is a verification failure, a workload error, or a counted hardware error.
With `--abort-hw-errors N` set, hardware errors stop the run at N instead of at the first one.

A run stopped this way is not "aborted". It ends with the status of the error (for example completed with errors,
exit code 2, or failed, exit code 3).

## Stopping a run

- **CLI**: press Ctrl+C once. The CLI prints `cancelling... (press Ctrl+C again to exit immediately)` and asks the run
  to stop. The run ends as Cancelled (exit code 130) and, unless `--no-store` was given, is stored with the status
  `cancelled`.
- A second Ctrl+C exits the process at once with code 130, without waiting for workers. A stored run that had not been
  finished is then marked as interrupted the next time a database is opened (see below).
- **GUI**: the Stop button does the same as the first Ctrl+C.

## Interrupted runs and crash post-mortem

A stored run is written while it runs. If the process ends before the run finishes, the run is left unfinished. The
next time a database is opened by the CLI (`history`, `show`, `compare`, `regress`, `export`, `report`,
`bundle export`, `bundle import`, or `run` without `--no-store`) or by the GUI at start-up, Stressbench marks
unfinished runs whose owning process is gone as `interrupted`. The CLI prints a note on stderr for each one:

```
note: run <id> (<workload>, started <time>) was interrupted: <reason>
```

The reason is one of:

- a panic, with its message;
- a storage error, with its message;
- "run recorder closed" or "dropped before the run finished";
- "process ended without finishing the run" (killed, closed or exited);
- "did not finish; the system has restarted since" (reboot, power loss or hard crash);
- an unknown cause (written by a newer version).

`(last data <time>)` follows the reason when a heartbeat time is known: it is the last time the run wrote data.

After a restart, Stressbench also searches the System event log once for evidence of a crash and adds it to the
reason. It looks for events between the run's last data and shortly after boot:

- fatal WHEA events (Event ID 1 or 18),
- Kernel-Power Event ID 41 (the system rebooted without a clean shutdown),
- Event ID 6008 (the previous shutdown was unexpected).

The result is part of the note: for example the first fatal WHEA error and the Kernel-Power 41 event, or "no crash
events in the System log". If the event log cannot be searched, the reason says so (`event log: ...`). The search runs
for the 20 newest interrupted runs not yet checked, and each run is checked once.

`stressbench show <id>` prints the full report as the `crash` object of the run JSON (cause, detail, times, the event
lists and whether the post-mortem ran) and repeats the one-line reason on stderr. `stressbench history` lists the run
with the status `interrupted`. Interrupted runs have no summary: `compare` and `regress` skip them and a bundle cannot
include them.

A reboot with no crash events does not prove the hardware is fine, and a Kernel-Power 41 event can have causes other
than a hardware fault (a power cut, for example). The post-mortem reports what the log contains; it does not
diagnose.

### panic.log

If Stressbench itself panics (a bug), the panic message and a backtrace are appended to `panic.log` beside the
database (`%LOCALAPPDATA%\Stressbench\panic.log` with the default database). The file is renamed to `panic.log.old`
when it grows past 1 MiB. Attach it to a bug report.

## Storage workloads

Storage workloads create a test file in the directory set by the `dir` parameter (the temp directory by default) and
delete it when the workload closes. Write tests consume drive endurance, and the file needs free space:

- `file_mib` is per worker. The default is 1024 MiB for `storage.responsiveness` and `storage.throughput`, and
  65536 MiB (64 GiB) for `storage.sustained`.
- `storage.sustained` writes that file once per repeat and runs with one worker.
- After a crash or power loss the test file (`stressbench-<pid>-<worker>.tmp`) can remain in the directory. The next
  storage run in the same directory deletes such a leftover when no running process holds it open. Until then, for
  `storage.sustained`, the unwritten tail of a leftover file can hold stale disk contents when the process was
  elevated; delete it yourself if no storage run will follow in that directory. See
  [workloads.md](workloads.md).

Point `dir` at the drive you want to test and make sure it has enough free space for `file_mib`.

## Practical advice

- When you test an unknown cooler or a new overclock, start with a temperature limit (`--abort-temp`) and a short
  `--duration`, watch the first run, and only then lengthen it.
- Use `--abort-sustain` greater than 1 if a sensor shows isolated spikes, and know that a lost sensor stops the run.
- Close other GPU applications before GPU tests, and do not run two stress tests at once.
- For the exit codes and every flag, see [cli.md](cli.md).
