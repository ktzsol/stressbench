# Plugins

Plugins add workloads to Stressbench. A plugin is a Windows DLL that exports one C function. Plugin workloads appear
next to the built-in ones in `stressbench list` and in the GUI, run through the same engine, and store results like any
other run.

**Security: a plugin runs inside the Stressbench process with administrator rights.** It can do anything the
administrator account can do. Load only DLLs you built yourself or fully trust.

## What a plugin is

- A DLL that exports `stressbench_plugin_entry_v1`. The host calls it with a small host-information struct and gets
  back a table that names the plugin and describes its workloads (ABI version 1).
- Each workload provides a descriptor (a JSON object), and a set of C functions: `create`, `destroy`, `prepare`,
  `run_iteration` and `verify` are required, `teardown` and `describe` are optional.
- The host loads the DLL by absolute path and never unloads it. It validates the table (versions, struct sizes, 1 to
  256 workloads, required functions, descriptors) and rejects the plugin with an error if anything is wrong.
- The ABI is plain C, so a plugin can be written in any language that can build a DLL with C linkage.

The normative description of the ABI is the documentation at the top of
[`crates/plugin-abi/src/lib.rs`](../crates/plugin-abi/src/lib.rs). The same contract is available as a C header,
[`crates/plugin-abi/include/stressbench_plugin.h`](../crates/plugin-abi/include/stressbench_plugin.h). A test keeps the
header in sync with the Rust definitions. The ABI version, a hash of the struct layouts and the workload contract
version are checked at load time, so a plugin built against a different version of the ABI is refused with an error
that says which check failed.

## Loading policy

There are two ways to load a plugin.

**Explicit: `--plugin <absolute path to dll>`.** Accepted by `stressbench list`, `describe` and `run`, and by
`stressbench-gui`. The flag can be repeated. The path must be absolute.

- If the DLL cannot be loaded or is not a valid plugin, or one of its workloads collides with an existing id, the
  command stops with an error such as `error: plugin <path>: <reason>` and exit code 1. `stressbench-gui` instead
  starts without the plugins named with `--plugin` (built-in workloads plus the automatic `plugins` folder scan) and
  shows a notice saying why.
- If the file is writable by non-administrators, Stressbench still loads it and prints `plugins: warning: <path> is
  writable by non-administrators`.

**Automatic: the `plugins` folder next to the executable.** At start-up Stressbench scans `<folder of the exe>\plugins`
for `*.dll` files, in name order, and loads them. This is a safety-sensitive path, so the scan is conservative:

- If the `plugins` folder, or the folder that contains it, is writable by non-administrators, no plugin is loaded from
  it. One notice says why and how many plugins were skipped.
- A single DLL that is writable by non-administrators is skipped with a notice.
- A DLL that fails to load is skipped with a notice. A workload whose id is already taken is not registered, with a
  notice. The other plugins and workloads still load.

Under Program Files the folder is normally protected as required. If the folder fails the check, for example in a
portable copy extracted to a folder that normal users can write to, use `--plugin` instead.

Notices are printed on stderr by the CLI with a `plugins:` prefix. The GUI shows the first one in its navigation bar
with the count of others, and all of them in a tooltip.

Plugin workloads are marked so you can tell them apart:

- `stressbench list` appends `[plugin <plugin name> <version>, <file>]` to the line.
- `stressbench describe <id>` adds a `plugin` object (name, version, file, path).
- The GUI adds ` (plugin)` to the name in the workload picker.

## Workload ids

A plugin workload id has the form `<class>.<vendor>.<name>`, optionally with more segments. Rules, enforced when the
plugin loads:

- At least three dot-separated segments. Each segment is non-empty and uses only `a-z`, `0-9`, `_` and `-`.
- The first segment is the class and must match the descriptor's class: `cpu`, `mem` (memory), `gpu` or `storage`.
- The vendor segment `stressbench` is reserved for built-in workloads.
- An id equal to a built-in workload is rejected, and so is a duplicate id inside one plugin.

Example: `cpu.sample.xorshift` (from the sample plugin).

## The contract in short

The wording in `lib.rs` is authoritative. In summary (letters match the list there):

- **Threads and reentrancy.** The entry function may be called more than once, from any thread, and must return an
  equivalent table each time (a). `create` and descriptor reads can run on many threads at once. One instance is used
  by one thread at a time, but not always the thread that created it (c).
- **Lifetimes.** Every pointer reachable from the table (strings, the workload array, `factory_data`, function
  pointers) stays valid for the life of the process (b). Strings a plugin writes through an out-parameter stay valid
  until the next call on that instance or `destroy`, and the host copies them at once (e). The worker context and its
  cancel callback are valid only during the call (f).
- **No unwinding.** A plugin must never panic or throw across the boundary: catch everything inside every exported
  function (d). In Rust, wrap each export in `catch_unwind`.
- **Strings.** UTF-8, not NUL-terminated, pointer and length. The pointer may be null only when the length is 0 (j).
- **Iterations.** `run_iteration` should take roughly 20 to 100 ms, and must return a full iteration or an error,
  never a partial iteration. It may poll `is_cancelled`, but cancellation is enforced only between iterations (g). The
  result carries the operation count, a byte count and optional extra metrics as a JSON array of `name`, `unit` and
  `value` objects.
- **Verify.** `verify` is called with a level, quick or full. It returns pass or fail, an error count and a detail
  string. It reports the faults since the previous verify and then resets (h).
- **Lifecycle.** `teardown` can follow a failed `prepare`. `destroy` can be called without `prepare` or `teardown`
  having run. Instances of workers that were abandoned because they got stuck are never torn down or destroyed (i, l).
  `describe` is called only after a successful `prepare`. `create` returning null is reported as a resource error (l).
- **Descriptor.** `descriptor_json` is a JSON object with the workload descriptor fields (`id`, `version`, `class`,
  `name`, `description`, `stresses` (optional list of short strings; empty if omitted), `params_schema`,
  `default_params`, `ops_unit`, `requirements`) and without `contract_version`: the host adds it (k). Run
  `stressbench describe` on a built-in workload to see the shape.
- **Describe output.** The JSON a plugin returns from `describe` is stored with the run. The key `plugin` is reserved,
  because the host overwrites it. For class `gpu` it should contain `"kind": "gpu"`, a non-empty `name` and either
  `pci_bus_id` (`DDDD:BB:DD.F` in hex) or `api` (`vulkan` or `d3d12`) with `vulkan_index` or `d3d12_index`. Without
  these, runs of the plugin compare as an unresolved GPU (see [results.md](results.md)) (m).
- **Errors.** A function that fails returns an error status and fills the error out-parameter with a kind and a
  message. The kinds are config (bad configuration), resource (unavailable resource), hardware fault (suspected
  hardware fault), unsupported (not supported on this machine) and internal (a bug). An unknown kind value is treated
  as internal.

## The reference plugin

[`crates/plugin-sample`](../crates/plugin-sample) is a complete, working plugin written in Rust. Start from it.

- `src/lib.rs` holds the workload logic in safe Rust: a CPU workload, `cpu.sample.xorshift`, that fills a buffer with an
  xorshift64 sequence and verifies it by recomputing it.
- `src/export.rs` holds all the `unsafe` ABI glue: the entry function, the table and one shim per exported function,
  each wrapped in `catch_unwind` and documented with a `SAFETY` comment.
- Its parameters are `words` (buffer size, 1024 to 16777216, default 65536), `inject_errors` (adds fake verification
  faults, for testing) and `fail_prepare` (makes `prepare` fail, for testing).
- The crate is a `cdylib`, so it builds to a DLL.

## Build and try it

```
cargo build -p plugin-sample --release
```

The DLL is `target\release\plugin_sample.dll`. Pass its absolute path to `--plugin`:

```
stressbench list --plugin <absolute path>\plugin_sample.dll
stressbench describe cpu.sample.xorshift --plugin <absolute path>\plugin_sample.dll
stressbench run cpu.sample.xorshift --plugin <absolute path>\plugin_sample.dll --duration 5s --no-store
```

`list` shows the built-in workloads and, at the end, the plugin workload with its `[plugin ...]` suffix. `describe`
prints the descriptor with the `plugin` object. The run is a normal run. If the DLL sits in a folder that normal users
can write to, such as your build output, expect the `plugins: warning: ... is writable by non-administrators` line on
stderr; that is the policy above working as intended.

To load a plugin automatically, install it under `<folder of the exe>\plugins` in a folder that only administrators can
write to (for example the Program Files installation).

## Writing your own

1. Define a descriptor with a valid id (see "Workload ids"), a JSON Schema in `params_schema`, matching
   `default_params`, and an `ops_unit`.
2. Implement the five required functions, plus `teardown` and `describe` if you need them. Keep each iteration to about
   20 to 100 ms and make every iteration complete.
3. Make `verify` check real results. A plugin that reports pass without checking is not a stress test.
4. Never let a panic or exception cross the boundary.
5. Build a DLL that exports `stressbench_plugin_entry_v1`, and test it with `list`, `describe` and a short
   `run --no-store` before you store results.

Plugins in Rust can depend on the `plugin-abi` crate for the types and constants. Plugins in other languages can use
the C header. In both cases the layout hash must match the host's, so build against the same version of the ABI as the
Stressbench build you use.
