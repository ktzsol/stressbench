//! Parameters, the prepared test file and the verify machinery shared by the storage workloads.
use crate::health::HealthMon;
use crate::pattern::{check_block, fill_block};
use platform::{IoFile, IoKind, IoQueue, IoReq, IoStats, OpenOpts, StorageError};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;
use workload_api::{ErrorKind, Metric, VerifyLevel, VerifyOutcome, WlError, WorkerCtx};

pub(crate) const MIB: u64 = 1 << 20;
pub(crate) const MAX_FILE_MIB: u64 = 1_048_576;
pub(crate) const DEFAULT_FILE_MIB: u64 = 1024;
const MAX_BLOCKS: u64 = 64 << 20;
const MAX_BUFFER_BYTES: u64 = 1 << 30;
const SEED_SALT: u64 = 0x5354_0000_0000_0001;

pub(crate) fn xorshift64star(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545_F491_4F6C_DD1D)
}

pub(crate) fn param_u64(params: &Value, key: &str, default: u64, min: u64, max: u64) -> Result<u64, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => {
            let n = v
                .as_u64()
                .ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be a non-negative integer")))?;
            if n < min || n > max {
                return Err(WlError::new(ErrorKind::Config, format!("{key} must be in {min}..={max}")));
            }
            Ok(n)
        }
    }
}

pub(crate) fn param_str<'a>(
    params: &'a Value,
    key: &str,
    default: &'a str,
    allowed: &[&str],
) -> Result<&'a str, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => {
            let s = v.as_str().ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be a string")))?;
            if !allowed.is_empty() && !allowed.contains(&s) {
                return Err(WlError::new(ErrorKind::Config, format!("{key} must be one of {}", allowed.join(", "))));
            }
            Ok(s)
        }
    }
}

pub(crate) fn param_bool(params: &Value, key: &str, default: bool) -> Result<bool, WlError> {
    match params.get(key) {
        None => Ok(default),
        Some(v) => v.as_bool().ok_or_else(|| WlError::new(ErrorKind::Config, format!("{key} must be a boolean"))),
    }
}

pub(crate) fn worker_state(ctx: &WorkerCtx, salt: u64) -> u64 {
    let s = ctx.seed ^ salt ^ 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(u64::from(ctx.worker_index) + 1);
    if s == 0 { 0xD1B5_4A32_D192_ED03 } else { s }
}

/// Map a storage error to a workload error.
pub(crate) fn map_err(e: StorageError) -> WlError {
    let kind = match &e {
        StorageError::Io { .. } | StorageError::ShortTransfer { .. } => ErrorKind::HardwareFault,
        StorageError::Win32 { disk_full: true, .. } => ErrorKind::Config,
        StorageError::Win32 { .. } => ErrorKind::Resource,
        StorageError::Invalid(_) => ErrorKind::Internal,
    };
    WlError::new(kind, e.to_string())
}

/// JSON schema + defaults shared by both workloads.
pub(crate) struct SchemaSpec {
    pub kernels: &'static [&'static str],
    pub qd_default: u64,
    pub block_default: u64,
    pub block_max: u64,
    pub file_mib_default: u64,
}

/// Builds the params schema and defaults; `order` is the workload's `x-order` (every key of its properties once).
pub(crate) fn schema(s: &SchemaSpec, extra: Value, order: &[&str]) -> (Value, Value) {
    let mut props = json!({
        "dir": {
            "type": "string", "default": "", "x-widget": "volume",
            "description": "Folder for the test file; empty = temp folder"
        },
        "file_mib": {
            "type": "integer", "minimum": 8, "maximum": MAX_FILE_MIB, "default": s.file_mib_default,
            "description": "Test file size per worker in MiB"
        },
        "block_kib": { "type": "integer", "minimum": 4, "maximum": s.block_max, "default": s.block_default },
        "qd": { "type": "integer", "minimum": 1, "maximum": 256, "default": s.qd_default, "description": "Queue depth (requests in flight)" },
        "write_through": {
            "type": "boolean", "default": false,
            "description": "Force writes to the media (slower on drives with a write cache)"
        },
        "check": {
            "type": "string", "enum": ["full", "header"], "default": "full",
            "description": "Verify every word (full) or only each 4 KiB header"
        },
        "kernel": { "type": "string", "enum": s.kernels, "default": "read" }
    });
    let mut defaults = json!({
        "dir": "", "file_mib": s.file_mib_default, "block_kib": s.block_default, "qd": s.qd_default,
        "write_through": false, "check": "full", "kernel": "read"
    });
    if let (Some(p), Some(d), Some(e)) = (props.as_object_mut(), defaults.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            if let Some(def) = v.get("default") {
                d.insert(k.clone(), def.clone());
            }
            p.insert(k.clone(), v.clone());
        }
    }
    let schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": false,
        "x-order": order,
        "properties": props
    });
    (schema, defaults)
}

/// Parsed common parameters.
pub(crate) struct Common {
    pub dir: PathBuf,
    pub file_mib: u64,
    pub block: u32,
    pub qd: u32,
    pub write_through: bool,
    pub check_full: bool,
}

pub(crate) fn parse_common(params: &Value, s: &SchemaSpec) -> Result<Common, WlError> {
    if !params.is_object() {
        return Err(WlError::new(ErrorKind::Config, "params must be an object"));
    }
    let dir_s = param_str(params, "dir", "", &[])?;
    let dir = if dir_s.is_empty() { std::env::temp_dir() } else { PathBuf::from(dir_s) };
    if !dir.is_dir() {
        return Err(WlError::new(ErrorKind::Config, "dir must be an existing directory"));
    }
    let file_mib = param_u64(params, "file_mib", s.file_mib_default, 8, MAX_FILE_MIB)?;
    let block_kib = param_u64(params, "block_kib", s.block_default, 4, s.block_max)?;
    let qd = param_u64(params, "qd", s.qd_default, 1, 256)?;
    let write_through = param_bool(params, "write_through", false)?;
    let check_full = param_str(params, "check", "full", &["full", "header"])? == "full";
    let block = block_kib * 1024;
    if !block.is_multiple_of(4096) {
        return Err(WlError::new(ErrorKind::Config, "block_kib*1024 must be a multiple of the 4096 byte alignment"));
    }
    Ok(Common { dir, file_mib, block: block as u32, qd: qd as u32, write_through, check_full })
}

/// Size rules shared by both workloads, checked before any I/O. `min_blocks` is how many blocks the file must hold.
pub(crate) fn check_sizes(c: &Common, min_blocks: u64) -> Result<(), WlError> {
    let file_bytes = c.file_mib * MIB;
    let block = u64::from(c.block);
    if !file_bytes.is_multiple_of(block) {
        return Err(WlError::new(ErrorKind::Config, "file_mib must be a multiple of block_kib"));
    }
    if file_bytes / block < min_blocks {
        return Err(WlError::new(ErrorKind::Config, "file_mib too small for block_kib*qd"));
    }
    if u64::from(c.qd) * block > MAX_BUFFER_BYTES {
        return Err(WlError::new(ErrorKind::Config, "qd*block_kib exceeds 1 GiB of I/O buffers"));
    }
    if file_bytes / block > MAX_BLOCKS {
        return Err(WlError::new(ErrorKind::Config, "file_mib/block_kib exceeds 67,108,864 blocks"));
    }
    Ok(())
}

/// Latency percentile (nearest rank) in microseconds over ascending-sorted nanoseconds.
fn pct_us(sorted: &[u64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let rank = ((p / 100.0) * sorted.len() as f64).ceil().max(1.0) as usize;
    sorted[rank.min(sorted.len()) - 1] as f64 / 1000.0
}

/// iops / latency / qd metrics for one run().
pub(crate) fn io_metrics(stats: &IoStats, wall_secs: f64, qd: u32) -> Vec<Metric> {
    let mut lat = stats.lat_ns.clone();
    lat.sort_unstable();
    let count = (stats.reads + stats.writes) as f64;
    let m = |name: &str, unit: &str, value: f64| Metric { name: name.into(), unit: unit.into(), value };
    vec![
        m("iops", "IO/s", if wall_secs > 0.0 { count / wall_secs } else { 0.0 }),
        m("lat_p50_us", "us", pct_us(&lat, 50.0)),
        m("lat_p99_us", "us", pct_us(&lat, 99.0)),
        m("lat_max_us", "us", lat.last().map_or(0.0, |&n| n as f64 / 1000.0)),
        m("qd", "", f64::from(qd)),
    ]
}

/// Serializes the stale-file sweep, the free-space check and the file creation of every storage worker in the
/// process, so a worker's check sees the space its siblings already allocated.
static CREATE_LOCK: Mutex<()> = Mutex::new(());

/// "stressbench-{pid}-{worker}.tmp"
pub(crate) fn test_file_name(pid: u32, worker: u32) -> String {
    format!("stressbench-{pid}-{worker}.tmp")
}

/// Strict inverse of [`test_file_name`]: exactly "stressbench-" + 1..=10 ASCII digits + "-" + 1..=10 ASCII digits +
/// ".tmp" (case-sensitive), each number fitting u32; anything else None.
pub(crate) fn parse_test_file_name(name: &str) -> Option<(u32, u32)> {
    let rest = name.strip_prefix("stressbench-")?.strip_suffix(".tmp")?;
    let (pid, worker) = rest.split_once('-')?;
    let num = |s: &str| {
        if (1..=10).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit()) { s.parse::<u32>().ok() } else { None }
    };
    Some((num(pid)?, num(worker)?))
}

/// Deletes leftover test files directly in `dir` (non-recursive): regular files only (directories and symlinks are
/// skipped) whose name parses with [`parse_test_file_name`]. Delete errors are ignored: a live test file is held open
/// with FILE_SHARE_NONE, so deleting it fails and it survives. An unreadable `dir` sweeps nothing. Returns the
/// (pid, worker) of matching files that are still present (could not be deleted).
pub(crate) fn sweep_stale_files(dir: &Path) -> Vec<(u32, u32)> {
    let Ok(entries) = std::fs::read_dir(dir) else { return Vec::new() };
    let mut present = Vec::new();
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|t| t.is_file()) {
            continue;
        }
        let Some(key) = entry.file_name().to_str().and_then(parse_test_file_name) else { continue };
        match std::fs::remove_file(entry.path()) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => present.push(key),
        }
    }
    present
}

/// Bytes this worker's check must find free: `file_bytes` x (`worker_count` - `live_siblings`), at least one file.
/// None on overflow.
pub(crate) fn needed_bytes(file_bytes: u64, worker_count: u32, live_siblings: u32) -> Option<u64> {
    let left = worker_count.saturating_sub(live_siblings).max(1);
    file_bytes.checked_mul(u64::from(left))
}

/// How many of `present` (a sweep result) are live siblings of this worker: pid == `pid`, worker < `worker_count`
/// and worker != `own`.
pub(crate) fn live_siblings(present: &[(u32, u32)], pid: u32, own: u32, worker_count: u32) -> u32 {
    present.iter().filter(|&&(p, w)| p == pid && w < worker_count && w != own).count() as u32
}

/// Free-space decision of `Disk::open` (no I/O): Ok when `needed_bytes` fits 90% of `free_bytes`. `volume_root` only
/// feeds the message.
pub(crate) fn space_check(
    file_mib: u64,
    worker_count: u32,
    live_siblings: u32,
    free_bytes: u64,
    volume_root: &str,
) -> Result<(), WlError> {
    let needed = file_mib.checked_mul(MIB).and_then(|b| needed_bytes(b, worker_count, live_siblings));
    if needed.is_some_and(|n| n <= free_bytes / 10 * 9) {
        return Ok(());
    }
    let left = worker_count.saturating_sub(live_siblings).max(1);
    let free_mib = free_bytes / MIB;
    let message = if left == 1 {
        format!("needs {file_mib} MiB on {volume_root}, {free_mib} MiB free (90% cap)")
    } else {
        let needed_mib = needed.map_or(u64::MAX / MIB, |n| n / MIB);
        format!(
            "needs {needed_mib} MiB on {volume_root} ({left} workers x {file_mib} MiB), {free_mib} MiB free (90% cap)"
        )
    };
    Err(WlError::new(ErrorKind::Config, message))
}

/// The prepared per-worker test file with its generation table and verification state.
pub(crate) struct Disk {
    pub queue: IoQueue,
    pub gens: Vec<u32>,
    dirty: Vec<u64>,
    pub blocks: u64,
    pub block: u32,
    pub qd: u32,
    pub seed: u64,
    pub check_full: bool,
    gen_counter: u32,
    /// A cancelled / failed write pass left the generation table untrusted.
    pub gens_dirty: bool,
    pub aborted: bool,
    /// SetFileValidData succeeded at open (false when prefill=true or the privilege/FS refused).
    pub valid_data_preset: bool,
    /// NVMe health of the drive(s) backing the volume.
    pub health: HealthMon,
    pending_errors: u64,
    first_mismatch: Option<String>,
    describe: Value,
}

impl Disk {
    /// Create the file. With `prefill` it is written once (generation 1; a cancelled prefill yields `aborted == true`,
    /// not an error). Without, it is not written at all: SetFileValidData is attempted and every generation is 0
    /// ("never written"), so the caller must not read a block it has not written.
    pub(crate) fn open(ctx: &WorkerCtx, c: &Common, prefill: bool) -> Result<Disk, WlError> {
        let file_bytes = c.file_mib * MIB;
        // The sweep, the free-space check and the file creation of every worker run one at a time, so this worker's
        // check sees the space its siblings already allocated. The guard ends once the file exists.
        let guard = CREATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Before volume_info, so space freed by deleted leftovers counts.
        let present = sweep_stale_files(&c.dir);
        let vol = platform::volume_info(&c.dir).map_err(map_err)?;
        let siblings = live_siblings(&present, std::process::id(), ctx.worker_index, ctx.worker_count);
        space_check(c.file_mib, ctx.worker_count, siblings, vol.free_bytes, &vol.volume_root)?;
        let path = c.dir.join(test_file_name(std::process::id(), ctx.worker_index));
        let opts = OpenOpts { write_through: c.write_through, preset_valid_data: !prefill };
        let created = IoFile::create(&path, file_bytes, &opts);
        drop(guard);
        let file = created.map_err(|e| {
            match &e {
                StorageError::Win32 { disk_full: true, .. } => WlError::new(
                    ErrorKind::Config,
                    format!("not enough free space on {} for file_mib per worker", vol.volume_root),
                ),
                _ => map_err(e),
            }
        })?;
        // Baseline after the file exists (create/allocate/SetFileValidData write no data) and before this repeat's
        // prefill/writes.
        let health = HealthMon::start(&vol.volume_root);
        let align = file.align();
        if !c.block.is_multiple_of(align) {
            return Err(WlError::new(
                ErrorKind::Config,
                format!("block_kib*1024 must be a multiple of the {align} byte alignment of this volume"),
            ));
        }
        let (compressed, sparse, encrypted) = file.attr_flags();
        let block = u64::from(c.block);
        let blocks = file_bytes / block;
        let seed = worker_state(ctx, SEED_SALT);
        let valid_data_preset = file.valid_data_preset();
        let (queue, aborted) = if prefill {
            let prefill_block = c.block.max(1 << 20);
            let mut queue = IoQueue::new(file, c.qd.min(8), prefill_block).map_err(map_err)?;
            let mut reqs = (0..file_bytes / u64::from(prefill_block))
                .map(|b| IoReq { kind: IoKind::Write, offset: b * u64::from(prefill_block) });
            let stats = queue
                .run(
                    &mut reqs,
                    &mut |off, buf| fill_block(buf, off, 1, seed),
                    &mut |_, _| {},
                    &|| ctx.cancel.is_cancelled(),
                )
                .map_err(map_err)?;
            queue.set_geometry(c.qd, c.block).map_err(map_err)?;
            (queue, stats.cancelled)
        } else {
            (IoQueue::new(file, c.qd, c.block).map_err(map_err)?, false)
        };
        let describe = json!({
            "kind": "storage",
            "volume_root": vol.volume_root,
            "fs": vol.fs_name,
            "free_mib": vol.free_bytes / MIB,
            "align": align,
            "write_through": c.write_through,
            "compressed": compressed,
            "sparse": sparse,
            "encrypted": encrypted,
            "valid_data_preset": valid_data_preset,
            "nvme": health.describe(),
        });
        Ok(Disk {
            queue,
            gens: vec![u32::from(prefill); blocks as usize],
            dirty: vec![0; blocks.div_ceil(64) as usize],
            blocks,
            block: c.block,
            qd: c.qd,
            seed,
            check_full: c.check_full,
            gen_counter: 1,
            valid_data_preset,
            health,
            gens_dirty: false,
            aborted,
            pending_errors: 0,
            first_mismatch: None,
            describe,
        })
    }

    pub(crate) fn describe(&self) -> Value {
        self.describe.clone()
    }

    /// The next write generation (u32; restarts at 2 on wrap since 1 is the prefill).
    pub(crate) fn next_gen(&mut self) -> u32 {
        self.gen_counter = self.gen_counter.wrapping_add(1);
        if self.gen_counter < 2 {
            self.gen_counter = 2;
        }
        self.gen_counter
    }

    pub(crate) fn mark_dirty(&mut self, b: u64) {
        self.dirty[(b / 64) as usize] |= 1 << (b % 64);
    }

    pub(crate) fn mark_all_dirty(&mut self) {
        self.dirty.fill(u64::MAX);
    }

    /// Run `reqs`: writes use `write_gen`, reads are checked against `gens`; mismatches accumulate for `verify`.
    pub(crate) fn run(
        &mut self,
        reqs: &mut dyn Iterator<Item = IoReq>,
        write_gen: u32,
        ctx: &WorkerCtx,
    ) -> Result<(IoStats, f64), WlError> {
        let Disk { queue, gens, seed, check_full, block, pending_errors, first_mismatch, .. } = self;
        let (seed, full, block) = (*seed, *check_full, u64::from(*block));
        let t = Instant::now();
        let stats = queue
            .run(
                reqs,
                &mut |off, buf| fill_block(buf, off, u64::from(write_gen), seed),
                &mut |off, buf| {
                    let g = u64::from(gens[(off / block) as usize]);
                    record(pending_errors, first_mismatch, check_block(buf, off, g, seed, full), g);
                },
                &|| ctx.cancel.is_cancelled(),
            )
            .map_err(map_err)?;
        Ok((stats, t.elapsed().as_secs_f64()))
    }

    /// Report accumulated read errors, re-read blocks written since the last verify, then reset. The re-read stops
    /// early when `ctx` is cancelled; blocks left unverified are not faults.
    pub(crate) fn verify(&mut self, ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
        let data = self.verify_data(ctx, level);
        let hw = self.health.check();
        crate::health::merge(data, hw)
    }

    fn verify_data(&mut self, ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
        if self.aborted {
            return VerifyOutcome::Pass;
        }
        let full = level == VerifyLevel::Full || self.check_full;
        if self.gens_dirty {
            self.dirty.fill(0);
        } else if self.dirty.iter().any(|&w| w != 0) {
            let Disk { queue, gens, dirty, blocks, block, seed, pending_errors, first_mismatch, .. } = self;
            let (seed, blockb, quick) = (*seed, u64::from(*block), level == VerifyLevel::Quick);
            let dirty_ref: &Vec<u64> = dirty;
            let mut reqs = (0..*blocks)
                .filter(|b| dirty_ref[(b / 64) as usize] >> (b % 64) & 1 == 1)
                .enumerate()
                .filter(|(k, _)| !quick || k % 64 == 0)
                .map(|(_, b)| IoReq { kind: IoKind::Read, offset: b * blockb });
            let r = queue.run(
                &mut reqs,
                &mut |_, _| {},
                &mut |off, buf| {
                    let g = u64::from(gens[(off / blockb) as usize]);
                    record(pending_errors, first_mismatch, check_block(buf, off, g, seed, full), g);
                },
                &|| ctx.cancel.is_cancelled(),
            );
            self.dirty.fill(0);
            if let Err(e) = r {
                let e = map_err(e);
                return VerifyOutcome::Fail { errors: self.pending_errors.max(1), detail: e.message };
            }
        }
        let errors = std::mem::take(&mut self.pending_errors);
        let first = self.first_mismatch.take();
        if errors > 0 {
            VerifyOutcome::Fail { errors, detail: format!("{errors} chunk(s) bad, first at {}", first.unwrap_or_default()) }
        } else {
            VerifyOutcome::Pass
        }
    }
}

fn record(
    pending: &mut u64,
    first: &mut Option<String>,
    r: (u64, Option<(u64, crate::pattern::Mismatch)>),
    generation: u64,
) {
    let (bad, f) = r;
    *pending += bad;
    if let Some((off, m)) = f
        && first.is_none()
    {
        *first = Some(format!("file offset {off:#x}: {}", m.describe(generation)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    const BLOCK: u64 = 65536;

    fn ctx(index: u32) -> WorkerCtx {
        WorkerCtx { worker_index: index, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn open(ctx: &WorkerCtx) -> Disk {
        let c = Common {
            dir: std::env::temp_dir(),
            file_mib: 8,
            block: BLOCK as u32,
            qd: 4,
            write_through: false,
            check_full: true,
        };
        let disk = Disk::open(ctx, &c, true).expect("open");
        assert!(!disk.aborted);
        disk
    }

    #[test]
    fn stale_generation_fails_verify() {
        let ctx = ctx(201);
        let mut disk = open(&ctx);
        disk.gens[3] = 2;
        let mut reqs = (0..disk.blocks).map(|b| IoReq { kind: IoKind::Read, offset: b * BLOCK });
        disk.run(&mut reqs, 0, &ctx).expect("read pass");
        match disk.verify(&ctx, VerifyLevel::Quick) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 16);
                assert!(detail.contains("generation"), "{detail}");
            }
            other => panic!("expected Fail, got {other:?}"),
        }
        assert!(matches!(disk.verify(&ctx, VerifyLevel::Quick), VerifyOutcome::Pass));
    }

    #[test]
    fn cancelled_verify_skips_reread() {
        let ctx = ctx(202);
        let mut disk = open(&ctx);
        let g = disk.next_gen();
        disk.gens.fill(g);
        disk.mark_all_dirty();
        disk.gens_dirty = true;
        let mut reqs = (0..disk.blocks).map(|b| IoReq { kind: IoKind::Write, offset: b * BLOCK });
        let (stats, _) = disk.run(&mut reqs, g, &ctx).expect("write pass");
        assert!(!stats.cancelled);
        disk.gens_dirty = false;
        disk.gens[3] = g + 1;
        ctx.cancel.cancel();
        assert!(matches!(disk.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass));
        let fresh = self::ctx(202);
        assert!(matches!(disk.verify(&fresh, VerifyLevel::Full), VerifyOutcome::Pass));
    }

    #[test]
    fn test_file_names_parse_strictly() {
        assert_eq!(parse_test_file_name("stressbench-12-0.tmp"), Some((12, 0)));
        for bad in [
            "stressbench-12-0.tmp.bak",
            "stressbench-x-0.tmp",
            "stressbench--0.tmp",
            "stressbench-1-0.TMP",
            "stressbench-1-0-2.tmp",
            "xstressbench-1-0.tmp",
            "stressbench-99999999999-0.tmp",
            "stressbench-1-.tmp",
        ] {
            assert_eq!(parse_test_file_name(bad), None, "{bad}");
        }
        for (pid, worker) in [(0, 0), (4242, 7), (u32::MAX, u32::MAX)] {
            assert_eq!(parse_test_file_name(&test_file_name(pid, worker)), Some((pid, worker)));
        }
    }

    #[test]
    fn needed_bytes_counts_the_files_still_to_allocate() {
        assert_eq!(needed_bytes(10, 4, 0), Some(40));
        assert_eq!(needed_bytes(10, 4, 3), Some(10));
        assert_eq!(needed_bytes(10, 4, 9), Some(10));
        assert_eq!(needed_bytes(10, 1, 0), Some(10));
        assert_eq!(needed_bytes(u64::MAX, 2, 0), None);
    }

    #[test]
    fn live_siblings_filters_pid_own_and_range() {
        let present = [(7, 0), (7, 1), (7, 2), (8, 1), (7, 5)];
        assert_eq!(live_siblings(&present, 7, 1, 3), 2);
        assert_eq!(live_siblings(&[], 7, 1, 3), 0);
    }

    #[test]
    fn space_check_decisions_and_messages() {
        let free = 100 * MIB;
        let root = "R:\\";
        // 2 x 50 MiB = 100 MiB does not fit the 90 MiB cap (the 40 MiB x 2 = 80 MiB case does).
        let msg = |r: Result<(), WlError>| {
            let e = r.expect_err("must refuse");
            assert_eq!(e.kind, ErrorKind::Config);
            e.message
        };
        assert_eq!(
            msg(space_check(50, 2, 0, free, root)),
            "needs 100 MiB on R:\\ (2 workers x 50 MiB), 100 MiB free (90% cap)"
        );
        assert!(space_check(40, 2, 0, free, root).is_ok());
        assert!(space_check(50, 2, 1, free, root).is_ok());
        assert_eq!(msg(space_check(100, 1, 0, free, root)), "needs 100 MiB on R:\\, 100 MiB free (90% cap)");
        assert!(space_check(90, 1, 0, free, root).is_ok());
        assert_eq!(msg(space_check(100, 2, 1, free, root)), "needs 100 MiB on R:\\, 100 MiB free (90% cap)");
        let overflow = msg(space_check(u64::MAX / MIB, 4, 0, free, root));
        assert!(overflow.contains("4 workers"), "{overflow}");
        assert!(space_check(u64::MAX, 1, 0, free, root).is_err());
    }

    /// A fresh scratch directory under the temp folder.
    fn scratch_dir(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU32, Ordering};
        static N: AtomicU32 = AtomicU32::new(0);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "stressbench-sweep-test-{}-{nanos}-{}-{tag}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    fn count_test_files(dir: &Path) -> usize {
        std::fs::read_dir(dir)
            .expect("read_dir")
            .flatten()
            .filter(|e| e.file_name().to_str().and_then(parse_test_file_name).is_some())
            .count()
    }

    fn common_in(dir: &Path) -> Common {
        let dir = dir.to_path_buf();
        Common { dir, file_mib: 8, block: BLOCK as u32, qd: 4, write_through: false, check_full: true }
    }

    #[test]
    fn sweep_deletes_closed_leftovers_and_keeps_live_files_and_decoys() {
        use std::os::windows::fs::OpenOptionsExt;
        let dir = scratch_dir("sweep");
        let stale = dir.join("stressbench-1-0.tmp");
        std::fs::write(&stale, b"stale").unwrap();
        let live = dir.join("stressbench-2-1.tmp");
        let held = std::fs::OpenOptions::new().write(true).create_new(true).share_mode(0).open(&live).unwrap();
        let decoys = ["stressbench-1-0.tmp.bak", "other.tmp"];
        for d in decoys {
            std::fs::write(dir.join(d), b"x").unwrap();
        }
        std::fs::create_dir(dir.join("stressbench-3-0.tmp")).unwrap();
        assert_eq!(sweep_stale_files(&dir), vec![(2, 1)]);
        assert!(!stale.exists(), "closed leftover deleted");
        assert!(live.exists(), "open file survives");
        for d in decoys {
            assert!(dir.join(d).exists(), "{d}");
        }
        assert!(dir.join("stressbench-3-0.tmp").is_dir(), "directory untouched");
        assert!(sweep_stale_files(&dir.join("missing")).is_empty());
        drop(held);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn two_workers_of_one_run_both_open_and_share_the_process_registry() {
        let dir = scratch_dir("two");
        let c = common_in(&dir);
        let mk = |index| WorkerCtx { worker_index: index, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() };
        let first = Disk::open(&mk(0), &c, false).expect("worker 0");
        let second = Disk::open(&mk(1), &c, false).expect("worker 1");
        assert_eq!(count_test_files(&dir), 2);
        let describe = second.describe();
        if let Some(disk) = describe["nvme"]["drives"][0]["disk"].as_u64() {
            let reg = crate::health::process_reported();
            let live = reg.lock().unwrap().get(&(disk as u32)).map(|e| e.live);
            assert!(live >= Some(2), "{live:?}");
        }
        drop(first);
        drop(second);
        assert_eq!(count_test_files(&dir), 0, "files removed on close");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn open_sweeps_leftovers_of_the_same_and_a_foreign_pid() {
        let dir = scratch_dir("leftover");
        let c = common_in(&dir);
        let own = dir.join(test_file_name(std::process::id(), 0));
        std::fs::write(&own, vec![0xA5u8; (8 * MIB) as usize]).unwrap();
        let foreign = dir.join(test_file_name(4_000_000_000, 0));
        std::fs::write(&foreign, b"stale").unwrap();
        let disk = Disk::open(&ctx(0), &c, false).expect("open over a leftover of the same name");
        assert!(!foreign.exists(), "foreign leftover swept");
        drop(disk);
        assert_eq!(count_test_files(&dir), 0, "no test file left");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
