//! Parameters, the prepared test file and the verify machinery shared by the storage workloads.
use crate::health::HealthMon;
use crate::pattern::{check_block, fill_block};
use platform::{IoFile, IoKind, IoQueue, IoReq, IoStats, OpenOpts, StorageError};
use serde_json::{Value, json};
use std::path::PathBuf;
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
            "description": "directory for the test file; empty = the temp directory"
        },
        "file_mib": {
            "type": "integer", "minimum": 8, "maximum": MAX_FILE_MIB, "default": s.file_mib_default,
            "description": "test file size per worker in MiB"
        },
        "block_kib": { "type": "integer", "minimum": 4, "maximum": s.block_max, "default": s.block_default },
        "qd": { "type": "integer", "minimum": 1, "maximum": 256, "default": s.qd_default, "description": "queue depth" },
        "write_through": {
            "type": "boolean", "default": false,
            "description": "forced unit access on writes (slower on drives with volatile caches)"
        },
        "check": {
            "type": "string", "enum": ["full", "header"], "default": "full",
            "description": "read verification: every payload word, or only the per-4 KiB headers"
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
        let vol = platform::volume_info(&c.dir).map_err(map_err)?;
        if file_bytes > vol.free_bytes / 10 * 9 {
            return Err(WlError::new(
                ErrorKind::Config,
                format!(
                    "needs {} MiB on {}, {} MiB free (90% cap)",
                    c.file_mib,
                    vol.volume_root,
                    vol.free_bytes / MIB
                ),
            ));
        }
        // Baseline before this repeat's prefill/writes.
        let health = HealthMon::start(&vol.volume_root);
        let path = c.dir.join(format!("stressbench-{}-{}.tmp", std::process::id(), ctx.worker_index));
        let file = IoFile::create(&path, file_bytes, &OpenOpts { write_through: c.write_through, preset_valid_data: !prefill })
            .map_err(|e| {
            match &e {
                StorageError::Win32 { disk_full: true, .. } => WlError::new(
                    ErrorKind::Config,
                    format!("not enough free space on {} for file_mib per worker", vol.volume_root),
                ),
                _ => map_err(e),
            }
        })?;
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
}
