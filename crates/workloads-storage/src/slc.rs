//! `storage.sustained`: one sustained sequential write pass over a large, not prefilled file in fixed windows, with
//! detection of the SLC-cache cliff (a sustained drop of the per-window MiB/s below a fraction of the plateau),
//! followed by one untimed full read-back check of the whole file, after which the workload ends.
use crate::cliff::CliffTracker;
use crate::common::{Common, Disk, MIB, SchemaSpec, check_sizes, io_metrics, param_str, param_u64, parse_common, schema};
use platform::{IoKind, IoReq};
use serde_json::{Value, json};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Metric, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const GIB: f64 = (1u64 << 30) as f64;
const SPEC: SchemaSpec =
    SchemaSpec { kernels: &["write"], qd_default: 8, block_default: 1024, block_max: 65536, file_mib_default: 65536 };

fn extra_schema() -> Value {
    json!({
        "kernel": { "type": "string", "enum": ["write"], "default": "write" },
        "window_mib": {
            "type": "integer", "minimum": 16, "maximum": 16384, "default": 1024,
            "description": "MiB written per measurement"
        },
        "drop_pct": {
            "type": "integer", "minimum": 10, "maximum": 95, "default": 70,
            "description": "Speed below this percent of the fast phase counts as the cliff"
        },
        "confirm": {
            "type": "integer", "minimum": 1, "maximum": 20, "default": 3,
            "description": "Slow measurements in a row that confirm the cliff"
        }
    })
}

/// Factory for the SLC-cache cliff workload.
pub struct SlcFactory;

impl WorkloadFactory for SlcFactory {
    fn descriptor(&self) -> Descriptor {
        let order = [
            "dir", "file_mib", "kernel", "block_kib", "qd", "window_mib", "drop_pct", "confirm", "check", "write_through",
        ];
        let (params_schema, default_params) = schema(&SPEC, extra_schema(), &order);
        Descriptor {
            id: "storage.sustained".into(),
            version: "0.2.0".into(),
            class: WorkloadClass::Storage,
            name: "Storage Sustained".into(),
            description: "Long sequential writes to exhaust the drive's fast write cache.".into(),
            stresses: vec!["SSD write cache (SLC)".to_string(), "sustained writes".to_string(), "high drive heat".to_string()],
            params_schema,
            default_params,
            ops_unit: "MiB".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Slc::default())
    }
}

struct Slc {
    disk: Option<Disk>,
    window_blocks: u64,
    cursor: u64,
    /// 0 until the first window picks it via `Disk::next_gen`.
    generation: u32,
    written_bytes: u64,
    /// The whole file was written in one uncancelled pass.
    write_done: bool,
    /// The full read-back check after the write pass has run.
    checked: bool,
    tracker: CliffTracker,
}

impl Default for Slc {
    fn default() -> Self {
        Slc {
            disk: None,
            window_blocks: 0,
            cursor: 0,
            generation: 0,
            written_bytes: 0,
            write_done: false,
            checked: false,
            tracker: CliffTracker::new(70, 3),
        }
    }
}

struct Parsed {
    c: Common,
    window_blocks: u64,
    drop_pct: u32,
    confirm: u32,
}

fn cfg(msg: &str) -> WlError {
    WlError::new(ErrorKind::Config, msg)
}

fn parse(ctx: &WorkerCtx, params: &Value) -> Result<Parsed, WlError> {
    let c = parse_common(params, &SPEC)?;
    param_str(params, "kernel", "write", SPEC.kernels)?;
    let window_mib = param_u64(params, "window_mib", 1024, 16, 16384)?;
    let drop_pct = param_u64(params, "drop_pct", 70, 10, 95)? as u32;
    let confirm = param_u64(params, "confirm", 3, 1, 20)? as u32;
    check_sizes(&c, u64::from(c.qd))?;
    if !(window_mib * MIB).is_multiple_of(u64::from(c.block)) {
        return Err(cfg("window_mib*1024*1024 must be a multiple of block_kib*1024"));
    }
    if !c.file_mib.is_multiple_of(window_mib) {
        return Err(cfg("file_mib must be a multiple of window_mib"));
    }
    if ctx.worker_count > 1 {
        return Err(cfg("storage.sustained runs with one worker (the drive's cache is shared)"));
    }
    Ok(Parsed { window_blocks: window_mib * MIB / u64::from(c.block), c, drop_pct, confirm })
}

fn metric(name: &str, unit: &str, value: f64) -> Metric {
    Metric { name: name.into(), unit: unit.into(), value }
}

impl Workload for Slc {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let p = parse(ctx, params)?;
        *self = Slc::default();
        self.disk = Some(Disk::open(ctx, &p.c, false)?);
        self.window_blocks = p.window_blocks;
        self.tracker = CliffTracker::new(p.drop_pct, p.confirm);
        Ok(())
    }

    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let disk = self.disk.as_mut().ok_or_else(|| WlError::new(ErrorKind::Resource, "file not prepared"))?;
        let empty = IterationResult { ops: 0, bytes: 0, extra: vec![] };
        if disk.aborted || self.write_done {
            return Ok(empty);
        }
        if self.generation == 0 {
            self.generation = disk.next_gen();
        }
        let (start, end) = (self.cursor, (self.cursor + self.window_blocks).min(disk.blocks));
        let block = u64::from(disk.block);
        let was_dirty = disk.gens_dirty;
        for b in start..end {
            disk.gens[b as usize] = self.generation;
            disk.mark_dirty(b);
        }
        disk.gens_dirty = true;
        let mut reqs = (start..end).map(|b| IoReq { kind: IoKind::Write, offset: b * block });
        let (stats, secs) = disk.run(&mut reqs, self.generation, ctx)?;
        if !stats.cancelled {
            disk.gens_dirty = was_dirty;
        }
        self.written_bytes += stats.bytes;
        let mibs = if secs > 0.0 { stats.bytes as f64 / MIB as f64 / secs } else { 0.0 };
        if !stats.cancelled && secs > 0.0 {
            self.tracker.push(start * block, mibs);
        }
        self.cursor = if end >= disk.blocks { 0 } else { end };
        if self.cursor == 0 && !stats.cancelled && !disk.gens_dirty {
            self.write_done = true;
        }
        let mut extra = io_metrics(&stats, secs, disk.qd);
        let written_gib = self.written_bytes as f64 / GIB;
        extra.push(metric("window_mibs", "MiB/s", mibs));
        extra.push(metric("written_gib", "GiB", written_gib));
        extra.push(metric("result.plateau_mibs", "MiB/s", self.tracker.plateau_mibs()));
        extra.push(metric("result.valid_data_preset", "", f64::from(u8::from(disk.valid_data_preset))));
        extra.push(metric("result.cliff_detected", "", f64::from(u8::from(self.tracker.cliff_bytes().is_some()))));
        if let (Some(c), Some(post)) = (self.tracker.cliff_bytes(), self.tracker.post_cliff_mibs()) {
            extra.push(metric("result.cliff_gib", "GiB", c as f64 / GIB));
            extra.push(metric("result.post_cliff_mibs", "MiB/s", post));
        }
        extra.push(metric("result.write_pass_complete", "", f64::from(u8::from(self.write_done))));
        extra.push(metric("result.first_pass_gib", "GiB", written_gib));
        extra.extend(disk.health.sample());
        Ok(IterationResult { ops: stats.bytes >> 20, bytes: stats.bytes, extra })
    }

    fn verify(&mut self, ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
        let Some(d) = self.disk.as_mut() else {
            return VerifyOutcome::Pass;
        };
        if self.write_done && !self.checked {
            // The one full check: re-read and verify every block once the whole file is written (outside the timed
            // iterations, so it never touches the headline).
            self.checked = true;
            d.mark_all_dirty();
            return d.verify(ctx, VerifyLevel::Full);
        }
        // During the write pass only a 1-in-64 sample is re-read so the drive never idles long enough to fold its
        // cache between windows.
        let level = if self.write_done { level } else { VerifyLevel::Quick };
        d.verify(ctx, level)
    }

    fn finished(&self) -> bool {
        self.write_done
    }

    fn teardown(&mut self) {
        self.disk = None;
    }

    fn describe(&self) -> Option<Value> {
        self.disk.as_ref().map(Disk::describe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn metric_of(r: &IterationResult, name: &str) -> f64 {
        r.extra.iter().find(|m| m.name == name).unwrap_or_else(|| panic!("{name}")).value
    }

    fn slc_ready(index: u32) -> (WorkerCtx, Slc) {
        let ctx = WorkerCtx { worker_index: index, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() };
        let mut w = Slc::default();
        let params = json!({ "file_mib": 64, "window_mib": 16, "block_kib": 1024, "qd": 4 });
        w.prepare(&ctx, &params).expect("prepare");
        (ctx, w)
    }

    #[test]
    fn full_check_rereads_blocks_the_write_pass_did_not_sample() {
        let (ctx, mut w) = slc_ready(121);
        for i in 0..3 {
            w.run_iteration(&ctx).expect("write window");
            assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass);
            assert!(!w.finished(), "window {i}");
        }
        let r = w.run_iteration(&ctx).expect("last write window");
        assert!(w.finished());
        assert_eq!(metric_of(&r, "result.write_pass_complete"), 1.0);
        // Block 2 was only covered by the 1-in-64 sample of window 1, which checks block 0.
        w.disk.as_mut().expect("disk").gens[2] += 1;
        assert!(matches!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Fail { .. }));
    }

    #[test]
    fn full_check_passes_once_and_the_workload_then_idles() {
        let (ctx, mut w) = slc_ready(124);
        for _ in 0..4 {
            w.run_iteration(&ctx).expect("write window");
        }
        assert!(w.finished());
        assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass);
        assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass);
        let r = w.run_iteration(&ctx).expect("iteration after finished");
        assert_eq!((r.ops, r.bytes), (0, 0));
    }
}
