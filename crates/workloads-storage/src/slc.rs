//! `storage.slc`: one sustained sequential write pass over a large, not prefilled file in fixed windows, with
//! detection of the SLC-cache cliff (a sustained drop of the per-window MiB/s below a fraction of the plateau).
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
            "description": "MiB written per iteration (one measurement window)"
        },
        "drop_pct": {
            "type": "integer", "minimum": 10, "maximum": 95, "default": 70,
            "description": "cliff threshold: window MiB/s below this percent of the plateau"
        },
        "confirm": {
            "type": "integer", "minimum": 1, "maximum": 20, "default": 3,
            "description": "consecutive windows below the threshold to confirm the cliff"
        }
    })
}

/// Factory for the SLC-cache cliff workload.
pub struct SlcFactory;

impl WorkloadFactory for SlcFactory {
    fn descriptor(&self) -> Descriptor {
        let (params_schema, default_params) = schema(&SPEC, extra_schema());
        Descriptor {
            id: "storage.slc".into(),
            version: "0.1.0".into(),
            class: WorkloadClass::Storage,
            name: "SLC cache cliff".into(),
            description: "Writes a large test file that is NOT prefilled sequentially exactly ONCE, in window_mib windows (one \
                 iteration per window), and records the MiB/s of every window to find the SLC-cache cliff: the first sustained \
                 drop (confirm consecutive windows) below drop_pct percent of the plateau, where the plateau is the maximum \
                 median of the last three windows, first set at the 3rd window, so caches smaller than three windows are \
                 missed (use a smaller window_mib). After the write pass the remaining iterations only read the file back, \
                 verifying everything (no further endurance use). The results are the result.* metrics of the latest \
                 iteration (plateau_mibs, cliff_detected, cliff_gib, post_cliff_mibs, write_pass_complete, first_pass_gib); \
                 the engine's headline MiB/s mixes write windows and read-back windows, so it is NOT the write speed. Use \
                 --repeats 1 or stress mode: each repeat re-creates the file, with a cache drained by the previous repeat. \
                 During the write pass verification re-reads only 1 in 64 blocks; full verification needs one complete \
                 read-back pass (for example --iterations = 2 x file_mib / window_mib). file_mib (default 65536 = 64 GiB) is \
                 written once per repeat and counts against drive endurance. Idle the drive first, since SLC caches recover \
                 when idle; dynamic SLC caches scale with free space, so a cliff may not appear within file_mib. Runs with one \
                 worker only (the drive's cache is shared). The file is created with SetFileValidData when the process is \
                 elevated (SeManageVolumePrivilege), which skips zeroing: not-yet-written ranges then hold stale disk \
                 contents. The workload never reads a block it did not write and the file is deleted on close, but after a \
                 crash or power loss it survives in the temp directory (user-ACL'd) with that stale data in its unwritten tail. \
                 result.valid_data_preset = 1 confirms the preset was applied; 0 means it was not (not elevated, or the file \
                 system refused), which can roughly halve the measured write speed, so plateau and cliff results are then not \
                 representative."
                .into(),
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
    /// 0 before the first window; 1 = the only write pass; >= 2 = read-back passes.
    pass: u32,
    generation: u32,
    total_bytes: u64,
    written_bytes: u64,
    write_done: bool,
    tracker: CliffTracker,
}

impl Default for Slc {
    fn default() -> Self {
        Slc {
            disk: None,
            window_blocks: 0,
            cursor: 0,
            pass: 0,
            generation: 0,
            total_bytes: 0,
            written_bytes: 0,
            write_done: false,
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
        return Err(cfg("storage.slc runs with one worker (the drive's cache is shared)"));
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
        if disk.aborted {
            return Ok(empty);
        }
        if self.cursor == 0 {
            self.pass = self.pass.saturating_add(1);
            if self.pass == 1 {
                self.generation = disk.next_gen();
            }
        }
        let (start, end) = (self.cursor, (self.cursor + self.window_blocks).min(disk.blocks));
        let block = u64::from(disk.block);
        let write = self.pass == 1;
        let (stats, secs) = if write {
            let was_dirty = disk.gens_dirty;
            for b in start..end {
                disk.gens[b as usize] = self.generation;
                disk.mark_dirty(b);
            }
            disk.gens_dirty = true;
            let mut reqs = (start..end).map(|b| IoReq { kind: IoKind::Write, offset: b * block });
            let r = disk.run(&mut reqs, self.generation, ctx)?;
            if !r.0.cancelled {
                disk.gens_dirty = was_dirty;
            }
            self.written_bytes += r.0.bytes;
            r
        } else {
            if disk.gens_dirty {
                // An interrupted write pass left never-written blocks: nothing can be read back safely.
                return Ok(empty);
            }
            let mut reqs = (start..end).map(|b| IoReq { kind: IoKind::Read, offset: b * block });
            disk.run(&mut reqs, 0, ctx)?
        };
        let mibs = if secs > 0.0 { stats.bytes as f64 / MIB as f64 / secs } else { 0.0 };
        if write && !stats.cancelled && secs > 0.0 {
            self.tracker.push(start * block, mibs);
        }
        self.total_bytes += stats.bytes;
        self.cursor = if end >= disk.blocks { 0 } else { end };
        if write && self.cursor == 0 && !stats.cancelled && !disk.gens_dirty {
            self.write_done = true;
        }
        let mut extra = io_metrics(&stats, secs, disk.qd);
        let written_gib = self.written_bytes as f64 / GIB;
        extra.push(metric("window_mibs", "MiB/s", mibs));
        extra.push(metric("phase", "", if write { 1.0 } else { 2.0 }));
        extra.push(metric("pass", "", f64::from(self.pass)));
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
        // During the write pass only a 1-in-64 sample is re-read so the drive never idles long enough to fold its
        // cache between windows; the read-back passes verify the rest.
        let level = if self.pass <= 1 { VerifyLevel::Quick } else { level };
        match self.disk.as_mut() {
            Some(d) => d.verify(ctx, level),
            None => VerifyOutcome::Pass,
        }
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

    #[test]
    fn tampered_generation_fails_read_back_verify() {
        let ctx = WorkerCtx { worker_index: 121, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() };
        let mut w = Slc::default();
        let params = json!({ "file_mib": 64, "window_mib": 16, "block_kib": 1024, "qd": 4 });
        w.prepare(&ctx, &params).expect("prepare");
        for _ in 0..4 {
            w.run_iteration(&ctx).expect("write window");
            assert_eq!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Pass);
        }
        w.disk.as_mut().expect("disk").gens[2] += 1;
        let r = w.run_iteration(&ctx).expect("read-back window");
        assert_eq!(metric_of(&r, "phase"), 2.0);
        assert!(matches!(w.verify(&ctx, VerifyLevel::Full), VerifyOutcome::Fail { .. }));
    }
}
