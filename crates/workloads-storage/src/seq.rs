//! `storage.seq`: sequential full-file passes of unbuffered reads or writes at a fixed queue depth.
use crate::common::{
    Common, DEFAULT_FILE_MIB, Disk, SchemaSpec, check_sizes, io_metrics, parse_common, param_str, schema,
};
use platform::{IoKind, IoReq};
use serde_json::Value;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError, Workload,
    WorkloadClass, WorkloadFactory, WorkerCtx,
};

const SPEC: SchemaSpec = SchemaSpec { kernels: &["read", "write"], qd_default: 8, block_default: 1024, block_max: 65536,
    file_mib_default: DEFAULT_FILE_MIB };

/// Factory for the sequential storage workload.
pub struct SeqFactory;

impl WorkloadFactory for SeqFactory {
    fn descriptor(&self) -> Descriptor {
        let (params_schema, default_params) = schema(&SPEC, Value::Null);
        Descriptor {
            id: "storage.seq".into(),
            version: "0.1.0".into(),
            class: WorkloadClass::Storage,
            name: "Sequential storage I/O".into(),
            description: format!(
                "File-based unbuffered sequential I/O: each iteration is one pass over the whole test file in block_kib blocks at \
                 queue depth qd, read or write. Every 4 KiB chunk carries a header (file offset + write generation + seed) so \
                 misdirected, lost and stale writes are detected, plus a payload checked unless check=header. The prefill writes \
                 the whole file at the start of every bench repeat (prepare runs per repeat). file_mib (default {DEFAULT_FILE_MIB}) \
                 is PER WORKER: threads > 1 multiplies disk use and writes (the engine defaults storage to 1 worker). Writes consume \
                 drive endurance (file_mib per pass). The test file is deleted on close. Write verification re-reads the blocks \
                 written since the last verify; the read-back may be served from the drive's own cache."
            ),
            params_schema,
            default_params,
            ops_unit: "MiB".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Seq::default())
    }
}

#[derive(Default)]
struct Seq {
    disk: Option<Disk>,
    write: bool,
}

fn parse(params: &Value) -> Result<(Common, bool), WlError> {
    let c = parse_common(params, &SPEC)?;
    let write = param_str(params, "kernel", "read", SPEC.kernels)? == "write";
    check_sizes(&c, u64::from(c.qd))?;
    Ok((c, write))
}

impl Workload for Seq {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let (c, write) = parse(params)?;
        self.disk = None;
        self.disk = Some(Disk::open(ctx, &c, true)?);
        self.write = write;
        Ok(())
    }

    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let write = self.write;
        let disk = self.disk.as_mut().ok_or_else(|| WlError::new(ErrorKind::Resource, "file not prepared"))?;
        if disk.aborted {
            return Ok(IterationResult { ops: 0, bytes: 0, extra: vec![] });
        }
        let was_dirty = disk.gens_dirty;
        let (kind, generation) = if write {
            let g = disk.next_gen();
            // The generation is the same for the whole pass, so the table can be set up front; a cancelled or failed
            // pass leaves it untrusted (gens_dirty).
            disk.gens.fill(g);
            disk.mark_all_dirty();
            disk.gens_dirty = true;
            (IoKind::Write, g)
        } else {
            (IoKind::Read, 0)
        };
        let block = u64::from(disk.block);
        let mut reqs = (0..disk.blocks).map(|b| IoReq { kind, offset: b * block });
        let (stats, secs) = disk.run(&mut reqs, generation, ctx)?;
        if write && !stats.cancelled {
            disk.gens_dirty = was_dirty;
        }
        let mut extra = io_metrics(&stats, secs, disk.qd);
        extra.extend(disk.health.sample());
        Ok(IterationResult {
            ops: stats.bytes >> 20,
            bytes: stats.bytes,
            extra,
        })
    }

    fn verify(&mut self, ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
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
