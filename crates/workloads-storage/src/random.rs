//! `storage.random`: random-offset unbuffered reads / writes / mixed at a fixed queue depth.
use crate::common::{
    Common, DEFAULT_FILE_MIB, Disk, SchemaSpec, check_sizes, io_metrics, param_str, param_u64, parse_common, schema,
    worker_state, xorshift64star,
};
use platform::{IoKind, IoReq};
use serde_json::{Value, json};
use std::collections::HashSet;
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError, Workload,
    WorkloadClass, WorkloadFactory, WorkerCtx,
};

const SPEC: SchemaSpec =
    SchemaSpec { kernels: &["read", "write", "mixed"], qd_default: 32, block_default: 4, block_max: 1024, file_mib_default: DEFAULT_FILE_MIB };
const DEFAULT_OPS: u64 = 65536;
const MAX_OPS: u64 = 10_000_000;
const DEFAULT_READ_PCT: u64 = 70;
const RNG_SALT: u64 = 0x5354_0000_0000_0002;
const WRITE_BIT: u64 = 1 << 63;

/// Factory for the random storage workload.
pub struct RandomFactory;

impl WorkloadFactory for RandomFactory {
    fn descriptor(&self) -> Descriptor {
        let extra = json!({
            "ops": { "type": "integer", "minimum": 1, "maximum": MAX_OPS, "default": DEFAULT_OPS, "description": "I/Os per iteration" },
            "read_pct": {
                "type": "integer", "minimum": 0, "maximum": 100, "default": DEFAULT_READ_PCT,
                "description": "percentage of reads for kernel=mixed"
            }
        });
        let (params_schema, default_params) = schema(&SPEC, extra);
        Descriptor {
            id: "storage.random".into(),
            version: "0.1.0".into(),
            class: WorkloadClass::Storage,
            name: "Random storage I/O".into(),
            description: format!(
                "File-based unbuffered random I/O: each iteration issues ops block-sized reads and/or writes at random aligned \
                 offsets of the test file at queue depth qd (kernel read, write or mixed with read_pct). Every 4 KiB chunk carries \
                 a header (file offset + write generation + seed) so misdirected, lost and stale writes are detected, plus a \
                 payload checked unless check=header. To keep results race-free an iteration draws its writes first and reads only \
                 from blocks not written in that iteration (a read that cannot find such a block in 8 draws is dropped, so the \
                 reported op count can be lower than ops in mixed mode). The prefill writes the whole file at the start of every \
                 bench repeat (prepare runs per repeat). file_mib (default {DEFAULT_FILE_MIB}) is PER WORKER: threads > 1 multiplies \
                 disk use and writes (the engine defaults storage to 1 worker). Writes consume drive endurance. The test file is \
                 deleted on close. Write verification re-reads the blocks written since the last verify; the read-back may be \
                 served from the drive's own cache."
            ),
            params_schema,
            default_params,
            ops_unit: "IO".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Random::default())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Kernel {
    #[default]
    Read,
    Write,
    Mixed,
}

#[derive(Default)]
struct Random {
    disk: Option<Disk>,
    kernel: Kernel,
    ops: u64,
    read_pct: u64,
    rng: u64,
}

fn parse(params: &Value) -> Result<(Common, Kernel, u64, u64), WlError> {
    let c = parse_common(params, &SPEC)?;
    let kernel = match param_str(params, "kernel", "read", SPEC.kernels)? {
        "write" => Kernel::Write,
        "mixed" => Kernel::Mixed,
        _ => Kernel::Read,
    };
    let ops = param_u64(params, "ops", DEFAULT_OPS, 1, MAX_OPS)?;
    let read_pct = param_u64(params, "read_pct", DEFAULT_READ_PCT, 0, 100)?;
    check_sizes(&c, 1)?;
    Ok((c, kernel, ops, read_pct))
}

impl Random {
    /// The iteration's request list, packed as block index | WRITE_BIT. Writes are drawn first; reads avoid every block
    /// written in this iteration.
    fn plan(&mut self, blocks: u64) -> Vec<u64> {
        let (ops, kernel, read_pct) = (self.ops, self.kernel, self.read_pct);
        let rng = &mut self.rng;
        let kinds: Vec<bool> = (0..ops)
            .map(|_| match kernel {
                Kernel::Read => false,
                Kernel::Write => true,
                Kernel::Mixed => xorshift64star(rng) % 100 >= read_pct,
            })
            .collect();
        let mut written = HashSet::new();
        let mut list: Vec<u64> = Vec::with_capacity(kinds.len());
        for &w in &kinds {
            if w {
                let b = xorshift64star(rng) % blocks;
                written.insert(b);
                list.push(b | WRITE_BIT);
            } else {
                list.push(0);
            }
        }
        let mut out = Vec::with_capacity(list.len());
        for (slot, &w) in list.iter().zip(&kinds) {
            if w {
                out.push(*slot);
                continue;
            }
            for _ in 0..8 {
                let b = xorshift64star(rng) % blocks;
                if !written.contains(&b) {
                    out.push(b);
                    break;
                }
            }
        }
        out
    }
}

impl Workload for Random {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let (c, kernel, ops, read_pct) = parse(params)?;
        self.disk = None;
        self.disk = Some(Disk::open(ctx, &c, true)?);
        self.kernel = kernel;
        self.ops = ops;
        self.read_pct = read_pct;
        self.rng = worker_state(ctx, RNG_SALT);
        Ok(())
    }

    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let Some(blocks) = self.disk.as_ref().map(|d| d.blocks) else {
            return Err(WlError::new(ErrorKind::Resource, "file not prepared"));
        };
        if self.disk.as_ref().is_some_and(|d| d.aborted) {
            return Ok(IterationResult { ops: 0, bytes: 0, extra: vec![] });
        }
        let plan = self.plan(blocks);
        let writes = self.kernel != Kernel::Read;
        let disk = self.disk.as_mut().expect("checked above");
        let generation = if writes { disk.next_gen() } else { 0 };
        let was_dirty = disk.gens_dirty;
        if writes {
            for &p in plan.iter().filter(|&&p| p & WRITE_BIT != 0) {
                let b = p & !WRITE_BIT;
                disk.gens[b as usize] = generation;
                disk.mark_dirty(b);
            }
            disk.gens_dirty = true;
        }
        let block = u64::from(disk.block);
        let mut reqs = plan.iter().map(|&p| {
            let kind = if p & WRITE_BIT != 0 { IoKind::Write } else { IoKind::Read };
            IoReq { kind, offset: (p & !WRITE_BIT) * block }
        });
        let (stats, secs) = disk.run(&mut reqs, generation, ctx)?;
        if writes && !stats.cancelled {
            disk.gens_dirty = was_dirty;
        }
        let mut extra = io_metrics(&stats, secs, disk.qd);
        extra.extend(disk.health.sample());
        Ok(IterationResult {
            ops: stats.reads + stats.writes,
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
