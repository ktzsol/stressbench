//! `cpu.memory`: an application-style records pipeline on a private working set per worker, so the cores and RAM are
//! loaded together and every stage is checked.
//!
//! One iteration generates `records` records, runs a floating-point pass over them, sorts them by key, joins them
//! against a large hash table (two cold touches over the whole table and two hot touches over its first 1/64 per
//! record, each read, verified and written back), serialises them, compresses the result into an in-memory log and
//! decodes an older log entry to check it against the checksum stored when it was written.
//!
//! Setup (building the table and the log, the golden numeric results) happens in `prepare`, before the engine times
//! anything: the engine times only `run_iteration`, so setup never counts toward throughput.
//!
//! The working set is `size_mib` per worker: 3/4 or more table, at most 1/4 log (at most [`MAX_LOG_ENTRIES`] entries).
//! The scratch buffers for one iteration come on top of it and scale with `records` only.
use crate::common::{FOLD_INIT, fold, param_u64, worker_state, xorshift64star};
use crate::lz;
use serde_json::{Value, json};
use workload_api::{
    CONTRACT_VERSION, Descriptor, ErrorKind, IterationResult, Requirements, VerifyLevel, VerifyOutcome, WlError,
    Workload, WorkloadClass, WorkloadFactory, WorkerCtx,
};

const DEFAULT_SIZE_MIB: u64 = 256;
const MIN_SIZE_MIB: u64 = 16;
const MAX_SIZE_MIB: u64 = 16384;
const DEFAULT_RECORDS: u64 = 65536;
const MIN_RECORDS: u64 = 1024;
const MAX_RECORDS: u64 = 1_048_576;

// Changing any constant below, or any kernel in this file, changes the results: bump the descriptor version.
/// Table touches per record: the first two are cold (anywhere in the table), the last two hot (the first 1/HOT_DIV).
const TOUCHES: usize = 4;
const HOT_DIV: usize = 64;
/// Distinct payload index streams (and golden numeric results).
const SETS: usize = 8;
/// Distinct payload values.
const VOCAB: usize = 4096;
/// Bytes per serialised record.
const REC_RAW: usize = 24;
/// Smoothing passes of the numeric stage (even: the result ends in the same buffer it started in).
const SMOOTH_PASSES: usize = 4;
/// Evaluations of the numeric kernel per record.
const NUMERIC_ROUNDS: usize = 8;
const MAX_LOG_ENTRIES: usize = 64;
/// Room in a log entry on top of the worst case of the codec (see `entry_cap`).
const ENTRY_SLACK: usize = 64;

const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Factory for the CPU + Memory workload.
pub struct MemoryFactory;

impl WorkloadFactory for MemoryFactory {
    fn descriptor(&self) -> Descriptor {
        Descriptor {
            id: "cpu.memory".into(),
            version: "1.0.0".into(),
            class: WorkloadClass::Cpu,
            name: "CPU + Memory".into(),
            description: "Application-style data processing to stress the CPU and memory together.".into(),
            stresses: vec![
                "CPU cores".to_string(),
                "RAM".to_string(),
                "L2/L3 cache".to_string(),
                "integer and floating-point math".to_string(),
                "branch prediction".to_string(),
                "high heat".to_string(),
            ],
            params_schema: json!({
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "additionalProperties": false,
                "x-order": ["size_mib", "records"],
                "properties": {
                    "size_mib": {
                        "type": "integer", "minimum": MIN_SIZE_MIB, "maximum": MAX_SIZE_MIB,
                        "default": DEFAULT_SIZE_MIB,
                        "description": "Working set per thread in MiB"
                    },
                    "records": {
                        "type": "integer", "minimum": MIN_RECORDS, "maximum": MAX_RECORDS,
                        "default": DEFAULT_RECORDS,
                        "description": "Records per iteration"
                    }
                }
            }),
            default_params: json!({ "size_mib": DEFAULT_SIZE_MIB, "records": DEFAULT_RECORDS }),
            ops_unit: "records".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        }
    }

    fn create(&self) -> Box<dyn Workload> {
        Box::new(Memory::default())
    }

    fn preflight(&self, params: &Value, workers: u32) -> Result<(), WlError> {
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let size_mib = param_u64(params, "size_mib", DEFAULT_SIZE_MIB, MIN_SIZE_MIB, MAX_SIZE_MIB)?;
        match budget_shortfall(size_mib << 20, workers, platform::total_physical_memory()) {
            Some(msg) => Err(WlError::new(ErrorKind::Resource, msg)),
            None => Ok(()),
        }
    }
}

/// The splitmix64 finalizer.
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Maps a 64-bit hash onto `0..n` without a division.
fn reduce(h: u64, n: usize) -> usize {
    ((u128::from(h) * n as u128) >> 64) as usize
}

/// The key table slot `idx` must hold.
fn slot_key(idx: usize, salt: u64) -> u64 {
    mix64(idx as u64 ^ salt)
}

/// A slot value: a 32-bit check word derived from the key and the count (high half) and the count (low half).
fn pack(key: u64, count: u32) -> u64 {
    let tag = mix64(key ^ u64::from(count).wrapping_mul(GOLDEN_GAMMA)) >> 32;
    (tag << 32) | u64::from(count)
}

/// The slot touch `j` of a record with key `rec_key` lands on: anywhere in the table for the cold touches, in its first
/// `hot_n` slots for the hot ones.
fn touch_index(rec_key: u64, j: usize, n: usize, hot_n: usize) -> usize {
    let h = mix64(rec_key.wrapping_add((j as u64).wrapping_mul(GOLDEN_GAMMA)));
    if j < 2 { reduce(h, n) } else { reduce(h, hot_n) }
}

/// An amount of memory for the budget message: GiB with one decimal from 1 GiB up, else whole MiB (`round_up` makes
/// sure a small positive amount never prints as 0).
fn fmt_amount(bytes: u64, round_up: bool) -> String {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if bytes >= GIB {
        format!("{:.1} GiB", bytes as f64 / GIB as f64)
    } else if round_up {
        format!("{} MiB", bytes.div_ceil(MIB))
    } else {
        format!("{} MiB", bytes / MIB)
    }
}

/// The one rule of the memory budget: (need, limit, installed RAM) when the combined working sets of all workers
/// exceed 75% of physical memory, None when they fit or the physical memory is unknown. Deterministic on purpose:
/// available memory would race with workers preparing concurrently.
fn budget_overshoot(size_bytes: u64, workers: u32, total: Option<u64>) -> Option<(u64, u64, u64)> {
    let total = total?;
    let need = size_bytes.saturating_mul(u64::from(workers));
    let limit = total / 4 * 3;
    (need > limit).then_some((need, limit, total))
}

/// Reject runs whose combined working sets exceed 75% of physical memory. The wording of the message is matched by the
/// app's failure label (it parses the text): keep it stable.
fn check_budget(size_bytes: u64, workers: u32, total: Option<u64>) -> Result<(), WlError> {
    if let Some((need, limit, _)) = budget_overshoot(size_bytes, workers, total) {
        return Err(WlError::new(
            ErrorKind::Resource,
            format!(
                "Not enough memory: this run needs {}, {} more than the {} it may use (75% of RAM).",
                fmt_amount(need, false),
                fmt_amount(need - limit, true),
                fmt_amount(limit, false)
            ),
        ));
    }
    Ok(())
}

/// Why a run with `workers` workers of `size_bytes` each does not fit, naming the workers, the per-worker size, the
/// limit and the installed RAM; None when it fits. Used by the preflight, which has the settings in hand.
fn budget_shortfall(size_bytes: u64, workers: u32, total: Option<u64>) -> Option<String> {
    let (need, limit, total) = budget_overshoot(size_bytes, workers, total)?;
    Some(format!(
        "Not enough memory: this run needs {} ({workers} workers x {}), but it may use at most {} (75% of the {} of RAM \
         in this machine).",
        fmt_amount(need, false),
        fmt_amount(size_bytes, false),
        fmt_amount(limit, false),
        fmt_amount(total, false)
    ))
}

fn alloc<T: Clone>(len: usize, fill: T, what: &str) -> Result<Vec<T>, WlError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| WlError::new(ErrorKind::Resource, format!("{what} allocation failed: {e}")))?;
    v.resize(len, fill);
    Ok(v)
}

fn alloc_capacity<T>(cap: usize, what: &str) -> Result<Vec<T>, WlError> {
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|e| WlError::new(ErrorKind::Resource, format!("{what} allocation failed: {e}")))?;
    Ok(v)
}

/// One hash table slot. `val` = `pack(key, count)`: a check word in the high half, the touch count in the low half.
#[derive(Clone, Copy)]
#[repr(C)]
struct Slot {
    key: u64,
    val: u64,
}

#[derive(Clone, Copy)]
struct Rec {
    key: u64,
    payload: u64,
}

/// What the log keeps about one entry besides its bytes.
#[derive(Clone, Copy, Default)]
struct EntryMeta {
    comp_len: u32,
    raw_len: u32,
    checksum: u64,
    valid: bool,
}

struct State {
    /// The big random-access working set (3/4 or more of `size_mib`).
    table: Vec<Slot>,
    /// The in-memory log: `meta.len()` entries of `entry_cap` bytes.
    ring: Vec<u8>,
    meta: Vec<EntryMeta>,
    entry_cap: usize,
    recs: Vec<Rec>,
    vals: Vec<f64>,
    tmp: Vec<f64>,
    raw: Vec<u8>,
    comp: Vec<u8>,
    decoded: Vec<u8>,
    lz_table: Vec<u32>,
    vocab: Vec<u64>,
    golden: [u64; SETS],
    key_base: u64,
    pay_base: u64,
    table_salt: u64,
    hot_n: usize,
    n_records: usize,
    iter: u64,
    pending_errors: u64,
    first_detail: Option<String>,
    /// The last numeric digest, raw checksum and compressed length (for the known-answer test).
    last_numeric: u64,
    last_checksum: u64,
    last_comp_len: usize,
}

/// `out[j] = 0.25 * in[j-1] + 0.5 * in[j] + 0.25 * in[j+1]`, the end points copied.
fn smooth(inp: &[f64], out: &mut [f64]) {
    let last = inp.len() - 1;
    out[0] = inp[0];
    out[last] = inp[last];
    for (o, w) in out[1..last].iter_mut().zip(inp.windows(3)) {
        *o = 0.25 * w[0] + 0.5 * w[1] + 0.25 * w[2];
    }
}

fn checksum_words(bytes: &[u8]) -> u64 {
    bytes.as_chunks::<8>().0.iter().fold(FOLD_INIT, |acc, w| fold(acc, u64::from_le_bytes(*w)))
}

impl State {
    fn note(&mut self, errors: u64, detail: String) {
        self.pending_errors += errors;
        self.first_detail.get_or_insert(detail);
    }

    /// Fills `recs` for iteration `i`; returns the (sum, xor) checksum of the generated records.
    fn generate(&mut self, i: u64) -> (u64, u64) {
        let mut keys = mix64(self.key_base ^ i.wrapping_add(1).wrapping_mul(GOLDEN_GAMMA));
        if keys == 0 {
            keys = 0xA076_1D64_78BD_642F;
        }
        let set = (i % SETS as u64) + 1;
        let mut pays = mix64(self.pay_base ^ set.wrapping_mul(0xD1B5_4A32_D192_ED03));
        if pays == 0 {
            pays = 0xE703_7ED1_A0B4_28DB;
        }
        let (mut sum, mut xor) = (0u64, 0u64);
        for r in self.recs.iter_mut() {
            let key = xorshift64star(&mut keys);
            let payload = self.vocab[(xorshift64star(&mut pays) >> 20) as usize & (VOCAB - 1)];
            *r = Rec { key, payload };
            let w = key ^ payload.rotate_left(32);
            sum = sum.wrapping_add(w);
            xor ^= w;
        }
        (sum, xor)
    }

    /// The floating-point stage over `recs` in their current order; returns the digest of the result. Only + - * / and
    /// sqrt, so the result is bit-exact on every machine.
    fn numeric(&mut self) -> u64 {
        let scale = 1.0 / (1u64 << 53) as f64;
        for (j, (r, v)) in self.recs.iter().zip(self.vals.iter_mut()).enumerate() {
            let x0 = ((r.payload >> 11) as f64) * scale + (j as f64) * 1.0e-6;
            let mut acc = 0.0f64;
            for k in 0..NUMERIC_ROUNDS {
                let x = x0 + (k as f64) * 0.125;
                let y = ((x * 1.75 + 0.5) * x + 0.25) / (1.0 + x * x);
                acc += (y * y + x).sqrt();
            }
            *v = acc;
        }
        for pass in 0..SMOOTH_PASSES {
            if pass % 2 == 0 {
                smooth(&self.vals, &mut self.tmp);
            } else {
                smooth(&self.tmp, &mut self.vals);
            }
        }
        self.vals.iter().fold(FOLD_INIT, |acc, v| fold(acc, v.to_bits()))
    }

    /// One pass over the sorted records: order check, content checksum, table read-verify-write and serialisation into
    /// `raw`. `pre` is the (sum, xor) taken before the sort.
    fn join(&mut self, pre: (u64, u64)) {
        let n = self.table.len();
        let (hot_n, salt) = (self.hot_n, self.table_salt);
        let (mut sum, mut xor) = (0u64, 0u64);
        let mut prev = 0u64;
        let mut ordered = true;
        let mut bad = 0u64;
        let mut first: Option<String> = None;
        for (rec, out) in self.recs.iter().zip(self.raw.as_chunks_mut::<REC_RAW>().0) {
            ordered &= rec.key >= prev;
            prev = rec.key;
            let w = rec.key ^ rec.payload.rotate_left(32);
            sum = sum.wrapping_add(w);
            xor ^= w;
            let mut cnt = 0u64;
            for j in 0..TOUCHES {
                let idx = touch_index(rec.key, j, n, hot_n);
                let want = slot_key(idx, salt);
                let slot = &mut self.table[idx];
                let mut count = slot.val as u32;
                if slot.key != want || slot.val != pack(want, count) {
                    bad += 1;
                    if first.is_none() {
                        first = Some(format!("table entry {idx}: key {:#018x} value {:#018x}", slot.key, slot.val));
                    }
                    // The write below repairs the slot.
                    count = 0;
                }
                let new = count.wrapping_add(1);
                *slot = Slot { key: want, val: pack(want, new) };
                cnt += u64::from(new);
            }
            out[..8].copy_from_slice(&rec.key.to_le_bytes());
            out[8..16].copy_from_slice(&rec.payload.to_le_bytes());
            out[16..].copy_from_slice(&cnt.to_le_bytes());
        }
        if let Some(detail) = first {
            self.note(bad, detail);
        }
        if !ordered {
            self.note(1, "sort stage: output not ordered".into());
        }
        if (sum, xor) != pre {
            self.note(1, "sort stage: content changed".into());
        }
    }

    /// Compresses `raw` into log entry `i % entries`.
    fn log_write(&mut self, i: u64) -> Result<(), WlError> {
        let checksum = checksum_words(&self.raw);
        lz::compress(&self.raw, &mut self.comp, &mut self.lz_table);
        let comp_len = self.comp.len();
        if comp_len > self.entry_cap {
            return Err(WlError::new(
                ErrorKind::Internal,
                format!("cpu.memory: compressed entry of {comp_len} bytes exceeds its {} byte slot", self.entry_cap),
            ));
        }
        let w = (i % self.meta.len() as u64) as usize;
        self.ring[w * self.entry_cap..][..comp_len].copy_from_slice(&self.comp);
        self.meta[w] = EntryMeta { comp_len: comp_len as u32, raw_len: self.raw.len() as u32, checksum, valid: true };
        self.last_checksum = checksum;
        self.last_comp_len = comp_len;
        Ok(())
    }

    /// Decodes the log entry half a log behind the one just written and checks it against its stored checksum.
    fn log_read(&mut self, i: u64) {
        let entries = self.meta.len();
        let r = ((i % entries as u64) as usize + entries / 2) % entries;
        let meta = self.meta[r];
        if !meta.valid {
            return;
        }
        let stored = &self.ring[r * self.entry_cap..][..meta.comp_len as usize];
        match lz::decompress(stored, &mut self.decoded, meta.raw_len as usize) {
            Err(e) => self.note(1, format!("log entry {r}: {e}")),
            Ok(()) => {
                if checksum_words(&self.decoded) != meta.checksum {
                    self.note(1, format!("log entry {r}: checksum mismatch"));
                }
            }
        }
    }

    /// One full iteration: generate, numeric, sort, join and serialise, log write, log read.
    fn step(&mut self) -> Result<(), WlError> {
        let i = self.iter;
        let pre = self.generate(i);
        let digest = self.numeric();
        let want = self.golden[(i % SETS as u64) as usize];
        if digest != want {
            self.note(1, format!("numeric stage: digest {digest:#018x}, expected {want:#018x}"));
        }
        self.recs.sort_unstable_by_key(|r| r.key);
        self.join(pre);
        self.log_write(i)?;
        self.log_read(i);
        self.last_numeric = digest;
        self.iter = i.wrapping_add(1);
        Ok(())
    }
}

#[derive(Default)]
struct Memory {
    st: Option<State>,
}

impl Workload for Memory {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        self.st = None;
        if !params.is_object() {
            return Err(WlError::new(ErrorKind::Config, "params must be an object"));
        }
        let size_mib = param_u64(params, "size_mib", DEFAULT_SIZE_MIB, MIN_SIZE_MIB, MAX_SIZE_MIB)?;
        let records = param_u64(params, "records", DEFAULT_RECORDS, MIN_RECORDS, MAX_RECORDS)? as usize;

        let raw_len = records * REC_RAW;
        // The worst case of the codec is raw_len + raw_len / 128 + 8; this leaves twice that margin.
        let entry_cap = raw_len + raw_len / 64 + ENTRY_SLACK;
        let size_bytes = (size_mib << 20) as usize;
        let entries = (size_bytes / 4 / entry_cap).min(MAX_LOG_ENTRIES);
        if entries < 2 {
            return Err(WlError::new(
                ErrorKind::Config,
                format!(
                    "size_mib is too small for records: needs at least {} MiB",
                    (8 * entry_cap).div_ceil(1 << 20)
                ),
            ));
        }
        let ring_len = entries * entry_cap;
        let n = (size_bytes - ring_len) / size_of::<Slot>();
        let hot_n = (n / HOT_DIV).max(1);

        check_budget(size_mib << 20, ctx.worker_count, platform::total_physical_memory())?;

        let mut st = State {
            table: alloc(n, Slot { key: 0, val: 0 }, "cpu.memory table")?,
            ring: alloc(ring_len, 0u8, "cpu.memory log")?,
            meta: alloc(entries, EntryMeta::default(), "cpu.memory log index")?,
            entry_cap,
            recs: alloc(records, Rec { key: 0, payload: 0 }, "cpu.memory records")?,
            vals: alloc(records, 0.0f64, "cpu.memory numeric buffer")?,
            tmp: alloc(records, 0.0f64, "cpu.memory numeric buffer")?,
            raw: alloc(raw_len, 0u8, "cpu.memory serialise buffer")?,
            comp: alloc_capacity(entry_cap, "cpu.memory compress buffer")?,
            decoded: alloc_capacity(entry_cap, "cpu.memory decode buffer")?,
            lz_table: alloc(1 << lz::HASH_BITS, 0u32, "cpu.memory match table")?,
            vocab: alloc(VOCAB, 0u64, "cpu.memory vocabulary")?,
            golden: [0; SETS],
            key_base: worker_state(ctx, 0xC0DE_0000_0000_0001),
            pay_base: worker_state(ctx, 0xC0DE_0000_0000_0002),
            table_salt: worker_state(ctx, 0xC0DE_0000_0000_0003),
            hot_n,
            n_records: records,
            iter: 0,
            pending_errors: 0,
            first_detail: None,
            last_numeric: 0,
            last_checksum: 0,
            last_comp_len: 0,
        };
        let mut vocab_state = worker_state(ctx, 0xC0DE_0000_0000_0004);
        for v in st.vocab.iter_mut() {
            *v = xorshift64star(&mut vocab_state);
        }
        // Writing every slot also pre-faults the table.
        let salt = st.table_salt;
        for (idx, slot) in st.table.iter_mut().enumerate() {
            let key = slot_key(idx, salt);
            *slot = Slot { key, val: pack(key, 0) };
        }
        for s in 0..SETS {
            st.generate(s as u64);
            st.golden[s] = st.numeric();
        }
        // Fill the log so every entry is valid and the first timed iteration is already in steady state.
        for _ in 0..entries {
            if ctx.cancel.is_cancelled() {
                break;
            }
            st.step()?;
        }
        if st.pending_errors != 0 {
            let detail = st.first_detail.take().unwrap_or_default();
            return Err(WlError::new(
                ErrorKind::HardwareFault,
                format!("cpu.memory inconsistent during prepare: {detail}"),
            ));
        }
        self.st = Some(st);
        Ok(())
    }

    fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        let st = self
            .st
            .as_mut()
            .ok_or_else(|| WlError::new(ErrorKind::Internal, "run_iteration before prepare"))?;
        st.step()?;
        Ok(IterationResult { ops: st.n_records as u64, bytes: 0, extra: Vec::new() })
    }

    fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
        let Some(st) = self.st.as_mut() else { return VerifyOutcome::Pass };
        let out = if st.pending_errors == 0 {
            VerifyOutcome::Pass
        } else {
            VerifyOutcome::Fail {
                errors: st.pending_errors,
                detail: format!(
                    "cpu.memory: {} error(s); first: {}",
                    st.pending_errors,
                    st.first_detail.as_deref().unwrap_or("unknown")
                ),
            }
        };
        st.pending_errors = 0;
        st.first_detail = None;
        out
    }

    fn teardown(&mut self) {
        self.st = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use workload_api::CancelToken;

    fn ctx(worker: u32) -> WorkerCtx {
        WorkerCtx { worker_index: worker, worker_count: 2, seed: 0x5EED, cancel: CancelToken::new() }
    }

    fn small() -> Value {
        json!({ "size_mib": 16, "records": 1024 })
    }

    fn make(worker: u32) -> Memory {
        let mut w = Memory::default();
        w.prepare(&ctx(worker), &small()).expect("prepare");
        w
    }

    impl Memory {
        fn state(&mut self) -> &mut State {
            self.st.as_mut().expect("prepared")
        }

        fn state_digest(&self) -> u64 {
            let st = self.st.as_ref().expect("prepared");
            let mut acc = fold(FOLD_INIT, st.iter);
            acc = fold(acc, st.last_numeric);
            acc = fold(acc, st.last_checksum);
            fold(acc, st.last_comp_len as u64)
        }
    }

    impl State {
        /// The table slot the next iteration touches first: j = 0 of the smallest key it generates.
        fn first_slot_of_next_iteration(&mut self) -> usize {
            let i = self.iter;
            self.generate(i);
            self.recs.sort_unstable_by_key(|r| r.key);
            touch_index(self.recs[0].key, 0, self.table.len(), self.hot_n)
        }
    }

    fn run(w: &mut Memory, c: &WorkerCtx) {
        w.run_iteration(c).expect("iteration");
    }

    #[test]
    fn descriptor_is_sound() {
        let d = MemoryFactory.descriptor();
        assert_eq!(d.id, "cpu.memory");
        assert_eq!(d.ops_unit, "records");
        let validator = jsonschema::validator_for(&d.params_schema).expect("schema");
        let errs: Vec<String> = validator.iter_errors(&d.default_params).map(|e| e.to_string()).collect();
        assert!(errs.is_empty(), "{}", errs.join("; "));
        let mut order: Vec<String> = d.params_schema["x-order"]
            .as_array()
            .expect("x-order")
            .iter()
            .map(|k| k.as_str().expect("string").to_string())
            .collect();
        order.sort();
        let mut props: Vec<String> = d.params_schema["properties"].as_object().expect("props").keys().cloned().collect();
        props.sort();
        assert_eq!(order, props);
        assert!(d.params_schema.get("x-variant").is_none());
    }

    #[test]
    fn iteration_then_verify_passes() {
        let mut w = make(0);
        let c = ctx(0);
        let r = w.run_iteration(&c).expect("iteration");
        assert_eq!(r.ops, 1024);
        assert_eq!(r.bytes, 0);
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        for _ in 0..50 {
            run(&mut w, &c);
        }
        assert_eq!(w.verify(&c, VerifyLevel::Quick), VerifyOutcome::Pass);
    }

    fn digest_after_three(worker: u32) -> u64 {
        let mut w = make(worker);
        let c = ctx(worker);
        for _ in 0..3 {
            run(&mut w, &c);
        }
        w.state_digest()
    }

    #[test]
    fn same_seed_same_results() {
        assert_eq!(digest_after_three(0), digest_after_three(0));
    }

    #[test]
    fn different_worker_different_results() {
        assert_ne!(digest_after_three(0), digest_after_three(1));
    }

    #[test]
    fn kat_v1() {
        // Changing this value means the workload changed: bump the descriptor version.
        assert_eq!(digest_after_three(0), 12_051_306_242_450_665_774);
    }

    #[test]
    fn table_bit_flip_is_detected() {
        for flip_key in [false, true] {
            let mut w = make(0);
            let c = ctx(0);
            run(&mut w, &c);
            let st = w.state();
            let idx = st.first_slot_of_next_iteration();
            if flip_key {
                st.table[idx].key ^= 1 << 17;
            } else {
                st.table[idx].val ^= 1 << 40;
            }
            run(&mut w, &c);
            match w.verify(&c, VerifyLevel::Full) {
                VerifyOutcome::Fail { errors, detail } => {
                    assert_eq!(errors, 1, "{detail}");
                    assert!(detail.contains("table entry"), "{detail}");
                }
                VerifyOutcome::Pass => panic!("flip of slot {idx} (key: {flip_key}) went undetected"),
            }
            run(&mut w, &c);
            assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "slot was not repaired");
        }
    }

    #[test]
    fn log_bit_flip_is_detected() {
        let mut w = make(0);
        let c = ctx(0);
        run(&mut w, &c);
        let st = w.state();
        let entries = st.meta.len();
        let r = ((st.iter % entries as u64) as usize + entries / 2) % entries;
        let mid = r * st.entry_cap + st.meta[r].comp_len as usize / 2;
        st.ring[mid] ^= 0x10;
        run(&mut w, &c);
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert!(errors >= 1);
                assert!(detail.contains("log entry"), "{detail}");
            }
            VerifyOutcome::Pass => panic!("log flip went undetected"),
        }
        run(&mut w, &c);
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn numeric_fault_is_detected() {
        let mut w = make(0);
        let c = ctx(0);
        run(&mut w, &c);
        let set = (w.state().iter % SETS as u64) as usize;
        w.state().golden[set] ^= 1 << 9;
        run(&mut w, &c);
        match w.verify(&c, VerifyLevel::Full) {
            VerifyOutcome::Fail { errors, detail } => {
                assert_eq!(errors, 1);
                assert!(detail.contains("numeric stage"), "{detail}");
            }
            VerifyOutcome::Pass => panic!("numeric fault went undetected"),
        }
        w.state().golden[set] ^= 1 << 9;
        run(&mut w, &c);
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn errors_are_sticky_until_verify() {
        let mut w = make(0);
        let c = ctx(0);
        run(&mut w, &c);
        let set = (w.state().iter % SETS as u64) as usize;
        w.state().golden[set] ^= 1;
        run(&mut w, &c);
        w.state().golden[set] ^= 1; // restore
        run(&mut w, &c);
        run(&mut w, &c);
        assert!(matches!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Fail { errors, .. } if errors >= 1));
        run(&mut w, &c);
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }

    #[test]
    fn budget_message_and_limits() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let e = check_budget(256 * MIB, 32, Some(8 * GIB)).expect_err("over budget");
        assert_eq!(e.kind, ErrorKind::Resource);
        assert_eq!(
            e.message,
            "Not enough memory: this run needs 8.0 GiB, 2.0 GiB more than the 6.0 GiB it may use (75% of RAM)."
        );
        // Exactly at the limit is fine: 24 x 256 MiB = 6 GiB.
        assert!(check_budget(256 * MIB, 24, Some(8 * GIB)).is_ok());
        assert!(check_budget(256 * MIB, 25, Some(8 * GIB)).is_err());
        assert!(check_budget(256 * MIB, 4096, None).is_ok());
        let e = check_budget(256 * MIB, 3, Some(800 * MIB)).expect_err("sub-GiB");
        assert_eq!(
            e.message,
            "Not enough memory: this run needs 768 MiB, 168 MiB more than the 600 MiB it may use (75% of RAM)."
        );
        // A tiny overshoot never prints 0 MiB.
        let e = check_budget(4 * MIB + 1, 1, Some(4 * MIB)).expect_err("tiny");
        assert!(e.message.contains(", 2 MiB more than the 3 MiB"), "{}", e.message);
    }

    #[test]
    fn budget_shortfall_names_workers_size_limit_and_installed_ram() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;
        let msg = budget_shortfall(256 * MIB, 32, Some(8 * GIB)).expect("over budget");
        assert_eq!(
            msg,
            "Not enough memory: this run needs 8.0 GiB (32 workers x 256 MiB), but it may use at most 6.0 GiB (75% of the \
             8.0 GiB of RAM in this machine)."
        );
        for part in [
            fmt_amount(256 * 32 * MIB, false),
            "32 workers x 256 MiB".to_string(),
            fmt_amount(6 * GIB, false),
            fmt_amount(8 * GIB, false),
        ] {
            assert!(msg.contains(&part), "{part}: {msg}");
        }
        // Exactly at the limit (24 x 256 MiB = 6 GiB) and with unknown physical memory there is no shortfall.
        assert_eq!(budget_shortfall(256 * MIB, 24, Some(8 * GIB)), None);
        assert!(budget_shortfall(256 * MIB, 25, Some(8 * GIB)).is_some());
        assert_eq!(budget_shortfall(256 * MIB, 4096, None), None);
    }

    #[test]
    fn too_small_working_set_is_config() {
        let mut w = Memory::default();
        let e = w.prepare(&ctx(0), &json!({ "size_mib": 16, "records": 1_048_576 })).expect_err("too small");
        assert_eq!(e.kind, ErrorKind::Config);
        assert!(e.message.contains("size_mib is too small"), "{}", e.message);
    }

    #[test]
    fn bad_params_rejected() {
        let mut w = Memory::default();
        for p in [json!(3), json!({ "size_mib": 8 }), json!({ "records": 100 }), json!({ "records": "x" })] {
            let e = w.prepare(&ctx(0), &p).expect_err("bad params");
            assert_eq!(e.kind, ErrorKind::Config, "{p}");
        }
    }

    #[test]
    fn run_before_prepare_is_internal() {
        let mut w = Memory::default();
        let e = w.run_iteration(&ctx(0)).expect_err("not prepared");
        assert_eq!(e.kind, ErrorKind::Internal);
    }

    /// Every logical processor running a worker at the defaults, started together:
    /// `cargo test -p workloads-cpu --release -- --ignored perf_default_all_threads --nocapture`.
    #[test]
    #[ignore]
    fn perf_default_all_threads() {
        use std::sync::Barrier;
        use std::time::Instant;
        const ITERS: u32 = 100;
        let n = std::thread::available_parallelism().map_or(1, |n| n.get());
        let params = MemoryFactory.descriptor().default_params;
        if let Err(e) = check_budget(DEFAULT_SIZE_MIB << 20, n as u32, platform::total_physical_memory()) {
            println!("skipped: {}", e.message);
            return;
        }
        let cancel = CancelToken::new();
        // The workers and this thread start the timed part together.
        let start = Barrier::new(n + 1);
        let mut timed = Instant::now();
        let results: Vec<(f64, f64)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..n)
                .map(|worker| {
                    let (params, cancel, start) = (&params, cancel.clone(), &start);
                    s.spawn(move || {
                        let c = WorkerCtx { worker_index: worker as u32, worker_count: n as u32, seed: 0x5EED, cancel };
                        let mut w = Memory::default();
                        let t = Instant::now();
                        w.prepare(&c, params).expect("prepare");
                        let prepare_ms = t.elapsed().as_secs_f64() * 1e3;
                        start.wait();
                        let t = Instant::now();
                        for _ in 0..ITERS {
                            run(&mut w, &c);
                        }
                        let per_iter_ms = t.elapsed().as_secs_f64() * 1e3 / f64::from(ITERS);
                        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass, "worker {worker}");
                        (prepare_ms, per_iter_ms)
                    })
                })
                .collect();
            start.wait();
            timed = Instant::now();
            handles.into_iter().map(|h| h.join().expect("worker panicked")).collect()
        });
        let wall = timed.elapsed().as_secs_f64();
        let slowest_prepare = results.iter().map(|r| r.0).fold(0.0, f64::max);
        let per_iter: Vec<f64> = results.iter().map(|r| r.1).collect();
        let (min, max) = (per_iter.iter().copied().fold(f64::MAX, f64::min), per_iter.iter().copied().fold(0.0, f64::max));
        let mean = per_iter.iter().sum::<f64>() / n as f64;
        println!("workers: {n}, working set {:.1} GiB in total", (n as u64 * DEFAULT_SIZE_MIB) as f64 / 1024.0);
        println!("slowest prepare: {slowest_prepare:.0} ms");
        println!("ms/iteration per worker: min {min:.2} / mean {mean:.2} / max {max:.2}");
        println!(
            "total: {:.3e} records/s ({n} workers x {ITERS} iterations x {DEFAULT_RECORDS} records in {wall:.2} s)",
            n as f64 * f64::from(ITERS) * DEFAULT_RECORDS as f64 / wall
        );
    }

    /// One worker at the defaults: `cargo test -p workloads-cpu --release -- --ignored perf_default --nocapture`.
    #[test]
    #[ignore]
    fn perf_default() {
        use std::time::{Duration, Instant};
        let c = WorkerCtx { worker_index: 0, worker_count: 1, seed: 0x5EED, cancel: CancelToken::new() };
        let params = MemoryFactory.descriptor().default_params;
        let mut w = Memory::default();
        let t = Instant::now();
        w.prepare(&c, &params).expect("prepare");
        println!("prepare: {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        let iters = 50u32;
        let t = Instant::now();
        for _ in 0..iters {
            run(&mut w, &c);
        }
        println!("run_iteration: {:.2} ms/iteration (mean of {iters})", t.elapsed().as_secs_f64() * 1e3 / f64::from(iters));
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
        // The stages timed one by one, the same calls `step` makes.
        let st = w.state();
        let mut spent = [Duration::ZERO; 6];
        for _ in 0..iters {
            let i = st.iter;
            let t = Instant::now();
            let pre = st.generate(i);
            spent[0] += t.elapsed();
            let t = Instant::now();
            st.numeric();
            spent[1] += t.elapsed();
            let t = Instant::now();
            st.recs.sort_unstable_by_key(|r| r.key);
            spent[2] += t.elapsed();
            let t = Instant::now();
            st.join(pre);
            spent[3] += t.elapsed();
            let t = Instant::now();
            st.log_write(i).expect("log write");
            spent[4] += t.elapsed();
            let t = Instant::now();
            st.log_read(i);
            spent[5] += t.elapsed();
            st.iter = i + 1;
        }
        let total: Duration = spent.iter().sum();
        for (name, d) in ["generate", "numeric", "sort", "join+serialise", "compress", "decompress"].iter().zip(spent) {
            println!(
                "  {name:<15} {:.2} ms/iteration ({:.0}%)",
                d.as_secs_f64() * 1e3 / f64::from(iters),
                100.0 * d.as_secs_f64() / total.as_secs_f64()
            );
        }
        println!(
            "log entry: {} of {} bytes ({:.1}% of raw), {} entries, table {} slots",
            st.last_comp_len,
            st.raw.len(),
            100.0 * st.last_comp_len as f64 / st.raw.len() as f64,
            st.meta.len(),
            st.table.len()
        );
        assert_eq!(w.verify(&c, VerifyLevel::Full), VerifyOutcome::Pass);
    }
}
