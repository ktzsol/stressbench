//! CPU topology via GetLogicalProcessorInformationEx.
use crate::{LogicalProcessor, PlatformError};
use serde::{Deserialize, Serialize};
use windows::Win32::System::SystemInformation::{
    GetLogicalProcessorInformationEx, RelationAll, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
};

/// Processor group info.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GroupInfo {
    /// Group index.
    pub index: u16,
    /// Active logical processors in the group.
    pub active_lps: u32,
}

/// One physical core.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Core {
    /// Core id (0..n in LP order).
    pub id: u32,
    /// Efficiency class (higher = more performant).
    pub efficiency_class: u8,
    /// Whether the core has SMT siblings.
    pub smt: bool,
    /// Logical processors of the core, sorted.
    pub lps: Vec<LogicalProcessor>,
    /// Id of the L3 cache domain containing the core's first LP.
    pub l3: Option<u32>,
}

/// One cache instance (data/unified, levels 2 and 3 only).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CacheDomain {
    /// Domain id.
    pub id: u32,
    /// Cache level (2 or 3).
    pub level: u8,
    /// Size in bytes.
    pub size_bytes: u64,
    /// Logical processors sharing this cache, sorted.
    pub lps: Vec<LogicalProcessor>,
}

/// Detected CPU topology.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Topology {
    /// Processor groups.
    pub groups: Vec<GroupInfo>,
    /// Physical cores.
    pub cores: Vec<Core>,
    /// Cache domains.
    pub caches: Vec<CacheDomain>,
}

/// Cache type of a raw record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheKind {
    /// Unified.
    Unified,
    /// Instruction.
    Instruction,
    /// Data.
    Data,
    /// Trace.
    Trace,
}

/// A parsed OS record, input of [`build_topology`].
#[derive(Debug, Clone)]
pub enum RawRecord {
    /// Processor groups.
    Group {
        /// Active LP count of each group.
        active_lps: Vec<u32>,
    },
    /// One core.
    Core {
        /// PROCESSOR_RELATIONSHIP flags (bit 0 = SMT).
        flags: u8,
        /// Efficiency class.
        efficiency_class: u8,
        /// (group, mask) pairs.
        masks: Vec<(u16, u64)>,
    },
    /// One cache instance.
    Cache {
        /// Level.
        level: u8,
        /// Kind.
        kind: CacheKind,
        /// Size in bytes.
        size: u32,
        /// (group, mask) pairs.
        masks: Vec<(u16, u64)>,
    },
}

fn lps_of(masks: &[(u16, u64)]) -> Vec<LogicalProcessor> {
    let mut out = Vec::new();
    for &(group, mask) in masks {
        for bit in 0..64u8 {
            if mask & (1u64 << bit) != 0 {
                out.push(LogicalProcessor { group, number: bit });
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

/// Build a [`Topology`] from parsed records.
pub fn build_topology(records: &[RawRecord]) -> Topology {
    let mut t = Topology::default();
    let mut cores: Vec<Core> = Vec::new();
    let mut caches: Vec<CacheDomain> = Vec::new();
    for r in records {
        match r {
            RawRecord::Group { active_lps } => {
                if t.groups.is_empty() {
                    t.groups = active_lps
                        .iter()
                        .enumerate()
                        .map(|(i, &n)| GroupInfo { index: u16::try_from(i).unwrap_or(u16::MAX), active_lps: n })
                        .collect();
                }
            }
            RawRecord::Core { flags, efficiency_class, masks } => {
                let lps = lps_of(masks);
                if lps.is_empty() {
                    continue;
                }
                cores.push(Core {
                    id: 0,
                    efficiency_class: *efficiency_class,
                    smt: flags & 1 != 0 || lps.len() > 1,
                    lps,
                    l3: None,
                });
            }
            RawRecord::Cache { level, kind, size, masks } => {
                if !matches!(level, 2 | 3) || !matches!(kind, CacheKind::Unified | CacheKind::Data) {
                    continue;
                }
                let lps = lps_of(masks);
                if lps.is_empty() {
                    continue;
                }
                caches.push(CacheDomain { id: 0, level: *level, size_bytes: u64::from(*size), lps });
            }
        }
    }
    cores.sort_by_key(|c| c.lps[0]);
    for (i, c) in cores.iter_mut().enumerate() {
        c.id = u32::try_from(i).unwrap_or(u32::MAX);
    }
    caches.sort_by_key(|c| (c.level, c.lps[0]));
    for (i, c) in caches.iter_mut().enumerate() {
        c.id = u32::try_from(i).unwrap_or(u32::MAX);
    }
    for core in &mut cores {
        let first = core.lps[0];
        core.l3 = caches.iter().find(|c| c.level == 3 && c.lps.contains(&first)).map(|c| c.id);
    }
    t.cores = cores;
    t.caches = caches;
    t
}

const REL_CORE: u32 = 0;
const REL_CACHE: u32 = 2;
const REL_GROUP: u32 = 4;
/// Size of the fixed SLPI_EX header (Relationship + Size).
const HEADER: usize = 8;
const GROUP_AFFINITY_SIZE: usize = 16;

fn malformed(what: &str) -> PlatformError {
    PlatformError::Win32 { call: "GetLogicalProcessorInformationEx", msg: format!("malformed: {what}") }
}

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off.checked_add(2)?)?.try_into().ok()?))
}
fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off.checked_add(4)?)?.try_into().ok()?))
}
fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off.checked_add(8)?)?.try_into().ok()?))
}

/// Read `count` GROUP_AFFINITY entries starting at `off` within a record.
fn read_masks(rec: &[u8], off: usize, count: usize) -> Result<Vec<(u16, u64)>, PlatformError> {
    let mut v = Vec::with_capacity(count.min(64));
    for i in 0..count {
        let o = off + i * GROUP_AFFINITY_SIZE;
        let mask = rd_u64(rec, o).ok_or_else(|| malformed("group mask"))?;
        let group = rd_u16(rec, o + 8).ok_or_else(|| malformed("group mask"))?;
        v.push((group, mask));
    }
    Ok(v)
}

/// Walk a GLPIEX(RelationAll) buffer into raw records. Never reads past `buf`.
fn parse_records(buf: &[u8]) -> Result<Vec<RawRecord>, PlatformError> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off < buf.len() {
        let rel = rd_u32(buf, off).ok_or_else(|| malformed("record header"))?;
        let size = rd_u32(buf, off + 4).ok_or_else(|| malformed("record header"))? as usize;
        if size < HEADER || off.checked_add(size).is_none_or(|end| end > buf.len()) {
            return Err(malformed("record size"));
        }
        let rec = &buf[off..off + size];
        match rel {
            REL_CORE => {
                // PROCESSOR_RELATIONSHIP: Flags@8 Eff@9 Reserved[20] GroupCount@30 GroupMask@32
                let flags = *rec.get(8).ok_or_else(|| malformed("core"))?;
                let eff = *rec.get(9).ok_or_else(|| malformed("core"))?;
                let gc = usize::from(rd_u16(rec, 30).ok_or_else(|| malformed("core"))?).max(1);
                out.push(RawRecord::Core { flags, efficiency_class: eff, masks: read_masks(rec, 32, gc)? });
            }
            REL_CACHE => {
                // CACHE_RELATIONSHIP: Level@8 Assoc@9 Line@10 Size@12 Type@16 Reserved[18] GroupCount@38 Masks@40
                let level = *rec.get(8).ok_or_else(|| malformed("cache"))?;
                let size = rd_u32(rec, 12).ok_or_else(|| malformed("cache"))?;
                let kind = match rd_u32(rec, 16).ok_or_else(|| malformed("cache"))? {
                    0 => CacheKind::Unified,
                    1 => CacheKind::Instruction,
                    2 => CacheKind::Data,
                    _ => CacheKind::Trace,
                };
                let gc = usize::from(rd_u16(rec, 38).ok_or_else(|| malformed("cache"))?).max(1);
                out.push(RawRecord::Cache { level, kind, size, masks: read_masks(rec, 40, gc)? });
            }
            REL_GROUP => {
                // GROUP_RELATIONSHIP: Max@8 Active@10 Reserved[20] GroupInfo[]@32, 48 bytes each (ActiveProcessorCount @+1)
                let active = usize::from(rd_u16(rec, 10).ok_or_else(|| malformed("group"))?);
                let mut v = Vec::with_capacity(active.min(64));
                for i in 0..active {
                    let n = *rec.get(32 + i * 48 + 1).ok_or_else(|| malformed("group info"))?;
                    v.push(u32::from(n));
                }
                out.push(RawRecord::Group { active_lps: v });
            }
            _ => {} // NumaNode, Package, Die, Module, NumaNodeEx, unknown
        }
        off += size;
    }
    Ok(out)
}

impl Topology {
    /// Detect the topology of this machine.
    pub fn detect() -> Result<Topology, PlatformError> {
        let mut len = 0u32;
        // SAFETY: a None buffer with a valid length pointer is the documented size query.
        let first = unsafe { GetLogicalProcessorInformationEx(RelationAll, None, &mut len) };
        if first.is_ok() || len == 0 {
            return Err(PlatformError::Win32 {
                call: "GetLogicalProcessorInformationEx",
                msg: "size query did not report a buffer length".into(),
            });
        }
        let mut words = vec![0u64; (len as usize).div_ceil(8)];
        let mut len2 = u32::try_from(words.len() * 8).unwrap_or(u32::MAX);
        // SAFETY: the buffer is 8-byte aligned and at least `len2` bytes long; `len2` is a valid length pointer.
        unsafe {
            GetLogicalProcessorInformationEx(
                RelationAll,
                Some(words.as_mut_ptr().cast::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>()),
                &mut len2,
            )
        }
        .map_err(|e| PlatformError::win32("GetLogicalProcessorInformationEx", e))?;
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let used = (len2 as usize).min(bytes.len());
        Ok(build_topology(&parse_records(&bytes[..used])?))
    }

    /// Total logical processors across all cores.
    pub fn logical_count(&self) -> usize {
        self.cores.iter().map(|c| c.lps.len()).sum()
    }

    /// First LP of every core in core order, then the second LP of every SMT core, and so on.
    pub fn physical_first_order(&self) -> Vec<LogicalProcessor> {
        let depth = self.cores.iter().map(|c| c.lps.len()).max().unwrap_or(0);
        let mut out = Vec::with_capacity(self.logical_count());
        for k in 0..depth {
            out.extend(self.cores.iter().filter_map(|c| c.lps.get(k).copied()));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lp(n: u8) -> LogicalProcessor {
        LogicalProcessor { group: 0, number: n }
    }

    fn layout(smt: bool) -> Vec<RawRecord> {
        let mut r = vec![RawRecord::Group { active_lps: vec![if smt { 8 } else { 4 }] }];
        // Deliberately out of order.
        for k in [2u8, 0, 3, 1] {
            let (flags, mask) = if smt { (1, 0b11u64 << (2 * k)) } else { (0, 1u64 << k) };
            r.push(RawRecord::Core { flags, efficiency_class: 0, masks: vec![(0, mask)] });
        }
        let per_ccd = if smt { 4 } else { 2 };
        // CCD0: cores 0,1 (32 MiB), CCD1: cores 2,3 (96 MiB)
        r.push(RawRecord::Cache { level: 3, kind: CacheKind::Unified, size: 96 << 20, masks: vec![(0, ((1u64 << per_ccd) - 1) << per_ccd)] });
        r.push(RawRecord::Cache { level: 3, kind: CacheKind::Unified, size: 32 << 20, masks: vec![(0, (1u64 << per_ccd) - 1)] });
        r.push(RawRecord::Cache { level: 1, kind: CacheKind::Data, size: 48 << 10, masks: vec![(0, 1)] });
        r.push(RawRecord::Cache { level: 3, kind: CacheKind::Instruction, size: 1, masks: vec![(0, 1)] });
        r
    }

    #[test]
    fn smt_two_ccd_layout() {
        let t = build_topology(&layout(true));
        assert_eq!(t.groups, vec![GroupInfo { index: 0, active_lps: 8 }]);
        assert_eq!(t.cores.len(), 4);
        for (k, c) in t.cores.iter().enumerate() {
            assert_eq!(c.id as usize, k);
            assert!(c.smt);
            assert_eq!(c.lps, vec![lp(2 * k as u8), lp(2 * k as u8 + 1)]);
        }
        assert_eq!(t.caches.len(), 2);
        assert_eq!(t.caches[0].size_bytes, 32 << 20);
        assert_eq!(t.caches[1].size_bytes, 96 << 20);
        assert_eq!(t.cores.iter().map(|c| c.l3).collect::<Vec<_>>(), vec![Some(0), Some(0), Some(1), Some(1)]);
        assert_eq!(t.logical_count(), 8);
        let order: Vec<u8> = t.physical_first_order().iter().map(|l| l.number).collect();
        assert_eq!(order, vec![0, 2, 4, 6, 1, 3, 5, 7]);
    }

    #[test]
    fn non_smt_layout() {
        let t = build_topology(&layout(false));
        assert_eq!(t.cores.len(), 4);
        assert!(t.cores.iter().all(|c| !c.smt && c.lps.len() == 1));
        let order: Vec<u8> = t.physical_first_order().iter().map(|l| l.number).collect();
        assert_eq!(order, vec![0, 1, 2, 3]);
        assert_eq!(t.cores[3].l3, Some(1));
    }

    #[test]
    fn parse_rejects_malformed() {
        assert!(parse_records(&[0u8; 4]).is_err());
        // size field smaller than header
        let mut b = vec![0u8; 16];
        b[4] = 4;
        assert!(parse_records(&b).is_err());
        // size past the end
        let mut b = vec![0u8; 16];
        b[4] = 64;
        assert!(parse_records(&b).is_err());
        // truncated core record
        let mut b = vec![0u8; 16];
        b[4] = 16;
        assert!(parse_records(&b).is_err());
        assert!(parse_records(&[]).expect("empty ok").is_empty());
    }
}
