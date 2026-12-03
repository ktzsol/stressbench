//! Kernel-WHEA/Operational event 42 decoding.
//!
//! Event 42 carries one `WHEA_EVENT_LOG_ENTRY` in its `RawData`: a fixed 32-byte header (`WhLg` signature) followed by an
//! entry-specific payload. The WHEA internals log boot/config bookkeeping there, but also error conditions that never reach
//! WHEA-Logger (page/row offlining, poison, recovery attempts, corrected-error storms). Pure parsing, platform independent.
use super::whea::{WheaParseError, parse_num};
use super::{HwComponent, HwError, HwErrorOrigin, HwSeverity};

/// Event Log channel carrying the WHEA event log entries.
pub const KERNEL_WHEA_CHANNEL: &str = "Microsoft-Windows-Kernel-WHEA/Operational";
/// XPath selecting Kernel-WHEA event 42.
pub const KERNEL_WHEA_XPATH: &str = "*[System[Provider[@Name='Microsoft-Windows-Kernel-WHEA'] and (EventID=42)]]";

/// WheaEventLogEntryIdCmcSwitchToPolling.
pub const ID_CMC_SWITCH_TO_POLLING: u32 = 0x8000_0003;
/// WheaEventLogEntryIdDroppedCorrectedError.
pub const ID_DROPPED_CORRECTED_ERROR: u32 = 0x8000_0004;
/// WheaEventLogEntryIdPFAMemoryOfflined.
pub const ID_PFA_MEMORY_OFFLINED: u32 = 0x8000_0006;
/// WheaEventLogEntryIdAttemptErrorRecovery.
pub const ID_ATTEMPT_ERROR_RECOVERY: u32 = 0x8000_000E;
/// WheaEventLogEntryIdMcaFoundErrorInBank.
pub const ID_MCA_FOUND_ERROR_IN_BANK: u32 = 0x8000_000F;
/// WheaEventLogEntryIdMcaStuckErrorCheck.
pub const ID_MCA_STUCK_ERROR_CHECK: u32 = 0x8000_0010;
/// WheaEventLogEntryIdClearedPoison.
pub const ID_CLEARED_POISON: u32 = 0x8000_0012;
/// WheaEventLogEntryIdCmciRestart.
pub const ID_CMCI_RESTART: u32 = 0x8000_001B;
/// WheaEventLogEntryIdAzccRootBusPoisonSet.
pub const ID_AZCC_ROOT_BUS_POISON_SET: u32 = 0x8000_002E;
/// WheaEventLogEntryIdPageOfflineDone.
pub const ID_PAGE_OFFLINE_DONE: u32 = 0x8000_0032;
/// WheaEventLogEntryIdBadPageLimitReached.
pub const ID_BAD_PAGE_LIMIT_REACHED: u32 = 0x8000_0034;
/// WheaEventLogEntryIdSrarDetail.
pub const ID_SRAR_DETAIL: u32 = 0x8000_0035;
/// WheaEventLogEntryIdPcieDpcError.
pub const ID_PCIE_DPC_ERROR: u32 = 0x8000_004C;
/// WheaEventLogEntryIdRowFailure.
pub const ID_ROW_FAILURE: u32 = 0x8000_0057;

/// Size of the fixed WHEA_EVENT_LOG_ENTRY_HEADER.
const HEADER_LEN: usize = 32;
/// MCi_STATUS.UC (uncorrected) bit.
const MCI_STATUS_UC: u64 = 1 << 61;

/// WHEA_EVENT_LOG_ENTRY_ID values (not contiguous; mirrors ntddk.h). Ids absent here (0x3A-0x3F, 0x58-0x5F, > 0x61) have
/// unverified values and decode as "Unknown".
pub(crate) const NAMES: &[(u32, &str)] = &[
    (0x8000_0001, "CmcPollingTimeout"),
    (0x8000_0002, "WheaInit"),
    (0x8000_0003, "CmcSwitchToPolling"),
    (0x8000_0004, "DroppedCorrectedError"),
    (0x8000_0005, "StartedReportHwError"),
    (0x8000_0006, "PFAMemoryOfflined"),
    (0x8000_0007, "PFAMemoryRemoveMonitor"),
    (0x8000_0008, "PFAMemoryPolicy"),
    (0x8000_0009, "PshedInjectError"),
    (0x8000_000A, "OscCapabilities"),
    (0x8000_000B, "PshedPluginRegister"),
    (0x8000_000C, "AddRemoveErrorSource"),
    (0x8000_000D, "WorkQueueItem"),
    (0x8000_000E, "AttemptErrorRecovery"),
    (0x8000_000F, "McaFoundErrorInBank"),
    (0x8000_0010, "McaStuckErrorCheck"),
    (0x8000_0011, "McaErrorCleared"),
    (0x8000_0012, "ClearedPoison"),
    (0x8000_0013, "ProcessEINJ"),
    (0x8000_0014, "ProcessHEST"),
    (0x8000_0015, "CreateGenericRecord"),
    (0x8000_0016, "ErrorRecord"),
    (0x8000_0017, "ErrorRecordLimit"),
    (0x8000_0018, "AerNotGrantedToOs"),
    (0x8000_0019, "ErrSrcArrayInvalid"),
    (0x8000_001A, "AcpiTimeOut"),
    (0x8000_001B, "CmciRestart"),
    (0x8000_001C, "CmciFinalRestart"),
    (0x8000_001D, "EtwOverFlow"),
    (0x8000_001E, "AzccRootBusSearchErr"),
    (0x8000_001F, "AzccRootBusList"),
    (0x8000_0020, "ErrSrcInvalid"),
    (0x8000_0021, "GenericErrMemMap"),
    (0x8000_0022, "PshedCallbackCollision"),
    (0x8000_0023, "SELBugCheckProgress"),
    (0x8000_0024, "PshedPluginLoad"),
    (0x8000_0025, "PshedPluginUnload"),
    (0x8000_0026, "PshedPluginSupported"),
    (0x8000_0027, "DeviceDriver"),
    (0x8000_0028, "CmciImplPresent"),
    (0x8000_0029, "CmciInitError"),
    (0x8000_002A, "SELBugCheckRecovery"),
    (0x8000_002B, "DrvErrSrcInvalid"),
    (0x8000_002C, "DrvHandleBusy"),
    (0x8000_002D, "WheaHeartbeat"),
    (0x8000_002E, "AzccRootBusPoisonSet"),
    (0x8000_002F, "SELBugCheckInfo"),
    (0x8000_0030, "ErrDimmInfoMismatch"),
    (0x8000_0031, "eDpcEnabled"),
    (0x8000_0032, "PageOfflineDone"),
    (0x8000_0033, "PageOfflinePendMax"),
    (0x8000_0034, "BadPageLimitReached"),
    (0x8000_0035, "SrarDetail"),
    (0x8000_0036, "EarlyError"),
    (0x8000_0037, "PcieOverrideInfo"),
    (0x8000_0038, "ReadPcieOverridesErr"),
    (0x8000_0039, "PcieConfigInfo"),
    (0x8000_0040, "PcieSummaryFailed"),
    (0x8000_0041, "ThrottleRegCorrupt"),
    (0x8000_0042, "ThrottleAddErrSrcFailed"),
    (0x8000_0043, "ThrottleRegDataIgnored"),
    (0x8000_0044, "EnableKeyNotifFailed"),
    (0x8000_0045, "KeyNotificationFailed"),
    (0x8000_0046, "PcieRemoveDevice"),
    (0x8000_0047, "PcieAddDevice"),
    (0x8000_0048, "PcieSpuriousErrSource"),
    (0x8000_0049, "MemoryAddDevice"),
    (0x8000_004A, "MemoryRemoveDevice"),
    (0x8000_004B, "MemorySummaryFailed"),
    (0x8000_004C, "PcieDpcError"),
    (0x8000_004D, "CpuBusesInitFailed"),
    (0x8000_004E, "PshedPluginInitFailed"),
    (0x8000_004F, "FailedAddToDefectList"),
    (0x8000_0050, "DefectListFull"),
    (0x8000_0051, "DefectListUEFIVarFailed"),
    (0x8000_0052, "DefectListCorrupt"),
    (0x8000_0053, "BadHestNotifyData"),
    (0x8000_0054, "SrasTableNotFound"),
    (0x8000_0055, "SrasTableError"),
    (0x8000_0056, "SrasTableEntries"),
    (0x8000_0057, "RowFailure"),
    (0x8000_0060, "CpusFrozen"),
    (0x8000_0061, "CpusFrozenNoCrashDump"),
    (0x8004_0010, "PshedPiTraceLog"),
];

/// Name of a WHEA_EVENT_LOG_ENTRY_ID ("McaFoundErrorInBank"), None outside the known table.
pub fn entry_id_name(id: u32) -> Option<&'static str> {
    NAMES.iter().find(|(i, _)| *i == id).map(|(_, n)| *n)
}

/// Decoded fixed 32-byte WHEA_EVENT_LOG_ENTRY_HEADER.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryHeader {
    /// Header version.
    pub version: u32,
    /// Total entry length in bytes (header + payload).
    pub length: u32,
    /// Entry type.
    pub entry_type: u32,
    /// Owner tag (four ASCII bytes, little-endian).
    pub owner_tag: u32,
    /// WHEA_EVENT_LOG_ENTRY_ID.
    pub id: u32,
    /// Flags.
    pub flags: u32,
    /// Payload length in bytes.
    pub payload_length: u32,
}

fn u8_at(p: &[u8], off: usize) -> Option<u8> {
    p.get(off).copied()
}

fn u16_at(p: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(p.get(off..off.checked_add(2)?)?.try_into().ok()?))
}

fn u32_at(p: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(p.get(off..off.checked_add(4)?)?.try_into().ok()?))
}

fn u64_at(p: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(p.get(off..off.checked_add(8)?)?.try_into().ok()?))
}

/// Parse the header of a raw entry: None when shorter than 32 bytes or the signature is not b"WhLg".
pub fn parse_header(raw: &[u8]) -> Option<EntryHeader> {
    if raw.len() < HEADER_LEN || &raw[..4] != b"WhLg" {
        return None;
    }
    Some(EntryHeader {
        version: u32_at(raw, 4)?,
        length: u32_at(raw, 8)?,
        entry_type: u32_at(raw, 12)?,
        owner_tag: u32_at(raw, 16)?,
        id: u32_at(raw, 20)?,
        flags: u32_at(raw, 24)?,
        payload_length: u32_at(raw, 28)?,
    })
}

/// Decode an uppercase/lowercase hex string with no separators; None on odd length or a non-hex char.
pub fn decode_hex(s: &str) -> Option<Vec<u8>> {
    let b = s.as_bytes();
    if !b.len().is_multiple_of(2) {
        return None;
    }
    let nib = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    b.chunks(2).map(|c| Some(nib(c[0])? << 4 | nib(c[1])?)).collect()
}

/// Fields lifted into the HwError.
#[derive(Debug, Default)]
struct Fields {
    bank: Option<u32>,
    mci_status: Option<u64>,
    error_type: Option<u32>,
}

fn kv(parts: &mut Vec<String>, key: &str, v: Option<impl std::fmt::Display>) {
    if let Some(v) = v {
        parts.push(format!("{key}={v}"));
    }
}

fn mca_severity(status: Option<u64>) -> HwSeverity {
    if status.is_some_and(|s| s & MCI_STATUS_UC != 0) { HwSeverity::Uncorrected } else { HwSeverity::Info }
}

/// Severity, component, decoded detail parts and lifted fields of one entry. `p` is the raw entry truncated to its Length
/// (empty when the header is unusable); `payload_len` further bounds the readable payload. Offsets are absolute in the raw
/// entry (header = 32 bytes); the WHEAP_* payload structs are packed(1).
///
/// Conservative by design: boot/config/bookkeeping entries are Info; corrected MCA bank hits (0x0F/0x10 without the UC
/// bit) are Info because WHEA-Logger 19 already reports them (avoids double counting); severity never comes from the
/// event Level or the entry Type. PCIe entries are reported as Pcie, which never fails a run.
fn classify(id: u32, p: &[u8], payload_len: u32) -> (HwSeverity, HwComponent, Vec<String>, Fields) {
    let p = &p[..p.len().min(HEADER_LEN.saturating_add(payload_len as usize))];
    let mut parts = Vec::new();
    let mut f = Fields::default();
    let hex = |v: Option<u64>| v.map(|v| format!("{v:#x}"));
    let (severity, component) = match id {
        ID_MCA_FOUND_ERROR_IN_BANK | ID_MCA_STUCK_ERROR_CHECK => {
            f.bank = u32_at(p, 36);
            f.mci_status = u64_at(p, 40);
            kv(&mut parts, "ep", u32_at(p, 32));
            kv(&mut parts, "bank", f.bank);
            kv(&mut parts, "status", f.mci_status.map(|s| format!("{s:#018x}")));
            if id == ID_MCA_FOUND_ERROR_IN_BANK {
                f.error_type = u32_at(p, 48);
                kv(&mut parts, "error_type", f.error_type);
            }
            (mca_severity(f.mci_status), HwComponent::ProcessorCore)
        }
        ID_DROPPED_CORRECTED_ERROR => {
            let source_type = u32_at(p, 32);
            kv(&mut parts, "source_type", source_type);
            kv(&mut parts, "source_id", u32_at(p, 36));
            (HwSeverity::Corrected, if source_type == Some(4) { HwComponent::Pcie } else { HwComponent::Generic })
        }
        ID_PFA_MEMORY_OFFLINED => {
            kv(&mut parts, "decision", u32_at(p, 32));
            kv(&mut parts, "immediate", u8_at(p, 36));
            kv(&mut parts, "page", hex(u32_at(p, 37).map(u64::from)));
            (HwSeverity::Corrected, HwComponent::Memory)
        }
        ID_PAGE_OFFLINE_DONE | ID_ROW_FAILURE | ID_BAD_PAGE_LIMIT_REACHED => (HwSeverity::Corrected, HwComponent::Memory),
        ID_CLEARED_POISON => {
            kv(&mut parts, "addr", hex(u64_at(p, 32)));
            (HwSeverity::Uncorrected, HwComponent::Memory)
        }
        ID_SRAR_DETAIL => (HwSeverity::Uncorrected, HwComponent::Generic),
        ID_ATTEMPT_ERROR_RECOVERY => {
            let record_severity = u32_at(p, 44);
            kv(&mut parts, "record_severity", record_severity);
            kv(&mut parts, "arch", u8_at(p, 160));
            kv(&mut parts, "pshed", u8_at(p, 161));
            kv(&mut parts, "status", u32_at(p, 162).map(|s| format!("{s:#010x}")));
            (if record_severity == Some(1) { HwSeverity::Fatal } else { HwSeverity::Uncorrected }, HwComponent::Generic)
        }
        ID_CMC_SWITCH_TO_POLLING => (HwSeverity::Corrected, HwComponent::ProcessorCore),
        ID_PCIE_DPC_ERROR => {
            kv(&mut parts, "err_type", u32_at(p, 32));
            if let (Some(bus), Some(dev), Some(func)) = (u32_at(p, 36), u32_at(p, 40), u32_at(p, 44)) {
                parts.push(format!("bdf={bus:02x}:{dev:02x}.{func}"));
            }
            if let (Some(dev), Some(ven)) = (u16_at(p, 48), u16_at(p, 50)) {
                parts.push(format!("ven_dev={ven:04x}:{dev:04x}"));
            }
            (HwSeverity::Uncorrected, HwComponent::Pcie)
        }
        ID_AZCC_ROOT_BUS_POISON_SET => (HwSeverity::Uncorrected, HwComponent::Pcie),
        ID_CMCI_RESTART => {
            kv(&mut parts, "attempts", u32_at(p, 32));
            kv(&mut parts, "max_attempts", u32_at(p, 36));
            kv(&mut parts, "max_errors_found", u32_at(p, 40));
            kv(&mut parts, "max_errors", u32_at(p, 44));
            (HwSeverity::Info, HwComponent::Other)
        }
        _ => (HwSeverity::Info, HwComponent::Other),
    };
    (severity, component, parts, f)
}

/// Owner tag as ASCII when all four bytes are printable, else hex.
fn owner_text(owner: u32) -> String {
    let b = owner.to_le_bytes();
    if b.iter().all(|c| (0x20..=0x7E).contains(c)) { b.iter().map(|&c| c as char).collect() } else { format!("{owner:#010x}") }
}

/// Parse one rendered Kernel-WHEA event 42. Elements are matched by local name; the provider is not checked.
pub fn parse_kernel_whea_xml(xml: &str) -> Result<HwError, WheaParseError> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| WheaParseError::Xml(e.to_string()))?;
    let el = |name: &str| doc.descendants().find(|n| n.is_element() && n.tag_name().name() == name);
    let event_id = el("EventID")
        .and_then(|n| n.text())
        .and_then(parse_num)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(WheaParseError::NoEventId)?;
    let record_id = el("EventRecordID").and_then(|n| n.text()).and_then(parse_num);
    let time_created = el("TimeCreated").and_then(|n| n.attribute("SystemTime")).map(str::to_string);
    let mut ev = HwError {
        origin: HwErrorOrigin::KernelWhea,
        severity: HwSeverity::Info,
        component: HwComponent::Other,
        event_id: Some(event_id),
        record_id,
        time_created,
        apic_id: None,
        lp: None,
        bank: None,
        mci_status: None,
        mci_addr: None,
        mci_misc: None,
        error_type: None,
        mca_ipid: None,
        mci_synd: None,
        entry_id: None,
        preexisting: false,
        detail: format!("Kernel-WHEA {event_id}"),
    };
    if event_id != 42 {
        return Ok(ev);
    }

    let data = |name: &str| {
        doc.descendants()
            .filter(|n| n.is_element() && n.tag_name().name() == "Data")
            .find(|n| n.attribute("Name") == Some(name))
            .and_then(|n| n.text())
    };
    let data32 = |name: &str| data(name).and_then(parse_num).and_then(|v| u32::try_from(v).ok());
    let raw = data("RawData").and_then(|s| decode_hex(s.trim()));
    let header = raw.as_deref().and_then(parse_header);
    let data_id = data32("Id");
    let entry_id = header.map(|h| h.id).or(data_id);
    let owner = header.map(|h| h.owner_tag).or_else(|| data32("Owner"));
    let entry_type = header.map(|h| h.entry_type).or_else(|| data32("Type")).unwrap_or(0);
    let id_mismatch = header.is_some_and(|h| data_id.is_some_and(|d| d != h.id));

    let (severity, component, parts, fields) = match (header, raw.as_deref()) {
        (Some(h), Some(r)) => classify(h.id, &r[..r.len().min(h.length as usize)], h.payload_length),
        _ => classify(entry_id.unwrap_or(0), &[], 0),
    };
    let id_text = entry_id.map_or_else(|| "?".to_string(), |i| format!("{i:#010x}"));
    let name = entry_id.and_then(entry_id_name).unwrap_or("Unknown");
    let mut detail = format!("KWHEA 42 {id_text} {name} {severity:?} {component:?}");
    if let Some(o) = owner {
        detail.push_str(&format!(" owner={}", owner_text(o)));
    }
    for part in &parts {
        detail.push(' ');
        detail.push_str(part);
    }
    if entry_type != 0 {
        detail.push_str(&format!(" type={entry_type}"));
    }
    if id_mismatch {
        detail.push_str(" id_mismatch");
    }
    if header.is_none() {
        detail.push_str(" raw=invalid");
    }
    ev.severity = severity;
    ev.component = component;
    ev.bank = fields.bank;
    ev.mci_status = fields.mci_status;
    ev.error_type = fields.error_type;
    ev.entry_id = entry_id;
    ev.detail = detail;
    Ok(ev)
}

/// The newest `max` Kernel-WHEA event 42 entries, newest first.
#[cfg(windows)]
pub fn recent_events(max: usize) -> Result<Vec<Result<HwError, WheaParseError>>, platform::PlatformError> {
    Ok(platform::query_xml(KERNEL_WHEA_CHANNEL, KERNEL_WHEA_XPATH, max, true)?.iter().map(|x| parse_kernel_whea_xml(x)).collect())
}
