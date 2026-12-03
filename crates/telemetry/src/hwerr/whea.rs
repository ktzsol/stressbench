//! WHEA-Logger event parsing and the Event Log subscription source.
use super::kernel_whea::{ID_MCA_FOUND_ERROR_IN_BANK, ID_MCA_STUCK_ERROR_CHECK};
use super::mca::{BankKinds, McaBankKind};
use super::{HwComponent, HwError, HwErrorOrigin, HwSeverity};

/// XPath selecting WHEA-Logger events.
pub const WHEA_XPATH: &str = "*[System[Provider[@Name='Microsoft-Windows-WHEA-Logger']]]";

/// Event XML parse failures.
#[derive(Debug, thiserror::Error)]
pub enum WheaParseError {
    /// The XML is malformed.
    #[error("xml: {0}")]
    Xml(String),
    /// No usable EventID element.
    #[error("missing EventID")]
    NoEventId,
}

/// Component class of a WHEA-Logger EventID.
pub fn component_of(event_id: u32) -> HwComponent {
    match event_id {
        18 | 19 | 28 | 29 => HwComponent::ProcessorCore,
        20 | 21 => HwComponent::Northbridge,
        22 | 23 | 46..=49 => HwComponent::Memory,
        16 | 17 => HwComponent::Pcie,
        24..=27 | 42..=45 => HwComponent::Pci,
        1..=3 | 40 | 41 => HwComponent::Generic,
        _ => HwComponent::Other,
    }
}

/// Event Level to severity: 1/2 fatal, 3 corrected, otherwise informational.
pub fn severity_of_level(level: u32) -> HwSeverity {
    match level {
        1 | 2 => HwSeverity::Fatal,
        3 => HwSeverity::Corrected,
        _ => HwSeverity::Info,
    }
}

/// Parse a decimal or `0x` hexadecimal number.
pub(crate) fn parse_num(s: &str) -> Option<u64> {
    let t = s.trim();
    match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => t.parse().ok(),
    }
}

/// Parse one rendered WHEA-Logger event. Elements are matched by local name; the provider is not checked.
pub fn parse_event_xml(xml: &str) -> Result<HwError, WheaParseError> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| WheaParseError::Xml(e.to_string()))?;
    let el = |name: &str| doc.descendants().find(|n| n.is_element() && n.tag_name().name() == name);
    let event_id = el("EventID")
        .and_then(|n| n.text())
        .and_then(parse_num)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or(WheaParseError::NoEventId)?;
    let level = el("Level").and_then(|n| n.text()).and_then(parse_num).and_then(|v| u32::try_from(v).ok()).unwrap_or(0);
    let record_id = el("EventRecordID").and_then(|n| n.text()).and_then(parse_num);
    let time_created = el("TimeCreated").and_then(|n| n.attribute("SystemTime")).map(str::to_string);

    let data = |names: &[&str]| -> Option<u64> {
        doc.descendants()
            .filter(|n| n.is_element() && n.tag_name().name() == "Data")
            .find(|n| n.attribute("Name").is_some_and(|a| names.contains(&a)))
            .and_then(|n| n.text())
            .and_then(parse_num)
    };
    let data32 = |names: &[&str]| data(names).and_then(|v| u32::try_from(v).ok());

    let severity = severity_of_level(level);
    let component = component_of(event_id);
    let apic_id = data32(&["ApicId"]);
    let bank = data32(&["MCABank", "Bank"]);
    let mci_status = data(&["MciStat", "MciStatus"]);
    let mci_addr = data(&["MciAddr"]);
    let mci_misc = data(&["MciMisc"]);
    let error_type = data32(&["ErrorType"]);

    let mut detail = format!("WHEA {event_id} {severity:?} {component:?}");
    if let Some(a) = apic_id {
        detail.push_str(&format!(" apic={a}"));
    }
    if let Some(b) = bank {
        detail.push_str(&format!(" bank={b}"));
    }
    if let Some(s) = mci_status {
        detail.push_str(&format!(" status={s:#018x}"));
    }
    if let Some(a) = mci_addr {
        detail.push_str(&format!(" addr={a:#x}"));
    }
    Ok(HwError {
        origin: HwErrorOrigin::Whea,
        severity,
        component,
        event_id: Some(event_id),
        record_id,
        time_created,
        apic_id,
        lp: None,
        bank,
        mci_status,
        mci_addr,
        mci_misc,
        error_type,
        mca_ipid: None,
        mci_synd: None,
        entry_id: None,
        preexisting: false,
        detail,
    })
}

/// Reclassify a machine-check event whose bank is a UMC bank as a memory error: WHEA-Logger 18/19 and Kernel-WHEA entries
/// 0x8000000F (McaFoundErrorInBank) / 0x80000010 (McaStuckErrorCheck).
///
/// WHEA's MCABank is assumed to be the SMCA bank index (unverified live; no memory error available on the dev box).
/// The exact (lp, bank) entry wins; without an LP (or when that LP lacks the bank) the kind all LPs agree on for the
/// bank is used. Other kinds leave the EventID-based component unchanged.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn apply_bank_kind(ev: &mut HwError, kinds: &BankKinds) {
    let is_mce = match ev.origin {
        HwErrorOrigin::Whea => matches!(ev.event_id, Some(18 | 19)),
        HwErrorOrigin::KernelWhea => {
            matches!(ev.entry_id, Some(ID_MCA_FOUND_ERROR_IN_BANK | ID_MCA_STUCK_ERROR_CHECK))
        }
        HwErrorOrigin::Mca => false,
    };
    if !is_mce {
        return;
    }
    let Some(bank) = ev.bank else { return };
    let ipid = ev.lp.and_then(|lp| kinds.get(lp, bank)).filter(|i| i.kind != McaBankKind::Unknown).or_else(|| kinds.bank_kind(bank));
    if let Some(i) = ipid.filter(|i| i.kind == McaBankKind::Umc) {
        ev.component = HwComponent::Memory;
        ev.mca_ipid = Some(i.raw);
        ev.detail.push_str(" [UMC]");
    }
}

#[cfg(windows)]
pub use win::{WheaSource, recent_events};

#[cfg(windows)]
mod win {
    use super::{WHEA_XPATH, WheaParseError, apply_bank_kind, parse_event_xml};
    use crate::hwerr::kernel_whea::{KERNEL_WHEA_CHANNEL, KERNEL_WHEA_XPATH, parse_kernel_whea_xml};
    use crate::hwerr::mca::BankKinds;
    use crate::hwerr::{HwComponent, HwError, HwErrorOrigin, HwErrorSource, HwSeverity};
    use platform::{EventSubscription, LogicalProcessor};
    use std::collections::HashMap;

    /// Subscriptions to the System log filtered to WHEA-Logger and to Kernel-WHEA/Operational event 42.
    pub struct WheaSource {
        sub: EventSubscription,
        kernel: Option<EventSubscription>,
        kernel_note: Option<HwError>,
        apic_to_lp: HashMap<u32, LogicalProcessor>,
        reported_err: bool,
        reported_kernel_err: bool,
        kinds: BankKinds,
    }

    impl WheaSource {
        /// Subscribe to future WHEA-Logger events and Kernel-WHEA event 42. A missing Kernel-WHEA channel does not fail
        /// the start: the source continues with WHEA-Logger only and reports one informational note.
        pub fn start() -> Result<Self, platform::PlatformError> {
            let sub = EventSubscription::subscribe("System", WHEA_XPATH)?;
            let (kernel, kernel_note) = match EventSubscription::subscribe(KERNEL_WHEA_CHANNEL, KERNEL_WHEA_XPATH) {
                Ok(k) => (Some(k), None),
                Err(e) => {
                    let msg = format!("Kernel-WHEA/Operational subscription unavailable: {e}");
                    (None, Some(note(HwSeverity::Info, msg)))
                }
            };
            let apic_to_lp = platform::Topology::detect()
                .ok()
                .map(|t| t.cores.iter().flat_map(|c| c.lps.clone()).collect::<Vec<_>>())
                .and_then(|lps| platform::apic_ids(&lps).ok())
                .map(|v| v.into_iter().map(|(lp, id)| (id, lp)).collect())
                .unwrap_or_default();
            Ok(Self { sub, kernel, kernel_note, apic_to_lp, reported_err: false, reported_kernel_err: false, kinds: BankKinds::default() })
        }

        /// Bank kinds from the MCA poller, used to classify UMC machine-check events as memory errors.
        pub fn set_bank_kinds(&mut self, kinds: BankKinds) {
            self.kinds = kinds;
        }
    }

    fn note(severity: HwSeverity, detail: String) -> HwError {
        HwError {
            origin: HwErrorOrigin::Whea,
            severity,
            component: HwComponent::Other,
            event_id: None,
            record_id: None,
            time_created: None,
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
            detail,
        }
    }

    impl HwErrorSource for WheaSource {
        fn name(&self) -> &str {
            "whea"
        }

        fn poll(&mut self) -> Vec<HwError> {
            let mut out: Vec<HwError> = self.kernel_note.take().into_iter().collect();
            match self.sub.drain(256) {
                Ok(xmls) => {
                    for x in &xmls {
                        out.push(match parse_event_xml(x) {
                            Ok(mut ev) => {
                                ev.lp = ev.apic_id.and_then(|a| self.apic_to_lp.get(&a).copied());
                                apply_bank_kind(&mut ev, &self.kinds);
                                ev
                            }
                            Err(e) => {
                                let head: String = x.chars().take(160).collect();
                                note(HwSeverity::Corrected, format!("unparsed WHEA event ({e}): {head}"))
                            }
                        });
                    }
                }
                Err(e) => {
                    if !self.reported_err {
                        self.reported_err = true;
                        out.push(note(HwSeverity::Info, format!("WHEA subscription error: {e}")));
                    }
                }
            }
            if let Some(kernel) = self.kernel.as_mut() {
                match kernel.drain(256) {
                    Ok(xmls) => {
                        for x in &xmls {
                            out.push(match parse_kernel_whea_xml(x) {
                                Ok(mut ev) => {
                                    apply_bank_kind(&mut ev, &self.kinds);
                                    ev
                                }
                                Err(e) => {
                                    let head: String = x.chars().take(160).collect();
                                    note(HwSeverity::Info, format!("unparsed Kernel-WHEA event ({e}): {head}"))
                                }
                            });
                        }
                    }
                    Err(e) => {
                        if !self.reported_kernel_err {
                            self.reported_kernel_err = true;
                            out.push(note(HwSeverity::Info, format!("Kernel-WHEA subscription error: {e}")));
                        }
                    }
                }
            }
            out
        }
    }

    /// The newest `max` WHEA-Logger events of the System log, newest first.
    pub fn recent_events(max: usize) -> Result<Vec<Result<HwError, WheaParseError>>, platform::PlatformError> {
        Ok(platform::query_xml("System", WHEA_XPATH, max, true)?.iter().map(|x| parse_event_xml(x)).collect())
    }
}
