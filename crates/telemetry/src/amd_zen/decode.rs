//! Pure register decoders for AMD Zen.

/// Tctl in degrees Celsius from `THM_TCON_CUR_TMP`.
pub fn decode_tctl(raw: u32) -> f64 {
    let t = f64::from(raw >> 21) * 0.125;
    if (raw & (1 << 19)) != 0 || (raw & 0x3_0000) == 0x3_0000 { t - 49.0 } else { t }
}

/// k10temp ZEN_REPORTED_TEMP_CTRL_BASE.
pub const SMN_REPORTED_TEMP_CTRL_BASE: u32 = 0x0005_9800;

/// (CCD register offset from `SMN_REPORTED_TEMP_CTRL_BASE`, max CCD count) for this family/model, per Linux
/// drivers/hwmon/k10temp.c; `None` = no per-CCD sensors known.
pub fn ccd_temp_layout(family: u32, model: u32) -> Option<(u32, u32)> {
    match (family, model) {
        (0x17, 0x01 | 0x08 | 0x11 | 0x18) => Some((0x154, 4)),
        (0x17, 0x31 | 0x47 | 0x60 | 0x68 | 0x71) => Some((0x154, 8)),
        (0x17, 0xA0..=0xAF) => Some((0x300, 8)),
        (0x19, 0x00..=0x01 | 0x08 | 0x21 | 0x50..=0x5F) => Some((0x154, 8)),
        (0x19, 0x40..=0x4F) => Some((0x300, 8)),
        (0x19, 0x60..=0x7F) => Some((0x308, 8)),
        (0x19, 0x10..=0x1F | 0xA0..=0xAF) => Some((0x300, 12)),
        (0x1A, 0x00..=0x1F) => Some((0x1F0, 16)),
        (0x1A, 0x40..=0x4F) => Some((0x308, 8)),
        _ => None,
    }
}

/// SMN address of CCD `i`'s temperature register: base + offset + 4*i.
pub fn ccd_temp_addr(offset: u32, i: u32) -> u32 {
    SMN_REPORTED_TEMP_CTRL_BASE + offset + 4 * i
}

/// `Some(°C)` when the valid bit (bit 11) is set and `raw != 0xFFFF_FFFF` (PCI error response, which would pass the
/// valid-bit check): `(raw & 0x7FF) * 0.125 - 49.0`; `None` otherwise.
pub fn decode_ccd_temp(raw: u32) -> Option<f64> {
    if raw == 0xFFFF_FFFF || raw & 0x800 == 0 {
        return None;
    }
    Some(f64::from(raw & 0x7FF) * 0.125 - 49.0)
}

/// Energy counter unit in joules from `MSR_PWR_UNIT`.
pub fn energy_unit_joules(pwr_unit: u64) -> f64 {
    0.5f64.powi(((pwr_unit >> 8) & 0x1F) as i32)
}

/// FID/DID core frequency in MHz: `200 * FID / DfsId` with FID = bits 7:0, DfsId = bits 13:8. `None` if DfsId is 0.
/// The same layout serves `MSR_PSTATE_0` and `MSR_HW_PSTATE_STATUS` on families 0x17 / 0x19 (LibreHardwareMonitor
/// `Amd17Cpu.cs`, FreeBSD `hwpstate_amd.c`). No range check here.
fn fid_did_mhz(raw: u64) -> Option<f64> {
    let fid = raw & 0xFF;
    let did = (raw >> 8) & 0x3F;
    if did == 0 {
        return None;
    }
    Some(200.0 * fid as f64 / did as f64)
}

/// P0 frequency in MHz. `None` unless PstateEn is set and the result is within 400..=7000 MHz.
pub fn decode_pstate_mhz(family: u32, pstate: u64) -> Option<f64> {
    if pstate & (1 << 63) == 0 {
        return None;
    }
    let mhz = match family {
        0x1A => (pstate & 0xFFF) as f64 * 5.0,
        0x17 | 0x19 => fid_did_mhz(pstate)?,
        _ => return None,
    };
    (400.0..=7000.0).contains(&mhz).then_some(mhz)
}

/// Encoding of the 8-bit VID field (bits 21:14) of `MSR_HW_PSTATE_STATUS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum VidScheme {
    /// `V = 1.55 - 0.00625 * vid` (ZenStates-Core `Utils.cs` `VidToVoltage`).
    Svi2,
    /// `V = 0.245 + 0.005 * vid` (ZenStates-Core `Utils.cs` `VidToVoltageSVI3`).
    Svi3,
    /// Encoding not verified: no VID channel is exposed.
    Unknown,
}

/// 0x1A -> Svi3. 0x17 models 0x00..=0x3F, 0x60..=0x7F (Zen/Zen+/Zen2: Naples, Summit/Pinnacle Ridge, Raven/Picasso,
/// Rome/Matisse/Castle Peak, Renoir/Lucienne) -> Svi2; other 0x17 models (Van Gogh 0x90, Mendocino 0xA0; Mendocino
/// selects SVI3 in coreboot via SOC_AMD_REMBRANDT_BASE) -> Unknown. 0x19 models 0x00..=0x0F, 0x20..=0x2F, 0x50..=0x5F
/// (Zen3: Milan, Vermeer, Cezanne/Barcelo) -> Svi2. The VID encoding of Zen3+ (Rembrandt 0x40..=0x4F) and Zen4
/// (0x10..=0x1F, 0x60..=0x7F, 0xA0..=0xAF) is unverified, so those and every other family or model -> Unknown.
pub fn vid_scheme(family: u32, model: u32) -> VidScheme {
    match (family, model) {
        (0x1A, _) => VidScheme::Svi3,
        (0x17, 0x00..=0x3F | 0x60..=0x7F) => VidScheme::Svi2,
        (0x19, 0x00..=0x0F | 0x20..=0x2F | 0x50..=0x5F) => VidScheme::Svi2,
        _ => VidScheme::Unknown,
    }
}

/// Requested core frequency in MHz from `MSR_HW_PSTATE_STATUS`.
/// 0x1A: `(raw & 0xFFF) * 5`. 0x17 | 0x19: `200 * FID / DfsId` (FID = bits 7:0, DfsId = bits 13:8; LibreHardwareMonitor
/// `Amd17Cpu.cs`, FreeBSD `hwpstate_amd.c`), `None` if DfsId is 0. Other families -> `None`.
/// `None` when the result is outside 400..=7000 MHz.
pub fn decode_hw_pstate_mhz(family: u32, raw: u64) -> Option<f64> {
    let mhz = match family {
        0x1A => (raw & 0xFFF) as f64 * 5.0,
        0x17 | 0x19 => fid_did_mhz(raw)?,
        _ => return None,
    };
    (400.0..=7000.0).contains(&mhz).then_some(mhz)
}

/// Requested core voltage in volts from `MSR_HW_PSTATE_STATUS`; `vid = (raw >> 14) & 0xFF`.
/// Svi3: `V = 0.245 + 0.005 * vid` (the 8-bit field tops out at 1.52 V; the M9a spike found no 9th VID bit and this
/// reading matched HWiNFO), `None` when `vid == 0`. Svi2: `V = 1.55 - 0.00625 * vid`, `None` when `vid == 0` or
/// `vid >= 0xF8` (a zeroed field must never chart as 1.55 V). Unknown -> `None`. No rounding.
pub fn decode_hw_pstate_volts(scheme: VidScheme, raw: u64) -> Option<f64> {
    let vid = (raw >> 14) & 0xFF;
    match scheme {
        VidScheme::Svi3 if vid != 0 => Some(0.245 + 0.005 * vid as f64),
        VidScheme::Svi2 if vid != 0 && vid < 0xF8 => Some(1.55 - 0.00625 * vid as f64),
        _ => None,
    }
}

/// Low-32-bit wrapping delta for the energy counters.
pub fn energy_delta(prev: u64, cur: u64) -> u64 {
    u64::from((cur as u32).wrapping_sub(prev as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tctl() {
        assert_eq!(decode_tctl(0x0A00_0000), 10.0);
        assert_eq!(decode_tctl(0x258 << 21), 75.0);
        assert_eq!(decode_tctl((0x258 << 21) | (1 << 19)), 26.0);
        assert_eq!(decode_tctl((0x258 << 21) | (0b11 << 16)), 26.0);
    }

    #[test]
    fn energy_unit() {
        assert_eq!(energy_unit_joules(0x000A_1003), 1.52587890625e-5);
    }

    #[test]
    fn pstate() {
        assert_eq!(decode_pstate_mhz(0x1A, (1 << 63) | 860), Some(4300.0));
        assert_eq!(decode_pstate_mhz(0x1A, 860), None);
        assert_eq!(decode_pstate_mhz(0x1A, (1 << 63) | 10), None);
        assert_eq!(decode_pstate_mhz(0x19, (1 << 63) | (8 << 8) | 0x90), Some(3600.0));
        assert_eq!(decode_pstate_mhz(0x19, (1 << 63) | 0x90), None);
        assert_eq!(decode_pstate_mhz(0x15, (1 << 63) | (8 << 8) | 0x90), None);
    }

    #[test]
    fn hw_pstate() {
        let raw = (225u64 << 14) | 1030;
        assert_eq!(decode_hw_pstate_mhz(0x1A, raw), Some(5150.0));
        assert!((decode_hw_pstate_volts(VidScheme::Svi3, raw).unwrap() - 1.370).abs() < 1e-9);
        // 200 * 6 / 4 = 300 MHz: below the 400 MHz floor.
        assert_eq!(decode_hw_pstate_mhz(0x19, raw), None);
        assert_eq!(decode_hw_pstate_volts(VidScheme::Unknown, raw), None);
        assert_eq!(decode_hw_pstate_mhz(0x15, raw), None);
        assert_eq!(decode_hw_pstate_mhz(0x1A, (225u64 << 14) | 50), None);
        assert_eq!(decode_hw_pstate_volts(VidScheme::Svi3, 1030), None);
        let noisy = raw | (1 << 63) | (0xFF << 22);
        assert_eq!(decode_hw_pstate_mhz(0x1A, noisy), Some(5150.0));
        assert!((decode_hw_pstate_volts(VidScheme::Svi3, noisy).unwrap() - 1.370).abs() < 1e-9);
    }

    #[test]
    fn vid_scheme_table() {
        use VidScheme::*;
        let table = [
            (0x1A, 0x44, Svi3),
            (0x17, 0x01, Svi2),
            (0x17, 0x31, Svi2),
            (0x17, 0x71, Svi2),
            (0x17, 0x60, Svi2),
            (0x17, 0x90, Unknown),
            (0x17, 0xA0, Unknown),
            (0x17, 0x40, Unknown),
            (0x19, 0x01, Svi2),
            (0x19, 0x21, Svi2),
            (0x19, 0x50, Svi2),
            (0x19, 0x44, Unknown),
            (0x19, 0x11, Unknown),
            (0x19, 0x61, Unknown),
            (0x19, 0x74, Unknown),
            (0x19, 0xA0, Unknown),
            (0x15, 0x00, Unknown),
        ];
        for (f, m, want) in table {
            assert_eq!(vid_scheme(f, m), want, "family {f:#x} model {m:#x}");
        }
    }

    #[test]
    fn hw_pstate_zen_mhz() {
        for fam in [0x17, 0x19] {
            // FID 0x90 DID 8 -> 3600; FID 0xA0 DID 8 -> 4000; FID 0x90 DID 0x0C -> 2400.
            assert_eq!(decode_hw_pstate_mhz(fam, 0x000F_0890), Some(3600.0));
            assert_eq!(decode_hw_pstate_mhz(fam, 0x000A_08A0), Some(4000.0));
            assert_eq!(decode_hw_pstate_mhz(fam, 0x001C_0C90), Some(2400.0));
            // DfsId 0 -> None; 200 * 0x10 / 8 = 400 -> Some; FID 8 DID 8 = 200 MHz -> None.
            assert_eq!(decode_hw_pstate_mhz(fam, 0x90), None);
            assert_eq!(decode_hw_pstate_mhz(fam, 0x0810), Some(400.0));
            assert_eq!(decode_hw_pstate_mhz(fam, 0x0808), None);
            // Bit 63 and bits 24:22 are ignored.
            let noisy = 0x000F_0890 | (1u64 << 63) | (0b111 << 22);
            assert_eq!(decode_hw_pstate_mhz(fam, noisy), Some(3600.0));
        }
    }

    #[test]
    fn hw_pstate_svi2_volts() {
        let v = |vid: u64| decode_hw_pstate_volts(VidScheme::Svi2, vid << 14);
        assert!((v(60).unwrap() - 1.175).abs() < 1e-9);
        assert!((v(40).unwrap() - 1.300).abs() < 1e-9);
        assert_eq!(v(0), None);
        assert!((v(1).unwrap() - 1.54375).abs() < 1e-9);
        assert!((v(0xF7).unwrap() - (1.55 - 0.00625 * 247.0)).abs() < 1e-9);
        assert_eq!(v(0xF8), None);
        assert_eq!(v(0xFF), None);
        assert_eq!(decode_hw_pstate_volts(VidScheme::Unknown, 60 << 14), None);
    }

    #[test]
    fn delta() {
        assert_eq!(energy_delta(0xFFFF_FFF0, 0x0000_0010), 0x20);
        assert_eq!(energy_delta(0xABCD_0000_FFFF_FFF0, 0x1234_0000_0000_0010), 0x20);
    }
}
