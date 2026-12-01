//! Pure register decoders for AMD Zen.

/// Tctl in degrees Celsius from `THM_TCON_CUR_TMP`.
pub fn decode_tctl(raw: u32) -> f64 {
    let t = f64::from(raw >> 21) * 0.125;
    if (raw & (1 << 19)) != 0 || (raw & 0x3_0000) == 0x3_0000 { t - 49.0 } else { t }
}

/// Energy counter unit in joules from `MSR_PWR_UNIT`.
pub fn energy_unit_joules(pwr_unit: u64) -> f64 {
    0.5f64.powi(((pwr_unit >> 8) & 0x1F) as i32)
}

/// P0 frequency in MHz. `None` unless PstateEn is set and the result is within 400..=7000 MHz.
pub fn decode_pstate_mhz(family: u32, pstate: u64) -> Option<f64> {
    if pstate & (1 << 63) == 0 {
        return None;
    }
    let mhz = match family {
        0x1A => (pstate & 0xFFF) as f64 * 5.0,
        0x17 | 0x19 => {
            let fid = pstate & 0xFF;
            let did = (pstate >> 8) & 0x3F;
            if did == 0 {
                return None;
            }
            200.0 * fid as f64 / did as f64
        }
        _ => return None,
    };
    (400.0..=7000.0).contains(&mhz).then_some(mhz)
}

/// Requested core frequency in MHz from `MSR_HW_PSTATE_STATUS`. Family 0x1A only: `(raw & 0xFFF) * 5` MHz.
/// `None` for any other family or when the result is outside 400..=7000 MHz.
pub fn decode_hw_pstate_mhz(family: u32, raw: u64) -> Option<f64> {
    if family != 0x1A {
        return None;
    }
    let mhz = (raw & 0xFFF) as f64 * 5.0;
    (400.0..=7000.0).contains(&mhz).then_some(mhz)
}

/// Requested core voltage in volts from `MSR_HW_PSTATE_STATUS`. Family 0x1A only: `vid = (raw >> 14) & 0xFF`,
/// `V = 0.245 + 0.005 * vid` (SVI3, irusanov/ZenStates-Core `Utils.cs` `VidToVoltageSVI3`). The VID field is 8 bits
/// (max 1.52 V); the M9a spike found no 9th VID bit and this 8-bit reading matched HWiNFO.
/// `None` for any other family or when `vid == 0`. No rounding.
pub fn decode_hw_pstate_volts(family: u32, raw: u64) -> Option<f64> {
    if family != 0x1A {
        return None;
    }
    let vid = (raw >> 14) & 0xFF;
    if vid == 0 {
        return None;
    }
    Some(0.245 + 0.005 * vid as f64)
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
        assert!((decode_hw_pstate_volts(0x1A, raw).unwrap() - 1.370).abs() < 1e-9);
        assert_eq!(decode_hw_pstate_mhz(0x19, raw), None);
        assert_eq!(decode_hw_pstate_volts(0x19, raw), None);
        assert_eq!(decode_hw_pstate_mhz(0x1A, (225u64 << 14) | 50), None);
        assert_eq!(decode_hw_pstate_volts(0x1A, 1030), None);
        let noisy = raw | (1 << 63) | (0xFF << 22);
        assert_eq!(decode_hw_pstate_mhz(0x1A, noisy), Some(5150.0));
        assert!((decode_hw_pstate_volts(0x1A, noisy).unwrap() - 1.370).abs() < 1e-9);
    }

    #[test]
    fn delta() {
        assert_eq!(energy_delta(0xFFFF_FFF0, 0x0000_0010), 0x20);
        assert_eq!(energy_delta(0xABCD_0000_FFFF_FFF0, 0x1234_0000_0000_0010), 0x20);
    }
}
