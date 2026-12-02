//! Pure decoders for the Intel MSRs. No I/O.

/// Models (family 6) that are new enough by number but lack the RAPL / thermal layout this provider decodes.
const EXCLUDED_MODELS: [u32; 13] = [0x2C, 0x2E, 0x2F, 0x35, 0x36, 0x37, 0x4A, 0x4C, 0x4D, 0x5A, 0x5D, 0x57, 0x85];

/// Family 6 with model >= 0x2A (Sandy Bridge) outside `EXCLUDED_MODELS`, or family >= 0x12.
pub fn is_supported_model(family: u32, model: u32) -> bool {
    (family == 6 && model >= 0x2A && !EXCLUDED_MODELS.contains(&model)) || family >= 0x12
}

/// Ratio in bits 15:8 x 100 MHz; `None` if the ratio is 0 or the clock is implausible.
fn ratio_mhz(raw: u64) -> Option<f64> {
    let mhz = ((raw >> 8) & 0xFF) as f64 * 100.0;
    (400.0..=10_000.0).contains(&mhz).then_some(mhz)
}

/// `MSR_PLATFORM_INFO` bits 15:8 x 100 MHz; `None` if the ratio is 0 or the result is outside 400..=10000 MHz.
pub fn decode_base_mhz(platform_info: u64) -> Option<f64> {
    ratio_mhz(platform_info)
}

/// `MSR_PERF_STATUS` bits 15:8 x 100 MHz (current resolved ratio); `None` if 0 or outside 400..=10000 MHz.
pub fn decode_perf_status_mhz(raw: u64) -> Option<f64> {
    ratio_mhz(raw)
}

/// `MSR_PERF_STATUS` bits 47:32 / 8192 V; `None` if outside 0.2..=2.0 V (0 included).
pub fn decode_perf_status_volts(raw: u64) -> Option<f64> {
    let v = ((raw >> 32) & 0xFFFF) as f64 / 8192.0;
    (0.2..=2.0).contains(&v).then_some(v)
}

/// `MSR_TEMPERATURE_TARGET` bits 23:16 as degrees Celsius; `None` if outside 60..=130.
pub fn decode_tjmax(raw: u64) -> Option<f64> {
    let t = ((raw >> 16) & 0xFF) as f64;
    (60.0..=130.0).contains(&t).then_some(t)
}

/// THERM_STATUS / PACKAGE_THERM_STATUS: `tjmax - digital readout (bits 22:16)`. `None` if the low 32 bits are zero (a
/// zeroed or virtualized MSR would read as exactly TjMax), if `require_valid` and bit 31 is clear, or if the result is
/// outside 0..=125 C.
pub fn decode_therm_c(raw: u64, tjmax: f64, require_valid: bool) -> Option<f64> {
    if raw as u32 == 0 || (require_valid && (raw >> 31) & 1 == 0) {
        return None;
    }
    let c = tjmax - ((raw >> 16) & 0x7F) as f64;
    (0.0..=125.0).contains(&c).then_some(c)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base_mhz() {
        assert_eq!(decode_base_mhz(0x2400), Some(3600.0));
        assert_eq!(decode_base_mhz(0), None);
    }

    #[test]
    fn perf_status() {
        let raw = 0x0000_2800_0000_2E00;
        assert_eq!(decode_perf_status_mhz(raw), Some(4600.0));
        assert_eq!(decode_perf_status_volts(raw), Some(1.25));
        assert_eq!(decode_perf_status_volts(0x2E00), None);
        assert_eq!(decode_perf_status_volts(0x5000 << 32), None);
    }

    #[test]
    fn tjmax() {
        assert_eq!(decode_tjmax(0x0064_1400), Some(100.0));
        assert_eq!(decode_tjmax(0), None);
    }

    #[test]
    fn therm() {
        assert_eq!(decode_therm_c(0x8030_0000, 100.0, true), Some(52.0));
        assert_eq!(decode_therm_c(0x0030_0000, 100.0, true), None);
        assert_eq!(decode_therm_c(0x0030_0000, 100.0, false), Some(52.0));
        assert_eq!(decode_therm_c(0, 100.0, false), None);
        assert_eq!(decode_therm_c(0x007F_0000, 100.0, false), None);
    }

    #[test]
    fn supported_models() {
        assert!(is_supported_model(6, 0x2A));
        assert!(!is_supported_model(6, 0x29));
        assert!(!is_supported_model(6, 0x37));
        assert!(!is_supported_model(6, 0x4D));
        assert!(is_supported_model(6, 0x97));
        assert!(is_supported_model(6, 0xB7));
        assert!(is_supported_model(6, 0xC6));
        assert!(!is_supported_model(0xF, 0));
        assert!(is_supported_model(0x12, 0x01));
        assert!(!is_supported_model(6, 0x57));
    }
}
