//! Pure decode of a raw SPD image (DDR4 EE1004 / DDR5 SPD5118). Never panics on any input length.
use super::jep106;

/// Core timings.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Timings {
    /// Minimum clock period in ps.
    pub tck_ps: u32,
    /// Data rate in MT/s (snapped to a JEDEC grade for JEDEC timings, nearest 100 for profiles).
    pub mts: u32,
    /// tAA in ps.
    pub taa_ps: u32,
    /// tRCD in ps.
    pub trcd_ps: u32,
    /// tRP in ps.
    pub trp_ps: u32,
    /// tRAS in ps.
    pub tras_ps: u32,
    /// CAS latency in clocks.
    pub cl: u32,
    /// tRCD in clocks.
    pub rcd: u32,
    /// tRP in clocks.
    pub rp: u32,
    /// tRAS in clocks.
    pub ras: u32,
}

/// An XMP / EXPO profile.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Profile {
    /// "XMP 3.0 #1" | "EXPO #1" | ...
    pub source: String,
    /// Timings.
    pub timings: Timings,
    /// VDD in mV when plausible.
    pub vdd_mv: Option<u32>,
}

/// Decoded SPD summary.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SpdInfo {
    /// "DDR5" | "DDR4" | "type 0x..".
    pub dram_type: String,
    /// "UDIMM", "SODIMM", ...
    pub module_type: Option<String>,
    /// Module capacity in MiB.
    pub capacity_mib: Option<u64>,
    /// Package ranks.
    pub ranks: Option<u8>,
    /// DRAM device width (4/8/16/32).
    pub device_width: Option<u8>,
    /// Die density in Gbit.
    pub die_density_gbit: Option<u32>,
    /// Primary data width per DIMM.
    pub bus_width_bits: Option<u16>,
    /// ECC present.
    pub ecc: bool,
    /// JEDEC timings.
    pub jedec: Option<Timings>,
    /// Module manufacturer.
    pub module_maker: Option<String>,
    /// DRAM manufacturer.
    pub dram_maker: Option<String>,
    /// Part number.
    pub part_number: Option<String>,
    /// "2024-W12".
    pub mfg_date: Option<String>,
    /// Serial number as hex.
    pub serial: Option<String>,
    /// CRC checks, e.g. ("base", true).
    pub crc_ok: Vec<(String, bool)>,
    /// XMP / EXPO profile 1.
    pub profiles: Vec<Profile>,
}

/// CRC-16/XMODEM (poly 0x1021, init 0, no reflection).
pub fn crc16_xmodem(data: &[u8]) -> u16 {
    let mut crc: u16 = 0;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x1021 } else { crc << 1 };
        }
    }
    crc
}

fn b(raw: &[u8], i: usize) -> Option<u8> {
    raw.get(i).copied()
}

fn u16le(raw: &[u8], i: usize) -> Option<u16> {
    Some(u16::from_le_bytes([b(raw, i)?, b(raw, i.checked_add(1)?)?]))
}

fn crc_check(raw: &[u8], lo: usize, hi: usize, at: usize) -> Option<bool> {
    let data = raw.get(lo..hi)?;
    Some(crc16_xmodem(data) == u16le(raw, at)?)
}

fn maker(raw: &[u8], i: usize) -> Option<String> {
    let (a, c) = (b(raw, i)?, b(raw, i + 1)?);
    if (a, c) == (0, 0) || (a, c) == (0xFF, 0xFF) { None } else { Some(jep106::vendor(a, c)) }
}

fn text(raw: &[u8], lo: usize, hi: usize) -> Option<String> {
    let s = raw.get(lo..hi)?;
    let end = s.iter().rposition(|&c| c != 0 && c != b' ')? + 1;
    let s = &s[..end];
    let start = s.iter().position(|&c| c != b' ' && c != 0).unwrap_or(0);
    let out: String = s[start..].iter().map(|&c| if (0x20..0x7F).contains(&c) { char::from(c) } else { '?' }).collect();
    if out.is_empty() { None } else { Some(out) }
}

fn bcd(v: u8) -> Option<u32> {
    let (hi, lo) = (v >> 4, v & 0x0F);
    if hi > 9 || lo > 9 { None } else { Some(u32::from(hi) * 10 + u32::from(lo)) }
}

fn date(raw: &[u8], i: usize) -> Option<String> {
    let (y, w) = (b(raw, i)?, b(raw, i + 1)?);
    if (y, w) == (0, 0) {
        return None;
    }
    Some(format!("{}-W{:02}", 2000 + bcd(y)?, bcd(w)?))
}

fn serial(raw: &[u8], i: usize) -> Option<String> {
    let s = raw.get(i..i + 4)?;
    Some(s.iter().map(|c| format!("{c:02X}")).collect())
}

const DDR4_GRADES: [u32; 7] = [1600, 1866, 2133, 2400, 2666, 2933, 3200];

fn mts_from_tck(tck_ps: u32, profile: bool, ddr5: bool) -> u32 {
    if tck_ps == 0 {
        return 0;
    }
    let mts = (2_000_000 + tck_ps / 2) / tck_ps;
    if profile {
        return (mts + 50) / 100 * 100;
    }
    let best = if ddr5 {
        (0..=14u32).map(|k| 3200 + 400 * k).min_by_key(|g| g.abs_diff(mts))
    } else {
        DDR4_GRADES.iter().copied().min_by_key(|g| g.abs_diff(mts))
    };
    match best {
        Some(g) if u64::from(g.abs_diff(mts)) * 100 <= u64::from(g) => g,
        _ => mts,
    }
}

fn nck(ddr5: bool, t_ps: u32, tck_ps: u32) -> u32 {
    let (t, c) = (u64::from(t_ps), u64::from(tck_ps));
    let n = if ddr5 { (t * 997 / c + 1000) / 1000 } else { (t * 1000 / c + 974) / 1000 };
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn timings(ddr5: bool, profile: bool, tck: u32, aa: u32, rcd: u32, rp: u32, ras: u32) -> Option<Timings> {
    if tck == 0 {
        return None;
    }
    Some(Timings {
        tck_ps: tck,
        mts: mts_from_tck(tck, profile, ddr5),
        taa_ps: aa,
        trcd_ps: rcd,
        trp_ps: rp,
        tras_ps: ras,
        cl: nck(ddr5, aa, tck),
        rcd: nck(ddr5, rcd, tck),
        rp: nck(ddr5, rp, tck),
        ras: nck(ddr5, ras, tck),
    })
}

fn vdd_mv(v: u8) -> Option<u32> {
    let mv = u32::from(v >> 5) * 1000 + u32::from(v & 0x1F) * 50;
    if (1000..=1600).contains(&mv) { Some(mv) } else { None }
}

fn ddr5_profile(raw: &[u8], source: &str, base: usize, vdd: usize, off: [usize; 5]) -> Option<Profile> {
    let g = |o: usize| u16le(raw, base + o).map(u32::from);
    let t = timings(true, true, g(off[0])?, g(off[1])?, g(off[2])?, g(off[3])?, g(off[4])?)?;
    Some(Profile { source: source.into(), timings: t, vdd_mv: b(raw, base + vdd).and_then(vdd_mv) })
}

/// Decode a raw SPD image. Short images decode what they can.
pub fn decode(raw: &[u8]) -> SpdInfo {
    let mut info = SpdInfo::default();
    match b(raw, 2) {
        Some(0x12) => {
            info.dram_type = "DDR5".into();
            decode_ddr5(raw, &mut info);
        }
        Some(0x0C) => {
            info.dram_type = "DDR4".into();
            decode_ddr4(raw, &mut info);
        }
        Some(t) => info.dram_type = format!("type 0x{t:02x}"),
        None => info.dram_type = "unknown (image too short)".into(),
    }
    info
}

fn decode_ddr5(raw: &[u8], info: &mut SpdInfo) {
    info.module_type = b(raw, 3).and_then(|v| {
        Some(
            match v & 0x0F {
                1 => "RDIMM",
                2 => "UDIMM",
                3 => "SODIMM",
                4 => "LRDIMM",
                5 => "CUDIMM",
                6 => "CSODIMM",
                7 => "MRDIMM",
                8 => "CAMM2",
                10 => "DDIMM",
                11 => "Solder-down",
                _ => return None,
            }
            .to_string(),
        )
    });
    let density = b(raw, 4).and_then(|v| match v & 0x1F {
        1 => Some(4u32),
        2 => Some(8),
        3 => Some(12),
        4 => Some(16),
        5 => Some(24),
        6 => Some(32),
        7 => Some(48),
        8 => Some(64),
        _ => None,
    });
    let dies = b(raw, 4).and_then(|v| match v >> 5 {
        0 => Some(1u64),
        1 | 2 => Some(2),
        3 => Some(4),
        4 => Some(8),
        5 => Some(16),
        _ => None,
    });
    let width = b(raw, 6).and_then(|v| match v >> 5 {
        w @ 0..=3 => Some(4u8 << w),
        _ => None,
    });
    let ranks = b(raw, 234).map(|v| ((v >> 3) & 0x07) + 1);
    let mut per_ch: Option<u16> = None;
    let mut channels: Option<u16> = None;
    if let Some(v) = b(raw, 235) {
        per_ch = match v & 0x07 {
            w @ 0..=3 => Some(8u16 << w),
            _ => None,
        };
        info.ecc = (v >> 3) & 0x03 != 0;
        channels = match v >> 5 {
            0 => Some(1),
            1 => Some(2),
            _ => None,
        };
    }
    info.die_density_gbit = density;
    info.device_width = width;
    info.ranks = ranks;
    info.bus_width_bits = per_ch.zip(channels).map(|(p, c)| p * c);
    if let (Some(p), Some(c), Some(w), Some(d), Some(n), Some(r)) = (per_ch, channels, width, density, dies, ranks)
        && w > 0
    {
        let devices = u64::from(c) * u64::from(p / u16::from(w));
        info.capacity_mib =
            Some(devices.saturating_mul(n).saturating_mul(u64::from(d) * 128).saturating_mul(u64::from(r)));
    }
    let tv = |i: usize| u16le(raw, i).map(u32::from);
    if let (Some(tck), Some(aa), Some(rcd), Some(rp), Some(ras)) = (tv(20), tv(30), tv(32), tv(34), tv(36)) {
        info.jedec = timings(true, false, tck, aa, rcd, rp, ras);
    }
    info.module_maker = maker(raw, 512);
    info.dram_maker = maker(raw, 552);
    info.mfg_date = date(raw, 515);
    info.serial = serial(raw, 517);
    info.part_number = text(raw, 521, 551);
    if let Some(ok) = crc_check(raw, 0, 510, 510) {
        info.crc_ok.push(("base".into(), ok));
    }
    // Unofficial layouts.
    if raw.get(640..643) == Some(&[0x0C, 0x4A, 0x30]) && b(raw, 643).is_some_and(|v| v & 1 != 0) {
        if let Some(p) = ddr5_profile(raw, "XMP 3.0 #1", 704, 1, [5, 13, 15, 17, 19]) {
            info.profiles.push(p);
        }
        if let Some(ok) = crc_check(raw, 640, 702, 702) {
            info.crc_ok.push(("xmp".into(), ok));
        }
    }
    if raw.get(832..836) == Some(b"EXPO".as_slice()) {
        if let Some(p) = ddr5_profile(raw, "EXPO #1", 842, 0, [4, 6, 8, 10, 12]) {
            info.profiles.push(p);
        }
        if let Some(ok) = crc_check(raw, 832, 958, 958) {
            info.crc_ok.push(("expo".into(), ok));
        }
    }
}

fn decode_ddr4(raw: &[u8], info: &mut SpdInfo) {
    info.module_type = b(raw, 3).and_then(|v| match v & 0x0F {
        1 => Some("RDIMM".to_string()),
        2 => Some("UDIMM".to_string()),
        3 => Some("SODIMM".to_string()),
        4 => Some("LRDIMM".to_string()),
        _ => None,
    });
    let density = b(raw, 4).and_then(|v| match v & 0x0F {
        2 => Some(1u32),
        3 => Some(2),
        4 => Some(4),
        5 => Some(8),
        6 => Some(16),
        7 => Some(32),
        8 => Some(12),
        9 => Some(24),
        _ => None,
    });
    let width = b(raw, 12).and_then(|v| match v & 0x07 {
        w @ 0..=3 => Some(4u8 << w),
        _ => None,
    });
    let ranks = b(raw, 12).map(|v| ((v >> 3) & 0x07) + 1);
    let bus = b(raw, 13).and_then(|v| {
        info.ecc = (v >> 3) & 0x03 == 1;
        match v & 0x07 {
            w @ 0..=3 => Some(8u16 << w),
            _ => None,
        }
    });
    info.die_density_gbit = density;
    info.device_width = width;
    info.ranks = ranks;
    info.bus_width_bits = bus;
    if let (Some(bus), Some(w), Some(d), Some(r)) = (bus, width, density, ranks)
        && w > 0
    {
        info.capacity_mib = Some(u64::from(r) * u64::from(bus / u16::from(w)) * u64::from(d) * 128);
    }
    let ftb = |i: usize| b(raw, i).map_or(0, |v| i32::from(v as i8));
    let mtb = |i: usize, fi: usize| b(raw, i).map(|v| (i32::from(v) * 125 + ftb(fi)).max(0) as u32);
    if let (Some(tck), Some(aa), Some(rcd), Some(rp), Some(hi), Some(lo)) =
        (mtb(18, 125), mtb(24, 123), mtb(25, 122), mtb(26, 121), b(raw, 27), b(raw, 28))
    {
        let ras = ((u32::from(hi & 0x0F) << 8) | u32::from(lo)) * 125;
        info.jedec = timings(false, false, tck, aa, rcd, rp, ras);
    }
    info.module_maker = maker(raw, 320);
    info.dram_maker = maker(raw, 350);
    info.mfg_date = date(raw, 323);
    info.serial = serial(raw, 325);
    info.part_number = text(raw, 329, 349);
    if let Some(ok) = crc_check(raw, 0, 126, 126) {
        info.crc_ok.push(("base".into(), ok));
    }
    if let Some(ok) = crc_check(raw, 128, 254, 254) {
        info.crc_ok.push(("module".into(), ok));
    }
    if raw.get(384..386) == Some(&[0x0C, 0x4A]) {
        info.profiles.push(Profile { source: "XMP 2.0 (present, not decoded)".into(), ..Profile::default() });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put16(v: &mut [u8], i: usize, x: u16) {
        v[i..i + 2].copy_from_slice(&x.to_le_bytes());
    }

    fn ddr5_image() -> Vec<u8> {
        let mut v = vec![0u8; 1024];
        v[2] = 0x12;
        v[3] = 0x02;
        v[4] = 0x04;
        v[6] = 0x20;
        v[234] = 0x00;
        v[235] = 0x22 | 0x20;
        put16(&mut v, 20, 416);
        put16(&mut v, 30, 16000);
        put16(&mut v, 32, 16000);
        put16(&mut v, 34, 16000);
        put16(&mut v, 36, 32000);
        v[512] = 0x02;
        v[513] = 0x9E;
        v[515] = 0x24;
        v[516] = 0x12;
        v[517..521].copy_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        let mut part = b"CMH32GX5M2B6000Z30".to_vec();
        part.resize(30, b' ');
        v[521..551].copy_from_slice(&part);
        v[552] = 0x80;
        v[553] = 0xAD;
        // XMP 3.0 profile 1
        v[640..643].copy_from_slice(&[0x0C, 0x4A, 0x30]);
        v[643] = 1;
        v[705] = 0x28;
        put16(&mut v, 709, 333);
        put16(&mut v, 717, 10000);
        put16(&mut v, 719, 12000);
        put16(&mut v, 721, 12000);
        put16(&mut v, 723, 25000);
        let c = crc16_xmodem(&v[640..702]);
        put16(&mut v, 702, c);
        let c = crc16_xmodem(&v[0..510]);
        put16(&mut v, 510, c);
        v
    }

    fn ddr4_image() -> Vec<u8> {
        let mut v = vec![0u8; 512];
        v[2] = 0x0C;
        v[3] = 0x02;
        v[4] = 0x05;
        v[12] = 0x01;
        v[13] = 0x03;
        v[18] = 5;
        v[24] = 110;
        v[25] = 110;
        v[26] = 110;
        v[27] = 0x01;
        v[28] = 0x20;
        v[320] = 0x80;
        v[321] = 0xCE;
        v[329..338].copy_from_slice(b"TEST-PART");
        let c = crc16_xmodem(&v[0..126]);
        put16(&mut v, 126, c);
        let c = crc16_xmodem(&v[128..254]);
        put16(&mut v, 254, c);
        v
    }

    #[test]
    fn crc_check_value() {
        assert_eq!(crc16_xmodem(b"123456789"), 0x31C3);
    }

    #[test]
    fn ddr5_decode() {
        let i = decode(&ddr5_image());
        assert_eq!(i.dram_type, "DDR5");
        assert_eq!(i.module_type.as_deref(), Some("UDIMM"));
        assert_eq!(i.capacity_mib, Some(16384));
        assert_eq!((i.ranks, i.device_width, i.die_density_gbit, i.bus_width_bits), (Some(1), Some(8), Some(16), Some(64)));
        let j = i.jedec.as_ref().unwrap();
        assert_eq!((j.mts, j.cl), (4800, 39));
        assert_eq!(i.module_maker.as_deref(), Some("Corsair"));
        assert_eq!(i.dram_maker.as_deref(), Some("SK hynix"));
        assert_eq!(i.part_number.as_deref(), Some("CMH32GX5M2B6000Z30"));
        assert_eq!(i.mfg_date.as_deref(), Some("2024-W12"));
        assert_eq!(i.serial.as_deref(), Some("DEADBEEF"));
        assert!(i.crc_ok.contains(&("base".to_string(), true)));
        assert!(i.crc_ok.contains(&("xmp".to_string(), true)));
        let p = &i.profiles[0];
        assert_eq!(p.source, "XMP 3.0 #1");
        assert_eq!((p.timings.mts, p.timings.cl, p.vdd_mv), (6000, 30, Some(1400)));
    }

    #[test]
    fn ddr4_decode() {
        let i = decode(&ddr4_image());
        assert_eq!(i.dram_type, "DDR4");
        assert_eq!(i.capacity_mib, Some(8192));
        let j = i.jedec.as_ref().unwrap();
        assert_eq!((j.tck_ps, j.mts, j.taa_ps, j.cl), (625, 3200, 13750, 22));
        assert_eq!(j.tras_ps, 288 * 125);
        assert_eq!(i.part_number.as_deref(), Some("TEST-PART"));
        assert_eq!(i.module_maker.as_deref(), Some("Samsung"));
        assert!(i.crc_ok.contains(&("base".to_string(), true)));
        assert!(i.crc_ok.contains(&("module".to_string(), true)));
    }

    #[test]
    fn corrupted_crc() {
        let mut v = ddr5_image();
        v[100] ^= 0xFF;
        assert!(decode(&v).crc_ok.contains(&("base".to_string(), false)));
        let mut v = ddr4_image();
        v[130] ^= 0xFF;
        assert!(decode(&v).crc_ok.contains(&("module".to_string(), false)));
    }

    #[test]
    fn unknown_type_and_prefixes() {
        assert_eq!(decode(&[0, 0, 0x0E]).dram_type, "type 0x0e");
        for img in [ddr5_image(), ddr4_image()] {
            for n in 0..=img.len() {
                let _ = decode(&img[..n]);
            }
        }
        let _ = decode(&[]);
    }
}
