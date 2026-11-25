//! SMBIOS (RSMB firmware table) parsing.
use crate::sysinfo::FirmwareInfo;

/// Parse a whole RSMB buffer (including the 8-byte RawSMBIOSData header). Never panics.
pub fn parse_smbios(raw: &[u8]) -> FirmwareInfo {
    let mut fw = FirmwareInfo::default();
    let Some(mut data) = raw.get(8..) else {
        return fw;
    };
    // The header carries the table length; trust it only if it is smaller than what we have.
    if let Some(len) = raw.get(4..8).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes)
        && (len as usize) < data.len()
    {
        data = &data[..len as usize];
    }
    let mut off = 0usize;
    while off + 4 <= data.len() {
        let kind = data[off];
        let flen = usize::from(data[off + 1]);
        if flen < 4 || off + flen > data.len() {
            break;
        }
        let formatted = &data[off..off + flen];
        // String set: strings terminated by NUL, set ends with an extra NUL.
        let mut p = off + flen;
        let mut strings: Vec<&[u8]> = Vec::new();
        loop {
            if p >= data.len() {
                break;
            }
            if data[p] == 0 {
                // empty string set is "\0\0"; an end marker is a NUL at the start of a string
                p += 1;
                break;
            }
            let end = data[p..].iter().position(|&b| b == 0).map_or(data.len(), |i| p + i);
            strings.push(&data[p..end]);
            p = (end + 1).min(data.len());
        }
        if strings.is_empty() {
            // no strings: two NULs
            p = (p + 1).min(data.len());
        }
        let s = |idx_off: usize| -> Option<String> {
            let idx = usize::from(*formatted.get(idx_off)?);
            if idx == 0 {
                return None;
            }
            let t = String::from_utf8_lossy(strings.get(idx - 1)?).trim().to_string();
            if t.is_empty() { None } else { Some(t) }
        };
        match kind {
            0 => {
                fw.bios_vendor = s(0x04);
                fw.bios_version = s(0x05);
                fw.bios_date = s(0x08);
            }
            2 => {
                fw.board_manufacturer = s(0x04);
                fw.board_product = s(0x05);
            }
            127 => break,
            _ => {}
        }
        off = p;
    }
    fw
}

#[cfg(test)]
mod tests {
    use super::*;

    fn structure(kind: u8, formatted: &[u8], strings: &[&str]) -> Vec<u8> {
        let mut v = vec![kind, (formatted.len() + 4) as u8, 0, 0];
        v.extend_from_slice(formatted);
        if strings.is_empty() {
            v.extend_from_slice(&[0, 0]);
        } else {
            for s in strings {
                v.extend_from_slice(s.as_bytes());
                v.push(0);
            }
            v.push(0);
        }
        v
    }

    fn buffer() -> Vec<u8> {
        let mut t = Vec::new();
        // type 0: vendor@4 version@5 start seg@6-7 date@8
        t.extend(structure(0, &[1, 2, 0, 0, 3, 0, 0, 0], &["AMI", " 1.2.3 ", "11/25/2026"]));
        // type 2: manufacturer@4 product@5
        t.extend(structure(2, &[1, 2, 0, 0], &["ASUS", "   "]));
        t.extend(structure(127, &[], &[]));
        let mut b = vec![0, 3, 6, 0];
        b.extend((t.len() as u32).to_le_bytes());
        b.extend(t);
        b
    }

    #[test]
    fn parses_bios_and_board() {
        let fw = parse_smbios(&buffer());
        assert_eq!(fw.bios_vendor.as_deref(), Some("AMI"));
        assert_eq!(fw.bios_version.as_deref(), Some("1.2.3"));
        assert_eq!(fw.bios_date.as_deref(), Some("11/25/2026"));
        assert_eq!(fw.board_manufacturer.as_deref(), Some("ASUS"));
        assert_eq!(fw.board_product, None); // all-space string
    }

    #[test]
    fn truncated_and_empty() {
        let full = buffer();
        for cut in 0..full.len() {
            let _ = parse_smbios(&full[..cut]); // must not panic
        }
        let fw = parse_smbios(&full[..8 + 12]); // header + type 0 formatted area, no strings
        assert_eq!(fw.bios_vendor, None);
        let fw = parse_smbios(&full[..8 + 12 + "AMI\0 1.2.3 \0".len()]);
        assert_eq!(fw.bios_vendor.as_deref(), Some("AMI"));
        assert_eq!(parse_smbios(&[]), FirmwareInfo::default());
    }
}
