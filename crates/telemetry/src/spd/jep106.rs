//! Small JEP-106 vendor table (raw bytes, parity bits included).

/// Vendor name for a JEDEC manufacturer id (bank byte, id byte). Unknown ids are described numerically.
pub fn vendor(bank_byte: u8, id_byte: u8) -> String {
    let name = match (bank_byte, id_byte) {
        (0x80, 0xCE) => "Samsung",
        (0x80, 0xAD) => "SK hynix",
        (0x80, 0x2C) => "Micron",
        (0x01, 0x98) => "Kingston",
        (0x02, 0x9E) => "Corsair",
        (0x04, 0xCD) => "G.Skill",
        (0x04, 0xEF) => "Team Group",
        (0x04, 0xCB) => "A-DATA",
        (0x85, 0x9B) => "Crucial",
        (0x83, 0x0B) => "Nanya",
        _ => return format!("JEP-106 bank {} id {:#04x}", (bank_byte & 0x7F) + 1, id_byte & 0x7F),
    };
    name.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_and_unknown() {
        assert_eq!(vendor(0x02, 0x9E), "Corsair");
        assert_eq!(vendor(0x80, 0xAD), "SK hynix");
        assert_eq!(vendor(0x05, 0x12), "JEP-106 bank 6 id 0x12");
    }
}
