//! SMBus seam for SPD access and the write allowlist.
use std::fmt;

/// Transaction failure (NACK, timeout, bus error, blocked write). `code` = PawnIO HRESULT when known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XferError {
    /// Which transaction failed.
    pub what: &'static str,
    /// 7-bit target address.
    pub addr: u8,
    /// PawnIO HRESULT when known.
    pub code: Option<u32>,
}

impl fmt::Display for XferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed (addr {:#04x}", self.what, self.addr)?;
        if let Some(c) = self.code {
            write!(f, ", HRESULT 0x{c:08X}")?;
        }
        write!(f, ")")
    }
}

impl std::error::Error for XferError {}

/// SMBus master. Writes are restricted to `write_allowed`.
pub trait SmbusBus {
    /// SMBus read byte data.
    fn read_byte_data(&mut self, addr: u8, reg: u8) -> Result<u8, XferError>;
    /// Receive-byte; used only to probe ACK on the EE1004 page address 0x36.
    fn read_byte(&mut self, addr: u8) -> Result<u8, XferError>;
    /// Only writes that pass `write_allowed` may reach the bus; implementations MUST call it and refuse otherwise.
    fn write_byte_data(&mut self, addr: u8, reg: u8, val: u8) -> Result<(), XferError>;
    /// Send-byte (EE1004 page select).
    fn write_byte(&mut self, addr: u8, val: u8) -> Result<(), XferError>;
}

/// SPD device addresses.
pub const SPD_ADDRS: std::ops::RangeInclusive<u8> = 0x50..=0x57;
/// EE1004 SetPage0 address.
pub const EE1004_SPA0: u8 = 0x36;
/// EE1004 SetPage1 address.
pub const EE1004_SPA1: u8 = 0x37;
/// SPD5118 MR11 (page select) register.
pub const SPD5118_MR11: u8 = 0x0B;

/// A write the bus is asked to perform.
#[derive(Debug, Clone, Copy)]
pub enum WriteKind {
    /// Write byte data.
    ByteData {
        /// Target.
        addr: u8,
        /// Register.
        reg: u8,
        /// Value.
        val: u8,
    },
    /// Send byte.
    Byte {
        /// Target.
        addr: u8,
        /// Value.
        val: u8,
    },
}

/// The ONLY writes this feature ever issues:
///  - SPD5118 MR11 page select: `ByteData { addr in SPD_ADDRS, reg == 0x0B, val & 0xF8 == 0 }`.
///  - EE1004 page select: `Byte { addr == 0x36 || addr == 0x37, val == 0 }`.
pub fn write_allowed(w: &WriteKind) -> bool {
    match *w {
        WriteKind::ByteData { addr, reg, val } => SPD_ADDRS.contains(&addr) && reg == SPD5118_MR11 && val & 0xF8 == 0,
        WriteKind::Byte { addr, val } => (addr == EE1004_SPA0 || addr == EE1004_SPA1) && val == 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bd(addr: u8, reg: u8, val: u8) -> bool {
        write_allowed(&WriteKind::ByteData { addr, reg, val })
    }
    fn b(addr: u8, val: u8) -> bool {
        write_allowed(&WriteKind::Byte { addr, val })
    }

    #[test]
    fn allowed_writes() {
        for a in 0x50..=0x57 {
            for p in 0..=7 {
                assert!(bd(a, 0x0B, p));
            }
        }
        assert!(b(0x36, 0));
        assert!(b(0x37, 0));
    }

    #[test]
    fn refused_writes() {
        assert!(!bd(0x50, 0x0A, 0));
        assert!(!bd(0x50, 0x0C, 0));
        assert!(!bd(0x50, 0x0B, 8));
        assert!(!bd(0x50, 0x0B, 0x80));
        assert!(!bd(0x4F, 0x0B, 0));
        assert!(!bd(0x58, 0x0B, 0));
        assert!(!bd(0x36, 0x0B, 0));
        assert!(!b(0x50, 0));
        assert!(!b(0x36, 1));
        assert!(!b(0x35, 0));
    }

    #[test]
    fn error_display() {
        let e = XferError { what: "read", addr: 0x50, code: Some(0x8007_001F) };
        assert_eq!(e.to_string(), "read failed (addr 0x50, HRESULT 0x8007001F)");
        let e = XferError { what: "read", addr: 0x50, code: None };
        assert_eq!(e.to_string(), "read failed (addr 0x50)");
    }
}
