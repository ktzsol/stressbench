//! DIMM SPD dump and decode over the chipset SMBus (PawnIO SmbusPIIX4 / SmbusI801). Read-only except for the
//! allow-listed page-select writes (see `bus::write_allowed`).
pub mod bus;
pub mod decode;
pub mod jep106;
pub mod pawnio_bus;
pub mod read;

pub use bus::{SmbusBus, WriteKind, XferError, write_allowed};
pub use decode::{Profile, SpdInfo, Timings, crc16_xmodem, decode};
pub use pawnio_bus::PawnioSmbus;
pub use platform::NamedMutex;
pub use read::{DimmRead, Generation, ScanResult, SpdKind, scan};

/// System-wide SMBus mutex, shared with other hardware tools.
pub const SMBUS_MUTEX_NAME: &str = "Global\\Access_SMBUS.HTP.Method";

/// Generation reported by SMBIOS Type 17: any DDR5/LPDDR5 only -> Ddr5, any DDR4/LPDDR4 only -> Ddr4, else Unknown.
pub fn smbios_generation() -> Generation {
    let (mut d5, mut d4) = (false, false);
    for d in &platform::cached().firmware.memory_devices {
        match d.memory_type.as_deref() {
            Some("DDR5" | "LPDDR5") => d5 = true,
            Some("DDR4" | "LPDDR4") => d4 = true,
            _ => {}
        }
    }
    match (d5, d4) {
        (true, false) => Generation::Ddr5,
        (false, true) => Generation::Ddr4,
        _ => Generation::Unknown,
    }
}

/// Errors opening the SMBus controller.
#[derive(Debug, thiserror::Error)]
pub enum SpdError {
    /// No PawnIO SMBus module could be loaded.
    #[error("no SMBus controller module could be loaded: {0}")]
    NoController(String),
    /// PawnIO failure.
    #[error(transparent)]
    Pawnio(#[from] pawnio::Error),
    /// Another tool holds the SMBus mutex.
    #[error("SMBus busy: another tool holds Access_SMBUS.HTP.Method")]
    MutexBusy,
    /// The mutex could not be opened.
    #[error("cannot open the SMBus mutex: {0}")]
    Mutex(String),
    /// The console-control hook that restores the SMBus port could not be installed; the port was not switched.
    #[error("cannot guard the SMBus port switch: {0}")]
    PortGuard(String),
}
