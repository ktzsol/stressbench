//! PawnIO-backed SMBus master.
use super::SpdError;
use super::bus::{SmbusBus, WriteKind, XferError, write_allowed};
use std::path::Path;

const PROTO_BYTE: u64 = 1;
const PROTO_BYTE_DATA: u64 = 2;

/// SMBus master over the PawnIO SmbusPIIX4 / SmbusI801 module. The caller must hold the SMBus mutex.
pub struct PawnioSmbus {
    exec: pawnio::Executor,
    /// Loaded module: "SmbusPIIX4" or "SmbusI801".
    pub module: &'static str,
    /// `ioctl_identity` output (informational).
    pub identity: [u64; 3],
    /// PIIX4 port in use (None for I801 or when unreadable).
    pub port: Option<u8>,
    prev_port: Option<u64>,
}

fn xfer_err(what: &'static str, addr: u8, e: &pawnio::Error) -> XferError {
    let code = match e {
        pawnio::Error::Hresult { hr, .. } => Some(*hr),
        _ => None,
    };
    XferError { what, addr, code }
}

impl PawnioSmbus {
    /// Load the library, then the first SMBus module whose chipset check passes. With `port == None` the PIIX4 port
    /// is never switched.
    pub fn open(module_dir: &Path, port: Option<u8>) -> Result<PawnioSmbus, SpdError> {
        let lib = pawnio::Library::load()?;
        let order: [&'static str; 2] = match platform::cached().cpu.vendor.as_str() {
            "GenuineIntel" => ["SmbusI801", "SmbusPIIX4"],
            _ => ["SmbusPIIX4", "SmbusI801"],
        };
        let mut attempts = Vec::new();
        let mut found = None;
        for module in order {
            let path = module_dir.join(format!("{module}.bin"));
            let blob = match std::fs::read(&path) {
                Ok(b) => b,
                Err(e) => {
                    attempts.push(format!("{module}: cannot read {}: {e}", path.display()));
                    continue;
                }
            };
            let mut exec = match lib.open() {
                Ok(x) => x,
                Err(e) => {
                    attempts.push(format!("{module}: {e}"));
                    continue;
                }
            };
            match exec.load_module(&blob) {
                Ok(()) => {
                    found = Some((exec, module));
                    break;
                }
                Err(e) => attempts.push(format!("{module}: {e}")),
            }
        }
        let Some((exec, module)) = found else {
            return Err(SpdError::NoController(attempts.join("; ")));
        };
        let mut bus = PawnioSmbus { exec, module, identity: [0; 3], port: None, prev_port: None };
        let mut id = [0u64; 3];
        if bus.exec.execute("ioctl_identity", &[], &mut id).is_ok() {
            bus.identity = id;
        }
        if module == "SmbusPIIX4" {
            let mut out = [0u64; 1];
            if bus.exec.execute("ioctl_piix4_port_sel", &[u64::MAX], &mut out).is_ok() {
                let cur = out[0];
                bus.port = u8::try_from(cur).ok();
                if let Some(want) = port
                    && u64::from(want) != cur
                {
                    let mut prev = [0u64; 1];
                    bus.exec.execute("ioctl_piix4_port_sel", &[u64::from(want)], &mut prev)?;
                    bus.prev_port = Some(cur);
                    bus.port = Some(want);
                }
            }
        }
        Ok(bus)
    }

    /// I801 SPD write-disable flag; None on PIIX4 or on failure.
    pub fn write_protected(&mut self) -> Option<bool> {
        if self.module != "SmbusI801" {
            return None;
        }
        let mut out = [0u64; 1];
        self.exec.execute("ioctl_write_protection", &[], &mut out).ok().map(|_| out[0] != 0)
    }

    fn xfer(&mut self, what: &'static str, addr: u8, input: &[u64]) -> Result<u8, XferError> {
        let mut out = [0u64; 5];
        match self.exec.execute("ioctl_smbus_xfer", input, &mut out) {
            Ok(_) => Ok((out[0] & 0xFF) as u8),
            Err(e) => Err(xfer_err(what, addr, &e)),
        }
    }
}

impl Drop for PawnioSmbus {
    fn drop(&mut self) {
        if let Some(prev) = self.prev_port.take() {
            let mut out = [0u64; 1];
            let _ = self.exec.execute("ioctl_piix4_port_sel", &[prev], &mut out);
        }
    }
}

impl SmbusBus for PawnioSmbus {
    fn read_byte_data(&mut self, addr: u8, reg: u8) -> Result<u8, XferError> {
        self.xfer("read byte data", addr, &[u64::from(addr), 1, u64::from(reg), PROTO_BYTE_DATA])
    }

    fn read_byte(&mut self, addr: u8) -> Result<u8, XferError> {
        self.xfer("receive byte", addr, &[u64::from(addr), 1, 0, PROTO_BYTE])
    }

    fn write_byte_data(&mut self, addr: u8, reg: u8, val: u8) -> Result<(), XferError> {
        if !write_allowed(&WriteKind::ByteData { addr, reg, val }) {
            return Err(XferError { what: "write refused by allowlist", addr, code: None });
        }
        self.xfer("write byte data", addr, &[u64::from(addr), 0, u64::from(reg), PROTO_BYTE_DATA, u64::from(val)])
            .map(|_| ())
    }

    fn write_byte(&mut self, addr: u8, val: u8) -> Result<(), XferError> {
        if !write_allowed(&WriteKind::Byte { addr, val }) {
            return Err(XferError { what: "write refused by allowlist", addr, code: None });
        }
        self.xfer("send byte", addr, &[u64::from(addr), 0, u64::from(val), PROTO_BYTE, u64::from(val)]).map(|_| ())
    }
}
