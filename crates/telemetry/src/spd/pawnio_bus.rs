//! PawnIO-backed SMBus master.
use super::SpdError;
use super::bus::{SmbusBus, WriteKind, XferError, write_allowed};
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

const PROTO_BYTE: u64 = 1;
const PROTO_BYTE_DATA: u64 = 2;
/// `XferError::what` of a transfer attempted after a console control event ended the session.
const INTERRUPTED: &str = "transfer after a console interrupt";

/// The one call into the PawnIO module the port logic needs; a seam so it can be tested without hardware.
trait Exec: Send {
    fn execute(&mut self, name: &str, input: &[u64], output: &mut [u64]) -> Result<usize, pawnio::Error>;
}

impl Exec for pawnio::Executor {
    fn execute(&mut self, name: &str, input: &[u64], output: &mut [u64]) -> Result<usize, pawnio::Error> {
        pawnio::Executor::execute(self, name, input, output)
    }
}

/// The executor, the PIIX4 port to put back, and whether a console control event has ended the session. Behind one
/// lock so a transfer, the port switch, the restore and the console hook never overlap.
struct Port<E: Exec> {
    exec: E,
    /// The port that was selected before this session switched it; None while nothing was switched or after the
    /// restore.
    prev_port: Option<u64>,
    /// A console control event ended the session: the port was put back and no transfer may reach the bus any more.
    interrupted: bool,
}

impl<E: Exec> Port<E> {
    /// The PIIX4 port in use; None when the module does not answer.
    fn current(&mut self) -> Option<u64> {
        let mut out = [0u64; 1];
        self.exec.execute("ioctl_piix4_port_sel", &[u64::MAX], &mut out).ok().map(|_| out[0])
    }

    /// Switches to port `want` (`cur` is the port in use) and remembers `cur` for the restore. `Ok(false)` when a
    /// console control event came first: the bus is not touched.
    fn select(&mut self, cur: u64, want: u8) -> Result<bool, pawnio::Error> {
        if self.interrupted {
            return Ok(false);
        }
        let mut prev = [0u64; 1];
        self.exec.execute("ioctl_piix4_port_sel", &[u64::from(want)], &mut prev)?;
        self.prev_port = Some(cur);
        Ok(true)
    }

    /// Puts the port back, once; best effort.
    fn restore(&mut self) {
        if let Some(prev) = self.prev_port.take() {
            let mut out = [0u64; 1];
            let _ = self.exec.execute("ioctl_piix4_port_sel", &[prev], &mut out);
        }
    }

    /// A console control event: puts the port back and refuses every later transfer and port switch.
    fn interrupt(&mut self) {
        self.restore();
        self.interrupted = true;
    }

    fn xfer(&mut self, what: &'static str, addr: u8, input: &[u64]) -> Result<u8, XferError> {
        if self.interrupted {
            return Err(XferError { what: INTERRUPTED, addr, code: None });
        }
        let mut out = [0u64; 5];
        match self.exec.execute("ioctl_smbus_xfer", input, &mut out) {
            Ok(_) => Ok((out[0] & 0xFF) as u8),
            Err(e) => Err(xfer_err(what, addr, &e)),
        }
    }
}

/// SMBus master over the PawnIO SmbusPIIX4 / SmbusI801 module. The caller must hold the SMBus mutex.
pub struct PawnioSmbus {
    shared: Arc<Mutex<Port<pawnio::Executor>>>,
    /// Loaded module: "SmbusPIIX4" or "SmbusI801".
    pub module: &'static str,
    /// `ioctl_identity` output (informational).
    pub identity: [u64; 3],
    /// PIIX4 port in use (None for I801 or when unreadable).
    pub port: Option<u8>,
    /// Puts the PIIX4 port back when the console ends the process; only present while the port is switched.
    hook: Option<platform::ConsoleCtrlHook>,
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
    /// is never switched. A switched port is put back when the bus is dropped and when the console ends the process
    /// (Ctrl+C, window close, logoff, shutdown).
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
        let shared = Arc::new(Mutex::new(Port { exec, prev_port: None, interrupted: false }));
        let mut bus = PawnioSmbus { shared: Arc::clone(&shared), module, identity: [0; 3], port: None, hook: None };
        let mut id = [0u64; 3];
        if bus.lock().exec.execute("ioctl_identity", &[], &mut id).is_ok() {
            bus.identity = id;
        }
        // Its own statement: the lock must not stay held through the port switch below.
        let current = if module == "SmbusPIIX4" { bus.lock().current() } else { None };
        if let Some(cur) = current {
            bus.port = u8::try_from(cur).ok();
            if let Some(want) = port
                && u64::from(want) != cur
            {
                // The hook goes in first: the port is never switched without a way to put it back. It waits for a
                // transfer in flight (the lock), puts the port back and makes every later transfer fail, so the scan
                // cannot go on reading the wrong port or re-select a page after the port moved; the event then
                // proceeds to the default action and the process ends.
                let hook = platform::ConsoleCtrlHook::register(move || {
                    shared.lock().unwrap_or_else(|e| e.into_inner()).interrupt();
                })
                .map_err(|e| SpdError::PortGuard(e.to_string()))?;
                bus.hook = Some(hook);
                // The select records the port to restore under the same lock the hook takes: there is no moment in
                // which the port is switched but would not be put back.
                let selected = bus.lock().select(cur, want);
                match selected {
                    Ok(true) => bus.port = Some(want),
                    // A console event arrived first: the port stays as it is, later transfers fail as interrupted.
                    Ok(false) => {}
                    Err(e) => return Err(e.into()),
                }
            }
        }
        Ok(bus)
    }

    /// The session's port state, also after a panic of another holder.
    fn lock(&self) -> MutexGuard<'_, Port<pawnio::Executor>> {
        self.shared.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// I801 SPD write-disable flag; None on PIIX4 or on failure.
    pub fn write_protected(&mut self) -> Option<bool> {
        if self.module != "SmbusI801" {
            return None;
        }
        let mut out = [0u64; 1];
        self.lock().exec.execute("ioctl_write_protection", &[], &mut out).ok().map(|_| out[0] != 0)
    }

    /// One transfer, holding the lock for exactly one ioctl.
    fn xfer(&mut self, what: &'static str, addr: u8, input: &[u64]) -> Result<u8, XferError> {
        self.lock().xfer(what, addr, input)
    }
}

impl Drop for PawnioSmbus {
    fn drop(&mut self) {
        self.lock().restore();
        // Only now, with the lock released: dropping the hook waits for a handler that is running right now, and that
        // handler waits for this lock.
        drop(self.hook.take());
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

#[cfg(test)]
mod tests {
    use super::*;

    type Calls = Arc<Mutex<Vec<(String, Vec<u64>)>>>;

    /// Records every call; answers the port query with `current`; fails the port selection when told to.
    struct FakeExec {
        calls: Calls,
        current: u64,
        fail_select: bool,
    }

    impl Exec for FakeExec {
        fn execute(&mut self, name: &str, input: &[u64], output: &mut [u64]) -> Result<usize, pawnio::Error> {
            self.calls.lock().unwrap().push((name.to_string(), input.to_vec()));
            if name == "ioctl_piix4_port_sel" {
                if input == [u64::MAX] {
                    output[0] = self.current;
                } else if self.fail_select {
                    return Err(pawnio::Error::Hresult { call: "execute", hr: 0x8000_4005 });
                }
            }
            Ok(1)
        }
    }

    fn port(current: u64, fail_select: bool) -> (Port<FakeExec>, Calls) {
        let calls = Calls::default();
        let exec = FakeExec { calls: Arc::clone(&calls), current, fail_select };
        (Port { exec, prev_port: None, interrupted: false }, calls)
    }

    fn sel(v: u64) -> (String, Vec<u64>) {
        ("ioctl_piix4_port_sel".to_string(), vec![v])
    }

    fn recorded(calls: &Calls) -> Vec<(String, Vec<u64>)> {
        calls.lock().unwrap().clone()
    }

    #[test]
    fn select_then_restore_puts_the_port_back_once() {
        let (mut p, calls) = port(0, false);
        assert_eq!(p.current(), Some(0));
        assert!(p.select(0, 1).unwrap());
        p.restore();
        assert_eq!(recorded(&calls), [sel(u64::MAX), sel(1), sel(0)]);
        p.restore();
        assert_eq!(recorded(&calls).len(), 3, "a second restore adds no call");
    }

    #[test]
    fn interrupt_restores_once_and_refuses_later_transfers() {
        let (mut p, calls) = port(0, false);
        assert!(p.select(0, 1).unwrap());
        p.interrupt();
        // The restore of the Drop path after a Ctrl+C finds nothing left to do.
        p.restore();
        assert_eq!(recorded(&calls), [sel(1), sel(0)]);
        let e = p.xfer("read byte data", 0x50, &[0x50, 1, 0, PROTO_BYTE_DATA]).unwrap_err();
        assert_eq!(e.what, INTERRUPTED);
        assert_eq!(e.addr, 0x50);
        assert_eq!(recorded(&calls).len(), 2, "no bus access after the interrupt");
    }

    #[test]
    fn interrupt_before_select_leaves_the_port_alone() {
        let (mut p, calls) = port(0, false);
        p.interrupt();
        assert!(!p.select(0, 1).unwrap());
        p.restore();
        assert!(recorded(&calls).is_empty());
        assert_eq!(p.prev_port, None);
    }

    #[test]
    fn a_failing_select_leaves_nothing_to_restore() {
        let (mut p, calls) = port(0, true);
        assert!(p.select(0, 1).is_err());
        assert_eq!(p.prev_port, None);
        p.restore();
        assert_eq!(recorded(&calls), [sel(1)], "only the failed select reached the module");
    }

    #[test]
    fn without_a_select_there_is_no_port_call() {
        let (mut p, calls) = port(0, false);
        p.restore();
        p.interrupt();
        assert!(recorded(&calls).is_empty());
    }

    #[test]
    fn a_console_event_waits_for_the_transfer_in_flight() {
        let (p, calls) = port(0, false);
        let shared = Arc::new(Mutex::new(p));
        assert!(shared.lock().unwrap().select(0, 1).unwrap());
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let in_transfer = {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || {
                let mut g = shared.lock().unwrap_or_else(|e| e.into_inner());
                held_tx.send(()).unwrap();
                // Long enough for the other thread to be waiting for the lock.
                std::thread::sleep(std::time::Duration::from_millis(100));
                g.xfer("read byte data", 0x50, &[0x50, 1, 0, PROTO_BYTE_DATA]).unwrap();
            })
        };
        held_rx.recv().unwrap();
        // The closure of the console hook.
        let hook = {
            let shared = Arc::clone(&shared);
            move || shared.lock().unwrap_or_else(|e| e.into_inner()).interrupt()
        };
        hook();
        in_transfer.join().unwrap();
        let names: Vec<(String, Vec<u64>)> = recorded(&calls);
        assert_eq!(names[0], sel(1));
        assert_eq!(names[1].0, "ioctl_smbus_xfer", "the transfer in flight completes first");
        assert_eq!(names[2], sel(0), "then the port is put back");
        assert_eq!(names.len(), 3);
        let after = shared.lock().unwrap().xfer("read byte", 0x50, &[0x50, 1, 0, PROTO_BYTE]).unwrap_err();
        assert_eq!(after.what, INTERRUPTED);
    }
}
