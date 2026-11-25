use pawnio::{Error, Library, probe};

#[test]
#[ignore = "needs PawnIO installed and admin"]
fn probe_and_no_module() {
    let p = probe();
    assert!(p.lib_loaded, "{p:?}");
    assert!(p.lib_version.is_some(), "{p:?}");
    assert!(p.driver_open, "{p:?}");
    assert!(p.error.is_none(), "{p:?}");
    let mut ex = Library::load().expect("load").open().expect("open");
    let mut out = [0u64; 1];
    assert!(matches!(ex.execute("ioctl_read_msr", &[0xC000_00E7], &mut out), Err(Error::NoModule)));
}
