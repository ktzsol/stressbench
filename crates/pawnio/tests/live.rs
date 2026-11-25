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

#[test]
#[ignore = "needs PawnIO installed and admin"]
fn amd_family17_mperf() {
    let Ok(path) = std::env::var("STRESSBENCH_PAWNIO_MODULE") else {
        println!("STRESSBENCH_PAWNIO_MODULE not set; skipping");
        return;
    };
    let blob = std::fs::read(path).expect("read module");
    let mut ex = Library::load().expect("load").open().expect("open");
    ex.load_module(&blob).expect("load_module");
    let mut a = [0u64; 1];
    assert_eq!(ex.execute("ioctl_read_msr", &[0xC000_00E7], &mut a).expect("read 1"), 1);
    assert_ne!(a[0], 0);
    std::thread::sleep(std::time::Duration::from_millis(10));
    let mut b = [0u64; 1];
    assert_eq!(ex.execute("ioctl_read_msr", &[0xC000_00E7], &mut b).expect("read 2"), 1);
    assert!(b[0] > a[0], "{} !> {}", b[0], a[0]);
    assert!(matches!(ex.load_module(&blob), Err(Error::AlreadyLoaded)));
}
