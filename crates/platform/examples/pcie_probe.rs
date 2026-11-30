//! Dev probe: PCIe link state of PCI devices and the controller behind each physical drive.
//! Usage: pcie_probe [--watch <secs>] [--interval-ms <ms>] [--all]
use platform::pcie::{self, PciDevice, PcieLink};
use std::time::{Duration, Instant};

fn speed(raw: Option<u32>) -> String {
    match raw {
        None => "?".into(),
        Some(r) => match pcie::speed_gts(r) {
            Some(g) => format!("G{r}({g})"),
            None => format!("raw={r}"),
        },
    }
}

fn width(raw: Option<u32>) -> String {
    raw.map_or_else(|| "x?".into(), |w| format!("x{w}"))
}

fn link_line(l: &PcieLink) -> String {
    format!(
        "cur {} {} / max {} {}  spec={}{}",
        speed(l.cur_speed),
        width(l.cur_width),
        speed(l.max_speed),
        width(l.max_width),
        l.spec_version.map_or_else(|| "?".into(), |v| v.to_string()),
        if l.degraded() { "  [DEGRADED]" } else { "" },
    )
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn bdf(d: &PciDevice) -> String {
    match (d.bus, d.device, d.function) {
        (Some(b), Some(d), Some(f)) => format!("{b:02x}:{d:02x}.{f}"),
        _ => "??:??.?".into(),
    }
}

fn port_line(instance_id: &str) -> String {
    let Ok(anc) = pcie::ancestors(instance_id) else { return "port: none".into() };
    let Some(p) = anc.iter().find(|a| a.len() >= 4 && a[..4].eq_ignore_ascii_case("PCI\\")) else {
        return "port: none".into();
    };
    match pcie::link_for_instance(p) {
        Ok(l) => format!("port: {p}  {}", link_line(&l)),
        Err(e) => format!("port: {p}  ({e})"),
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut watch = 0u64;
    let mut interval_ms = 500u64;
    let mut all = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--watch" => watch = args.next().ok_or("--watch needs a value")?.parse()?,
            "--interval-ms" => interval_ms = args.next().ok_or("--interval-ms needs a value")?.parse()?,
            "--all" => all = true,
            other => return Err(format!("unknown argument {other}").into()),
        }
    }

    let devices = pcie::enumerate_pci()?;
    println!("{} PCI devices", devices.len());
    let mut watched: Vec<(String, PcieLink)> = Vec::new();
    for d in &devices {
        if !(all || d.has_link()) {
            continue;
        }
        println!("{}  {}  {}", bdf(d), d.instance_id, link_line(&d.link));
        for (name, p) in &d.undecoded {
            println!("    {name} ty={:#x} bytes={}", p.ty, hex(&p.bytes));
        }
        println!("    {}", port_line(&d.instance_id));
        if d.link.max_speed.is_some() {
            watched.push((d.instance_id.clone(), d.link.clone()));
        }
    }

    println!("-- drives");
    for drv in platform::nvme::list_drives() {
        println!("PhysicalDrive{} {} bus_type={}", drv.index, drv.model, drv.bus_type);
        match pcie::pci_controller_for_disk(drv.index) {
            Ok(Some(c)) => {
                println!("    controller: {c}");
                if let Ok(Some(disk)) = pcie::disk_instance_id(drv.index) {
                    println!("    chain: {:?}", pcie::ancestors(&disk).unwrap_or_default());
                }
                match pcie::link_for_instance(&c) {
                    Ok(l) => println!("    {}", link_line(&l)),
                    Err(e) => println!("    link: {e}"),
                }
                println!("    {}", port_line(&c));
            }
            Ok(None) => println!("    controller: none"),
            Err(e) => println!("    controller: error {e}"),
        }
    }

    if watch > 0 {
        println!("-- watching {} devices for {watch}s every {interval_ms} ms", watched.len());
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(watch) {
            std::thread::sleep(Duration::from_millis(interval_ms));
            for (id, last) in &mut watched {
                let Ok(now) = pcie::link_for_instance(id) else { continue };
                if now.cur_speed != last.cur_speed || now.cur_width != last.cur_width {
                    println!("t={:.1}s {id}  {}", start.elapsed().as_secs_f64(), link_line(&now));
                    *last = now;
                }
            }
        }
    }
    println!(
        "under load, compare with: nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv -l 1"
    );
    Ok(())
}
