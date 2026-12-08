//! Dev probe: NVAPI physical GPUs, the raw ClientVoltRails status words and the decoded core voltage.
//! Usage: nvapi_probe
use platform::nvapi;

fn main() {
    let gpus = match nvapi::gpus() {
        Ok(g) => g,
        Err(e) => {
            println!("gpus(): {e}");
            std::process::exit(1);
        }
    };
    println!("{} NVAPI GPU(s)", gpus.len());
    for (i, g) in gpus.iter().enumerate() {
        println!("gpu{i}: bus {} ({:#x})", g.bus, g.bus);
        match nvapi::raw_volt_rails(g.bus) {
            Ok(words) => {
                for (n, w) in words.iter().enumerate() {
                    println!("  word {n:>2} (+{:#04x}) = {w:#010x} ({w})", n * 4);
                }
            }
            Err(e) => println!("  raw_volt_rails: {e}"),
        }
        match nvapi::core_voltage(g.bus) {
            Ok(v) => println!("  core_voltage = {v:.4} V"),
            Err(e) => println!("  core_voltage: {e}"),
        }
    }
}
