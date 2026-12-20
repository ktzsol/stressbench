# Application icon

- `app-icon.png` is the only source image: a byte-identical copy of `data/icon.png` from the eframe 0.37.0 crate
  (upstream: `crates/eframe/data/icon.png` in https://github.com/emilk/egui; the eframe crate is licensed
  MIT OR Apache-2.0; artwork by Studio Gruhl for Rerun).
  SHA-256: `9e076c34e32a0b0ef35c62ebf6be8b5594a4601e7bcd478b681e9eff1f327973`
- Stressbench is not affiliated with or endorsed by the egui project or Rerun.
- To change the icon, replace `app-icon.png` (square PNG, at least 256 px; the generator refuses smaller art), run
  `cargo run -p gui --example make_icon`, then rebuild.
- `app-icon.ico` is generated from the PNG: never edit it by hand and never delete it (the build needs it to
  build the generator; restore it from git if lost). `cargo test -p gui --test app_icon` fails if the two drift apart.
