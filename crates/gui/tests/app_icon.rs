//! The committed app-icon.ico must be the one derived from app-icon.png.
use gui::app_icon::{build_ico, window_icon, ICO_SIZES, SOURCE_PNG};
use image::ImageFormat;

const REGEN: &str = "run `cargo run -p gui --example make_icon` and commit crates/gui/assets/app-icon.ico";
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
const DIR_LEN: usize = 6;
const ENTRY_LEN: usize = 16;

fn committed_ico() -> Vec<u8> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets").join("app-icon.ico");
    std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}; {REGEN}", path.display()))
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}

fn u32_at(b: &[u8], at: usize) -> usize {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize
}

/// (entry header bytes, payload bytes) for entry `i`.
fn entry(b: &[u8], i: usize) -> (&[u8], &[u8]) {
    let at = DIR_LEN + i * ENTRY_LEN;
    let (len, off) = (u32_at(b, at + 8), u32_at(b, at + 12));
    (&b[at..at + ENTRY_LEN], &b[off..off + len])
}

#[test]
fn ico_matches_source() {
    let committed = committed_ico();
    let fresh = build_ico(SOURCE_PNG).expect("build_ico on the source icon");
    let stale = || format!("app-icon.ico is out of date with app-icon.png: {REGEN}");
    assert_eq!(committed[..DIR_LEN], fresh[..DIR_LEN], "{}", stale());
    for i in 0..ICO_SIZES.len() {
        let (ch, cp) = entry(&committed, i);
        let (fh, fp) = entry(&fresh, i);
        if ICO_SIZES[i] >= 256 {
            // bytesInRes (8..12) and imageOffset (12..16) depend on the PNG encoder; compare pixels instead.
            assert_eq!(ch[..8], fh[..8], "entry {i} header: {}", stale());
            let c = image::load_from_memory_with_format(cp, ImageFormat::Png).expect("committed 256 px PNG").to_rgba8();
            let f = image::load_from_memory_with_format(fp, ImageFormat::Png).expect("fresh 256 px PNG").to_rgba8();
            assert_eq!(c.dimensions(), f.dimensions(), "256 px entry size: {}", stale());
            assert!(c.as_raw() == f.as_raw(), "256 px entry pixels differ: {}", stale());
        } else {
            assert_eq!(ch, fh, "entry {i} header: {}", stale());
            assert!(cp == fp, "{0}x{0} entry payload differs: {1}", ICO_SIZES[i], stale());
        }
    }
}

#[test]
fn ico_has_standard_sizes() {
    let b = committed_ico();
    assert_eq!(u16_at(&b, 0), 0, "reserved");
    assert_eq!(u16_at(&b, 2), 1, "type must be 1 (icon)");
    assert_eq!(u16_at(&b, 4) as usize, ICO_SIZES.len(), "entry count");
    for (i, &size) in ICO_SIZES.iter().enumerate() {
        let at = DIR_LEN + i * ENTRY_LEN;
        let dim = |v: u8| if v == 0 { 256 } else { v as u32 };
        assert_eq!(dim(b[at]), size, "entry {i} width");
        assert_eq!(dim(b[at + 1]), size, "entry {i} height");
        assert_eq!(u16_at(&b, at + 6), 32, "entry {i} bitCount");
        let (len, off) = (u32_at(&b, at + 8), u32_at(&b, at + 12));
        assert!(len > 0 && off + len <= b.len(), "entry {i} out of bounds");
        let payload = &b[off..off + len];
        if size == 256 {
            assert_eq!(payload[..8], PNG_SIGNATURE, "256 px entry must be a PNG");
        } else {
            assert_eq!(u32_at(payload, 0), 40, "{size} px entry must start with a 40-byte BITMAPINFOHEADER");
        }
    }
}

#[test]
fn window_icon_is_full_source() {
    let icon = window_icon().expect("window_icon decodes the source PNG");
    let src = image::load_from_memory_with_format(SOURCE_PNG, ImageFormat::Png).expect("decode source PNG");
    assert_eq!((icon.width, icon.height), (src.width(), src.height()));
    assert_eq!(icon.width, icon.height, "window icon must be square");
    assert!(icon.width >= 256, "window icon smaller than 256 px");
    assert_eq!(icon.rgba.len(), (icon.width * icon.height * 4) as usize);
}
