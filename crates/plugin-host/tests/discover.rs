#![cfg(feature = "dynamic")]

use engine::Registry;
use plugin_host::{PluginSource, load_into_with};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const ID: &str = "cpu.sample.xorshift";

fn sample_dll() -> PathBuf {
    static ONCE: OnceLock<PathBuf> = OnceLock::new();
    ONCE.get_or_init(|| {
        let root = std::path::absolute(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).expect("workspace root");
        let target = root.join("target").join("plugin-sample-test");
        let out = std::process::Command::new(env!("CARGO"))
            .args(["build", "-p", "plugin-sample", "--target-dir"])
            .arg(&target)
            .current_dir(&root)
            .output()
            .expect("spawn cargo");
        assert!(out.status.success(), "building plugin-sample failed:\n{}", String::from_utf8_lossy(&out.stderr));
        std::path::absolute(target.join("debug").join("plugin_sample.dll")).expect("dll path")
    })
    .clone()
}

/// Fresh `<tmp>/<test>/plugins` directory; returns (root, plugins dir).
fn tmp(test: &str) -> (PathBuf, PathBuf) {
    let root = std::env::temp_dir().join(format!("sb-discover-{}-{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("plugins");
    std::fs::create_dir_all(&dir).unwrap();
    (root, dir)
}

fn copy_to(dir: &Path, name: &str) -> PathBuf {
    let p = dir.join(name);
    std::fs::copy(sample_dll(), &p).unwrap();
    p
}

fn safe(_: &Path) -> Result<bool, String> {
    Ok(false)
}

#[test]
fn d01_scanned_load() {
    let (_root, dir) = tmp("d01");
    copy_to(&dir, "sample.dll");
    let mut reg = Registry::new();
    let r = load_into_with(&mut reg, Some(&dir), &[], &safe).unwrap();
    assert!(reg.get(ID).is_some());
    assert!(r.notices.is_empty(), "{:?}", r.notices);
    let p = r.provenance(ID).expect("provenance");
    assert_eq!(p.source, PluginSource::Scanned);
    assert_eq!(p.path, dir.join("sample.dll"));
}

#[test]
fn d02_writable_dir_refused() {
    let (_root, dir) = tmp("d02");
    copy_to(&dir, "sample.dll");
    let mut reg = Registry::new();
    let d = dir.clone();
    let r = load_into_with(&mut reg, Some(&dir), &[], &move |p| Ok(p == d)).unwrap();
    assert!(reg.get(ID).is_none());
    assert!(r.loaded.is_empty());
    assert_eq!(r.notices.len(), 1);
    assert!(r.notices[0].contains("writable by non-administrators"), "{:?}", r.notices);
}

#[test]
fn d03_check_error_refused() {
    let (_root, dir) = tmp("d03");
    copy_to(&dir, "sample.dll");
    let mut reg = Registry::new();
    let d = dir.clone();
    let r = load_into_with(&mut reg, Some(&dir), &[], &move |p| if p == d { Err("boom".into()) } else { Ok(false) }).unwrap();
    assert!(reg.get(ID).is_none());
    assert_eq!(r.notices.len(), 1);
    assert!(r.notices[0].contains("could not be checked"), "{:?}", r.notices);
}

#[test]
fn d04_nothing_to_load_is_silent() {
    let (root, dir) = tmp("d04");
    let mut reg = Registry::new();
    let r = load_into_with(&mut reg, Some(&dir), &[], &safe).unwrap();
    assert!(r.loaded.is_empty() && r.notices.is_empty());
    let r = load_into_with(&mut reg, Some(&root.join("missing")), &[], &safe).unwrap();
    assert!(r.loaded.is_empty() && r.notices.is_empty());
    let r = load_into_with(&mut reg, None, &[], &safe).unwrap();
    assert!(r.loaded.is_empty() && r.notices.is_empty());
}

#[test]
fn d05_garbage_dll_does_not_block_others() {
    let (_root, dir) = tmp("d05");
    std::fs::write(dir.join("a_bad.dll"), b"not a dll").unwrap();
    copy_to(&dir, "b_good.dll");
    let mut reg = Registry::new();
    let r = load_into_with(&mut reg, Some(&dir), &[], &safe).unwrap();
    assert!(reg.get(ID).is_some());
    assert_eq!(r.notices.len(), 1);
    assert!(r.notices[0].contains("failed to load"), "{:?}", r.notices);
}

#[test]
fn d06_explicit_bad_paths_are_fatal() {
    let mut reg = Registry::new();
    assert!(load_into_with(&mut reg, None, &[PathBuf::from("rel\\x.dll")], &safe).is_err());
    let (root, _dir) = tmp("d06");
    assert!(load_into_with(&mut reg, None, &[root.join("nope.dll")], &safe).is_err());
}

#[test]
fn d07_explicit_equal_to_scanned_loads_once() {
    let (_root, dir) = tmp("d07");
    let p = copy_to(&dir, "sample.dll");
    let mut reg = Registry::new();
    let r = load_into_with(&mut reg, Some(&dir), &[p.clone(), p], &safe).unwrap();
    assert_eq!(r.loaded.len(), 1);
    assert_eq!(r.loaded[0].source, PluginSource::Explicit);
    assert!(r.notices.is_empty(), "{:?}", r.notices);
    assert!(reg.get(ID).is_some());
}

#[test]
fn d08_scanned_duplicates_report_notice() {
    let (_root, dir) = tmp("d08");
    copy_to(&dir, "a.dll");
    copy_to(&dir, "b.dll");
    let mut reg = Registry::new();
    let r = load_into_with(&mut reg, Some(&dir), &[], &safe).unwrap();
    assert_eq!(r.provenance(ID).unwrap().path, dir.join("a.dll"));
    assert_eq!(r.notices.len(), 1);
    assert!(r.notices[0].contains("not registered"), "{:?}", r.notices);
}

#[test]
fn d09_explicit_beats_scanned() {
    let (root, dir) = tmp("d09");
    copy_to(&dir, "sample.dll");
    let ext = copy_to(&root, "ext.dll");
    let mut reg = Registry::new();
    let r = load_into_with(&mut reg, Some(&dir), std::slice::from_ref(&ext), &safe).unwrap();
    let p = r.provenance(ID).unwrap();
    assert_eq!(p.source, PluginSource::Explicit);
    assert_eq!(p.path, ext);
    assert_eq!(r.notices.len(), 1);
    assert!(r.notices[0].contains("not registered"), "{:?}", r.notices);
}

#[test]
fn d10_two_explicit_copies_collide() {
    let (root, _dir) = tmp("d10");
    let a = copy_to(&root, "a.dll");
    let b = copy_to(&root, "b.dll");
    let mut reg = Registry::new();
    assert!(load_into_with(&mut reg, None, &[a, b], &safe).is_err());
}

#[test]
fn d11_explicit_inside_writable_dir_is_silent() {
    let (_root, dir) = tmp("d11");
    let p = copy_to(&dir, "x.dll");
    let mut reg = Registry::new();
    let d = dir.clone();
    let r = load_into_with(&mut reg, Some(&dir), &[p], &move |q| Ok(q == d)).unwrap();
    assert_eq!(r.provenance(ID).unwrap().source, PluginSource::Explicit);
    assert!(!r.notices.iter().any(|n| n.contains("not loading")), "{:?}", r.notices);
}

#[test]
fn d12_second_copy_in_writable_dir_counted_once() {
    let (_root, dir) = tmp("d12");
    let p = copy_to(&dir, "x.dll");
    copy_to(&dir, "y.dll");
    let mut reg = Registry::new();
    let d = dir.clone();
    let r = load_into_with(&mut reg, Some(&dir), &[p], &move |q| Ok(q == d)).unwrap();
    let n: Vec<_> = r.notices.iter().filter(|n| n.contains("not loading 1 plugin(s)")).collect();
    assert_eq!(n.len(), 1, "{:?}", r.notices);
}

#[test]
fn d13_explicit_check_error_warns_but_loads() {
    let (root, _dir) = tmp("d13");
    let p = copy_to(&root, "e.dll");
    let mut reg = Registry::new();
    let r = load_into_with(&mut reg, None, &[p], &|_| Err("boom".into())).unwrap();
    assert!(reg.get(ID).is_some());
    assert!(r.notices.iter().any(|n| n.contains("could not be checked: boom")), "{:?}", r.notices);
}
