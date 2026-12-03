//! A class of bug, kept out by a scan of the sources: a host function that
//! has the kernel write into a buffer the title gave (a file or socket read,
//! a device control) must announce the write first
//! (`victory_gpu::kernel_writing` or `kernel_will_write`). The announcement
//! commits lazily reserved pages (`VICTORY_RAM_LAZY`) and opens guarded
//! blocks (`VICTORY_ADAPTIVE`, the guards); without it the kernel's write
//! fails instead of faulting into our handler, and the bytes are lost: the
//! title saw black clothing from a write into a page not yet committed.
//!
//! The test reads every source file of the crate, finds each forward to a
//! host function of the list, and requires the announcement in the same
//! function. Host functions that write small out-structures are not on the
//! list; add a function here when the HLE starts to forward one that fills a
//! caller's buffer of any size.

use std::path::{Path, PathBuf};

/// Host functions that fill a caller's buffer through the kernel.
const KERNEL_WRITERS: &[&str] = &[
    "ReadFile", "ReadFileEx", "ReadFileScatter", "NtReadFile", "fread", "_read", "recv", "recvfrom", "WSARecv", "WSARecvFrom",
    "DeviceIoControl", "ReadProcessMemory", "ReadConsoleA", "ReadConsoleW", "GetOverlappedResult",
];

fn sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("source dir").flatten() {
        let path = entry.path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// The text of each top-level or impl function of `text`, by its start line
/// (a line that begins a function at any indent).
fn functions(text: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let starts: Vec<usize> = lines
        .iter()
        .enumerate()
        .filter(|(_, l)| {
            let t = l.trim_start();
            t.starts_with("pub extern") || t.starts_with("extern \"") || t.starts_with("pub fn ") || t.starts_with("fn ") || t.starts_with("pub(crate) fn ") || t.starts_with("pub(crate) extern")
        })
        .map(|(i, _)| i)
        .collect();
    starts
        .iter()
        .enumerate()
        .map(|(k, &a)| {
            let b = starts.get(k + 1).copied().unwrap_or(lines.len());
            (a + 1, lines[a..b].join("
"))
        })
        .collect()
}

#[test]
fn every_forward_to_a_kernel_writer_announces_the_write() {
    let mut files = Vec::new();
    sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    assert!(files.len() > 10, "found the sources");
    let mut forwards = 0;
    let mut missing = Vec::new();
    for file in files {
        // (This file names them all.)
        if file.ends_with("kernel_writers.rs") {
            continue;
        }
        let text = std::fs::read_to_string(&file).expect("a source file");
        for (line, body) in functions(&text) {
            for name in KERNEL_WRITERS {
                if !body.contains(&format!("\"{name}\":")) || !body.contains("host!(") {
                    continue;
                }
                forwards += 1;
                if !body.contains("kernel_writing(") && !body.contains("kernel_will_write(") {
                    missing.push(format!("{}:{line}: forwards {name} with no kernel_writing/kernel_will_write", file.display()));
                }
            }
        }
    }
    assert!(forwards >= 2, "the scan finds the known forwards (ReadFile, fread): {forwards}");
    assert!(missing.is_empty(), "{}", missing.join("
"));
}

#[test]
fn the_scan_sees_a_forward_without_the_announcement() {
    let bad = "pub extern \"system\" fn Recv() {
    host!(\"ws2_32.dll\", \"recv\": extern \"system\" fn())();
}
";
    let found = functions(bad);
    assert_eq!(found.len(), 1);
    assert!(found[0].1.contains("\"recv\":") && !found[0].1.contains("kernel_writing("));
}
