//! What the system says of memory, for the census: the PC's physical
//! memory and commit, the process's counters, hard page faults (the
//! process's and the system's), and the card's memory groups.

/// The PC: physical bytes, available physical bytes, commit in use, commit
/// limit.
pub(crate) fn machine() -> [u64; 4] {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data, its size set as the call wants.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a structure of the size given.
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return [0; 4];
    }
    [m.ullTotalPhys, m.ullAvailPhys, m.ullTotalPageFile.saturating_sub(m.ullAvailPageFile), m.ullTotalPageFile]
}

/// The process: working set, private commit, page faults (soft and hard).
pub(crate) fn process() -> [u64; 3] {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a plain structure, zeroed.
    let mut c: PROCESS_MEMORY_COUNTERS_EX = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX>() as u32;
    // SAFETY: our own process, a counters structure of the size given.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } == 0 {
        return [0; 3];
    }
    [c.WorkingSetSize as u64, c.PrivateUsage as u64, u64::from(c.PageFaultCount)]
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// `(class, buffer, bytes, bytes needed out)`: an NTSTATUS.
    fn NtQuerySystemInformation(class: u32, buffer: *mut std::ffi::c_void, bytes: u32, needed: *mut u32) -> i32;
}

/// `SystemProcessInformation`.
const PROCESSES: u32 = 5;
const LENGTH_MISMATCH: i32 = 0xC000_0004_u32 as i32;

/// From one record of the system's process list (`SYSTEM_PROCESS_INFORMATION`,
/// x64 layout): the next record's offset, the hard faults, the private
/// working set, the process id, the private commit.
fn record(bytes: &[u8]) -> Option<(usize, u64, u64, usize, u64)> {
    let u32_at = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    let u64_at = |at: usize| Some(u64::from_le_bytes(bytes.get(at..at + 8)?.try_into().ok()?));
    // NextEntryOffset 0, NumberOfThreads 4, WorkingSetPrivateSize 8,
    // HardFaultCount 16, ..., ImageName 56 (16 bytes), BasePriority 72,
    // UniqueProcessId 80, ..., PagefileUsage 184.
    Some((u32_at(0)? as usize, u64::from(u32_at(16)?), u64_at(8)?, u64_at(80)? as usize, u64_at(184)?))
}

/// Hard faults of this process and of every process since each started,
/// this process's private working set, and the private commit of every
/// process together; `None` if the system says no. `buffer` is kept
/// between calls.
pub(crate) fn hard_faults(buffer: &mut Vec<u8>) -> Option<[u64; 4]> {
    if buffer.len() < 1 << 20 {
        buffer.resize(1 << 20, 0);
    }
    for _ in 0..4 {
        let mut needed = 0u32;
        // SAFETY: a buffer of the length given.
        let status = unsafe { NtQuerySystemInformation(PROCESSES, buffer.as_mut_ptr().cast(), buffer.len() as u32, &mut needed) };
        if status == LENGTH_MISMATCH {
            buffer.resize((needed as usize).max(buffer.len()) + (256 << 10), 0);
            continue;
        }
        if status < 0 {
            return None;
        }
        return Some(sum(buffer));
    }
    None
}

/// The sums of a filled process list (pure, tested).
fn sum(buffer: &[u8]) -> [u64; 4] {
    let (mut at, mut out) = (0usize, [0u64; 4]);
    let me = std::process::id() as usize;
    while let Some((next, hard, private, pid, commit)) = buffer.get(at..).and_then(record) {
        out[1] += hard;
        out[3] += commit;
        if pid == me {
            out[0] = hard;
            out[2] = private;
        }
        if next == 0 {
            break;
        }
        at += next;
    }
    out
}

/// The card's memory groups for this process: the card's own memory used
/// and its budget, the PC's memory shared with the card used and its
/// budget; zeros before the device is made.
pub(crate) fn card() -> [u64; 4] {
    match crate::host::host().and_then(|h| h.video_memory_groups()) {
        Some([own, shared]) => [own[1], own[0], shared[1], shared[0]],
        None => [0; 4],
    }
}

/// The commit the PC has left, `VICTORY_RAM_COMMIT_NEED_MB` (17,000: the
/// process's measured peak, title included) and what it says: a warning
/// when there is less left than that (pure, tested). `processes`: the
/// private commit of every process together (0: not known).
pub(crate) fn commit_warning(machine: [u64; 4], processes: u64, need: u64) -> Option<String> {
    let free = machine[3].saturating_sub(machine[2]);
    (free < need).then(|| {
        format!(
            "the PC has {} MB of commit left (in use {} MB of a limit of {} MB; every process's private commit {} MB, owned by no process {} MB: kernel pools, sections and drivers), \
under the {} MB this runtime and the title have needed at their peak: allocations may fail while loading (VICTORY_RAM_COMMIT_NEED_MB; a larger page file, or a restart if commit owned by no process is high)",
            free >> 20,
            machine[2] >> 20,
            machine[3] >> 20,
            processes >> 20,
            machine[2].saturating_sub(processes) >> 20,
            need >> 20,
        )
    })
}

/// Once, early: [`commit_warning`], said whatever the switches.
pub(crate) fn warn_commit_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let need = std::env::var("VICTORY_RAM_COMMIT_NEED_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(17_000) << 20;
        let processes = hard_faults(&mut Vec::new()).map_or(0, |f| f[3]);
        if let Some(text) = commit_warning(machine(), processes, need) {
            tracing::warn!("{text}");
        }
    });
}

/// Every heap of the process: whether it is the process heap (the one
/// Rust's allocator and the C runtime use), and its bytes allocated,
/// committed and reserved (`HeapSummary`: the heap's own counters, a
/// moment under its lock).
pub(crate) fn heaps() -> Vec<(bool, [u64; 3])> {
    use windows_sys::Win32::System::Memory::{GetProcessHeap, GetProcessHeaps, HEAP_SUMMARY, HeapSummary};
    let mut handles = vec![std::ptr::null_mut(); 256];
    // SAFETY: a buffer of the count given.
    let n = unsafe { GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) } as usize;
    // SAFETY: a plain query.
    let process = unsafe { GetProcessHeap() };
    handles
        .iter()
        .take(n.min(handles.len()))
        .filter_map(|&h| {
            // SAFETY: plain data, its size set as the call wants.
            let mut s: HEAP_SUMMARY = unsafe { std::mem::zeroed() };
            s.cb = size_of::<HEAP_SUMMARY>() as u32;
            // SAFETY: a heap of this process and a summary of the size given.
            (unsafe { HeapSummary(h, 0, &mut s) } != 0)
                .then(|| (h == process, [s.cbAllocated as u64, s.cbCommitted as u64, s.cbReserved as u64]))
        })
        .collect()
}

/// The heaps for the census line, the largest committed first, six at
/// most (pure, tested).
pub(crate) fn say_heaps(heaps: &[(bool, [u64; 3])]) -> String {
    let mut h: Vec<&(bool, [u64; 3])> = heaps.iter().collect();
    h.sort_by(|a, b| b.1[1].cmp(&a.1[1]));
    let mb = |b: u64| b >> 20;
    let total: [u64; 3] = [0, 1, 2].map(|k| heaps.iter().map(|x| x.1[k]).sum());
    let parts: Vec<String> = h
        .iter()
        .take(6)
        .map(|(process, b)| {
            format!("{} {}/{}/{}", if *process { "process heap" } else { "heap" }, mb(b[0]), mb(b[1]), mb(b[2]))
        })
        .collect();
    format!(
        "{} heaps allocated/committed/reserved MB {}/{}/{} (committed and not allocated {} MB): {}",
        heaps.len(),
        mb(total[0]),
        mb(total[1]),
        mb(total[2]),
        mb(total[1].saturating_sub(total[0])),
        parts.join("; ")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_machine_and_the_process_are_counted() {
        let m = machine();
        assert!(m[0] > 0 && m[1] <= m[0] && m[3] >= m[2]);
        let p = process();
        assert!(p[0] > 0 && p[1] > 0);
    }

    #[test]
    fn hard_faults_find_this_process() {
        let mut buffer = Vec::new();
        let Some(f) = hard_faults(&mut buffer) else { return };
        assert!(f[1] >= f[0]);
        assert!(f[2] > 0, "this process has a private working set");
        assert!(f[3] >= process()[1] / 2, "every process's commit holds ours");
    }

    #[test]
    fn heaps_are_summed() {
        let v: Vec<u8> = vec![1; 1 << 20];
        let h = heaps();
        assert!(h.iter().any(|x| x.0 && x.1[1] >= x.1[0] && x.1[0] > 0), "{h:?}");
        drop(v);
        let mb = 1u64 << 20;
        let text = say_heaps(&[(false, [mb, 3 * mb, 8 * mb]), (true, [5 * mb, 9 * mb, 16 * mb])]);
        assert_eq!(text, "2 heaps allocated/committed/reserved MB 6/12/24 (committed and not allocated 6 MB): process heap 5/9/16; heap 1/3/8");
    }

    #[test]
    fn short_commit_is_warned_of() {
        let gb = 1u64 << 30;
        assert!(commit_warning([16 * gb, 8 * gb, 10 * gb, 40 * gb], 9 * gb, 17 * gb).is_none());
        let text = commit_warning([16 * gb, 8 * gb, 26 * gb, 37 * gb], 9 * gb, 17 * gb).expect("short");
        assert!(text.contains("11264 MB of commit left"), "{text}");
        assert!(text.contains("owned by no process 17408 MB"), "{text}");
    }

    #[test]
    fn a_process_list_sums_records() {
        // Two records: another process (3 hard faults), then this one (5).
        let mut b = vec![0u8; 2 * 256];
        b[0..4].copy_from_slice(&256u32.to_le_bytes());
        b[16..20].copy_from_slice(&3u32.to_le_bytes());
        b[80..88].copy_from_slice(&1u64.to_le_bytes());
        b[184..192].copy_from_slice(&(2u64 << 20).to_le_bytes());
        let me = std::process::id() as u64;
        b[256 + 8..256 + 16].copy_from_slice(&(7u64 << 20).to_le_bytes());
        b[256 + 16..256 + 20].copy_from_slice(&5u32.to_le_bytes());
        b[256 + 80..256 + 88].copy_from_slice(&me.to_le_bytes());
        b[256 + 184..256 + 192].copy_from_slice(&(3u64 << 20).to_le_bytes());
        assert_eq!(sum(&b), [5, 8, 7 << 20, 5 << 20]);
    }
}
