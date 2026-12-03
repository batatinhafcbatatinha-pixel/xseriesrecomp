//! The title's `QueryPerformanceCounter`: the host's, less the time the
//! runtime held the title (`victory_gpu::title_clock`, e.g. while the frame
//! recorder writes a capture). Without a hold it is the host's counter.
//! The frequency is the host's (`QueryPerformanceFrequency` is not ours).

use crate::{HleModule, hle_export};

/// The title's counter (see the module).
///
/// # Safety
/// `count` is null or points at an i64 the title owns.
#[allow(non_snake_case)]
pub unsafe extern "system" fn QueryPerformanceCounter(count: *mut i64) -> i32 {
    if count.is_null() {
        return 0;
    }
    let mut host = 0i64;
    // SAFETY: writes one i64 of ours.
    let done = unsafe { windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut host) };
    // SAFETY: the title's pointer, checked above.
    unsafe { count.write(victory_gpu::title_clock::title_ticks(host)) };
    done
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "clock",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-profile-*"],
        exports: vec![hle_export!(QueryPerformanceCounter)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_counter_moves_on_without_a_hold() {
        let (mut a, mut b) = (0i64, 0i64);
        // SAFETY: our own i64s.
        unsafe {
            assert_eq!(QueryPerformanceCounter(&mut a), 1);
            assert_eq!(QueryPerformanceCounter(&mut b), 1);
            assert_eq!(QueryPerformanceCounter(std::ptr::null_mut()), 0);
        }
        assert!(b >= a && a > 0);
    }

    #[test]
    fn the_title_finds_ours_under_its_api_set() {
        let ours = crate::registry::lookup("api-ms-win-core-profile-l1-1-0.dll", "QueryPerformanceCounter");
        assert_eq!(ours, Some(QueryPerformanceCounter as *const () as usize));
    }
}
