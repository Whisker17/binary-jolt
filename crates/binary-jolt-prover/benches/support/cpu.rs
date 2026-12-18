//! Process CPU deltas include all Rayon workers; CPU/wall is mean scheduled cores.

use std::time::Duration;
use thiserror::Error;

#[derive(Debug, Error)]
#[error("process CPU clock unavailable or non-monotone")]
pub struct CpuClockError;

pub fn read(enabled: bool) -> Option<Duration> {
    if !enabled {
        return Some(Duration::ZERO);
    }
    #[cfg(all(
        target_pointer_width = "64",
        any(target_os = "macos", target_os = "linux")
    ))]
    return native::read();
    #[cfg(not(all(
        target_pointer_width = "64",
        any(target_os = "macos", target_os = "linux")
    )))]
    None
}

#[cfg(all(
    target_pointer_width = "64",
    any(target_os = "macos", target_os = "linux")
))]
mod native {
    use std::{
        ffi::{c_int, c_long},
        time::Duration,
    };

    #[repr(C)]
    struct ClockTime {
        seconds: c_long,
        nanos: c_long,
    }

    // Platform CLOCK_PROCESS_CPUTIME_ID values and the 64-bit timespec ABI.
    #[cfg(target_os = "macos")]
    const PROCESS_CPU: c_int = 12;
    #[cfg(target_os = "linux")]
    const PROCESS_CPU: c_int = 2;

    unsafe extern "C" {
        fn clock_gettime(clock: c_int, time: *mut ClockTime) -> c_int;
    }

    pub(super) fn read() -> Option<Duration> {
        let mut time = ClockTime {
            seconds: 0,
            nanos: 0,
        };
        // SAFETY: clock_gettime writes one live, correctly aligned 64-bit timespec.
        if unsafe { clock_gettime(PROCESS_CPU, &raw mut time) } != 0 {
            return None;
        }
        let seconds = u64::try_from(time.seconds).ok()?;
        let nanos = u32::try_from(time.nanos).ok()?;
        (nanos < 1_000_000_000).then(|| Duration::new(seconds, nanos))
    }
}

pub fn delta(start: Option<Duration>, end: Option<Duration>) -> Option<Duration> {
    end?.checked_sub(start?)
}

pub fn add(total: Option<Duration>, elapsed: Option<Duration>) -> Option<Duration> {
    total?.checked_add(elapsed?)
}
