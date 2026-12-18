//! Process-wide samples. Linux reports RSS in place of physical footprint.
#[cfg(target_os = "macos")]
use libc::{getpid, proc_pid_rusage, rusage_info_v4, RUSAGE_INFO_V4};
use libc::{getrusage, rusage, RUSAGE_SELF};
use serde::Serialize;
#[cfg(not(target_os = "macos"))]
use std::fs;
use std::{
    io::{Error, Result},
    mem::MaybeUninit,
    time::Instant,
};

pub const KIB: u64 = 1024;

#[derive(Clone, Copy, Default)]
pub struct ProcSnapshot {
    pub ri_instructions: Option<u64>,
    pub ri_cycles: Option<u64>,
    pub phys_footprint_bytes: Option<u64>,
    pub lifetime_max_phys_bytes: Option<u64>,
    pub resident_bytes: Option<u64>,
    pub peak_rss_bytes: u64,
}

pub fn sample_proc() -> Result<ProcSnapshot> {
    let mut usage = MaybeUninit::<rusage>::uninit();
    // SAFETY: getrusage writes a complete rusage on success.
    if unsafe { getrusage(RUSAGE_SELF, usage.as_mut_ptr()) } != 0 {
        return Err(Error::last_os_error());
    }
    // SAFETY: the call above succeeded.
    let usage = unsafe { usage.assume_init() };
    let raw = u64::try_from(usage.ru_maxrss).map_err(Error::other)?;
    Ok(snapshot(
        raw * if cfg!(target_os = "macos") { 1 } else { KIB },
    ))
}

#[cfg(target_os = "macos")]
fn snapshot(peak_rss_bytes: u64) -> ProcSnapshot {
    let mut info = MaybeUninit::<rusage_info_v4>::zeroed();
    // SAFETY: the buffer matches the requested V4 layout, and getpid has no preconditions.
    if unsafe { proc_pid_rusage(getpid(), RUSAGE_INFO_V4, info.as_mut_ptr().cast()) } != 0 {
        return ProcSnapshot {
            peak_rss_bytes,
            ..ProcSnapshot::default()
        };
    }
    // SAFETY: proc_pid_rusage returned success for the V4 buffer.
    let info = unsafe { info.assume_init() };
    ProcSnapshot {
        ri_instructions: Some(info.ri_instructions),
        ri_cycles: Some(info.ri_cycles),
        phys_footprint_bytes: Some(info.ri_phys_footprint),
        lifetime_max_phys_bytes: Some(info.ri_lifetime_max_phys_footprint),
        resident_bytes: Some(info.ri_resident_size),
        peak_rss_bytes,
    }
}

#[cfg(not(target_os = "macos"))]
fn snapshot(peak_rss_bytes: u64) -> ProcSnapshot {
    let resident_bytes = fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|status| {
            let rss = status
                .lines()
                .find_map(|line| line.strip_prefix("VmRSS:"))?;
            rss.split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?
                .checked_mul(KIB)
        });
    ProcSnapshot {
        resident_bytes,
        phys_footprint_bytes: resident_bytes,
        lifetime_max_phys_bytes: Some(peak_rss_bytes),
        peak_rss_bytes,
        ..ProcSnapshot::default()
    }
}

#[derive(Clone, Copy, Default, Serialize)]
pub struct Metrics {
    pub wall_ms: f64,
    pub ri_instructions: Option<u64>,
    pub ri_cycles: Option<u64>,
    pub entry_phys_kib: Option<u64>,
    pub exit_phys_kib: Option<u64>,
    pub exit_resident_kib: Option<u64>,
    pub max_phys_kib: Option<u64>,
    pub phys_footprint_delta_bytes: Option<i64>,
    pub rss_delta_bytes: Option<i64>,
}

impl Metrics {
    pub fn elapsed(start: Instant, before: ProcSnapshot) -> Result<Self> {
        Ok(Self::between(
            start.elapsed().as_secs_f64() * 1e3,
            before,
            sample_proc()?,
        ))
    }

    // The gap between entries must not contribute to process deltas.
    pub(super) fn then(self, next: Self) -> Self {
        Self {
            wall_ms: self.wall_ms + next.wall_ms,
            entry_phys_kib: self.entry_phys_kib,
            ri_instructions: self
                .ri_instructions
                .zip(next.ri_instructions)
                .map(|(a, b)| a + b),
            ri_cycles: self.ri_cycles.zip(next.ri_cycles).map(|(a, b)| a + b),
            phys_footprint_delta_bytes: self
                .phys_footprint_delta_bytes
                .zip(next.phys_footprint_delta_bytes)
                .map(|(a, b)| a + b),
            rss_delta_bytes: self
                .rss_delta_bytes
                .zip(next.rss_delta_bytes)
                .map(|(a, b)| a + b),
            ..next
        }
    }

    pub(super) fn between(wall_ms: f64, before: ProcSnapshot, after: ProcSnapshot) -> Self {
        let delta = |end: Option<u64>, start: Option<u64>| {
            i64::try_from(i128::from(end?) - i128::from(start?)).ok()
        };
        Self {
            wall_ms,
            ri_instructions: diff_opt(after.ri_instructions, before.ri_instructions),
            ri_cycles: diff_opt(after.ri_cycles, before.ri_cycles),
            entry_phys_kib: before.phys_footprint_bytes.map(|b| b / KIB),
            exit_phys_kib: after.phys_footprint_bytes.map(|b| b / KIB),
            exit_resident_kib: after.resident_bytes.map(|b| b / KIB),
            max_phys_kib: after.lifetime_max_phys_bytes.map(|b| b / KIB),
            phys_footprint_delta_bytes: delta(
                after.phys_footprint_bytes,
                before.phys_footprint_bytes,
            ),
            rss_delta_bytes: delta(after.resident_bytes, before.resident_bytes),
        }
    }
}

pub fn diff_opt(after: Option<u64>, before: Option<u64>) -> Option<u64> {
    Some(after?.saturating_sub(before?))
}
