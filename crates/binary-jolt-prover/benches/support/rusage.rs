//! Process CPU accounting includes all threads in the process, including Rayon workers.

pub(super) mod stage_cpu;

use libc::{rusage as RawUsage, suseconds_t as Microseconds, time_t as Seconds, RUSAGE_SELF};
use std::error::Error as StdError;
use std::fmt::{Display, Formatter, Result as FmtResult, Write as _};
use std::io::Error as IoError;
use std::mem::MaybeUninit;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error(pub String);

impl Display for Error {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        self.0.fmt(f)
    }
}

impl StdError for Error {}

/// Raw `RUSAGE_SELF` CPU counters. Microseconds must be in `0..1_000_000`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub user_sec: Seconds,
    pub user_usec: Microseconds,
    pub system_sec: Seconds,
    pub system_usec: Microseconds,
}

impl Sample {
    pub fn read() -> Result<Self, Error> {
        let mut raw = MaybeUninit::<RawUsage>::uninit();
        // SAFETY: getrusage initializes the complete pointed-to rusage on success;
        // raw is read only after the return value reports success.
        if unsafe { libc::getrusage(RUSAGE_SELF, raw.as_mut_ptr()) } != 0 {
            return Err(Error(format!("getrusage: {}", IoError::last_os_error())));
        }
        // SAFETY: the successful getrusage above initialized raw.
        let raw = unsafe { raw.assume_init() };
        let sample = Self {
            user_sec: raw.ru_utime.tv_sec,
            user_usec: raw.ru_utime.tv_usec,
            system_sec: raw.ru_stime.tv_sec,
            system_usec: raw.ru_stime.tv_usec,
        };
        let _ = sample.counters()?;
        Ok(sample)
    }

    pub fn delta(&self, end: &Self) -> Result<Usage, Error> {
        let (start_user, start_system) = self.counters()?;
        let (end_user, end_system) = end.counters()?;
        if end_user < start_user || end_system < start_system {
            return Err(Error("nonmonotonic process CPU counters".to_owned()));
        }
        Ok(Usage::new(
            (end_user - start_user) as f64 / 1_000_000.0,
            (end_system - start_system) as f64 / 1_000_000.0,
        ))
    }

    fn counters(&self) -> Result<(i128, i128), Error> {
        if self.user_sec < 0
            || self.system_sec < 0
            || !(0..1_000_000).contains(&self.user_usec)
            || !(0..1_000_000).contains(&self.system_usec)
        {
            return Err(Error("invalid process CPU timeval".to_owned()));
        }
        Ok((
            i128::from(self.user_sec) * 1_000_000 + i128::from(self.user_usec),
            i128::from(self.system_sec) * 1_000_000 + i128::from(self.system_usec),
        ))
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"user_sec\":{},\"user_usec\":{},\"system_sec\":{},\"system_usec\":{}}}",
            self.user_sec, self.user_usec, self.system_sec, self.system_usec,
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Usage {
    pub user: f64,
    pub system: f64,
    pub total: f64,
}

impl Usage {
    fn new(user: f64, system: f64) -> Self {
        Self {
            user,
            system,
            total: user + system,
        }
    }

    /// Rejects negative accounting remainders rather than clamping them to zero.
    pub fn unattributed(self, attributed: Self) -> Result<Self, Error> {
        let user = self.user - attributed.user;
        let system = self.system - attributed.system;
        if !user.is_finite() || !system.is_finite() || user < 0.0 || system < 0.0 {
            return Err(Error("stage CPU exceeds process interval".to_owned()));
        }
        Ok(Self::new(user, system))
    }

    pub fn combined(self, other: Self) -> Self {
        Self::new(self.user + other.user, self.system + other.system)
    }

    pub fn json(&self) -> String {
        format!(
            "{{\"status\":\"available\",\"user_s\":{:.9},\"system_s\":{:.9},\"total_s\":{:.9}}}",
            self.user, self.system, self.total,
        )
    }
}

pub fn unavailable_json(error: &Error) -> String {
    format!(
        "{{\"status\":\"unavailable\",\"reason\":{}}}",
        quote(&error.0)
    )
}

pub fn usage_json(usage: &Result<Usage, Error>) -> String {
    match usage {
        Ok(usage) => usage.json(),
        Err(error) => unavailable_json(error),
    }
}

pub fn sample_json(sample: &Result<Sample, Error>) -> String {
    match sample {
        Ok(sample) => sample.json(),
        Err(error) => unavailable_json(error),
    }
}

pub fn quote(value: &str) -> String {
    let mut quoted = String::from("\"");
    for character in value.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            '\n' => quoted.push_str("\\n"),
            '\r' => quoted.push_str("\\r"),
            '\t' => quoted.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(quoted, "\\u{:04x}", u32::from(c));
            }
            c => quoted.push(c),
        }
    }
    quoted.push('"');
    quoted
}
