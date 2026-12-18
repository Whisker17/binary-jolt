use std::fmt::{Display, Error as FmtError, Formatter, Result as FmtResult};

use binary_jolt_arith::{TraceExponent, LOG_T_MAX};
use clap::ValueEnum;
use thiserror::Error;

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
pub enum Profile {
    #[default]
    InputLoop,
    Rv64iPublic,
    Rv64im,
    AllFeaturesProduction,
    AllFeaturesFixture,
    AllOnBenchmark,
}

#[derive(Clone, Copy)]
pub struct Workload {
    pub profile: Profile,
    pub exponent: TraceExponent,
    pub iterations: u32,
}

#[derive(Debug, Error)]
#[error("log T {requested} is outside {minimum}..={maximum} for {profile}")]
pub struct LogTError {
    requested: u64,
    minimum: u8,
    maximum: u8,
    profile: Profile,
}

impl Display for Profile {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> FmtResult {
        let value = self.to_possible_value().ok_or(FmtError)?;
        formatter.write_str(value.get_name())
    }
}

impl Profile {
    pub fn workload(self, requested: Option<u64>) -> Result<Workload, LogTError> {
        let (minimum, default) = match self {
            Self::InputLoop => (5, 6),
            Self::Rv64iPublic => (13, 20),
            Self::Rv64im => (12, 20),
            Self::AllFeaturesProduction | Self::AllFeaturesFixture | Self::AllOnBenchmark => {
                (10, 20)
            }
        };
        let maximum = LOG_T_MAX;
        let requested = requested.unwrap_or(default);
        let error = || LogTError {
            requested,
            minimum,
            maximum,
            profile: self,
        };
        let exponent = TraceExponent::try_from(requested).map_err(|_| error())?;
        if exponent.get() < minimum {
            return Err(error());
        }
        let cycles = exponent.cycles() as u64;
        let iterations = match self {
            Self::InputLoop => (cycles - 15) / 7,
            Self::Rv64iPublic => 190 * cycles / (1 << 20),
            Self::Rv64im => 3750 * cycles / (1 << 20),
            Self::AllFeaturesProduction | Self::AllFeaturesFixture | Self::AllOnBenchmark => {
                3 * cycles / 8 - 100
            }
        };
        Ok(Workload {
            profile: self,
            exponent,
            iterations: u32::try_from(iterations).map_err(|_| error())?,
        })
    }
}
