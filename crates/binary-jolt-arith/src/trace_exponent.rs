//! Admitted execution exponents. Physical commitment rows have the separate bound
//! `segments::MAX_LOG_ROWS`.

use crate::LOG_T_MAX;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use thiserror::Error;

/// An execution-trace exponent in `0..=LOG_T_MAX`. Proof statements additionally
/// require a positive exponent.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TraceExponent(u8);

// `Statement` Debug text feeds the frozen chunk emission digest
// (`binary-jolt-prover/tests/rest/continuations/emissions.rs`), which records `log_T` as a bare integer.
impl Debug for TraceExponent {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        Debug::fmt(&self.0, f)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("trace exponent {log_t} exceeds {LOG_T_MAX}")]
pub struct TraceExponentError {
    pub log_t: u64,
}

impl TraceExponent {
    /// A compile-time exponent; an out-of-range `N` fails to compile.
    pub const fn literal<const N: u8>() -> Self {
        const {
            assert!(N <= LOG_T_MAX, "trace exponent exceeds LOG_T_MAX");
            Self(N)
        }
    }

    pub const fn get(self) -> u8 {
        self.0
    }

    pub const fn cycles(self) -> usize {
        1 << self.0
    }
}

impl TryFrom<u64> for TraceExponent {
    type Error = TraceExponentError;

    fn try_from(log_t: u64) -> Result<Self, Self::Error> {
        match u8::try_from(log_t) {
            Ok(exponent) if exponent <= LOG_T_MAX => Ok(Self(exponent)),
            _ => Err(TraceExponentError { log_t }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{TraceExponent, TraceExponentError};

    // keep: (a) the execution cap admits 31 and reports the full rejected width
    #[test]
    fn admits_up_to_the_execution_cap() {
        assert_eq!(TraceExponent::literal::<31>().get(), 31);
        assert_eq!(TraceExponent::try_from(31).map(TraceExponent::get), Ok(31));
        for log_t in [32, 256, u64::MAX] {
            assert_eq!(
                TraceExponent::try_from(log_t),
                Err(TraceExponentError { log_t })
            );
        }
    }
}
