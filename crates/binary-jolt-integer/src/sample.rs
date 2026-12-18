//! Unbiased integer sampling by rejection: draw
//! `ceil(log2(m))` uniform bits and reject values at least m, at most
//! [`MAX_SAMPLE_ATTEMPTS`] times. A wider draw is never reduced modulo m.

use thiserror::Error;

/// Attempt cap per draw; exhaustion is an error, never a fallback value.
/// With at least half of each attempt's outcomes accepted, an honest uniform
/// source exhausts the cap with probability at most 2^-256.
pub const MAX_SAMPLE_ATTEMPTS: u32 = 256;

/// A source of uniform bits, such as a transcript XOF.
pub trait BitSource {
    /// Returns `count` fresh uniform bits as an integer below `2^count`, for
    /// `count` in `[0, 128]`. A returned value of `2^count` or more makes the
    /// sampler fail with [`SampleError::SourceOverflow`].
    fn draw_bits(&mut self, count: u32) -> u128;
}

impl<F: FnMut(u32) -> u128> BitSource for F {
    fn draw_bits(&mut self, count: u32) -> u128 {
        self(count)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum SampleError {
    #[error("cannot sample from an empty range")]
    EmptyRange,
    #[error("bit source returned {value}, which does not fit in {count} bits")]
    SourceOverflow { count: u32, value: u128 },
    #[error("no draw fell below the bound in {attempts} attempts")]
    Exhausted { attempts: u32 },
}

/// `ceil(log2(m))` for `m >= 1`: the bit width of every value in `[0, m)`,
/// and 0 for `m = 1`.
pub fn range_bits(m: u128) -> u32 {
    m.saturating_sub(1).bit_width()
}

/// Draws a uniform integer in `[0, bound)` from `source`.
///
/// Each attempt draws [`range_bits`]`(bound)` bits; a value at least `bound`
/// is rejected and the next attempt draws fresh bits. Every attempt accepts
/// with probability above one half. `bound = 0` is an error; `bound = 1`
/// draws zero bits and returns 0.
pub fn sample_below<S: BitSource + ?Sized>(
    source: &mut S,
    bound: u128,
) -> Result<u128, SampleError> {
    if bound == 0 {
        return Err(SampleError::EmptyRange);
    }
    let count = range_bits(bound);
    for _ in 0..MAX_SAMPLE_ATTEMPTS {
        let value = source.draw_bits(count);
        if count < u128::BITS && value >> count != 0 {
            return Err(SampleError::SourceOverflow { count, value });
        }
        if value < bound {
            return Ok(value);
        }
    }
    Err(SampleError::Exhausted {
        attempts: MAX_SAMPLE_ATTEMPTS,
    })
}
