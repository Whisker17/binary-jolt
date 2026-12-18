//! Size one cut without admitting a mixed proof to a CUDA session.

#[expect(
    dead_code,
    reason = "the independent arena model precedes device installation"
)]
pub(crate) mod arena;
#[expect(
    dead_code,
    reason = "the prospective model does not activate mixed sessions"
)]
pub(crate) mod declaration;
#[expect(dead_code, reason = "capture and submission are installed separately")]
pub(crate) mod graph;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the census and release keys are fixed fixtures"
)]
mod tests;

use super::DEVICE_BYTES;
