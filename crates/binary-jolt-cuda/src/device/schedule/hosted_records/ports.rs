//! Checked stride-32 port specialization for Straddle, Sponge, Short and
//! Xbigint late port families over `cuda/device/hosted_records.cu`.
//!
//! Preserves the 16-wide generic hosted-records engine ([`super::MAX_WIDTH`])
//! untouched while extending port rounds, partials and reply interpolation to
//! stride 32.

pub mod compact;
mod launch;
pub mod lower;
pub mod projection;

#[cfg(test)]
mod tests;

pub use launch::{launch_port_reply, PortReplyArgs};
pub use lower::{
    schedule_member_dag, CompactPortFamilyImage, CompactPortMemberImage, CompactRoundMembers,
    ScheduledMemberDag,
};
pub use projection::{
    expected_port_relations, pushed_view_count, PortProjectionCapacities, PortProjectionPlan,
    PortSourceBinding, ResidentPortProjection,
};
#[cfg(all(test, feature = "test-utils"))]
pub(crate) use projection::{HostMirrorSession, HostPortSource};

use binary_jolt_verifier::stages::reduce::ports::PortFamily;
use jolt_field::{Field, F128};

use compact::{COMPACT_MAX_BLOCKS, COMPACT_PORT_STRIDE};

use super::HostedRecordError;

/// Sample, partial and reply stride of the port specialization (degrees `0..=31`).
pub const PORT_STRIDE: usize = COMPACT_PORT_STRIDE;
/// Largest round degree supported by the stride-32 port specialization.
pub const PORT_MAX_DEGREE: usize = PORT_STRIDE - 1;
/// Maximum block partials per active member in `port_family_round` (`5,242,880 B` shared at 10 members).
pub const COMPACT_PORT_MAX_BLOCKS: usize = COMPACT_MAX_BLOCKS;

/// Validates that a standalone family's verifier [`PortFamily`] degrees fit stride 32.
pub fn check_family_degrees(
    family: &PortFamily,
    degrees: &[Vec<usize>],
) -> Result<(), HostedRecordError> {
    if degrees.is_empty() {
        return Err(HostedRecordError::Shape("empty port family degrees"));
    }
    let max_rounds = family.lane_bits() + family.records;
    for member in degrees {
        if member.len() > max_rounds {
            return Err(HostedRecordError::Shape(
                "member rounds exceed family rounds",
            ));
        }
        for (round, &degree) in member.iter().enumerate() {
            if degree == 0 || degree > PORT_MAX_DEGREE {
                return Err(HostedRecordError::Degree {
                    round,
                    needed: degree,
                    degree: PORT_MAX_DEGREE,
                });
            }
        }
    }
    Ok(())
}

/// Computes the stride-32 Lagrange interpolation matrix for `width` polynomial-basis
/// nodes `0..width` (`F128::from_raw(s)`). Entry `i * PORT_STRIDE + j` is the `X^j`
/// coefficient of the `i`-th Lagrange basis polynomial.
pub fn interpolation_matrix(
    width: usize,
) -> Result<[F128; PORT_STRIDE * PORT_STRIDE], HostedRecordError> {
    if width == 0 || width > PORT_STRIDE {
        return Err(HostedRecordError::Shape(
            "port interpolation width outside 1..=32",
        ));
    }
    let zero = F128::from_raw(0);
    let one = F128::from_raw(1);
    let mut matrix = [zero; PORT_STRIDE * PORT_STRIDE];
    for j in 0..width {
        let mut poly = [zero; PORT_STRIDE];
        let mut denom = one;
        poly[0] = one;
        for i in (0..width).filter(|&i| i != j) {
            let node = F128::from_raw(i as u128);
            denom *= F128::from_raw((i ^ j) as u128);
            for k in (1..width).rev() {
                poly[k] = poly[k] * node + poly[k - 1];
            }
            poly[0] *= node;
        }
        let inv = denom
            .inverse()
            .ok_or(HostedRecordError::Shape("singular port interpolation node"))?;
        for (k, coeff) in poly.into_iter().enumerate().take(width) {
            matrix[j * PORT_STRIDE + k] = coeff * inv;
        }
    }
    Ok(matrix)
}

/// Builds the full cold interpolation table for all widths `1..=PORT_STRIDE`,
/// laid out as `PORT_STRIDE` consecutive `PORT_STRIDE × PORT_STRIDE` matrices.
pub fn interpolation_table() -> Result<Vec<F128>, HostedRecordError> {
    let mut table = Vec::with_capacity(PORT_STRIDE * PORT_STRIDE * PORT_STRIDE);
    for width in 1..=PORT_STRIDE {
        table.extend_from_slice(&interpolation_matrix(width)?);
    }
    Ok(table)
}
