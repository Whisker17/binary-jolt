use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_verifier::bitz::piop::{block_weight, rectangle_coefficients, IntegerLayout};

use super::{CompactLayout, QueryGeometry};
use crate::bitz::compact::CompactError;

pub(super) fn metadata<'q>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    compact: &CompactLayout,
    rho: &[Residue<'q>],
    lambdas: &[Residue<'q>],
) -> Result<Vec<u128>, CompactError> {
    let g = QueryGeometry::plan(layout, compact).map_err(|_| CompactError::Shape)?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(g.wide_metadata)
        .map_err(|_| CompactError::HostAllocation)?;
    let montgomery = |value| fq.to_canonical(fq.mul(value, fq.radix()));
    for rectangle in &compact.rectangles {
        values.extend(
            rectangle_coefficients(fq, layout, rectangle, lambdas)
                .into_iter()
                .map(montgomery),
        );
    }
    values.extend(
        compact
            .blocks()
            .map(|block| montgomery(block_weight(fq, rho, &block))),
    );
    Ok(values)
}
