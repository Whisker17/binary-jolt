//! Univariate out-of-domain samples (`docs/book/src/02-commitment.md`).
//! A message `g` in `μ_g` variables is read as `ĝ(X) = Σ_t g[t]·X_t(X)`,
//! and its sample at `z ∈ H` is the linear claim with weight `X_t(z)`.

use super::code::STEPS;
use super::field::OpeningElement;
use jolt_field::{One, Ring, Zero};

/// `Ŵ_0(z), …, Ŵ_{m−1}(z)` into `y` of length `m <= 33` at any `z ∈ H`,
/// from `Ŵ_0(z) = z` by the recurrence `Ŵ_{l+1} = κ_l·(Ŵ_l^2 + Ŵ_l)`: two
/// products per step and no table.
pub fn sample_coordinates(z: OpeningElement, y: &mut [OpeningElement]) {
    let Some((first, rest)) = y.split_first_mut() else {
        return;
    };
    let mut w = z;
    *first = w;
    for (slot, kappa) in rest.iter_mut().zip(&STEPS) {
        w = OpeningElement::from_raw(*kappa) * (w.square() + w);
        *slot = w;
    }
}

/// `W~_z(ξ) = Π_{l<μ} (1 + ξ_l + ξ_l·Ŵ_l(z))`: the multilinear extension of
/// the sample weight `t ↦ X_t(z)` at `ξ`, with `μ = ξ.len()`. One product
/// per variable after the coordinates. `None` past 33 variables.
pub fn sample_weight(z: OpeningElement, xi: &[OpeningElement]) -> Option<OpeningElement> {
    let mut w = [OpeningElement::zero(); 33];
    let w = w.get_mut(..xi.len())?;
    sample_coordinates(z, w);
    Some(
        xi.iter()
            .zip(w.iter())
            .fold(OpeningElement::one(), |acc, (&x, &w)| {
                acc * (OpeningElement::one() + x + x * w)
            }),
    )
}

/// `ĝ(z) = Σ_t g[t]·X_t(z)` for a message `g` of `2^m` values, `m <= 33`, by
/// folding one variable at a time, low first: `g'[t] = g[2t] + Ŵ_l(z)·g[2t+1]`.
/// About `2^m` products; a reference for tests and the prover's split form.
/// `None` when the length is not a power of two of at most 33 variables.
#[cfg(any(test, feature = "test-utils"))]
pub fn sample_value(z: OpeningElement, g: &[OpeningElement]) -> Option<OpeningElement> {
    if !g.len().is_power_of_two() {
        return None;
    }
    let m = g.len().trailing_zeros() as usize;
    let mut w = [OpeningElement::zero(); 33];
    let w = w.get_mut(..m)?;
    sample_coordinates(z, w);
    let mut folded = g.to_vec();
    for &wl in w.iter() {
        folded = folded
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[even, odd]| even + wl * odd)
            .collect();
    }
    folded.first().copied()
}

#[cfg(test)]
#[expect(clippy::indexing_slicing, reason = "small literal tests")]
mod tests {
    use super::*;

    /// `X_t(z) = Π_{l ∈ bits(t)} Ŵ_l(z)`, by definition, against the fold and
    /// the multilinear extension at Boolean points.
    // keep: (e) Sampling rejects non-power-of-two coefficient lengths
    #[test]
    fn sample_matches_the_novel_basis_by_definition() {
        let z = OpeningElement::from_raw(0x1234_5678_9abc_def0_0fed_cba9_8765_4321);
        let m = 5;
        let mut w = [OpeningElement::zero(); 5];
        sample_coordinates(z, &mut w);
        let basis = |t: usize| {
            (0..m)
                .filter(|l| t >> l & 1 == 1)
                .fold(OpeningElement::one(), |acc, l| acc * w[l])
        };
        let g: Vec<_> = (0..1u128 << m)
            .map(|t| OpeningElement::from_raw(t * 0x9e37_79b9 + 7))
            .collect();
        let direct = g
            .iter()
            .enumerate()
            .fold(OpeningElement::zero(), |acc, (t, &v)| acc + v * basis(t));
        assert_eq!(sample_value(z, &g), Some(direct));
        for t in 0..1usize << m {
            let xi: Vec<_> = (0..m)
                .map(|l| OpeningElement::from_raw(u128::from(t >> l & 1 == 1)))
                .collect();
            assert_eq!(sample_weight(z, &xi), Some(basis(t)));
        }
        // At a position the coordinates are the query weights' `Ŵ_l(x)`.
        let mut at = [OpeningElement::zero(); 5];
        super::super::code::coordinates(9, &mut at);
        sample_coordinates(OpeningElement::from_raw(9), &mut w);
        assert_eq!(at, w);
        assert_eq!(sample_value(z, &g[..1]), Some(g[0]));
        assert_eq!(sample_value(z, &g[..3]), None);
    }

    /// `Ŵ_l` is normalized at `β_l = 2^l` and vanishes on `β_0, …, β_{l−1}`,
    /// through `l = 32`, the last coordinate of a 33-variable sample.
    // keep: (c) Sampling coordinates have the required basis values
    #[test]
    fn coordinates_are_normalized_through_33_variables() {
        let mut w = [OpeningElement::zero(); 33];
        for l in [0, 1, 5, 30, 31, 32] {
            sample_coordinates(OpeningElement::from_raw(1 << l), &mut w);
            assert_eq!(w[l], OpeningElement::one(), "l = {l}");
            assert!(w[l + 1..].iter().all(|&v| v == OpeningElement::zero()));
        }
    }
}
