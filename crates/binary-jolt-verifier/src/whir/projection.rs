//! Multiplication by `Y` and the projection `π`
//! (`docs/book/src/02-commitment.md`, "The opening"): the map `N` of the prover's
//! affine fold, the coefficient it drops into the overflow, and the
//! verifier's overflow correction `H_i(β(x))`.

use super::code::{coordinates, domain_coordinate, DomainTable};
use super::error::{try_vec, WhirError, WhirPart};
use super::field::{OpeningElement, OpeningField};
use jolt_field::Zero;

/// The two terms of one output coefficient of `N`:
/// `N(v)[s] = scale·(v[s − 1] + v[partner])` for `s ≥ 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gather<F> {
    pub scale: F,
    pub previous: usize,
    pub partner: usize,
}

/// `N = π∘Y` on messages of `K = 2^c` coefficients, as the constants
/// `κ̄_r = Π_{l<r} κ_l^(-1)` for `r ≤ c`.
///
/// Under `N`, `X_s` receives `κ̄_{τ(s−1)}·X_{s−1}`'s top term and, for
/// `z = tz(s)`, the term `κ̄_z·X_s` of `Y·X_{s + 2^z − 1}`; both coefficients
/// are `κ̄_z`, and `X_0` receives nothing. The partner index stays below `K`
/// for `s < K`. The same rule without truncation multiplies the overflow,
/// since `X_{K+s} = Ŵ_c·X_s` for `s < K`.
#[derive(Clone, Debug)]
pub struct Projection<F: OpeningField = OpeningElement> {
    kappa_bar: Vec<F>,
}

impl<F: OpeningField> Projection<F> {
    /// The constants for messages of `2^c` coefficients, `c < 32`, from
    /// `κ_l^(-1) = Ŵ_l(β_{l+1})·(Ŵ_l(β_{l+1}) + 1)`.
    pub fn new(c: usize) -> Result<Self, WhirError> {
        let d = c.checked_add(1).ok_or(WhirError::LengthOverflow {
            part: WhirPart::Overflow,
        })?;
        let table = DomainTable::<F>::new(c, d)?;
        let mut kappa_bar = try_vec(WhirPart::Overflow, d)?;
        let mut product = F::one();
        kappa_bar.push(product);
        for l in 0..c {
            let w = table.w_hat(l, 2 << l);
            product *= w * (w + F::one());
            kappa_bar.push(product);
        }
        Ok(Self { kappa_bar })
    }

    /// The terms of `N(v)[s]`, or `None` at `s = 0`, which `Y` never reaches.
    /// `s` is at most `K`.
    pub fn gather(&self, s: usize) -> Option<Gather<F>> {
        let previous = s.checked_sub(1)?;
        let z = s.trailing_zeros();
        Some(Gather {
            scale: self.kappa_bar.get(z as usize).copied()?,
            previous,
            partner: previous.checked_add(1usize.checked_shl(z)?)?,
        })
    }

    /// `κ̄_c`, the coefficient of `X_K` in `Y·X_{K−1}`: the term `N` drops,
    /// which the overflow keeps.
    pub fn carry(&self) -> F {
        self.kappa_bar.last().copied().unwrap_or_else(F::one)
    }
}

/// `H_i(β(x)) = Ŵ_c(β(x))·Σ_{t<k} h_{K+t}·X_t(β(x))` for a level with
/// `K = 2^c` and `k = overflow.len() ≤ K`, which `check_levels` enforces:
/// then `X_{K+t} = Ŵ_c·X_t` for every overflow index. The sum folds the
/// overflow low bit first, since `X_t = Π_{l ∈ bits(t)} Ŵ_l`, in fewer than
/// `2k` products after the `Ŵ_l(β(x))`.
pub fn overflow_correction(
    c: usize,
    overflow: &[OpeningElement],
    x: usize,
) -> Result<OpeningElement, WhirError> {
    OverflowScratch::default().evaluate(c, overflow, x)
}

const MAX_OVERFLOW: usize = 64;

#[derive(Default)]
pub(super) struct OverflowScratch {
    coordinates: [OpeningElement; 32],
    values: [OpeningElement; MAX_OVERFLOW / 2],
}

impl OverflowScratch {
    pub(super) fn prepare_prefix(c: usize, len: usize) -> Result<usize, WhirError> {
        if len == 0 {
            return Ok(0);
        }
        if c >= 32 || len > MAX_OVERFLOW.min(1 << c) {
            return Err(WhirError::Shape {
                part: WhirPart::Overflow,
                expected: MAX_OVERFLOW.min(1 << c.min(31)),
                actual: len,
            });
        }
        Ok(len.next_power_of_two().ilog2() as usize)
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "prepare_prefix checks c < 32 and overflow.len() <= MAX_OVERFLOW.min(1 << c)"
    )]
    pub(super) fn evaluate_prepared(
        &mut self,
        c: usize,
        overflow: &[OpeningElement],
        prefix: usize,
        x: usize,
    ) -> OpeningElement {
        if overflow.is_empty() {
            return OpeningElement::zero();
        }
        let top = if let Some(top) = u32::try_from(x)
            .ok()
            .filter(|_| prefix + 3 < c)
            .and_then(|position| domain_coordinate(c, position))
        {
            coordinates(x, &mut self.coordinates[..prefix]);
            top
        } else {
            coordinates(x, &mut self.coordinates[..=c]);
            self.coordinates[c]
        };
        let w = &self.coordinates[..prefix];
        match *overflow {
            [a] => return top * a,
            [a, b] => return top * a.add_product(w[0], b),
            [a, b, c] => return top * a.add_product(w[0], b).add_product(w[1], c),
            [a, b, c, d] => {
                return top
                    * a.add_product(w[0], b)
                        .add_product(w[1], c.add_product(w[0], d))
            }
            _ => {}
        }
        let values = &mut self.values;
        let (pairs, remainder) = overflow.as_chunks::<2>();
        // Assign the entire active prefix before any later fold reads it.
        for (target, &[low, high]) in values.iter_mut().zip(pairs) {
            *target = low.add_product(w[0], high);
        }
        if let [last] = remainder {
            values[pairs.len()] = *last;
        }
        let mut len = overflow.len().div_ceil(2);
        for &coordinate in &w[1..] {
            if len == 1 {
                break;
            }
            for i in 0..len / 2 {
                values[i] = values[2 * i].add_product(coordinate, values[2 * i + 1]);
            }
            if !len.is_multiple_of(2) {
                values[len / 2] = values[len - 1];
            }
            len = len.div_ceil(2);
        }
        top * values[0]
    }

    pub(super) fn evaluate(
        &mut self,
        c: usize,
        overflow: &[OpeningElement],
        x: usize,
    ) -> Result<OpeningElement, WhirError> {
        let prefix = Self::prepare_prefix(c, overflow.len())?;
        Ok(self.evaluate_prepared(c, overflow, prefix, x))
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests index fixed-length vectors"
)]
mod tests {
    use super::{overflow_correction, OverflowScratch, Projection};
    use crate::whir::code::coordinates;
    use crate::whir::field::OpeningElement;
    use jolt_field::{One, Zero};

    fn element(seed: u128) -> OpeningElement {
        OpeningElement::from_raw(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
    }

    /// `X_t(z) = Π_{l ∈ bits(t)} Ŵ_l(z)` at `z = x`, by the definition.
    fn basis(t: usize, x: usize) -> OpeningElement {
        let mut w = [OpeningElement::zero(); 32];
        coordinates(x, &mut w);
        (0..32)
            .filter(|l| t >> l & 1 == 1)
            .map(|l| w[l])
            .fold(OpeningElement::one(), |p, w| p * w)
    }

    // keep: (c) Projection satisfies the pointwise product identity
    #[test]
    fn projection_multiplies_by_y_and_drops_only_the_top_term() {
        // Pointwise: z·ĝ(z) = Σ_s N(m)[s]·X_s(z) + κ̄_c·m[K−1]·X_K(z).
        for c in [0, 1, 2, 3, 5] {
            let projection = Projection::<OpeningElement>::new(c).unwrap();
            let len = 1 << c;
            let m: Vec<_> = (0..len as u128)
                .map(|i| element(i + 7 * c as u128))
                .collect();
            let n: Vec<_> = (0..len)
                .map(|s| {
                    projection.gather(s).map_or(OpeningElement::zero(), |g| {
                        g.scale * (m[g.previous] + m[g.partner])
                    })
                })
                .collect();
            for x in [3usize, 0x1234_5678, 0xdead_beef_cafe] {
                let z = OpeningElement::from_raw(x as u128);
                let g: OpeningElement = (0..len).map(|t| m[t] * basis(t, x)).sum();
                let image: OpeningElement = (0..len).map(|s| n[s] * basis(s, x)).sum();
                assert_eq!(
                    z * g,
                    image + projection.carry() * m[len - 1] * basis(len, x)
                );
            }
        }
    }

    // keep: (c) Projection removes the high basis coefficients in every Johnson snapshot geometry
    #[test]
    fn u4_snapshot_projection_keeps_the_low_part_at_every_level() {
        use crate::whir::params::{LevelKind, Schedule};

        for s in 12..=29 {
            let schedule = Schedule::snapshot(s).unwrap();
            for level in schedule
                .levels()
                .iter()
                .filter(|level| level.kind == LevelKind::Johnson)
            {
                let c = level.c;
                let len = 1_usize << c;
                let projection = Projection::<OpeningElement>::new(c).unwrap();
                let z = (1 << c) | 0x53;
                for t in [0, len / 2 - 1, len - 1] {
                    let mut low = OpeningElement::zero();
                    let mut prior = OpeningElement::one();
                    for r in 0..=t.trailing_ones() {
                        let output = if r == t.trailing_ones() {
                            t + 1
                        } else {
                            t + 1 - (1 << r)
                        };
                        if output == len {
                            continue;
                        }
                        let tap = projection.gather(output).unwrap();
                        assert!(tap.previous == t || tap.partner == t, "s={s}, c={c}, t={t}");
                        if r > 0 {
                            let beta = 1 << r;
                            let w = basis(1 << (r - 1), beta);
                            prior *= w * (w + OpeningElement::one());
                        }
                        assert_eq!(tap.scale, prior, "s={s}, c={c}, t={t}");
                        low += tap.scale * basis(output, z);
                    }
                    let overflow = if t == len - 1 {
                        scratch_top(c, projection.carry(), z)
                    } else {
                        OpeningElement::zero()
                    };
                    assert_eq!(
                        low + overflow,
                        OpeningElement::from_raw(z as u128) * basis(t, z),
                        "s={s}, c={c}, t={t}"
                    );
                }
            }
        }
    }

    fn scratch_top(c: usize, coefficient: OpeningElement, x: usize) -> OpeningElement {
        let result = overflow_correction(c, &[coefficient], x).unwrap();
        assert_eq!(result, coefficient * basis(1 << c, x));
        result
    }

    // keep: (e) Overflow correction rejects coefficients outside its geometry
    #[test]
    fn overflow_correction_evaluates_the_high_coefficients() {
        // H(β(x)) = Σ_{t<k} h_{K+t}·X_{K+t}(β(x)), for k ≤ K.
        let mut scratch = OverflowScratch::default();
        for (c, k) in [
            (6, 64),
            (2, 3),
            (3, 5),
            (0, 1),
            (4, 4),
            (6, 63),
            (8, 1),
            (21, 6),
            (31, 7),
        ] {
            let h: Vec<_> = (0..k as u128).map(|t| element(t + 31)).collect();
            for x in [1usize, 77, 0xffff_ffff, 0xdead_beef_cafe] {
                let expected: OpeningElement = (0..k).map(|t| h[t] * basis((1 << c) + t, x)).sum();
                assert_eq!(scratch.evaluate(c, &h, x).unwrap(), expected);
            }
        }
        assert!(overflow_correction(1, &[OpeningElement::one(); 3], 5).is_err());
    }
}
