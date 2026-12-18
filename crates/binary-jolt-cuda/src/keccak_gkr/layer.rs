//! Host-side layer arithmetic: the small tables each layer uploads and the four pack rounds
//! that run on the 81 skip sums.

use binary_jolt_keccak::RoundEvaluations;
use jolt_field::{One, Zero, F128};

pub(super) use crate::device::keccak::{BITS, POINTS, SKIP};
pub(super) const PRODUCT_BITS: usize = 47;

/// `eq(r, x)` for every `x`, low coordinate first.
pub(super) fn eq_table(r: &[F128]) -> Vec<F128> {
    let mut out = vec![F128::zero(); 1 << r.len()];
    out[0] = F128::one();
    for (i, &r) in r.iter().enumerate() {
        for j in 0..1 << i {
            let high = out[j] * r;
            out[j + (1 << i)] = high;
            out[j] += high;
        }
    }
    out
}

/// The position `k` columns along from `j`, in the same row and slice.
pub(super) fn along(j: usize, k: usize) -> usize {
    let (lane, z) = (j / 64, j % 64);
    64 * ((lane % 5 + k) % 5 + 5 * (lane / 5)) + z
}

/// Embeddings of each low byte, then each high byte, of a pack, and of all ones.
pub(super) fn embed_tables(units: [u32; 16]) -> (Vec<u32>, u32) {
    let table = (0..512)
        .map(|entry: usize| {
            let (byte, shift) = (entry % 256, 8 * (entry / 256));
            (0..8)
                .filter(|t| byte >> t & 1 == 1)
                .fold(0, |acc, t| acc ^ units[shift + t])
        })
        .collect();
    (table, units.iter().fold(0, |acc, unit| acc ^ unit))
}

/// Byte subset sums of `values`: entry `256 * b + v` sums `values[8 * b + t]` over bits `t` of `v`.
fn byte_subsets(values: &[F128], width: usize) -> Vec<F128> {
    let groups = values.len().div_ceil(width);
    (0..groups << width)
        .map(|entry| {
            let (group, set) = (entry >> width, entry & ((1 << width) - 1));
            (0..width)
                .filter(|t| set >> t & 1 == 1)
                .filter_map(|t| values.get(width * group + t))
                .fold(F128::zero(), |acc, &v| acc + v)
        })
        .collect()
}

/// Byte subset sums of `s^k` for `k < 48`, to evaluate a product polynomial at `s`.
pub(super) fn power_table(s: F128) -> Vec<F128> {
    let powers: Vec<F128> = std::iter::successors(Some(F128::one()), |&p| Some(p * s))
        .take(48)
        .collect();
    byte_subsets(&powers, 8)
}

/// Nibble subset sums of `eq(rhos, q) * mu[i]` over bit `16 * q + i` of half a block.
pub(super) fn nibble_table(rhos: &[F128], mu: &[F128; 16]) -> Vec<F128> {
    let weights: Vec<F128> = eq_table(rhos)
        .iter()
        .flat_map(|&pack| mu.iter().map(move |&instance| pack * instance))
        .collect();
    byte_subsets(&weights, 4)
}

/// `kappa * (w_j + w_{j+2})`, the linear coefficient of `T_{j+2}` in the layer summand.
pub(super) fn constants(weights: &[F128], kappa: F128) -> Vec<F128> {
    (0..BITS)
        .map(|j| kappa * (weights[j] + weights[along(j, 2)]))
        .collect()
}

/// The pattern index of a binary assignment among `{0, 1, infinity}^n`.
fn ternary(b: usize) -> usize {
    (0..SKIP).fold(0, |acc, k| acc + (b >> k & 1) * 3usize.pow(k as u32))
}

/// The summand on `{0, 1, infinity}` per unbound pack variable, summed over the groups.
pub(super) struct Skips(pub(super) Vec<F128>);

impl Skips {
    /// The current variable's quadratic, the later skip variables weighted by `later`.
    pub(super) fn round(&self, later: &[F128]) -> RoundEvaluations {
        let mut h = [F128::zero(); 3];
        for (b, &weight) in eq_table(later).iter().enumerate() {
            for (degree, sum) in h.iter_mut().enumerate() {
                *sum += weight * self.0[degree + 3 * ternary(b)];
            }
        }
        RoundEvaluations::Full([h[0], h[2], h[1]])
    }

    pub(super) fn bind(&mut self, rho: F128) {
        let curvature = rho * rho + rho;
        self.0 = self
            .0
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| v[0] + rho * (v[0] + v[1]) + curvature * v[2])
            .collect();
    }
}

pub(super) fn field_bytes(values: &[F128]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_raw().to_le_bytes())
        .collect()
}

pub(super) fn bytes_field(bytes: &[u8]) -> Vec<F128> {
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|chunk| F128::from_raw(u128::from_le_bytes(*chunk)))
        .collect()
}
