//! Prover side of the univariate out-of-domain samples,
//! `docs/book/src/02-commitment.md`. A message `g` of `2^m`
//! values is read as `ĝ(X) = Σ_t g[t]·X_t(X)` with
//! `X_t(z) = Π_{l ∈ bits(t)} Ŵ_l(z)`. Both the answer `ĝ(z)` and the
//! induced weight `t ↦ X_t(z)` split `t` into its low [`LOW_BITS`] bits and
//! the rest: `X_t(z) = L[t mod 2^b]·H[t >> b]`, from two small tensor tables.

use crate::parallel::{self, MIN_TASK};
use binary_jolt_verifier::whir::error::{try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::field::OpeningField;
use binary_jolt_verifier::whir::params::OOD_SAMPLES;
use binary_jolt_verifier::whir::sample::sample_coordinates;
use jolt_field::{Accumulator, WithAccumulator, F128};
use rayon::prelude::*;

type ProductAccumulator = <F128 as WithAccumulator>::Accumulator;

/// Low index bits of the split tables: one 256-entry table per sample.
pub(crate) const LOW_BITS: usize = 8;

fn coordinates(z: F128, m: usize) -> Result<[F128; 33], WhirError> {
    let mut w = [F128::from_raw(0); 33];
    let output = w.get_mut(..m).ok_or(WhirError::LengthOverflow {
        part: WhirPart::FinalValues,
    })?;
    sample_coordinates(z, output);
    Ok(w)
}

fn scaled_samples(points: &[F128], gamma: F128) -> impl Iterator<Item = (F128, F128)> + '_ {
    points.iter().copied().scan(gamma, move |scale, z| {
        let pair = (z, *scale);
        *scale *= gamma;
        Some(pair)
    })
}

/// `scale·X_t` over `t < 2^w.len()` from the coordinates `w_l = Ŵ_l(z)`: one
/// product per entry.
pub(crate) fn basis<F: OpeningField>(w: &[F], scale: F) -> Result<Vec<F>, WhirError> {
    let len = 1usize
        .checked_shl(w.len() as u32)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::FinalValues,
        })?;
    let mut table = try_vec(WhirPart::FinalValues, len)?;
    table.push(scale);
    for &wl in w {
        let filled = table.len();
        for t in 0..filled {
            let value = table[t] * wl;
            table.push(value);
        }
    }
    Ok(table)
}

fn variables(len: usize) -> Result<usize, WhirError> {
    if !len.is_power_of_two() || len.trailing_zeros() > 33 {
        return Err(WhirError::Shape {
            part: WhirPart::FinalValues,
            expected: len.next_power_of_two(),
            actual: len,
        });
    }
    Ok(len.trailing_zeros() as usize)
}

/// The weight `t ↦ scale·X_t(z)` of one sample claim over `2^m` indices, as
/// its low and high tables.
pub(crate) struct SampleWeight<F: OpeningField = F128> {
    low: Vec<F>,
    high: Vec<F>,
    bits: usize,
}

impl<F: OpeningField> SampleWeight<F> {
    /// `scale·X_t(z)`; one product.
    #[inline]
    pub(crate) fn at(&self, t: usize) -> F {
        self.high[t >> self.bits] * self.low[t & ((1 << self.bits) - 1)]
    }

    /// Adds [`SampleWeight::at`] to `sum` unreduced.
    #[inline]
    pub(crate) fn add_at(&self, t: usize, sum: &mut <F as WithAccumulator>::Accumulator) {
        sum.fmadd(
            self.high[t >> self.bits],
            self.low[t & ((1 << self.bits) - 1)],
        );
    }

    /// Number of indices the weight covers.
    pub(crate) fn len(&self) -> usize {
        self.low.len() * self.high.len()
    }
}

impl SampleWeight<F128> {
    /// The weight of a sample at `z` over `2^m` indices, scaled by `scale`.
    pub(crate) fn new(z: F128, scale: F128, m: usize) -> Result<Self, WhirError> {
        let w = coordinates(z, m)?;
        let bits = m.min(LOW_BITS);
        Ok(Self {
            low: basis(&w[..bits], F128::from_raw(1))?,
            high: basis(&w[bits..m], scale)?,
            bits,
        })
    }

    /// The weights of a level's samples at `points`, scaled by `γ, γ^2, …`.
    pub(crate) fn batch(points: &[F128], gamma: F128, m: usize) -> Result<Vec<Self>, WhirError> {
        let mut out = try_vec(WhirPart::FinalValues, points.len())?;
        for (z, scale) in scaled_samples(points, gamma) {
            out.push(Self::new(z, scale, m)?);
        }
        Ok(out)
    }

    /// The low and high tables, for a device upload.
    pub(crate) fn tables(&self) -> (&[F128], &[F128]) {
        (&self.low, &self.high)
    }
}

/// A level-zero bridge's sample weights with each large high table split
/// into two factors. The lower factor carries the sample's scale.
#[derive(Default)]
pub struct BridgeSamples {
    low: Vec<F128>,
    high_factors: Vec<F128>,
    count: usize,
    low_len: usize,
    high_low_len: usize,
    high_high_len: usize,
}

impl BridgeSamples {
    pub(crate) fn new(points: &[F128], gamma: F128, len: usize) -> Result<Self, WhirError> {
        let count = points.len();
        if count == 0 {
            return Ok(Self::default());
        }
        let part = WhirPart::FinalValues;
        if count > OOD_SAMPLES {
            return Err(WhirError::Shape {
                part,
                expected: OOD_SAMPLES,
                actual: count,
            });
        }
        let m = variables(len)?;
        let low_bits = m.min(LOW_BITS);
        let high_bits = m - low_bits;
        let high_low_bits = if high_bits > LOW_BITS {
            high_bits / 2
        } else {
            high_bits
        };
        let split = low_bits + high_low_bits;
        let low_len = 1 << low_bits;
        let high_low_len = 1 << high_low_bits;
        let high_high_len = 1 << (m - split);
        let mut low = try_vec(part, count * low_len)?;
        let mut high_factors = try_vec(part, count * (high_low_len + high_high_len))?;
        let mut upper = try_vec(part, count * high_high_len)?;
        let unit = F128::from_raw(1);
        for (z, scale) in scaled_samples(points, gamma) {
            let w = coordinates(z, m)?;
            low.extend(basis(&w[..low_bits], unit)?);
            high_factors.extend(basis(&w[low_bits..split], scale)?);
            upper.extend(basis(&w[split..m], unit)?);
        }
        high_factors.extend(upper);
        Ok(Self {
            low,
            high_factors,
            count,
            low_len,
            high_low_len,
            high_high_len,
        })
    }

    pub fn count(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Entries of one low table.
    pub fn low_len(&self) -> usize {
        self.low_len
    }

    /// Entries of one high table after expanding both factors.
    pub fn high_len(&self) -> usize {
        self.high_low_len * self.high_high_len
    }

    pub fn high_low_len(&self) -> usize {
        self.high_low_len
    }

    pub fn high_high_len(&self) -> usize {
        self.high_high_len
    }

    /// All sample low tables in transcript order.
    pub fn low_values(&self) -> &[F128] {
        &self.low
    }

    /// All lower high factors, then all upper high factors, each in
    /// transcript order. Entry `h` uses lower index `h % high_low_len` and
    /// upper index `h / high_low_len`.
    pub fn high_factors(&self) -> &[F128] {
        &self.high_factors
    }
}

/// The split tables of one level's samples in one flat array for a backend
/// upload: every sample's low table, then every sample's high table. Entry
/// `t` of sample `s` is `low[s][t mod low_len]·high[s][t / low_len]`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SampleTables {
    values: Vec<F128>,
    count: usize,
    low_len: usize,
    high_len: usize,
}

impl SampleTables {
    /// The tables of `weights`, which cover the same indices.
    pub(crate) fn new(weights: &[SampleWeight<F128>]) -> Result<Self, WhirError> {
        let Some(first) = weights.first() else {
            return Ok(Self::default());
        };
        let (low_len, high_len) = (first.low.len(), first.high.len());
        let mut values = try_vec(WhirPart::FinalValues, weights.len() * (low_len + high_len))?;
        for weight in weights {
            if (weight.low.len(), weight.high.len()) != (low_len, high_len) {
                return Err(WhirError::Shape {
                    part: WhirPart::FinalValues,
                    expected: first.len(),
                    actual: weight.len(),
                });
            }
            values.extend_from_slice(weight.tables().0);
        }
        for weight in weights {
            values.extend_from_slice(weight.tables().1);
        }
        Ok(Self {
            values,
            count: weights.len(),
            low_len,
            high_len,
        })
    }

    /// The unscaled tables of the samples at `points` over `2^m` indices,
    /// whose inner products with a message are its answers.
    pub(crate) fn answers(points: &[F128], m: usize) -> Result<Self, WhirError> {
        let mut weights = try_vec(WhirPart::FinalValues, points.len())?;
        for &z in points {
            weights.push(SampleWeight::new(z, F128::from_raw(1), m)?);
        }
        Self::new(&weights)
    }

    /// Every low table, then every high table.
    pub fn values(&self) -> &[F128] {
        &self.values
    }

    /// Number of samples.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Entries of each low table: `2^min(m, 8)`.
    pub fn low_len(&self) -> usize {
        self.low_len
    }

    /// Entries of each high table.
    pub fn high_len(&self) -> usize {
        self.high_len
    }

    /// Indices each sample covers.
    pub fn len(&self) -> usize {
        self.low_len * self.high_len
    }

    /// Whether the level has no samples.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// `ĝ(z)` at each of `points` for a message of `2^m` values, in one pass over
/// the message: per 256-value block, one unreduced product per value and
/// point against that point's low table, then one product per block and point
/// against its high table. Blocks run in parallel.
pub(crate) fn sample_values(message: &[F128], points: &[F128]) -> Result<Vec<F128>, WhirError> {
    let weights = sample_weights(points, message.len(), WhirPart::FinalValues)?;
    let Some(first) = weights.first() else {
        return Ok(Vec::new());
    };
    let block = first.low.len();
    let sums = match weights.as_slice() {
        [w0, w1] => split_sums(message, block, message.len(), &weights, |sums, values| {
            let mut a0 = ProductAccumulator::default();
            let mut a1 = ProductAccumulator::default();
            for (&value, (&l0, &l1)) in values.iter().zip(w0.low.iter().zip(&w1.low)) {
                a0.fmadd(value, l0);
                a1.fmadd(value, l1);
            }
            sums[0] = a0;
            sums[1] = a1;
        }),
        [w0] => split_sums(message, block, message.len(), &weights, |sums, values| {
            let mut a0 = ProductAccumulator::default();
            for (&value, &l0) in values.iter().zip(&w0.low) {
                a0.fmadd(value, l0);
            }
            sums[0] = a0;
        }),
        _ => split_sums(message, block, message.len(), &weights, |sums, values| {
            for (t, &value) in values.iter().enumerate() {
                for (sum, weight) in sums.iter_mut().zip(&weights) {
                    sum.fmadd(value, weight.low[t]);
                }
            }
        }),
    };
    let mut answers = try_vec(WhirPart::FinalValues, points.len())?;
    answers.extend_from_slice(&sums[..points.len()]);
    Ok(answers)
}

/// Unit-scaled weights of at most [`OOD_SAMPLES`] `points` over `len` values,
/// with shape faults reported against `part`.
fn sample_weights(
    points: &[F128],
    len: usize,
    part: WhirPart,
) -> Result<Vec<SampleWeight>, WhirError> {
    if points.len() > OOD_SAMPLES {
        return Err(WhirError::Shape {
            part,
            expected: OOD_SAMPLES,
            actual: points.len(),
        });
    }
    let m = variables(len)?;
    let mut weights = try_vec(part, points.len())?;
    for &z in points {
        weights.push(SampleWeight::new(z, F128::from_raw(1), m)?);
    }
    Ok(weights)
}

/// `Σ_h H_s[h]·Σ_t L_s[t]·g[h·2^b + t]` for each weight `s`: `low` adds a
/// block's unreduced low-table products, which the block's high entry then
/// scales once. `items` holds `block` items per high entry, and `values`
/// message values in all.
fn split_sums<T: Sync>(
    items: &[T],
    block: usize,
    values: usize,
    weights: &[SampleWeight],
    low: impl Fn(&mut [ProductAccumulator; OOD_SAMPLES], &[T]) + Sync,
) -> [F128; OOD_SAMPLES] {
    let partial = |(h, items): (usize, &[T])| {
        let mut sums: [ProductAccumulator; OOD_SAMPLES] = Default::default();
        low(&mut sums, items);
        let mut out = [F128::from_raw(0); OOD_SAMPLES];
        for ((out, sum), weight) in out.iter_mut().zip(sums).zip(weights) {
            *out = sum.reduce() * weight.high[h];
        }
        out
    };
    let add = |mut a: [F128; OOD_SAMPLES], b: [F128; OOD_SAMPLES]| {
        for (a, b) in a.iter_mut().zip(b) {
            *a += b;
        }
        a
    };
    let zero = [F128::from_raw(0); OOD_SAMPLES];
    if parallel::enabled(values) {
        let blocks = items.len() / block;
        let min_blocks = (blocks / (4 * rayon::current_num_threads()))
            .max(MIN_TASK / block)
            .clamp(1, 256);
        items
            .par_chunks(block)
            .enumerate()
            .with_min_len(min_blocks)
            .map(partial)
            .reduce(|| zero, add)
    } else {
        items.chunks(block).enumerate().map(partial).fold(zero, add)
    }
}

/// The commit samples `p̂(z_s)` of a trace's packed table `p`, for every
/// point in one pass over the rows: row `r` holds `p[2r] = row[0] | row[1]<<64`
/// and `p[2r + 1] = row[2] | row[3]<<64`. Each value takes one unreduced
/// product per point against the low table; each 256-value block takes one
/// product per point against the high table.
pub(crate) fn row_answers(rows: &[[u64; 4]], points: &[F128]) -> Result<Vec<F128>, WhirError> {
    let len = rows.len().checked_mul(2).ok_or(WhirError::LengthOverflow {
        part: WhirPart::CommitSamples,
    })?;
    let weights = sample_weights(points, len, WhirPart::CommitSamples)?;
    let Some(first) = weights.first() else {
        return Ok(Vec::new());
    };
    let block = first.low.len() / 2;
    let sums = match weights.as_slice() {
        [w0, w1] => {
            let l0_pairs = w0.low.as_chunks::<2>().0;
            let l1_pairs = w1.low.as_chunks::<2>().0;
            split_sums(rows, block, len, &weights, |sums, block| {
                let mut a0 = ProductAccumulator::default();
                let mut a1 = ProductAccumulator::default();
                for (row, (&[l0e, l0o], &[l1e, l1o])) in
                    block.iter().zip(l0_pairs.iter().zip(l1_pairs))
                {
                    let even = F128::from_raw(u128::from(row[0]) | (u128::from(row[1]) << 64));
                    let odd = F128::from_raw(u128::from(row[2]) | (u128::from(row[3]) << 64));
                    a0.fmadd(even, l0e);
                    a0.fmadd(odd, l0o);
                    a1.fmadd(even, l1e);
                    a1.fmadd(odd, l1o);
                }
                sums[0] = a0;
                sums[1] = a1;
            })
        }
        [w0] => {
            let l0_pairs = w0.low.as_chunks::<2>().0;
            split_sums(rows, block, len, &weights, |sums, block| {
                let mut a0 = ProductAccumulator::default();
                for (row, &[l0e, l0o]) in block.iter().zip(l0_pairs) {
                    let even = F128::from_raw(u128::from(row[0]) | (u128::from(row[1]) << 64));
                    let odd = F128::from_raw(u128::from(row[2]) | (u128::from(row[3]) << 64));
                    a0.fmadd(even, l0e);
                    a0.fmadd(odd, l0o);
                }
                sums[0] = a0;
            })
        }
        _ => split_sums(rows, block, len, &weights, |sums, block| {
            for (k, row) in block.iter().enumerate() {
                let even = F128::from_raw(u128::from(row[0]) | (u128::from(row[1]) << 64));
                let odd = F128::from_raw(u128::from(row[2]) | (u128::from(row[3]) << 64));
                for (sum, weight) in sums.iter_mut().zip(&weights) {
                    sum.fmadd(even, weight.low[2 * k]);
                    sum.fmadd(odd, weight.low[2 * k + 1]);
                }
            }
        }),
    };
    let mut answers = try_vec(WhirPart::CommitSamples, points.len())?;
    answers.extend_from_slice(&sums[..points.len()]);
    Ok(answers)
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "small literal tests")]
mod tests {
    use super::*;
    use crate::open::test_support::packed_rows;
    use binary_jolt_verifier::whir::sample::{sample_value as by_folding, sample_weight};

    /// The split answers and weight agree with the verifier's fold and with
    /// the weight's multilinear extension at Boolean points.
    // keep: (e) sampling rejects a malformed non-power-of-two table
    #[test]
    fn split_tables_match_the_verifier() {
        let z = F128::from_raw(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
        let other = F128::from_raw(0xdead_beef);
        for m in [0, 3, 8, 11] {
            let message: Vec<_> = (0..1u128 << m)
                .map(|t| F128::from_raw(t.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55))
                .collect();
            assert_eq!(
                sample_values(&message, &[z, other]).unwrap(),
                [
                    by_folding(z, &message).unwrap(),
                    by_folding(other, &message).unwrap()
                ]
            );
            let scale = F128::from_raw(77);
            let weight = SampleWeight::new(z, scale, m).unwrap();
            assert_eq!(weight.len(), 1 << m);
            for t in [0, (1usize << m) - 1, (1usize << m) / 3] {
                let xi: Vec<_> = (0..m)
                    .map(|l| F128::from_raw(u128::from(t >> l & 1 == 1)))
                    .collect();
                assert_eq!(weight.at(t), scale * sample_weight(z, &xi).unwrap());
            }
        }
        assert!(sample_values(&[F128::from_raw(1); 3], &[z]).is_err());
    }

    /// The row answers equal the verifier's fold of the packed table, for one
    /// and two points, below and above one 256-value block.
    // keep: (e) row sampling rejects invalid row and query counts
    #[test]
    fn row_answers_match_the_packed_table() {
        let points = [F128::from_raw(3), F128::from_raw(0x0bad_cafe_1234_5678)];
        for log_rows in [0, 3, 7, 10] {
            let rows: Vec<[u64; 4]> = (0..1u64 << log_rows)
                .map(|r| {
                    let x = r.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    [x, x ^ 0xff, x.rotate_left(7), !x]
                })
                .collect();
            let packed = packed_rows(&rows);
            let answers = row_answers(&rows, &points).unwrap();
            for (&z, &y) in points.iter().zip(&answers) {
                assert_eq!(y, by_folding(z, &packed).unwrap());
            }
            assert_eq!(row_answers(&rows, &points[..1]).unwrap(), answers[..1]);
            assert_eq!(row_answers(&rows, &[]).unwrap().len(), 0);
        }
        assert!(row_answers(&[[0; 4]; 3], &points).is_err());
        assert!(row_answers(&[[0; 4]; 2], &[F128::from_raw(1); 3]).is_err());
    }

    /// The flat tables hold each sample's low then high table, and their
    /// products are the weights.
    // keep: (a) device sample table uses the promised low-then-high layout
    #[test]
    fn flat_tables_hold_each_weight() {
        let points = [F128::from_raw(5), F128::from_raw(0xdead_beef)];
        for m in [3, 11] {
            let tables = SampleTables::answers(&points, m).unwrap();
            assert_eq!((tables.count(), tables.len()), (2, 1 << m));
            let (low, high) = (tables.low_len(), tables.high_len());
            let values = tables.values();
            for (s, &z) in points.iter().enumerate() {
                let weight = SampleWeight::new(z, F128::from_raw(1), m).unwrap();
                for t in [0, (1usize << m) - 1, 5] {
                    let entry = values[s * low + t % low] * values[2 * low + s * high + t / low];
                    assert_eq!(entry, weight.at(t));
                }
            }
        }
        assert!(SampleTables::new(&[]).unwrap().is_empty());
    }

    // keep: (c) the bridge's compact factors reconstruct the verifier's scaled weights
    #[test]
    fn bridge_factors_match_the_verifier() {
        let points = [F128::from_raw(5), F128::from_raw(0xdead_beef)];
        let gamma = F128::from_raw(77);
        for (m, shapes) in [(2, [4, 1, 1]), (16, [256, 256, 1]), (27, [256, 512, 1024])] {
            let len = 1 << m;
            let factors = BridgeSamples::new(&points, gamma, len).unwrap();
            let [low, lower, upper] = shapes;
            assert_eq!(
                [
                    factors.low_len(),
                    factors.high_low_len(),
                    factors.high_high_len()
                ],
                shapes
            );
            assert_eq!(low * factors.high_len(), len);
            let (lower_values, upper_values) =
                factors.high_factors().split_at(points.len() * lower);
            for (sample, (z, scale)) in [(points[0], gamma), (points[1], gamma * gamma)]
                .into_iter()
                .enumerate()
            {
                for t in [0, len / 3, len - 1] {
                    let h = t / low;
                    let expected_point: Vec<_> = (0..m)
                        .map(|l| F128::from_raw(u128::from(t >> l & 1 != 0)))
                        .collect();
                    let weight = factors.low_values()[sample * low + t % low]
                        * lower_values[sample * lower + h % lower]
                        * upper_values[sample * upper + h / lower];
                    assert_eq!(weight, scale * sample_weight(z, &expected_point).unwrap());
                }
            }
        }
    }
}
