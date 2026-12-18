//! Streaming bridge weights and the first sumcheck round (`docs/book/src/02-commitment.md`,
//! "The bridge"). Rows stay in their four-word representation.

use crate::parallel::MIN_TASK;
use crate::rounds::{accumulate_scalar_pair, merge_coefficients};
use crate::sample::SampleWeight;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::whir::error::{checked_product, try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::field::pack;
use jolt_field::{Accumulator, One, WithAccumulator, F128};
use rayon::prelude::*;
use std::sync::Mutex;

type ProductAccumulator = <F128 as WithAccumulator>::Accumulator;

const PHI_WORDS: usize = 4;
pub(crate) const DIRECT_PHI_ROWS: usize = 32;

/// Asymmetric equality-table split keeping `low` at most `2^8` (4 KiB, L1D-resident)
/// for all practical trace sizes (`t <= 24`) while capping `high` at `2^16` (1 MiB)
/// up to the maximum `t = 32` dimension.
#[inline]
pub(crate) fn low_split_bits(t: usize) -> usize {
    (t / 2).min(8).max(t.saturating_sub(16))
}

struct RoundSums<'a> {
    sums: [ProductAccumulator; 2],
    total: &'a Mutex<[ProductAccumulator; 2]>,
}

impl Drop for RoundSums<'_> {
    fn drop(&mut self) {
        let mut total = self.total.lock().unwrap_or_else(|error| error.into_inner());
        for (sum, other) in total.iter_mut().zip(self.sums) {
            sum.merge(other);
        }
    }
}

/// 8-bit byte lookup tables (128 KiB, L2-resident) for `(Phi(e), Phi(r0 * e))`,
/// with both maps packed in each 32-byte entry. Constructed once per opening.
pub struct PhiTables {
    entries: Vec<[u64; PHI_WORDS]>,
}

impl PhiTables {
    pub fn new(alpha: F128, r0: F128) -> Result<Self, WhirError> {
        Self::new_scaled(alpha, r0, F128::one())
    }

    fn new_scaled(alpha: F128, r0: F128, scale: F128) -> Result<Self, WhirError> {
        let columns = Self::columns(alpha, r0, scale).map(|pair| {
            std::array::from_fn::<u64, PHI_WORDS, _>(|i| {
                (pair[i / 2].to_raw() >> (64 * (i % 2))) as u64
            })
        });
        let mut entries = try_vec(WhirPart::CyclePoint, 16 * 256)?;
        entries.resize(16 * 256, [0u64; PHI_WORDS]);
        for (table, basis) in entries
            .as_chunks_mut::<256>()
            .0
            .iter_mut()
            .zip(columns.as_chunks::<8>().0)
        {
            for byte in 1usize..256 {
                let bit = byte.trailing_zeros() as usize;
                let previous = table[byte & (byte - 1)];
                table[byte] = std::array::from_fn(|i| previous[i] ^ basis[bit][i]);
            }
        }
        Ok(Self { entries })
    }

    /// Returns the two maps in that order, using 16 byte-table lookups.
    #[inline]
    pub fn evaluate(&self, e: F128) -> [F128; 2] {
        let bytes = e.to_raw().to_le_bytes();
        #[cfg(all(
            feature = "arch",
            any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon")
            )
        ))]
        let out = if let Ok(tables) =
            <&[[[u64; PHI_WORDS]; 256]; 16]>::try_from(self.entries.as_chunks::<256>().0)
        {
            crate::arch::phi_lookup(tables, bytes)
        } else {
            self.evaluate_scalar(bytes)
        };
        #[cfg(not(all(
            feature = "arch",
            any(
                target_arch = "x86_64",
                all(target_arch = "aarch64", target_feature = "neon")
            )
        )))]
        let out = self.evaluate_scalar(bytes);
        std::array::from_fn(|map| pack(out[map * 2], out[map * 2 + 1]))
    }

    #[inline]
    fn evaluate_scalar(&self, bytes: [u8; 16]) -> [u64; PHI_WORDS] {
        let tables = self.entries.as_chunks::<256>().0;
        let mut sum = [0u64; PHI_WORDS];
        for (i, byte) in bytes.into_iter().enumerate() {
            let entry = tables[i][usize::from(byte)];
            for j in 0..PHI_WORDS {
                sum[j] ^= entry[j];
            }
        }
        sum
    }

    /// `(Φ(x^i), Φ(r0·x^i))` for each bit `i` of `e`; both maps are GF(2)-linear in `e`.
    fn columns(alpha: F128, r0: F128, scale: F128) -> [[F128; 2]; 128] {
        let powers = Self::scaled_powers(alpha, scale);
        let mut rx = r0;
        std::array::from_fn(|i| {
            let pair = [powers[i], Self::from_bits(&powers, rx)];
            rx = rx.mul_x();
            pair
        })
    }

    fn powers(alpha: F128) -> [F128; 128] {
        Self::scaled_powers(alpha, F128::one())
    }

    fn scaled_powers(alpha: F128, scale: F128) -> [F128; 128] {
        let mut powers = [scale; 128];
        let mut power = scale;
        for entry in powers.iter_mut().skip(1) {
            power *= alpha;
            *entry = power;
        }
        powers
    }

    fn pair(powers: &[F128], r0: F128, e: F128) -> [F128; 2] {
        [Self::from_bits(powers, e), Self::from_bits(powers, r0 * e)]
    }

    fn from_bits(powers: &[F128], e: F128) -> F128 {
        powers
            .iter()
            .enumerate()
            .filter_map(|(bit, power)| ((e.to_raw() >> bit) & 1 != 0).then_some(*power))
            .sum()
    }
}

enum BridgePhi {
    Byte(PhiTables),
    Direct { powers: Vec<F128>, r0: F128 },
}

impl BridgePhi {
    fn new(alpha: F128, r0: F128, rows: usize, scale: F128) -> Result<Self, WhirError> {
        if rows > DIRECT_PHI_ROWS {
            return PhiTables::new_scaled(alpha, r0, scale).map(Self::Byte);
        }
        let mut powers = try_vec(WhirPart::CyclePoint, 128)?;
        powers.extend(PhiTables::scaled_powers(alpha, scale));
        Ok(Self::Direct { powers, r0 })
    }
}

/// The Φ column pairs and the low and high equality tables of a bridge weight.
pub(crate) struct FoldTables {
    pub(crate) phi: Vec<[F128; 2]>,
    pub(crate) low: Vec<F128>,
    pub(crate) high: Vec<F128>,
}

/// Temporary lookup and split equality tables; consuming the first pass releases
/// all three allocations before the first fold reuses `D` for its message.
pub struct BridgeTables {
    phi: BridgePhi,
    low: Vec<F128>,
    high: Vec<F128>,
    pairs: usize,
}

impl BridgeTables {
    /// Supports every packed dimension `2..=33`, including empty low halves.
    pub fn new(point: &[F128], alpha: F128) -> Result<Self, WhirError> {
        Self::new_scaled(point, alpha, F128::one())
    }

    pub(crate) fn new_scaled(point: &[F128], alpha: F128, scale: F128) -> Result<Self, WhirError> {
        let (r0, low, high) = Self::split_with(point, low_split_bits)?;
        let pairs = checked_product(WhirPart::Rows, &[low.len(), high.len()])?;
        Ok(Self {
            phi: BridgePhi::new(alpha, r0, pairs, scale)?,
            low,
            high,
            pairs,
        })
    }

    /// `r0` and the equality tables of the low and high halves of the rest.
    fn split_with(
        point: &[F128],
        low_bits: impl FnOnce(usize) -> usize,
    ) -> Result<(F128, Vec<F128>, Vec<F128>), WhirError> {
        let log_rows = point.len().saturating_sub(1);
        if !(2..=33).contains(&point.len()) {
            return Err(WhirError::UnsupportedGeometry { log_rows });
        }
        let (r0, rest) = point
            .split_first()
            .ok_or(WhirError::UnsupportedGeometry { log_rows })?;
        let (lo, hi) = rest.split_at(low_bits(rest.len()));
        let table = |half| {
            equality_table(half).map_err(|_| WhirError::Allocation {
                part: WhirPart::CyclePoint,
            })
        };
        Ok((*r0, table(lo)?, table(hi)?))
    }

    pub(crate) fn pairs(&self) -> usize {
        self.pairs
    }

    pub(crate) fn byte_parts(&self) -> Option<(&PhiTables, &[F128], &[F128])> {
        match &self.phi {
            BridgePhi::Byte(phi) => Some((phi, &self.low, &self.high)),
            BridgePhi::Direct { .. } => None,
        }
    }

    #[inline]
    pub(crate) fn evaluate_row(&self, k: usize) -> [F128; 2] {
        let e =
            self.low[k & (self.low.len() - 1)] * self.high[k >> self.low.len().trailing_zeros()];
        self.phi.evaluate(e)
    }

    /// The Φ columns and balanced split equality tables for the noncompact
    /// backend fold (`low_len = 2^(floor(log_rows / 2))`).
    pub(crate) fn fold_tables(
        point: &[F128],
        alpha: F128,
        scale: F128,
    ) -> Result<FoldTables, WhirError> {
        let (r0, low, high) = Self::split_with(point, |t| t / 2)?;
        let mut phi = try_vec(WhirPart::CyclePoint, 128)?;
        phi.extend(PhiTables::columns(alpha, r0, scale));
        Ok(FoldTables { phi, low, high })
    }

    /// Isolated weight-evaluation diagnostic, excluding the fused row arithmetic.
    #[cfg(feature = "test-utils")]
    pub fn measure_weights(&self) {
        let evaluate = |e| match &self.phi {
            BridgePhi::Byte(phi) => phi.evaluate(e),
            BridgePhi::Direct { powers, r0 } => PhiTables::pair(powers, *r0, e),
        };
        let weights = self.row_weights(evaluate);
        (0..self.pairs)
            .into_par_iter()
            .with_min_len(1024)
            .for_each(|k| {
                let _ = std::hint::black_box(weights(k));
            });
    }

    /// Reads each row once; writes `W0`, `D` and accumulates `u0`, `u2` together.
    /// Item 8 uses this for the first lane round whenever `k0 >= 1`.
    pub fn first_round(self, rows: &[[u64; 4]]) -> Result<FirstRound, WhirError> {
        self.first_round_impl::<false>(rows)
    }

    /// Measurement entry point using native-field accumulation.
    pub fn first_round_composed(self, rows: &[[u64; 4]]) -> Result<FirstRound, WhirError> {
        self.first_round_impl::<true>(rows)
    }

    fn first_round_impl<const COMPOSED: bool>(
        self,
        rows: &[[u64; 4]],
    ) -> Result<FirstRound, WhirError> {
        match &self.phi {
            BridgePhi::Byte(phi) => self.first_round_with::<COMPOSED>(rows, |e| phi.evaluate(e)),
            BridgePhi::Direct { powers, r0 } => {
                self.first_round_with::<COMPOSED>(rows, |e| PhiTables::pair(powers, *r0, e))
            }
        }
    }

    /// Uses each face's bridge on its half, with one pair of full-table buffers.
    pub(crate) fn first_round_faces(
        bytecode: Self,
        image: Self,
        rows: &[[u64; 4]],
    ) -> Result<FirstRound, WhirError> {
        let expected = checked_product(WhirPart::Rows, &[bytecode.pairs, 2])?;
        if image.pairs != bytecode.pairs || rows.len() != expected {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected,
                actual: rows.len(),
            });
        }
        match (&bytecode.phi, &image.phi) {
            (BridgePhi::Byte(b), BridgePhi::Byte(i)) => Self::face_kernel(
                &bytecode,
                &image,
                rows,
                |e| b.evaluate(e),
                |e| i.evaluate(e),
            ),
            (BridgePhi::Direct { powers, r0 }, BridgePhi::Byte(i)) => Self::face_kernel(
                &bytecode,
                &image,
                rows,
                |e| PhiTables::pair(powers, *r0, e),
                |e| i.evaluate(e),
            ),
            (BridgePhi::Byte(b), BridgePhi::Direct { powers, r0 }) => Self::face_kernel(
                &bytecode,
                &image,
                rows,
                |e| b.evaluate(e),
                |e| PhiTables::pair(powers, *r0, e),
            ),
            (
                BridgePhi::Direct { powers: bp, r0: br },
                BridgePhi::Direct { powers: ip, r0: ir },
            ) => Self::face_kernel(
                &bytecode,
                &image,
                rows,
                |e| PhiTables::pair(bp, *br, e),
                |e| PhiTables::pair(ip, *ir, e),
            ),
        }
    }

    fn face_kernel(
        bytecode: &Self,
        image: &Self,
        rows: &[[u64; 4]],
        bytecode_phi: impl Fn(F128) -> [F128; 2] + Sync,
        image_phi: impl Fn(F128) -> [F128; 2] + Sync,
    ) -> Result<FirstRound, WhirError> {
        let bytecode_weights = bytecode.row_weights(bytecode_phi);
        let image_weights = image.row_weights(image_phi);
        Self::first_round_kernel::<false>(rows, |k| {
            if k < bytecode.pairs {
                bytecode_weights(k)
            } else {
                image_weights(k - bytecode.pairs)
            }
        })
    }

    /// The unfolded level-zero message and weight, for a first round that is
    /// affine: symbols `2k, 2k + 1` are row `k`'s halves, with weights
    /// `W0[k] = Δ[k] + W1[k]` and `W1[k]`, plus each commit sample's scaled
    /// weight `γ_0^s·X_t(z_s)`. One pass writes both vectors.
    pub(crate) fn dense(
        self,
        rows: &[[u64; 4]],
        samples: &[SampleWeight],
    ) -> Result<FoldedBridge, WhirError> {
        if rows.len() != self.pairs {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: self.pairs,
                actual: rows.len(),
            });
        }
        match &self.phi {
            BridgePhi::Byte(phi) => {
                Self::dense_kernel(rows, samples, self.row_weights(|e| phi.evaluate(e)))
            }
            BridgePhi::Direct { powers, r0 } => Self::dense_kernel(
                rows,
                samples,
                self.row_weights(|e| PhiTables::pair(powers, *r0, e)),
            ),
        }
    }

    /// Writes row `k`'s message halves and their weights `W0[k], W1[k]` from
    /// `evaluate(k) = (Δ[k], W1[k])`, plus every sample's weight.
    fn dense_kernel(
        rows: &[[u64; 4]],
        samples: &[SampleWeight],
        evaluate: impl Fn(usize) -> [F128; 2] + Sync,
    ) -> Result<FoldedBridge, WhirError> {
        let expected = 2 * rows.len();
        if let Some(actual) = samples
            .iter()
            .map(SampleWeight::len)
            .find(|&l| l != expected)
        {
            return Err(WhirError::Shape {
                part: WhirPart::CommitSamples,
                expected,
                actual,
            });
        }
        let mut message = try_vec(WhirPart::Rows, rows.len())?;
        let mut weight = try_vec(WhirPart::CyclePoint, rows.len())?;
        rows.par_iter()
            .enumerate()
            .with_min_len(MIN_TASK)
            .map(|(k, row)| {
                let [delta, w1] = evaluate(k);
                let (mut even, mut odd) = (delta + w1, w1);
                for sample in samples {
                    even += sample.at(2 * k);
                    odd += sample.at(2 * k + 1);
                }
                ([pack(row[0], row[1]), pack(row[2], row[3])], [even, odd])
            })
            .unzip_into_vecs(&mut message, &mut weight);
        Ok(FoldedBridge {
            message: message.into_flattened(),
            weight: weight.into_flattened(),
        })
    }

    fn row_weights<'a>(
        &'a self,
        evaluate: impl Fn(F128) -> [F128; 2] + Sync + 'a,
    ) -> impl Fn(usize) -> [F128; 2] + Sync + 'a {
        move |k| {
            let e = self.low[k & (self.low.len() - 1)]
                * self.high[k >> self.low.len().trailing_zeros()];
            evaluate(e)
        }
    }

    fn first_round_with<const COMPOSED: bool>(
        &self,
        rows: &[[u64; 4]],
        evaluate: impl Fn(F128) -> [F128; 2] + Sync,
    ) -> Result<FirstRound, WhirError> {
        if rows.len() != self.pairs {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: self.pairs,
                actual: rows.len(),
            });
        }
        Self::first_round_kernel::<COMPOSED>(rows, self.row_weights(evaluate))
    }

    fn first_round_kernel<const COMPOSED: bool>(
        rows: &[[u64; 4]],
        evaluate: impl Fn(usize) -> [F128; 2] + Sync,
    ) -> Result<FirstRound, WhirError> {
        let mut w0 = try_vec(WhirPart::CyclePoint, rows.len())?;
        let mut d = try_vec(WhirPart::CyclePoint, rows.len())?;
        #[cfg(all(feature = "arch", target_os = "linux", target_arch = "x86_64"))]
        {
            crate::arch::prefault_capacity(&mut w0);
            crate::arch::prefault_capacity(&mut d);
        }
        let total = Mutex::new([ProductAccumulator::default(); 2]);
        rows.par_iter()
            .enumerate()
            .with_min_len(1024)
            .map_init(
                || RoundSums {
                    sums: [ProductAccumulator::default(); 2],
                    total: &total,
                },
                |sums, (k, row)| {
                    let [delta, w1] = evaluate(k);
                    let w0 = delta + w1;
                    let a = pack(row[0], row[1]);
                    let b = pack(row[2], row[3]);
                    sums.sums[0].fmadd(w0, a);
                    sums.sums[1].fmadd(delta, a + b);
                    (w0, delta)
                },
            )
            .unzip_into_vecs(&mut w0, &mut d);
        let sums = total
            .into_inner()
            .unwrap_or_else(|error| error.into_inner());
        Ok(FirstRound {
            w0,
            d,
            coefficients: sums.map(Accumulator::reduce),
        })
    }
}

/// The two exact-sized weight allocations retained across the first challenge.
/// The coefficients are the constant and quadratic terms; the linear term is
/// recovered from the running claim by the sumcheck caller.
pub struct FirstRound {
    w0: Vec<F128>,
    d: Vec<F128>,
    coefficients: [F128; 2],
}

impl FirstRound {
    pub fn coefficients(&self) -> [F128; 2] {
        self.coefficients
    }
    #[cfg(test)]
    fn weights(&self) -> (&[F128], &[F128]) {
        (&self.w0, &self.d)
    }

    /// Reuses `D` for the folded message and updates `W0` in place.
    /// The opening recycles their storage for extension codewords after the
    /// last lane fold has written smaller message and weight allocations.
    pub fn fold(self, rows: &[[u64; 4]], challenge: F128) -> Result<FoldedBridge, WhirError> {
        self.fold_impl::<false>(rows, challenge)
    }

    /// Measurement entry point using the native-field fold.
    pub fn fold_composed(
        self,
        rows: &[[u64; 4]],
        challenge: F128,
    ) -> Result<FoldedBridge, WhirError> {
        self.fold_impl::<true>(rows, challenge)
    }

    fn fold_impl<const COMPOSED: bool>(
        mut self,
        rows: &[[u64; 4]],
        challenge: F128,
    ) -> Result<FoldedBridge, WhirError> {
        self.check_rows(rows)?;
        rows.par_iter()
            .zip(self.w0.par_iter_mut())
            .zip(self.d.par_iter_mut())
            .with_min_len(MIN_TASK)
            .for_each(|((row, weight), delta)| {
                bind_row(row, weight, delta, challenge);
            });
        Ok(self.into_folded())
    }

    pub(crate) fn fold_with_coefficients(
        mut self,
        rows: &[[u64; 4]],
        challenge: F128,
    ) -> Result<(FoldedBridge, [F128; 2]), WhirError> {
        self.check_rows(rows)?;
        let (pairs, remainder) = rows.as_chunks::<2>();
        if pairs.is_empty() || !remainder.is_empty() {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: rows.len().max(1).next_multiple_of(2),
                actual: rows.len(),
            });
        }
        let coefficients = pairs
            .par_iter()
            .zip(self.w0.as_chunks_mut::<2>().0.par_iter_mut())
            .zip(self.d.as_chunks_mut::<2>().0.par_iter_mut())
            .with_min_len(MIN_TASK / 2)
            .fold(
                || [ProductAccumulator::default(); 2],
                |mut sums, ((rows, weights), deltas)| {
                    for ((row, weight), delta) in
                        rows.iter().zip(weights.iter_mut()).zip(deltas.iter_mut())
                    {
                        bind_row(row, weight, delta, challenge);
                    }
                    accumulate_scalar_pair::<F128>(&mut sums, *deltas, *weights);
                    sums
                },
            )
            .reduce(
                || [ProductAccumulator::default(); 2],
                merge_coefficients::<F128>,
            )
            .map(Accumulator::reduce);
        Ok((self.into_folded(), coefficients))
    }

    fn check_rows(&self, rows: &[[u64; 4]]) -> Result<(), WhirError> {
        if rows.len() != self.w0.len() {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: self.w0.len(),
                actual: rows.len(),
            });
        }
        Ok(())
    }

    fn into_folded(self) -> FoldedBridge {
        FoldedBridge {
            message: self.d,
            weight: self.w0,
        }
    }
}

#[inline]
fn bind_row(row: &[u64; 4], weight: &mut F128, delta: &mut F128, challenge: F128) {
    let [a0, a1, b0, b1] = *row;
    let a = pack(a0, a1);
    let b = pack(b0, b1);
    *weight += challenge * *delta;
    *delta = a + challenge * (a + b);
}

/// Message and weight for subsequent adjacent-pair rounds, owned by item 8.
pub struct FoldedBridge {
    pub message: Vec<F128>,
    pub weight: Vec<F128>,
}

impl FoldedBridge {
    /// The `t=1`, `k0=0` recipe: four symbols and four weights from the
    /// definition, without lookup, split, `W0` or `D` allocations.
    pub fn dense(rows: &[[u64; 4]; 2], point: &[F128; 2], alpha: F128) -> Result<Self, WhirError> {
        let powers = PhiTables::powers(alpha);
        let mut message = try_vec(WhirPart::Rows, 4)?;
        let mut weight = try_vec(WhirPart::CyclePoint, 4)?;
        for row in rows {
            for pair in row.as_chunks::<2>().0 {
                message.push(pack(pair[0], pair[1]));
            }
        }
        for z in 0..4 {
            let eq = point
                .iter()
                .enumerate()
                .map(|(bit, r)| {
                    if z >> bit & 1 == 0 {
                        F128::one() + *r
                    } else {
                        *r
                    }
                })
                .product();
            weight.push(PhiTables::from_bits(&powers, eq));
        }
        Ok(Self { message, weight })
    }
}

impl BridgePhi {
    fn evaluate(&self, e: F128) -> [F128; 2] {
        match self {
            Self::Byte(table) => table.evaluate(e),
            Self::Direct { powers, r0 } => PhiTables::pair(powers, *r0, e),
        }
    }
}

/// The snapshot pair's bridge: two request tables over the same rows, the
/// second already scaled by `λ`, whose row weights add.
impl BridgeTables {
    fn check_shared(left: &Self, right: &Self, rows: &[[u64; 4]]) -> Result<(), WhirError> {
        if left.pairs != right.pairs || rows.len() != left.pairs {
            return Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: left.pairs,
                actual: rows.len(),
            });
        }
        Ok(())
    }

    pub(crate) fn first_round_shared(
        left: Self,
        right: Self,
        rows: &[[u64; 4]],
    ) -> Result<FirstRound, WhirError> {
        Self::check_shared(&left, &right, rows)?;
        if let (BridgePhi::Byte(l), BridgePhi::Byte(r)) = (&left.phi, &right.phi) {
            let lw = left.row_weights(|e| l.evaluate(e));
            let rw = right.row_weights(|e| r.evaluate(e));
            return Self::first_round_kernel::<false>(rows, |k| add(lw(k), rw(k)));
        }
        let lw = left.row_weights(|e| left.phi.evaluate(e));
        let rw = right.row_weights(|e| right.phi.evaluate(e));
        Self::first_round_kernel::<false>(rows, |k| add(lw(k), rw(k)))
    }

    /// The unfolded level-zero message and weight of [`Self::dense`] for the
    /// pair, for a snapshot whose level 0 is Johnson.
    pub(crate) fn dense_shared(
        left: Self,
        right: Self,
        rows: &[[u64; 4]],
        samples: &[SampleWeight],
    ) -> Result<FoldedBridge, WhirError> {
        Self::check_shared(&left, &right, rows)?;
        let lw = left.row_weights(|e| left.phi.evaluate(e));
        let rw = right.row_weights(|e| right.phi.evaluate(e));
        Self::dense_kernel(rows, samples, |k| add(lw(k), rw(k)))
    }
}

fn add(a: [F128; 2], b: [F128; 2]) -> [F128; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests assert successful bridge construction"
)]
#[path = "bridge_tests.rs"]
mod tests;
