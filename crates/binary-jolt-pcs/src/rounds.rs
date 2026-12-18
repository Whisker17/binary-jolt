//! Adjacent-pair sumcheck rounds after the streaming bridge round.

use crate::parallel::MIN_TASK;
use binary_jolt_verifier::whir::error::{try_vec, WhirError, WhirPart};
use binary_jolt_verifier::whir::field::{OpeningElement, OpeningField};
use jolt_field::{Accumulator, WithAccumulator};
use rayon::prelude::*;

#[path = "affine.rs"]
mod affine;
pub(crate) use affine::AffineLevel;
pub use affine::AffineResponse;
#[cfg(feature = "test-utils")]
pub use affine::{affine_level, AffineFolds};

type ProductAccumulator<F> = <F as WithAccumulator>::Accumulator;
type FoldBuffers<F> = (Vec<F>, Vec<F>);

pub(crate) struct ScalarLevel<F: OpeningField> {
    remaining: usize,
    release: bool,
    shards: Option<(usize, usize)>,
    buffers: Option<FoldBuffers<F>>,
}

impl<F: OpeningField> ScalarLevel<F> {
    pub(crate) fn bind_round(
        &mut self,
        state: &mut RoundState<F>,
        challenge: F,
    ) -> Result<Option<[F; 2]>, WhirError> {
        self.remaining = self.remaining.checked_sub(1).ok_or(WhirError::Shape {
            part: WhirPart::Rounds,
            expected: 1,
            actual: 0,
        })?;
        let Some((shard_len, active)) = self.shards else {
            if self.remaining != 0 {
                state.fold(challenge, false)?;
                return state.coefficients().map(Some);
            }
            if self.release {
                self.buffers = Some(state.fold_releasing(challenge)?);
            } else {
                state.fold(challenge, false)?;
            }
            return Ok(None);
        };
        let shards = state
            .message
            .par_chunks_exact_mut(shard_len)
            .zip(state.weight.par_chunks_exact_mut(shard_len))
            .with_max_len(1);
        self.shards = Some((shard_len, active / 2));
        // A shard keeps at least two values after any fold followed by
        // another round, so each worker can sum that round's cached values.
        if self.remaining != 0 {
            let coefficients = shards
                .map(|(message, weight)| {
                    fold_and_accumulate(&mut message[..active], &mut weight[..active], challenge)
                })
                .reduce(
                    || [ProductAccumulator::<F>::default(); 2],
                    merge_coefficients::<F>,
                )
                .map(Accumulator::reduce);
            Ok(Some(coefficients))
        } else {
            shards.for_each(|(message, weight)| {
                F::fold_adjacent(&mut message[..active], challenge);
                F::fold_adjacent(&mut weight[..active], challenge);
            });
            Ok(None)
        }
    }

    pub(crate) fn finish(self, state: &mut RoundState<F>) -> Option<FoldBuffers<F>> {
        let Some((shard_len, active)) = self.shards else {
            return self.buffers;
        };
        if let Some(buffers) = self.buffers.filter(|_| self.remaining == 0) {
            Some(state.gather_prefixes(buffers, shard_len, active))
        } else {
            state.compact_prefixes(shard_len, active);
            None
        }
    }
}

/// Dense message and weight, with the low variables bound first.
pub(crate) struct RoundState<F: OpeningField = OpeningElement> {
    pub(crate) message: Vec<F>,
    pub(crate) weight: Vec<F>,
}

impl<F: OpeningField> RoundState<F> {
    pub(crate) fn new(message: Vec<F>, weight: Vec<F>) -> Result<Self, WhirError> {
        if !message.len().is_power_of_two() {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: message
                    .len()
                    .checked_next_power_of_two()
                    .unwrap_or(usize::MAX),
                actual: message.len(),
            });
        }
        if weight.len() != message.len() {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: message.len(),
                actual: weight.len(),
            });
        }
        Ok(Self { message, weight })
    }

    pub(crate) fn coefficients(&self) -> Result<[F; 2], WhirError> {
        self.validate_round()?;
        let chunk_len = self.chunk_len();
        let coefficients = self
            .message
            .par_chunks(chunk_len)
            .zip(self.weight.par_chunks(chunk_len))
            .with_max_len(1)
            .map(|(message, weight)| accumulate_coefficients(message, weight))
            .reduce(
                || [ProductAccumulator::<F>::default(); 2],
                merge_coefficients::<F>,
            );
        Ok(coefficients.map(Accumulator::reduce))
    }

    /// A level boundary releases both old allocations before the next oracle.
    pub(crate) fn fold(&mut self, challenge: F, release: bool) -> Result<(), WhirError> {
        if release {
            return self.fold_releasing(challenge).map(drop);
        }
        self.validate_round()?;
        let chunk_len = self.chunk_len();
        self.message
            .par_chunks_mut(chunk_len)
            .zip(self.weight.par_chunks_mut(chunk_len))
            .with_max_len(1)
            .for_each(|(message, weight)| {
                F::fold_adjacent(message, challenge);
                F::fold_adjacent(weight, challenge);
            });
        self.compact(chunk_len);
        Ok(())
    }

    fn compact(&mut self, chunk_len: usize) {
        let len = self.message.len() / 2;
        if rayon::current_num_threads() == 1 || self.message.len() < 1 << 19 {
            // Each worker leaves its folded values in the first half of its
            // input chunk. Ascending moves cannot overwrite an unread chunk.
            for start in (chunk_len..self.message.len()).step_by(chunk_len) {
                let end = (start + chunk_len).min(self.message.len());
                let folded_end = start + (end - start) / 2;
                self.message.copy_within(start..folded_end, start / 2);
                self.weight.copy_within(start..folded_end, start / 2);
            }
        } else {
            let half_chunk = chunk_len / 2;
            let mut start = chunk_len;
            while start < self.message.len() {
                let end = start.saturating_mul(2).min(self.message.len());
                let (message_front, message_source) = self.message.split_at_mut(start);
                let (weight_front, weight_source) = self.weight.split_at_mut(start);
                let message_source = &message_source[..end - start];
                let weight_source = &weight_source[..end - start];
                // A joined wave copies chunk indices a..2a below a's input.
                // Earlier waves have already saved every prefix it can overwrite.
                message_front[start / 2..end / 2]
                    .par_chunks_mut(MIN_TASK)
                    .zip(weight_front[start / 2..end / 2].par_chunks_mut(MIN_TASK))
                    .enumerate()
                    .with_max_len(1)
                    .for_each(|(piece, (message, weight))| {
                        let mut copied = 0;
                        while copied < message.len() {
                            let output_offset = piece * MIN_TASK + copied;
                            let in_prefix = output_offset % half_chunk;
                            let source_offset =
                                (output_offset / half_chunk) * chunk_len + in_prefix;
                            let count = (half_chunk - in_prefix).min(message.len() - copied);
                            message[copied..copied + count].copy_from_slice(
                                &message_source[source_offset..source_offset + count],
                            );
                            weight[copied..copied + count].copy_from_slice(
                                &weight_source[source_offset..source_offset + count],
                            );
                            copied += count;
                        }
                    });
                start = end;
            }
        }
        self.message.truncate(len);
        self.weight.truncate(len);
    }

    /// Returns the previous allocations after folding into exact-size buffers.
    pub(crate) fn fold_releasing(&mut self, challenge: F) -> Result<FoldBuffers<F>, WhirError> {
        self.validate_round()?;
        let len = self.message.len() / 2;
        let chunk_len = self.chunk_len();
        let mut message = try_vec(WhirPart::FinalValues, len)?;
        let mut weight = try_vec(WhirPart::FinalValues, len)?;
        let grain = (chunk_len / 2).max(1);
        self.message
            .par_chunks_exact(2)
            .zip(self.weight.par_chunks_exact(2))
            .with_min_len(grain)
            .with_max_len(grain)
            .map(|(f, w)| {
                (
                    f[0] + challenge * (f[0] + f[1]),
                    w[0] + challenge * (w[0] + w[1]),
                )
            })
            .unzip_into_vecs(&mut message, &mut weight);
        Ok((
            std::mem::replace(&mut self.message, message),
            std::mem::replace(&mut self.weight, weight),
        ))
    }

    /// Runs a level while retaining folded prefixes in the original allocation.
    /// The response callback runs on the caller after coefficient reduction joins.
    #[cfg(test)]
    pub(crate) fn run_level(
        &mut self,
        count: usize,
        release: bool,
        respond: &mut impl FnMut([F; 2]) -> Result<F, WhirError>,
    ) -> Result<Option<FoldBuffers<F>>, WhirError> {
        if count == 0 {
            return Ok(None);
        }
        let (mut level, first) = self.start_scalar_level(count, release, None)?;
        let mut record = Some(first);
        while let Some(current) = record {
            match respond(current).and_then(|challenge| level.bind_round(self, challenge)) {
                Ok(next) => record = next,
                Err(error) => {
                    drop(level.finish(self));
                    return Err(error);
                }
            }
        }
        Ok(level.finish(self))
    }

    pub(crate) fn start_scalar_level(
        &self,
        count: usize,
        release: bool,
        coefficients: Option<[F; 2]>,
    ) -> Result<(ScalarLevel<F>, [F; 2]), WhirError> {
        self.validate_round()?;
        let available = self.message.len().trailing_zeros() as usize;
        if count == 0 {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: 1,
                actual: 0,
            });
        }
        if count > available {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: available,
                actual: count,
            });
        }
        let final_len = self.message.len() >> count;
        const SHARDS: usize = 32;
        let fused = count >= 2
            && rayon::current_num_threads() > 1
            && self.message.len() >= 1 << 18
            && final_len >= SHARDS;
        let shard_len = self.message.len() / SHARDS;
        let buffers = if fused && release {
            Some((
                try_vec(WhirPart::FinalValues, final_len)?,
                try_vec(WhirPart::FinalValues, final_len)?,
            ))
        } else {
            None
        };
        Ok((
            ScalarLevel {
                remaining: count,
                release,
                shards: fused.then_some((shard_len, shard_len)),
                buffers,
            },
            match coefficients {
                Some(coefficients) => coefficients,
                None => self.coefficients()?,
            },
        ))
    }

    /// Moves the first `active` values of every `shard_len` shard into the
    /// empty `buffers`, whose capacity holds them all, and returns the
    /// previous allocations. `active` is a power of two.
    fn gather_prefixes(
        &mut self,
        buffers: FoldBuffers<F>,
        shard_len: usize,
        active: usize,
    ) -> FoldBuffers<F> {
        self.gather_prefixes_strided(buffers, shard_len, shard_len, active)
    }

    fn gather_prefixes_strided(
        &mut self,
        (mut message, mut weight): FoldBuffers<F>,
        msg_stride: usize,
        wt_stride: usize,
        active: usize,
    ) -> FoldBuffers<F> {
        let shift = active.trailing_zeros();
        let mask = active - 1;
        (0..self.message.len() / msg_stride * active)
            .into_par_iter()
            .with_min_len(active)
            .with_max_len(active)
            .map(|i| {
                let block = i >> shift;
                let offset = i & mask;
                (
                    self.message[block * msg_stride + offset],
                    self.weight[block * wt_stride + offset],
                )
            })
            .unzip_into_vecs(&mut message, &mut weight);
        (
            std::mem::replace(&mut self.message, message),
            std::mem::replace(&mut self.weight, weight),
        )
    }

    fn compact_prefixes(&mut self, shard_len: usize, active: usize) {
        self.compact_prefixes_strided(shard_len, shard_len, active);
    }

    fn compact_prefixes_strided(&mut self, msg_stride: usize, wt_stride: usize, active: usize) {
        // Ascending moves end below the next unread shard. The level geometry
        // guarantees each shard retains a nonempty power-of-two prefix.
        let count = self.message.len() / msg_stride;
        for block in 1..count {
            let destination = block * active;
            let msrc = block * msg_stride;
            let wsrc = block * wt_stride;
            self.message.copy_within(msrc..msrc + active, destination);
            self.weight.copy_within(wsrc..wsrc + active, destination);
        }
        let len = count * active;
        self.message.truncate(len);
        self.weight.truncate(len);
    }

    fn validate_round(&self) -> Result<(), WhirError> {
        if self.message.len() < 2 || !self.message.len().is_power_of_two() {
            return Err(WhirError::Shape {
                part: WhirPart::Rounds,
                expected: 2,
                actual: self.message.len(),
            });
        }
        if self.weight.len() != self.message.len() {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: self.message.len(),
                actual: self.weight.len(),
            });
        }
        Ok(())
    }

    fn chunk_len(&self) -> usize {
        let threads = rayon::current_num_threads();
        let len = self.message.len();
        if threads == 1 || len < 2 * MIN_TASK {
            len
        } else {
            len.div_ceil(threads).next_multiple_of(2).max(2 * MIN_TASK)
        }
    }
}

fn accumulate_coefficients<F: OpeningField>(
    message: &[F],
    weight: &[F],
) -> [ProductAccumulator<F>; 2] {
    let mut sums = [ProductAccumulator::<F>::default(); 2];
    for (f, w) in message
        .as_chunks::<2>()
        .0
        .iter()
        .zip(weight.as_chunks::<2>().0)
    {
        accumulate_scalar_pair::<F>(&mut sums, *f, *w);
    }
    sums
}

/// Folds `message` and `weight` in place into their first halves, as
/// [`OpeningField::fold_adjacent`] does, and returns the next round's
/// [`accumulate_coefficients`] over the folded halves. Both lengths are
/// equal multiples of four.
fn fold_and_accumulate<F: OpeningField>(
    message: &mut [F],
    weight: &mut [F],
    challenge: F,
) -> [ProductAccumulator<F>; 2] {
    let fold = |[a, b, c, d]: [F; 4]| [a + challenge * (a + b), c + challenge * (c + d)];
    let mut sums = [ProductAccumulator::<F>::default(); 2];
    for i in 0..message.len() / 4 {
        // Outputs `2i, 2i + 1` overwrite only inputs at or before `4i + 3`.
        let [f0, f1] = fold(std::array::from_fn(|j| message[4 * i + j]));
        let [w0, w1] = fold(std::array::from_fn(|j| weight[4 * i + j]));
        message[2 * i..2 * i + 2].copy_from_slice(&[f0, f1]);
        weight[2 * i..2 * i + 2].copy_from_slice(&[w0, w1]);
        accumulate_scalar_pair::<F>(&mut sums, [f0, f1], [w0, w1]);
    }
    sums
}

#[inline]
pub(crate) fn accumulate_scalar_pair<F: OpeningField>(
    sums: &mut [ProductAccumulator<F>; 2],
    [f0, f1]: [F; 2],
    [w0, w1]: [F; 2],
) {
    sums[0].fmadd(f0, w0);
    sums[1].fmadd(f0 + f1, w0 + w1);
}

pub(crate) fn merge_coefficients<F: OpeningField>(
    mut a: [ProductAccumulator<F>; 2],
    b: [ProductAccumulator<F>; 2],
) -> [ProductAccumulator<F>; 2] {
    for (a, b) in a.iter_mut().zip(b) {
        a.merge(b);
    }
    a
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert valid round shapes")]
mod tests {
    use super::{AffineResponse, RoundState};
    use crate::induce::inner_product;
    use crate::open::test_support::{on_threads, packed};
    use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
    use jolt_field::{One, Zero, F128};

    fn word(raw: u64) -> F128 {
        packed([raw, 0])
    }

    /// Buffers whose entry `i` is `message_at(i)` and `weight_at(i)`.
    fn distinct_state(len: usize) -> RoundState {
        RoundState::new(
            (0..len).map(message_at).collect(),
            (0..len).map(weight_at).collect(),
        )
        .unwrap()
    }
    fn message_at(i: usize) -> F128 {
        let word = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        packed([word, word.rotate_left(17)])
    }
    fn weight_at(i: usize) -> F128 {
        let word = (i as u64 + 7).wrapping_mul(0xd1b5_4a32_d192_ed03);
        packed([word, word.rotate_right(23)])
    }

    // keep: (c) coefficients and folding satisfy the sumcheck round identity
    #[test]
    fn round_coefficients_and_folds_obey_sumcheck_identity() {
        for threads in [1, 12] {
            on_threads(threads, || {
                for release in [false, true] {
                    let f: Vec<_> = (1..=65536).map(word).collect();
                    let w: Vec<_> = (1..=65536).map(|i| word(i * 31)).collect();
                    let mut state = RoundState::new(f, w).unwrap();
                    let old_capacity = state.message.capacity();
                    while state.message.len() > 1 {
                        let sigma = inner_product(&state.message, &state.weight).unwrap();
                        let [u0, u2] = state.coefficients().unwrap();
                        let a = packed([7, 8]);
                        state.fold(a, release).unwrap();
                        assert_eq!(
                            inner_product(&state.message, &state.weight).unwrap(),
                            u0 + (sigma + u2) * a + u2 * a * a
                        );
                    }
                    if release {
                        assert_eq!(state.message.capacity(), 1);
                    } else {
                        assert_eq!(state.message.capacity(), old_capacity);
                    }
                }
            });
        }
    }

    // keep: (c) parallel compaction preserves Boolean selection and capacity
    #[test]
    fn parallel_compaction_preserves_boolean_fold_endpoints_and_capacity() {
        on_threads(12, || {
            let len = 1 << 19;
            for (endpoint, challenge) in [F128::zero(), F128::one()].into_iter().enumerate() {
                let mut state = distinct_state(len);
                let capacities = [state.message.capacity(), state.weight.capacity()];
                state.fold(challenge, false).unwrap();
                assert_eq!(state.message.len(), len / 2);
                assert_eq!(state.weight.len(), len / 2);
                assert_eq!(
                    [state.message.capacity(), state.weight.capacity()],
                    capacities
                );
                for (i, (message, weight)) in state.message.iter().zip(&state.weight).enumerate() {
                    let input = 2 * i + endpoint;
                    assert_eq!(
                        *message,
                        message_at(input),
                        "message endpoint={endpoint} i={i}"
                    );
                    assert_eq!(
                        *weight,
                        weight_at(input),
                        "weight endpoint={endpoint} i={i}"
                    );
                }
            }
        });
    }

    // keep: (c) multiround folds select the queried Boolean vertices
    #[test]
    fn level_rounds_select_boolean_vertices_and_return_contiguous_allocations() {
        for threads in [1, 12] {
            on_threads(threads, || {
                let len = 1 << 18;
                for count in [4, 13] {
                    for release in [false, true] {
                        let mut state = distinct_state(len);
                        let capacities = [state.message.capacity(), state.weight.capacity()];
                        let pointers = [state.message.as_ptr(), state.weight.as_ptr()];
                        let vertex = 0x1a35usize & ((1 << count) - 1);
                        let mut round = 0;
                        let old = state
                            .run_level(count, release, &mut |_| {
                                let bit = (vertex >> round) & 1;
                                round += 1;
                                Ok(if bit == 0 { F128::zero() } else { F128::one() })
                            })
                            .unwrap();
                        assert_eq!(round, count);
                        assert_eq!(state.message.len(), len >> count);
                        assert_eq!(state.weight.len(), len >> count);
                        for (i, (message, weight)) in
                            state.message.iter().zip(&state.weight).enumerate()
                        {
                            let input = (i << count) | vertex;
                            assert_eq!(*message, message_at(input));
                            assert_eq!(*weight, weight_at(input));
                        }
                        if let Some((message, weight)) = old {
                            assert!(release);
                            assert_eq!([message.capacity(), weight.capacity()], capacities);
                            assert_eq!([message.as_ptr(), weight.as_ptr()], pointers);
                            assert_eq!(state.message.capacity(), len >> count);
                            assert_eq!(state.weight.capacity(), len >> count);
                        } else {
                            assert!(!release);
                            assert_eq!(
                                [state.message.capacity(), state.weight.capacity()],
                                capacities
                            );
                            assert_eq!([state.message.as_ptr(), state.weight.as_ptr()], pointers);
                        }
                    }
                }
            });
        }
    }

    // keep: (e) round kernels reject malformed buffers
    #[test]
    fn malformed_round_buffers_return_shapes() {
        assert!(matches!(
            RoundState::<F128>::new(Vec::new(), Vec::new()),
            Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                ..
            })
        ));
        assert!(matches!(
            RoundState::new(vec![F128::one(); 2], Vec::new()),
            Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                ..
            })
        ));
        let state = RoundState::new(vec![F128::one()], vec![F128::one()]).unwrap();
        assert!(matches!(
            state.coefficients(),
            Err(WhirError::Shape {
                part: WhirPart::Rounds,
                ..
            })
        ));
    }

    // keep: (e) the incremental fold cursors reject invalid geometry and excess rounds
    #[test]
    fn level_cursors_reject_unadmitted_rounds() {
        let candidates = (0..usize::BITS as usize).chain([usize::MAX - 1, usize::MAX]);
        for log_len in 1..=6 {
            let table = vec![F128::one(); 1 << log_len];
            for count in candidates.clone() {
                let mut state = RoundState::new(table.clone(), table.clone()).unwrap();
                let scalar = state.start_scalar_level(count, false, None);
                assert_eq!(scalar.is_ok(), (1..=log_len).contains(&count));
                if let Ok((mut level, _)) = scalar {
                    for round in 1..=count {
                        let next = level.bind_round(&mut state, F128::one()).unwrap();
                        assert_eq!(next.is_some(), round < count);
                    }
                    assert!(level.bind_round(&mut state, F128::one()).is_err());
                }
                for c in candidates.clone() {
                    let mut state = RoundState::new(table.clone(), table.clone()).unwrap();
                    let affine = state.start_affine_level(c, count, false);
                    assert_eq!(
                        affine.is_ok(),
                        count > 0 && c.checked_add(count) == Some(log_len)
                    );
                    if let Ok((mut level, _)) = affine {
                        let challenge = AffineResponse {
                            a: F128::one(),
                            b: F128::one(),
                        };
                        for round in 1..=count {
                            let next = level.bind_round(&mut state, challenge).unwrap();
                            assert_eq!(next.is_some(), round < count);
                        }
                        assert!(level.bind_round(&mut state, challenge).is_err());
                    }
                }
            }
        }
    }

    // keep: (c) small-field multilevel bridge and closing identities
    #[test]
    fn gf256_honest_multilevel_bridge_sampled_all_and_closing() {
        use crate::induce::{equality_table, ClaimWeights, InductionPlan};
        use crate::merkle::MerkleTree;
        use crate::ntt::Encoder;
        use binary_jolt_verifier::hash_suite::HashSuite;
        use binary_jolt_verifier::whir::bridge::BridgeWeight;
        use binary_jolt_verifier::whir::challenge::ClaimCoefficients;
        use binary_jolt_verifier::whir::code::{encode_by_definition, DomainTable};
        use binary_jolt_verifier::whir::field::OpeningField;
        use binary_jolt_verifier::whir::merkle::{digest_lanes, sibling_indices};
        use binary_jolt_verifier::whir::params::{Level, LevelKind, Queries};
        use jolt_field::F8;

        let phi = |value: F8, alpha: F8| {
            (0..8).rev().fold(F8::zero(), |sum, bit| {
                sum * alpha + F8::from_raw((value.to_raw() >> bit) & 1)
            })
        };
        let point = [0x83, 0x17, 0xe5, 0x39, 0xa1, 0x6d].map(F8::from_raw);
        let q = [0x19, 0x82, 0x37, 0xf1, 0x64, 0xb7].map(F8::from_raw);
        let alpha = F8::from_raw(0x29);
        let lambda = F8::from_raw(0x9b);
        let message: Vec<_> = (0..64u8)
            .map(|i| F8::from_raw(i.wrapping_mul(17) ^ 0x9d))
            .collect();
        let eq = equality_table(&point, F8::one()).unwrap();
        let weight: Vec<_> = eq.iter().map(|e| phi(*e, alpha)).collect();
        let mut slices = [F8::zero(); 8];
        for (value, equality) in message.iter().zip(&eq) {
            for (bit, slice) in slices.iter_mut().enumerate() {
                if value.to_raw() >> bit & 1 != 0 {
                    *slice += *equality;
                }
            }
        }
        let mut transposed = [F8::zero(); 8];
        for (h, coefficient) in transposed.iter_mut().enumerate() {
            for (bit, slice) in slices.iter().enumerate() {
                if slice.to_raw() >> h & 1 != 0 {
                    *coefficient += F8::from_raw(1 << bit);
                }
            }
        }
        let mut sigma = transposed
            .iter()
            .rev()
            .fold(F8::zero(), |sum, coefficient| sum * alpha + *coefficient);
        assert_eq!(sigma, inner_product(&message, &weight).unwrap());
        assert_ne!(phi(F8::from_raw(3), alpha), F8::from_raw(3) * alpha);
        for bit in 0..8 {
            assert_eq!(F8::from_raw(1 << bit).to_raw().count_ones(), 1);
        }
        let domain = DomainTable::<F8>::new(4, 5).unwrap();
        let mut state = RoundState::new(message, weight).unwrap();
        let mut bridge = BridgeWeight::<F8>::new();
        let mut batch = Vec::new();
        let mut variable = 0;
        for (level_index, (c, d, queries, kind)) in [
            (4, 5, Queries::Count(5), LevelKind::Exact),
            (2, 3, Queries::All, LevelKind::Exact),
        ]
        .into_iter()
        .enumerate()
        {
            let k = 2;
            let lanes = 1 << k;
            let level = Level {
                kind,
                k,
                c,
                d,
                queries,
                leaf_bytes: lanes,
                grind_bits: None,
                fold_grind_bits: vec![None; k],
                next_batch_grind_bits: None,
            };
            let code = Encoder::new(&domain, c, d, lanes)
                .unwrap()
                .encode_extension(&state.message)
                .unwrap();
            assert_eq!(
                code,
                encode_by_definition(&state.message, c, d, lanes).unwrap()
            );
            let tree = MerkleTree::build_canonical(HashSuite::Sha3_256, &code, lanes).unwrap();
            let first_variable = variable;
            for _ in 0..k {
                let [u0, u2] = state.coefficients().unwrap();
                let challenge = q[variable];
                sigma = u0 + (sigma + u2) * challenge + u2 * challenge * challenge;
                state.fold(challenge, false).unwrap();
                bridge.absorb(point[variable], challenge);
                variable += 1;
                assert_eq!(sigma, inner_product(&state.message, &state.weight).unwrap());
            }
            let positions = match queries {
                Queries::Count(count) => {
                    let mut positions: Vec<_> = [1usize, 7, 1, 19, 31]
                        .into_iter()
                        .take(count as usize)
                        .collect();
                    positions.sort_unstable();
                    positions.dedup();
                    positions
                }
                Queries::All => (0..1 << d).collect(),
            };
            let leaves: Vec<_> = positions
                .iter()
                .map(|x| {
                    code[x * lanes..(x + 1) * lanes]
                        .iter()
                        .map(|v| v.to_raw())
                        .collect::<Vec<_>>()
                })
                .collect();
            let digests = tree.multiproof(&positions, level_index).unwrap();
            let sha3 = |bytes: &[u8]| HashSuite::Sha3_256.digest(bytes);
            let mut layers = vec![code
                .chunks(lanes)
                .map(|leaf| sha3(&leaf.iter().map(|v| v.to_raw()).collect::<Vec<_>>()))
                .collect::<Vec<_>>()];
            while layers.last().unwrap().len() > 1 {
                let parents = layers
                    .last()
                    .unwrap()
                    .chunks(2)
                    .map(|pair| sha3(&pair.concat()));
                layers.push(parents.collect());
            }
            assert_eq!(tree.root(), &layers[d][0]);
            let expected: Vec<_> = sibling_indices(d, &positions, level_index)
                .unwrap()
                .into_iter()
                .map(|(height, index)| digest_lanes(&layers[height][index]))
                .collect();
            assert_eq!(digests, expected);
            if matches!(queries, Queries::All) {
                assert_eq!(digests, [] as [[u64; 4]; 0]);
            }
            let collapsed = Encoder::new(&domain, c, d, 1)
                .unwrap()
                .encode_extension(&state.message)
                .unwrap();
            let mut coefficients = ClaimCoefficients::new(lambda);
            for (&position, leaf) in positions.iter().zip(leaves) {
                let mut values: Vec<_> = leaf.into_iter().map(F8::from_raw).collect();
                for &challenge in &q[first_variable..variable] {
                    F8::fold_adjacent(&mut values, challenge);
                    values.truncate(values.len() / 2);
                }
                assert_eq!(values, [collapsed[position]]);
                if level_index == 0 {
                    let coefficient = coefficients.next_query();
                    sigma += coefficient * values[0];
                    batch.push((coefficient, position));
                }
            }
            if level_index == 0 {
                InductionPlan::new(
                    &domain,
                    ClaimWeights {
                        samples: Vec::new(),
                        lambda,
                        previous: &level,
                        positions: &positions,
                    },
                )
                .and_then(|plan| plan.add_to(&mut state.weight, &mut |_| {}))
                .unwrap();
                assert_eq!(sigma, inner_product(&state.message, &state.weight).unwrap());
            }
        }
        let final_message = state.message.clone();
        while variable < q.len() {
            let [u0, u2] = state.coefficients().unwrap();
            let challenge = q[variable];
            sigma = u0 + (sigma + u2) * challenge + u2 * challenge * challenge;
            state.fold(challenge, false).unwrap();
            bridge.absorb(point[variable], challenge);
            variable += 1;
        }
        // `W~_x(q) = Σ_w eq(q, w)·X_w(x)` with `X_w(x) = Π_{l∈w} Ŵ_l(x)`.
        let weight_by_definition = |x: u32, q: &[F8]| {
            (0..1usize << q.len())
                .map(|w| {
                    q.iter().enumerate().fold(F8::one(), |term, (l, q_l)| {
                        term * if (w >> l) & 1 == 1 {
                            *q_l * domain.w_hat(l, x)
                        } else {
                            F8::one() + *q_l
                        }
                    })
                })
                .sum::<F8>()
        };
        let final_eq = equality_table(&q[4..], F8::one()).unwrap();
        let final_value = inner_product(&final_message, &final_eq).unwrap();
        let final_weight = bridge.finish(alpha)
            + batch
                .into_iter()
                .map(|(coefficient, position)| {
                    coefficient * weight_by_definition(position as u32, &q[2..])
                })
                .sum::<F8>();
        assert_eq!(state.message, [final_value]);
        assert_eq!(state.weight, [final_weight]);
        assert_eq!(sigma, final_value * final_weight);
    }

    // keep: (c) exact root counts for codeword lines and quadratic discrepancies
    #[test]
    fn gf256_exact_code_line_and_quadratic_discrepancy_root_counts() {
        use crate::ntt::Encoder;
        use binary_jolt_verifier::whir::code::DomainTable;
        use jolt_field::{Field, F8};

        let domain = DomainTable::<F8>::new(1, 2).unwrap();
        let encoder = Encoder::new(&domain, 1, 2, 2).unwrap();
        let a = encoder
            .encode_extension(&[1, 3, 5, 7].map(F8::from_raw))
            .unwrap();
        let b = encoder
            .encode_extension(&[11, 13, 17, 19].map(F8::from_raw))
            .unwrap();
        let in_code = |word: &[F8]| {
            (0..2).all(|lane| {
                let constant = word[lane];
                let slope = constant + word[2 + lane];
                (0..4).all(|x| word[2 * x + lane] == constant + F8::from_raw(x as u8) * slope)
            })
        };
        for error_column in [0usize, 1, 3] {
            for scale in [1, 2, 0x53, 0xff].map(F8::from_raw) {
                let mut u0 = a.clone();
                let mut u1 = b.clone();
                u0[2 * error_column] += F8::one();
                u1[2 * error_column] += scale;
                assert!(!in_code(&u0));
                let roots: Vec<_> = (0..=u8::MAX)
                    .map(F8::from_raw)
                    .filter(|z| {
                        in_code(
                            &u0.iter()
                                .zip(&u1)
                                .map(|(x, y)| *x + *z * *y)
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect();
                assert_eq!(roots, [scale.inverse().unwrap()]);
            }
        }
        let roots = (0..=u8::MAX)
            .map(F8::from_raw)
            .filter(|z| {
                in_code(
                    &a.iter()
                        .zip(&b)
                        .map(|(x, y)| *x + *z * *y)
                        .collect::<Vec<_>>(),
                )
            })
            .count();
        assert_eq!(roots, 256);
        for (a, b) in [(2, 7), (0x83, 0x17), (0, 0xff)] {
            let [a, b] = [a, b].map(F8::from_raw);
            let discrepancy = |z: F8| (z + a) * (z + b);
            assert_ne!(discrepancy(F8::zero()) + discrepancy(F8::one()), F8::zero());
            assert_eq!(
                (0..=u8::MAX)
                    .map(F8::from_raw)
                    .filter(|z| discrepancy(*z) == F8::zero())
                    .count(),
                2
            );
        }
    }
}
