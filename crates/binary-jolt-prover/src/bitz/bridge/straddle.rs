//! Stream each occupied tile into one pair of word-bit factors per source.
use super::cycles::{CycleRegistration, NativeCycles};
use super::error;
use super::members::BridgeMember;
use super::native::NativeColumns;
use super::sources::projection::cycle::{tile_equalities, tile_weights};
use super::sources::{GatherTables, Pointers};
use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::family::FamilyWitness;
use crate::optimized::routers::attached::{CycleCompletion, RegisterCycleTerms};
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::stages::hosted::HostedProver;
use crate::stages::link::ports::{straddle::StraddleRead, PortRecord};
use crate::state::{
    BinaryProofState, HostMembers, MemberGroup, TakeHostedOutcomes, TakeStraddleFields,
};
use binary_jolt_kernels::router::cycle::SparseCycleColumn;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::bridge::straddle::{Bound, Registration, Straddles, ValuePoint};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, WORD_BITS};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::memory::read::ports::{RamMemoryRead, RamMemoryWord};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::F128;
use jolt_kernels::KernelContext;
use jolt_prover::ProverError;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

type ResultOf<T> = Result<T, BinaryJoltProverError>;
type TileSums = [Vec<Vec<F128>>; 3];

/// One pass over the live prefix. All three sources share the tile's record
/// equality. Retain their bit sums for the slot rounds, before drawing lambdas.
fn fold_tiles(
    point: &ValuePoint,
    reads: &[StraddleRead],
    records: &[PortRecord],
    resident: bool,
) -> ResultOf<(Vec<F128>, TileSums)> {
    let mut values = vec![F128::default(); 3 + point.slot];
    let mut sums = [Vec::new(), Vec::new(), Vec::new()];
    let delta = (point.slot == 1)
        .then(|| equality_table(&point.theta))
        .transpose()
        .map_err(|_| shape())?;
    let mut next = 0;
    for (tile, tensor) in point.terms[0].table_tensors().iter().enumerate() {
        if tensor.start() != next {
            return Err(shape());
        }
        let (len, weight) = tile_weights(tensor.point()).map_err(error)?;
        let fold = |range: Range<usize>| {
            let mut bits = std::array::from_fn::<_, 3, _>(|_| vec![F128::default(); 64]);
            let mut increment = F128::default();
            for rank in range {
                let weight = weight(rank);
                let read = reads.get(next + rank).ok_or_else(shape)?;
                let words = [read.source, read.old[0], read.old[1]];
                for (column, mut word) in bits.iter_mut().zip(words) {
                    while word != 0 {
                        column[word.trailing_zeros() as usize] += weight;
                        word &= word - 1;
                    }
                }
                if let Some(delta) = &delta {
                    let record = records.get(next + rank).ok_or_else(shape)?;
                    let [(_, lanes)] = record.words.as_slice() else {
                        return Err(shape());
                    };
                    let mut lifted = F128::default();
                    for (lane, &word) in lanes.iter().enumerate() {
                        let mut word = word;
                        while word != 0 {
                            lifted += delta[lane * 64 + word.trailing_zeros() as usize];
                            word &= word - 1;
                        }
                    }
                    increment += tensor.coefficient * weight * lifted;
                }
            }
            Ok::<_, BinaryJoltProverError>((bits, increment))
        };
        const CHUNK: usize = 4096;
        let (bits, increment) = if resident && len > CHUNK {
            (0..len.div_ceil(CHUNK))
                .into_par_iter()
                .map(|i| fold(i * CHUNK..len.min((i + 1) * CHUNK)))
                .try_reduce_with(|(mut left, a), (right, b)| {
                    for (dst, src) in left.iter_mut().zip(right) {
                        for (sum, term) in dst.iter_mut().zip(src) {
                            *sum += term;
                        }
                    }
                    Ok((left, a + b))
                })
                .ok_or_else(shape)??
        } else {
            fold(0..len)?
        };
        if delta.is_some() {
            values[3] += increment;
        }
        next += len;
        for (k, column) in bits.into_iter().enumerate() {
            let map = &point.terms[k].table_tensors()[tile];
            values[k] += map.coefficient
                * map
                    .table()
                    .iter()
                    .zip(&column)
                    .map(|(&a, &b)| a * b)
                    .sum::<F128>();
            sums[k].push(column);
        }
    }
    if next != reads.len() || next != records.len() {
        return Err(shape());
    }
    Ok((values, sums))
}

fn tables(omega: &Omega, sums: Vec<Vec<F128>>) -> ResultOf<GatherTables> {
    if omega.term_count() != sums.len() {
        return Err(shape());
    }
    Ok(omega
        .table_tensors()
        .iter()
        .zip(sums)
        .map(|(tensor, bits)| {
            [
                tensor
                    .table()
                    .iter()
                    .map(|&w| w * tensor.coefficient)
                    .collect(),
                bits,
            ]
        })
        .collect())
}

/// The trace and both RAM lanes have one word tensor per public tile.
/// Fold each bit row once and stream ranks directly into the caller's output.
fn project<const N: usize>(
    maps: [&Omega; N],
    m: usize,
    r_bit: &[F128],
    live: usize,
    mut write: impl FnMut(usize, [F128; N]) -> ResultOf<()>,
) -> ResultOf<()> {
    let first = maps.first().ok_or_else(shape)?;
    if r_bit.len() != WORD_BITS
        || maps
            .iter()
            .any(|map| map.term_count() != first.term_count())
    {
        return Err(shape());
    }
    let bits = equality_table(r_bit).map_err(|_| shape())?;
    let mut rank = 0;
    for (i, tensor) in first.table_tensors().iter().enumerate() {
        let terms = maps.map(|map| &map.table_tensors()[i]);
        if terms.iter().any(|t| {
            t.start() != rank
                || t.point() != tensor.point()
                || t.low_log() != 0
                || t.table().len() != bits.len()
                || !t.fits(m)
        }) {
            return Err(shape());
        }
        let scales = terms.map(|t| {
            t.coefficient
                * t.table()
                    .iter()
                    .zip(&bits)
                    .map(|(&a, &b)| a * b)
                    .sum::<F128>()
        });
        for weight in tile_equalities(tensor.point()).map_err(error)? {
            if rank >= live {
                return Err(shape());
            }
            write(rank, scales.map(|scale| scale * weight))?;
            rank += 1;
        }
    }
    if rank != live {
        return Err(shape());
    }
    Ok(())
}

fn project_memory(
    registration: &Registration,
    reads: &[StraddleRead],
    r_bit: &[F128],
    alpha: F128,
    words: &mut [RamMemoryWord<F128>],
) -> ResultOf<()> {
    let (pairs, tail) = words.as_chunks_mut::<2>();
    let mut lanes = registration.ram.port_weights();
    let (Some((provider, 0, low)), Some((other, 1, high)), None) =
        (lanes.next(), lanes.next(), lanes.next())
    else {
        return Err(shape());
    };
    if provider != other
        || provider != registration.geometry.provider
        || pairs.len() != reads.len()
        || !tail.is_empty()
    {
        return Err(shape());
    }
    let family = provider.family();
    project(
        [low, high],
        registration.geometry.records,
        r_bit,
        reads.len(),
        |rank, [low, high]| {
            let ordinal = reads[rank].ordinal;
            *pairs.get_mut(ordinal).ok_or_else(shape)? = [
                ((family, ordinal, 0, 0), alpha * low),
                ((family, ordinal, 0, 1), alpha * high),
            ];
            Ok(())
        },
    )
}

#[derive(Default)]
pub(crate) struct Run {
    pub registrations: Straddles,
    pub alpha: F128,
    target: Option<F128>,
    pub bound: Bound,
    pub ram_residual: F128,
}

impl Run {
    pub fn queue<S: BitsCommitmentScheme, T: PreparedTranscript, B: ?Sized, D: DigitWord>(
        checked: &CheckedInputs<'_, S>,
        resident: bool,
        family: Option<&FamilyWitness>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        transcript: &mut T,
        vectors: &mut VectorProver,
        wire: &mut Output,
    ) -> ResultOf<Self> {
        let mut run = Self::default();
        let mut members: Vec<Box<dyn HostedProver>> = Vec::new();
        for geometry in checked
            .port_families()
            .families()
            .iter()
            .filter(|g| g.family.lowering.straddle_family().is_some())
        {
            let point = ValuePoint::draw(
                geometry,
                checked.records().map_err(BinaryJoltVerifierError::from)?,
                transcript,
                &mut vectors
                    .writing(|nonce| wire.append("straddle.value", "nonce", &nonce.to_le_bytes())),
            )?;
            let family = family.ok_or_else(shape)?;
            let (values, [trace, low, high]) = fold_tiles(
                &point,
                &family.straddle_reads[point.slot],
                &family.straddles[point.slot],
                resident,
            )?;
            wire.fields("straddle.value", &values);
            let registration = point.register(
                geometry,
                &values,
                transcript,
                &mut vectors
                    .writing(|nonce| wire.append("straddle.gather", "nonce", &nonce.to_le_bytes())),
            )?;
            let trace = tables(&registration.trace.omega, trace)?;
            members.push(Box::new(
                BridgeMember::gather(trace, registration.trace.value).map_err(error)?,
            ));
            let mut ram = Vec::new();
            {
                let mut lanes = registration.ram.port_weights();
                for (lane, sums) in [low, high].into_iter().enumerate() {
                    let (_, _, omega) = lanes
                        .next()
                        .filter(|(_, offset, _)| *offset == lane)
                        .ok_or_else(shape)?;
                    ram.extend(tables(omega, sums)?);
                }
            }
            let share = 0..ram.len();
            members.push(Box::new(
                BridgeMember::gather(ram, registration.ram.value)
                    .map_err(error)?
                    .with_shares(vec![share]),
            ));
            run.registrations.0.push(registration);
        }
        kernels.apply_state(HostMembers {
            group: MemberGroup::StraddlePrefix,
            members,
        });
        Ok(run)
    }

    pub fn cycles<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        family: Option<&FamilyWitness>,
        log_t: usize,
        slot_point: &[F128],
    ) -> ResultOf<Option<CycleRegistration>> {
        if self.registrations.0.is_empty() {
            return Ok(None);
        }
        let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::StraddlePrefix));
        let family = family.ok_or_else(shape)?;
        let witness = family.straddle_witness.as_deref().ok_or_else(shape)?;
        let r_bit = slot_point.get(..6).ok_or_else(shape)?;
        let first = outcomes.first().ok_or_else(shape)?;
        self.alpha = first.coefficient;
        if outcomes.len() != 2 * self.registrations.0.len()
            || outcomes
                .iter()
                .any(|o| o.point != r_bit || o.coefficient != self.alpha)
        {
            return Err(shape());
        }
        self.target = Some(*first.exit_fields.first().ok_or_else(shape)?);
        let sources = self
            .registrations
            .0
            .iter()
            .map(|r| r.trace.source)
            .collect::<Vec<_>>();
        let plan = self.registrations.plan();
        let native = NativeColumns::new(witness, log_t, &sources, plan.reads())?;
        let mut weights = Vec::new();
        let mut pushed = Vec::new();
        let mut residual = F128::default();
        for (registration, [source, ram]) in
            self.registrations.0.iter().zip(outcomes.as_chunks::<2>().0)
        {
            residual += source.residual();
            self.ram_residual += ram.residual();
            let records = &family.straddles[registration.slot];
            let reads = &family.straddle_reads[registration.slot];
            let pointers = Pointers::sparse(
                records.iter().map(|record| record.cycle).collect(),
                1 << log_t,
            )
            .map_err(error)?;
            if records.len() != reads.len() {
                return Err(shape());
            }
            let mut trace = Vec::with_capacity(records.len());
            let mut entries = vec![(0, F128::default()); records.len()];
            project(
                [&registration.trace.omega],
                registration.geometry.records,
                r_bit,
                reads.len(),
                |rank, [weight]| {
                    trace.push(weight);
                    *entries.get_mut(reads[rank].ordinal).ok_or_else(shape)? =
                        (records[rank].cycle, self.alpha * weight);
                    Ok(())
                },
            )?;
            weights.push(
                SparseCycleColumn::new(log_t, entries)
                    .map_err(SumcheckError::backend)
                    .map_err(ProverError::from)?,
            );
            pushed.push(pointers.read(trace).map_err(error)?);
        }
        let completion = Arc::new(CycleCompletion::default());
        let terms = RegisterCycleTerms {
            columns: native.sources,
            weights,
            reads: native.reads,
            completion: Arc::clone(&completion),
            r_bit: r_bit.to_vec(),
            projection: None,
            extra_weights: None,
        };
        Ok(Some(CycleRegistration::new(
            terms,
            NativeCycles::new(completion, log_t, residual, pushed, None, Vec::new()),
        )))
    }

    pub fn append_memory(
        &self,
        family: Option<&FamilyWitness>,
        slot_point: &[F128],
        memory: &mut Option<RamMemoryRead<F128>>,
        include_words: bool,
    ) -> ResultOf<()> {
        if self.registrations.0.is_empty() {
            return Ok(());
        }
        let target = self.target.ok_or_else(shape)?;
        let family = family.ok_or_else(shape)?;
        let r_bit = slot_point.get(..WORD_BITS).ok_or_else(shape)?;
        let memory = memory.get_or_insert_with(|| RamMemoryRead {
            target,
            ..Default::default()
        });
        if !include_words {
            return Ok(());
        }
        let words = &mut memory.words;
        let start = words.len();
        let count = family
            .straddle_reads
            .iter()
            .map(|reads| 2 * reads.len())
            .sum::<usize>();
        words.resize(start + count, RamMemoryWord::default());
        let mut remaining = &mut words[start..];
        for registration in &self.registrations.0 {
            let reads = &family.straddle_reads[registration.slot];
            let (destination, rest) = remaining
                .split_at_mut_checked(2 * reads.len())
                .ok_or_else(shape)?;
            remaining = rest;
            project_memory(registration, reads, r_bit, self.alpha, destination)?;
        }
        if !remaining.is_empty() {
            return Err(shape());
        }
        Ok(())
    }

    pub fn finish<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        transcript: &mut impl PreparedTranscript,
    ) -> ResultOf<()> {
        if !self.registrations.0.is_empty() {
            let count = self.registrations.0.len();
            let fields = kernels
                .apply_state(TakeStraddleFields(count))
                .ok_or_else(shape)?;
            self.bound = self.registrations.bind(&fields, transcript)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bitz::bridge::sources::{prefix_weights, projection::cycle::TILE_SCRATCH};
    use crate::stages::link::ports::straddle_record;
    use binary_jolt_arith::straddle::Family;
    use binary_jolt_verifier::bitz::bridge::claims::{SourceGather, SourceId};
    use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortGeometry, PortProvider};
    use binary_jolt_verifier::bitz::bridge::weights::OmegaTensor;
    use binary_jolt_verifier::points::eq_index;
    use std::error::Error;

    fn element(i: usize) -> F128 {
        F128::from_raw(19 + i as u128 * 0x1234_5679)
    }

    fn check_tiles(slot: usize, m: usize, logs: &[usize]) -> Result<(), Box<dyn Error>> {
        let kind = Family::ALL[slot];
        let records: Vec<_> = (0..m).map(element).collect();
        let theta: Vec<_> = (0..6 + slot).map(|i| element(40 + i)).collect();
        let delta = equality_table(&theta)?;
        let live = logs.iter().map(|log| 1usize << log).sum::<usize>();
        let mut maps = [Vec::new(), Vec::new(), Vec::new()];
        let mut reads = Vec::new();
        let mut rows = Vec::new();
        let mut expected = vec![F128::default(); 3 + slot];
        for (class, &log) in logs.iter().enumerate() {
            let start = reads.len();
            let high = eq_index(&records[log..], start >> log)?;
            for (i, map) in maps.iter_mut().enumerate() {
                let bits = std::array::from_fn(|b| element(100 + 20 * class + 6 * i + b));
                map.push(
                    OmegaTensor::word_window(start, records[..log].to_vec(), &bits)?.scaled(high),
                );
            }
            for rank in start..start + (1 << log) {
                let ordinal = live - rank - 1;
                let old = [1 << (rank % 64), 1 << ((rank + 23) % 64)];
                let source = 1 << ((rank + 43) % 64);
                let row = straddle_record(kind, class, ordinal, 0, old, source);
                let weight = eq_index(&records, rank)?;
                for (i, word) in [source, old[0], old[1]].into_iter().enumerate() {
                    expected[i] += weight * maps[i][class].table()[word.trailing_zeros() as usize];
                }
                for (_, lanes) in &row.words {
                    for (lane, &word) in lanes.iter().enumerate() {
                        for bit in 0..64 {
                            if word >> bit & 1 != 0 {
                                expected[3] += weight * delta[64 * lane + bit];
                            }
                        }
                    }
                }
                reads.push(StraddleRead {
                    ordinal,
                    old,
                    source,
                });
                rows.push(row);
            }
        }
        let [trace, low, high] = maps;
        let point = ValuePoint {
            slot,
            records,
            theta,
            terms: [
                Omega::tensors(trace)?,
                Omega::tensors(low)?,
                Omega::tensors(high)?,
            ],
        };
        let largest = logs[0];
        let scratch = (1 << (largest / 2)) + (1 << largest.div_ceil(2));
        TILE_SCRATCH.set(0);
        let reference = fold_tiles(&point, &reads, &rows, false)?;
        assert_eq!(reference.0, expected);
        assert_eq!(fold_tiles(&point, &reads, &rows, true)?, reference);
        assert_eq!(TILE_SCRATCH.get(), scratch);

        let provider = [PortProvider::StraddleLoad, PortProvider::StraddleStore][slot];
        let mut ram = OffsetGather::new(SourceId::RamPre);
        let [trace, low, high] = point.terms;
        ram.add_port_weight(provider, 0, element(82), &low)?;
        ram.add_port_weight(provider, 1, element(83), &high)?;
        let registration = Registration {
            slot,
            trace: SourceGather {
                source: [SourceId::RdOut, SourceId::RdPreValue][slot],
                value: expected[0],
                omega: trace,
            },
            ram,
            committed: Vec::new(),
            geometry: PortGeometry {
                provider,
                ports: 1,
                words: 2,
                lane_bits: 1,
                records: m,
            },
        };
        let alpha = element(84);
        let r_bit = [element(85); WORD_BITS];
        let mut words = vec![RamMemoryWord::default(); 2 * live];
        TILE_SCRATCH.set(0);
        project_memory(&registration, &reads, &r_bit, alpha, &mut words)?;
        assert_eq!(TILE_SCRATCH.get(), scratch);
        for (_, lane, omega) in registration.ram.port_weights() {
            let reference = prefix_weights(omega, m, &r_bit, live)?;
            for (read, weight) in reads.iter().zip(reference) {
                let id = (provider.family(), read.ordinal, 0, lane);
                assert_eq!(words[2 * read.ordinal + lane], (id, alpha * weight));
            }
        }
        Ok(())
    }

    // keep: (b) tile scratch scales with the largest live window, even at sparse capacity.
    #[test]
    fn straddle_stream_matches_dense_weights_with_bounded_scratch() -> Result<(), Box<dyn Error>> {
        for slot in 0..2 {
            check_tiles(slot, 11, &[11])?;
            check_tiles(slot, 14, &[13, 5])?;
            check_tiles(slot, 24, &[5])?;
            check_tiles(slot, 10, &[8, 7, 5, 0])?;
        }
        Ok(())
    }
}
