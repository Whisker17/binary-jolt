//! Bounded canonical encoding of the publicly selected committed opening.

use super::{
    error::{try_vec, WhirError, WhirPart},
    field::OpeningElement,
    fold::RoundRecord,
    join::{
        validate_join_shape, validate_opening_shape, CommittedOpeningProof, EntranceProof,
        JoinContext, JoinProof,
    },
    join_schedule::{JoinSchedule, Selection},
    merkle::{DigestLanes, Leaves},
    params::{Level, ParameterSet, Queries, Schedule},
    wire::{ParsedRounds, Reader, WhirLevelMessage, WhirLevelProof, WhirOpeningProof},
};
use crate::{grinding::GrindBits, native_nonce, sponge::extend_lanes};
use binary_jolt_arith::Configuration;
use jolt_field::CanonicalBytes;

/// The selection, the trace schedule and the static schedule that a committed
/// opening of `context` opens ([`Selection::committed`]).
pub(super) fn schedules(
    context: JoinContext,
) -> Result<(Selection, Schedule, Schedule), WhirError> {
    let (selection, trace) = Selection::committed(context)?;
    Ok((
        selection,
        trace,
        Schedule::static_opening(context.static_geometry)?,
    ))
}

impl CommittedOpeningProof {
    /// Checks every selected section before allocating proof-owned buffers.
    pub(crate) fn first_pass(bytes: &[u8], context: JoinContext) -> Option<()> {
        let (selection, trace, statics) = schedules(context).ok()?;
        Self::first_pass_body(bytes, &trace, &statics, &selection)
    }

    pub(super) fn two_sections(body: &[u8]) -> Option<(&[u8], &[u8])> {
        let mut reader = Reader::new(body);
        let trace = reader.section()?;
        let statics = reader.section()?;
        reader.finished().then_some((trace, statics))
    }

    /// Serializes the format derived from the public commitment context.
    pub fn write(
        &self,
        out: &mut Vec<u8>,
        context: JoinContext,
        _configuration: Configuration,
    ) -> Result<(), WhirError> {
        let (selection, ..) = schedules(context)?;
        self.write_selected(out, context, &selection)
    }

    /// Reads no proof-owned vectors until a complete bounded grammar pass succeeds.
    pub fn read(bytes: &[u8], context: JoinContext, _configuration: Configuration) -> Option<Self> {
        let (selection, trace, statics) = schedules(context).ok()?;
        Self::read_selected(bytes, context.parameters, (&selection, &trace, &statics))
    }

    #[cfg(feature = "test-utils")]
    pub fn write_with_selection(
        &self,
        out: &mut Vec<u8>,
        context: JoinContext,
        _configuration: Configuration,
        selection: &Selection,
    ) -> Result<(), WhirError> {
        self.write_selected(out, context, selection)
    }

    #[cfg(feature = "test-utils")]
    pub fn read_with_selection(
        bytes: &[u8],
        context: JoinContext,
        _configuration: Configuration,
        selection: &Selection,
    ) -> Option<Self> {
        let (_, trace, statics) = schedules(context).ok()?;
        Self::read_selected(bytes, context.parameters, (selection, &trace, &statics))
    }

    /// The two-recursion body uses the trace section with the joint bridge
    /// nonce, then the static body section. A joined body uses the slice-join
    /// layout below.
    fn write_selected(
        &self,
        out: &mut Vec<u8>,
        context: JoinContext,
        selection: &Selection,
    ) -> Result<(), WhirError> {
        let (_, trace_schedule, static_schedule) = schedules(context)?;
        match (selection, self) {
            (Selection::TwoRecursions, Self::TwoRecursions { trace, statics }) => {
                if trace.parameters != context.parameters {
                    return Err(WhirError::ParameterSetMismatch {
                        expected: context.parameters.id(),
                        actual: trace.parameters.id(),
                    });
                }
                let static_body = static_schedule.into_body();
                validate_opening_shape(trace, &trace_schedule)?;
                validate_opening_shape(statics, &static_body)?;
                let mut trace_bytes = Vec::new();
                trace.write_with_schedule(&mut trace_bytes, Some(&trace_schedule));
                section(out, &trace_bytes)?;
                let mut static_bytes = Vec::new();
                statics.write_with_schedule(&mut static_bytes, Some(&static_body));
                section(out, &static_bytes)?;
            }
            (Selection::Join(schedule), Self::Joined(proof)) => {
                validate_join_shape(&trace_schedule, &static_schedule, schedule, proof)?;
                write_nonce(out, schedule.bridge, proof.bridge_nonce);
                write_entrance_prefix(out, &trace_schedule, schedule.trace_count, &proof.trace)?;
                write_entrance_prefix(
                    out,
                    &static_schedule,
                    schedule.static_count,
                    &proof.statics,
                )?;
                out.extend_from_slice(&proof.h_root);
                write_elements(out, &proof.samples);
                write_nonce(out, schedule.gq, proof.position_nonce);
                write_leaves(out, &proof.trace.leaves, &proof.trace.digests)?;
                write_leaves(out, &proof.statics.leaves, &proof.statics.digests)?;
                write_nonce(out, schedule.gb, proof.batch_nonce);
                proof.tail.validate(&schedule.tail)?;
                let mut tail = Vec::new();
                proof
                    .tail
                    .write_with_schedule(&mut tail, Some(&schedule.tail));
                section(out, &tail)?;
            }
            _ => return Err(WhirError::JoinFormatMismatch),
        }
        Ok(())
    }

    pub(super) fn read_selected(
        body: &[u8],
        parameters: ParameterSet,
        (selection, trace_schedule, static_schedule): (&Selection, &Schedule, &Schedule),
    ) -> Option<Self> {
        Self::first_pass_body(body, trace_schedule, static_schedule, selection)?;
        match selection {
            Selection::TwoRecursions => {
                let (trace_bytes, static_bytes) = Self::two_sections(body)?;
                let trace = WhirOpeningProof::decode(trace_bytes, trace_schedule, parameters)?;
                let statics = WhirOpeningProof::decode(
                    static_bytes,
                    &static_schedule.clone().into_body(),
                    ParameterSet::UNPREFIXED,
                )?;
                Some(Self::TwoRecursions { trace, statics })
            }
            Selection::Join(schedule) => {
                let mut reader = Reader::new(body);
                let bridge_nonce = reader.optional_nonce(schedule.bridge)?.value();
                let mut trace = read_prefix(&mut reader, trace_schedule, schedule.trace_count)?;
                let mut statics = read_prefix(&mut reader, static_schedule, schedule.static_count)?;
                let h_root = reader.digest()?;
                let samples =
                    reader.elements(WhirPart::CommitSamples, schedule.tail.commit_samples())?;
                let position_nonce = reader.optional_nonce(schedule.gq)?.value();
                let (leaves, digests) =
                    reader.leaves(entrance(trace_schedule, schedule.trace_count)?)?;
                trace.leaves = leaves;
                trace.digests = digests;
                let (leaves, digests) =
                    reader.leaves(entrance(static_schedule, schedule.static_count)?)?;
                statics.leaves = leaves;
                statics.digests = digests;
                let batch_nonce = reader.optional_nonce(schedule.gb)?.value();
                let tail = WhirOpeningProof::decode(
                    reader.section()?,
                    &schedule.tail,
                    ParameterSet::UNPREFIXED,
                )?;
                Some(Self::Joined(JoinProof {
                    bridge_nonce,
                    trace,
                    statics,
                    h_root,
                    samples,
                    position_nonce,
                    batch_nonce,
                    tail,
                }))
            }
        }
    }

    pub(super) fn first_pass_body(
        body: &[u8],
        trace: &Schedule,
        statics: &Schedule,
        selection: &Selection,
    ) -> Option<()> {
        match selection {
            Selection::TwoRecursions => {
                let (trace_bytes, static_bytes) = Self::two_sections(body)?;
                WhirOpeningProof::first_pass(trace_bytes, trace)?;
                WhirOpeningProof::first_pass(static_bytes, &statics.clone().into_body())
            }
            Selection::Join(schedule) => {
                first_pass_join(Reader::new(body), trace, statics, schedule)
            }
        }
    }
}

fn entrance(schedule: &Schedule, count: usize) -> Option<&Level> {
    schedule.levels().get(count.checked_sub(1)?)
}
pub(super) fn batch_bits(schedule: &Schedule, i: usize) -> Option<GrindBits> {
    i.checked_sub(1)
        .and_then(|i| schedule.levels().get(i))
        .and_then(|level| level.next_batch_grind_bits)
}
fn section(out: &mut Vec<u8>, bytes: &[u8]) -> Result<(), WhirError> {
    let length = u32::try_from(bytes.len()).map_err(|_| WhirError::LengthOverflow {
        part: WhirPart::Levels,
    })?;
    out.extend_from_slice(&length.to_le_bytes());
    out.extend_from_slice(bytes);
    Ok(())
}
fn write_nonce(out: &mut Vec<u8>, bits: Option<GrindBits>, nonce: Option<u32>) {
    if let Some((bits, nonce)) = bits.zip(nonce) {
        let _encoded = native_nonce::write(out, bits, nonce);
    }
}
fn write_elements(out: &mut Vec<u8>, values: &[OpeningElement]) {
    for value in values {
        let mut bytes = [0; 16];
        value.to_bytes_le(&mut bytes);
        out.extend_from_slice(&bytes);
    }
}
fn write_rounds(
    out: &mut Vec<u8>,
    bits: &[Option<GrindBits>],
    rounds: &[RoundRecord],
    nonces: &[Option<u32>],
) {
    for ((round, &bits), &nonce) in rounds.iter().zip(bits).zip(nonces) {
        write_elements(out, round.values());
        write_nonce(out, bits, nonce);
    }
}
fn write_leaves(
    out: &mut Vec<u8>,
    leaves: &Leaves,
    digests: &[DigestLanes],
) -> Result<(), WhirError> {
    let count = u32::try_from(leaves.len()).map_err(|_| WhirError::LengthOverflow {
        part: WhirPart::Leaves,
    })?;
    out.extend_from_slice(&count.to_le_bytes());
    for lane in leaves.lanes() {
        out.extend_from_slice(&lane.to_le_bytes());
    }
    let count = u32::try_from(digests.len()).map_err(|_| WhirError::LengthOverflow {
        part: WhirPart::Digests,
    })?;
    out.extend_from_slice(&count.to_le_bytes());
    for lane in digests.as_flattened() {
        out.extend_from_slice(&lane.to_le_bytes());
    }
    Ok(())
}
fn write_entrance_prefix(
    out: &mut Vec<u8>,
    schedule: &Schedule,
    count: usize,
    proof: &EntranceProof,
) -> Result<(), WhirError> {
    let last = entrance(schedule, count).ok_or(WhirError::JoinFormatMismatch)?;
    if proof.prefix.len() != count - 1
        || proof.rounds.len() != last.k
        || proof.round_nonces.len() != last.k
        || proof.overflow.len() != last.overflow_len()
    {
        return Err(WhirError::JoinFormatMismatch);
    }
    for (i, evidence) in proof.prefix.iter().enumerate() {
        let level = schedule
            .levels()
            .get(i)
            .ok_or(WhirError::JoinFormatMismatch)?;
        write_nonce(out, batch_bits(schedule, i), evidence.batch_nonce);
        write_rounds(
            out,
            &level.fold_grind_bits,
            &evidence.rounds,
            &evidence.round_nonces,
        );
        match &evidence.message {
            WhirLevelMessage::Intermediate {
                root,
                overflow,
                values,
            } => {
                out.extend_from_slice(root);
                write_elements(out, overflow);
                write_elements(out, values);
            }
            WhirLevelMessage::Final { .. } => return Err(WhirError::JoinFormatMismatch),
        }
        write_nonce(out, level.grind_bits, evidence.nonce);
        write_leaves(out, &evidence.leaves, &evidence.digests)?;
    }
    write_nonce(out, batch_bits(schedule, count - 1), proof.batch_nonce);
    write_rounds(
        out,
        &last.fold_grind_bits,
        &proof.rounds,
        &proof.round_nonces,
    );
    write_elements(out, &proof.overflow);
    Ok(())
}
fn first_pass_join(
    mut reader: Reader<'_>,
    trace: &Schedule,
    statics: &Schedule,
    schedule: &JoinSchedule,
) -> Option<()> {
    let _ = reader.optional_nonce(schedule.bridge)?;
    scan_prefix(&mut reader, trace, schedule.trace_count)?;
    scan_prefix(&mut reader, statics, schedule.static_count)?;
    let _ = reader.take(
        16usize
            .checked_mul(schedule.tail.commit_samples())?
            .checked_add(32)?,
    )?;
    let _ = reader.optional_nonce(schedule.gq)?;
    reader.scan_leaves(
        entrance(trace, schedule.trace_count)?,
        Some(schedule.query_count),
    )?;
    reader.scan_leaves(
        entrance(statics, schedule.static_count)?,
        Some(schedule.query_count),
    )?;
    let _ = reader.optional_nonce(schedule.gb)?;
    let tail = reader.section()?;
    WhirOpeningProof::first_pass(tail, &schedule.tail)?;
    reader.finished().then_some(())
}
fn scan_prefix(reader: &mut Reader<'_>, schedule: &Schedule, count: usize) -> Option<()> {
    let _ = entrance(schedule, count)?;
    for (i, level) in schedule.levels().iter().take(count).enumerate() {
        let _ = reader.optional_nonce(batch_bits(schedule, i))?;
        reader.scan_rounds(level)?;
        let overflow = 16usize.checked_mul(level.overflow_len())?;
        if i + 1 < count {
            let values = 16usize.checked_mul(schedule.samples_after(i))?;
            let _ = reader.take(32usize.checked_add(overflow)?.checked_add(values)?)?;
            let _ = reader.optional_nonce(level.grind_bits)?;
            reader.scan_leaves(level, None)?;
        } else {
            let _ = reader.take(overflow)?;
        }
    }
    Some(())
}
fn read_prefix(
    reader: &mut Reader<'_>,
    schedule: &Schedule,
    count: usize,
) -> Option<EntranceProof> {
    let mut prefix = try_vec(WhirPart::Levels, count.checked_sub(1)?).ok()?;
    for (i, level) in schedule.levels().iter().take(count - 1).enumerate() {
        let batch_nonce = reader.optional_nonce(batch_bits(schedule, i))?.value();
        let ParsedRounds {
            rounds,
            nonces: round_nonces,
        } = reader.rounds(&level.fold_grind_bits, |reader| {
            reader.record(level.kind.fold_form())
        })?;
        let root = reader.digest()?;
        let overflow = reader.elements(WhirPart::Overflow, level.overflow_len())?;
        let values = reader.elements(WhirPart::LaneValues, schedule.samples_after(i))?;
        let nonce = reader.optional_nonce(level.grind_bits)?.value();
        let (leaves, digests) = reader.leaves(level)?;
        prefix.push(WhirLevelProof {
            rounds,
            round_nonces,
            batch_nonce,
            message: WhirLevelMessage::Intermediate {
                root,
                overflow,
                values,
            },
            nonce,
            leaves,
            digests,
        });
    }
    let last = entrance(schedule, count)?;
    let batch_nonce = reader
        .optional_nonce(batch_bits(schedule, count - 1))?
        .value();
    let ParsedRounds {
        rounds,
        nonces: round_nonces,
    } = reader.rounds(&last.fold_grind_bits, |reader| {
        reader.record(last.kind.fold_form())
    })?;
    Some(EntranceProof {
        prefix,
        rounds,
        round_nonces,
        overflow: reader.elements(WhirPart::Overflow, last.overflow_len())?,
        batch_nonce,
        leaves: Leaves::new(Vec::new(), last.leaf_bytes / 8)?,
        digests: Vec::new(),
    })
}

impl<'a> Reader<'a> {
    fn section(&mut self) -> Option<&'a [u8]> {
        let length = self.count()?;
        self.take(length)
    }
    fn scan_rounds(&mut self, level: &Level) -> Option<()> {
        for &bits in &level.fold_grind_bits {
            let _ = self.take(16 * level.kind.fold_form().slots())?;
            let _ = self.optional_nonce(bits)?;
        }
        Some(())
    }
    fn scan_leaves(&mut self, level: &Level, common: Option<usize>) -> Option<()> {
        let leaves = self.count()?;
        let positions = 1usize.checked_shl(u32::try_from(level.d).ok()?)?;
        match level.queries {
            Queries::All if leaves != positions => return None,
            Queries::Count(q) => {
                let max = common.unwrap_or(usize::try_from(q).ok()?);
                if leaves == 0 || leaves > max.min(positions) {
                    return None;
                }
            }
            Queries::All => {}
        }
        let _ = self.take(leaves.checked_mul(level.leaf_bytes)?)?;
        let digests = self.count()?;
        if matches!(level.queries, Queries::All) && digests != 0
            || digests > leaves.checked_mul(level.d)?
        {
            return None;
        }
        let _ = self.take(digests.checked_mul(32)?)?;
        Some(())
    }
    fn leaves(&mut self, level: &Level) -> Option<(Leaves, Vec<DigestLanes>)> {
        let count = self.count()?;
        let width = level.leaf_bytes.checked_div(8)?;
        if width * 8 != level.leaf_bytes {
            return None;
        }
        let mut lanes = try_vec(WhirPart::Leaves, count.checked_mul(width)?).ok()?;
        extend_lanes(
            &mut lanes,
            self.take(count.checked_mul(level.leaf_bytes)?)?,
            |[lane]| lane,
        );
        let leaves = Leaves::new(lanes, width)?;
        let count = self.count()?;
        let mut digests = try_vec(WhirPart::Digests, count).ok()?;
        extend_lanes(&mut digests, self.take(count.checked_mul(32)?)?, |lanes| {
            lanes
        });
        Some((leaves, digests))
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed certified geometry fixtures")]
mod tests {
    use super::{CommittedOpeningProof, JoinContext, ParameterSet};
    use crate::admission::wire_bound::tests::maximal_committed;
    use crate::commitment::{BitsGeometry, StaticGeometry};
    use binary_jolt_arith::{Addon, Configuration};

    // keep: (e) both committed opening shapes reject a legacy discriminator
    #[test]
    fn committed_openings_reject_legacy_discriminators() {
        let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
        for (rows, static_rows, discriminator) in [(1, 2, 0), (22, 21, 1)] {
            let context = JoinContext {
                geometry: BitsGeometry { log_rows: rows },
                static_geometry: StaticGeometry::configured(configuration, 1, static_rows + 1)
                    .unwrap(),
                parameters: ParameterSet::new(1).unwrap(),
            };
            let opening = maximal_committed(context);
            let mut bytes = Vec::new();
            opening.write(&mut bytes, context, configuration).unwrap();
            let mut tagged = vec![discriminator];
            tagged.extend_from_slice(&bytes);
            assert_eq!(
                CommittedOpeningProof::read(&bytes, context, configuration),
                Some(opening)
            );

            assert!(CommittedOpeningProof::first_pass(&bytes, context).is_some());
            assert!(CommittedOpeningProof::first_pass(&tagged, context).is_none());
            let other = JoinContext {
                geometry: BitsGeometry {
                    log_rows: if rows == 1 { 22 } else { 1 },
                },
                ..context
            };
            assert!(CommittedOpeningProof::first_pass(&bytes, other).is_none());
            bytes.push(0);
            assert!(CommittedOpeningProof::first_pass(&bytes, context).is_none());
        }
    }
}
