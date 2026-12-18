//! Shared slice-join messages and the common entrance position tape.

use super::{
    challenge::{project_positions, query_words},
    error::{try_vec, WhirError, WhirPart, WhirPhase},
    field::OpeningElement,
    fold::RoundRecord,
    join_schedule::JoinSchedule,
    merkle::{Digest, DigestLanes, Leaves},
    params::{Level, ParameterSet, Queries, Schedule},
    wire::{
        validate_nonce, validate_overflow, validate_rounds, WhirLevelMessage, WhirLevelProof,
        WhirOpeningProof,
    },
};
use crate::commitment::{squeeze_bytes, BitsGeometry, StaticGeometry};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

/// Source messages through the entrance folds and the entrance level's
/// overflow, followed by its old-tree proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntranceProof {
    pub prefix: Vec<WhirLevelProof>,
    pub rounds: Vec<RoundRecord>,
    pub round_nonces: Vec<Option<u32>>,
    /// The entrance level's overflow, sent before the join root.
    pub overflow: Vec<OpeningElement>,
    pub batch_nonce: Option<u32>,
    pub leaves: Leaves,
    pub digests: Vec<DigestLanes>,
}

/// One authenticated reset joining the two residual source claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JoinProof {
    pub bridge_nonce: Option<u32>,
    pub trace: EntranceProof,
    pub statics: EntranceProof,
    pub h_root: Digest,
    /// The tail's commit sample values after `h_root`, when its level 0 is
    /// Johnson.
    pub samples: Vec<OpeningElement>,
    pub position_nonce: Option<u32>,
    pub batch_nonce: Option<u32>,
    pub tail: WhirOpeningProof,
}

/// The public schedule fixes which of these two message grammars is admitted.
#[derive(Clone, Debug, PartialEq, Eq)]
#[expect(
    clippy::large_enum_variant,
    reason = "a proof carries one committed opening, so boxing the join saves no memory"
)]
pub enum CommittedOpeningProof {
    /// The trace opening, whose bridge nonce is the joint site's, then the
    /// static body, which has no bridge nonce of its own.
    TwoRecursions {
        trace: WhirOpeningProof,
        statics: WhirOpeningProof,
    },
    Joined(JoinProof),
}

/// A proof's serialization context, checked before any proof-owned allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JoinContext {
    pub geometry: BitsGeometry,
    pub static_geometry: StaticGeometry,
    pub parameters: ParameterSet,
}

/// Draw once and reduce the same little-endian words in both entrance domains.
/// Enumeration consumes no words and deduplication is always local to one tree.
pub fn draw_join_positions<T: FieldTranscript<F128>>(
    transcript: &mut T,
    schedule: &JoinSchedule,
    trace: &Level,
    statics: &Level,
) -> Result<[Vec<usize>; 2], WhirError> {
    let sampled = [trace, statics]
        .iter()
        .any(|level| !matches!(level.queries, Queries::All));
    let count = if sampled { schedule.query_count } else { 0 };
    let length = count.checked_mul(4).ok_or(WhirError::LengthOverflow {
        part: WhirPart::Leaves,
    })?;
    let mut bytes = try_vec(WhirPart::Leaves, length)?;
    bytes.resize(length, 0);
    if length != 0 {
        squeeze_bytes(transcript, &mut bytes)?;
    }
    Ok([
        project_positions(trace, query_words(&bytes))?,
        project_positions(statics, query_words(&bytes))?,
    ])
}

pub(crate) fn entrance_level(schedule: &Schedule, count: usize) -> Result<&Level, WhirError> {
    count
        .checked_sub(1)
        .and_then(|i| schedule.levels().get(i))
        .ok_or(WhirError::JoinFormatMismatch)
}

fn validate_entrance(
    schedule: &Schedule,
    count: usize,
    proof: &EntranceProof,
    common: usize,
) -> Result<(), WhirError> {
    let level = entrance_level(schedule, count)?;
    validate_leaf_bounds(level, &proof.leaves, &proof.digests, Some(common))?;
    validate_rounds(level, &proof.rounds)?;
    validate_overflow(level, &proof.overflow)?;
    for (part, expected, actual) in [
        (WhirPart::Levels, count - 1, proof.prefix.len()),
        (WhirPart::Nonce, level.k, proof.round_nonces.len()),
    ] {
        if expected != actual {
            return Err(WhirError::Shape {
                part,
                expected,
                actual,
            });
        }
    }
    for (i, evidence) in proof.prefix.iter().enumerate() {
        validate_prefix_level(schedule, i, evidence)?;
    }
    for (j, (&bits, &nonce)) in level
        .fold_grind_bits
        .iter()
        .zip(&proof.round_nonces)
        .enumerate()
    {
        validate_nonce(bits, nonce, WhirPhase::Fold, count - 1, j)?;
    }
    let bits = count
        .checked_sub(2)
        .and_then(|i| schedule.levels().get(i))
        .and_then(|level| level.next_batch_grind_bits);
    validate_nonce(bits, proof.batch_nonce, WhirPhase::Batch, count - 1, 0)
}

fn validate_prefix_level(
    schedule: &Schedule,
    i: usize,
    proof: &WhirLevelProof,
) -> Result<(), WhirError> {
    let level = schedule
        .levels()
        .get(i)
        .ok_or(WhirError::JoinFormatMismatch)?;
    validate_leaf_bounds(level, &proof.leaves, &proof.digests, None)?;
    validate_rounds(level, &proof.rounds)?;
    if proof.round_nonces.len() != level.k {
        return Err(WhirError::Shape {
            part: WhirPart::Nonce,
            expected: level.k,
            actual: proof.round_nonces.len(),
        });
    }
    for (j, (&bits, &nonce)) in level
        .fold_grind_bits
        .iter()
        .zip(&proof.round_nonces)
        .enumerate()
    {
        validate_nonce(bits, nonce, WhirPhase::Fold, i, j)?;
    }
    let bits = i
        .checked_sub(1)
        .and_then(|i| schedule.levels().get(i))
        .and_then(|level| level.next_batch_grind_bits);
    validate_nonce(bits, proof.batch_nonce, WhirPhase::Batch, i, 0)?;
    validate_nonce(level.grind_bits, proof.nonce, WhirPhase::Positions, i, 0)?;
    match &proof.message {
        WhirLevelMessage::Intermediate {
            overflow, values, ..
        } if values.len() == schedule.samples_after(i) => validate_overflow(level, overflow),
        WhirLevelMessage::Intermediate { .. } | WhirLevelMessage::Final { .. } => {
            Err(WhirError::JoinFormatMismatch)
        }
    }
}

fn validate_leaf_width(level: &Level, leaves: &Leaves) -> Result<(), WhirError> {
    let actual = leaves
        .width()
        .checked_mul(8)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
    if actual != level.leaf_bytes {
        return Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: level.leaf_bytes,
            actual,
        });
    }
    Ok(())
}

pub(crate) fn validate_join_shape(
    trace: &Schedule,
    statics: &Schedule,
    schedule: &JoinSchedule,
    proof: &JoinProof,
) -> Result<(), WhirError> {
    // The join enters its admitted source, whose schedule the opening
    // must run.
    if *trace != schedule.trace {
        return Err(WhirError::JoinFormatMismatch);
    }
    validate_nonce(schedule.bridge, proof.bridge_nonce, WhirPhase::Bridge, 0, 0)?;
    validate_nonce(
        schedule.gq,
        proof.position_nonce,
        WhirPhase::Positions,
        0,
        0,
    )?;
    validate_nonce(schedule.gb, proof.batch_nonce, WhirPhase::Batch, 0, 0)?;
    let samples = schedule.tail.commit_samples();
    if proof.samples.len() != samples {
        return Err(WhirError::Shape {
            part: WhirPart::CommitSamples,
            expected: samples,
            actual: proof.samples.len(),
        });
    }
    validate_entrance(
        trace,
        schedule.trace_count,
        &proof.trace,
        schedule.query_count,
    )?;
    validate_entrance(
        statics,
        schedule.static_count,
        &proof.statics,
        schedule.query_count,
    )?;
    validate_opening_shape(&proof.tail, &schedule.tail)
}

pub(crate) fn validate_opening_shape(
    proof: &WhirOpeningProof,
    schedule: &Schedule,
) -> Result<(), WhirError> {
    proof.validate(schedule)?;
    for (level, evidence) in schedule.levels().iter().zip(&proof.levels) {
        validate_leaf_bounds(level, &evidence.leaves, &evidence.digests, None)?;
    }
    Ok(())
}

fn validate_leaf_bounds(
    level: &Level,
    leaves: &Leaves,
    digests: &[DigestLanes],
    common: Option<usize>,
) -> Result<(), WhirError> {
    validate_leaf_width(level, leaves)?;
    let maximum = level
        .query_capacity_with(common)
        .ok_or(WhirError::LengthOverflow {
            part: WhirPart::Leaves,
        })?;
    if leaves.is_empty()
        || leaves.len() > maximum
        || matches!(level.queries, Queries::All) && leaves.len() != maximum
    {
        return Err(WhirError::Shape {
            part: WhirPart::Leaves,
            expected: maximum,
            actual: leaves.len(),
        });
    }
    let maximum = if matches!(level.queries, Queries::All) {
        0
    } else {
        leaves
            .len()
            .checked_mul(level.d)
            .ok_or(WhirError::LengthOverflow {
                part: WhirPart::Digests,
            })?
    };
    if digests.len() > maximum {
        return Err(WhirError::Shape {
            part: WhirPart::Digests,
            expected: maximum,
            actual: digests.len(),
        });
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests use fixed canonical byte windows and valid small schedules"
)]
mod tests {
    use super::{draw_join_positions, JoinSchedule};
    use crate::{
        commitment::BitsGeometry,
        hash_suite::HashSuite,
        whir::{
            merkle::{digest_lanes, hash_leaf, hash_node, verify_multiproof, Leaves},
            params::{Level, LevelKind, Queries, Schedule},
        },
    };
    use binary_jolt_transcript::LaneKeccak;
    use jolt_field::F128;
    use jolt_transcript::ScriptedTranscript;

    use crate::transcript::BinaryJoltTranscript;
    type Tape = ScriptedTranscript<BinaryJoltTranscript, F128>;
    fn tape() -> Tape {
        let values = [
            [
                0xef, 0xbe, 0xad, 0xde, 0x67, 0x45, 0x23, 0x01, 0x81, 0x00, 0xff, 0xff, 0x67, 0, 0,
                0x80,
            ],
            [4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
        .map(|bytes| F128::from_raw(u128::from_le_bytes(bytes)))
        .to_vec();
        Tape::with_script(
            jolt_transcript::prover_transcript::<LaneKeccak>(
                &jolt_transcript::protocol_tag(b"join-positions"),
                &0u64,
            ),
            values,
        )
    }
    fn level(d: usize) -> Level {
        Level {
            kind: LevelKind::Johnson,
            k: 0,
            c: d,
            d,
            queries: Queries::Count(5),
            leaf_bytes: 16,
            grind_bits: None,
            fold_grind_bits: vec![],
            next_batch_grind_bits: None,
        }
    }
    // keep: (e) Joined trees reject authentication against another root
    #[test]
    fn common_words_reduce_low_bits_and_keep_each_tree_independent() {
        let tail = Schedule::new(BitsGeometry { log_rows: 6 }).unwrap();
        let schedule = JoinSchedule {
            trace: tail.clone(),
            bridge: None,
            trace_count: 1,
            static_count: 1,
            tail,
            gq: None,
            gb: None,
            query_count: 5,
            m: 6,
        };
        let mut tape = tape();
        let [trace, statics] =
            draw_join_positions(&mut tape, &schedule, &level(7), &level(5)).unwrap();
        assert_eq!(trace, [1, 4, 103, 111]);
        assert_eq!(statics, [1, 4, 7, 15]);
        assert_eq!(tape.events().len(), 2);

        // The same queried index owns a leaf in each old tree, even if its
        // position was produced several times by the common tape.
        let left = [1u8; 16];
        let right = [2u8; 16];
        let other = [3u8; 16];
        let suite = HashSuite::Sha3_256;
        let left_root = hash_node(suite, &hash_leaf(suite, &left), &hash_leaf(suite, &right));
        let other_root = hash_node(suite, &hash_leaf(suite, &other), &hash_leaf(suite, &right));
        let leaf = Leaves::new(vec![u64::from_le_bytes([1; 8]); 2], 2).unwrap();
        let other_leaf = Leaves::new(vec![u64::from_le_bytes([3; 8]); 2], 2).unwrap();
        let sibling = [digest_lanes(&hash_leaf(suite, &right))];
        verify_multiproof(suite, &left_root, 1, 16, &[0], &leaf, &sibling, 0).unwrap();
        verify_multiproof(suite, &other_root, 1, 16, &[0], &other_leaf, &sibling, 0).unwrap();
        assert!(verify_multiproof(suite, &other_root, 1, 16, &[0], &leaf, &sibling, 0).is_err());
    }
}
