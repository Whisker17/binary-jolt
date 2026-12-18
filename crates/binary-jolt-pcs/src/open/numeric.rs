use super::{Oracle, OracleTree, OracleValues};
use crate::{
    bridge::FoldedBridge,
    induce::InductionPlan,
    measure::{self, Event, Phase},
    merkle::MerkleBuilder,
    ntt::Encoder,
    rounds::RoundState,
    sample::{sample_values, SampleWeight},
};
use binary_jolt_verifier::whir::{
    code::DomainTable,
    error::{WhirError, WhirPart},
    params::{Level, Schedule},
};
use jolt_field::F128;

/// Adds the level-zero sample weights to the four unfurled bridge symbols.
pub(super) fn zero_fold_bridge(
    rows: &[[u64; 4]; 2],
    point: &[F128],
    alpha: F128,
    samples: &[SampleWeight],
) -> Result<FoldedBridge, WhirError> {
    let point = point.try_into().map_err(|_| WhirError::Shape {
        part: WhirPart::CyclePoint,
        expected: 2,
        actual: point.len(),
    })?;
    let mut folded = FoldedBridge::dense(rows, point, alpha)?;
    for (index, weight) in folded.weight.iter_mut().enumerate() {
        for sample in samples {
            *weight += sample.at(index);
        }
    }
    Ok(folded)
}

pub(super) struct HostNumeric {
    pub(super) dense: RoundState,
    buffers: EncodingBuffers,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct LevelFold<'a> {
    level: &'a Level,
    remaining: usize,
    input_len: usize,
    boundary: bool,
}

impl<'a> LevelFold<'a> {
    pub(super) fn new(
        table: &DomainTable,
        schedule: &'a Schedule,
        index: usize,
        completed: usize,
    ) -> Result<Self, WhirError> {
        let level = schedule
            .levels()
            .get(index)
            .ok_or(WhirError::InvalidSchedule { level: index })?;
        let remaining = level.k.checked_sub(completed).ok_or(WhirError::Shape {
            part: WhirPart::Rounds,
            expected: level.k,
            actual: completed,
        })?;
        let message_len = Encoder::new(table, level.c, level.d, level.lanes()?)?.message_len();
        let shift = |count| {
            u32::try_from(count)
                .ok()
                .and_then(|count| message_len.checked_shr(count))
                .ok_or(WhirError::LengthOverflow {
                    part: WhirPart::FinalValues,
                })
        };
        Ok(Self {
            level,
            remaining,
            input_len: shift(completed)?,
            boundary: index + 1 < schedule.levels().len(),
        })
    }

    pub(super) fn level(&self) -> &'a Level {
        self.level
    }

    pub(super) fn remaining(&self) -> usize {
        self.remaining
    }

    pub(super) fn input_len(&self) -> usize {
        self.input_len
    }

    pub(super) fn boundary(&self) -> bool {
        self.boundary
    }
}

pub(super) enum EncodingBuffers {
    Empty,
    One(Vec<F128>),
    Initial { next: Vec<F128>, spare: Vec<F128> },
}

impl EncodingBuffers {
    fn take_next(&mut self) -> Vec<F128> {
        match std::mem::replace(self, Self::Empty) {
            Self::Empty => Vec::new(),
            Self::One(buffer) => buffer,
            Self::Initial { next, spare } => {
                *self = Self::One(spare);
                next
            }
        }
    }
}

impl HostNumeric {
    pub(super) fn new(folded: FoldedBridge) -> Result<Self, WhirError> {
        Ok(Self {
            dense: RoundState::new(folded.message, folded.weight)?,
            buffers: EncodingBuffers::Empty,
        })
    }

    pub(super) fn from_dense(dense: RoundState) -> Self {
        Self {
            dense,
            buffers: EncodingBuffers::Empty,
        }
    }

    pub(super) fn induce(
        &mut self,
        plan: InductionPlan<'_, '_>,
        observer: &mut impl FnMut(Event),
    ) -> Result<(), WhirError> {
        plan.add_to(&mut self.dense.weight, observer)
    }

    #[cfg(test)]
    pub(super) fn run_level(
        &mut self,
        request: LevelFold<'_>,
        respond: &mut impl FnMut([F128; 2]) -> Result<F128, WhirError>,
    ) -> Result<(), WhirError> {
        self.check_input(request)?;
        if let Some(buffers) =
            self.dense
                .run_level(request.remaining(), request.boundary, respond)?
        {
            drop(buffers);
        }
        Ok(())
    }

    pub(super) fn check_input(&self, request: LevelFold<'_>) -> Result<(), WhirError> {
        let expected = request.input_len();
        for (part, actual) in [
            (WhirPart::FinalValues, self.dense.message.len()),
            (WhirPart::LaneValues, self.dense.weight.len()),
        ] {
            if actual != expected {
                return Err(WhirError::Shape {
                    part,
                    expected,
                    actual,
                });
            }
        }
        Ok(())
    }

    /// Level 0's released allocations become its encoding buffers, placing the
    /// larger-capacity allocation first so level 1 reuses it without reallocating.
    pub(super) fn keep(&mut self, index: usize, (first, second): (Vec<F128>, Vec<F128>)) {
        if index == 0 {
            let (next, spare) = if second.capacity() > first.capacity() {
                (second, first)
            } else {
                (first, second)
            };
            self.buffers = EncodingBuffers::Initial { next, spare };
        }
    }

    pub(super) fn encode_next(
        &mut self,
        encoder: Encoder<'_>,
        index: usize,
        observer: &mut impl FnMut(Event),
    ) -> Result<Oracle<'static>, WhirError> {
        if self.dense.message.len() != encoder.message_len() {
            return Err(WhirError::Shape {
                part: WhirPart::FinalValues,
                expected: encoder.message_len(),
                actual: self.dense.message.len(),
            });
        }
        let (values, builder) = measure::run(observer, Phase::LaterEncodes, || {
            let _site = measure::site("encode", index, None);
            let skip = if encoder.code_positions() >= (1usize << 18) && encoder.message_log() >= 10
            {
                4
            } else {
                0
            };
            let mut builder = MerkleBuilder::new_pruned(encoder.code_positions(), skip)?;
            let buffer = self.buffers.take_next();
            let values = encoder.encode_extension_with_tree_into(
                &self.dense.message,
                &mut builder,
                buffer,
            )?;
            Ok::<_, WhirError>((values, builder))
        })?;
        let tree = measure::run(observer, Phase::LaterTrees, || {
            let _site = measure::site("tree", index, None);
            builder.finish(encoder.hash_suite())
        })?;
        Ok(Oracle {
            values: OracleValues::Owned(values),
            tree: OracleTree::Owned(tree),
        })
    }

    pub(super) fn samples(&self, points: &[F128]) -> Result<Vec<F128>, WhirError> {
        sample_values(&self.dense.message, points)
    }

    pub(super) fn recycle_old(&mut self, values: OracleValues<'_>) {
        if matches!(self.buffers, EncodingBuffers::Empty) {
            if let OracleValues::Owned(values) = values {
                self.buffers = EncodingBuffers::One(values);
            }
        }
    }

    pub(super) fn release_buffers(&mut self) {
        self.buffers = EncodingBuffers::Empty;
    }

    pub(super) fn into_parts(self) -> (RoundState, EncodingBuffers) {
        (self.dense, self.buffers)
    }
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "test-utils"))]
mod compatibility;
