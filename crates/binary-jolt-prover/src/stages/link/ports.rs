//! The port members over their family's shared tables
//! and their hosted provers.

mod batch;
mod engine;
mod pointer;
#[cfg(not(target_os = "zkvm"))]
pub(crate) mod straddle;
mod tables;
pub use tables::{FamilyTables, SymbolicFamilyTables};
pub mod weights;
#[cfg(not(target_os = "zkvm"))]
pub use straddle::straddle_record;
#[cfg(not(target_os = "zkvm"))]
pub(crate) use straddle::{straddle_records, write_straddle_records};
pub use weights::{FactoredLaneWeight, FactoredPortWeights, FactoredTensor};

use super::RecordPrepareError;
use crate::stages::hosted::device::{HostedDeviceSpec, PortSpec};
use crate::stages::hosted::HostedProver;
#[cfg(not(target_os = "zkvm"))]
pub(crate) use batch::prepare_ports_factored_with_replay;
#[cfg(feature = "test-utils")]
pub use batch::prove_reduce_ports;
pub use batch::{
    prepare_ports, prepare_ports_factored, PortEnds, PortFamilyWitness, PreparedPorts,
};
pub(crate) use batch::{FamilyPortRecords, PreparedPortInput};
#[cfg(test)]
use binary_jolt_kernels::link::{FamilyFactor, FamilyMember, FamilyShape};
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::stages::link::pointer::{MirrorCoefficients, PointerLayout};
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::reduce::ports::{
    PortColumn, PortError, PortFamily, PortMember, PortPoints, WordSource,
};
use engine::PortFamilyEngine;
use jolt_field::{Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use std::ops::{Deref, DerefMut};

/// One record's committed port data. A dead record and an unused port carry
/// base zero; the certificate rejects anything else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortRecord {
    /// The flavour whose flag is set, if any.
    pub flavour: Option<usize>,
    /// `σ(g)`.
    pub cycle: usize,
    /// `A_π(g)` per port.
    pub bases: Vec<usize>,
    /// The record words of each committed source, lane `ℓ` at index `ℓ`.
    pub words: Vec<(WordSource, Lanes)>,
}

/// One source's lane words. Up to two lanes are held inline, so a straddle
/// record (one or two lanes per source) allocates nothing per source.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lanes(LaneStorage);

#[derive(Clone, Debug, PartialEq, Eq)]
enum LaneStorage {
    Inline(u8, [u64; 2]),
    Heap(Vec<u64>),
}

impl Deref for Lanes {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        match &self.0 {
            LaneStorage::Inline(len, words) => &words[..usize::from(*len)],
            LaneStorage::Heap(words) => words,
        }
    }
}

impl DerefMut for Lanes {
    fn deref_mut(&mut self) -> &mut [u64] {
        match &mut self.0 {
            LaneStorage::Inline(len, words) => &mut words[..usize::from(*len)],
            LaneStorage::Heap(words) => words,
        }
    }
}

impl From<&[u64]> for Lanes {
    fn from(words: &[u64]) -> Self {
        match *words {
            [] => Self(LaneStorage::Inline(0, [0; 2])),
            [a] => Self(LaneStorage::Inline(1, [a, 0])),
            [a, b] => Self(LaneStorage::Inline(2, [a, b])),
            _ => Self(LaneStorage::Heap(words.to_vec())),
        }
    }
}

impl From<Vec<u64>> for Lanes {
    fn from(words: Vec<u64>) -> Self {
        if words.len() <= 2 {
            Self::from(words.as_slice())
        } else {
            Self(LaneStorage::Heap(words))
        }
    }
}

impl<const N: usize> From<[u64; N]> for Lanes {
    fn from(words: [u64; N]) -> Self {
        Self::from(words.as_slice())
    }
}

impl FromIterator<u64> for Lanes {
    fn from_iter<I: IntoIterator<Item = u64>>(words: I) -> Self {
        Self::from(words.into_iter().collect::<Vec<_>>())
    }
}

/// The family's committed records and the public weights the members read.
pub struct PortWitness<'a> {
    pub family: &'a PortFamily,
    pub points: &'a PortPoints,
    pub records: &'a [PortRecord],
    pub mirror: Option<&'a [Vec<MirrorCoefficients>]>,
    /// `ω_{P,π}` of a virtual view at row `ℓ + 2^ν g`.
    pub pushed: &'a (dyn Fn(usize, PortView, usize) -> F128 + Sync),
}

fn lane_point(bits: usize, lane: usize) -> Vec<F128> {
    (0..bits)
        .map(|bit| F128::from_raw(u128::from(lane >> bit & 1 == 1)))
        .collect()
}

/// A pointer read on the digits of the chunks it weights: per chunk its bit
/// shift, digit mask and flat offset into `digits`, with the constant folded
/// into the first active chunk when any chunk is active.
pub struct DigitRead {
    constant: F128,
    chunks: Vec<(usize, usize, usize)>,
    digits: Vec<F128>,
}

impl DigitRead {
    /// The read with per-column weight `weight` over `layout`'s auxiliary columns.
    pub fn new(layout: &PointerLayout, weight: impl Fn(usize) -> F128, constant: F128) -> Self {
        let mut chunks = Vec::new();
        let mut digits = Vec::new();
        for chunk in layout.chunks() {
            if !chunk
                .columns
                .clone()
                .any(|column| !weight(column).is_zero())
            {
                continue;
            }
            let radix = layout.radix(chunk);
            let offset = digits.len();
            let fold = if chunks.is_empty() {
                constant
            } else {
                F128::zero()
            };
            digits.extend((0..radix).map(|digit| {
                fold + (digit.checked_sub(layout.first_digit()))
                    .map_or(F128::zero(), |index| weight(chunk.columns.start + index))
            }));
            chunks.push((chunk.bits.start, radix - 1, offset));
        }
        Self {
            constant: if chunks.is_empty() {
                constant
            } else {
                F128::zero()
            },
            chunks,
            digits,
        }
    }

    pub fn constant(&self) -> F128 {
        self.constant
    }

    pub fn chunks(&self) -> impl Iterator<Item = (usize, usize, &[F128])> {
        self.chunks
            .iter()
            .map(|&(shift, mask, offset)| (shift, mask, &self.digits[offset..=offset + mask]))
    }

    #[inline]
    pub(super) fn at(&self, pointer: usize) -> F128 {
        if self.chunks.is_empty() {
            return self.constant;
        }
        let mut sum = F128::zero();
        for &(shift, mask, offset) in &self.chunks {
            if let Some(&value) = self.digits.get(offset + ((pointer >> shift) & mask)) {
                sum += value;
            }
        }
        sum
    }
}

fn port(error: PortError) -> RecordPrepareError {
    RecordPrepareError::Verifier(error.into())
}

fn port_error(reason: &'static str) -> RecordPrepareError {
    port(PortError::Geometry(reason))
}

/// A port member's view of its family's tables. Its claimed sum is the
/// kernel's own table sum, computed when asked; the verifier compares it with
/// the target it derives elsewhere, and batch `reduce.ports` claims that
/// target directly.
pub struct PortProver {
    relation: RecordRelation,
    kernel: PortFamilyEngine,
    degrees: Vec<usize>,
    opened: Vec<usize>,
}

impl PortProver {
    /// A lone member over full-domain `tables`, rows `ℓ + 2^slots g`.
    #[cfg(test)]
    pub fn new(member: &PortMember, tables: Vec<Vec<F128>>) -> Result<Self, RecordPrepareError> {
        let rounds = member.check().rounds();
        let columns: Vec<_> = (0..tables.len()).collect();
        let factors = (tables.into_iter())
            .map(|values| FamilyFactor {
                low: 0..rounds,
                high: rounds..rounds,
                values,
                tail: Vec::new(),
            })
            .collect();
        let tables = columns.iter().map(|&column| vec![column]).collect();
        let views = vec![FamilyMember {
            offset: 0,
            columns,
            terms: tables::terms(member),
        }];
        let shape = FamilyShape {
            lanes: rounds,
            records: 0,
            live: 1,
        };
        let mut kernels = PortFamilyEngine::build(shape, factors, tables, views)?;
        let kernel = kernels
            .pop()
            .ok_or_else(|| port_error("a member without a view"))?;
        Ok(Self::with_kernel(member, kernel))
    }

    fn with_kernel(member: &PortMember, kernel: PortFamilyEngine) -> Self {
        let opened = member
            .columns()
            .iter()
            .enumerate()
            .filter(|(_, column)| matches!(column, PortColumn::Read(_)))
            .map(|(index, _)| index)
            .collect();
        Self {
            relation: member.check().relation(),
            degrees: member.check().degrees(),
            kernel,
            opened,
        }
    }

    pub fn relation(&self) -> RecordRelation {
        self.relation
    }

    fn device_port(&self) -> Option<PortSpec<'_>> {
        Some(PortSpec {
            kernel: self.kernel.device_kernel()?,
            outputs: &self.opened,
        })
    }

    fn table_endpoint(&self, table: usize) -> Result<F128, RecordPrepareError> {
        Ok(self.kernel.table_endpoint(table)?)
    }

    fn challenges(&self) -> Result<Vec<F128>, RecordPrepareError> {
        Ok(self.kernel.challenges()?)
    }
}

impl ProveRounds<F128> for PortProver {
    fn num_rounds(&self) -> usize {
        self.kernel.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.kernel.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.kernel.finish_rounds(bind)
    }
}

impl HostedProver for PortProver {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::Port(self.device_port()?))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn serial_group(/* hotpath-ok: one parallel pass */ &self) -> Option<&RoundGroupKey> {
        Some(self.kernel.serial_group())
    }

    fn input_claim(&self) -> F128 {
        self.kernel.initial_sum().unwrap_or_default()
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        let endpoint = self.kernel.endpoint().map_err(SumcheckError::backend)?;
        Ok(self
            .opened
            .iter()
            .filter_map(|&index| endpoint.get(index).copied())
            .collect())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "test fixtures use checked valid geometry and panic on fixture mismatches"
)]
mod tests;
