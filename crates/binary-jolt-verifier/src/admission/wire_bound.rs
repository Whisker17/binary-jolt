//! Wire-size bounds the verifier checks before it allocates proof-owned buffers:
//! front-end nonce bytes and the backend WHIR opening and commitment grammar.
//!
//! These are codec facts derived from the canonical plan and schedule. They are
//! neither a uniform bound over admitted selectors nor a protocol certificate.

use crate::commitment::{BitsGeometry, StaticGeometry};
use crate::grinding::{GrindBits, PhaseTable};
use crate::stages::link::binary::descriptor::KeccakRecordShape;
use crate::whir::{
    fold::FoldForm,
    join::{CommittedOpeningProof, JoinContext},
    join_schedule::Selection,
    params::{Level, ParameterSet, Queries, Schedule},
    wire::WhirOpeningProof,
};
use binary_jolt_arith::family::segments::MAX_LOG_ROWS;
use binary_jolt_arith::{Configuration, LOG_SHEET_COLUMNS, LOG_T_MAX, MAX_LOG_K_RAM};
use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum WireBoundError {
    #[error("wire bound counter overflow")]
    CounterOverflow,
    #[error("opening bytes exceed the schedule-derived bound")]
    OpeningWireCap,
    #[error("opening bytes fail the backend's allocation-free codec pass")]
    OpeningEncoding,
}

/// Exact positive-difficulty front-end nonce facts from the canonical plan.
/// Zero-bit phases, unprotected batching draws, transcript blocks, PCS phases and
/// backend nonces are outside this inventory; it is not a phase certificate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontEndNonceInventory {
    pub sites: usize,
    pub grinding_bits: usize,
    pub wire_bytes: usize,
}

impl FrontEndNonceInventory {
    // Committed Single, both straddles, both Keccak partitions, M, Xbigint
    // and both binary families. Each binary family adds a gather nonce and a record nonce.
    // Both straddles need value points. The last gather and slot mix share a nonce.
    // Order: physical phases, Outer, Slots, Cycles, Read, Image, Value, Bytecode,
    // Reduction, Columns. The last three variable limits are coupled by placement.
    pub(crate) const PEAK_PLAN_SITES: usize = {
        let t = LOG_T_MAX as usize;
        let columns = LOG_SHEET_COLUMNS + MAX_LOG_ROWS - t;
        18 + 39
            + 17
            + t
            + (MAX_LOG_K_RAM + t)
            + StaticGeometry::MAX_LOG_IMAGE_WORDS
            + t
            + 30
            + t
            + columns
    };

    // At joint exponent 29, each layer has 37 rounds, a product and a beta.
    // The two vectors and 6 + 4 + 6 final coordinates are outside those layers.
    // The longest P5 chain adds two rounds beyond the shared Keccak rounds.
    pub(crate) const PEAK_NATIVE_SITES: usize =
        KeccakRecordShape::GKR_DEPTH * (37 + 2) + 2 + 6 + 4 + 6 + 2;

    pub(crate) const MAX_WIRE_BYTES: u64 =
        match Self::word_bytes(Self::PEAK_PLAN_SITES + Self::PEAK_NATIVE_SITES) {
            Ok(bytes) => bytes as u64,
            Err(_) => panic!("frontend nonce budget overflows usize"),
        };

    const fn word_bytes(sites: usize) -> Result<usize, WireBoundError> {
        match sites.checked_mul(size_of::<u64>()) {
            Some(bytes) => Ok(bytes),
            None => Err(WireBoundError::CounterOverflow),
        }
    }

    pub(crate) fn native_bytes(events: usize, shared: usize) -> Result<u64, WireBoundError> {
        let sites = events
            .checked_add(shared)
            .ok_or(WireBoundError::CounterOverflow)?;
        count(Self::word_bytes(sites)?)
    }

    pub fn from_plan(plan: &PhaseTable) -> Result<Self, WireBoundError> {
        let mut inventory = Self::default();
        for (_, bits) in plan.nonce_sites() {
            inventory.sites = inventory
                .sites
                .checked_add(1)
                .ok_or(WireBoundError::CounterOverflow)?;
            inventory.grinding_bits = inventory
                .grinding_bits
                .checked_add(usize::from(bits.get()))
                .ok_or(WireBoundError::CounterOverflow)?;
        }
        inventory.wire_bytes = Self::word_bytes(inventory.sites)?;
        Ok(inventory)
    }
}

/// Maximum WHIR opening payload in the stream. Query positions determine the
/// number of leaves and siblings, including paths later rejected by authentication.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OpeningWireBound {
    pub bytes: u64,
    pub nonce_bytes: u64,
    pub field_elements: u64,
    pub leaf_bytes: u64,
    pub digests: u64,
    pub merkle_permutations: u64,
}

impl OpeningWireBound {
    /// The duplex absorbs field messages, roots and one word per positive grind.
    /// Merkle leaves and authentication paths are checked outside the transcript.
    pub fn transcript_bytes(&self, grinds: u64) -> Result<u64, WireBoundError> {
        let merkle = sum(self.leaf_bytes, product(32, self.digests)?)?;
        let messages = self
            .bytes
            .checked_sub(sum(merkle, self.nonce_bytes)?)
            .ok_or(WireBoundError::CounterOverflow)?;
        sum(messages, product(size_of::<u64>() as u64, grinds)?)
    }

    /// Charges fixed fields, positive nonce sites and at most `leaves * depth`
    /// siblings without inspecting or allocating proof-owned vectors.
    pub fn for_schedule(schedule: &Schedule) -> Result<Self, WireBoundError> {
        let mut bound = Self::default();
        bound.nonce(schedule.parameters().bridge_grind_bits)?;
        for (index, level) in schedule.levels().iter().enumerate() {
            let previous = index.checked_sub(1).and_then(|i| schedule.levels().get(i));
            bound.nonce(previous.and_then(|level| level.next_batch_grind_bits))?;
            bound.fields(product(
                count(level.kind.fold_form().slots())?,
                count(level.k)?,
            )?)?;
            for &bits in &level.fold_grind_bits {
                bound.nonce(bits)?;
            }
            bound.fields(count(level.overflow_len())?)?;
            if index + 1 == schedule.levels().len() {
                bound.fields(power_of_two(schedule.res())?)?;
            } else {
                bound.add_bytes(32)?;
                bound.fields(count(schedule.samples_after(index))?)?;
            }
            bound.nonce(level.grind_bits)?;
            bound.merkle(level, None)?;
        }
        for &bits in &schedule.parameters().closing_grind_bits {
            bound.fields(count(FoldForm::Scalar.slots())?)?;
            bound.nonce(bits)?;
        }
        Ok(bound)
    }

    /// Checks the cap and the real backend first pass before backend allocation.
    pub fn check_encoding(self, bytes: &[u8], schedule: &Schedule) -> Result<(), WireBoundError> {
        self.check_standalone(bytes, count(schedule.levels().len())?, 0)?;
        WhirOpeningProof::first_pass(bytes, schedule).ok_or(WireBoundError::OpeningEncoding)
    }

    // Standalone codecs still send two u32 Merkle counts per level and
    // one u32 length per nested section. Neither occurs in the proof stream.
    fn check_standalone(
        self,
        bytes: &[u8],
        levels: u64,
        sections: u64,
    ) -> Result<(), WireBoundError> {
        let framing = sum(product(8, levels)?, product(4, sections)?)?;
        if count(bytes.len())? > sum(self.bytes, framing)? {
            return Err(WireBoundError::OpeningWireCap);
        }
        Ok(())
    }

    fn add_bytes(&mut self, bytes: u64) -> Result<(), WireBoundError> {
        self.bytes = sum(self.bytes, bytes)?;
        Ok(())
    }

    fn fields(&mut self, fields: u64) -> Result<(), WireBoundError> {
        self.field_elements = sum(self.field_elements, fields)?;
        self.add_bytes(product(16, fields)?)
    }

    fn nonce(&mut self, bits: Option<GrindBits>) -> Result<(), WireBoundError> {
        let bytes = usize::from(bits.is_some()) * size_of::<u64>();
        self.nonce_bytes = sum(self.nonce_bytes, count(bytes)?)?;
        self.add_bytes(count(bytes)?)
    }

    fn merkle(&mut self, level: &Level, common: Option<usize>) -> Result<(), WireBoundError> {
        let positions = power_of_two(level.d)?;
        let leaves = match level.queries {
            Queries::All => positions,
            Queries::Count(queries) => {
                positions.min(common.map(count).transpose()?.unwrap_or(u64::from(queries)))
            }
        };
        let digests = match level.queries {
            Queries::All => 0,
            Queries::Count(_) => product(leaves, count(level.d)?)?,
        };
        let leaf_bytes = product(leaves, count(level.leaf_bytes)?)?;
        self.leaf_bytes = sum(self.leaf_bytes, leaf_bytes)?;
        self.digests = sum(self.digests, digests)?;
        self.add_bytes(sum(leaf_bytes, product(32, digests)?)?)?;
        let leaf_hashes = product(
            leaves,
            count(crate::hash_suite::digest_blocks(level.leaf_bytes))?,
        )?;
        let node_hashes = match level.queries {
            Queries::All => positions.saturating_sub(1),
            Queries::Count(_) => product(leaves, count(level.d)?)?,
        };
        self.merkle_permutations = sum(self.merkle_permutations, sum(leaf_hashes, node_hashes)?)?;
        Ok(())
    }

    fn append(&mut self, other: Self) -> Result<(), WireBoundError> {
        self.bytes = sum(self.bytes, other.bytes)?;
        self.nonce_bytes = sum(self.nonce_bytes, other.nonce_bytes)?;
        self.field_elements = sum(self.field_elements, other.field_elements)?;
        self.leaf_bytes = sum(self.leaf_bytes, other.leaf_bytes)?;
        self.digests = sum(self.digests, other.digests)?;
        self.merkle_permutations = sum(self.merkle_permutations, other.merkle_permutations)?;
        Ok(())
    }
}

/// Backend stream bounds. Both byte counts exclude length words and parameter
/// markers. The admitted row and the verifier schedule determine the layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendWireBound {
    pub framed_commitment_bytes: u64,
    pub framed_opening_bytes: u64,
    pub opening: OpeningWireBound,
}

impl BackendWireBound {
    /// The bound of the public trace schedule.
    pub fn public(
        geometry: BitsGeometry,
        parameters: ParameterSet,
    ) -> Result<Self, WireBoundError> {
        let schedule = Schedule::public_trace(geometry, parameters)
            .map_err(|_| WireBoundError::OpeningEncoding)?;
        Self::for_public_schedule(&schedule, parameters)
    }

    pub(crate) fn for_public_schedule(
        schedule: &Schedule,
        _parameters: ParameterSet,
    ) -> Result<Self, WireBoundError> {
        Self::assemble(
            schedule.commit_samples(),
            OpeningWireBound::for_schedule(schedule)?,
        )
    }

    /// The bound of the committed opening `context` selects
    /// ([`Selection::committed`]).
    pub fn committed(
        context: JoinContext,
        _configuration: Configuration,
    ) -> Result<Self, WireBoundError> {
        let (selection, trace) =
            Selection::committed(context).map_err(|_| WireBoundError::OpeningEncoding)?;
        Self::committed_selected(context, selection, trace)
    }

    pub(crate) fn committed_selected(
        context: JoinContext,
        selection: Selection,
        trace: Schedule,
    ) -> Result<Self, WireBoundError> {
        let statics = Schedule::static_opening(context.static_geometry)
            .map_err(|_| WireBoundError::OpeningEncoding)?;
        let mut bound = OpeningWireBound::default();
        match selection {
            Selection::TwoRecursions => {
                bound.append(OpeningWireBound::for_schedule(&trace)?)?;
                bound.append(OpeningWireBound::for_schedule(&statics.into_body())?)?;
            }
            Selection::Join(join) => {
                bound.nonce(join.bridge)?;
                Self::prefix(&mut bound, &trace, join.trace_count)?;
                Self::prefix(&mut bound, &statics, join.static_count)?;
                bound.add_bytes(32)?;
                bound.fields(count(join.tail.commit_samples())?)?;
                bound.nonce(join.gq)?;
                let trace_entrance = join
                    .trace_count
                    .checked_sub(1)
                    .and_then(|i| trace.levels().get(i))
                    .ok_or(WireBoundError::OpeningEncoding)?;
                let static_entrance = join
                    .static_count
                    .checked_sub(1)
                    .and_then(|i| statics.levels().get(i))
                    .ok_or(WireBoundError::OpeningEncoding)?;
                bound.merkle(trace_entrance, Some(join.query_count))?;
                bound.merkle(static_entrance, Some(join.query_count))?;
                bound.nonce(join.gb)?;
                bound.append(OpeningWireBound::for_schedule(&join.tail)?)?;
            }
        }
        // The commitment carries the commit samples of the level 0 it is
        // opened at.
        Self::assemble(trace.commit_samples(), bound)
    }

    fn prefix(
        bound: &mut OpeningWireBound,
        schedule: &Schedule,
        levels: usize,
    ) -> Result<(), WireBoundError> {
        if levels == 0 || levels > schedule.levels().len() {
            return Err(WireBoundError::OpeningEncoding);
        }
        for (index, level) in schedule.levels().iter().take(levels).enumerate() {
            bound.nonce(
                index
                    .checked_sub(1)
                    .and_then(|i| schedule.levels().get(i))
                    .and_then(|level| level.next_batch_grind_bits),
            )?;
            for &bits in &level.fold_grind_bits {
                bound.fields(count(level.kind.fold_form().slots())?)?;
                bound.nonce(bits)?;
            }
            bound.fields(count(level.overflow_len())?)?;
            if index + 1 < levels {
                bound.add_bytes(32)?;
                bound.fields(count(schedule.samples_after(index))?)?;
                bound.nonce(level.grind_bits)?;
                bound.merkle(level, None)?;
            }
        }
        Ok(())
    }

    fn assemble(commit_samples: usize, opening: OpeningWireBound) -> Result<Self, WireBoundError> {
        Ok(Self {
            framed_commitment_bytes: sum(32, product(16, count(commit_samples)?)?)?,
            framed_opening_bytes: opening.bytes,
            opening,
        })
    }

    /// Checks every committed wrapper section before proof-owned allocation.
    pub fn check_committed(
        &self,
        bytes: &[u8],
        context: JoinContext,
        _configuration: Configuration,
    ) -> Result<(), WireBoundError> {
        let (selection, trace) =
            Selection::committed(context).map_err(|_| WireBoundError::OpeningEncoding)?;
        let (levels, sections) = match selection {
            Selection::TwoRecursions => {
                let statics = Schedule::static_opening(context.static_geometry)
                    .map_err(|_| WireBoundError::OpeningEncoding)?;
                (
                    sum(count(trace.levels().len())?, count(statics.levels().len())?)?,
                    2,
                )
            }
            Selection::Join(join) => (
                sum(
                    sum(count(join.trace_count)?, count(join.static_count)?)?,
                    count(join.tail.levels().len())?,
                )?,
                1,
            ),
        };
        self.opening.check_standalone(bytes, levels, sections)?;
        CommittedOpeningProof::first_pass(bytes, context).ok_or(WireBoundError::OpeningEncoding)
    }
}

fn count(value: usize) -> Result<u64, WireBoundError> {
    u64::try_from(value).map_err(|_| WireBoundError::CounterOverflow)
}

fn sum(left: u64, right: u64) -> Result<u64, WireBoundError> {
    left.checked_add(right)
        .ok_or(WireBoundError::CounterOverflow)
}

fn product(left: u64, right: u64) -> Result<u64, WireBoundError> {
    left.checked_mul(right)
        .ok_or(WireBoundError::CounterOverflow)
}

fn power_of_two(bits: usize) -> Result<u64, WireBoundError> {
    u32::try_from(bits)
        .ok()
        .and_then(|bits| 1u64.checked_shl(bits))
        .ok_or(WireBoundError::CounterOverflow)
}

#[cfg(test)]
pub(crate) mod tests;
