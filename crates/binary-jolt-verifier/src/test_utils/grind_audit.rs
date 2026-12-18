//! Records the verifier's squeeze phases without changing its duplex effects.

use std::{collections::BTreeMap, error::Error};

use binary_jolt_integer::Residue;
use binary_jolt_keccak::{
    event_schedule_with_ticks, Action, ChallengeRow, Event as KeccakEvent, EventSchedule,
};
pub use binary_jolt_keccak::{Phase as KeccakPhase, MAX_PRODUCT_DRAWS};
use jolt_field::{CanonicalBytes, F128};
use jolt_transcript::{
    grind_bits_for_loss, ChallengeCodec, ChallengeSetSize, FieldTranscript, RecordedDraw,
    RecordedGrind, TranscriptEvent, SECURITY_BITS, WORD_BYTES,
};

use crate::{
    bitz::{
        bridge::{certificate::PointerCertificate, records::RecordRelation},
        exponent::{
            batch::{Batch, ARITY},
            claims::planned_claim_tables,
        },
        piop::{IntegerLayout, INNER_DEGREE, OUTER_DEGREE},
        plan::{FqSites, Levels, PrimeSource, BIGINT_CLASSES},
    },
    chains::Chains,
    commitment::{BitsCommitmentScheme, BitsGeometry},
    continuation::{Role, CHUNK_SEAL_FIELDS},
    error::ProofDecodeError,
    grinding::{
        phase, phase_bits, register_read_coefficients, BitzSite, ChallengeGroup, Coordinates,
        GrindBits, GroupKind, PhaseGroups, PhasePrice, PhaseSite, PhaseTable, PlanEntry, PricedRow,
        RoundBatch, RowSite,
    },
    hosting::Hosting,
    preprocessing::VerifierPreprocessing,
    proof::LinkPresence,
    stages::link::{keccak::Routing, pointer::MirrorCoefficients},
    stages::reduce::cycles::columns::{round_count as column_rounds, COLUMNS_DEGREE, PARTIALS},
    stages::router::cycles::ports::PortLinks,
    stages::router::cycles::straddle::StraddleDraws,
    stages::{
        hosted::HostSchedule,
        memory::{bytecode::MemoryBytecodeBatchSumchecks, read::ports::RamPortPlan},
    },
    statement::{CheckedInputs, Statement},
    test_utils::transcript_inventory::{outer_terminal, replay_prime_query, DuplexEventInventory},
    transcript::{BinaryJoltTranscript, RecordedTranscript},
    whir::params::ParameterSet,
};
use binary_jolt_arith::{
    family::pointer::Pointer,
    integer::MOpcode,
    keccak::{KeccakNative, KeccakPartition},
    Addon, Configuration, Layout,
};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_transcript::LANE_RATE_BYTES;

mod classify;
use classify::{classify_prime, split_phases};
mod exponent;
use exponent::projected_port_plan;
pub use exponent::{
    binary_bridge_phases, column_phases, exponent_geometry, fq_duplex_bound, project_straddle,
    retained_link_phase, retained_port_links, visit_exponent_phases, ProjectedStraddle,
};
mod keccak;
use keccak::{classify_keccak, keccak_rows, visit_keccak_routing};
mod native;
use native::classify_native;
#[cfg(test)]
use native::m_record_batches;
pub use native::{
    hosted_cycle_phases, m_bridge_schedules, m_pointer_ceiling, native_read_phases,
    visit_sparse_domain, BytecodeBatch,
};
mod observed;
pub(crate) use observed::record_memory;
pub use observed::{
    check_phase_table, record, record_with_inventory, record_with_prover,
    record_with_prover_inventory, Audit,
};
mod columns;
mod coverage;
pub mod projection;
pub use coverage::check_realized_rows;
mod whir_schedule;
pub use crate::bitz::sparse::SparseRankCosts;
pub use whir_schedule::{
    committed_windows, whir_duplex_squeezes, whir_single_duplex_squeezes, WhirSqueezes,
};

use crate::proof::BytecodeAddressValues;
use columns::column_groups;
use projection::{AddressOccupancy, MemoryIngress, PricedEvent};
use whir_schedule::WhirSchedule;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Point,
    PointWithDegree(u64),
    Linear,
    ColumnPoint,
    Round(u64),
    WhirPositions,
    WhirFold,
    WhirOutOfDomain,
    WhirLambda,
    WhirGamma,
    WhirBridge,
    PrimeSampler,
}

#[derive(Clone, Copy, Debug)]
pub struct Group {
    pub kind: Kind,
    pub elements: usize,
    pub component: usize,
    /// Whether this group belongs to the phase table entry. Independent
    /// coefficients sometimes share the same squeeze run.
    modeled: bool,
}

#[derive(Clone, Debug)]
pub struct Phase {
    pub name: &'static str,
    pub groups: Vec<Group>,
    /// Bits charged for a nonce at this logical site.
    pub bits: u32,
    pub loss: PhaseLoss,
    pub squeeze: SqueezeCount,
}

#[derive(Clone, Debug)]
pub enum PhaseLoss {
    Algebraic {
        price: Price,
    },
    Whir {
        site: String,
    },
    IntegerPrime {
        source: PrimeSource,
        defect_bits: u32,
    },
}

#[derive(Clone, Debug)]
pub struct Price {
    pub loss: u64,
    pub required_bits: u32,
}

#[derive(Clone, Debug, Default)]
pub struct SqueezeCount {
    pub coordinates: usize,
    pub bytes: usize,
    pub grind_check_bytes: usize,
    /// The nonce protects the entire physical run, including later sites.
    pub protection_bits: u32,
}

#[derive(Default)]
struct SqueezePhase<'a> {
    draws: Vec<&'a RecordedDraw>,
    raw_bytes: Vec<usize>,
    bits: u32,
    inherited_bits: u32,
    last_absorb_len: usize,
}

impl SqueezePhase<'_> {
    fn is_empty(&self) -> bool {
        self.draws.is_empty() && self.raw_bytes.is_empty()
    }

    fn inventory(&self, bytes_per_field: usize) -> SqueezeCount {
        let coordinates = self.draws.iter().map(|draw| draw.fields).sum();
        SqueezeCount {
            coordinates,
            bytes: coordinates * bytes_per_field + self.raw_bytes.iter().sum::<usize>(),
            grind_check_bytes: if self.bits == 0 { 0 } else { WORD_BYTES },
            protection_bits: self.bits.max(self.inherited_bits),
        }
    }

    fn single_field_draw(&self) -> Result<usize, Box<dyn Error>> {
        match (self.draws.as_slice(), self.raw_bytes.as_slice()) {
            ([draw], []) => Ok(draw.fields),
            _ => Err("expected a single field draw".into()),
        }
    }
}

fn group(kind: Kind, elements: usize, component: usize) -> Group {
    Group {
        kind,
        elements,
        component,
        modeled: true,
    }
}

/// A group drawn at a site the phase table does not model yet.
fn unmodeled(kind: Kind, elements: usize, component: usize) -> Group {
    Group {
        modeled: false,
        ..group(kind, elements, component)
    }
}

fn layout_phase(
    name: &'static str,
    groups: Vec<Group>,
    bits: u32,
    field: ChallengeSetSize,
) -> Result<Phase, Box<dyn Error>> {
    let groups: Vec<_> = groups
        .into_iter()
        .filter(|group| group.elements != 0)
        .collect();
    let price = component_price(&groups, field)?;
    Ok(Phase {
        name,
        groups,
        bits,
        loss: PhaseLoss::Algebraic { price },
        squeeze: SqueezeCount::default(),
    })
}

fn component_price(groups: &[Group], field: ChallengeSetSize) -> Result<Price, Box<dyn Error>> {
    let mut components = BTreeMap::<usize, u64>::new();
    for group in groups {
        let loss = match group.kind {
            Kind::Point => u64::try_from(group.elements)?,
            Kind::Linear | Kind::ColumnPoint => 1,
            Kind::PointWithDegree(degree) | Kind::Round(degree) => degree,
            Kind::WhirPositions
            | Kind::WhirFold
            | Kind::WhirOutOfDomain
            | Kind::WhirLambda
            | Kind::WhirGamma
            | Kind::WhirBridge
            | Kind::PrimeSampler => return Err("missing specialized loss".into()),
        };
        let component = components.entry(group.component).or_default();
        *component = component
            .checked_add(loss)
            .ok_or("component loss overflow")?;
    }
    let loss = components
        .into_values()
        .max()
        .ok_or("no challenge groups")?;
    let required_bits = grind_bits_for_loss(loss, field, SECURITY_BITS)?;
    Ok(Price {
        loss,
        required_bits,
    })
}

/// The price and duplex inventory of a binary-field phase.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BinaryPhase {
    pub loss: u64,
    pub bits: u32,
    pub absorbed_blocks: usize,
    pub squeezed_blocks: usize,
}

impl BinaryPhase {
    fn bytecode_mixing(fixed: usize, hosted: usize, integer: bool) -> (Self, usize) {
        let coefficients = fixed + hosted + usize::from(integer);
        (Self::scheduled(1, 0, coefficients, 0), coefficients)
    }

    fn bytecode_endpoints(fixed: usize, hosted: usize, integer: usize) -> Self {
        Self::scheduled(0, 0, 0, fixed + hosted + integer)
    }

    pub fn round(degree: usize) -> Result<Self, Box<dyn Error>> {
        let bits = phase_bits(degree as u64)?.map_or(0, |bits| u32::from(bits.get()));
        Ok(Self::scheduled_round(degree, bits))
    }

    fn scheduled_round(degree: usize, bits: u32) -> Self {
        let message_blocks = (degree * F128::NUM_BYTES).div_ceil(LANE_RATE_BYTES);
        Self::scheduled(degree as u64, bits, 1, message_blocks)
    }

    pub(crate) fn new(
        loss: u64,
        draws: usize,
        absorbed_fields: usize,
    ) -> Result<Self, Box<dyn Error>> {
        let bits = phase_bits(loss)?.map_or(0, |bits| u32::from(bits.get()));
        Ok(Self::scheduled(loss, bits, draws, absorbed_fields))
    }

    pub(crate) fn from_entry(
        entry: &PlanEntry,
        extra_draws: usize,
        absorbed_fields: usize,
    ) -> Option<Self> {
        let (_, groups, bits) = entry.physical_phase()?;
        Some(Self::from_groups(
            &groups,
            bits,
            extra_draws,
            absorbed_fields,
        ))
    }

    fn from_groups(
        groups: &[ChallengeGroup],
        bits: Option<GrindBits>,
        extra_draws: usize,
        absorbed_fields: usize,
    ) -> Self {
        let draws = phase::elements(groups) + extra_draws;
        Self::scheduled(
            if draws == 0 { 0 } else { phase::loss(groups) },
            bits.map_or(0, |bits| u32::from(bits.get())),
            draws,
            absorbed_fields,
        )
    }

    /// Price and duplex blocks under a selected schedule's checked bits.
    pub fn scheduled(loss: u64, bits: u32, draws: usize, absorbed_fields: usize) -> Self {
        let has_nonce = usize::from(bits != 0);
        Self {
            loss,
            bits,
            absorbed_blocks: absorbed_fields + has_nonce,
            squeezed_blocks: (draws * F128::NUM_BYTES + has_nonce * WORD_BYTES)
                .div_ceil(LANE_RATE_BYTES),
        }
    }
}

fn add_link_groups<S: BitsCommitmentScheme>(
    groups: &mut Vec<Group>,
    widths: &[usize],
    checked: &CheckedInputs<'_, S>,
) -> Result<(), Box<dyn Error>> {
    let mut component = 0;
    for link in &checked.port_links().flags {
        groups.extend([
            group(Kind::Linear, link.ports.len() + 3, component),
            group(Kind::Point, link.record_bits, component),
        ]);
        component += 1;
    }
    for link in &checked.port_links().classes {
        groups.extend([
            group(Kind::Point, link.record_bits, component),
            group(Kind::Linear, link.registers.len() + 1, component),
        ]);
        component += 1;
    }
    // The record point of a one-record family has no coordinate and leaves
    // no draw, so the widths come from the descriptor `StraddleDraws` reads.
    for records in checked.families().straddle_records().into_iter().flatten() {
        groups.extend([
            group(Kind::Linear, 2, component),
            group(Kind::Point, records, component),
        ]);
        component += 1;
    }
    if !groups
        .iter()
        .map(|group| group.elements)
        .filter(|&len| len != 0)
        .eq(widths.iter().copied())
    {
        return Err("port and straddle link draws disagree with the descriptor".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;
