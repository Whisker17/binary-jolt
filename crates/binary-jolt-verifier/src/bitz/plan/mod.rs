//! The BitZ planner of `docs/book/src/protocol/bitz.md`: prover and verifier derive
//! every BitZ size, prime source, grind, level schedule and auxiliary rate from the public
//! integer shape with [`plan`]. Every decision is exact integer or rational arithmetic; the
//! transcendental sampler and prime-count constants are generated into `tables.rs`.
//!
//! The rules P1-P8 live in: P1 `layout`, P2 and P7 here, P3 and P4 `prime`, P5 `schedule`, P6
//! `aux`, P8 `late`. `frontend` counts the integer PIOP verifier's Fq multiplications that P5
//! prices. `geometry` owns the level and product-tree shapes that P5 prices and the
//! exponent prover and verifier iterate. The reference planner
//! `scripts/binary_jolt_bitz_planner.py` is the oracle of the frozen vectors that `tests`
//! replays.

mod arith;
mod aux;
mod catalog;
mod frontend;
mod geometry;
mod late;
mod layout;
mod prime;
mod sampler;
mod schedule;
mod tables;
#[cfg(test)]
mod tests;
mod version;

use serde::{Deserialize, Serialize};

pub use arith::Ratio;
pub use aux::{AuxRoot, ExpectedBytes};
pub use catalog::{ClassDescriptor, IntegerClass, BIGINT_CLASSES};
pub use geometry::{
    AuxLayout, AuxTable, Layer, Level, Levels, TreeShape, LOG_N_LIMIT, PARTIAL_ROW_LOG, R_LOG_LIMIT,
};
pub use late::{Placement, SparseDims};
pub use layout::{Layout, Part, Rectangle};
pub use prime::{FqGrind, FqSites, PrimeSource};
#[cfg(feature = "test-utils")]
pub use schedule::domain_level_chains;
pub(crate) use schedule::BigintFrontier;
pub use schedule::Schedule;
#[cfg(feature = "fixture-generation")]
pub use schedule::{render_frontier, vector_frontiers};
#[cfg(all(test, feature = "test-utils"))]
pub(crate) use version::BIGINT_LAYOUT_SEARCHES;
pub(crate) use version::SQUEEZE_BYTES;
pub use version::{
    BitzConfiguration, BitzVersion, SamplerVersion, Weight, WorkWeights, BUDGETED_PRIME_RAW_DRAWS,
    MAX_PRIME_CANDIDATES, MAX_PRIME_PHASE_BLOCKS,
};

use crate::bitz::bigint::BigintPlacement;
use crate::bitz::bridge::weights::TableBits;
use crate::bitz::piop::{catalog_counts, BigintCounts, RecordCounts};
use crate::statement::LOG_T_MAX;
use binary_jolt_arith::family::pointer::{Pointer, PointerError};
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::{MOpcode, RecordLayout};
use geometry::P1_LOG_N_LIMIT;
use layout::Present;
use schedule::ScheduleRequest;
use thiserror::Error;

/// Planner failures. Every one is a public-boundary rejection: prover and verifier fail alike.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum PlanError {
    #[error("invalid BitZ planner version: {0}")]
    InvalidVersion(&'static str),
    #[error("BitZ version differs from the canonical frontier pricing model")]
    FrontierVersion,
    #[error("invalid BitZ schedule geometry")]
    ScheduleGeometry,
    #[error("log_T must be positive, got {0}")]
    TraceLength(u8),
    #[error("Xbigint records require supported classes with at most one record per cycle")]
    BigintRecordShape,
    #[error("the BitZ layout needs 2^{needed} logical bits, above the version limit 2^{limit}")]
    LayoutTooLarge { needed: u8, limit: u8 },
    #[error("no BitZ schedule meets the version's work, grind and auxiliary-symbol caps")]
    NoSchedule,
    #[error("no auxiliary closing row for rate 2^-{rate_log} at t = {t}")]
    MissingClosingRow { rate_log: u8, t: u8 },
    #[error("q lies outside the planned prime source")]
    PrimeOutsideSource,
    #[error("P7 pointer layout: {0}")]
    Pointer(PointerError),
    #[error("planner integer arithmetic overflow or generated-table range exceeded")]
    Overflow,
    /// An executable catalogue class with an unsupported P1 rectangle.
    #[error("the catalog has no W(r) plan for the P1 rectangle of {0:?}")]
    Catalog(IntegerClass),
    #[error("trace exponent {log_T} exceeds the maximum of {LOG_T_MAX}")]
    TraceExponentTooLarge { log_T: u8 },
}

/// The public input: the declared capacity of each catalog class (zero when absent, indexed in
/// [`IntegerClass::ALL`] order) and the trace length exponent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerShape {
    pub counts: [u64; IntegerClass::COUNT],
    pub log_T: u8,
}

impl IntegerShape {
    /// Catalogue shape selected by the secp256k1 MULMOD fixture's count grammar.
    pub fn secp256k1_mulmod(records: u64, log_T: u8) -> Self {
        Self {
            counts: IntegerClass::ALL.map(|class| {
                if class == IntegerClass::Secp256k1MulMod {
                    records
                } else {
                    0
                }
            }),
            log_T,
        }
    }
}

/// Every BitZ size and decision of one proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BitzPlan {
    pub layout: Layout,
    /// The record exponent of the selected layout.
    pub log_records: u8,
    /// P2: `D = max_c D_c`.
    pub defect_bits: u32,
    pub fq_rows: u64,
    /// The Fq multiplications of the integer PIOP verifier.
    pub fq_multiplications: u64,
    /// Whether the joint draw carries guards: more Fq rows than present classes.
    pub guards: bool,
    pub schedule: Schedule,
    /// The largest P7 chunk count across the present families, if any.
    pub pointer_chunks: Option<u8>,
    /// P7: committed advice and pointer bits over all reserved records.
    pub committed_bits: u128,
    /// P8: the late sparse batch, `None` without comparison or decoder classes. P5 priced it.
    pub late: Option<Placement>,
    /// The common logical row width exponent for a shared-record layout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shared_width: Option<u8>,
}

/// Plans the BitZ section of a proof. Returns `Ok(None)` when no class is present and
/// [`PlanError::NoSchedule`] when no schedule meets the version's caps.
/// The planner returns [`PlanError::FrontierVersion`] if the execution settings differ from
/// the canonical frontier's pricing model, including for an empty family.
pub fn plan(shape: &IntegerShape, version: &BitzVersion) -> Result<Option<BitzPlan>, PlanError> {
    plan_selected(
        || present_for(shape, version),
        shape.log_T,
        version,
        None,
        ScheduleRequest::plan,
    )
}

/// Plans the opcode-count envelope, whose catalogue has no bigint records. Its pointer
/// fields are the P7 estimate until [`BitzPlan::with_admitted_pointer`] rebinds them.
pub(super) fn plan_m(
    shape: &IntegerShape,
    version: &BitzVersion,
) -> Result<Option<BitzPlan>, PlanError> {
    if shape
        .counts
        .get(MOpcode::ALL.len()..)
        .is_some_and(|counts| counts.iter().any(|&count| count != 0))
    {
        return Err(PlanError::BigintRecordShape);
    }
    plan(shape, version)
}

impl BitzPlan {
    pub(crate) fn shared_log_records(&self) -> Option<u8> {
        self.shared_width.map(|_| self.log_records)
    }

    /// Replaces the P7 estimate with the pointer unified admission selected. Callers
    /// without native geometry keep the estimate; schedule selection never reads it.
    pub(crate) fn with_admitted_pointer(
        self,
        placement: &RecordPlacement,
        bigint: Option<&BigintPlacement>,
    ) -> Result<Self, PlanError> {
        let pointer_chunks = placement
            .pointer()
            .map(|pointer| u8::try_from(pointer.widths().len()))
            .transpose()
            .map_err(|_| PlanError::Overflow)?;
        let indicators = placement.pointer().map_or(0, Pointer::committed_bits);
        let mut committed_bits = 0;
        for (op, capacity) in present_classes(MOpcode::ALL, placement.capacities()) {
            committed_bits = charge_records(
                committed_bits,
                capacity,
                IntegerClass::of_opcode(op).descriptor().advice_bits,
                indicators,
            )?;
        }
        for class in bigint.into_iter().flat_map(BigintPlacement::classes) {
            let catalog = IntegerClass::BIGINT
                .get(class.ordinal())
                .ok_or(PlanError::BigintRecordShape)?;
            let pointer = class.pointer().ok_or(PlanError::BigintRecordShape)?;
            committed_bits = charge_records(
                committed_bits,
                class.capacity(),
                catalog.descriptor().advice_bits,
                pointer.pointer().committed_bits(),
            )?;
        }
        Ok(Self {
            pointer_chunks,
            committed_bits,
            ..self
        })
    }
}

pub(crate) fn present_classes<'a, T: 'a>(
    classes: impl IntoIterator<Item = T> + 'a,
    counts: &'a [u64],
) -> impl Iterator<Item = (T, u64)> + 'a {
    classes
        .into_iter()
        .zip(counts.iter().copied())
        .filter(|&(_, live)| live != 0)
}

/// Selects the arithmetic layout from the enabled Xbigint and M record counts.
pub fn plan_bigint_records(
    m_counts: &RecordCounts,
    bigint_counts: &BigintCounts,
    log_T: u8,
) -> Result<Option<BitzPlan>, PlanError> {
    plan_bigint_with_frontier(m_counts, bigint_counts, log_T, None)
}

pub(crate) fn plan_bigint_with_frontier(
    m_counts: &RecordCounts,
    bigint_counts: &BigintCounts,
    log_T: u8,
    prepared: Option<(&mut BigintFrontier, &Pointer)>,
) -> Result<Option<BitzPlan>, PlanError> {
    check_trace_length(log_T)?;
    let version = &BitzVersion::XBIGINT;
    version.check_execution_model()?;
    let mut present = Present::all(&catalog_counts(m_counts))?;
    for (class, count) in present_classes(IntegerClass::BIGINT, bigint_counts) {
        if count > 1u64 << log_T {
            return Err(PlanError::BigintRecordShape);
        }
        present.push(Present::bigint(class, count)?);
    }
    match prepared {
        Some((frontier, pointer)) => plan_present_with(
            &present,
            log_T,
            version,
            Some(pointer),
            Some(frontier),
            ScheduleRequest::plan,
        ),
        None => plan_present(&present, log_T, version, None, ScheduleRequest::plan),
    }
}

fn plan_selected(
    present: impl FnOnce() -> Result<Vec<Present>, PlanError>,
    log_T: u8,
    version: &BitzVersion,
    pointer: Option<&Pointer>,
    select: impl FnMut(&ScheduleRequest, &BitzVersion) -> Result<Option<Schedule>, PlanError>,
) -> Result<Option<BitzPlan>, PlanError> {
    check_trace_length(log_T)?;
    version.check_execution_model()?;
    let present = present()?;
    let primary = plan_present(&present, log_T, version, pointer, select);
    match primary {
        Err(primary @ PlanError::NoSchedule) if !version.includes_xbigint() => {
            plan_shared(&present, log_T, version)?.map_or(Err(primary), |plan| Ok(Some(plan)))
        }
        result => result,
    }
}

pub(crate) fn check_generated_schedule(
    version: &BitzVersion,
    log_N: Option<u8>,
) -> Result<(), PlanError> {
    version.check_execution_model()?;
    if let Some(log_N) = log_N {
        check_schedule_exponent(log_N)?;
    }
    Ok(())
}

pub(crate) fn check_schedule_exponent(log_N: u8) -> Result<(), PlanError> {
    if (1..=P1_LOG_N_LIMIT).contains(&log_N) {
        Ok(())
    } else {
        Err(PlanError::ScheduleGeometry)
    }
}

#[cfg(test)]
pub(super) fn model_plan(
    shape: &IntegerShape,
    version: &BitzVersion,
) -> Result<Option<BitzPlan>, PlanError> {
    check_trace_length(shape.log_T)?;
    version.check()?;
    plan_with(shape, version, ScheduleRequest::model_plan)
}

#[cfg(test)]
fn plan_with(
    shape: &IntegerShape,
    version: &BitzVersion,
    select: impl FnMut(&ScheduleRequest, &BitzVersion) -> Result<Option<Schedule>, PlanError>,
) -> Result<Option<BitzPlan>, PlanError> {
    let present = present_for(shape, version)?;
    plan_present(&present, shape.log_T, version, None, select)
}

fn check_trace_length(log_T: u8) -> Result<(), PlanError> {
    if log_T > LOG_T_MAX {
        return Err(PlanError::TraceExponentTooLarge { log_T });
    }
    if log_T == 0 {
        return Err(PlanError::TraceLength(log_T));
    }
    Ok(())
}

fn present_for(shape: &IntegerShape, version: &BitzVersion) -> Result<Vec<Present>, PlanError> {
    let mut present = Present::all(&shape.counts)?;
    if version.includes_xbigint() && !present.is_empty() {
        let [record] = present.as_mut_slice() else {
            return Err(PlanError::BigintRecordShape);
        };
        if record.class != IntegerClass::Secp256k1MulMod || record.cap > 1u64 << shape.log_T {
            return Err(PlanError::BigintRecordShape);
        }
        *record = Present::bigint(record.class, record.cap)?;
    }
    Ok(present)
}

fn plan_present(
    present: &[Present],
    log_T: u8,
    version: &BitzVersion,
    pointer: Option<&Pointer>,
    select: impl FnMut(&ScheduleRequest, &BitzVersion) -> Result<Option<Schedule>, PlanError>,
) -> Result<Option<BitzPlan>, PlanError> {
    plan_present_with(present, log_T, version, pointer, None, select)
}

fn plan_present_with(
    present: &[Present],
    log_T: u8,
    version: &BitzVersion,
    pointer: Option<&Pointer>,
    mut frontier: Option<&mut BigintFrontier>,
    mut select: impl FnMut(&ScheduleRequest, &BitzVersion) -> Result<Option<Schedule>, PlanError>,
) -> Result<Option<BitzPlan>, PlanError> {
    if present.is_empty() {
        return Ok(None);
    }
    let layout = Layout::new(present)?;
    if layout.log_N > version.log_n_max {
        return Err(PlanError::LayoutTooLarge {
            needed: layout.log_N,
            limit: version.log_n_max,
        });
    }
    let total_cap = present
        .iter()
        .try_fold(0u64, |acc, p| acc.checked_add(p.cap))
        .and_then(u64::checked_next_power_of_two)
        .ok_or(PlanError::Overflow)?;
    let fq_rows: u64 = present
        .iter()
        .map(|p| u64::from(p.descriptor.fq_rows))
        .sum();
    let guards = fq_rows > present.len() as u64;
    let log_records = total_cap.trailing_zeros() as u8;
    let fq_multiplications =
        frontend::multiplications(present, &layout, log_records, version.includes_xbigint())?;
    let request = ScheduleRequest {
        log_N: layout.log_N,
        defect_bits: present
            .iter()
            .map(|p| p.descriptor.defect_bits)
            .max()
            .unwrap_or(0),
        log_records,
        fq_rows,
        fq_multiplications,
        late: Placement::of(present),
        guards,
    };
    let schedule = match frontier.as_deref_mut() {
        Some(priced) => priced.schedule_for(&request)?,
        None => select(&request, version)?,
    };
    let Some(schedule) = schedule else {
        return Err(PlanError::NoSchedule);
    };
    let (pointer_chunks, committed_bits) = match frontier {
        Some(priced) => {
            let widest = present
                .iter()
                .filter(|p| p.class.is_m())
                .map(|p| p.descriptor.advice_bits)
                .max();
            let m = widest.map(|w| priced.m_pointer(log_T, w)).transpose()?;
            pointers_from_m(present, log_T, version, m, pointer)?
        }
        None => pointers(present, log_T, version, pointer)?,
    };
    Ok(Some(BitzPlan {
        layout,
        log_records: request.log_records,
        defect_bits: request.defect_bits,
        fq_rows,
        fq_multiplications,
        guards,
        schedule,
        pointer_chunks,
        committed_bits,
        late: request.late,
        shared_width: None,
    }))
}

fn plan_shared(
    present: &[Present],
    log_T: u8,
    version: &BitzVersion,
) -> Result<Option<BitzPlan>, PlanError> {
    if present.iter().any(|p| !p.class.is_m()) {
        return Ok(None);
    }
    let reserved = present
        .iter()
        .try_fold(0u64, |acc, p| acc.checked_add(p.cap))
        .ok_or(PlanError::Overflow)?;
    // Only executable opcode censuses can trigger the fallback. The component
    // planner also prices standalone, possibly overfull test shapes.
    if reserved == 0 || u128::from(reserved) > 1u128 << log_T {
        return Ok(None);
    }
    let log_records = reserved
        .checked_next_power_of_two()
        .ok_or(PlanError::Overflow)?
        .trailing_zeros() as u8;
    let width = present
        .iter()
        .map(|p| p.descriptor.logical_bits)
        .max()
        .ok_or(PlanError::Overflow)?;
    let shared_width = width
        .checked_next_power_of_two()
        .ok_or(PlanError::Overflow)?
        .trailing_zeros() as u8;
    let log_N = log_records + shared_width;
    if log_records > 28 || log_N > version.log_n_max {
        return Ok(None);
    }
    let max_low_rows = version.r_log_cap.min(log_N).saturating_sub(shared_width);
    // One table per source and no more than 2,048 fields even at the largest
    // candidate first row. The shift kernel needs at most five local low bits.
    if max_low_rows > 5
        || present.iter().any(|p| {
            let low = u32::from(max_low_rows).min(p.cap.ilog2());
            TableBits::Word.width() << low > 2048
        })
    {
        return Ok(None);
    }
    let fq_rows = present
        .iter()
        .map(|p| u64::from(p.descriptor.fq_rows))
        .sum();
    let fq_multiplications = frontend::shared_multiplications(present, shared_width, log_records)?;
    let request = ScheduleRequest {
        log_N,
        defect_bits: present
            .iter()
            .map(|p| p.descriptor.defect_bits)
            .max()
            .ok_or(PlanError::Overflow)?,
        log_records,
        fq_rows,
        fq_multiplications,
        late: Placement::of(present),
        guards: fq_rows > present.len() as u64,
    };
    let Some(schedule) = request.plan(version)? else {
        return Ok(None);
    };
    let (pointer_chunks, committed_bits) = pointers(present, log_T, version, None)?;
    Ok(Some(BitzPlan {
        layout: Layout {
            log_N,
            rectangles: Vec::new(),
        },
        log_records,
        defect_bits: request.defect_bits,
        fq_rows,
        fq_multiplications,
        guards: request.guards,
        schedule,
        pointer_chunks,
        committed_bits,
        late: request.late,
        shared_width: Some(shared_width),
    }))
}

/// P7 for one M advice width: the shared [`RecordLayout`] rule. `BitzVersion::check` bounds the
/// record width so that its fallback to `MAX_CHUNKS` chunks occurs only at `log_T >= MAX_CHUNKS`,
/// and a layout error is then unreachable.
#[cfg(test)]
fn p7_estimate(log_T: u8, advice: u32, version: &BitzVersion) -> Result<RecordLayout, PlanError> {
    RecordLayout::new(advice, u32::from(log_T), version.record_bits).map_err(PlanError::Pointer)
}

/// P7 over the present classes. Each family shares a pointer geometry across its classes.
fn pointers(
    present: &[Present],
    log_T: u8,
    version: &BitzVersion,
    prepared: Option<&Pointer>,
) -> Result<(Option<u8>, u128), PlanError> {
    let m = RecordLayout::shared(
        present
            .iter()
            .filter(|p| p.class.is_m())
            .map(|p| p.descriptor.advice_bits),
        u32::from(log_T),
        version.record_bits,
    )
    .map_err(PlanError::Pointer)?;
    let m = m
        .as_ref()
        .map(RecordLayout::pointer)
        .map(|pointer| (pointer.widths().len() as u8, pointer.committed_bits()));
    pointers_from_m(present, log_T, version, m, prepared)
}

fn pointers_from_m(
    present: &[Present],
    log_T: u8,
    version: &BitzVersion,
    m: Option<(u8, usize)>,
    prepared: Option<&Pointer>,
) -> Result<(Option<u8>, u128), PlanError> {
    let layout;
    let bigint = if !version.includes_xbigint() || present.iter().all(|p| p.class.is_m()) {
        None
    } else if let Some(pointer) = prepared {
        Some((pointer.widths().len() as u8, pointer.committed_bits()))
    } else {
        layout = version
            .bigint_record_layout(u32::from(log_T))
            .map_err(PlanError::Pointer)?;
        let pointer = layout.pointer();
        Some((pointer.widths().len() as u8, pointer.committed_bits()))
    };
    let chunks = m.into_iter().chain(bigint).map(|(chunks, _)| chunks).max();
    let committed = present.iter().try_fold(0u128, |acc, p| {
        let indicators = if p.class.is_m() {
            m.map_or(0, |(_, bits)| bits)
        } else {
            bigint.map_or(0, |(_, bits)| bits)
        };
        charge_records(acc, p.cap, p.descriptor.advice_bits, indicators)
    })?;
    Ok((chunks, committed))
}

fn charge_records(
    total: u128,
    capacity: u64,
    advice: u32,
    indicators: usize,
) -> Result<u128, PlanError> {
    let bits = u128::from(advice) + indicators as u128;
    bits.checked_mul(u128::from(capacity))
        .and_then(|charge| total.checked_add(charge))
        .ok_or(PlanError::Overflow)
}
