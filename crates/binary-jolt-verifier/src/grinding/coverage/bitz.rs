use crate::admission::descriptor::Certificate;
use crate::grinding::phase_bits;
use binary_jolt_arith::straddle::Family;
use binary_jolt_keccak::Phase as KeccakPhase;

use super::super::{phase, GrindBits, PhaseGroups, PhaseSite, PlanEntry};
use super::{keccak_rows, Coordinates, PhasePrice, PhaseTable, PricedRow, RowSite};
use crate::{
    bitz::{
        bridge::bigint::class_draws,
        exponent::{
            batch::{Batch, GrindSite, ARITY, ARITY_LOG},
            claims::planned_claim_tables,
        },
        leaves::{self, PieceClass},
        piop::{INNER_DEGREE, OUTER_DEGREE},
        plan::{Levels, PrimeSource},
        prepared::{ArithmeticShape, PreparedInteger},
    },
    chains::Chains,
    error::ProofDecodeError,
    statement::FamilyDescriptor,
    transcript::BinaryJoltTranscript,
    whir::{
        error::WhirPhase,
        fold::FoldForm,
        params::{OpeningSite, Queries, Schedule},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitzSite {
    PrimeProjection,
    FqJoint,
    FqOuter,
    FqLambda,
    FqInner,
    ExponentColumn,
    ExponentSlot,
    ExponentRound { layer: usize },
    TickRound { layer: usize, round: usize },
    ExponentChild { layer: usize },
    EquationCombination,
    SparsePrologue,
    Membership,
    BinaryGather,
    StraddleValue(Family),
    StraddleGather(Family),
    StraddleWeights,
    BigintGather,
    Gather,
    RecordCoefficients,
    PointerCertificate,
    ColumnReadCoefficients,
    AuxiliaryCommitSamples,
    AuxiliarySamples { level: usize },
    AuxiliaryBridge,
    AuxiliaryFold { level: usize },
    AuxiliaryQueries { level: usize },
    AuxiliaryBatch { level: usize },
    AuxiliaryClosing,
}

impl PhaseTable {
    /// The record proof rows for a descriptor before q is known.
    pub fn record_rows_for_prepared(
        families: &FamilyDescriptor,
        integer: Option<&PreparedInteger>,
    ) -> Result<Vec<PricedRow>, ProofDecodeError> {
        let arithmetic = families.record_arithmetic(integer);
        let plan = Chains::of_families(
            arithmetic.map(|shape| &shape.plan.schedule.levels),
            families,
        )?;
        let BitzRows {
            mut front,
            bridge,
            auxiliary,
        } = rows(families, integer, arithmetic, plan)?;
        front.extend(bridge);
        front.extend(auxiliary);
        Ok(front)
    }
}

fn row(site: BitzSite, price: PhasePrice, executions: usize, coordinates: usize) -> PricedRow {
    PricedRow {
        site: RowSite::Bitz(site),
        price,
        executions,
        coordinates: Coordinates::Fixed(coordinates),
        shared: Vec::new(),
    }
}

fn field(
    site: BitzSite,
    loss: usize,
    applied_bits: u32,
    executions: usize,
    coordinates: usize,
) -> PricedRow {
    row(
        site,
        PricedRow::field(loss as u64, applied_bits),
        executions,
        coordinates,
    )
}

/// The rows in transcript order; the Keccak GKR runs between `front` and `bridge`.
pub(super) struct BitzRows {
    pub(super) front: Vec<PricedRow>,
    pub(super) bridge: Vec<PricedRow>,
    pub(super) auxiliary: Vec<PricedRow>,
}

pub(super) fn rows(
    families: &FamilyDescriptor,
    integer: Option<&PreparedInteger>,
    arithmetic: Option<&ArithmeticShape>,
    chains: Chains<'_>,
) -> Result<BitzRows, ProofDecodeError> {
    let auxiliary = arithmetic
        .and_then(ArithmeticShape::auxiliary)
        .map(|source| {
            let schedule = source
                .schedule()
                .map_err(|_| ProofDecodeError::ProofShape)?;
            Ok::<_, ProofDecodeError>((source, schedule))
        })
        .transpose()?;
    let commit_samples = auxiliary
        .as_ref()
        .map_or(0, |(_, schedule)| schedule.commit_samples());
    let bigint_coordinates = bigint_gather_coordinates(families, arithmetic)?;
    let mut front = Vec::new();
    if let Some(arithmetic) = arithmetic {
        arithmetic_rows(&mut front, arithmetic, commit_samples, chains)?;
    }
    let phase = |site| {
        let Some(PlanEntry::Phase { groups, bits, .. }) = integer
            .map(|integer| PlanEntry::integer(integer.hosting(), site))
            .transpose()?
            .flatten()
        else {
            return Ok::<_, ProofDecodeError>(None);
        };
        Ok(Some((
            phase::loss(&groups),
            bits.map_or(0, |bits| u32::from(bits.get())),
            phase::elements(&groups),
        )))
    };
    if bigint_coordinates != 0 {
        front.push(field(BitzSite::BigintGather, 1, 0, 1, bigint_coordinates));
    }
    if let Some(shape) = chains.keccak_shape().filter(|_| !chains.has_shared_ticks()) {
        front.extend(keccak_rows(shape, 0)?);
    }
    let mut bridge = Vec::new();
    if let Some(arithmetic) = arithmetic.filter(|shape| shape.sparse.prologue_loss() != 0) {
        let sparse = &arithmetic.sparse;
        let gammas = auxiliary
            .as_ref()
            .map_or(0, |(source, _)| source.layout().tables().len());
        bridge.push(field(
            BitzSite::SparsePrologue,
            sparse.prologue_loss(),
            sparse.prologue_bits()?,
            1,
            sparse.sparse_coordinates() + gammas,
        ));
    }
    if let Some((loss, bits, coordinates)) = phase(PhaseSite::Membership)? {
        bridge.push(row(
            BitzSite::Membership,
            PricedRow::field(loss, bits),
            usize::from(coordinates != 0),
            coordinates,
        ));
    }
    let pointer = integer.zip(phase(PhaseSite::PointerCertificate)?);
    if let Some((integer, _)) = pointer {
        bridge.push(field(BitzSite::Gather, 1, 0, 1, integer.gather_draws()));
    }
    let occupied = families.straddle_records();
    let last = occupied.iter().rposition(Option::is_some);
    let products = families.binary().iter().map(|family| family.n as usize);
    for entry in PlanEntry::binary_gathers(products, last.is_some()) {
        let entry = entry?;
        let (_, groups, bits) = entry.physical_phase().ok_or(ProofDecodeError::ProofShape)?;
        bridge.push(row(
            BitzSite::BinaryGather,
            PricedRow::field(phase::loss(&groups), bits.map_or(0, |b| u32::from(b.get()))),
            1,
            phase::elements(&groups),
        ));
    }
    let mut weight_draws = 0;
    for (slot, (family, records)) in Family::ALL.into_iter().zip(occupied).enumerate() {
        let Some(records) = records else { continue };
        let width = Certificate::straddle_value_width(family, records);
        let bits = phase_bits(width as u64)?.map_or(0, |bits| u32::from(bits.get()));
        bridge.push(field(
            BitzSite::StraddleValue(family),
            width,
            bits,
            1,
            width,
        ));
        let gather = PhaseGroups::straddle_gather(slot, Some(slot) == last);
        let loss = phase::loss(&gather.groups);
        bridge.push(row(
            BitzSite::StraddleGather(family),
            PricedRow::field(loss, phase_bits(loss)?.map_or(0, |b| u32::from(b.get()))),
            1,
            gather.elements(),
        ));
        weight_draws += 1;
    }
    if weight_draws != 0 {
        bridge.push(field(BitzSite::StraddleWeights, 1, 0, 1, weight_draws));
    }
    if let Some((integer, (loss, bits, coordinates))) = pointer {
        let column_reads = integer.read_plan().len();
        let mut certificate = row(
            BitzSite::PointerCertificate,
            PricedRow::field(loss, bits),
            1,
            coordinates + column_reads,
        );
        certificate
            .shared
            .push((BitzSite::RecordCoefficients, integer.record_draws()));
        if column_reads != 0 {
            certificate
                .shared
                .push((BitzSite::ColumnReadCoefficients, column_reads));
        }
        bridge.push(certificate);
    }
    let mut auxiliary_tail = Vec::new();
    if let Some((_, schedule)) = auxiliary {
        auxiliary_rows(&mut auxiliary_tail, &schedule)?;
    }
    Ok(BitzRows {
        front,
        bridge,
        auxiliary: auxiliary_tail,
    })
}

fn bigint_gather_coordinates(
    families: &FamilyDescriptor,
    arithmetic: Option<&ArithmeticShape>,
) -> Result<usize, ProofDecodeError> {
    let Some((placement, arithmetic)) = families.bigint_placement().zip(arithmetic) else {
        return Ok(0);
    };
    let endpoints = arithmetic
        .leaves
        .combined_classes
        .iter()
        .filter(|class| matches!(class, PieceClass::BigintNative { .. }))
        .count();
    placement
        .classes()
        .iter()
        .try_fold(endpoints, |total, class| {
            let (count, _) = class_draws(class.ordinal(), class.ports().is_some())?;
            Ok(total + count)
        })
}

fn arithmetic_rows(
    rows: &mut Vec<PricedRow>,
    arithmetic: &ArithmeticShape,
    commit_samples: usize,
    chains: Chains<'_>,
) -> Result<(), ProofDecodeError> {
    let plan = &arithmetic.plan;
    let layout = &arithmetic.layout;
    if let PrimeSource::Sampled { .. } = plan.schedule.prime {
        let mut projection = row(
            BitzSite::PrimeProjection,
            PhasePrice::IntegerPrime {
                applied_bits: arithmetic.prime_nonce_bits,
                required_bits: u32::from(
                    plan.schedule
                        .prime
                        .projection_requirement(plan.defect_bits)
                        .map_err(|_| ProofDecodeError::ProofShape)?,
                ),
            },
            1,
            0,
        );
        projection.coordinates = Coordinates::PrimeSampler;
        rows.push(projection);
    }
    let joint_coordinates = layout.log_slots() + layout.equation_slots() - 1;
    for (site, loss, executions, coordinates) in [
        (
            BitzSite::FqJoint,
            layout.outer_draw_loss(),
            usize::from(joint_coordinates != 0),
            joint_coordinates,
        ),
        (
            BitzSite::FqOuter,
            OUTER_DEGREE,
            layout.log_slots(),
            layout.log_slots(),
        ),
        (BitzSite::FqLambda, 1, 1, 3 * layout.equation_slots()),
        (
            BitzSite::FqInner,
            INNER_DEGREE,
            layout.log_bits(),
            layout.log_bits(),
        ),
    ] {
        rows.push(row(
            site,
            PhasePrice::PrimeField { loss },
            executions,
            coordinates,
        ));
    }

    if commit_samples != 0 {
        rows.push(whir(BitzSite::AuxiliaryCommitSamples, None, commit_samples));
    }
    let levels = &plan.schedule.levels;
    let chains = if chains.has_shared_ticks() {
        chains
    } else {
        Chains::new(Some(levels), None)
    };
    PhaseTable::append_exponent_rows(rows, levels, chains)
}

impl PhaseTable {
    pub(crate) fn append_exponent_rows(
        rows: &mut Vec<PricedRow>,
        levels: &Levels,
        chains: Chains<'_>,
    ) -> Result<(), ProofDecodeError> {
        let mut keccak = match chains.keccak_shape() {
            Some(shape) if chains.has_shared_ticks() => keccak_rows(shape, chains.ticked_keccak())?,
            _ => Vec::new(),
        }
        .into_iter()
        .peekable();
        let mut shared = chains
            .ticks()
            .filter(|tick| tick.bitz.is_some() && tick.keccak.is_some())
            .peekable();
        if !levels.is_empty() {
            let batch = Batch::new(levels);
            for (kind, bits, executions) in batch
                .grind_sites_with_ticks::<BinaryJoltTranscript>(chains)
                .map_err(|_| ProofDecodeError::ProofShape)?
            {
                if !matches!(kind, GrindSite::Root | GrindSite::Slot) {
                    rows.extend(
                        keccak
                            .next_if(|row| row.site == RowSite::Keccak(KeccakPhase::InitialVector)),
                    );
                }
                let (site, loss, coordinates) = match kind {
                    GrindSite::Root => (
                        BitzSite::ExponentColumn,
                        batch.column_log(),
                        batch.column_log(),
                    ),
                    GrindSite::Slot => (BitzSite::ExponentSlot, batch.slot_log(), batch.slot_log()),
                    GrindSite::Round { layer } => {
                        (BitzSite::ExponentRound { layer }, ARITY, executions)
                    }
                    GrindSite::Child { layer } => {
                        (BitzSite::ExponentChild { layer }, ARITY_LOG, ARITY_LOG)
                    }
                };
                if let BitzSite::ExponentChild { layer } = site {
                    if let Some(tick) =
                        shared.next_if(|tick| tick.bitz.is_some_and(|bitz| bitz.index() == layer))
                    {
                        let keccak_layer = tick.keccak.ok_or(ProofDecodeError::ProofShape)?;
                        let product = RowSite::Keccak(KeccakPhase::Product {
                            layer: keccak_layer,
                        });
                        for priced in keccak.by_ref() {
                            let begins_tick = priced.site == product;
                            rows.push(priced);
                            if begins_tick {
                                break;
                            }
                        }
                        for (round, width) in
                            tick.shared_rounds::<BinaryJoltTranscript>().enumerate()
                        {
                            let (degree, bits) = width.map_err(|_| ProofDecodeError::ProofShape)?;
                            rows.push(field(
                                BitzSite::TickRound { layer, round },
                                degree,
                                bits,
                                1,
                                1,
                            ));
                        }
                        rows.push(field(site, loss, bits, executions, coordinates));
                        let beta = keccak.next().ok_or(ProofDecodeError::ProofShape)?;
                        if beta.site
                            != RowSite::Keccak(KeccakPhase::Beta {
                                layer: keccak_layer,
                            })
                        {
                            return Err(ProofDecodeError::ProofShape);
                        }
                        rows.push(beta);
                        continue;
                    }
                }
                rows.push(field(site, loss, bits, executions, coordinates));
            }
            let bits = leaves::combination_grind_bits::<BinaryJoltTranscript>()
                .map_err(|_| ProofDecodeError::ProofShape)?;
            rows.push(field(
                BitzSite::EquationCombination,
                1,
                bits,
                1,
                planned_claim_tables(levels).len(),
            ));
        }
        rows.extend(keccak);
        if let Some(shape) = chains.keccak_shape().filter(|_| !chains.has_shared_ticks()) {
            rows.extend(keccak_rows(shape, 0)?);
        }
        Ok(())
    }
}

fn whir(site: BitzSite, bits: Option<GrindBits>, coordinates: usize) -> PricedRow {
    row(
        site,
        PhasePrice::Whir {
            bits: bits.map_or(0, |bits| u32::from(bits.get())),
        },
        1,
        coordinates,
    )
}

fn auxiliary_rows(rows: &mut Vec<PricedRow>, schedule: &Schedule) -> Result<(), ProofDecodeError> {
    for site in schedule.grind_sites(true, None) {
        let OpeningSite::Grind {
            phase, level, bits, ..
        } = site
        else {
            if let OpeningSite::Samples { level, count } = site {
                rows.push(whir(
                    BitzSite::AuxiliarySamples { level: level + 1 },
                    None,
                    count,
                ));
            }
            continue;
        };
        let level_width = || {
            let level = schedule
                .levels()
                .get(level)
                .ok_or(ProofDecodeError::ProofShape)?;
            Ok::<_, ProofDecodeError>(match level.kind.fold_form() {
                FoldForm::Scalar => 1,
                FoldForm::Affine => 2,
            })
        };
        let (site, coordinates) = match phase {
            WhirPhase::Bridge => (
                BitzSite::AuxiliaryBridge,
                1 + usize::from(schedule.commit_samples() != 0),
            ),
            WhirPhase::Fold => (BitzSite::AuxiliaryFold { level }, level_width()?),
            WhirPhase::Positions => {
                let Some(Queries::Count(count)) =
                    schedule.levels().get(level).map(|level| level.queries)
                else {
                    return Err(ProofDecodeError::ProofShape);
                };
                (
                    BitzSite::AuxiliaryQueries { level },
                    (count as usize).div_ceil(4),
                )
            }
            WhirPhase::Batch => {
                let previous = level.checked_sub(1).ok_or(ProofDecodeError::ProofShape)?;
                let site = BitzSite::AuxiliaryBatch { level: previous };
                let width = level_width()?;
                let preceding = rows.last_mut().filter(|row| {
                    row.site == RowSite::Bitz(BitzSite::AuxiliaryQueries { level: previous })
                });
                if let Some(row) = preceding.filter(|_| bits.is_none()) {
                    let Coordinates::Fixed(n) = &mut row.coordinates else {
                        return Err(ProofDecodeError::ProofShape);
                    };
                    *n += width;
                    row.shared.push((site, width));
                    continue;
                }
                (site, width)
            }
            WhirPhase::Closing => (BitzSite::AuxiliaryClosing, 1),
        };
        rows.push(whir(site, bits, coordinates));
    }
    Ok(())
}
