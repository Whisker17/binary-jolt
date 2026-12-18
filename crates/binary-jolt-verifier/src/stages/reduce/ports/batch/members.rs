//! Each family's members in `PortFamily::members` order and their targets
//! from previously bound values.

use super::super::builder::MemberPlan;
use super::super::check::PushedWeight;
use super::super::family::{PortError, PortFamily};
use super::super::members::{missing, MemberValues, PortColumn, PortMember};
use super::super::reads::{PortReads, ReadPlan};
use super::super::straddle::StraddleBound;
use super::draws::FamilyDraws;
use crate::stages::link::record::RecordRelation;
use crate::stages::memory::read::ports::RamPortFields;
use jolt_field::{Zero, F128};

/// A family's virtual old-word view: the fold `PortAccess` weights it with
/// and its pushed weights `ω_{P,π}`.
#[derive(Clone, Copy)]
pub struct VirtualView<'a> {
    pub fold: F128,
    pub pushed: &'a dyn PushedWeight,
}

/// The bound values a family's targets and members read. A value the
/// family needs and its caller cannot supply is `None`, and the batch rejects.
#[derive(Clone, Copy, Default)]
pub struct FamilyBound<'a> {
    /// A straddle family's router targets.
    pub link: Option<StraddleBound>,
    /// `RA_P(a_ram, r_4)`.
    pub access: Option<F128>,
    /// `WA_P(a_ram, b, r_5)`, for a writer.
    pub written: Option<F128>,
    /// `WA_P(a_ram, b, r_4)`, for a protected writer.
    pub protected: Option<F128>,
    /// `c_{Δ,P}`, for an increment residual.
    pub residual: Option<F128>,
    pub virtual_view: Option<VirtualView<'a>>,
}

/// The applicable members in `PortFamily::members` order. A linked family's
/// `LinkAddr` follows them (`verify_linked_batch`); the Xbigint `LinkWeights`
/// check has no lowering yet.
pub fn family_members(
    family: &PortFamily,
    reads: &PortReads,
    draws: &FamilyDraws,
    virtual_fold: F128,
    fields: RamPortFields,
) -> Result<Vec<PortMember>, PortError> {
    validate_values(family, draws, fields)?;
    let mut values = MemberValues::new(reads).with_draws(draws);
    values.virtual_fold = virtual_fold;
    plan_members(family, &reads.plan, fields)?
        .into_iter()
        .map(|member| {
            let point = member_point(member.relation, draws, || Ok(&reads.straddle()?.draws.u))?;
            let mut bound = member.bind(family, point, |recipe| values.coefficient(recipe))?;
            if bound.columns.contains(&PortColumn::TraceWeight) {
                bound.trace.clone_from(&reads.straddle()?.trace);
            }
            Ok(bound)
        })
        .collect()
}

pub(super) fn plan_members(
    family: &PortFamily,
    reads: &ReadPlan,
    fields: RamPortFields,
) -> Result<Vec<MemberPlan>, PortError> {
    let parameters = family.parameters(fields);
    family
        .members()
        .into_iter()
        .map(|relation| match relation {
            RecordRelation::PortAccess => family.plan_access(reads),
            RecordRelation::PortWrite => {
                family.plan_write(reads, parameters.protected, parameters.residual)
            }
            RecordRelation::PortBounds => family.plan_bounds(reads),
            RecordRelation::PortOneHot => family.plan_one_hot(reads),
            RecordRelation::LinkWeights
            | RecordRelation::LinkCount
            | RecordRelation::LinkTable
            | RecordRelation::OneHot => family.plan_straddle(relation, reads),
            RecordRelation::GroupFlags
            | RecordRelation::LinkAddr
            | RecordRelation::GfIdentity
            | RecordRelation::IncHiAt
            | RecordRelation::ClIdentity => Err(PortError::Geometry(
                "a record member that no port batch hosts",
            )),
        })
        .collect()
}

pub(super) fn validate_values(
    family: &PortFamily,
    draws: &FamilyDraws,
    fields: RamPortFields,
) -> Result<(), PortError> {
    let protected = family.lowering.writes() && fields.read_writers > 0;
    if draws.mu.is_some() != protected
        || draws.mu_prime.is_some() != family.lowering.increment_residual()
    {
        return Err(PortError::Geometry(
            "μ and μ′ follow protection and the residual",
        ));
    }
    if draws.tau.len() != family.records || draws.eta.len() != family.lowering.ports() {
        return Err(PortError::Geometry(
            "one τ_g coordinate per record bit and one η per port",
        ));
    }
    if !draws.group.is_empty() {
        return Err(PortError::Geometry("unexpected flag coefficients"));
    }
    Ok(())
}

pub(super) fn member_point<'a>(
    relation: RecordRelation,
    draws: &'a FamilyDraws,
    straddle: impl FnOnce() -> Result<&'a [F128], PortError>,
) -> Result<&'a [F128], PortError> {
    match relation {
        RecordRelation::PortBounds | RecordRelation::PortOneHot => Ok(&draws.tau),
        RecordRelation::LinkWeights | RecordRelation::LinkTable | RecordRelation::OneHot => {
            straddle()
        }
        RecordRelation::LinkCount | RecordRelation::PortWrite | RecordRelation::PortAccess => {
            Ok(&[])
        }
        RecordRelation::GroupFlags
        | RecordRelation::LinkAddr
        | RecordRelation::GfIdentity
        | RecordRelation::IncHiAt
        | RecordRelation::ClIdentity => Err(missing()),
    }
}

/// Each member's claimed sum in member order, from bound values only:
/// `RA_P(a_ram, r_4)`, `WA_P(a_ram, b, r_5) + μ WA_P(a_ram, b, r_4)
/// + μ′ c_{Δ,P}`, and zero for the bounds and the base certificate.
pub fn member_targets(
    family: &PortFamily,
    draws: &FamilyDraws,
    bound: &FamilyBound<'_>,
) -> Result<Vec<F128>, PortError> {
    family
        .members()
        .into_iter()
        .map(|relation| member_target(relation, draws, bound))
        .collect()
}

pub(super) fn member_target(
    relation: RecordRelation,
    draws: &FamilyDraws,
    bound: &FamilyBound<'_>,
) -> Result<F128, PortError> {
    let term = |coefficient: Option<F128>, value: Option<F128>| match coefficient {
        Some(coefficient) => value.map(|value| coefficient * value).ok_or(missing()),
        None => Ok(F128::zero()),
    };
    let link = || bound.link.ok_or_else(missing);
    if relation == RecordRelation::LinkWeights {
        Ok(link()?.weights)
    } else if relation == RecordRelation::LinkCount {
        Ok(link()?.count)
    } else if relation == RecordRelation::LinkTable {
        Ok(link()?.link)
    } else if relation == RecordRelation::PortAccess {
        bound.access.ok_or_else(missing)
    } else if relation == RecordRelation::PortWrite {
        Ok(bound.written.ok_or_else(missing)?
            + term(draws.mu, bound.protected)?
            + term(draws.mu_prime, bound.residual)?)
    } else {
        Ok(F128::zero())
    }
}

/// Whether a member reads a pushed weight, which only a virtual view supplies.
pub(super) fn reads_pushed(columns: &[PortColumn]) -> bool {
    columns
        .iter()
        .any(|column| matches!(column, PortColumn::Pushed { .. }))
}
