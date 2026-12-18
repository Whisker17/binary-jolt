//! Occupied straddle links hosted in `router.cycles`.

use super::links::LinkGroup;
use crate::error::BinaryJoltProverError;
use crate::optimized::routers::links::LinkCycleTerms;
use crate::stages::hosted::{HostedOutcome, HostedProver};
use crate::stages::link::ports::PortRecord;
use binary_jolt_arith::straddle::{kind_code, Family};
use binary_jolt_arith::{AccessKind, Configuration, Variant};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::stages::router::cycles::straddle::{
    StraddleDraws, StraddleFamilyValues, StraddleValues,
};
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{Zero, F128};
use std::sync::Arc;

type Prepared = (
    (StraddleDraws, [Option<StraddleFamilyValues>; 2]),
    Vec<Box<dyn HostedProver>>,
);

pub(super) fn shape() -> BinaryJoltProverError {
    BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape).into()
}

/// The straddle kind and code `c_k` of each variant selector under one
/// configuration: a cycle's code is one lookup of its packed selector.
#[derive(Clone, Copy)]
pub(crate) struct StraddleCodes([Option<(AccessKind, u8)>; Variant::COUNT]);

/// Whether the key admits a straddle family, so `router.cycles` hosts its links.
pub(super) fn admitted<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> bool {
    checked.layout().configuration().zicclsm()
        && checked
            .families()
            .straddle_records()
            .iter()
            .any(Option::is_some)
}

impl StraddleCodes {
    pub(crate) fn new(configuration: Configuration) -> Self {
        let mut kinds = [None; Variant::COUNT];
        for (kind, variant) in kinds.iter_mut().zip(configuration.variants()) {
            *kind = (variant.line_for(configuration).access)
                .and_then(|access| access.kind)
                .and_then(|kind| Some((kind, kind_code(kind)?)));
        }
        Self(kinds)
    }

    /// The straddle kind and code of selector `selector`, `None` for a
    /// variant no straddle record can carry.
    fn kind(&self, selector: u64) -> Option<(AccessKind, u8)> {
        usize::try_from(selector)
            .ok()
            .and_then(|selector| self.0.get(selector).copied().flatten())
    }

    /// The code of selector `selector`, zero for other variants.
    pub(crate) fn code(&self, selector: u64) -> u64 {
        self.kind(selector).map_or(0, |(_, code)| u64::from(code))
    }
}

/// Prepares the occupied straddle links from the drawn straddle challenges.
pub(super) fn prepare(
    (records, mut attached): (&[Arc<Vec<PortRecord>>; 2], Option<&mut LinkCycleTerms>),
    order: &[Vec<usize>; 2],
    draws: StraddleDraws,
) -> Result<Prepared, BinaryJoltProverError> {
    let mut members: Vec<Box<dyn HostedProver>> = Vec::new();
    let mut families = [None, None];
    for ((family, ranks), ((rows, link), values)) in Family::ALL
        .into_iter()
        .zip(order)
        .zip(records.iter().zip(&draws.links).zip(&mut families))
    {
        let Some(link) = link else {
            continue;
        };
        let attached = attached.as_deref_mut().ok_or_else(shape)?;
        let member = LinkGroup::straddle(
            family,
            link,
            attached.rounds(),
            rows,
            ranks,
            members.is_empty(),
        )
        .and_then(|group| attached.host(group))
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
        *values = Some(StraddleFamilyValues {
            count: F128::zero(),
            link: member.input_claim(),
            weight: F128::zero(),
        });
        members.push(Box::new(member));
    }
    Ok(((draws, families), members))
}

pub(super) fn output(
    mut families: [Option<StraddleFamilyValues>; 2],
    outcomes: &[HostedOutcome],
    counts: [Option<F128>; 2],
) -> Result<StraddleValues, BinaryJoltProverError> {
    let mut cells = None;
    for ((values, count), outcome) in families
        .iter_mut()
        .zip(counts)
        .filter_map(|(family, count)| family.as_mut().map(|family| (family, count)))
        .zip(outcomes)
    {
        values.link = outcome.member.input_claim();
        values.count = count.ok_or_else(shape)?;
        values.weight = match outcome.output_claims.as_slice() {
            [code, address, weight] if cells.is_none() => {
                cells = Some([*code, *address]);
                *weight
            }
            [weight] if cells.is_some() => *weight,
            _ => return Err(shape()),
        };
    }
    Ok(StraddleValues { cells, families })
}
