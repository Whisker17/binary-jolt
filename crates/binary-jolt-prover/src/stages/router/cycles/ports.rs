//! The port links of `router.cycles`: one hosted member per flag family and
//! class, ahead of the bridges' members, as the verifier's
//! `verify_hosting_with_rounds` orders them.

use super::links::LinkGroup;
use super::PortLinkRecords;
use crate::error::BinaryJoltProverError;
use crate::optimized::routers::links::LinkCycleTerms;
use crate::plane::DigitWord;
use crate::prover::backend::CpuKernels;
use crate::prover::bigint::ResidentBigintBridge;
use crate::stages::hosted::device::{HostedDeviceSpec, ResidentPortLinkSpec};
use crate::stages::hosted::{HostedOutcome, HostedProver};
use crate::state::{HostMembers, MemberGroup, TakeHostedOutcomes};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::router::cycles::ports::{
    ClassLink, ClassLinkDraw, ClassLinkValues, FlagLinkValues, PortLinkDraws, PortLinkValues,
    PortLinks,
};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::VerifierError;

struct ResidentPortLinkMember {
    family_id: usize,
    degrees: Vec<usize>,
    input_claim: F128,
    r_link: Vec<F128>,
    reg_alphas: Vec<F128>,
    output_slots: usize,
}

impl ProveRounds<F128> for ResidentPortLinkMember {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(shape(
            "resident port class link requires device router.cycles execution",
        )))
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Err(SumcheckError::backend(shape(
            "resident port class link requires device router.cycles execution",
        )))
    }
}

impl HostedProver for ResidentPortLinkMember {
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::ResidentPortLink(ResidentPortLinkSpec {
            family_id: self.family_id,
            rounds: self.degrees.len(),
            r_link: &self.r_link,
            reg_alphas: &self.reg_alphas,
            output_slots: self.output_slots,
        }))
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input_claim
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(shape(
            "resident port class link requires device completion",
        )))
    }
}

fn shape(reason: &str) -> BinaryJoltProverError {
    BinaryJoltVerifierError::from(VerifierError::StageClaimSumcheckFailed {
        stage: "router.cycles:ports".to_owned(),
        reason: reason.to_owned(),
    })
    .into()
}

/// Constructs a device-resident class port-link member with the bridge's real `z_link` target.
pub(crate) fn resident_class_member(
    link: &ClassLink,
    draw: &ClassLinkDraw,
    r_bit: &[F128],
    rounds: usize,
    family_id: usize,
    bridge: &dyn ResidentBigintBridge,
) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
    if family_id != link.family {
        return Err(shape("resident class link family disagrees with link plan"));
    }
    let input_claim = bridge.class_link_target(link, draw, r_bit)?;
    Ok(Box::new(ResidentPortLinkMember {
        family_id,
        degrees: vec![2; rounds],
        input_claim,
        r_link: draw.r_link.clone(),
        reg_alphas: draw.registers.clone(),
        output_slots: link.output_slots().len(),
    }))
}

/// Registers and queues one member per port link, flag families then classes in key order.
pub(super) fn host<D: DigitWord>(
    (links, draws): (&PortLinks, &PortLinkDraws),
    records: &[PortLinkRecords],
    attached: &mut LinkCycleTerms,
    kernels: &mut CpuKernels<'_, D>,
) -> Result<(), BinaryJoltProverError> {
    if records.len() != links.flags.len() + links.classes.len()
        || draws.flags.len() != links.flags.len()
        || draws.classes.len() != links.classes.len()
    {
        return Err(shape("port link records do not match the links"));
    }
    let (flag_records, class_records) = records.split_at(links.flags.len());
    let rounds = attached.rounds();
    let prover = |error: SumcheckError<F128>| BinaryJoltProverError::Prover(error.into());
    let mut members: Vec<Box<dyn HostedProver>> = Vec::with_capacity(records.len());
    for ((link, draw), rows) in links.flags.iter().zip(&draws.flags).zip(flag_records) {
        let PortLinkRecords::Host(rows) = rows else {
            return Err(shape("flag port link requires host records"));
        };
        let group =
            LinkGroup::flag(link, draw, (attached.r_bit(), rounds), rows).map_err(prover)?;
        members.push(Box::new(attached.host(group).map_err(prover)?));
    }
    for ((link, draw), rows) in links.classes.iter().zip(&draws.classes).zip(class_records) {
        match rows {
            PortLinkRecords::Host(rows) => {
                let group = LinkGroup::class(link, draw, rounds, rows).map_err(prover)?;
                members.push(Box::new(attached.host(group).map_err(prover)?));
            }
            PortLinkRecords::Resident { family_id, bridge } => {
                members.push(resident_class_member(
                    link,
                    draw,
                    attached.r_bit(),
                    rounds,
                    *family_id,
                    bridge.as_ref(),
                )?);
            }
        }
    }
    kernels.apply_state(HostMembers {
        group: MemberGroup::PortLinks,
        members,
    });
    Ok(())
}

/// Reads the port link outcomes in flag and class order. They contain each sent `z_link`, the
/// weights and `count_P` of a flag family, a class's `w_c`, and `inc_link`
/// when no native link owns it.
pub(super) fn finish<D: DigitWord>(
    links: &PortLinks,
    values: &RouterCycleValues,
    kernels: &mut CpuKernels<'_, D>,
) -> Result<PortLinkValues, BinaryJoltProverError> {
    let outcomes = kernels.apply_state(TakeHostedOutcomes(MemberGroup::PortLinks));
    if outcomes.len() != links.flags.len() + links.classes.len() {
        return Err(shape("port link outcomes missing"));
    }
    let (flags, classes) = outcomes.split_at(links.flags.len());
    let output = |outcome: &HostedOutcome, slot: usize| {
        outcome
            .output_claims
            .get(slot)
            .copied()
            .ok_or_else(|| shape("a port link output is missing"))
    };
    let flags = (links.flags.iter().zip(flags))
        .map(|(link, outcome)| {
            let outputs = &outcome.output_claims;
            Ok(FlagLinkValues {
                z_link: outcome.member.input_claim(),
                weights: (outputs.get(..link.flavours.len()))
                    .ok_or_else(|| shape("a flag link's weights are missing"))?
                    .to_vec(),
                count: *outputs
                    .last()
                    .ok_or_else(|| shape("a flag link's count is missing"))?,
            })
        })
        .collect::<Result<_, BinaryJoltProverError>>()?;
    let classes = classes
        .iter()
        .map(|outcome| {
            Ok(ClassLinkValues {
                z_link: outcome.member.input_claim(),
                weight: output(outcome, 0)?,
            })
        })
        .collect::<Result<_, BinaryJoltProverError>>()?;
    // `Inc` follows a flag family's weights and a class's one weight.
    let inc_slot = links.flags.first().map_or(1, |link| link.flavours.len());
    let inc_link = match (values.inc_link(), outcomes.first()) {
        (None, Some(owner)) => Some(output(owner, inc_slot)?),
        _ => None,
    };
    Ok(PortLinkValues {
        flags,
        classes,
        inc_link,
    })
}
