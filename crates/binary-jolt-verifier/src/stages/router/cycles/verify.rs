//! Expands the configuration's router values and checks the five cycle reductions.

use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

use super::ports::{PortLinkDraws, PortLinkValues};
use super::router_cycle::{
    RouterCycleBranchInputClaims, RouterCycleBranchOutputClaims, RouterCycleCompareInputClaims,
    RouterCycleCompareOutputClaims, RouterCycleMemoryInputClaims, RouterCycleMemoryOutputClaims,
    RouterCycleShiftInputClaims, RouterCycleShiftOutputClaims, RouterCycleVariantInputClaims,
    RouterCycleVariantOutputClaims,
};
use super::straddle::{StraddleDraws, StraddleValues};
use super::{
    RouterCyclesBatchChallenges, RouterCyclesBatchInputClaims, RouterCyclesBatchInputPoints,
    RouterCyclesBatchOutputClaims, RouterCyclesBatchOutputPoints, RouterCyclesBatchSumchecks,
};
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
#[cfg(any(test, feature = "test-utils"))]
use crate::error::ProofDecodeError;
use crate::grinding::{PhaseSite, VectorChallenges};
use crate::points::PointsError;
#[cfg(any(test, feature = "test-utils"))]
use crate::proof::{BatchProof, LinkPresence};
use crate::proof::{RouterCycleValues, RouterFoldValues};
#[cfg(any(test, feature = "test-utils"))]
use crate::stages::hosted::{member_refs, HostedEndpoint, HostedMember};
use crate::stages::router::slots::{self as router_slots, Output as ShortOutput};
use crate::stages::spartan::lane::Output as SpartanOuterBatchOutput;
use crate::statement::CheckedInputs;

/// Verified router-cycle cells consumed by batches `memory.read`, `memory.bytecode` and `reduce.cycles` at low-variable-first points.
pub struct Output {
    /// Word, kind and committed values consumed by batches `memory.read`, `memory.bytecode` and `reduce.cycles`.
    pub claims: RouterCyclesBatchOutputClaims<F128>,
    /// Inner-first, cycle-last cell points consumed by batches `memory.read`, `memory.bytecode` and `reduce.cycles`.
    pub points: RouterCyclesBatchOutputPoints<F128>,
    pub straddle: Option<(StraddleDraws, StraddleValues)>,
    /// The port links' draws, consumed by the Keccak early link and the late
    /// links of `reduce.ports`; empty without port links.
    pub ports: PortLinkDraws,
    /// `inc_link` when a port link owns it, reduced by `BitsReduction.IncLink`.
    pub port_inc_link: Option<F128>,
    /// Reflected source openings from the Xgf128 gather at the shared router point.
    pub reflected: Option<[F128; 3]>,
}

impl Output {
    /// Borrows the common cycle point read by batches `memory.read`, `memory.bytecode` and `reduce.cycles`.
    pub fn r_3(&self) -> &[F128] {
        &self.points.branch.branch
    }
}

/// Concrete cycle batch and its five consumed short folds.
pub struct Inputs {
    pub batch: RouterCyclesBatchSumchecks<F128>,
    pub claims: RouterCyclesBatchInputClaims<F128>,
    pub points: RouterCyclesBatchInputPoints<F128>,
}

/// Converts batch `spartan.outer`'s cycle suffix and batch `router.slots`'s router folds into cycle-batch inputs.
/// Short slots and cycle points are low-variable-first; invalid dimensions return `PointsError`.
pub fn from_upstream<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &ShortOutput,
) -> Result<Inputs, PointsError> {
    let r_1 = spartan_outer.r_1()?;
    if r_1.len() != checked.log_T() {
        return Err(PointsError::Dimension {
            expected: checked.log_T(),
            actual: r_1.len(),
        });
    }
    let batch = RouterCyclesBatchSumchecks::with_port_families(
        checked.layout(),
        r_1.to_vec(),
        router_slots.x.clone(),
        checked.families(),
        checked.port_links(),
    )?;
    let claims = input_values(&router_slots::verify::values(&router_slots.claims));
    let points = batch.input_points()?;
    Ok(Inputs {
        batch,
        claims,
        points,
    })
}

/// Converts the five canonical short wire folds to cycle input cells.
pub fn input_values(values: &RouterFoldValues) -> RouterCyclesBatchInputClaims<F128> {
    RouterCyclesBatchInputClaims {
        variant: RouterCycleVariantInputClaims {
            fold: values.variant,
        },
        shift: RouterCycleShiftInputClaims { fold: values.shift },
        memory: RouterCycleMemoryInputClaims {
            fold: values.memory,
        },
        compare: RouterCycleCompareInputClaims {
            fold: values.compare,
        },
        branch: RouterCycleBranchInputClaims {
            fold: values.branch,
        },
    }
}

/// Copies aliases from their canonical wire cells before generated validation.
pub fn expand(values: &RouterCycleValues) -> RouterCyclesBatchOutputClaims<F128> {
    let [straddle_load, straddle_store] = values.straddle.as_ref().map_or([None; 2], |values| {
        values
            .families
            .map(|family| family.map(|family| family.count))
    });
    RouterCyclesBatchOutputClaims {
        variant: RouterCycleVariantOutputClaims {
            rs1_value: values.rs1_value,
            rs2_value: values.rs2_value,
            rd_pre_value: values.rd_pre_value,
            imm: values.imm,
            fall_through_pc: values.fall_through_pc,
            pc_plus_imm: values.pc_plus_imm,
            pc: values.pc,
            next_pc: values.next_pc,
            variant_bits: values.variant_bits,
            variant: values.variant,
            capture: None,
            advice: values.advice,
            straddle_load,
            straddle_store,
        },
        shift: RouterCycleShiftOutputClaims {
            rs2_value: values.rs2_value,
            shift_kind: values.shift_kind,
            pos_ra_0: values.pos_ra_0,
            pos_ra_1: values.pos_ra_1,
        },
        memory: RouterCycleMemoryOutputClaims {
            ram_read_value: values.ram_read_value,
            rd_pre_value: values.rd_pre_value,
            access_kind: values.access_kind,
            pos_ra_0: values.pos_ra_0,
            inc: values.inc,
        },
        compare: RouterCycleCompareOutputClaims {
            rs1_value: values.rs1_value,
            rs2_value: values.rs2_value,
            imm: values.imm,
            key_kind: values.key_kind,
            pos_ra_0: values.pos_ra_0,
            pos_ra_1: values.pos_ra_1,
        },
        branch: RouterCycleBranchOutputClaims {
            fall_through_pc: values.fall_through_pc,
            pc_plus_imm: values.pc_plus_imm,
            branch: values.branch,
            should_branch: values.should_branch,
            exit: values.exit,
        },
    }
}

pub fn expand_for_batch(
    values: &RouterCycleValues,
    _batch: &RouterCyclesBatchSumchecks<F128>,
) -> RouterCyclesBatchOutputClaims<F128> {
    expand(values)
}

/// Extracts canonical wire cells, skipping alias copies.
pub fn values(
    claims: &RouterCyclesBatchOutputClaims<F128>,
    _inputs: &RouterCyclesBatchInputClaims<F128>,
) -> RouterCycleValues {
    RouterCycleValues {
        common_inc_link: None,
        straddle: None,
        rs1_value: claims.variant.rs1_value,
        rs2_value: claims.variant.rs2_value,
        rd_pre_value: claims.variant.rd_pre_value,
        imm: claims.variant.imm,
        fall_through_pc: claims.variant.fall_through_pc,
        pc_plus_imm: claims.variant.pc_plus_imm,
        pc: claims.variant.pc,
        next_pc: claims.variant.next_pc,
        variant_bits: claims.variant.variant_bits,
        variant: claims.variant.variant,
        shift_kind: claims.shift.shift_kind,
        pos_ra_0: claims.shift.pos_ra_0,
        pos_ra_1: claims.shift.pos_ra_1,
        ram_read_value: claims.memory.ram_read_value,
        access_kind: claims.memory.access_kind,
        inc: claims.memory.inc,
        key_kind: claims.compare.key_kind,
        branch: claims.branch.branch,
        should_branch: claims.branch.should_branch,
        exit: claims.branch.exit,
        advice: claims.variant.advice,
        ports: PortLinkValues::default(),
    }
}

/// Check the residual advice value after the binary gathers have removed their counts.
pub fn check_advice_coverage(
    values: &RouterCycleValues,
    count_m: F128,
) -> Result<(), VerifierError> {
    let counts: F128 = values.ports.flags.iter().map(|link| link.count).sum();
    if count_m + counts != values.advice.unwrap_or_default() {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: "router.cycles".to_owned(),
            reason: "advice coverage disagrees with Advice(r_3)".to_owned(),
        });
    }
    Ok(())
}

/// Verifies batch `router.cycles` from batch `spartan.outer`'s cycle point and batch `router.slots`'s short folds.
/// Points are low-variable-first; invalid dimensions or failed equations return a batch `router.cycles` error.
#[cfg(any(test, feature = "test-utils"))]
pub fn verify<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    proof: &BatchProof<RouterCycleValues>,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
    spartan_outer: &SpartanOuterBatchOutput,
    router_slots: &ShortOutput,
) -> Result<Output, BinaryJoltVerifierError> {
    let (transcript, vectors) = transcript;
    let port_links = checked.port_links();
    let converted = from_upstream(checked, spartan_outer, router_slots).map_err(|error| {
        VerifierError::StageClaimSumcheckFailed {
            stage: "router.cycles".to_owned(),
            reason: error.to_string(),
        }
    })?;
    let presence = LinkPresence::of_families(checked.families());
    if !proof.values.matches_presence(presence) {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let owner = port_links.inc_owner(presence);
    if !proof.values.ports.matches(port_links, owner) {
        return Err(port_shape().into());
    }
    let (challenges, ports, straddle_draws) =
        draw_links(checked, &converted.batch, transcript, vectors)?;
    let port_members = if port_links.is_empty() {
        Vec::new()
    } else {
        let r_bit = router_slots.x.get(..6).ok_or_else(port_shape)?;
        port_links.members(
            &ports,
            &proof.values.ports,
            &proof.values,
            checked.log_T(),
            r_bit,
        )?
    };
    let mut straddle = None;
    let mut straddle_members = Vec::new();
    if let Some(values) = &proof.values.straddle {
        let draws = straddle_draws.ok_or(ProofDecodeError::ProofShape)?;
        straddle_members = values.members(&draws, checked.log_T())?;
        straddle = Some((draws, values.clone()));
    }
    let members = member_refs(&port_members)
        .chain(member_refs(&straddle_members))
        .collect::<Vec<_>>();
    let (claims, points, endpoints) =
        verify_drawn(proof, transcript, converted, &challenges, &members)?;
    if endpoints.len() != members.len() {
        return Err(ProofDecodeError::ProofShape.into());
    }
    Ok(Output {
        claims,
        points,
        straddle,
        ports,
        port_inc_link: proof.values.ports.inc_link,
        reflected: None,
    })
}

#[cfg(any(test, feature = "test-utils"))]
pub use converted::verify_converted;

#[cfg(any(test, feature = "test-utils"))]
mod converted {
    use super::*;

    /// Verifies the cycle batch from converted short folds and low-variable-first points.
    /// The inputs must come from batches `spartan.outer` and `router.slots`; failed equations return a batch `router.cycles` error.
    pub fn verify_converted<T: FieldTranscript<F128>>(
        proof: &BatchProof<RouterCycleValues>,
        transcript: &mut T,
        inputs: Inputs,
    ) -> Result<Output, BinaryJoltVerifierError> {
        let challenges = inputs.batch.draw_challenges(transcript)?;
        let (claims, points, _) = verify_drawn(proof, transcript, inputs, &challenges, &[])?;
        Ok(Output {
            claims,
            points,
            straddle: None,
            ports: PortLinkDraws::default(),
            port_inc_link: None,
            reflected: None,
        })
    }
}

/// The batch's output claims and points and its hosted members' endpoints.
#[cfg(any(test, feature = "test-utils"))]
type Verified = (
    RouterCyclesBatchOutputClaims<F128>,
    RouterCyclesBatchOutputPoints<F128>,
    Vec<HostedEndpoint>,
);

/// The batch after its challenges and member draws: links the wire inputs,
/// then runs the batch driver with `members` hosted.
#[cfg(any(test, feature = "test-utils"))]
fn verify_drawn<T: FieldTranscript<F128>>(
    proof: &BatchProof<RouterCycleValues>,
    transcript: &mut T,
    inputs: Inputs,
    challenges: &RouterCyclesBatchChallenges<F128>,
    members: &[&dyn HostedMember],
) -> Result<Verified, BinaryJoltVerifierError> {
    let Inputs {
        batch: sumchecks,
        claims: inputs,
        points: input_points,
    } = inputs;
    let claims = expand_for_batch(&proof.values, &sumchecks);
    sumchecks.validate_output_claims(&claims)?;
    let (points, endpoints) = sumchecks.verify_hosted(
        &inputs,
        &input_points,
        challenges,
        &claims,
        &proof.rounds,
        members,
        transcript,
        &sumchecks.opening_values(&claims),
    )?;
    Ok((claims, points, endpoints))
}

/// Draws the port and straddle link challenges before the first link input.
pub fn draw_links<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    batch: &RouterCyclesBatchSumchecks<F128>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<
    (
        RouterCyclesBatchChallenges<F128>,
        PortLinkDraws,
        Option<StraddleDraws>,
    ),
    BinaryJoltVerifierError,
> {
    if checked.hosting()?.link_groups().is_empty() {
        return Ok((
            batch.draw_challenges(transcript)?,
            PortLinkDraws::default(),
            None,
        ));
    }
    let (ports, straddle) = vectors.phase(transcript, PhaseSite::Link, |draws| {
        let mut draw = |group| draws.vector(group).map_err(BinaryJoltVerifierError::from);
        let ports = checked.port_links().draw_groups(&mut draw)?;
        let straddle = checked
            .layout()
            .configuration()
            .zicclsm()
            .then(|| StraddleDraws::draw_groups(checked.families().straddle_records(), &mut draw))
            .transpose()?;
        Ok::<_, BinaryJoltVerifierError>((ports, straddle))
    })?;
    Ok((batch.draw_challenges(transcript)?, ports, straddle))
}

#[cfg(any(test, feature = "test-utils"))]
fn port_shape() -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "router.cycles:ports".to_owned(),
        reason: "port link values do not match the key's links".to_owned(),
    }
}

// keep: (b) A lone Zbc table needs advice coverage but no reflected register openings.
#[cfg(test)]
#[test]
fn carryless_only_has_no_native_link() {
    use binary_jolt_arith::{Addon, Configuration};
    let presence = LinkPresence::of_exponents(Configuration::RV64I.with(Addon::Zbc), &[1]);
    assert!(presence.advice());
    assert!(!presence.gf);
    assert!(presence.binary);
}
