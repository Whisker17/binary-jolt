//! Each occupied family's late parameters. Prover and verifier both call
//! [`draw_parameters`].

use super::super::family::PortFamily;
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
use crate::grinding::{GroupKind, PhaseGroups, PhaseSite, VectorChallenges};
use crate::stages::link::pointer::MirrorCoefficients;
use crate::stages::memory::read::ports::RamPortFields;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

/// One family's late parameters in draw order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FamilyDraws {
    /// `μ`, for a protected writer.
    pub mu: Option<F128>,
    /// `μ′`, for an increment residual.
    pub mu_prime: Option<F128>,
    /// `τ_P`: the record point of the fixed zero-checks.
    pub tau: Vec<F128>,
    /// `η_π`, one per port.
    pub eta: Vec<F128>,
    /// `(β_{π,i}, β″_{π,i})` per port and chunk, then a straddle family's cycle chunks.
    pub mirror: Vec<Vec<MirrorCoefficients>>,
    /// Empty for all current port families.
    pub group: Vec<F128>,
}

/// Absorbs the `reduce.ports` tag, grinds once at [`PhaseSite::Ports`] for the
/// whole parameter phase and draws each family's parameters in key order.
/// No family draws, grinds or absorbs nothing. No occupied family inherits
/// GF record parameters, which would precede `μ`.
pub fn draw_parameters<'a, T: FieldTranscript<F128>>(
    families: impl IntoIterator<Item = &'a PortFamily>,
    fields: RamPortFields,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Vec<FamilyDraws>, BinaryJoltVerifierError> {
    let families: Vec<_> = families.into_iter().collect();
    if families.is_empty() {
        return Ok(Vec::new());
    }
    vectors.phase(transcript, PhaseSite::Ports, |draws| {
        families
            .into_iter()
            .map(|family| {
                let parameters = family.parameters(fields);
                let straddle = family.straddle_draws();
                let cycle = draws.linear(straddle.unwrap_or_default())?;
                let mut mus = draws
                    .linear_parts([
                        usize::from(parameters.protected),
                        usize::from(parameters.residual),
                    ])?
                    .into_iter()
                    .map(|mut fields| fields.pop());
                let mu = mus.next().flatten();
                let mu_prime = mus.next().flatten();
                let tau = draws.point(parameters.tau)?;
                let eta = draws.linear(parameters.bounds)?;
                let mut mirror = draws
                    .linear_parts(family.mirror_draws())?
                    .into_iter()
                    .zip(&family.bases)
                    .map(|(fields, base)| MirrorCoefficients::split(base, &fields))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| ProofDecodeError::ProofShape)?;
                if straddle.is_some() {
                    mirror.push(
                        MirrorCoefficients::split(&family.cycle, &cycle)
                            .map_err(|_| ProofDecodeError::ProofShape)?,
                    );
                }
                Ok(FamilyDraws {
                    mu,
                    mu_prime,
                    tau,
                    eta,
                    mirror,
                    group: Vec::new(),
                })
            })
            .collect()
    })
}

/// The challenge groups [`draw_parameters`] squeezes, in its order: per family
/// its cycle mirrors, `μ`, `μ′`, `τ_P`, the `η_π` and the
/// port mirror pairs. Each family's groups enter one relation, so each family
/// is one component. Merging relations can only raise the phase loss
/// (`docs/book/src/07-soundness.md`, "Grinding").
pub fn parameter_groups<'a>(
    families: impl IntoIterator<Item = &'a PortFamily>,
    fields: RamPortFields,
) -> PhaseGroups {
    let mut phase = PhaseGroups::new(PhaseSite::Ports);
    for (relation, family) in families.into_iter().enumerate() {
        for group in family_parameter_groups(family, fields) {
            phase.push(group, relation);
        }
    }
    phase
}

pub(super) fn family_parameter_groups(
    family: &PortFamily,
    fields: RamPortFields,
) -> [GroupKind; 5] {
    let linear = |len| GroupKind::Linear { len };
    let parameters = family.parameters(fields);
    let cycle = family.straddle_draws().unwrap_or_default();
    let mirror = family.mirror_draws().sum::<usize>();
    [
        linear(cycle),
        linear(usize::from(parameters.protected) + usize::from(parameters.residual)),
        GroupKind::Point {
            len: parameters.tau,
        },
        linear(parameters.bounds),
        linear(mirror),
    ]
}
