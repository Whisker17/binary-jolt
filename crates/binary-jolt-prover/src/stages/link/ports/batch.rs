//! Prepares the port members and gathers each family's exits.

mod carrier;
#[cfg(feature = "test-utils")]
mod links;

use super::{FactoredPortWeights, PortRecord, PortWitness};
use crate::error::BinaryJoltProverError;
#[cfg(not(target_os = "zkvm"))]
use crate::stages::hosted::device::PortReplaySpec;
#[cfg(feature = "test-utils")]
use crate::stages::hosted::prove_standalone;
use crate::stages::hosted::HostedProver;
use binary_jolt_verifier::bitz::bridge::ports::PortView;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::program::ProgramShape;
use binary_jolt_verifier::proof::PortBatchProof;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::proof::StandalonePortProof;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::stages::hosted::HostSchedule;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::PortEndpoint;
use binary_jolt_verifier::stages::reduce::ports::{
    draw_parameters, family_members, member_targets, FamilyBound, FamilyLinks, PortClaims,
    PortError, PortFamilies, PortPoints, PortReads,
};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::sumcheck::degree_schedule;
use carrier::{Carrier, CarrierBody, FamilySend};
use jolt_field::{Zero, F128};
#[cfg(feature = "test-utils")]
use jolt_prover::ProverError;
use jolt_transcript::FieldTranscript;
#[cfg(feature = "test-utils")]
use jolt_transcript::ProverTranscript;
use std::sync::{Arc, OnceLock};

/// Host or device-resident record source for one occupied port family.
pub(crate) enum FamilyPortRecords {
    Host(Arc<Vec<PortRecord>>),
    Resident { live: usize },
}

pub(crate) struct PreparedPortInput<'a> {
    pub records: FamilyPortRecords,
    pub bound: FamilyBound<'a>,
    pub pushed: &'a (dyn Fn(usize, PortView, usize) -> F128 + Sync),
}

/// One occupied family's witness and the bound values its members read.
pub struct PortFamilyWitness<'a> {
    /// At most `2^{m_P}` records; the rest of the record cube is dead.
    pub records: Arc<Vec<PortRecord>>,
    /// The values the RAM batches bound, from which each member's claimed
    /// sum follows as on the verifier.
    pub bound: FamilyBound<'a>,
    /// `ω_{P,π}` of a virtual view at row `ℓ + 2^ν g`.
    pub pushed: &'a (dyn Fn(usize, PortView, usize) -> F128 + Sync),
}

pub struct PreparedPorts {
    pub members: Vec<Box<dyn HostedProver>>,
    pub endpoints: PortEnds,
}

pub struct PortEnds {
    endpoints: Vec<Arc<OnceLock<PortEndpoint>>>,
}

#[cfg(feature = "test-utils")]
/// [`PortFamilyWitness::prove_linked`] with no late link.
pub fn prove_reduce_ports<T: FieldTranscript<F128> + ProverTranscript>(
    ports: &PortFamilies,
    witnesses: &[PortFamilyWitness<'_>],
    points: &PortPoints,
    fields: RamPortFields,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Option<(StandalonePortProof, PortClaims)>, BinaryJoltProverError> {
    let links = vec![None; witnesses.len()];
    prove_ports(
        ports,
        witnesses,
        &links,
        (points, fields),
        transcript,
        vectors,
    )
}

#[cfg(feature = "test-utils")]
fn prove_ports<T: FieldTranscript<F128> + ProverTranscript>(
    ports: &PortFamilies,
    witnesses: &[PortFamilyWitness<'_>],
    links: &FamilyLinks<'_>,
    inputs: (&PortPoints, RamPortFields),
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Option<(StandalonePortProof, PortClaims)>, BinaryJoltProverError> {
    let Some(PreparedPorts { members, endpoints }) =
        prepare_ports(ports, witnesses, links, inputs, transcript, vectors)?
    else {
        return Ok(None);
    };
    let error = |e| BinaryJoltProverError::Prover(ProverError::from(e));
    let degrees: Vec<_> = members.iter().map(|m| m.degrees()).collect();
    let schedule = HostSchedule::standalone(&degrees).map_err(BinaryJoltVerifierError::from)?;
    let schedule = degree_schedule(schedule.degrees()).map_err(error)?;
    let (recorded, outcomes) = prove_standalone(members, schedule, transcript).map_err(error)?;
    drop(outcomes);
    let (body, claims) = endpoints.finish(ports, None)?;
    Ok(Some((
        StandalonePortProof {
            body,
            rounds: recorded.proof,
        },
        claims,
    )))
}

pub fn prepare_ports<T: FieldTranscript<F128>>(
    ports: &PortFamilies,
    witnesses: &[PortFamilyWitness<'_>],
    links: &FamilyLinks<'_>,
    inputs: (&PortPoints, RamPortFields),
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Option<PreparedPorts>, BinaryJoltProverError> {
    let factored = vec![None; witnesses.len()];
    prepare_ports_factored(
        ports, witnesses, &factored, links, inputs, transcript, vectors,
    )
}

pub fn prepare_ports_factored<T: FieldTranscript<F128>>(
    ports: &PortFamilies,
    witnesses: &[PortFamilyWitness<'_>],
    factored: &[Option<&FactoredPortWeights>],
    links: &FamilyLinks<'_>,
    inputs: (&PortPoints, RamPortFields),
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Option<PreparedPorts>, BinaryJoltProverError> {
    let adapted: Vec<_> = witnesses
        .iter()
        .map(|w| PreparedPortInput {
            records: FamilyPortRecords::Host(Arc::clone(&w.records)),
            bound: w.bound,
            pushed: w.pushed,
        })
        .collect();
    prepare_ports_inner(
        ports,
        &adapted,
        factored,
        links,
        inputs,
        #[cfg(not(target_os = "zkvm"))]
        None,
        transcript,
        vectors,
    )
}

#[cfg(not(target_os = "zkvm"))]
#[expect(
    clippy::too_many_arguments,
    reason = "attaches replay metadata for device Bytecode verification alongside factored weights"
)]
pub(crate) fn prepare_ports_factored_with_replay<T: FieldTranscript<F128>>(
    ports: &PortFamilies,
    witnesses: &[PreparedPortInput<'_>],
    factored: &[Option<&FactoredPortWeights>],
    links: &FamilyLinks<'_>,
    inputs: (&PortPoints, RamPortFields),
    replay: PortReplaySpec,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Option<PreparedPorts>, BinaryJoltProverError> {
    prepare_ports_inner(
        ports,
        witnesses,
        factored,
        links,
        inputs,
        Some(replay),
        transcript,
        vectors,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "passes family witnesses, factored weights, links, replay metadata and transcript"
)]
fn prepare_ports_inner<T: FieldTranscript<F128>>(
    ports: &PortFamilies,
    witnesses: &[PreparedPortInput<'_>],
    factored: &[Option<&FactoredPortWeights>],
    links: &FamilyLinks<'_>,
    (points, fields): (&PortPoints, RamPortFields),
    #[cfg(not(target_os = "zkvm"))] mut replay: Option<PortReplaySpec>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<Option<PreparedPorts>, BinaryJoltProverError> {
    if [witnesses.len(), factored.len(), links.len()] != [ports.families().len(); 3] {
        let error = PortError::Geometry("one witness and link per occupied family");
        return Err(super::port(error).into());
    }
    if ports.is_empty() {
        return Ok(None);
    }
    let families = ports.families().iter().map(|geometry| &geometry.family);
    let draws = draw_parameters(families, fields, transcript, vectors)?;
    let mut members: Vec<Box<dyn HostedProver>> = Vec::new();
    let mut endpoints = Vec::with_capacity(witnesses.len());
    let families = ports
        .families()
        .iter()
        .zip(witnesses)
        .zip(factored)
        .zip(&draws)
        .zip(links);
    for ((((geometry, witness), &factored_weights), draws), link) in families {
        let family = &geometry.family;
        let family_code = family
            .lowering
            .straddle_family()
            .map(|kind| kind.kind())
            .or_else(|| geometry.kind().ok().map(|kind| u16::from(kind.kind())));
        let _setup = tracing::info_span!("mext.ports.setup", family = family_code).entered();
        let lane = vec![F128::zero(); family.lane_bits()];
        let reads =
            PortReads::compile(family, points, &lane, Some(&draws.mirror)).map_err(super::port)?;
        let bound = &witness.bound;
        let virtual_fold = bound.virtual_view.map_or(F128::zero(), |view| view.fold);
        let built =
            family_members(family, &reads, draws, virtual_fold, fields).map_err(super::port)?;
        let targets = member_targets(family, draws, bound).map_err(super::port)?;
        let link = (link.as_ref())
            .map_or(Ok(Vec::new()), |link| {
                family.link_members(&reads, points, link)
            })
            .map_err(super::port)?;
        let built = built
            .iter()
            .zip(targets)
            .chain(link.iter().map(|(m, t)| (m, *t)));
        let (built, inputs): (Vec<_>, Vec<_>) = built.unzip();
        let endpoint = Arc::new(OnceLock::new());
        match &witness.records {
            FamilyPortRecords::Host(records) => {
                let tw = PortWitness {
                    family,
                    points,
                    records,
                    mirror: Some(&draws.mirror),
                    pushed: witness.pushed,
                };
                let tables = tw.family_with_factored(&built, factored_weights)?;
                let mut send = Some(FamilySend {
                    family: family.clone(),
                    points: points.clone(),
                    mirror: draws.mirror.clone(),
                    opened: tables.opened,
                    tables: tables.tables,
                    endpoint: Arc::clone(&endpoint),
                    #[cfg(not(target_os = "zkvm"))]
                    replay: replay.take(),
                });
                for (inner, input) in tables.provers.into_iter().zip(inputs) {
                    members.push(Box::new(Carrier {
                        body: CarrierBody::Host(inner),
                        input,
                        send: send.take(),
                        family_code,
                    }));
                }
            }
            FamilyPortRecords::Resident { live } => {
                let tw = PortWitness {
                    family,
                    points,
                    records: &[],
                    mirror: Some(&draws.mirror),
                    pushed: witness.pushed,
                };
                let symbolic = tw.family_symbolic(&built, *live)?;
                let mut send = Some(FamilySend {
                    family: family.clone(),
                    points: points.clone(),
                    mirror: draws.mirror.clone(),
                    opened: symbolic.opened,
                    tables: symbolic.tables,
                    endpoint: Arc::clone(&endpoint),
                    #[cfg(not(target_os = "zkvm"))]
                    replay: replay.take(),
                });
                for (member, input) in inputs.into_iter().enumerate() {
                    members.push(Box::new(Carrier {
                        body: CarrierBody::Symbolic {
                            family: Arc::clone(&symbolic.family),
                            member,
                        },
                        input,
                        send: send.take(),
                        family_code,
                    }));
                }
            }
        }
        endpoints.push(endpoint);
    }
    Ok(Some(PreparedPorts {
        members,
        endpoints: PortEnds { endpoints },
    }))
}

impl PortEnds {
    pub fn finish(
        self,
        ports: &PortFamilies,
        program_shape: Option<ProgramShape>,
    ) -> Result<(PortBatchProof, PortClaims), BinaryJoltProverError> {
        let endpoints = self
            .endpoints
            .into_iter()
            .map(|endpoint| Arc::into_inner(endpoint).and_then(OnceLock::into_inner))
            .collect::<Option<Vec<_>>>()
            .ok_or(super::port(PortError::Geometry(
                "a family without a sending member",
            )))?;
        let fields = endpoints
            .iter()
            .map(|endpoint| endpoint.values.clone())
            .collect();
        let claims = PortClaims::new(ports.families(), endpoints).map_err(super::port)?;
        Ok((
            PortBatchProof {
                program_shape,
                fields,
            },
            claims,
        ))
    }
}
