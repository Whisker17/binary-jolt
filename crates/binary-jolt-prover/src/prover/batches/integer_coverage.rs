use super::*;
use crate::bitz::bridge::committed::G2Run;
use binary_jolt_verifier::grinding::VectorChallenges;

impl ProofExecution {
    pub(super) fn register_integer_coverage<T: PreparedTranscript>(
        &self,
        checked: &CheckedInputs<'_, impl BitsCommitmentProver>,
        family: Option<&FamilyInput<'_>>,
        integer_run: Option<&IntegerRun>,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Option<G2Run>, BinaryJoltProverError> {
        self.coverage()
            .map(|slot| {
                let placement = checked.families().integer_placement().ok_or(
                    BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape),
                )?;
                let host_records = || {
                    slot.records.as_ref().ok_or_else(|| {
                        ProverError::from(KernelError::InvariantViolation {
                            reason: "host integer proof has no host records",
                        })
                    })
                };
                let witness = integer_bridge_witness(slot, family);
                if placement.pointer().is_none() {
                    return G2Run::register(
                        host_records()?,
                        placement,
                        Vec::new(),
                        None,
                        (transcript, vectors),
                    );
                }
                let witness = witness.ok_or_else(|| {
                    ProverError::from(KernelError::InvariantViolation {
                        reason: "integer class columns have no trace witness",
                    })
                })?;
                let endpoints = integer_run
                    .map(|run| {
                        Ok::<_, BinaryJoltProverError>(run.host_normalized()?.native.as_slice())
                    })
                    .transpose()?;
                let mut sources = vec![SourceId::Advice, SourceId::Imm];
                for endpoint in endpoints.into_iter().flatten() {
                    if !sources.contains(&endpoint.claim.source) {
                        sources.push(endpoint.claim.source);
                    }
                }
                let read_plan = endpoints
                    .map(|_| {
                        checked
                            .prepared_integer()
                            .map(|prepared| prepared.read_plan())
                    })
                    .transpose()?;
                let reads = read_plan.map_or(&[][..], |plan| plan.reads());
                let columns = NativeColumns::new(witness, checked.log_T(), &sources, reads)?;
                let arithmetic =
                    endpoints
                        .zip(read_plan)
                        .map(|(endpoints, read_plan)| ArithmeticSources {
                            endpoints,
                            reads: columns.reads,
                            read_plan,
                        });
                G2Run::register(
                    host_records()?,
                    placement,
                    columns.sources,
                    arithmetic,
                    (transcript, vectors),
                )
            })
            .transpose()
    }
}
