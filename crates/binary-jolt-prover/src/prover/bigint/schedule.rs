//! Scheduling for the bigint fixture's hosted rounds and original-root reads.

use super::super::batches::FamilyInput;
use super::super::{PreparedTranscript, ProofExecution};
use super::ResidentBigintRun;
use crate::bitz::bridge::bigint::{collect_prefix_outcomes, Finished, Run};
use crate::bitz::bridge::bigint_record::PointerRows;
use crate::bitz::bridge::committed::G2Run;
use crate::bitz::bridge::cycles::CycleRegistration;
use crate::bitz::front::{shape, IntegerRun};
use crate::error::BinaryJoltProverError;
use crate::family::BigintRecordSource;
use crate::plane::{BinaryJoltPlane, DigitWord};
use crate::prover::backend::ProvingBackend;
#[cfg(not(target_os = "zkvm"))]
use crate::stages::link::keccak::framework::KeccakChain;
use crate::state::{BinaryProofState, HostMembers, MemberGroup, ProofScope, TakeHostedOutcomes};
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::bitz::bigint::reads::advice_claims;
use binary_jolt_verifier::bitz::bridge::bigint::BigintCycleValues;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::bitz::bridge::ports::PortPrefix;
use binary_jolt_verifier::bitz::front::FrontError;

use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::stages::memory::bytecode::verify::BigintLaneClaims;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
use binary_jolt_verifier::stages::reduce::cycles::{
    bits_reduction::BitsColumnClaim, family::TensorClaim,
};
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use jolt_field::F128;
use jolt_kernels::KernelContext;

// Resident callbacks need the concrete phase cursor to validate replay receipts.
fn resident_phase<R>(
    vectors: &mut VectorProver,
    wire: &mut Wire,
    label: &'static str,
    run: impl FnOnce(&mut VectorProver) -> Result<R, BinaryJoltProverError>,
) -> Result<R, BinaryJoltProverError> {
    let start = vectors.checkpoint();
    let result = run(vectors)?;
    let (nonces, _) = vectors.replay_slice(start);
    for word in nonces.0 {
        wire.append(label, "nonce", &word.to_le_bytes());
    }
    Ok(result)
}

enum BigintRun {
    Host(Box<Run>),
    Resident(Box<dyn ResidentBigintRun>),
}

pub(in crate::prover) struct Schedule<'a> {
    families: &'a FamilyDescriptor,
    run: Option<BigintRun>,
}

impl<'a> Schedule<'a> {
    #[expect(
        clippy::too_many_arguments,
        reason = "proof scope, witness, execution, backend, transcript, and optional shared Keccak chain"
    )]
    pub(in crate::prover) fn prepare(
        checked: &'a CheckedInputs<'_, impl BitsCommitmentScheme>,
        proof: ProofScope,
        active_cycles: usize,
        mut family: Option<&mut FamilyInput<'_>>,
        integer: Option<IntegerRun>,
        proving: &impl ProvingBackend,
        (transcript, vectors, wire): (&mut impl PreparedTranscript, &mut VectorProver, &mut Wire),
        #[cfg(not(target_os = "zkvm"))] mut chain: Option<&mut KeccakChain<'_>>,
    ) -> Result<(Option<IntegerRun>, Self), BinaryJoltProverError> {
        let setup = checked
            .layout()
            .configuration()
            .xbigint()
            .then(|| tracing::info_span!("rv64i.bigint", part = "setup").entered());
        let mut schedule = Self {
            families: checked.families(),
            run: None,
        };
        let Some(source) = family
            .as_deref()
            .and_then(|family| family.witness.bigint_source())
        else {
            if checked.layout().configuration().xbigint() {
                proving.prepare_bigint_resident(
                    checked,
                    proof,
                    active_cycles,
                    family.as_deref().map(|f| f.witness),
                    transcript,
                )?;
            }
            return Ok((integer, schedule));
        };
        if checked.bigint_plan().is_none() {
            proving.prepare_bigint_resident(
                checked,
                proof,
                active_cycles,
                family.as_deref().map(|f| f.witness),
                transcript,
            )?;
            return Ok((integer, schedule));
        }
        if integer.is_some() {
            return Err(shape());
        }
        if let Some(input) = family.as_deref_mut() {
            if let Some(promoted) =
                proving.promote_bigint_resident(checked, proof, input.witness)?
            {
                input.set_promoted_bigint(promoted);
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        let vectors_before = vectors.drawn_elements();
        let family_witness = family.as_deref().map(|f| f.witness);
        let resident_source = family.as_deref().and_then(FamilyInput::resident_bigint);
        drop(setup);
        // Xbigint runs the shared BitZ front here, before registering the bridge.
        let bitz = tracing::info_span!("rv64i.bitz", part = "prove").entered();
        let arithmetic = if let Some(resident) = resident_source {
            #[cfg(not(target_os = "zkvm"))]
            if let Some(chain) = chain.as_deref_mut() {
                chain.prove_ticked_resident_deferred(
                    (transcript, vectors),
                    |transcript, vectors, keccak| {
                        proving.prepare_bigint_resident(
                            checked,
                            proof,
                            active_cycles,
                            family_witness,
                            transcript,
                        )?;
                        proving.prove_bigint_resident(
                            checked,
                            resident.bridge().as_ref(),
                            transcript,
                            vectors,
                            Some(keccak),
                            wire,
                        )
                    },
                )?
            } else {
                proving.prepare_bigint_resident(
                    checked,
                    proof,
                    active_cycles,
                    family_witness,
                    transcript,
                )?;
                proving.prove_bigint_resident(
                    checked,
                    resident.bridge().as_ref(),
                    transcript,
                    vectors,
                    None,
                    wire,
                )?
            }
            #[cfg(target_os = "zkvm")]
            {
                proving.prepare_bigint_resident(
                    checked,
                    proof,
                    active_cycles,
                    family_witness,
                    transcript,
                )?;
                proving.prove_bigint_resident(
                    checked,
                    resident.bridge().as_ref(),
                    transcript,
                    vectors,
                    wire,
                )?
            }
        } else {
            let BigintRecordSource::Host(records) = source else {
                return Err(shape());
            };
            proving.prepare_bigint_resident(
                checked,
                proof,
                active_cycles,
                family_witness,
                transcript,
            )?;
            ProofExecution::prove_bigint(
                checked,
                records,
                proving,
                transcript,
                wire,
                #[cfg(not(target_os = "zkvm"))]
                chain.as_deref_mut().map(|chain| (chain, &mut *vectors)),
            )?
        };
        drop(bitz);
        let _register = tracing::info_span!("rv64i.bigint", part = "register").entered();
        #[cfg(not(target_os = "zkvm"))]
        if let Some(chain) = chain {
            let proof_fields = chain.split_field_count().ok_or_else(shape)?;
            let vector_draws = vectors
                .drawn_elements()
                .checked_sub(vectors_before)
                .ok_or_else(shape)?;
            proving.record_shared_keccak_split(checked, vector_draws, proof_fields)?;
        }
        let normalized = arithmetic.host_normalized()?;
        if schedule.families.has_bigint_records() {
            schedule.run = Some(if let Some(resident) = resident_source {
                BigintRun::Resident(resident_phase(
                    vectors,
                    wire,
                    "bigint.registration",
                    |vectors| {
                        proving.register_bigint_resident(
                            checked,
                            resident.bridge().as_ref(),
                            normalized,
                            transcript,
                            vectors,
                        )
                    },
                )?)
            } else {
                let BigintRecordSource::Host(records) = source else {
                    return Err(shape());
                };
                proving.check_host_bigint_registration(checked)?;
                BigintRun::Host(Box::new(Run::register(
                    schedule.families,
                    records,
                    normalized,
                    (
                        transcript,
                        &mut vectors.writing(|word| {
                            wire.append("bigint.registration", "nonce", &word.to_le_bytes());
                        }),
                    ),
                )?))
            });
        }
        Ok((Some(arithmetic), schedule))
    }

    pub(in crate::prover) fn prefix<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        let Some(run) = &mut self.run else {
            return Ok(());
        };
        match run {
            BigintRun::Host(run) => run.queue_prefix(kernels),
            BigintRun::Resident(run) => {
                let members = run.prefix_members()?;
                kernels.apply_state(HostMembers {
                    group: MemberGroup::BigintPrefix,
                    members,
                });
                Ok(())
            }
        }
    }

    pub(in crate::prover) fn cycles<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        slot_point: &[F128],
        integer: Option<&mut G2Run>,
        hash_residual: F128,
        scalar: Option<CycleRegistration>,
    ) -> Result<(), BinaryJoltProverError> {
        let r_bit = slot_point.get(..6).ok_or_else(shape)?;
        if let Some(run) = &mut self.run {
            match run {
                BigintRun::Host(run) => {
                    run.finish_prefix(kernels, r_bit, hash_residual)?;
                    let registration = if let Some(integer) = integer {
                        integer.finish_prefix(kernels, r_bit)?;
                        let bigint = run.cycle_registration(self.families)?;
                        match integer.host_cycle_registration()? {
                            Some(registration) => registration.join(bigint)?,
                            None => bigint,
                        }
                    } else {
                        run.cycle_registration(self.families)?
                    };
                    registration.with_scalar(scalar)?.queue(kernels)?;
                }
                BigintRun::Resident(run) => {
                    let outcomes =
                        kernels.apply_state(TakeHostedOutcomes(MemberGroup::BigintPrefix));
                    let (pending, exit, exit_fields) = collect_prefix_outcomes(
                        &outcomes,
                        run.registered().gathers().len(),
                        r_bit,
                        hash_residual,
                    )?;
                    run.finish_prefix(
                        &pending.r_bit,
                        &pending.alphas,
                        exit,
                        exit_fields,
                        pending.residual,
                    )?;
                    let member = run.cycle_member(self.families)?;
                    let native = if let Some(integer) = integer {
                        integer.finish_prefix(kernels, r_bit)?;
                        integer.host_cycle_registration()?
                    } else {
                        None
                    };
                    match (native, scalar) {
                        (Some(registration), scalar) => {
                            registration.queue_joined_resident(member, scalar, kernels)?;
                        }
                        (None, Some(scalar)) => {
                            scalar.queue_after_resident(member, kernels)?;
                        }
                        (None, None) => {
                            kernels.apply_state(HostMembers {
                                group: MemberGroup::Gather,
                                members: vec![member],
                            });
                        }
                    }
                }
            }
        } else if let Some(integer) = integer {
            integer.finish_prefix(kernels, r_bit)?;
            if let Some(scalar) = scalar {
                match integer.host_cycle_registration()? {
                    Some(registration) => registration.with_scalar(Some(scalar))?.queue(kernels)?,
                    None => scalar.queue(kernels)?,
                }
            } else {
                integer.queue_cycles(kernels)?;
            }
        } else if let Some(scalar) = scalar {
            scalar.queue(kernels)?;
        }
        Ok(())
    }

    /// The bridge's `c_mem` and (when `include_words` is true) its word weights,
    /// which batch `memory.read` folds in as one target.
    #[cfg(not(target_os = "zkvm"))]
    pub(in crate::prover) fn memory(
        &self,
        include_words: bool,
    ) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError> {
        match &self.run {
            Some(BigintRun::Host(run)) => run.memory(include_words),
            Some(BigintRun::Resident(run)) => {
                if include_words {
                    run.memory()
                } else {
                    run.memory_target()
                }
            }
            None => Ok(None),
        }
    }

    pub(in crate::prover) fn finish<B: ?Sized, D: DigitWord>(
        self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
        cycle_point: &[F128],
        integer: Option<&mut G2Run>,
        (transcript, vectors, wire): (&mut impl PreparedTranscript, &mut VectorProver, &mut Wire),
    ) -> Result<Output, BinaryJoltProverError> {
        let finished = if let Some(run) = self.run {
            let outcome = Run::cycle_values(kernels, cycle_point)?;
            let fields = match integer {
                Some(integer) if integer.has_gathers() => integer.finish_mixed_cycle_outcome(
                    &outcome.point,
                    outcome.output_claims,
                    cycle_point,
                )?,
                _ => outcome.output_claims,
            };
            let cycle = BigintCycleValues::from_fields(&fields, self.families)
                .map_err(BinaryJoltVerifierError::from)?;
            let finished = match run {
                BigintRun::Host(run) => run.prepare_records(
                    self.families,
                    cycle,
                    cycle_point,
                    (
                        transcript,
                        &mut vectors.writing(|word| {
                            wire.append("bigint.records", "nonce", &word.to_le_bytes());
                        }),
                    ),
                )?,
                BigintRun::Resident(run) => Finished::from_resident(resident_phase(
                    vectors,
                    wire,
                    "bigint.records",
                    |vectors| {
                        run.prepare_records(
                            self.families,
                            cycle,
                            cycle_point,
                            transcript.integer_prover_transcript(),
                            vectors,
                        )
                    },
                )?)?,
            };
            Some(finished)
        } else {
            if let Some(integer) = integer {
                integer.finish_cycles(kernels, cycle_point)?;
            }
            None
        };
        Ok(Output { finished })
    }
}

pub(in crate::prover) struct Output {
    finished: Option<Finished>,
}

impl Output {
    pub(in crate::prover) fn queue_records<B: ?Sized, D: DigitWord>(
        &mut self,
        family: Option<&FamilyInput<'_>>,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        if let Some(finished) = &mut self.finished {
            let rows = family.map_or(PointerRows::Device, |family| family.tables().pointer_rows());
            finished.queue_records(rows, kernels)?;
        }
        Ok(())
    }

    pub(in crate::prover) fn finish_records<B: ?Sized, D: DigitWord>(
        &mut self,
        kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    ) -> Result<(), BinaryJoltProverError> {
        if let Some(finished) = &mut self.finished {
            finished.finish_records(kernels)?;
        }
        Ok(())
    }

    /// The bridge's cycle values, whose port-mode class counts join advice
    /// coverage.
    pub(in crate::prover) fn cycle(&self) -> Option<&BigintCycleValues> {
        self.finished.as_ref().map(|finished| &finished.proof.cycle)
    }

    #[cfg(not(target_os = "zkvm"))]
    pub(in crate::prover) fn port_prefix(
        &self,
        families: &FamilyDescriptor,
    ) -> Result<Option<PortPrefix<'_>>, BinaryJoltProverError> {
        match self.finished.as_ref().zip(families.bigint_placement()) {
            Some((finished, placement)) => finished.port_prefix(placement),
            None => Ok(None),
        }
    }

    pub(in crate::prover) fn lane_claims(&self) -> Option<BigintLaneClaims> {
        self.finished.as_ref().map(|finished| BigintLaneClaims {
            lane: finished.proof.cycle.lane,
            owned_tag: finished.proof.cycle.owned_tag,
        })
    }

    pub(in crate::prover) fn take_columns(&mut self) -> Option<BitsColumnClaim<F128>> {
        self.finished
            .as_mut()
            .and_then(|finished| finished.columns.take())
    }

    /// The bigint advice and bridge reads `reduce.cycles` takes, `None` when
    /// there are none.
    pub(in crate::prover) fn take_claims(
        &mut self,
        checked: &CheckedInputs<'_, impl BitsCommitmentScheme>,
        run: Option<&IntegerRun>,
    ) -> Result<Option<Vec<TensorClaim>>, BinaryJoltProverError> {
        let (Some(placement), Some(run)) = (checked.families().bigint_placement(), run) else {
            return Ok(None);
        };
        let _span = tracing::info_span!("mext.reduce_cycles.claims", family = "Bigint").entered();
        let layout = checked.bigint_layout().ok_or_else(shape)?;
        let mut reads = advice_claims(layout, run.host_normalized()?, placement)
            .map_err(FrontError::from)
            .map_err(BinaryJoltVerifierError::from)?;
        if let Some(finished) = &mut self.finished {
            reads.append(&mut finished.claims);
        }
        Ok((!reads.is_empty()).then_some(reads))
    }
}
