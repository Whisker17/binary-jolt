use super::*;
#[cfg(not(target_os = "zkvm"))]
use crate::{bitz::bridge::ports::HashGathers, stages::link::keccak::framework::KeccakChain};

pub(super) struct OuterSetup<'a> {
    pub(super) vectors: VectorProver,
    pub(super) family: Option<FamilyInput<'a>>,
    #[cfg(not(target_os = "zkvm"))]
    pub(super) keccak_chain: Option<KeccakChain<'a>>,
    #[cfg(not(target_os = "zkvm"))]
    pub(super) hash_gathers: Option<HashGathers>,
    pub(super) execution: &'a ProofExecution,
    pub(super) integer_run: Option<IntegerRun>,
    pub(super) bigint: BigintSchedule<'a>,
}

/// A proof's batches and openings over its kernel session, whose finalization
/// then decides the result: every exit here, by `?` or otherwise, returns
/// through it.
#[expect(
    clippy::too_many_arguments,
    reason = "the committed proof's inputs and commitment, passed through unchanged"
)]
pub(in crate::prover) fn prove_batches<
    S: BitsCommitmentProver,
    T: PreparedTranscript,
    D: DigitWord,
    A: ProverAdvice,
    B: ProvingBackend,
>(
    preprocessing: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<
        '_,
        F128,
        BinaryJoltBackend<F128, D>,
        BinaryJoltPlane,
        BinaryProofState<D>,
    >,
    mut transcript: T,
    state: B::Oracle<S>,
    geometry: BitsGeometry,
    committed: (u8, u64, S::Commitment, InitialRam<'_>, &[u64]),
    witness: BinaryWitnessView<'_>,
    observe: &mut impl FnMut(&'static str),
    source_through_slots: Span,
    (mut family, execution): (Option<FamilyInput<'_>>, &ProofExecution),
    advice: A,
    proving: &B,
) -> Result<(Vec<u8>, T), BinaryJoltProverError> {
    let setup = tracing::info_span!("rv64i.family.setup").entered();
    #[cfg(not(feature = "test-utils"))]
    let mut wire = Wire::default();
    #[cfg(feature = "test-utils")]
    let mut wire = crate::prover::wire_log::start();
    header::start(checked, &advice, &committed.2, &mut wire)?;
    let coverage_slot = execution.coverage();
    let mut vectors = VectorProver::for_statement(checked.phase_plan()?);
    #[cfg(not(target_os = "zkvm"))]
    let keccak_geometry = checked
        .keccak_link_geometry()
        .map_err(BinaryJoltVerifierError::from)?;
    drop(setup);
    #[cfg(not(target_os = "zkvm"))]
    let mut keccak_chain = {
        use crate::prover::backend::PortPartition;

        let tables = checked.families().keccak_ports();
        if tables.is_empty() {
            None
        } else {
            let _keccak =
                tracing::info_span!("rv64i.keccak.native_stream", part = "setup").entered();
            let missing = || BinaryJoltVerifierError::from(ProofDecodeError::ProofShape);
            let input = family.as_ref().ok_or_else(missing)?;
            let partitions = tables
                .iter()
                .zip(&keccak_geometry)
                .map(|(table, geometry)| {
                    let shape = &table.shape;
                    let records = input
                        .witness
                        .keccak_port_records(shape.partition())
                        .ok_or_else(missing)?;
                    Ok::<_, BinaryJoltVerifierError>(PortPartition {
                        shape,
                        geometry,
                        records,
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Some(KeccakChain::new(
                partitions,
                witness.ram_port_events(),
                checked.chains().map_err(BinaryJoltVerifierError::from)?,
            )?)
        }
    };
    let integer_slot = coverage_slot.and_then(|slot| slot.integer.as_ref());
    if checked.families().has_integer_records()
        && (integer_slot.is_some() || checked.bigint_plan().is_some())
    {
        let _bitz = tracing::info_span!("rv64i.bitz", part = "prepare").entered();
        proving.prepare_integer_trace(kernels, witness)?;
    }
    let prepare = || {
        let integer_run = integer_slot
            .map(|slot| {
                let _bitz = tracing::info_span!("rv64i.bitz", part = "prove").entered();
                ProofExecution::prove_integer(
                    checked,
                    slot,
                    proving,
                    &mut transcript,
                    &mut wire,
                    #[cfg(not(target_os = "zkvm"))]
                    keccak_chain
                        .as_mut()
                        .filter(|chain| chain.has_shared_ticks())
                        .map(|chain| (chain, &mut vectors)),
                )
            })
            .transpose()?;
        if integer_run.as_ref().is_some_and(IntegerRun::is_resident) {
            return Err(BinaryJoltVerifierError::from(ProofDecodeError::ProofShape).into());
        }
        BigintSchedule::prepare(
            checked,
            kernels.session().proof_scope(),
            witness.cycle_count(),
            family.as_mut(),
            integer_run,
            proving,
            (&mut transcript, &mut vectors, &mut wire),
            #[cfg(not(target_os = "zkvm"))]
            keccak_chain
                .as_mut()
                .filter(|chain| chain.has_shared_ticks()),
        )
    };
    let (integer_run, bigint) = proving.with_outer_preparation(
        checked,
        kernels.session().proof_scope(),
        witness,
        prepare,
    )?;
    if integer_run.as_ref().is_some_and(IntegerRun::is_resident) {
        return Err(BinaryJoltVerifierError::from(ProofDecodeError::ProofShape).into());
    }
    #[cfg(not(target_os = "zkvm"))]
    let hash_gathers = keccak_chain
        .as_mut()
        .map(|chain| {
            let _keccak =
                tracing::info_span!("rv64i.keccak.native_stream", part = "prove").entered();
            chain.prove_native_stream((&mut transcript, &mut vectors), proving, &mut wire)?;
            let gathers = chain.register_ram(&mut transcript)?;
            let bigint_ported = checked
                .families()
                .bigint_placement()
                .map_or(0, |placement| placement.ported().count());
            HashGathers::new(
                gathers,
                chain.gather_providers(),
                bigint_ported,
                1 << checked.log_T(),
            )
        })
        .transpose()?;
    #[cfg(feature = "test-utils")]
    kernels
        .session()
        .preparation()
        .step_fault("spartan.outer")
        .map_err(|error| BinaryJoltProverError::Prover(error.into()))?;
    observe("spartan.outer");
    prove_from_outer(
        preprocessing,
        checked,
        kernels,
        transcript,
        state,
        geometry,
        (wire, committed.3, committed.4),
        observe,
        source_through_slots,
        OuterSetup {
            vectors,
            family,
            #[cfg(not(target_os = "zkvm"))]
            keccak_chain,
            #[cfg(not(target_os = "zkvm"))]
            hash_gathers,
            execution,
            integer_run,
            bigint,
        },
        witness,
        advice,
        proving,
    )
}
