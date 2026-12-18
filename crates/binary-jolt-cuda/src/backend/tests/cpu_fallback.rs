use super::*;
use crate::device::telemetry::Producer;
use crate::device::ExpandCapacity;
#[cfg(feature = "cuda")]
use binary_jolt_pcs::backend::CheckedCommitShape;
use binary_jolt_prover::backend::BinaryJoltBackend;
#[cfg(not(feature = "cuda"))]
use binary_jolt_prover::commitment::transparent::TransparentBits as SecondScheme;
use binary_jolt_prover::prover::prove_owned;
use binary_jolt_prover::test_programs::{program_fixture, Program};
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::hash_suite::HashSuite;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::params::TraceOpening;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::whir::WhirBits as SecondScheme;

// keep: (b) even a nested submission inside a witness producer counts only once.
#[test]
fn nested_batches_do_not_charge_the_parent_producer() {
    let (_, events) = observe_batch(Stage::Bitz, || {
        telemetry::child(Stage::Bitz, Producer::WitnessPayload, || {
            telemetry::called("bjg_payload");
            let (_, inner) = observe_batch(Stage::Commit, || {
                telemetry::called("bjg_commit");
                Ok::<(), ()>(())
            });
            assert_eq!(inner[0].traffic.launches, 1);
            Ok::<(), ()>(())
        })
    });
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].traffic.launches, 1);
    assert_eq!(events[1].traffic.launches, 0);
}

// keep: (b) a second live oracle cannot redirect the first proof's batches or opening.
#[test]
#[cfg(not(feature = "cuda"))]
fn overlapping_cpu_oracles_keep_separate_reports() -> Result<(), Box<dyn StdError>> {
    let (statement, prep, first) = program_fixture(Program::CountingLoop, 7);
    let (_, _, second) = program_fixture(Program::CountingLoop, 7);
    let checked = CheckedInputs::of_statement(
        &prep,
        &statement,
        second.trace_exponent()?,
        u8::try_from(second.layout().log_K_ram())?,
        second.final_pc(),
    )?;
    let shape = Shape::new(10, 1, Vec::new());
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let commit = || {
        let rows = session
            .ingress(&checked, TraceRows::Host(second.bits()))
            .map_err(scheme)?;
        session.commit_trace(
            TraceCommit::<SecondScheme> {
                setup: &(),
                suite: HashSuite::default(),
                parameters: &(),
                geometry: BitsGeometry {
                    log_rows: second.bits().len().ilog2() as usize,
                },
                trace_opening: TraceOpening::Public,
            },
            rows,
            &mut recorded_fixture(b"overlapping-commit"),
            CommitExecution::Cpu,
        )
    };
    let mut live = None;
    let _ = prove_owned(
        &prep,
        &statement,
        first,
        &BinaryJoltBackend::optimized(),
        &session,
        |phase| {
            if phase == "spartan.outer" {
                live = Some(commit());
            }
        },
    )?;
    let (_, oracle) = live.ok_or("second commit did not run")??;
    let reports = session.executions();
    assert_eq!(reports.len(), 2);
    assert_eq!(
        reports[1]
            .events
            .iter()
            .map(|e| e.stage)
            .collect::<Vec<_>>(),
        [Stage::Ingress, Stage::Commit]
    );
    for stage in [
        Stage::Expand,
        Stage::Outer,
        Stage::Slots,
        Stage::Cycles,
        Stage::Read,
        Stage::Value,
        Stage::Bytecode,
        Stage::Reduce,
        Stage::Open,
    ] {
        assert_eq!(
            reports[0]
                .events
                .iter()
                .filter(|e| e.stage == stage)
                .count(),
            1,
            "{stage:?}"
        );
    }
    drop(oracle);
    Ok(())
}

// keep: (b) a nested fallback must leave subsequent batches on the outer proof.
#[test]
#[cfg(not(feature = "cuda"))]
fn nested_cpu_proof_restores_outer_accounting() -> Result<(), Box<dyn StdError>> {
    let (statement, prep, witness) = program_fixture(Program::CountingLoop, 7);
    let (_, _, nested) = program_fixture(Program::CountingLoop, 7);
    let shape = Shape::new(10, 1, Vec::new());
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let kernels = BinaryJoltBackend::optimized();
    let mut inner = Some(nested);
    let mut result = None;
    let _ = prove_owned(&prep, &statement, witness, &kernels, &session, |phase| {
        if phase == "router.slots" {
            if let Some(witness) = inner.take() {
                result = Some(prove_owned(
                    &prep,
                    &statement,
                    witness,
                    &kernels,
                    &session,
                    |_| {},
                ));
            }
        }
    })?;
    let _ = result.ok_or("nested proof did not run")??;
    let reports = session.executions();
    assert_eq!(reports.len(), 2);
    assert_ne!(reports[0].scope, reports[1].scope);
    for proof in reports {
        for stage in [
            Stage::Ingress,
            Stage::Commit,
            Stage::Outer,
            Stage::Slots,
            Stage::Reduce,
            Stage::Open,
        ] {
            assert_eq!(
                proof
                    .events
                    .iter()
                    .filter(|event| event.stage == stage)
                    .count(),
                1
            );
        }
    }
    Ok(())
}

// keep: (b) a proof that could not stage its rows leaves a later commit's rows available for expansion
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: native CUDA runner")]
fn late_cpu_outer_preserves_the_next_proofs_rows() -> Result<(), Box<dyn StdError>> {
    let (statement, preprocessing, first) = program_fixture(Program::CountingLoop, 7);
    let (_, _, second) = program_fixture(Program::CountingLoop, 10);
    let cycles = second.cycle_count();
    let mut shape = Shape::new(
        cycles.ilog2(),
        (second.bits().len() / cycles) as u32,
        Vec::new(),
    );
    shape.expand(ExpandCapacity::for_trace(
        cycles.ilog2(),
        second.layout().configuration().zicclsm(),
        second.bytecode().rows().len(),
    ))?;
    let parameters = &Default::default();
    let commit = || TraceCommit::<SecondScheme> {
        setup: &(),
        suite: HashSuite::default(),
        parameters,
        geometry: BitsGeometry {
            log_rows: second.bits().len().ilog2() as usize,
        },
        trace_opening: TraceOpening::Public,
    };
    #[cfg(feature = "cuda")]
    {
        let commit = commit();
        shape.commit(
            &CheckedCommitShape::trace(commit.geometry, *commit.parameters, commit.trace_opening)?
                .with_hash_suite(commit.suite),
        )?;
    }
    #[cfg(feature = "cuda")]
    let backend = CudaBackend::new(0, &shape)?;
    #[cfg(not(feature = "cuda"))]
    let backend = CudaBackend::emulated(&shape)?;
    let session = backend.session(&shape)?;
    let mut second_oracle = Ok(None);
    let _ = prove_owned(
        &preprocessing,
        &statement,
        first,
        &BinaryJoltBackend::optimized(),
        &session,
        |phase| {
            if phase == "spartan.outer" {
                assert_eq!(session.device_work().ingress, 0);
                second_oracle = session
                    .stage_ingress(TraceRows::Host(second.bits()))
                    .map_err(scheme)
                    .and_then(|rows| {
                        session.commit_trace(
                            commit(),
                            rows,
                            &mut recorded_fixture(b"late-cpu-outer"),
                            CommitExecution::Cpu,
                        )
                    })
                    .map(|(_, oracle)| Some(oracle));
            }
        },
    )?;
    let Some(oracle) = second_oracle? else {
        return Err("the second proof did not commit".into());
    };
    assert_eq!(
        matches!(&oracle, CudaOracle::Device(_)),
        cfg!(feature = "cuda")
    );
    assert!(session
        .take_staged()
        .is_some_and(|rows| { rows.holds(session.context.whir_workspace(), second.bits()) }));
    Ok(())
}
