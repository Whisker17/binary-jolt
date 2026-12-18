//! Bytecode pair-sum hand-off and rejection contracts.
use crate::{execute::run_in_pool, support};

#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::lanes::{IMM_LOW, PC_PLUS_IMM_LOW, RD, RS1};
use binary_jolt_kernels::memory::{row_weights, RowWeight};
use binary_jolt_prover::state::{BinaryProofState, WithState};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{
        transparent::{TransparentBits, TransparentError},
        PcsDispatchError,
    },
    error::BinaryJoltProverError,
    optimized::address::BytecodeReadAddressPrepare,
    plane::{BinaryJoltPlane, BinaryWitnessView},
    prover::prove,
    stages::{
        memory::bytecode as memory_bytecode, memory::read as memory_read,
        router::cycles as router_cycles,
    },
};
use binary_jolt_verifier::{
    stages::memory::bytecode::{
        BytecodeReadAddress, BytecodeReadAddressInputClaims, BytecodeReadAddressOutputClaims,
    },
    statement::CheckedInputs,
};
use jolt_field::{One, Zero, F128};
use jolt_kernels::KernelContext;
use jolt_kernels::{
    KernelError, LifecycleViolation, PrepareKernelWithPlane, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_prover::ProverError;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::{stages::relations::ConcreteSumcheck, VerifierError};
use std::sync::Arc;
use support::narrow;

// keep: (a) both optimized producers leave one handle for the bytecode batch's exclusive take
#[test]
fn bytecode_batch_takes_uniquely_held_row_weights() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let backend = BinaryJoltBackend::optimized();
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .unwrap();
    let mut context = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
        &backend,
        Box::new(narrow(&witness).plane_view()),
        support::proof_state(&preprocessing, &witness),
    );
    let (_, router) = router_cycles::prove(
        &checked,
        &mut context,
        (
            &mut reference.router_cycles.transcript.fork(),
            &mut reference.router_cycles.vectors.clone(),
        ),
        &reference.spartan_outer.output,
        &reference.router_slots.output,
    )
    .unwrap();
    let (_, read) = memory_read::prove(
        &checked,
        &mut context,
        &mut reference.memory_read.transcript.fork(),
        &mut reference.memory_read.vectors.clone(),
        &reference.router_slots.output,
        &router,
    )
    .unwrap();

    let slots = context.session().slots();
    let (_, router_weights) = slots.router_weights.held().unwrap();
    let (_, read_weights) = slots.read_weights.held().unwrap();
    assert_eq!(Arc::strong_count(router_weights), 1, "router row weights");
    assert_eq!(Arc::strong_count(read_weights), 1, "read row weights");

    let _ = memory_bytecode::prove(
        &checked,
        &mut context,
        &mut reference.memory_bytecode.transcript.fork(),
        &reference.router_slots.output,
        &router,
        &read,
        &reference.memory_value.output,
    )
    .unwrap();
    assert!(context.session().slots().router_weights.is_taken());
    assert!(context.session().slots().read_weights.is_taken());
    context.apply_state(WithState(|state: &mut BinaryProofState| {
        assert!(matches!(
            state.source_mut().plan(),
            Err(KernelError::Lifecycle {
                resource: "scatter plan",
                violation: LifecycleViolation::AlreadyTaken,
            })
        ));
    }));
}

// keep: (a) a mismatched or consumed row-weight table is a typed error that consumes nothing else
#[test]
fn pair_preparations_reject_mismatched_points_and_consumed_tables() {
    let (statement, preprocessing, witness) = support::separating_fixture();
    let reference = support::reference_batches(&statement, &preprocessing, &witness);
    let inputs = &reference.memory_bytecode.inputs;
    let relation = &inputs.batch.bytecode_read_address;
    let challenges = inputs
        .batch
        .draw_challenges(&mut reference.memory_bytecode.transcript.fork())
        .unwrap();
    let address_inputs = || ProverInputs {
        relation,
        claims: &inputs.claims.bytecode_read_address,
        points: &inputs.points.bytecode_read_address,
        challenges: &challenges.bytecode_read_address,
    };
    let points = relation.public_points();
    for read in [false, true] {
        for (taken, paired) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut session = support::proof_state(&preprocessing, &witness);
            let _ = session.prepare_source().unwrap();
            let plan = session.source_mut().plan().unwrap();
            let mut published = [points.r_3.clone(), points.r_4.clone()];
            if !taken {
                published[usize::from(read)][0] += F128::from_raw(1);
            }
            let [router_point, read_point] = &published;
            let slots = session.slots_mut();
            for (is_read, slot, point, held) in [
                (false, &mut slots.router_weights, &points.r_3, router_point),
                (true, &mut slots.read_weights, &points.r_4, read_point),
            ] {
                if !paired && (is_read != read || taken) {
                    continue;
                }
                slot.publish(
                    held.clone(),
                    Arc::new(row_weights(&plan, RowWeight::Eq(point)).unwrap()),
                );
            }
            if taken {
                let result = if read {
                    slots.read_weights.take(&points.r_4)
                } else {
                    slots.router_weights.take(&points.r_3)
                };
                assert_eq!(result.is_ok(), paired);
            }
            let held = |state: &BinaryProofState| {
                let slots = state.slots();
                [&slots.router_weights, &slots.read_weights].map(|slot| {
                    slot.held()
                        .map(|(point, table)| (point.to_vec(), table.as_ptr()))
                })
            };
            let before = held(&session);
            let resource = if read {
                "read row weights"
            } else {
                "router row weights"
            };
            let violation = if taken {
                LifecycleViolation::AlreadyTaken
            } else {
                LifecycleViolation::PointMismatch
            };
            let expected = (resource, violation);
            assert!(matches!(
                BytecodeReadAddressPrepare.prepare_with_plane(
                    &mut session,
                    narrow(&witness).plane_view(),
                    address_inputs(),
                ),
                Err(KernelError::Lifecycle { resource, violation })
                    if (resource, violation) == expected
            ));
            if !taken {
                if paired {
                    assert_eq!(
                        before.each_ref().map(|slot| &slot.as_ref().unwrap().0),
                        [router_point, read_point]
                    );
                }
                assert_eq!(held(&session), before, "{resource}");
            }
        }
    }
    let mut session = support::proof_state(&preprocessing, &witness);
    let first = BytecodeReadAddressPrepare
        .prepare_with_plane(
            &mut session,
            narrow(&witness).plane_view(),
            address_inputs(),
        )
        .unwrap();
    drop(first);
    assert!(matches!(
        BytecodeReadAddressPrepare.prepare_with_plane(
            &mut session,
            narrow(&witness).plane_view(),
            address_inputs()
        ),
        Err(KernelError::Lifecycle {
            resource: "scatter plan",
            violation: LifecycleViolation::AlreadyTaken,
        })
    ));
    let hole = witness
        .bytecode()
        .rows()
        .iter()
        .position(|row| row.variant.is_none())
        .unwrap();
    let hole_relation = BytecodeReadAddress::new(
        witness.bytecode().pc_base(),
        witness.bytecode().log_K(),
        relation.public_points().clone(),
        preprocessing.program().metadata().entry_pc,
        witness.bytecode().pc_at_index(hole).unwrap(),
        witness.bytecode().configuration(),
        witness.bytecode().extent(),
    )
    .unwrap();
    let mut hole_challenges = challenges.bytecode_read_address.clone();
    hole_challenges.next = F128::zero();
    hole_challenges.kappa = F128::one();
    let hole_inputs = || ProverInputs {
        relation: &hole_relation,
        claims: &inputs.claims.bytecode_read_address,
        points: &inputs.points.bytecode_read_address,
        challenges: &hole_challenges,
    };
    let mut hole_kernel = BytecodeReadAddressPrepare
        .prepare_with_plane(
            &mut support::proof_state(&preprocessing, &witness),
            narrow(&witness).plane_view(),
            hole_inputs(),
        )
        .unwrap();
    let claim = hole_relation
        .input_claim(&inputs.claims.bytecode_read_address, &hole_challenges)
        .unwrap();
    let error = hole_kernel.prove_round(None, 0, claim).unwrap_err();
    let SumcheckError::RoundCheckFailed {
        round,
        expected,
        actual,
    } = error
    else {
        panic!("invalid final row did not fail its membership claim");
    };
    assert_eq!(round, 0);
    assert_eq!(expected, claim);
    assert_eq!(expected - actual, hole_challenges.kappa);
}

struct CorruptAddressPrepare(Option<usize>);

#[cfg_attr(feature = "allocative", derive(Allocative))]
struct CorruptAddressKernel {
    inner: Box<dyn SumcheckKernel<F128, BinaryProofState, Relation = BytecodeReadAddress<F128>>>,
    component: Option<usize>,
}

impl PrepareKernelWithPlane<F128, BytecodeReadAddress<F128>, BinaryJoltPlane, BinaryProofState>
    for CorruptAddressPrepare
{
    fn prepare_with_plane(
        &self,
        session: &mut BinaryProofState,
        witness: BinaryWitnessView<'_>,
        inputs: ProverInputs<'_, F128, BytecodeReadAddress<F128>>,
    ) -> Result<
        Box<dyn SumcheckKernel<F128, BinaryProofState, Relation = BytecodeReadAddress<F128>>>,
        KernelError<F128>,
    > {
        Ok(Box::new(CorruptAddressKernel {
            inner: BytecodeReadAddressPrepare.prepare_with_plane(session, witness, inputs)?,
            component: self.0,
        }))
    }
}

impl ProveRounds<F128> for CorruptAddressKernel {
    fn num_rounds(&self) -> usize {
        self.inner.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        self.inner.prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.inner.finish_rounds(bind)
    }
}

impl SumcheckKernel<F128, BinaryProofState> for CorruptAddressKernel {
    type Relation = BytecodeReadAddress<F128>;

    fn output_claims(
        &mut self,
        inputs: &BytecodeReadAddressInputClaims<F128>,
    ) -> Result<BytecodeReadAddressOutputClaims<F128>, SumcheckKernelError<F128>> {
        let mut claims = self.inner.output_claims(inputs)?;
        let lane = self.component.unwrap_or(255);
        claims.columns[lane] += F128::from_raw(1);
        Ok(claims)
    }

    fn park_residue(self: Box<Self>, session: &mut BinaryProofState) {
        self.inner.park_residue(session);
    }
}

// keep: (e) a corrupted static bytecode column never yields a proof
#[test]
fn corrupt_static_bytecode_column_fails_proving_or_top_level_verification() {
    let (statement, verifier, witness) = support::separating_fixture();
    let preprocessing = verifier;
    for threads in [1, 12] {
        run_in_pool(threads, || {
            for (name, component) in [
                ("Imm", Some(IMM_LOW.start)),
                ("Rs1", Some(RS1)),
                ("Rd", Some(RD)),
                ("PCPlusImm", Some(PC_PLUS_IMM_LOW.start)),
                ("Unused codec lane", None),
            ] {
                let context = format!("{name}, threads {threads}");
                let mut backend = BinaryJoltBackend::optimized();
                backend.memory_bytecode.bytecode_read_address =
                    Box::new(CorruptAddressPrepare(component));
                let error =
                    prove::<TransparentBits>(&preprocessing, &statement, &witness, &backend)
                        .err()
                        .unwrap_or_else(|| {
                            panic!("{context}: corrupted static columns produced a proof")
                        });
                let expected_batch = component.map(|lane| {
                    if lane == IMM_LOW.start || lane == RS1 {
                        "memory.bytecode"
                    } else {
                        "reduce.cycles"
                    }
                });
                match error {
                    BinaryJoltProverError::Batch { batch, source } => {
                        assert_eq!(Some(batch), expected_batch, "{context}: {source}");
                        assert!(
                            matches!(
                                source.as_ref(),
                                BinaryJoltProverError::Prover(ProverError::Verifier(
                                    VerifierError::StageClaimSumcheckFailed { stage, reason },
                                )) if stage == batch
                                    && reason.contains("disagrees with the expected output fold")
                            ),
                            "{context}: {source}"
                        );
                    }
                    BinaryJoltProverError::Scheme(source) if expected_batch.is_none() => {
                        let Some(PcsDispatchError::Scheme(source)) =
                            source.downcast_ref::<PcsDispatchError>()
                        else {
                            panic!("{context}: expected dispatched scheme error, got {source}");
                        };
                        assert!(
                            matches!(
                                source.downcast_ref::<TransparentError>(),
                                Some(TransparentError::Evaluation)
                            ),
                            "{context}: {source}"
                        );
                    }
                    error => panic!("{context}: unexpected rejection {error}"),
                }
            }
        });
    }
}
