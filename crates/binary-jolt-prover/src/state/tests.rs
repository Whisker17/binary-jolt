use super::PrepareImageTables;
use super::{AddressColumn, AddressColumnState, MemoryTraceState};
use super::{BinaryProofState, FoldState, FoldTables};
use super::{Slot, ValueGroupState};
use crate::commitment::transparent::TransparentBits;
use crate::error::BinaryJoltProverError;
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, TraceRef, WitnessTrace};
use crate::prover::ProverPreprocessing;
use binary_jolt_arith::{Bytecode, CycleFacts, Layout};
use binary_jolt_isa::{decode_instruction, Profile};
use binary_jolt_kernels::chunk_product::{
    BytecodeLane, BytecodeWeightPlan, ChunkWeightTerm, RamLane,
};
use binary_jolt_kernels::memory::{address_column, row_weights, MemoryError, RowWeight};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::stages::memory::image::ImageInitEval;
use jolt_field::F128;
use jolt_kernels::{ApplyState, KernelError, LifecycleViolation};
use jolt_prover::ProverError;
use std::sync::Arc;

/// A 16-cycle `jal x0, 0` loop, its preprocessing and its full-proving state.
fn fixture() -> (
    ProverPreprocessing<TransparentBits>,
    BinaryJoltWitness,
    BinaryProofState,
) {
    let layout = Layout::new(2, 5, 0).unwrap();
    let instructions = [decode_instruction(0x0000_006f, 0, false, &Profile::RV64I).unwrap()];
    let bytecode = Arc::new(Bytecode::preprocess(&instructions, &layout).unwrap());
    let preprocessing = ProverPreprocessing::new(
        Arc::clone(&bytecode),
        vec![],
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        0,
    )
    .unwrap();
    let witness = BinaryJoltWitness::from_facts(
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        &[CycleFacts::default(); 16],
        vec![],
    )
    .unwrap();
    let routes = preprocessing
        .verifier()
        .route_tensors(&witness.layout, false)
        .unwrap();
    let state = preprocessing
        .statics()
        .proof_state(narrow(&witness), &routes)
        .unwrap();
    (preprocessing, witness, state)
}

#[test]
fn image_tables_share_the_static_rows_and_are_prepared_and_taken_once() {
    let (preprocessing, _, mut state) = fixture();
    let rows = &preprocessing.statics().rows;
    for _ in 0..2 {
        assert!(matches!(
            state.take_image_tables(),
            Err(KernelError::Lifecycle {
                resource: "image tables",
                violation: LifecycleViolation::Unwritten,
            })
        ));
    }
    let relation =
        ImageInitEval::new(vec![F128::from_raw(3); 6], vec![F128::from_raw(5); 6], 0, 2).unwrap();
    let request = || PrepareImageTables {
        image_offset: 0,
        image_rows: 1,
        relation: &relation,
    };
    let shared = Arc::strong_count(rows);
    let _ = state.apply_state(request()).unwrap();
    assert_eq!(Arc::strong_count(rows), shared + 1);
    assert!(matches!(
        state.apply_state(request()),
        Err(BinaryJoltProverError::Prover(ProverError::Kernel(
            KernelError::InvariantViolation {
                reason: "image tables are already prepared",
            }
        )))
    ));
    drop(state.take_image_tables().unwrap());
    assert_eq!(Arc::strong_count(rows), shared);
    assert!(matches!(
        state.take_image_tables(),
        Err(KernelError::Lifecycle {
            resource: "image tables",
            violation: LifecycleViolation::AlreadyTaken,
        })
    ));
    assert!(matches!(
        state.apply_state(request()),
        Err(BinaryJoltProverError::Prover(ProverError::Kernel(
            KernelError::Lifecycle {
                resource: "image tables",
                violation: LifecycleViolation::AlreadyTaken,
            }
        )))
    ));
}

fn narrow(witness: &BinaryJoltWitness) -> TraceRef<'_, u64> {
    let WitnessTrace::Narrow(trace) = &witness.trace else {
        panic!("the fixture has narrow replay geometry");
    };
    TraceRef::new(witness.view(), trace)
}

fn assert_lifecycle<T>(
    result: Result<T, KernelError<F128>>,
    resource: &str,
    violation: LifecycleViolation,
) {
    match result {
        Err(KernelError::Lifecycle {
            resource: found,
            violation: found_violation,
        }) => assert_eq!((found, found_violation), (resource, violation)),
        Err(error) => panic!("expected {resource}/{violation:?}, found {error:?}"),
        Ok(_) => panic!("expected {resource}/{violation:?}, found Ok"),
    }
}

#[test]
fn fold_handoff_seals_on_a_miss_and_keeps_held_tables_on_a_wrong_point() {
    let (_, witness, mut state) = fixture();
    let point = vec![F128::from_raw(3); 4];
    let mut wrong = point.clone();
    wrong[0] += F128::from_raw(1);
    assert!(matches!(state.fold_state(), FoldState::Unwritten));
    assert_lifecycle(
        state.take_fold(&point),
        "fold tables",
        LifecycleViolation::Unwritten,
    );
    assert!(matches!(state.fold_state(), FoldState::Taken));
    assert_lifecycle(
        state.take_fold(&point),
        "fold tables",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        state.share_fold(witness.view(), &point),
        "fold tables",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        state.fold_with_readout(witness.view(), &point, &[], |_, _| Ok(())),
        "fold tables",
        LifecycleViolation::AlreadyTaken,
    );

    let (_, _, mut state) = fixture();
    let routers = state
        .fold_with_readout(witness.view(), &point, &[], |shapes, output| {
            assert_eq!(output.folds.len(), shapes.len());
            Ok(shapes.len())
        })
        .unwrap();
    let held = |state: &BinaryProofState| match state.fold_state() {
        FoldState::Held(tables) => (tables.r_1.clone(), tables.folds.as_ptr()),
        _ => panic!("the fold tables are not held"),
    };
    let (r_1, folds) = held(&state);
    assert_eq!(r_1, point);
    state.share_fold(witness.view(), &point).unwrap();
    assert_eq!(held(&state), (point.clone(), folds));
    assert_lifecycle(
        state.share_fold(witness.view(), &wrong),
        "fold tables",
        LifecycleViolation::PointMismatch,
    );
    assert_lifecycle(
        state.take_fold(&wrong),
        "fold tables",
        LifecycleViolation::PointMismatch,
    );
    assert_eq!(held(&state), (point.clone(), folds));
    assert_lifecycle(
        state.fold_with_readout(witness.view(), &point, &[], |_, _| Ok(())),
        "fold histograms",
        LifecycleViolation::AlreadyTaken,
    );
    let tables = state.take_fold(&point).unwrap();
    assert_eq!((tables.r_1, tables.folds.as_ptr()), (point.clone(), folds));
    assert_eq!(tables.folds.len(), routers);
    assert!(matches!(state.fold_state(), FoldState::Taken));
    assert_lifecycle(
        state.take_fold(&point),
        "fold tables",
        LifecycleViolation::AlreadyTaken,
    );

    let (_, _, mut state) = fixture();
    let _ = state.replace_fold_state(FoldState::Held(FoldTables {
        r_1: point.clone(),
        folds: vec![vec![F128::from_raw(7)]],
    }));
    state.share_fold(witness.view(), &point).unwrap();
    assert_eq!(
        state.take_fold(&point).unwrap().folds,
        [[F128::from_raw(7)]]
    );
}

#[test]
fn source_groups_are_taken_once_and_the_plan_is_released_for_good() {
    let (_, _, mut state) = fixture();
    let source = state.source_mut();
    assert_lifecycle(
        source.take_bytecode_group(),
        "source",
        LifecycleViolation::Unwritten,
    );
    assert_lifecycle(source.plan(), "source", LifecycleViolation::Unwritten);
    assert_lifecycle(
        source.release_plan(),
        "source",
        LifecycleViolation::Unwritten,
    );
    let trace = state.prepare_source().unwrap();
    let columns = trace.source().layout().clone();
    let source = state.source_mut();
    assert_eq!(
        source.take_bytecode_group().unwrap().columns(),
        columns.bytecode_chunks()
    );
    assert_eq!(
        source.take_ram_group().unwrap().columns(),
        columns.ram_chunks()
    );
    assert_eq!(
        source.take_pos_group().unwrap().columns(),
        [columns.pos(0).unwrap(), columns.pos(1).unwrap()]
    );
    assert_eq!(
        source.take_register_group().unwrap().columns(),
        [columns.rs1(), columns.rs2(), columns.rd()]
    );
    assert_eq!(
        source.take_store_group().unwrap().columns(),
        [columns.store()]
    );
    assert_eq!(
        source.take_flag_group().unwrap().columns(),
        [columns.keys_differ()]
    );
    let _ = source.take_selector_group().unwrap();
    assert!(Arc::ptr_eq(&trace, &state.prepare_source().unwrap()));
    let source = state.source_mut();
    assert_lifecycle(
        source.take_bytecode_group(),
        "bytecode chunk group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_ram_group(),
        "RAM chunk group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_pos_group(),
        "Pos group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_register_group(),
        "register group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_selector_group(),
        "selector group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_store_group(),
        "store group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_flag_group(),
        "flag group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.release_plan(),
        "scatter plan",
        LifecycleViolation::Unwritten,
    );
    let plan = source.plan().unwrap();
    assert!(Arc::ptr_eq(&plan, &source.plan().unwrap()));
    source.release_plan().unwrap();
    assert_lifecycle(
        source.plan(),
        "scatter plan",
        LifecycleViolation::AlreadyTaken,
    );
    source.release_plan().unwrap();
}

#[test]
fn a_held_handoff_is_dropped_with_the_state() {
    let (_, _, mut state) = fixture();
    let inc = table(7);
    state
        .slots
        .inc
        .publish(vec![F128::from_raw(5); 6], Arc::clone(&inc));
    assert_eq!(Arc::strong_count(&inc), 2);
    drop(state);
    assert_eq!(Arc::strong_count(&inc), 1);
}

fn table(value: u128) -> Arc<Vec<F128>> {
    Arc::new(vec![F128::from_raw(value)])
}

fn off_by_one(point: &[F128]) -> Vec<F128> {
    let mut wrong = point.to_vec();
    wrong[0] += F128::from_raw(1);
    wrong
}

#[test]
fn inc_handoff_is_first_wins_shared_at_its_point_and_taken_once() {
    let (_, _, mut state) = fixture();
    let r_bit = vec![F128::from_raw(5); 6];
    let (first, second) = (table(7), table(9));
    assert!(state.slots.inc.is_unwritten());
    state.slots.inc.publish(r_bit.clone(), Arc::clone(&first));
    state.slots.inc.publish(r_bit.clone(), Arc::clone(&second));
    assert_eq!(Arc::strong_count(&second), 1);
    assert!(Arc::ptr_eq(&state.inc_lift(&r_bit).unwrap(), &first));
    assert!(Arc::ptr_eq(&state.take_inc(&r_bit).unwrap(), &first));
    assert!(state.slots.inc.is_taken());
    state.slots.inc.publish(r_bit.clone(), Arc::clone(&second));
    assert!(state.slots.inc.is_taken());
    assert_eq!(Arc::strong_count(&second), 1);
    for result in [state.inc_lift(&r_bit), state.take_inc(&r_bit)] {
        assert_lifecycle(result, "Inc lift", LifecycleViolation::AlreadyTaken);
    }
}

// keep: (a) a wrong point cannot read or consume the published Inc lift
#[test]
fn inc_handoff_rejects_share_and_take_at_another_point() {
    let (_, _, mut state) = fixture();
    let r_bit = vec![F128::from_raw(5); 6];
    let wrong = off_by_one(&r_bit);
    let published = table(7);
    state
        .slots
        .inc
        .publish(r_bit.clone(), Arc::clone(&published));
    for result in [state.inc_lift(&wrong), state.take_inc(&wrong)] {
        assert_lifecycle(result, "Inc lift", LifecycleViolation::PointMismatch);
    }
    assert!(Arc::ptr_eq(&state.take_inc(&r_bit).unwrap(), &published));
}

// keep: (a) Inc rebuilds on first use and keeps the resulting allocation
#[test]
fn inc_lift_rebuilds_an_unwritten_slot() {
    let (_, witness, mut state) = fixture();
    let r_bit = vec![F128::from_raw(5); 6];
    assert_lifecycle(
        state.slots.inc.share(&r_bit),
        "Inc lift",
        LifecycleViolation::Unwritten,
    );
    assert!(matches!(
        state.inc_lift(&r_bit[..5]),
        Err(KernelError::InvalidGeometry { reason })
            if reason == "Inc lift requires six bit coordinates"
    ));
    assert!(state.slots.inc.is_unwritten());
    let built = state.inc_lift(&r_bit).unwrap();
    assert_eq!(built.len(), witness.cycle_count());
    let (point, held) = state.slots.inc.held().unwrap();
    assert_eq!(point, r_bit);
    assert!(Arc::ptr_eq(held, &built));
    assert!(Arc::ptr_eq(&state.take_inc(&r_bit).unwrap(), &built));
    assert!(state.slots.inc.is_taken());
}

#[test]
fn row_weight_takes_check_the_point_first_and_seal_on_a_miss() {
    fn slot(state: &mut BinaryProofState, read: bool) -> &mut Slot<Arc<Vec<F128>>> {
        if read {
            &mut state.slots.read_weights
        } else {
            &mut state.slots.router_weights
        }
    }

    let (_, witness, mut state) = fixture();
    let _ = state.prepare_source().unwrap();
    let plan = state.source_mut().plan().unwrap();
    let point = vec![F128::from_raw(3); witness.cycle_count().ilog2() as usize];
    let wrong = off_by_one(&point);
    for read in [false, true] {
        let resource = if read {
            "read row weights"
        } else {
            "router row weights"
        };
        let take = |state: &mut BinaryProofState, point: &[F128]| {
            if read {
                state.take_read_weights(point, &plan)
            } else {
                state.take_router_weights(point, &plan)
            }
        };
        let (_, _, mut state) = fixture();
        slot(&mut state, read).check(&wrong).unwrap();
        let gathered = take(&mut state, &point).unwrap();
        assert_eq!(gathered, row_weights(&plan, RowWeight::Eq(&point)).unwrap());
        assert!(slot(&mut state, read).is_taken());
        slot(&mut state, read).publish(point.clone(), table(4));
        assert!(slot(&mut state, read).is_taken());
        slot(&mut state, read).check(&wrong).unwrap();
        assert_lifecycle(
            take(&mut state, &point),
            resource,
            LifecycleViolation::AlreadyTaken,
        );

        let (_, _, mut state) = fixture();
        let first_table = gathered.as_ptr();
        slot(&mut state, read).publish(point.clone(), Arc::new(gathered));
        slot(&mut state, read).publish(wrong.clone(), table(6));
        assert_lifecycle(
            slot(&mut state, read).check(&wrong),
            resource,
            LifecycleViolation::PointMismatch,
        );
        assert_lifecycle(
            take(&mut state, &wrong),
            resource,
            LifecycleViolation::PointMismatch,
        );
        let (held_point, held) = slot(&mut state, read).held().unwrap();
        assert_eq!(held_point, point);
        assert_eq!(held.as_ptr(), first_table);
        slot(&mut state, read).check(&point).unwrap();
        let moved = take(&mut state, &point).unwrap();
        assert_eq!(moved.as_ptr(), first_table);
        assert_eq!(moved, row_weights(&plan, RowWeight::Eq(&point)).unwrap());
        assert!(slot(&mut state, read).is_taken());

        let (_, _, mut state) = fixture();
        assert!(matches!(
            take(&mut state, &point[1..]),
            Err(KernelError::Backend { source })
                if matches!(
                    source.downcast_ref::<BinaryJoltKernelError>(),
                    Some(BinaryJoltKernelError::Memory(MemoryError::PointLength { expected, actual }))
                        if *expected == point.len() && *actual == point.len() - 1
                )
        ));
        assert!(slot(&mut state, read).is_taken());
        assert_lifecycle(
            take(&mut state, &point),
            resource,
            LifecycleViolation::AlreadyTaken,
        );
    }
}

// keep: (a) an exclusive take refuses to copy a table held by another handle
#[test]
fn row_weight_take_refuses_a_second_handle() {
    let (_, witness, mut state) = fixture();
    let _ = state.prepare_source().unwrap();
    let plan = state.source_mut().plan().unwrap();
    let point = vec![F128::from_raw(3); witness.cycle_count().ilog2() as usize];
    state.slots.router_weights.publish(point.clone(), table(7));
    let shared = state.slots.router_weights.share(&point).unwrap();
    assert_lifecycle(
        state.take_router_weights(&point, &plan),
        "router row weights",
        LifecycleViolation::InUse,
    );
    assert!(state.slots.router_weights.is_taken());
    assert_eq!(Arc::strong_count(&shared), 1);
}

#[test]
fn memory_trace_is_shared_once_built_and_a_miss_takes_the_source_ram_group() {
    let (_, _, mut state) = fixture();
    let columns = state.prepare_source().unwrap().source().layout().clone();
    assert!(matches!(state.memory_state(), MemoryTraceState::Unwritten));
    assert_eq!(
        state.take_ram_group().unwrap().columns(),
        columns.ram_chunks()
    );
    assert!(matches!(state.memory_state(), MemoryTraceState::Taken));
    for result in [
        state.take_ram_group().map(|_| ()),
        state.memory_trace().map(|_| ()),
    ] {
        assert_lifecycle(result, "memory trace", LifecycleViolation::AlreadyTaken);
    }

    let (_, _, mut state) = fixture();
    let memory = state.memory_trace().unwrap();
    assert!(matches!(
        state.memory_state(),
        MemoryTraceState::Held(held) if Arc::ptr_eq(held, &memory)
    ));
    assert!(Arc::ptr_eq(&state.memory_trace().unwrap(), &memory));
    let source = state.source_mut();
    assert_lifecycle(
        source.take_ram_group(),
        "RAM chunk group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_register_group(),
        "register group",
        LifecycleViolation::AlreadyTaken,
    );
    assert_lifecycle(
        source.take_store_group(),
        "store group",
        LifecycleViolation::AlreadyTaken,
    );
}

#[test]
fn address_take_checks_the_point_first_and_builds_after_sealing_a_miss() {
    let (_, witness, mut state) = fixture();
    let a_ram = vec![F128::from_raw(3); witness.layout.log_K_ram()];
    let wrong = off_by_one(&a_ram);
    let first = vec![F128::from_raw(5)];
    let first_table = first.as_ptr();
    assert!(matches!(
        state.address_state(),
        AddressColumnState::Unwritten
    ));
    state.publish_address(AddressColumn {
        a_ram: a_ram.clone(),
        table: first,
    });
    state.publish_address(AddressColumn {
        a_ram: wrong.clone(),
        table: vec![F128::from_raw(6)],
    });
    assert_lifecycle(
        state.take_address(&wrong),
        "RAM address column",
        LifecycleViolation::PointMismatch,
    );
    assert!(matches!(
        state.address_state(),
        AddressColumnState::Held(address)
            if address.a_ram == a_ram && address.table.as_ptr() == first_table
    ));
    let moved = state.take_address(&a_ram).unwrap();
    assert_eq!(
        (moved.as_ptr(), moved),
        (first_table, vec![F128::from_raw(5)])
    );
    assert!(matches!(state.address_state(), AddressColumnState::Taken));
    state.publish_address(AddressColumn {
        a_ram: a_ram.clone(),
        table: vec![F128::from_raw(7)],
    });
    assert!(matches!(state.address_state(), AddressColumnState::Taken));
    assert_lifecycle(
        state.take_address(&a_ram),
        "RAM address column",
        LifecycleViolation::AlreadyTaken,
    );
    assert!(matches!(state.memory_state(), MemoryTraceState::Unwritten));

    let (_, _, mut state) = fixture();
    let built = state.take_address(&a_ram).unwrap();
    assert!(matches!(state.address_state(), AddressColumnState::Taken));
    let MemoryTraceState::Held(memory) = state.memory_state() else {
        panic!("the fallback did not share the memory trace");
    };
    assert_eq!(built, address_column(memory, &a_ram).unwrap());

    let (_, _, mut state) = fixture();
    let _ = state.prepare_source().unwrap();
    let _ = state.source_mut().take_ram_group().unwrap();
    assert_lifecycle(
        state.take_address(&a_ram),
        "RAM chunk group",
        LifecycleViolation::AlreadyTaken,
    );
    assert!(matches!(state.address_state(), AddressColumnState::Taken));
    assert_lifecycle(
        state.take_address(&a_ram),
        "RAM address column",
        LifecycleViolation::AlreadyTaken,
    );
}

#[test]
fn value_group_is_built_once_at_its_points_and_transferred_once() {
    let (_, witness, mut state) = fixture();
    let r_4 = vec![F128::from_raw(3); witness.cycle_count().ilog2() as usize];
    let r_bit = vec![F128::from_raw(5); 6];
    assert_lifecycle(
        state.take_value_group().map(|_| ()),
        "value group",
        LifecycleViolation::Unwritten,
    );
    assert!(matches!(
        state.value_group_state(),
        ValueGroupState::Unprepared
    ));
    let _ = state.value_group(&r_4, &r_bit).unwrap();
    assert!(matches!(
        state.value_group_state(),
        ValueGroupState::Prepared(_)
    ));
    assert!(state.slots.inc.is_taken());
    assert!(matches!(state.memory_state(), MemoryTraceState::Held(_)));
    for (r_4, r_bit) in [
        (off_by_one(&r_4), r_bit.clone()),
        (r_4.clone(), off_by_one(&r_bit)),
    ] {
        assert_lifecycle(
            state.value_group(&r_4, &r_bit).map(|_| ()),
            "value group",
            LifecycleViolation::PointMismatch,
        );
    }
    let _ = state.value_group(&r_4, &r_bit).unwrap();
    assert!(state.take_value_group().unwrap().is_some());
    assert!(matches!(state.value_group_state(), ValueGroupState::Taken));
    assert!(state.take_value_group().unwrap().is_none());
    assert_lifecycle(
        state.value_group(&r_4, &r_bit).map(|_| ()),
        "value group",
        LifecycleViolation::AlreadyTaken,
    );
}

// keep: (a) the lane take is all or nothing, and a refused take keeps the pending inputs
#[test]
fn cycle_walk_lanes_are_taken_together_and_once() {
    let (_, _, mut state) = fixture();
    let _ = state.prepare_source().unwrap();
    let ram = RamLane {
        group: state.take_ram_group().unwrap(),
        points: vec![],
        terms: vec![],
    };
    let _ = state.cycle_walk.ram(ram, &[]);
    let early = state.take_cycle_walk_lanes().map(drop);
    assert_lifecycle(early, "cycle walk lanes", LifecycleViolation::Unwritten);
    let (coefficient, point) = (F128::from_raw(0), Vec::new());
    let eq = ChunkWeightTerm::Eq { coefficient, point };
    let mut terms = std::array::from_fn(|_| eq.clone());
    let point = Vec::new();
    terms[4] = ChunkWeightTerm::Next { coefficient, point };
    let bytecode = BytecodeLane {
        group: state.take_bytecode_group().unwrap(),
        points: vec![],
        weight: BytecodeWeightPlan::new(0, terms).unwrap(),
    };
    let _ = state.cycle_walk.bytecode(bytecode, &[]);
    assert!(state.take_cycle_walk_lanes().is_ok());
    let repeat = state.take_cycle_walk_lanes().map(drop);
    assert_lifecycle(repeat, "cycle walk lanes", LifecycleViolation::AlreadyTaken);
}
