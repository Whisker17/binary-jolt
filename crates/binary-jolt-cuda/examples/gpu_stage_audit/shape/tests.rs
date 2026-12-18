use crate::reducer::REFERENCE_FAMILY_CAPACITY;
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_cuda::device::whir::{admits, trace_retains_codeword};
use binary_jolt_cuda::{fits, DEVICE_BYTES};

use super::{
    declare_memory, session_shape, BitsGeometry, Bytecode, CheckedCommitShape, ExpandCapacity,
    FamilyDescriptor, Layout, ParameterSet, Probe, RecordPlacement, RefCell, SessionShape, Shape,
    TraceOpening,
};
use crate::timing::{prove_timed, Recorder};
use crate::workload::{cases, prepare_case, workload_cases, Case, BITZ_AUX_WORKLOAD};
use crate::workloads::Workload;
use crate::{debug, workloads, Failure};
use binary_jolt_verifier::bitz::prepared::PreparedInteger;

// keep: (a) the smallest counting loop must plan the verified CPU proof on the RV64I device route
#[test]
fn counting_loop_t18_plans_checked_trace() -> Result<(), Failure> {
    let case = cases(18)
        .into_iter()
        .find(|case| case.workload == "counting_loop")
        .ok_or("missing counting loop")?;
    let (fixture, patches) = prepare_case(&case, Case::iterations(case.log_t))?;
    let probe = Probe::for_case(&case, patches);
    let _ = prove_timed(&Recorder::default(), &fixture, &probe)?;
    assert_eq!(probe.capability.take(), Some(Ok(())));
    let bytecode = fixture.preprocessing.bytecode();
    let capacity = ExpandCapacity::for_trace(u32::from(case.log_t), false, bytecode.rows().len());
    let SessionShape { shape, layout, .. } =
        session_shape(&probe, &case, &fixture, patches, capacity)?;
    assert!(shape.matches_router_trace(&layout, bytecode));
    assert!(shape.expand_bytes().is_some() && shape.outer_bytes().is_some());
    assert!(shape.memory_image_bytes().is_some());
    let plan = fits(&shape).map_err(debug)?;
    assert!(plan.bytes() <= DEVICE_BYTES);
    let (_, geometry, opening) = probe.commit.get().ok_or("missing trace commitment")?;
    let commit =
        CheckedCommitShape::trace(geometry, ParameterSet::default(), opening).map_err(debug)?;
    assert!(admits(&plan, &commit));
    Ok(())
}

// keep: (b) both routers must admit the recoded BitZ auxiliary trace.
#[test]
fn bitz_aux_t16_routers_use_recoded_trace() -> Result<(), Failure> {
    let case = cases(16)
        .into_iter()
        .find(|case| case.workload == BITZ_AUX_WORKLOAD)
        .ok_or("missing BitZ auxiliary audit case")?;
    let (fixture, patches) = prepare_case(&case, Case::iterations(case.log_t))?;
    let probe = Probe::for_case(&case, patches);
    let _ = prove_timed(&Recorder::default(), &fixture, &probe)?;
    let geometry = probe.geometry.take().ok_or("missing proof geometry")?;
    let runtime_layout = geometry.layout.clone();
    probe.geometry.set(Some(geometry));
    let capacity = ExpandCapacity::for_trace(
        u32::from(case.log_t),
        case.configuration.zicclsm(),
        fixture.witness.bytecode().rows().len(),
    );
    let SessionShape { shape, .. } = session_shape(&probe, &case, &fixture, patches, capacity)?;
    let bytecode = fixture.witness.bytecode();
    assert!(shape.matches_router_trace(&runtime_layout, bytecode));
    assert!(!shape.matches_router_trace(fixture.witness.layout(), bytecode));
    Ok(())
}

// keep: (b) the T26 Ethereum layout exceeded both router digit limits
#[test]
fn ethereum_t26_recoded_shape_fits() -> Result<(), Failure> {
    use binary_jolt_verifier::commitment::StaticGeometry;

    let log_t = 26;
    let log_image_words = 22;
    let configuration = Configuration::RV64I.with(Addon::M);
    let original = Layout::new_with_configuration(19, 25, 0, configuration)?;
    let counts = workloads::ethereum_integer_counts(log_t as u8);
    let (layout, placement) =
        RecordPlacement::with_native_layout(&original, log_t, &counts, &[]).map_err(debug)?;
    assert_eq!(placement.live(), 3_145_725);
    let families =
        FamilyDescriptor::new(&original, log_t as usize, &[], &[])?.with_integer_counts(&counts)?;
    assert_eq!(families.layout(), &layout);
    // The router declarations size their row tables from the padded bytecode.
    let bytecode = Bytecode::with_rows_for_test(Vec::new(), &layout);
    let log_sheets = placement.geometry().log_committed_sheets();
    let statics = StaticGeometry::configured(configuration, 19, log_image_words).map_err(debug)?;
    let commit = CheckedCommitShape::trace(
        BitsGeometry {
            log_rows: log_t as usize + log_sheets,
        },
        ParameterSet::default(),
        TraceOpening::Committed { statics },
    )
    .map_err(debug)?;
    let capacity = ExpandCapacity::for_trace(log_t, false, bytecode.rows().len());
    let mut shape = Shape::new(log_t, 1 << log_sheets, Vec::new());
    shape.estimate_integer_records(placement.log_records());
    shape.commit(&commit).map_err(debug)?;
    shape.outer(capacity.patches).map_err(debug)?;
    shape.expand(capacity)?;
    shape
        .reduce_cycles(&layout, Some(REFERENCE_FAMILY_CAPACITY))
        .map_err(debug)?;
    shape
        .bitz(&PreparedInteger::new(&families)?)
        .map_err(debug)?;
    let probe = Probe {
        cycles: RefCell::new(Some((families, Vec::new()))),
        ..Probe::default()
    };
    probe.declare_routers(&mut shape, &layout, &bytecode)?;
    declare_memory(&mut shape, &layout, log_image_words)?;
    shape.records(&placement).map_err(debug)?;
    let plan = fits(&shape).map_err(debug)?;
    assert!(plan.bytes() <= DEVICE_BYTES);
    assert!(trace_retains_codeword(&plan));
    let _ = workloads::check_arena(&plan, capacity)?;
    Ok(())
}

// keep: (b) the session planner admits the workload's actual hosted family
#[test]
fn dense_m_session_uses_measured_capacity() -> Result<(), Failure> {
    let case = workload_cases(18)
        .find(|case| case.real == Some(Workload::DenseM))
        .ok_or("missing dense-M audit case")?;
    let (fixture, geometry) = workloads::prepare(&case, Workload::DenseM)?;
    let probe = Probe::for_case(&case, geometry.outer_patches);
    let _ = prove_timed(&Recorder::default(), &fixture, &probe)?;
    let measurement = probe
        .family_capacity
        .get()
        .ok_or("missing family capacity")?;
    let session = session_shape(
        &probe,
        &case,
        &fixture,
        geometry.outer_patches,
        geometry.capacity,
    )?;
    assert_eq!(session.family_capacity, Some(measurement));
    Ok(())
}

// keep: (b) Ethereum's recoded trace layout must match both router origins
#[test]
fn ethereum_session_uses_checked_router_layout() -> Result<(), Failure> {
    let workload = Workload::Ethereum;
    let case = workload_cases(18)
        .find(|case| case.real == Some(workload))
        .ok_or("missing Ethereum audit case")?;
    let (fixture, geometry) = workloads::prepare(&case, workload)?;
    let probe = Probe::for_case(&case, geometry.outer_patches);
    let _ = prove_timed(&Recorder::default(), &fixture, &probe)?;
    let proof = probe
        .geometry
        .take()
        .ok_or("missing checked trace geometry")?;
    let checked_layout = proof.layout.clone();
    assert_ne!(&checked_layout, fixture.witness.layout());
    probe.geometry.set(Some(proof));

    let SessionShape { shape, layout, .. } = session_shape(
        &probe,
        &case,
        &fixture,
        geometry.outer_patches,
        geometry.capacity,
    )?;
    assert_eq!(layout, checked_layout);
    assert!(shape.memory_image_bytes().is_some());
    assert!(fits(&shape).map_err(debug)?.bytes() <= DEVICE_BYTES);

    // The router origins are private to the CUDA library.
    let shape = format!("{shape:?}");
    for router in ["SlotsLayout", "CyclesLayout"] {
        let origin = format!("{router} {{ origin: TraceOrigin {{ layout: {checked_layout:?},");
        assert!(
            shape.contains(&origin),
            "{router} must use the checked layout"
        );
    }
    Ok(())
}

// keep: (a) the full mixed RV64IM plan must fit with the admission-time bridge capacities.
#[test]
fn mixed_rv64im_t26_full_arena_fits() -> Result<(), Failure> {
    use std::io::{self, Write};

    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::Mode;
    use binary_jolt_verifier::key::FamilyEntry;
    use binary_jolt_verifier::statement::CheckedInputs;
    use serde_json::json;

    use crate::budget::budget_counts;
    use crate::fixture::trace_elf;
    use crate::workload::{mixed_elf, BITZ_AUDIT_T26_ITERS};
    use crate::workloads::Geometry;

    let case = cases(26)
        .into_iter()
        .find(|case| case.workload == "mixed_rv64im" && case.log_t == 26)
        .ok_or("missing mixed RV64IM T26 workload")?;
    let timed = MOpcode::ALL.map(|opcode| match opcode {
        MOpcode::MUL | MOpcode::MULH | MOpcode::DIV | MOpcode::REM => BITZ_AUDIT_T26_ITERS as u64,
        _ => 0,
    });
    for counts in [timed, budget_counts(case.log_t.into(), true)] {
        let iters = i32::try_from(counts[MOpcode::MUL as usize])?;
        let (elf, _) = mixed_elf(&case, iters)?;
        let fixture = trace_elf(&elf, case.configuration, case.log_t)?;
        let preprocessing = &fixture.preprocessing;
        let verifier = preprocessing.verifier();
        let entries = &verifier.program().metadata().families;
        let capacity = ExpandCapacity::for_trace(
            case.log_t.into(),
            false,
            preprocessing.bytecode().rows().len(),
        );
        let mut actual = [0u64; MOpcode::ALL.len()];
        for fact in &fixture.trace.facts {
            if let Some(Mode::Mul(op)) =
                preprocessing.bytecode().rows()[fact.bytecode_index as usize].mode
            {
                actual[op as usize] += 1;
            }
        }
        assert_eq!(actual, counts);
        let checked = CheckedInputs::of_integer_header(
            verifier,
            &fixture.statement,
            TraceExponent::try_from(u64::from(case.log_t))?,
            fixture.log_k_ram,
            &vec![0; FamilyEntry::exponent_entries(entries).count()],
            fixture.trace.final_pc(),
            &counts,
        )?;
        let mut geometry = Geometry {
            fields: json!({}),
            capacity,
            outer_patches: fixture.trace.facts.len().max(capacity.patches),
        };
        workloads::plan_checked_geometry(preprocessing, &checked, &mut geometry)?;
        let bytes = geometry.fields["arena_bytes"]
            .as_u64()
            .ok_or("missing arena bytes")?;
        let live = counts.iter().sum::<u64>();
        writeln!(
            io::stdout().lock(),
            "{}: {live} M records, {bytes} bytes, limit {DEVICE_BYTES}",
            case.label()
        )?;
        assert!(bytes < DEVICE_BYTES);
    }
    Ok(())
}
