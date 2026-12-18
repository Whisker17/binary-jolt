use super::*;
use crate::{
    backend::BinaryJoltBackend,
    continuation::{
        capacity::{CapacityPolicy, CapacityProfile},
        RunProfile,
    },
};
use binary_jolt_arith::{family::capacity::RecordType, straddle::Pair, AccessKind};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::adapt_with_second_words;
use binary_jolt_tracer::{segment::Census, segment::Scout, BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_verifier::{
    admission::{descriptor::RegistrationDescriptor, CataloguePolicy},
    proof::inspect,
};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_program::execution::TraceInputs;
use jolt_riscv::JOLT_SUCCESS_WORD;

// keep: (b) The same reservations cost 56 cycles at every edge, not their 96-cycle ceilings.
#[test]
fn fit_and_scout_charge_declared_arithmetic() -> Result<(), Box<dyn Error>> {
    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
    let policy = DescriptorPolicy {
        catalogue: CataloguePolicy::TestUnlisted,
        ..DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max)
    };
    let (prep, statement) = joint_fixture(&row, policy);
    let verifier = prep.verifier();
    let trace = TraceExponent::literal::<6>();
    let checked = CheckedInputs::of_statement(
        verifier,
        &statement,
        trace,
        10,
        verifier.program().metadata().entry_pc,
    )?;
    let joint = JointBudget::new(
        row.clone(),
        verifier,
        prep.bytecode().rows(),
        &statement,
        trace,
        Some(10),
    );
    for (mul, high, fits) in [(20, 36, true), (32, 64, false)] {
        let profile = CapacityProfile::from_capacities([
            (RecordType::M(MOpcode::MUL), mul),
            (RecordType::M(MOpcode::MULHU), high),
        ])?;
        let shape = ChunkCensus::from_profile(&profile);
        assert_eq!(
            RunProfile::resolve(&row, 6, Some(profile.clone())).is_ok(),
            fits
        );
        for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
            let result = fit::checked_families(0, role, Some(&row), &checked, Some(&shape));
            assert_eq!(result.is_ok(), fits, "{role:?}: {result:?}");
            if fits {
                assert_eq!(result?.integer_placement().unwrap().capacities(), &shape.m);
            }
            assert_eq!(
                joint.select_placement(verifier, &shape, Some(10), &[role]),
                fits.then_some(10)
            );
        }
        if fits {
            let params = prep.registered_parameters()?;
            let _ = ChunkBuilder::new(&prep, &statement, trace, None, &params)?
                .with_ram_exponent(10)?
                .with_untrusted_advice(&[1; 8], 4)?
                .with_capacity_policy(CapacityPolicy::Profile(profile))?;
        }
    }
    Ok(())
}

// keep: (b) A reserved MUL without a call must have count zero in the scout and the proof.
#[test]
fn scout_rebinds_empty_reserved_mul() -> Result<(), Box<dyn Error>> {
    let config = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let row = rows::fixture(config, 2)?;
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8), asm::addi(5, 0, 3)];
    words.resize(32, asm::addi(0, 0, 0));
    words.extend([mul(6, 5, 5), asm::jolt_success()]);
    let (prep, statement, _) = committed_program(&words, config, Some(&row));
    let trace = TraceExponent::literal::<5>();
    let params = prep.registered_parameters()?;
    let profile = CapacityProfile::from_capacities([(RecordType::M(MOpcode::MUL), 1)])?;
    let backend = BinaryJoltBackend::optimized();
    let (builder, mut sealer) = ChunkBuilder::new(&prep, &statement, trace, None, &params)?
        .with_capacity_policy(CapacityPolicy::Profile(profile))?
        .into_prover(&backend)
        .into_parts();
    let mut seen = 0;
    let _ = builder.plan_execution(
        preflight::scout_start(&prep, &words),
        |_| Ok(()),
        |assembler, plan| {
            let families = plan.family_descriptor(&prep, &statement, trace)?;
            let chunk = sealer
                .prove_assembled(assembler.assemble_planned(plan, || {})?, None)?
                .finish()?
                .chunk;
            let header = inspect(&chunk.proof, prep.verifier(), &chunk.statement).unwrap();
            assert_eq!(families.records().unwrap().as_ref(), header.records());
            assert!(header.records().statement_words().eq([1, 262, seen]));
            seen += 1;
            Ok(true)
        },
    )?;
    assert_eq!(seen, 2);
    Ok(())
}

// keep: (b) non-monotonic 16-tile cap (8 admit / 9 refuse / 15 admit) must cut identically in scout and scalar replay.
#[test]
fn non_monotonic_tile_cap_matches_scalar_cut_positions() -> Result<(), Box<dyn Error>> {
    let base = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
    let mut fields = base.fields().clone();
    fields.caps.tiles = 16;
    let row = RegistrationDescriptor::new(fields)?;
    let policy = DescriptorPolicy {
        catalogue: CataloguePolicy::TestUnlisted,
        ..DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max)
    };
    let admission = Admission::admit(policy, &row.encode())?;
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, 4)];
    words.extend(std::iter::repeat_n(asm::ld(6, 20, 0), 15));
    words.push(JOLT_SUCCESS_WORD);
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let memory = MemoryConfig {
        max_input_size: 0,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 32,
        stack_size: 256,
        heap_size: 0x4000,
        program_size: Some(0x1000),
    };
    let (prep, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        memory,
        DecodeMode::DataHoles,
        (),
        true,
        row.fields().configuration,
        &admission,
    )?;
    let (decoded, memory, protected) = admitted.into_parts();
    let layout = MemoryLayout::try_new(&memory)?;
    let statement = Statement {
        continuation: None,
        device: JoltDevice::new(&memory),
    };
    let verifier = prep.verifier();
    let trace = TraceExponent::literal::<6>();
    let mut budget =
        RecordBudget::new(prep.bytecode().rows(), &row, trace.get())?.with_ladder(trace);
    let mut joint = budget
        .joint(
            verifier,
            prep.bytecode().rows(),
            &statement,
            trace,
            Some(10),
        )
        .unwrap();
    let load_class = RecordType::straddle_ordinal(Pair {
        kind: AccessKind::LD,
        offset: 4,
    })
    .unwrap();
    let load_domain = budget.straddle_domains[load_class].unwrap();
    let census_for = |slots: u64| {
        let mut c = ChunkCensus::default();
        c.straddles[load_class] = slots;
        c
    };
    // Verify 1/8 admit, 9 (10 slots, 32 tiles) refuses even after caching 1/8, and 15 (16 slots, 16 tiles) admits.
    assert!(joint.admits_exact(verifier, &census_for(1), Some(10)));
    assert!(joint.admits_exact(verifier, &census_for(8), Some(10)));
    assert!(!joint.admits_exact(verifier, &census_for(10), Some(10)));
    assert!(joint.admits_exact(verifier, &census_for(16), Some(10)));
    // A single segment with 15 loads must NOT skip the intermediate refusal at load 9.
    let mut added = vec![0_u64; budget.counts.len()];
    added[load_domain] = 15;
    let empty_census = Census::default();
    assert!(!budget.accept_segment_checked(&empty_census, &added, Some(&mut joint), verifier));
    assert_eq!(budget.counts[load_domain], 0);
    // Single-rung crossing to 10 slots after seeding 8 loads must refuse without mutating state.
    budget.counts[load_domain] = 8;
    if let Some(r) = &mut budget.reservation {
        r.commit(load_domain, 8);
    }
    joint.checked = true;
    added[load_domain] = 1;
    assert!(!budget.accept_segment_checked(&empty_census, &added, Some(&mut joint), verifier));
    assert_eq!(budget.counts[load_domain], 8);

    // Compare end-to-end scout cuts against exact scalar replay across the intermediate refusal.
    let advice = [1_u8; 8];
    let source = BinaryJoltProgram::from_rv64_image_with_profile(
        elf,
        Vec::new(),
        decoded,
        prep.bytecode().configuration().source_profile(),
    );
    let inputs = TraceInputs::new(Vec::new(), advice.to_vec(), Vec::new(), memory);
    let traced = SourceTracerBackend::for_bytecode(prep.bytecode(), DecodeMode::DataHoles)
        .with_misaligned_accesses(true)
        .with_protected_words(protected.clone())
        .trace_with_second_words(&source, inputs.clone())?;
    let image = prep.image();
    let execution = adapt_with_second_words(
        prep.bytecode(),
        &image,
        &layout,
        prep.verifier().program().metadata().entry_pc,
        &traced.0.trace,
        &traced.1,
    )?;
    let params = prep.registered_parameters()?;
    let make_builder = || -> Result<ChunkBuilder<'_, WhirBits>, ChunkingError> {
        ChunkBuilder::new(&prep, &statement, trace, None, &params)?
            .with_ram_exponent(10)?
            .with_untrusted_advice(&advice, 4)
    };
    let mut scalar = make_builder()?.admitting().into_admission()?;
    scalar.queue_ports(&[], &execution.straddles)?;
    let mut scalar_cuts = Vec::new();
    let mut scalar_rows = 0_u64;
    for &fact in &execution.facts[..execution.source_rows] {
        if let Some(cut) = scalar.push(fact)? {
            scalar_rows += cut.rows as u64;
            scalar_cuts.push((scalar_rows, cut.log_K_ram().unwrap()));
        }
    }
    let last = scalar.finish_admitted()?;
    scalar_rows += last.rows as u64;
    scalar_cuts.push((scalar_rows, last.log_K_ram().unwrap()));

    let mut scout_cuts = Vec::new();
    let _ = make_builder()?.admitting().plan_execution(
        |domains, ram_image| {
            Ok(Scout::for_program(
                &source,
                prep.bytecode(),
                DecodeMode::DataHoles,
                Some(protected.clone()),
                inputs,
                domains,
                ram_image,
            )?)
        },
        |_| Ok(()),
        |assembler, plan| {
            let geom = plan.geometry();
            let _ = assembler.build_planned(plan)?;
            scout_cuts.push((geom.end, geom.log_K_ram));
            Ok::<_, ChunkingError>(true)
        },
    )?;
    assert_eq!(scout_cuts.len(), 2);
    assert_eq!(scout_cuts, scalar_cuts);
    assert_eq!(scout_cuts[0].0, 10); // 2 setup instructions + 8 straddling loads before load 9 refuses
    Ok(())
}
