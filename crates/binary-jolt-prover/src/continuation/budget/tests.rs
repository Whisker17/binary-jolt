#![expect(
    clippy::unwrap_used,
    reason = "the record budget fixtures must succeed"
)]

use std::{error::Error, sync::Arc};

use super::{Census, ChunkCensus, JointBudget, RecordBudget};
use crate::{
    continuation::{
        check_execution_header, fit, pad_supplied_rows, ChunkAssembler, ChunkBuilder,
        ChunkingError, CutChunk,
    },
    error::CapacityError,
    plane::BinaryJoltWitness,
    prover::ProverPreprocessing,
    witness_fixtures::asm,
};
use binary_jolt_arith::{
    bytecode::Mode, integer::MOpcode, keccak::KeccakNative, Addon, BytecodeRow, Configuration,
    CycleFacts, KeccakCall, MemoryCall, Variant,
};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution};
use binary_jolt_verifier::admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::descriptor::{
        rows, ContinuationScope, DomainError, RegistrationDescriptor, GF128_SLOT,
    },
    admission::Admission,
    continuation::{Continuation, Role},
    error::BinaryJoltVerifierError,
    key::MAX_FAMILY_EXPONENT,
    program::{MachineConfig, ProgramMode},
    snapshot::SnapshotIdentity,
    statement::{CheckedInputs, Statement, TraceExponent},
    whir::WhirBits,
};
use common::jolt_device::MemoryConfig;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

// keep: (a) the cutter uses the joint padded size for imbalanced Keccak partitions
#[test]
fn keccak_record_budget_counts_joint_instances() {
    let rows = [KeccakCall::Sha3_256_64, KeccakCall::KeccakF].map(|call| BytecodeRow {
        call: Some(MemoryCall::Keccak(call)),
        ..BytecodeRow::default()
    });
    let mut budget = RecordBudget::unlimited(&rows, false).unwrap();
    let sponge = CycleFacts {
        bytecode_index: 1,
        ..CycleFacts::default()
    };
    for _ in 0..513 {
        assert!(budget.accept(&sponge));
    }
    let native_log = |budget: &RecordBudget| {
        use std::num::NonZeroU32;
        KeccakNative::new(
            budget
                .chunk_counts(&[])
                .calls
                .keccak
                .map(|n| NonZeroU32::new(n as u32)),
        )
        .map(KeccakNative::n)
    };
    assert_eq!(native_log(&budget), Some(10));
    assert!(budget.accept(&CycleFacts::default()));
    assert_eq!(native_log(&budget), Some(11));
}

// keep: (a) each Xbigint class can fill its own chunk-sized budget beyond the old T18 limit
#[test]
fn bigint_record_budget_is_per_class() {
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let descriptor = rows::fixture(configuration, 2).unwrap();
    let bytecode = [false, true].map(|inverse| BytecodeRow {
        variant: Some(Variant::ADVICE),
        call: Some(MemoryCall::Bigint(
            BigintFlavour::from_slot(0, inverse).unwrap(),
        )),
        ..BytecodeRow::default()
    });
    let mut budget = RecordBudget::new(&bytecode, &descriptor, 19).unwrap();
    let mul = CycleFacts::default();
    let inv = CycleFacts {
        bytecode_index: 1,
        ..CycleFacts::default()
    };
    for _ in 0..(1 << 19) {
        assert!(budget.accept(&mul));
    }
    assert!(!budget.accept(&mul));
    assert!(budget.accept(&inv));
}

#[test]
fn bigint_record_budget_counts_the_call_moved_by_a_trace_size_cut() {
    let configuration = Configuration::RV64I.with(Addon::Xbigint);
    let descriptor = rows::fixture(configuration, 2).unwrap();
    const FIRST_CALL: usize = 27;
    let flavour = BigintFlavour::from_slot(0, false).unwrap();
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::auipc(10, 2),
        asm::addi(10, 10, -8),
        asm::addi(11, 10, 32),
        asm::addi(12, 10, 64),
    ];
    words.resize(FIRST_CALL, asm::addi(0, 0, 0));
    words.extend([flavour.word(), flavour.word(), asm::jolt_success()]);
    let (preprocessing, statement, execution) =
        committed_program_with_heap(&words, configuration, Some(&descriptor), FIXTURE_HEAP_SIZE);
    let parameters = Default::default();
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<5>(),
        None,
        &parameters,
    )
    .unwrap();
    builder.queue_port_calls(&execution.ports).unwrap();
    // A one-record budget exercises both cuts in a 32-row fixture.
    let budget = builder.cut.budget.as_mut().unwrap();
    let domain = budget.bigint_domains[usize::from(flavour.index())].unwrap();
    Arc::make_mut(&mut budget.limits).domains[domain] = 1;
    budget.limit_successor(domain, 1);
    let mut facts = execution.facts.as_slice();
    let mut lengths = Vec::new();
    loop {
        let (chunk, rest) = builder.extend(facts).unwrap();
        facts = rest;
        let Some(chunk) = chunk else { break };
        assert_eq!(
            chunk.witness.trace_exponent().unwrap(),
            TraceExponent::literal::<5>()
        );
        lengths.push(
            chunk
                .statement
                .continuation
                .as_ref()
                .and_then(Continuation::t_c),
        );
        // A port key's boundary carries the 32 architectural registers and no x33 nonce.
        assert_eq!(chunk.witness.final_registers().len(), 32);
    }
    assert_eq!(facts, []);
    let last = builder.finish().unwrap();
    assert_eq!(last.witness.initial_registers().len(), 32);
    // The one-record budget cuts right after the first one-cycle call.
    assert_eq!(lengths, [Some(FIRST_CALL as u64 + 1)]);
}

const FIXTURE_HEAP_SIZE: u64 = 0x4000;

/// A committed-mode program traced at T=32, under `descriptor` when one is given.
fn committed_program(
    words: &[u32],
    configuration: Configuration,
    descriptor: Option<&RegistrationDescriptor>,
) -> (ProverPreprocessing<WhirBits>, Statement, Vec<CycleFacts>) {
    let (preprocessing, statement, execution) =
        committed_program_with_heap(words, configuration, descriptor, FIXTURE_HEAP_SIZE);
    (preprocessing, statement, execution.facts)
}

fn committed_program_with_heap(
    words: &[u32],
    configuration: Configuration,
    descriptor: Option<&RegistrationDescriptor>,
    heap_size: u64,
) -> (ProverPreprocessing<WhirBits>, Statement, Execution) {
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let program = preprocess_with_configuration(
        &elf,
        MemoryConfig {
            max_input_size: 0,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size,
            program_size: None,
        },
        DecodeMode::Strict,
        configuration,
    )
    .unwrap();
    let bytecode = if configuration.ap() {
        program.bytecode.with_continuations().unwrap()
    } else {
        program.bytecode
    };
    let execution = trace_adapt(
        &elf,
        &[],
        &program.memory_config,
        DecodeMode::Strict,
        &bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    let config = MachineConfig {
        program: ProgramMode::Committed,
        ..MachineConfig::default()
    };
    let preprocessing = match descriptor {
        Some(descriptor) => ProverPreprocessing::<WhirBits>::new_descriptor(
            bytecode,
            program.image,
            config,
            (),
            descriptor.digest(),
            &Admission::admit(DescriptorPolicy::experimental(), &descriptor.encode()).unwrap(),
            program.entry_pc,
        ),
        None => ProverPreprocessing::<WhirBits>::admitted(
            bytecode,
            program.image,
            config,
            (),
            &Admission::chunk_fixture::<WhirBits>(configuration, ProgramMode::Committed),
            program.entry_pc,
        ),
    }
    .unwrap();
    let statement = Statement {
        device: execution.device,
        continuation: None,
    };
    (preprocessing, statement, execution.trace)
}

fn m_row(opcode: MOpcode) -> BytecodeRow {
    BytecodeRow {
        mode: Mode::for_source(opcode.source_kind()),
        ..BytecodeRow::default()
    }
}

fn fact(bytecode_index: u32) -> CycleFacts {
    CycleFacts {
        bytecode_index,
        ..CycleFacts::default()
    }
}

// keep: (b) a segment and the row cutter both charge the rounded M capacities
#[test]
fn m_limit_counts_rounded_reservations_across_classes() {
    let row = rows::fixture(Configuration::RV64I.with(Addon::M), 2).unwrap();
    let bytecode = [m_row(MOpcode::MUL), m_row(MOpcode::REM)];
    let mut budget = RecordBudget::new(&bytecode, &row, 28)
        .unwrap()
        .with_ladder(TraceExponent::literal::<28>());
    let [mul, rem] = [0, 1].map(|index| budget.start(&fact(index)).unwrap());
    // In units of 2^23 the ladder takes MUL from 8 to 10 and REM from 6 to 7.
    // Each increment fits alone, but both would reserve 17 units against a limit of 16.
    budget.add(mul, 8 << 23);
    budget.add(rem, 6 << 23);
    let mut added = vec![0; budget.counts.len()];
    added[rem] = 1;
    assert_eq!(budget.check_added(&added, false), Some(1));
    added[mul] = 1;
    assert_eq!(budget.check_added(&added, false), None);
    assert!(budget.accept(&fact(0)));
    assert!(!budget.accept(&fact(1)));
    assert!(budget.accept(&fact(0)));
}

#[test]
fn record_budget_checks_each_class_and_the_m_total_before_a_cut() {
    // At T20 the trace bounds both the M total and each class.
    let trace_bits = 20;
    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let bytecode = [
        m_row(MOpcode::MUL),
        m_row(MOpcode::REM),
        m_row(MOpcode::DIV),
        BytecodeRow {
            mode: Some(Mode::Gf(0)),
            pc: 0x8000_0000,
            ..BytecodeRow::default()
        },
        BytecodeRow::default(),
        BytecodeRow::default(),
    ];
    let limits = row.record_limits(trace_bits).unwrap();
    assert_eq!(limits.m_records, 1 << trace_bits);
    let m_total = usize::try_from(limits.m_records).unwrap();
    let gf_pairs = limits
        .domains
        .iter()
        .find_map(|&(key, limit)| (key.component_slot == GF128_SLOT).then_some(limit))
        .map(|limit| usize::try_from(limit).unwrap())
        .unwrap();
    let mut budget = RecordBudget::new(&bytecode, &row, trace_bits).unwrap();
    assert!(budget.accept_all(&vec![fact(0); m_total / 2]));
    assert!(budget.accept_all(&vec![fact(1); m_total / 2]));
    // MUL and signed REM together fill the trace-wide M ceiling, and P1 plans the full chunk.
    assert!(budget.plans(&[], trace_bits));
    assert!(!budget.accept_all(&[fact(5), fact(2)]));
    assert!(!budget.accept(&fact(2)));
    assert!(budget.accept(&fact(5)));
    assert!(budget.accept_all(&vec![fact(3); gf_pairs]));
    assert!(!budget.accept(&fact(3)));
    // An ordinary row starts no record.
    assert!(budget.accept(&fact(4)));
    // A successor recounts the carried rows.
    assert!(budget.restart(&[fact(3), fact(4)], &fact(2)));
    assert!(budget.plans(&[fact(3), fact(4)], trace_bits));
    let carried = vec![fact(0); m_total + 1];
    assert!(!budget.restart(&carried, &fact(5)));
}

// keep: (c) native GKR padding never increases the number of live calls a chunk admits
#[test]
fn single_and_chunk_budgets_bound_live_keccak_calls() {
    let word_20 = Configuration::RV64I
        .with(Addon::M)
        .with(Addon::Zicclsm)
        .with(Addon::Xkeccak);
    let call = [BytecodeRow {
        variant: Some(Variant::ADVICE),
        call: Some(MemoryCall::Keccak(KeccakCall::KeccakF)),
        ..BytecodeRow::default()
    }];
    let production = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    for row in [rows::fixture(word_20, 2).unwrap(), production] {
        let mut budget = RecordBudget::new(&call, &row, 6).unwrap();
        assert!(budget.fits_single());
        assert!(budget.accept(&fact(0)));
        assert!(budget.fits_single());
        assert!(budget.accept_all(&[fact(0); (1 << 6) - 1]));
        assert!(budget.fits_single());
        assert!(!budget.accept(&fact(0)));
    }
}

fn mul(rd: u8, rs1: u8, rs2: u8) -> u32 {
    (1 << 25) | u32::from(rs2) << 20 | u32::from(rs1) << 15 | u32::from(rd) << 7 | 0x33
}

fn clmul(rd: u8, rs1: u8, rs2: u8) -> u32 {
    mul(rd, rs1, rs2) | (1 << 27) | (1 << 12)
}

#[test]
fn m_limits_cut_between_complete_operations_and_report_capacity() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let descriptor = rows::fixture(configuration, 2).unwrap();
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8), asm::addi(5, 0, 3)];
    words.extend([mul(6, 5, 5); 5]);
    words.push(asm::jolt_success());
    let (preprocessing, statement, facts) =
        committed_program(&words, configuration, Some(&descriptor));
    let parameters = Default::default();
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<5>(),
        None,
        &parameters,
    )
    .unwrap();
    let budget = builder.cut.budget.as_mut().unwrap();
    let mul_domain = budget.m_domains[MOpcode::MUL as usize].unwrap();
    Arc::make_mut(&mut budget.limits).domains[mul_domain] = 2;
    budget.limit_successor(mul_domain, 2);
    let mut rest = facts.as_slice();
    for cycles in [5, 2] {
        let (chunk, next) = builder.extend(rest).unwrap();
        let chunk = chunk.unwrap();
        assert_eq!(
            chunk
                .statement
                .continuation
                .as_ref()
                .and_then(Continuation::t_c),
            Some(cycles),
        );
        rest = next;
    }
    let (chunk, rest) = builder.extend(rest).unwrap();
    assert!(chunk.is_none() && rest.is_empty());
    assert!(builder.finish().is_ok());

    // A horizon of two chunks refuses the second nonterminal cut.
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<5>(),
        None,
        &parameters,
    )
    .unwrap();
    builder.cut.horizon = Some(2);
    let budget = builder.cut.budget.as_mut().unwrap();
    Arc::make_mut(&mut budget.limits).domains[mul_domain] = 2;
    budget.limit_successor(mul_domain, 2);
    let (chunk, rest) = builder.extend(&facts).unwrap();
    assert!(chunk.is_some());
    assert!(matches!(
        builder.extend(rest),
        Err(ChunkingError::Capacity(CapacityError::Horizon {
            chunks: 2
        }))
    ));

    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<5>(),
        None,
        &parameters,
    )
    .unwrap();
    let budget = builder.cut.budget.as_mut().unwrap();
    Arc::make_mut(&mut budget.limits).domains[mul_domain] = 0;
    budget.limit_successor(mul_domain, 0);
    let (predecessor, rest) = builder.extend(&facts).unwrap();
    assert_eq!(
        predecessor
            .unwrap()
            .statement
            .continuation
            .as_ref()
            .and_then(Continuation::t_c),
        Some(3),
    );
    assert!(matches!(
        builder.extend(rest),
        Err(ChunkingError::Capacity(CapacityError::Operation {
            chunk: 1,
            fact: 0
        }))
    ));
}

#[cfg(feature = "test-utils")]
// keep: (e) a refused successor leaves the row-five cut provable and stops later proofs.
#[test]
fn scout_releases_five_row_cut_before_refused_successor() {
    use crate::backend::BinaryJoltBackend;
    use binary_jolt_tracer::segment::RecordDomains;
    use binary_jolt_verifier::verifier::{verify, Chunk, VerifyRequest};

    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let descriptor = rows::fixture(configuration, 2).unwrap();
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8), asm::addi(5, 0, 3)];
    words.extend([mul(6, 5, 5); 5]);
    words.resize(33, asm::addi(0, 0, 0));
    words.push(asm::jolt_success());
    let (preprocessing, statement, _) = committed_program(&words, configuration, Some(&descriptor));
    let parameters = Default::default();
    let proof_backend = BinaryJoltBackend::optimized();
    let builder = || {
        let mut builder = ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )
        .unwrap();
        let budget = builder.cut.budget.as_mut().unwrap();
        let mul_domain = budget.m_domains[MOpcode::MUL as usize].unwrap();
        Arc::make_mut(&mut budget.limits).domains[mul_domain] = 2;
        budget.limit_successor(mul_domain, 0);
        builder
    };
    let start = preflight::scout_start(&preprocessing, &words);
    let (prove, mut sealer) = builder().into_prover(&proof_backend).into_parts();
    let mut proved = 0;
    let result = prove.plan_execution(
        &start,
        |_| Ok(()),
        |assembler, plan| {
            assert_eq!(plan.geometry().end, 5);
            let sealed = sealer
                .prove_assembled(assembler.assemble_planned(plan, || {})?, None)?
                .finish()?;
            let _ = verify(VerifyRequest::chunk_bytes(
                preprocessing.verifier(),
                &sealed.chunk.statement,
                &sealed.chunk.proof,
                Chunk::default(),
            ))
            .unwrap();
            proved += 1;
            Ok(true)
        },
    );
    assert!(
        matches!(
            result,
            Err(ChunkingError::Capacity(CapacityError::Operation {
                chunk: 1,
                fact: 0
            }))
        ),
        "refusal after {proved} verified chunks: {:?}",
        result.err()
    );
    assert_eq!(proved, 1);

    let inconsistent = builder();
    let map = inconsistent.cut.record_domains().unwrap();
    let malformed = RecordDomains::new(Vec::new(), map.straddles(), map.count()).unwrap();
    let result = inconsistent.plan_execution(
        |_, image| start(malformed, image),
        |_| Ok(()),
        |_, _| Ok(true),
    );
    assert!(
        matches!(result, Err(ChunkingError::Dimension)),
        "unexpected replay result: {:?}",
        result.err()
    );
}

fn joint_program(row: &RegistrationDescriptor) -> (ProverPreprocessing<WhirBits>, Statement) {
    let policy = DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
    joint_fixture(row, policy)
}

fn joint_fixture(
    row: &RegistrationDescriptor,
    policy: DescriptorPolicy,
) -> (ProverPreprocessing<WhirBits>, Statement) {
    use common::jolt_device::JoltDevice;
    use jolt_riscv::JOLT_SUCCESS_WORD;

    let admission = Admission::admit(policy, &row.encode()).unwrap();
    let words = [
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(5, 0, 3),
        mul(6, 5, 5),
        asm::addi(21, 0, 1),
        asm::sd(20, 21, 0),
        JOLT_SUCCESS_WORD,
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let (preprocessing, admitted) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
        &elf,
        MemoryConfig {
            max_input_size: 0,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 32,
            stack_size: 256,
            heap_size: 0x4000,
            program_size: Some(0x1000),
        },
        DecodeMode::Strict,
        (),
        true,
        row.fields().configuration,
        &admission,
    )
    .unwrap();
    let statement = Statement {
        device: JoltDevice::new(&admitted.memory_config()),
        continuation: None,
    };
    (preprocessing, statement)
}

// keep: (e) a cut must fit the declared capacities, including any explicit rounding
#[test]
fn advised_cuts_budget_the_record_ceilings() {
    for row in [
        rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap(),
        rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap(),
    ] {
        let (program, statement) = joint_program(&row);
        let verifier = program.verifier();
        let log_T = TraceExponent::literal::<6>();
        let checked = CheckedInputs::of_statement(
            verifier,
            &statement,
            log_T,
            10,
            verifier.program().metadata().entry_pc,
        )
        .unwrap();
        let bytecode = program.bytecode().rows();
        let mut budget = JointBudget::new(row, verifier, bytecode, &statement, log_T, Some(10));
        let origin = budget.clone();
        let mut census = ChunkCensus::default();
        census.m[MOpcode::MUL as usize] = 20;
        census.m[MOpcode::MULHU as usize] = 36;
        let layout = checked.layout();
        let place = |counts: &ChunkCensus, role| {
            fit::place_families(verifier, layout, checked.log_T(), counts, Some(role))
        };
        assert_eq!(budget.admitted_ram(verifier, &census, Some(10)), Some(10));
        let mut ceilings = census;
        ceilings.m[MOpcode::MUL as usize] = 32;
        ceilings.m[MOpcode::MULHU as usize] = 64;
        assert_eq!(budget.admitted_ram(verifier, &ceilings, Some(10)), None);
        for role in [Role::Single, Role::First] {
            assert!(place(&census, role).is_ok());
            assert_eq!(
                budget.select_placement(verifier, &ceilings, Some(10), &[role]),
                None
            );
            if layout.configuration().xbigint() {
                assert!(matches!(
                    place(&ceilings, role),
                    Err(BinaryJoltVerifierError::InvalidHeader(
                        DomainError::Resource("live cycles")
                    ))
                ));
            }
        }
        census.m[MOpcode::MULHU as usize] = 32;
        assert_eq!(budget.admitted_ram(verifier, &census, Some(10)), Some(10));
        assert!(place(&census, Role::First).is_ok());
        census.m[MOpcode::MUL as usize] = 32;
        assert_eq!(budget.admitted_ram(verifier, &census, Some(10)), Some(10));
        assert!(origin.cut.get().is_some());
        budget.successor(&[], Some(10));
        assert!(budget.cut.get().is_none());
        assert!(origin.cut.get().is_some());
    }
}

#[test]
fn a_joint_budget_crossing_cuts_and_retries_the_operation() {
    use binary_jolt_verifier::bitz::plan::{plan_bigint_records, PlanError};

    let config = RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);
    let (preprocessing, statement) =
        joint_program(&rows::continuation_advice_benchmark(config).unwrap());
    let opcode = MOpcode::MUL as usize;
    let parameters = Default::default();
    for (log_t, edge) in [(26, 1_u64 << 25), (28, 1_u64 << 27)] {
        let work = |live: u64| {
            let mut rounded = [0; MOpcode::ALL.len()];
            rounded[opcode] = live.next_power_of_two();
            plan_bigint_records(&rounded, &Default::default(), log_t)
                .map(|plan| plan.unwrap().schedule.work)
        };
        let ram_exponents = [10; 2];
        let mut builder = ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::try_from(u64::from(log_t)).unwrap(),
            Some(&ram_exponents),
            &parameters,
        )
        .unwrap()
        .with_memory_limit(u64::MAX);
        let cut = &mut builder.cut;
        let budget = cut.budget.as_mut().unwrap();
        let domain = budget.m_domains[opcode].unwrap();
        let (bytecode_index, multiply) = preprocessing
            .bytecode()
            .rows()
            .iter()
            .enumerate()
            .find(|(index, _)| budget.start(&fact(*index as u32)) == Some(domain))
            .unwrap();
        let multiply = CycleFacts {
            bytecode_index: bytecode_index as u32,
            next_pc: multiply.fall_through_pc,
            ..CycleFacts::default()
        };
        // Seed the prefix so two pushes exercise both record buckets.
        budget.counts[domain] = edge - 1;
        budget.m_records = edge - 1;
        assert!(cut.push(multiply).unwrap().is_none());
        // At T28 the next reservation exceeds the joint M cap before planning.
        assert_eq!(cut.budget.as_ref().unwrap().fits(domain, 1), log_t == 26);
        let mut added = vec![0; cut.budget.as_ref().unwrap().counts.len()];
        added[domain] = 1;
        let segment = Census {
            rows: 1,
            ..Census::default()
        };
        assert!(!cut.try_segment(&segment, &added));
        let next = cut.push(multiply).unwrap();
        if log_t == 26 {
            assert_eq!(work(edge + 1), Ok(128_432));
            assert!(next.is_none());
            assert_eq!(
                cut.budget.as_ref().unwrap().chunk_counts(&[]).m[opcode],
                edge + 1
            );
        } else {
            assert_eq!(work(edge), Ok(128_850));
            assert_eq!(work(edge + 1), Err(PlanError::NoSchedule));
            let prefix = next.unwrap();
            assert_eq!(prefix.census.unwrap().m[opcode], edge);
            assert!(prefix.successor.is_ok());
            let suffix = builder.cut.finish(None).unwrap();
            assert_eq!(suffix.census.unwrap().m[opcode], 1);
        }
    }
}

/// A short terminal RV64I program at T26 and RAM exponent 20, whose terminal
/// chunk pads its facts to 2^26 beside the witness.
fn padded_t26() -> (ProverPreprocessing<WhirBits>, Statement, Vec<CycleFacts>) {
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8)];
    words.push(asm::jolt_success());
    // An 8 MiB heap admits RAM exponent 20.
    let configuration = Configuration::RV64I.with(Addon::Xgf128);
    let row = rows::fixture_for_scope(
        configuration,
        ProgramMode::Committed,
        ContinuationScope::TestChunks,
    )
    .unwrap();
    let (preprocessing, statement, execution) =
        committed_program_with_heap(&words, configuration, Some(&row), 8 << 20);
    (preprocessing, statement, execution.facts)
}

// keep: (a) both adjacent snapshot domains constrain the chunk's RAM layout.
#[test]
fn continuation_ram_sizes_include_both_snapshot_exponents() {
    for exponents in [[8, 10], [10, 8]] {
        let minimum = super::ram_minimum(Configuration::RV64I, [], exponents).unwrap();
        assert_eq!(minimum, 10);
    }
}

#[test]
fn admission_carries_unaligned_rows_across_a_full_chunk() {
    let (preprocessing, statement, facts) = padded_t26();
    let parameters = Default::default();
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<26>(),
        None,
        &parameters,
    )
    .unwrap();
    builder.cut.cycles = 3;
    let mut cutter = builder.into_admission().unwrap();
    let index = facts[0].bytecode_index;

    for _ in 0..2 {
        assert!(cutter.push(fact(index)).unwrap().is_none());
    }
    assert!(cutter
        .push(CycleFacts {
            next_pc: 1,
            ram_word_index: 123,
            ..fact(index)
        })
        .unwrap()
        .is_none());

    let cut = cutter.push(fact(index)).unwrap().unwrap();
    assert_eq!(cut.rows, 2);
    assert_eq!(cut.accessed_ram_words(), 1);
    assert!(cut.successor.is_ok());
    assert!(cutter.push(fact(index)).unwrap().is_none());
    let last = cutter.finish_admitted().unwrap();
    assert_eq!(last.rows, 3);
    assert_eq!(last.accessed_ram_words(), 124);
}

const SIX_GIB: u64 = 6 << 30;

#[test]
fn a_terminal_chunk_prices_its_padded_facts() {
    let (preprocessing, statement, facts) = padded_t26();
    let exponents = [20];
    let parameters = Default::default();
    let checked = check_execution_header(
        &preprocessing,
        &statement,
        TraceExponent::literal::<26>(),
        20,
        facts.last().unwrap().next_pc,
    )
    .unwrap();
    assert_eq!(checked.layout().log_K_ram(), 20);
    // The price of this chunk without its facts, plus 2^26 padded facts.
    let bytes = fit::build_bytes(checked.layout(), 1 << 26, 0, false).unwrap();
    let padded_facts = (1_u64 << 26) * std::mem::size_of::<CycleFacts>() as u64;
    assert_eq!(bytes, 5_913_968_640 + padded_facts);
    assert!(bytes > SIX_GIB);
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<26>(),
        Some(&exponents),
        &parameters,
    )
    .unwrap()
    .with_memory_limit(SIX_GIB);
    for fact in facts {
        assert!(builder.push(fact).unwrap().is_none());
    }
    let result = builder.finish();
    assert!(
        matches!(
            &result,
            Err(ChunkingError::Capacity(CapacityError::Memory { chunk: 0, bytes: refused, limit: SIX_GIB }))
                if *refused == bytes
        ),
        "{:?}",
        result.err()
    );
}

#[test]
fn extend_checks_the_fact_buffer_before_reserving_it() {
    let (preprocessing, statement, facts) = padded_t26();
    let parameters = Default::default();
    let limit = fit::fact_bytes(1 << 26).unwrap() - 1;
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<26>(),
        None,
        &parameters,
    )
    .unwrap()
    .with_memory_limit(limit);
    let result = builder.extend(&facts).map(drop);
    assert!(
        matches!(
            result,
            Err(ChunkingError::Capacity(CapacityError::Memory { chunk: 0, limit: refused, .. }))
                if refused == limit
        ),
        "{result:?}"
    );
    assert_eq!(builder.cut.rows.capacity(), 0);
    assert!(builder.push(facts[0]).is_err());
}

#[test]
fn padding_a_carried_fact_buffer_stays_within_its_priced_slots() {
    // A terminal T64 chunk prices 64 fact slots. Carried facts can leave its
    // buffer at 32 facts in 48 slots; a plain `resize` to 64 would double the
    // capacity to 96.
    let mut rows = Vec::with_capacity(48);
    rows.resize(32, fact(0));
    pad_supplied_rows(&mut rows, 64, fact(0));
    assert_eq!(rows.len(), 64);
    assert!(rows.capacity() <= 64);
}

#[test]
fn a_two_row_chunk_reserves_at_most_two_fact_slots() {
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8)];
    words.push(asm::jolt_success());
    let (preprocessing, statement, _) =
        committed_program(&words, Configuration::RV64I.with(Addon::Zicclsm), None);
    let parameters = Default::default();
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<1>(),
        None,
        &parameters,
    )
    .unwrap()
    .with_memory_limit(u64::MAX);
    assert_eq!(builder.cut.cycles, 2);
    while builder.cut.rows.len() < 2 {
        builder.cut.reserve_fact().unwrap();
        builder.cut.rows.push(fact(0));
    }
    assert_eq!(builder.cut.rows.capacity(), 2);
}

#[test]
fn an_entry_operation_above_its_limit_refuses_on_fact_zero() {
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm);
    let descriptor = rows::fixture(configuration, 2).unwrap();
    let mut words = vec![mul(6, 5, 5), asm::auipc(20, 0), asm::addi(20, 20, -12)];
    words.push(asm::jolt_success());
    let (preprocessing, statement, facts) =
        committed_program(&words, configuration, Some(&descriptor));
    let parameters = Default::default();
    for through_extend in [false, true] {
        let mut builder = ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )
        .unwrap();
        let budget = builder.cut.budget.as_mut().unwrap();
        let mul_domain = budget.m_domains[MOpcode::MUL as usize].unwrap();
        Arc::make_mut(&mut budget.limits).domains[mul_domain] = 0;
        let result = if through_extend {
            builder.extend(&facts).map(drop)
        } else {
            builder.push(facts[0]).map(drop)
        };
        assert!(
            matches!(
                result,
                Err(ChunkingError::Capacity(CapacityError::Operation {
                    chunk: 0,
                    fact: 0
                }))
            ),
            "{result:?}"
        );
    }
}

#[cfg(feature = "test-utils")]
mod declared;
mod preflight;
mod proving_backend;

// keep: (c) one profile yields identical boundaries under both declaration rules
#[test]
fn profiled_operation_drains_before_the_terminal() -> Result<(), Box<dyn Error>> {
    use crate::continuation::{
        capacity::{CapacityPolicy, CapacityProfile},
        DeclarationRule, RunProfile,
    };
    use binary_jolt_arith::family::capacity::RecordType;
    let config = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let row = rows::fixture(config, 2)?;
    let mut words = vec![asm::auipc(20, 0), asm::addi(20, 20, -8), asm::addi(5, 0, 3)];
    words.extend([mul(6, 5, 5); 5]);
    words.push(asm::jolt_success());
    let (preprocessing, statement, facts) = committed_program(&words, config, Some(&row));
    let ty = RecordType::M(MOpcode::MUL);
    let pinned = CapacityProfile::from_capacities([(ty, 2)])?;
    let run = RunProfile::resolve(&row, 5, Some(pinned))?;
    for rule in [DeclarationRule::Trial, DeclarationRule::Profile] {
        let parameters = Default::default();
        let builder = ChunkBuilder::new(
            &preprocessing,
            &statement,
            TraceExponent::literal::<5>(),
            None,
            &parameters,
        )?
        .with_run_profile(run.clone(), rule)?;
        let counters = builder.counters();
        let mut cutter = builder.into_admission()?;
        let mut sizes = Vec::new();
        for &fact in &facts {
            if let Some(cut) = cutter.push(fact)? {
                sizes.push(cut.rows);
                assert_eq!(cut.declared_profile().and_then(|p| p.capacity(ty)), Some(2));
                cut.successor?;
            }
        }
        let middle = cutter.finish_next()?;
        assert!(!middle.is_terminal());
        assert_eq!(
            middle.declared_profile().and_then(|p| p.capacity(ty)),
            Some(2)
        );
        sizes.push(middle.rows);
        middle.successor?;
        let last = cutter.finish_next()?;
        assert!(last.is_terminal());
        sizes.push(last.rows);
        assert_eq!(sizes, [5, 2, facts.len() - 7]);
        assert_eq!(
            last.declared_profile().and_then(|p| p.capacity(ty)),
            Some(if rule == DeclarationRule::Trial { 1 } else { 2 })
        );
        assert_eq!(counters.snapshot().by_role, [0, 1, 1, 1]);
        super::super::prove::check_eof_proofs(&preprocessing, &statement, &facts, &run, rule)?;
    }
    let parameters = Default::default();
    let pinned = CapacityProfile::from_capacities([(ty, 6)])?;
    let mut builder = ChunkBuilder::new(
        &preprocessing,
        &statement,
        TraceExponent::literal::<5>(),
        None,
        &parameters,
    )?
    .with_capacity_policy(CapacityPolicy::Profile(pinned))?
    .admitting();
    let (chunk, rest) = builder.extend(&facts)?;
    assert!(chunk.is_none() && rest.is_empty());
    let terminal = builder.finish()?;
    assert!(matches!(
        terminal.witness.capacity_policy(),
        CapacityPolicy::Profile(profile) if profile.capacity(ty) == Some(6)
    ));
    let admission = terminal.admission.ok_or(ChunkingError::Dimension)?;
    let declared = admission
        .declared_records()
        .and_then(|r| r.get(ty))
        .ok_or(ChunkingError::Dimension)?;
    assert_eq!((declared.count(), declared.capacity()), (Some(5), 6));
    assert_eq!(
        admission
            .record_entries(&Default::default())?
            .get(ty)
            .and_then(|e| e.count()),
        Some(5)
    );
    Ok(())
}
