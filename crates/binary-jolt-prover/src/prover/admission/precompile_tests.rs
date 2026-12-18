use super::{scan_family_calls, witness_family_calls};
use crate::error::{BinaryJoltProverError, PrecompileReplayError, PrecompileStream};
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, CycleReader, PrecompileCycles, WitnessTrace};
use binary_jolt_arith::{
    records::KeccakRecord, Addon, Bytecode, Configuration, CycleFacts, Layout, LoweringInstruction,
    MemoryFamily, Mode,
};
use binary_jolt_isa::{decode_instruction, KeccakCall, PortCall, PortCycle, Profile};
use std::sync::Arc;

fn replay() -> BinaryJoltWitness {
    let configuration = Configuration::RV64I
        .with(Addon::Xgf128)
        .with(Addon::Zbc)
        .with(Addon::Xkeccak);
    let layout = Layout::new_with_configuration(6, 6, 0, configuration).unwrap();
    let stall = decode_instruction(0x0000_006f, 16, false, &Profile::RV64I).unwrap();
    let bytecode = Bytecode::preprocess_descriptors(
        &[
            LoweringInstruction::Family {
                pc: 0,
                mode: Mode::Gf(0),
                rs1: 2,
                rs2: 4,
                rd: 6,
            },
            LoweringInstruction::Family {
                pc: 4,
                mode: Mode::Cl(1),
                rs1: 2,
                rs2: 4,
                rd: 6,
            },
            LoweringInstruction::Call {
                pc: 8,
                family: MemoryFamily::Keccak,
                flavour: 2,
            },
            LoweringInstruction::Call {
                pc: 12,
                family: MemoryFamily::Keccak,
                flavour: 0,
            },
            LoweringInstruction::Source(stall),
        ],
        &layout,
    )
    .unwrap();
    let fact = |pc| {
        let index = bytecode.index_of_pc(pc).unwrap();
        CycleFacts {
            bytecode_index: index as u32,
            next_pc: 16,
            ..CycleFacts::default()
        }
    };
    let mut facts = vec![fact(16); 64];
    facts[10] = fact(0);
    facts[12] = fact(0);
    for cycle in [6, 15] {
        facts[cycle] = fact(4);
    }
    facts[16] = fact(8);
    facts[30] = fact(12);
    BinaryJoltWitness::from_facts(
        layout,
        StaticBytecode::new(bytecode).unwrap(),
        &facts,
        Vec::new(),
    )
    .unwrap()
}

fn keccak_calls() -> [PortCycle; 2] {
    [(16, KeccakCall::Sha3_256_64), (30, KeccakCall::KeccakF)].map(|(cycle, call)| PortCycle {
        cycle,
        call: PortCall::Keccak(call),
        ports: Vec::new(),
    })
}

// keep: (b) an overfull hosted schedule must fail before the first binary table
#[test]
fn overfull_frontend_precedes_family_tables() {
    use super::{CheckedInputs, FamilyInputs, TraceRef};
    use crate::family::records::TABLE_BUILDS;
    use crate::prover::tests::fixture::prepare_pair_at_trace_end;
    use binary_jolt_verifier::{
        admission::bounds::MAX_FRONTEND_MEMBERS,
        error::{BinaryJoltVerifierError, ProofDecodeError},
        grinding::RoundBatch,
        hosting::Hosting,
        program::ProgramMode,
    };

    let prepared = prepare_pair_at_trace_end(ProgramMode::Committed);
    let witness = &prepared.witness;
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("narrow fixture")
    };
    let inputs =
        FamilyInputs::scan(witness.layout().configuration(), witness, packed, None).unwrap();
    let checked = CheckedInputs::of_header(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        witness.trace_exponent().unwrap(),
        witness.layout().log_K_ram() as u8,
        &[1],
        witness.final_pc(),
    )
    .unwrap();
    let trace = TraceRef::new(witness.view(), packed);
    // The grammar cannot exceed the ceiling, so supply excess members to the same bound.
    let hosted = Hosting::from_integer_schedule(
        &[(RoundBatch::Bytecode, &[2][..]); MAX_FRONTEND_MEMBERS],
        &[],
    );
    TABLE_BUILDS.set(0);
    assert!(matches!(
        inputs.build(&checked, Some(&hosted), trace, None),
        Err(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Dimensions)
        ))
    ));
    assert_eq!(TABLE_BUILDS.get(), 0);
}

#[test]
fn replay_retains_literal_binary_and_keccak_positions() {
    let witness = replay();
    let common = witness.view();
    let positions = common.precompile_cycles().unwrap();
    assert_eq!(positions.gf(), [(10, 0), (12, 0)]);
    assert_eq!(positions.carryless(), [(6, 1), (15, 1)]);
    assert_eq!(positions.keccak_calls(), [16, 30]);
    assert_eq!(positions.keccak_lanes(), []);
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("expected narrow witness");
    };
    let reader = CycleReader::new(common, &packed.trace);
    let calls = keccak_calls();
    assert!(scan_family_calls(&reader, &calls).is_ok());
}

fn rejects(
    witness: &BinaryJoltWitness,
    edit: impl FnOnce(&mut PrecompileCycles),
    expected: PrecompileReplayError,
) {
    let mut common = witness.view();
    let mut positions = common.precompile_cycles().unwrap().clone();
    edit(&mut positions);
    common.precompile_cycles = Some(&positions);
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("expected narrow witness");
    };
    let reader = CycleReader::new(common, &packed.trace);
    match scan_family_calls(&reader, &keccak_calls()) {
        Err(BinaryJoltProverError::PrecompileReplay(actual)) => assert_eq!(actual, expected),
        Err(other) => panic!("expected {expected:?}, got {other:?}"),
        Ok(_) => panic!("admission accepted invalid replay positions, expected {expected:?}"),
    }
}

#[test]
fn admission_rejects_moved_duplicate_reversed_and_missing_gf_pairs() {
    let witness = replay();
    let stream = PrecompileStream::Gf;
    rejects(
        &witness,
        |positions| positions.edit_positions(|gf, _, _, _| gf[0].0 = 11),
        PrecompileReplayError::Row { stream, cycle: 11 },
    );
    rejects(
        &witness,
        |positions| positions.edit_positions(|gf, _, _, _| gf[1] = gf[0]),
        PrecompileReplayError::Order {
            stream,
            previous: 10,
            cycle: 10,
        },
    );
    rejects(
        &witness,
        |positions| positions.edit_positions(|gf, _, _, _| gf.swap(0, 1)),
        PrecompileReplayError::Order {
            stream,
            previous: 12,
            cycle: 10,
        },
    );
    rejects(
        &witness,
        |positions| positions.edit_positions(|gf, _, _, _| gf.truncate(1)),
        PrecompileReplayError::Coverage {
            stream,
            expected: 2,
            found: 1,
        },
    );
}

#[test]
fn admission_rejects_duplicate_missing_and_reversed_carryless_rows() {
    let witness = replay();
    let stream = PrecompileStream::Carryless;
    rejects(
        &witness,
        |positions| positions.edit_positions(|_, cl, _, _| cl[1] = cl[0]),
        PrecompileReplayError::Order {
            stream,
            previous: 6,
            cycle: 6,
        },
    );
    rejects(
        &witness,
        |positions| positions.edit_positions(|_, cl, _, _| cl.truncate(1)),
        PrecompileReplayError::Coverage {
            stream,
            expected: 2,
            found: 1,
        },
    );
    rejects(
        &witness,
        |positions| positions.edit_positions(|_, cl, _, _| cl.swap(0, 1)),
        PrecompileReplayError::Order {
            stream,
            previous: 15,
            cycle: 6,
        },
    );
}

// keep: (e) admission binds the port record inventory to fetched call cycles
#[test]
fn admission_rejects_missing_duplicate_and_reordered_keccak_ports() {
    let witness = replay();
    let WitnessTrace::Narrow(packed) = &witness.trace else {
        panic!("expected narrow witness");
    };
    let reader = CycleReader::new(witness.view(), &packed.trace);
    let check = |ports: &[PortCycle], cycle| {
        assert!(matches!(
            scan_family_calls(&reader, ports),
            Err(BinaryJoltProverError::PrecompileReplay(PrecompileReplayError::Row {
                stream: PrecompileStream::KeccakCall,
                cycle: actual,
            })) if actual == cycle
        ));
    };
    let calls = keccak_calls();
    check(&calls[..1], 30);
    check(&[calls[0].clone(), calls[0].clone()], 30);
    check(&[calls[1].clone(), calls[0].clone()], 16);
    let [first, mut replacement] = calls;
    replacement.cycle = 29;
    check(&[first, replacement], 30);
}

// keep: (c) admission binds emitted record counts, cycles, and flavours to the observed port calls.
#[test]
fn admission_checks_keccak_record_metadata_before_placement() {
    let mut witness = replay();
    witness.port_calls = Arc::from(keccak_calls());
    let admit = |witness: &BinaryJoltWitness| {
        let WitnessTrace::Narrow(packed) = &witness.trace else {
            panic!("expected narrow witness");
        };
        let reader = CycleReader::new(witness.view(), &packed.trace);
        witness_family_calls(&reader, witness)
    };
    let stream = PrecompileStream::KeccakCall;
    assert!(matches!(
        admit(&witness),
        Err(BinaryJoltProverError::PrecompileReplay(
            PrecompileReplayError::Coverage {
                stream: PrecompileStream::KeccakCall,
                expected: 2,
                found: 0,
            }
        ))
    ));
    let records = &mut Arc::make_mut(witness.precompile_records.as_mut().unwrap()).keccak;
    *records = [(16, KeccakCall::Sha3_256_64), (30, KeccakCall::KeccakF)]
        .map(|(cycle, call)| KeccakRecord::from_ports(call, cycle, &[]))
        .into();
    assert!(admit(&witness).is_ok());
    let check = |witness: &BinaryJoltWitness, cycle| {
        assert!(matches!(
            admit(witness),
            Err(BinaryJoltProverError::PrecompileReplay(PrecompileReplayError::Row {
                stream: actual_stream,
                cycle: actual_cycle,
            })) if actual_stream == stream && actual_cycle == cycle
        ));
    };
    Arc::make_mut(witness.precompile_records.as_mut().unwrap())
        .keccak
        .swap(0, 1);
    check(&witness, 16);
    let records = &mut Arc::make_mut(witness.precompile_records.as_mut().unwrap()).keccak;
    records.swap(0, 1);
    records[1].flags = records[0].flags;
    check(&witness, 30);
}
