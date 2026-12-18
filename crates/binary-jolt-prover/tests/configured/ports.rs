//! Keccak and Xbigint keys after the port switch.
mod mixed_placement;
mod xbigint_scoped;

use super::family::mul;
use super::{
    asm, build_elf64, load_address, memory_config, prove, prove_traced, trace_program_under,
    traced_fixture, BinaryJoltBackend, StrtabOrder, Traced, TransparentBits, WhirBits,
};
use crate::wire;
use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::{
    integer::MOpcode, Addon, Configuration, LoweringInstruction, MemoryFamily, Mode, PortBytecode,
    PortFixture, Variant,
};
use binary_jolt_isa::{
    BigintFlavour, DecodeMode, KeccakCall, PortCall, PortCycle, PortFixture as TracePortFixture,
};
use binary_jolt_prover::bitz::bridge::observe_prefix_memory;
use binary_jolt_prover::continuation::chunk_execution_with_ports;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_prover::prover::{prove_with_untrusted_advice, ProverPreprocessing};
use binary_jolt_trace::{preprocess_with_configuration, AdapterError, Execution};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_transcript::RegrindingTranscript;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::admission::{
    descriptor::{rows, rows::RV64IM_ZICCLSM_XKECCAK},
    Admission,
};
use binary_jolt_verifier::continuation::Continuation;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use binary_jolt_verifier::key::{KeyError, ProgramKey};
use binary_jolt_verifier::points::lift;
use binary_jolt_verifier::program::{MachineConfig, ProgramMode};
use binary_jolt_verifier::proof::{
    inspect, inspect_checked,
    stream::{ProofReads, ReadSection},
};
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::statement::{CheckedInputs, Statement, TraceExponent};
use binary_jolt_verifier::verifier::{
    replay_bytes, verify, ByteAdmission, Chunk, Single, VerifyRequest,
};

use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::{One, Zero, F128};
use jolt_program::execution::{JoltProgram, TraceInputs};
use jolt_program::ProgramError;
use jolt_riscv::SourceInstructionKind as Kind;
use std::cell::Cell;
use std::collections::BTreeSet;
use std::rc::Rc;

const KECCAK_CALL: u32 = 0xc200_000b;
const BIGINT_CALL: u32 = 0xc400_000b;

/// Points x10, x11 and x12 at disjoint 256-byte RAM blocks for one port call.
fn call_program(calls: &[u32]) -> Vec<u32> {
    [
        asm::addi(10, 0, 1),
        asm::slli(10, 10, 31),
        asm::addi(10, 10, 1024),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
    ]
    .into_iter()
    .chain(calls.iter().copied())
    .chain([asm::jolt_success()])
    .collect()
}

fn keccak() -> Configuration {
    Configuration::RV64I.with(Addon::Xkeccak)
}

fn bigint() -> Configuration {
    Configuration::RV64I.with(Addon::Xbigint)
}

fn round_trip(traced: &Traced, mode: ProgramMode) {
    let (preprocessing, proof) = prove_port_key(traced, mode);
    let key = preprocessing.verifier();
    let _ = wire::check(&proof, key, &traced.statement);
}

fn prove_port_key(traced: &Traced, mode: ProgramMode) -> (ProverPreprocessing<WhirBits>, Vec<u8>) {
    let (preprocessing, witness) = traced_fixture::<WhirBits>(traced, mode);
    let proof = prove(
        &preprocessing,
        &traced.statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    (preprocessing, proof)
}

// keep: (a) a Keccak-only key proves and verifies its calls through `reduce.ports`
#[test]
fn keccak_only_key_proves_and_verifies_through_ports() {
    let traced = trace_program_under(&call_program(&[KECCAK_CALL, KECCAK_CALL]), keccak());
    assert_eq!(traced.execution.ports.len(), 2);
    let _ = prove_traced::<TransparentBits>(&traced, ProgramMode::Public);
    round_trip(&traced, ProgramMode::Committed);
}

// keep: (b) the registered native codec checks the exact length of a Keccak endpoint
#[test]
fn native_keccak_port_proof_round_trips_with_registration() {
    let traced = trace_program_under(&call_program(&[KECCAK_CALL, KECCAK_CALL]), keccak());
    assert_eq!(traced.execution.ports.len(), 2);
    let (preprocessing, witness) = traced_fixture::<WhirBits>(&traced, ProgramMode::Committed);
    let proof = prove(
        &preprocessing,
        &traced.statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    let key = preprocessing.verifier();
    assert_ne!(proof.len(), 0);
    let reads = wire::check(&proof, key, &traced.statement);
    let header = inspect(&proof, key, &traced.statement).unwrap();
    let end = proof.len();
    assert_eq!(header.byte_bound(), end as u64);
    let start = header.body_offset();
    let mut trailing = proof;
    for extra in [1, 1024] {
        trailing.resize(end + extra, 0);
        assert!(matches!(
            verify(VerifyRequest::bytes(
                key,
                &traced.statement,
                &trailing,
                ByteAdmission::Execution,
                Single::default(),
            )),
            Err(BinaryJoltVerifierError::Wire {
                at: 0,
                error: ProofDecodeError::Length
            })
        ));
        assert!(matches!(
            reads.replay(&trailing, || Ok(start)),
            Err(BinaryJoltVerifierError::Wire {at, error: ProofDecodeError::TrailingBytes}) if at == end
        ));
    }
}

// keep: (a) an occupied Xbigint key proves in both program modes
#[test]
fn xbigint_only_key_proves_and_verifies_through_ports() {
    let traced = trace_program_under(&call_program(&[BIGINT_CALL]), bigint());
    assert_eq!(traced.execution.ports.len(), 1);
    round_trip(&traced, ProgramMode::Public);
    round_trip(&traced, ProgramMode::Committed);
}

// keep: (a) every admitted Xbigint class has an occupied committed proof
#[test]
fn committed_program_proves_each_xbigint_port_class() {
    for flavour in BigintFlavour::all() {
        let mut words = call_program(&[flavour.word()]);
        drop(words.splice(5..5, [asm::addi(5, 0, 1), asm::sd(10, 5, 0)]));
        let traced = trace_program_under(&words, bigint());
        let [call] = traced.execution.ports.as_slice() else {
            panic!("expected one call for {flavour:?}");
        };
        assert_eq!(call.call, PortCall::Bigint(flavour));
        round_trip(&traced, ProgramMode::Committed);
    }
}

fn advised_port_proof(
    configuration: Configuration,
    words: &[u32],
    (calls, unaligned): (usize, u64),
) -> (ProverPreprocessing<WhirBits>, Statement, Vec<u8>) {
    let config = MemoryConfig {
        max_untrusted_advice_size: 8,
        ..memory_config()
    };
    let advice_value = 0x1234_5678_90ab_cdef_u64;
    let advice = advice_value.to_le_bytes();
    let memory = MemoryLayout::try_new(&config).unwrap();
    let mut advised_words = Vec::new();
    load_address(&mut advised_words, 16, memory.untrusted_advice_start);
    advised_words.push(asm::ld(16, 16, 0));
    advised_words.extend_from_slice(words);
    let elf = build_elf64(&advised_words, &[], StrtabOrder::GnuLd);
    let decode = DecodeMode::Strict;
    let program = preprocess_with_configuration(&elf, config, decode, configuration).unwrap();
    let protected = program.admit_advice_elf(&elf).unwrap();
    let backend = SourceTracerBackend::for_bytecode(&program.bytecode, decode)
        .with_protected_words(protected.clone());
    let profile = configuration.source_profile();
    let guest = JoltProgram::from_elf_bytes_with_profile(elf, profile.base_isa());
    let inputs = TraceInputs::new(
        Vec::new(),
        advice.to_vec(),
        Vec::new(),
        program.memory_config,
    );
    crate::segment_replay::assert_replays(
        &backend,
        &guest,
        inputs.clone(),
        &program.bytecode,
        decode,
        Some(protected),
    );
    let mut output = Execution::trace_ports_with_straddles(
        &backend,
        &guest,
        inputs,
        TracePortFixture::new(profile).unwrap(),
        &program.bytecode,
        &program.image,
        program.entry_pc,
    )
    .unwrap();
    let (execution, ports, straddles) = output.trace;
    assert!(!output.device.panic);
    assert_eq!(ports.len(), calls);
    assert_eq!(execution.unaligned_accesses, unaligned);
    assert!(execution
        .facts
        .iter()
        .any(|fact| fact.rd_post_value == advice_value));
    assert_eq!(output.device.untrusted_advice, advice);
    output.device.untrusted_advice.clear();
    let statement = Statement {
        continuation: None,
        device: output.device,
    };
    let ram_word = statement
        .device
        .memory_layout
        .remapped_word_address(memory.untrusted_advice_start)
        .unwrap();

    let row = if configuration.xbigint() {
        rows::fixture(configuration, 2)
    } else {
        rows::advice_fixture(configuration)
    }
    .unwrap();
    let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
        program.bytecode,
        program.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        row.digest(),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
        program.entry_pc,
    )
    .unwrap();
    let metadata = preprocessing.verifier().program().metadata();
    let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
    let log_K_ram = execution.log_K_ram.max((image_end - 1).bit_width() as u8);
    let checked = CheckedInputs::of_statement(
        &preprocessing,
        &statement,
        TraceExponent::try_from(u64::from(execution.log_T())).unwrap(),
        log_K_ram,
        execution.final_pc(),
    )
    .unwrap();
    let initial_ram = std::iter::once((ram_word, advice_value))
        .chain(preprocessing.initial_ram(&checked))
        .collect();
    let witness = BinaryJoltWitness::from_facts_with_ports(
        checked.layout().clone(),
        preprocessing.shared_bytecode().clone(),
        &execution.facts,
        initial_ram,
        &statement.device.memory_layout,
        &ports,
        &straddles,
    )
    .unwrap();
    let proof = prove_with_untrusted_advice(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
        &advice,
    )
    .unwrap();
    (preprocessing, statement, proof)
}

// keep: (a) occupied Keccak and Xbigint share a proof in both program modes
#[test]
fn mixed_keccak_xbigint_key_proves_and_verifies_through_ports() {
    let configuration = keccak().with(Addon::Xbigint);
    let traced = trace_program_under(&call_program(&[KECCAK_CALL, BIGINT_CALL]), configuration);
    assert_eq!(traced.execution.ports.len(), 2);
    round_trip(&traced, ProgramMode::Public);
    round_trip(&traced, ProgramMode::Committed);
}

// keep: (a) declared port families with zero calls prove in both program modes
#[test]
fn declared_but_empty_families_prove_and_verify() {
    for configuration in [keccak(), bigint(), keccak().with(Addon::Xbigint)] {
        let traced = trace_program_under(&call_program(&[]), configuration);
        assert_eq!(traced.execution.ports, [] as [PortCycle; 0]);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            round_trip(&traced, mode);
        }
    }
}

// keep: (a) the all-feature profile proves occupied ports, including with untrusted advice
#[test]
fn all_feature_production_profile_proves_with_ports() {
    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let mut words = call_program(&[KECCAK_CALL, BIGINT_CALL]);
    words.insert(5, asm::ld(15, 10, 7));
    let traced = trace_program_under(&words, configuration);
    assert_eq!(traced.execution.ports.len(), 2);
    assert_eq!(traced.execution.straddles.len(), 1);
    round_trip(&traced, ProgramMode::Public);
    round_trip(&traced, ProgramMode::Committed);

    let (preprocessing, statement, proof) = advised_port_proof(configuration, &words, (2, 1));
    let key = preprocessing.verifier();

    assert_eq!(
        verify(VerifyRequest::required_bytes(key, &statement, &proof)).unwrap(),
        8,
    );
}

// keep: (e) committed bytecode refuses the public fixture and out-of-domain key metadata
#[test]
fn committed_port_table_refuses_wrong_mode_or_geometry() {
    let traced = trace_program_under(&call_program(&[BIGINT_CALL]), bigint());
    let (preprocessing, proof) = prove_port_key(&traced, ProgramMode::Committed);
    let verifier = preprocessing.verifier();
    let checked = inspect_checked(&proof, verifier, &traced.statement).unwrap();
    let call = LoweringInstruction::Call {
        pc: traced.entry_pc,
        family: MemoryFamily::Bigint,
        flavour: 0,
    };
    let fixture = PortBytecode::preprocess_descriptors(
        &[call],
        checked.layout(),
        PortFixture::new(bigint()).unwrap(),
    )
    .unwrap();
    let id = RamPortPlan::family(PortCall::Bigint(BigintFlavour::from_index(0).unwrap()));
    let checked = checked.with_port_plan(&fixture, &[(id, 1)]).unwrap();
    assert!(
        matches!(checked.bytecode_view(), Err(ProofDecodeError::ProofShape)),
        "committed bytecode accepted the public fixture table"
    );

    let key = verifier.key().unwrap();
    let mut metadata = key.metadata().clone();
    metadata.extent = (1 << metadata.geometry.log_K_bytecode()) + 1;
    let row = rows::fixture(bigint(), 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let result = ProgramKey::<WhirBits>::check_descriptor_context(
        key.descriptor_digest(),
        &metadata,
        &admission,
    );
    assert!(
        matches!(result, Err(KeyError::Extent)),
        "committed bytecode extent must fit the key's row domain: {result:?}"
    );
}

// keep: (e) a changed advice selector fails the port equations and a changed call code fails memory.bytecode
#[test]
fn committed_port_table_refuses_wrong_call_row() {
    let traced = trace_program_under(&call_program(&[BIGINT_CALL]), bigint());
    let ((preprocessing, proof), items) =
        wire::capture(|| prove_port_key(&traced, ProgramMode::Committed));
    let key = preprocessing.verifier();
    verify(VerifyRequest::bytes(
        key,
        &traced.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();

    let lanes = LaneLayout::new(bigint());
    let selector = lanes.variant.start + bigint().selector(Variant::ADVICE).unwrap();
    for (lane, cell, batch) in [
        (selector, "advice selector", "reduce.cycles"),
        (lanes.imm_low.start, "call code", "memory.bytecode"),
    ] {
        let mut changed = proof.clone();
        let column = wire::ranges(&items, "memory.bytecode", "output")
            .nth(lane + 1)
            .unwrap();
        changed[column.start] ^= 1;
        let error = replay_bytes::<RegrindingTranscript, _>(VerifyRequest::bytes(
            key,
            &traced.statement,
            &changed,
            ByteAdmission::Execution,
            Single::default(),
        ));
        assert!(
            matches!(
                &error,
                Err(BinaryJoltVerifierError::Batch { batch: rejected, source }) if *rejected == batch
                    && matches!(source.as_ref(), BinaryJoltVerifierError::TerminalMismatch { batch: terminal } if *terminal == batch)
            ),
            "{batch} must reject the wrong {cell}: {:?}",
            error.as_ref().err()
        );
    }
}

// Mutate every main-opening leaf block individually, including the first static
// level whether the trace and static openings join or recurse separately.
fn change_leaves(
    proof: &[u8],
    items: &[Item],
    reads: &ProofReads,
    check: impl Fn(&[u8]) -> Result<(), BinaryJoltVerifierError>,
) {
    let start = reads.section_start(ReadSection::MainOpening).unwrap();
    let end = reads
        .section_start(ReadSection::AuxiliaryOpening)
        .or_else(|| reads.section_start(ReadSection::AdviceOpening))
        .unwrap_or(proof.len());
    let mut blocks = 0;
    for item in items
        .iter()
        .filter(|item| item.label == "whir.leaves" && (start..end).contains(&item.range.start))
    {
        let mut changed = proof.to_vec();
        changed[item.range.start] ^= 1;
        let error = check(&changed);
        assert!(
            matches!(error, Err(BinaryJoltVerifierError::Opening(_))),
            "leaf at {:?}: {error:?}",
            item.range.start
        );
        blocks += 1;
    }
    assert!(blocks >= 2, "expected both trace and static leaf blocks");
}

// keep: (e) the execution and required-advice routes authenticate the static opening
#[test]
fn committed_port_table_refuses_wrong_static_opening() {
    let traced = trace_program_under(&call_program(&[BIGINT_CALL]), bigint());
    let ((preprocessing, proof), items) =
        wire::capture(|| prove_port_key(&traced, ProgramMode::Committed));
    let key = preprocessing.verifier();
    let reads = wire::check(&proof, key, &traced.statement);
    change_leaves(&proof, &items, &reads, |bytes| {
        verify(VerifyRequest::bytes(
            key,
            &traced.statement,
            bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))
    });

    let mut words = call_program(&[KECCAK_CALL]);
    drop(words.splice(
        5..5,
        [
            mul(6, 16, 16),
            asm::addi(7, 0, 600),
            asm::addi(7, 7, -1),
            asm::bne(7, 0, -4),
        ],
    ));
    let ((preprocessing, statement, proof), items) =
        wire::capture(|| advised_port_proof(RV64IM_ZICCLSM_XKECCAK, &words, (1, 0)));
    let key = preprocessing.verifier();
    let check = |bytes: &[u8]| verify(VerifyRequest::required_bytes(key, &statement, bytes));
    let reads = ProofReads::capture(|| check(&proof).map(|n| assert_eq!(n, 8))).unwrap();
    change_leaves(&proof, &items, &reads, |bytes| check(bytes).map(drop));
}

// keep: (e) the native and membership gathers feed the mixed prefix's actual RAM output
#[test]
fn xbigint_mixed_prefix_hosted_end_to_end() {
    let mut words = call_program(&[BIGINT_CALL]);
    let div = (1 << 25) | (3 << 20) | (2 << 15) | (4 << 12) | (8 << 7) | 0x33;
    drop(words.splice(
        5..5,
        [
            asm::addi(2, 0, 12),
            asm::addi(3, 0, 3),
            div,
            asm::sd(10, 2, 0),
            asm::sd(11, 3, 0),
        ],
    ));
    let traced = trace_program_under(&words, bigint().with(Addon::M));
    assert!(traced
        .execution
        .facts
        .iter()
        .any(|fact| fact.rd_post_value == 4
            && traced.bytecode.rows()[fact.bytecode_index as usize].mode
                == Some(Mode::Mul(MOpcode::DIV))));
    let [call] = traced.execution.ports.as_slice() else {
        panic!("expected one Xbigint call")
    };
    let fact = &traced.execution.facts[call.cycle];
    assert_eq!(
        traced.bytecode.rows()[fact.bytecode_index as usize].variant,
        Some(Variant::ADVICE)
    );
    assert_eq!(call.ports[2].xor_deltas.as_ref().unwrap()[0], 36);

    let (p, witness) = traced_fixture::<WhirBits>(&traced, ProgramMode::Public);
    let observed = Rc::new(Cell::new(false));
    let confirmed = Rc::clone(&observed);
    let call = call.clone();
    let proof = observe_prefix_memory(
        || {
            prove(
                &p,
                &traced.statement,
                &witness,
                &BinaryJoltBackend::optimized(),
            )
        },
        move |memory, r_bit, deltas| {
            let mut old = F128::zero();
            let mut delta = F128::zero();
            let id = RamPortPlan::family(call.call);
            let mut touched = BTreeSet::new();
            for &((family, record, port, lane), weight) in &memory.words {
                assert_eq!((family, record), (id, 0));
                let words = &call.ports[port];
                let _ = touched.insert((port, lane));
                old += weight * lift(words.pre_words[lane], r_bit).unwrap();
                if let Some(words) = &words.xor_deltas {
                    delta += weight * lift(words[lane], r_bit).unwrap();
                }
            }
            assert_eq!(
                touched.len(),
                call.ports
                    .iter()
                    .map(|port| port.pre_words.len())
                    .sum::<usize>()
            );
            assert!(!old.is_zero() && !delta.is_zero());
            assert_eq!(memory.target, old);
            assert_eq!(deltas, [delta]);
            confirmed.set(true);
        },
    )
    .unwrap();
    assert!(observed.get());
    verify(VerifyRequest::bytes(
        p.verifier(),
        &traced.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
}

// keep: (e) two proved Keccak chunks carry a boundary without x33 and reject an added slot
#[test]
fn continuation_keys_carry_no_x33_nonce() {
    let mut words = call_program(&[KECCAK_CALL]);
    let halt = words.pop().unwrap();
    words.resize(37, asm::addi(0, 0, 0));
    words.extend([KECCAK_CALL, halt]);
    let traced = super::trace_program_with(&words, keccak(), true);
    let (p, _) = traced_fixture::<WhirBits>(&traced, ProgramMode::Public);
    let facts = &traced.execution.facts;
    let last = facts.last().unwrap().bytecode_index;
    let real = facts
        .iter()
        .rposition(|fact| fact.bytecode_index != last)
        .unwrap()
        + 2;
    let chunks = chunk_execution_with_ports(
        &p,
        &traced.statement,
        TraceExponent::literal::<5>(),
        &facts[..real],
        &traced.execution.ports,
        None,
        &Default::default(),
    )
    .unwrap();
    assert_eq!(chunks.chunks.len(), 2);
    for chunk in chunks.chunks {
        let proof = prove(
            &p,
            &chunk.statement,
            &chunk.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        assert_ne!(
            inspect_checked(&proof, p.verifier(), &chunk.statement)
                .unwrap()
                .families()
                .keccak_ports()
                .len(),
            0
        );
        let mut statement = chunk.statement;
        let _ = verify(VerifyRequest::chunk_bytes(
            p.verifier(),
            &statement,
            &proof,
            Chunk::default(),
        ))
        .unwrap();
        let registers = match statement.continuation.as_mut().unwrap() {
            Continuation::First { r_out, .. } => r_out,
            Continuation::Last { r_in, .. } => r_in,
            Continuation::Middle { .. } => panic!("two chunks have no middle boundary"),
        };
        assert_eq!(registers.len(), 32);
        registers.resize(34, 0);
        registers[33] = 1;
        assert!(matches!(
            verify(VerifyRequest::chunk_bytes(
                p.verifier(),
                &statement,
                &proof,
                Chunk::default()
            )),
            Err(BinaryJoltVerifierError::ContinuationShape)
        ));
    }
}

// keep: (e) a spurious port increment shifts the first gather output on a portless key
#[test]
fn port_values_on_a_key_without_ports_reject() {
    // A GF128 multiply: custom-0 opcode, funct7 0x60, x8 = x2 · x4.
    let gf_mul = 0xb | 8 << 7 | 2 << 15 | 4 << 20 | 0x60 << 25;
    let program = [
        asm::addi(2, 0, 5),
        asm::addi(4, 0, 3),
        mul(6, 2, 4),
        gf_mul,
        asm::jolt_success(),
    ];
    let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xgf128);
    let traced = trace_program_under(&program, configuration);
    let (preprocessing, witness) = traced_fixture::<WhirBits>(&traced, ProgramMode::Public);
    let backend = BinaryJoltBackend::optimized();
    let (mut proof, items) = wire::capture(|| {
        prove::<WhirBits>(&preprocessing, &traced.statement, &witness, &backend).unwrap()
    });
    let check = |bytes: &[u8]| {
        verify(VerifyRequest::bytes(
            preprocessing.verifier(),
            &traced.statement,
            bytes,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    check(&proof).unwrap();
    // The M and Xgf128 gather follows the 19 native router outputs.
    let at = wire::ranges(&items, "router.cycles", "output")
        .nth(19)
        .unwrap()
        .start;
    let length = proof.len();
    drop(proof.splice(at..at, F128::one().to_raw().to_le_bytes()));
    assert!(matches!(
        check(&proof),
        Err(BinaryJoltVerifierError::Wire {
            at: 0,
            error: ProofDecodeError::Length
        })
    ));
    // Keep the insertion but restore the admitted length to reach the router.
    proof.truncate(length);
    assert!(matches!(
        check(&proof),
        Err(BinaryJoltVerifierError::Batch {
            batch: "router.cycles",
            ..
        })
    ));
}

// keep: (a) no traced row of a port key uses a lane-row variant, PW or x33
#[test]
fn no_production_path_reaches_lane_rows() {
    let retired = [47, 48, 49];
    for (configuration, calls) in [
        (keccak(), vec![KECCAK_CALL]),
        (bigint(), vec![BIGINT_CALL]),
        (
            keccak().with(Addon::Xbigint),
            vec![KECCAK_CALL, BIGINT_CALL],
        ),
        (
            Configuration::ALL_ON.with(Addon::Xbigint),
            vec![KECCAK_CALL, BIGINT_CALL],
        ),
    ] {
        let traced = trace_program_under(&call_program(&calls), configuration);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let (preprocessing, _) = traced_fixture::<WhirBits>(&traced, mode);
            let key = preprocessing.verifier();
            let admitted = key.program().metadata().profile.configuration();
            assert_eq!(admitted, configuration);
            for index in retired {
                assert!(admitted.variants().all(|variant| variant.index() != index));
            }
        }
        let rows = traced.bytecode.decoded_rows();
        let advice = rows
            .iter()
            .filter(|row| row.call.is_some())
            .inspect(|row| assert_eq!(row.variant, Some(Variant::ADVICE)))
            .count();
        assert_eq!(advice, calls.len(), "{configuration}");
        for fact in &traced.execution.facts {
            let row = &traced.bytecode.rows()[fact.bytecode_index as usize];
            let Some(variant) = row.variant else {
                continue;
            };
            assert!(
                !retired.contains(&variant.index()),
                "{configuration} {row:?}"
            );
            assert!(![row.rs1, row.rs2, row.rd].contains(&33), "{row:?}");
            let access = variant.line_for(configuration).access;
            assert!(
                access.is_none_or(|access| access.kind.is_none_or(|kind| kind.index() != 14)),
                "{row:?}"
            );
        }
    }
}

// keep: (e) a call of a family the key does not declare is rejected at preprocessing
#[test]
fn disabled_family_call_rejects() {
    for (configuration, call) in [(bigint(), KECCAK_CALL), (keccak(), BIGINT_CALL)] {
        let elf = build_elf64(&call_program(&[call]), &[], StrtabOrder::GnuLd);
        let error =
            preprocess_with_configuration(&elf, memory_config(), DecodeMode::Strict, configuration)
                .unwrap_err();
        assert!(
            matches!(
                error,
                AdapterError::Program(ProgramError::IllegalSourceInstruction(Kind::Inline))
            ),
            "{configuration} passed decode with a disabled family call: {error:?}"
        );
    }
}

// keep: (a) every M-free Xkeccak configuration proves a port call under its registered row
#[test]
fn mfree_xkeccak_configurations_bind_registration() {
    let configurations: Vec<_> = Configuration::ALL
        .into_iter()
        .filter(|configuration| !configuration.m() && configuration.xkeccak())
        .collect();
    assert_eq!(configurations.len(), 8);
    for configuration in configurations {
        let traced = trace_program_under(&call_program(&[KECCAK_CALL]), configuration);
        assert!(
            matches!(
                traced.execution.ports.as_slice(),
                [PortCycle {
                    call: PortCall::Keccak(KeccakCall::KeccakF),
                    ..
                }]
            ),
            "{configuration} must execute exactly one Keccak port call"
        );
        let proof = prove_traced::<WhirBits>(&traced, ProgramMode::Committed);
        let (key, _) = traced_fixture::<WhirBits>(&traced, ProgramMode::Committed);
        let checked = inspect_checked(&proof, key.verifier(), &traced.statement).unwrap();
        assert_eq!(
            checked.families().registration_digest(),
            Some(rows::fixture(configuration, 2).unwrap().digest()),
            "{configuration}"
        );
        assert!(
            !checked.families().keccak_ports().is_empty(),
            "{configuration}"
        );
        assert!(!checked.port_families().is_empty(), "{configuration}");
    }
}
