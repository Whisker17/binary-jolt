//! Continuation boundaries, carried state and authenticated PAD suffixes.
#![expect(
    clippy::indexing_slicing,
    reason = "tests mutate bounded fixture endpoints and rows"
)]
mod known_answer;

use super::integer::prove;
use super::*;
use crate::forged::{
    assert_honest_prefix_passes_batch, assert_semantic_batch_rejection, ForgedBackend,
};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::{BytecodeError, CycleFacts, FamilyKind, Layout, TraceExponent};
use binary_jolt_isa::Profile;
use binary_jolt_isa::Stride;
use binary_jolt_prover::{
    continuation::{
        capacity::CapacityProfile, chunk_execution, ChunkBuilder, ChunkCaps, ChunkWitnesses,
        DeclarationRule, RunProfile,
    },
    error::BinaryJoltProverError,
    optimized::source::SourcePreparation,
    plane::WitnessTraceRef,
    prover::prove_admitted_in,
};
use binary_jolt_verifier::join::{compose, FlatDecoded, NoObserver};
use binary_jolt_verifier::points::{eq_index, WordLift};
use binary_jolt_verifier::verifier::{verify, Chunk, VerifyRequest};
use binary_jolt_verifier::{
    continuation::Continuation,
    error::{BinaryJoltVerifierError, KeyError, ProgramError},
    join::{ChunkProof, ExecutionStatement},
    key::ProgramKey,
    program::PublicProgram,
    transcript::Identity,
};
use jolt_field::F128;
use jolt_transcript::Encoding;
use std::collections::BTreeMap;

#[test]
fn absent_m_families_round_trip_with_program_context() {
    use binary_jolt_verifier::continuation::Role;

    for configuration in [
        Configuration::RV64I.with(Addon::M),
        zicclsm().with(Addon::M),
    ] {
        let (words, _) = super::endpoint::ending_in(asm::addi(0, 0, 0), 64);
        let traced = trace_program_with(&words, configuration, configuration.ap());
        let (p, witness) = traced_fixture::<WhirBits>(&traced, ProgramMode::Committed);
        let statement = traced.statement.clone();
        let prepared = chunk_execution(
            &p,
            &statement,
            TraceExponent::literal::<5>(),
            &traced.execution.facts,
            None,
            &Default::default(),
        )
        .unwrap();
        let mut cases = vec![(traced.statement.clone(), witness)];
        cases.extend(
            prepared
                .chunks
                .into_iter()
                .map(|chunk| (chunk.statement, chunk.witness)),
        );
        let mut roles = Vec::new();
        for (statement, witness) in cases {
            let role = statement
                .continuation
                .as_ref()
                .map_or(Role::Single, Continuation::role);
            roles.push(role);
            let proof = prove(&p, &statement, &witness, &BinaryJoltBackend::optimized()).unwrap();
            let expected: &[u8] = if configuration.zicclsm() {
                &[0, 0, 0]
            } else {
                &[0]
            };
            assert_eq!(
                inspect(&proof, p.verifier(), &statement)
                    .unwrap()
                    .exponents(),
                expected
            );
            if statement.continuation.is_some() {
                let checked = inspect_checked(&proof, p.verifier(), &statement).unwrap();
                assert_eq!(witness.layout(), checked.layout());
            }
            let _ = verify(VerifyRequest::chunk_bytes(
                p.verifier(),
                &statement,
                &proof,
                Chunk::default(),
            ))
            .unwrap();
            let decoded = integer::roundtrip(&p, &statement, &proof);
            let _ = verify(VerifyRequest::chunk_bytes(
                p.verifier(),
                &statement,
                &decoded,
                Chunk::default(),
            ))
            .unwrap();
        }
        for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
            assert!(roles.contains(&role), "missing {role:?}");
        }
    }
}

fn collect_pad_chunks(
    p: &ProverPreprocessing<WhirBits>,
    statement: &Statement,
    trace: TraceExponent,
    facts: &[CycleFacts],
) -> ChunkWitnesses {
    let parameters = p.registered_parameters().unwrap();
    // Cut inside the run of FMUL128 calls even when every record fits on one sheet.
    let limits = CapacityProfile::from_capacities([(RecordType::GfMultiply(0), 16)]).unwrap();
    let row = p.verifier().registration().unwrap().unwrap();
    let profile = RunProfile::resolve(row, trace.get(), Some(limits)).unwrap();
    ChunkBuilder::new(p, statement, trace, None, &parameters)
        .unwrap()
        .with_caps(ChunkCaps {
            family_rows: Some(trace.cycles() as u64),
            ..ChunkCaps::default()
        })
        .unwrap()
        .with_run_profile(profile, DeclarationRule::Trial)
        .unwrap()
        .with_validated_trace(facts)
        .unwrap()
        .collect_chunks(facts)
        .unwrap()
}

// keep: (e) v2 continuation proofs authenticate PAD and reject forged boundaries
#[test]
fn field_pair_cuts_use_pad_with_zicclsm_v2_in_both_modes() {
    let configuration = zicclsm().with(Addon::Xgf128);
    for (log_T, start, partial_index) in [(6, 8, 0), (5, 32, 1)] {
        let traced = super::continuation_gf::field_program(configuration, start);
        assert_eq!(traced.execution.straddles, []);
        assert_eq!(traced.execution.unaligned_accesses, 2);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            run_pad_chunks(&traced, mode, log_T, partial_index);
        }
    }
}

fn run_pad_chunks(traced: &Traced, mode: ProgramMode, log_T: u8, partial_index: usize) {
    let (p, _) = traced_fixture::<WhirBits>(traced, mode);
    let statement = traced.statement.clone();
    let trace = TraceExponent::try_from(u64::from(log_T)).unwrap();
    let cycles = trace.cycles();
    let last = traced
        .execution
        .facts
        .iter()
        .position(|fact| fact.next_pc == traced.execution.final_pc())
        .unwrap();
    let facts = &traced.execution.facts[..=last];
    let prepared = collect_pad_chunks(&p, &statement, trace, facts);
    let n = prepared.chunks.len();
    assert!(n > partial_index + 1);
    let partial_rows = prepared.chunks[partial_index]
        .statement
        .continuation
        .as_ref()
        .and_then(Continuation::t_c)
        .unwrap() as usize;
    assert!(partial_rows < cycles);
    let pad_pc = traced.bytecode.pad_pc().unwrap();
    let pad_index = traced.bytecode.pad_index().unwrap();
    let key_digest = p.verifier().snapshot_key_digest();
    if let Some(key) = p.key() {
        let bytes = key.to_bytes();
        let decoded = ProgramKey::<WhirBits>::from_bytes_descriptor(
            &(),
            key.descriptor_digest(),
            &bytes,
            p.verifier().admission(),
        )
        .unwrap();
        assert_eq!(decoded.to_bytes(), bytes);
        assert_eq!(decoded.digest(), key.digest());
        let mut bad = bytes.clone();
        let last = bad.len() - 8;
        let text_row = decoded.metadata().extent - 1;
        bad[last..].copy_from_slice(&text_row.to_le_bytes());
        assert!(matches!(
            ProgramKey::<WhirBits>::from_bytes_descriptor(
                &(),
                key.descriptor_digest(),
                &bad,
                p.verifier().admission()
            ),
            Err(KeyError::PadPredecessor)
        ));
    }
    let mut registers = [0_u64; 32];
    let mut ram: BTreeMap<_, _> = prepared.chunks[0]
        .witness
        .initial_ram()
        .iter()
        .copied()
        .collect();
    let mut consumed = 0;
    let mut chunks = Vec::new();
    let mut receipts = Vec::new();
    let mut pairs = traced.execution.gf_pairs.iter();
    for (i, chunk) in prepared.chunks.into_iter().enumerate() {
        let block = chunk.statement.continuation.as_ref().unwrap();
        let real = block
            .t_c()
            .map_or(facts.len() - consumed, |t| t as usize)
            .min(cycles);
        let source = &facts[consumed..consumed + real];
        let view = match chunk.witness.trace() {
            WitnessTraceRef::Narrow(trace) => trace.plane_view(),
            WitnessTraceRef::Wide(trace) => trace.plane_view(),
        };
        for (offset, fact) in source.iter().enumerate() {
            let row = traced.bytecode.rows()[fact.bytecode_index as usize];
            if row.variant.unwrap().is_store() {
                if fact.ram_post_value == 0 {
                    let _ = ram.remove(&fact.ram_word_index);
                } else {
                    let _ = ram.insert(fact.ram_word_index, fact.ram_post_value);
                }
            } else {
                let rd = usize::from(row.rd);
                registers[rd] = fact.rd_post_value;
                if row.pair {
                    let pair = pairs.next().unwrap();
                    assert_eq!(pair.cycle as usize, consumed + offset);
                    assert_eq!(registers[rd ^ 1], pair.rd_hi_pre);
                    registers[rd ^ 1] ^= pair.high_increment();
                }
            }
            for port in view.ram_port_events().at(offset) {
                if let Some(delta) = port.access.delta() {
                    let index = port.address as u64;
                    let value = ram.entry(index).or_default();
                    *value ^= delta;
                    if *value == 0 {
                        let _ = ram.remove(&index);
                    }
                }
            }
        }
        assert_eq!(chunk.witness.final_registers(), registers);
        let actual_ram: BTreeMap<_, _> = chunk
            .witness
            .final_ram()
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(j, v)| (v != 0).then_some((j as u64, v)))
            .collect();
        assert_eq!(actual_ram, ram);
        if i == partial_index {
            assert_eq!(block.t_c(), Some(partial_rows as u64));
            assert_eq!(chunk.witness.final_pc(), pad_pc);
            assert_eq!(block.pc_out(), Some(source.last().unwrap().next_pc));
            assert_eq!(
                chunk.witness.cycle_words(partial_rows - 1).unwrap().next_pc,
                block.pc_out().unwrap()
            );
            for row in partial_rows..cycles {
                assert_eq!(chunk.witness.cycle_words(row).unwrap().next_pc, pad_pc);
            }
        }
        let ((proof, recorded), items) = wire::capture(|| {
            prove_with_transcript::<_, RecordedTranscript>(
                &p,
                &chunk.statement,
                &chunk.witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap()
        });
        let header = inspect(&proof, p.verifier(), &chunk.statement).unwrap();
        if i == partial_index + 1 {
            let checked = inspect_checked(&proof, p.verifier(), &chunk.statement).unwrap();
            let mut router = binary_jolt_verifier::verifier::read_router::<_, RecordedTranscript>(
                &checked,
                &header,
                None,
                &[],
            )
            .unwrap();
            let cycles = router.read_cycles(&checked).unwrap();
            let values = &cycles.values;
            assert_eq!(values.inc, None);
            let [gf] = router.products.as_slice() else {
                panic!("expected only the GF product")
            };
            assert_eq!(gf.family(), FamilyKind::GfMultiply);
            let high = cycles.output.reflected.unwrap();
            let r_bit = &router.slots.x[..6];
            let r_3 = cycles.output.r_3();
            let lift = WordLift::new(r_bit).unwrap();
            let mut weights = vec![F128::default(); gf.gathers().len()];
            let mut count = F128::default();
            let mut inc = F128::default();
            let mut rank = 0usize;
            for (cycle, row) in chunk.witness.bits().iter().enumerate() {
                let eq = eq_index(r_3, cycle).unwrap();
                inc += eq * lift.evaluate(chunk.witness.layout().inc(row));
                if source
                    .get(cycle)
                    .is_some_and(|fact| traced.bytecode.rows()[fact.bytecode_index as usize].pair)
                {
                    let point = (0..gf.rounds())
                        .map(|bit| F128::from_raw(((rank >> bit) & 1) as u128))
                        .collect::<Vec<_>>();
                    for (weight, gather) in weights.iter_mut().zip(gf.gathers()) {
                        *weight += eq * gather.omega.evaluate(&point, r_bit).unwrap();
                    }
                    count += eq;
                    rank += 1;
                }
            }
            assert_eq!(rank, gf.live());
            assert_eq!(values.advice, Some(count));
            let expected = [values.exit.unwrap()]
                .into_iter()
                .chain(weights)
                .chain([inc])
                .chain(high)
                .collect::<Vec<_>>();
            let outputs = wire::outputs(&proof, &items, "router.cycles");
            assert!(outputs.ends_with(&expected));
            let coverage = wire::ranges(&items, "binary.coverage", "fields")
                .next()
                .unwrap();
            assert_eq!(wire::values(&proof, coverage), [count]);
            let expected = expected
                .into_iter()
                .chain([count])
                .map(|value| Event::Absorb(value.encode().as_ref().to_vec()))
                .collect::<Vec<_>>();
            let events = recorded.events();
            let actual = events
                .windows(expected.len())
                .find(|events| events.starts_with(&expected[..4]))
                .unwrap();
            assert_eq!(actual, expected, "GF router output absorbs");
        }
        let decoded = integer::roundtrip(&p, &chunk.statement, &proof);
        assert_eq!(decoded, proof);
        receipts.push(
            verify(VerifyRequest::chunk_bytes(
                p.verifier(),
                &chunk.statement,
                &decoded,
                Chunk::default(),
            ))
            .unwrap(),
        );
        if i == partial_index {
            let mut pad_endpoint = chunk.statement.clone();
            match pad_endpoint.continuation.as_mut().unwrap() {
                Continuation::First { pc_out, .. } | Continuation::Middle { pc_out, .. } => {
                    *pc_out = pad_pc;
                }
                Continuation::Last { .. } => unreachable!(),
            }
            assert!(matches!(
                inspect_checked(&proof, p.verifier(), &pad_endpoint),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
            ));
            let mut natural = chunk.statement.clone();
            let end = source.last().unwrap().next_pc | 1;
            assert!(!Stride::FULL.is_text_pc(end));
            match natural.continuation.as_mut().unwrap() {
                Continuation::First { t_c, pc_out, .. }
                | Continuation::Middle { t_c, pc_out, .. } => {
                    *t_c = cycles as u64;
                    *pc_out = end;
                }
                Continuation::Last { .. } => unreachable!(),
            }
            assert!(matches!(
                CheckedInputs::of_statement(
                    p.verifier(),
                    &natural,
                    header.log_T(),
                    header.log_K_ram(),
                    end
                ),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 })
            ));
            let mut shifted = chunk.statement.clone();
            match shifted.continuation.as_mut().unwrap() {
                Continuation::First { t_c, .. } | Continuation::Middle { t_c, .. } => {
                    *t_c -= 1;
                }
                Continuation::Last { .. } => unreachable!(),
            }
            assert!(verify(VerifyRequest::chunk_bytes(
                p.verifier(),
                &shifted,
                &proof,
                Chunk::default()
            ))
            .is_err());
            if partial_index == 0 {
                let mut wrong_pc = chunk.statement.clone();
                if let Continuation::First { pc_in, pc_out, .. } =
                    wrong_pc.continuation.as_mut().unwrap()
                {
                    assert_ne!(*pc_out, *pc_in);
                    *pc_out = *pc_in;
                    assert!(traced.bytecode.index_of_pc(*pc_out).is_some());
                }
                let forge_bytecode = |stmt| {
                    let forged = ForgedBackend::memory_bytecode();
                    let params = p.registered_parameters().unwrap();
                    let _ = prove_admitted_in(
                        &p,
                        stmt,
                        &chunk.witness,
                        None,
                        &BinaryJoltBackend::optimized(),
                        &forged,
                        &params,
                        SourcePreparation::Cpu,
                        |_| {},
                    )
                    .unwrap_err();
                    forged.take_proof()
                };
                let honest_prefix = forge_bytecode(&chunk.statement);
                let honest_error = verify(VerifyRequest::chunk_bytes(
                    p.verifier(),
                    &chunk.statement,
                    &honest_prefix,
                    Chunk::default(),
                ))
                .err()
                .unwrap();
                assert_honest_prefix_passes_batch(
                    &honest_error,
                    "memory.bytecode",
                    "honest first chunk prefix",
                );
                let bad = forge_bytecode(&wrong_pc);
                let _ = inspect_checked(&bad, p.verifier(), &wrong_pc).unwrap();
                let error = verify(VerifyRequest::chunk_bytes(
                    p.verifier(),
                    &wrong_pc,
                    &bad,
                    Chunk::default(),
                ))
                .err()
                .unwrap();
                assert_semantic_batch_rejection(&error, "memory.bytecode", "wrong outgoing pc");

                let mut bad_rows = source.to_vec();
                bad_rows.resize(
                    cycles,
                    CycleFacts {
                        bytecode_index: pad_index as u32,
                        next_pc: pad_pc,
                        ..CycleFacts::default()
                    },
                );
                bad_rows[partial_rows] = CycleFacts {
                    next_pc: pad_pc,
                    ..*traced.execution.facts.last().unwrap()
                };
                assert_ne!(bad_rows[partial_rows].bytecode_index as usize, pad_index);
                let witness = BinaryJoltWitness::from_facts_with_registers(
                    chunk.witness.layout().clone(),
                    p.shared_bytecode().clone(),
                    &bad_rows,
                    chunk.witness.initial_ram().to_vec(),
                    chunk.witness.initial_registers().to_vec(),
                )
                .unwrap();
                let rejected = prove(
                    &p,
                    &chunk.statement,
                    &witness,
                    &BinaryJoltBackend::optimized(),
                )
                .err()
                .unwrap();
                assert!(
                    matches!(
                        rejected,
                        BinaryJoltProverError::Batch {
                            batch: "spartan.outer",
                            ..
                        }
                    ),
                    "{rejected:?}"
                );
            }
        }
        consumed += real;
        chunks.push(ChunkProof {
            statement: chunk.statement,
            proof: decoded,
        });
    }
    assert_eq!(consumed, facts.len());
    assert!(pairs.next().is_none());
    let identity =
        Identity::from_preprocessing(p.verifier(), p.registered_parameters().unwrap().id());
    let certificates = super::certify::certify(prepared.snapshots, &receipts, identity, key_digest);
    compose(
        FlatDecoded::new(
            p.verifier(),
            &ExecutionStatement {
                statement,
                n_max: n as u32,
            },
            &chunks,
            &certificates,
        ),
        NoObserver,
    )
    .unwrap();
}

#[test]
fn trusted_key_derivation_rejects_a_straddle_predecessor_of_pad() {
    let (words, origin) = super::endpoint::ending_in(asm::sd(5, 9, 3), 0);
    let configuration = zicclsm().with(Addon::Xgf128);
    let traced = trace_program_with(&words, configuration, true);
    let mut bytecode = traced.bytecode.clone();
    let mut row = bytecode.rows()[origin];
    row.fall_through_pc = bytecode.pad_pc().unwrap();
    bytecode.replace_row_for_test(origin, row);
    assert!(matches!(
        PublicProgram::new(&bytecode, traced.image.clone(), RAM_START_ADDRESS),
        Err(ProgramError::Key(KeyError::PadPredecessor))
    ));
    assert!(ProverPreprocessing::<WhirBits>::new(
        bytecode,
        traced.image,
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        RAM_START_ADDRESS
    )
    .is_err());
}

#[test]
fn keys_accept_addi_with_aligned_pc_in_unread_pc_plus_imm() {
    let configuration = zicclsm().with(Addon::Xgf128);
    let layout = Layout::new_with_configuration(11, 8, 0, configuration).unwrap();
    let decoded = [asm::addi(1, 0, 9), asm::jal(0, 0)]
        .into_iter()
        .enumerate()
        .map(|(i, word)| {
            binary_jolt_isa::decode_instruction(
                word,
                RAM_START_ADDRESS + 4 * i as u64,
                false,
                &Profile::RV64I,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let original = Bytecode::preprocess(&decoded, &layout).unwrap();
    let bytecode = original.clone().with_continuations().unwrap();
    assert_eq!(
        original.rows()[0].pc.wrapping_add(9),
        bytecode.pad_pc().unwrap()
    );
    assert_eq!(bytecode.rows()[0].pc_plus_imm, bytecode.rows()[0].pc);
    let public = PublicProgram::new(&bytecode, vec![], RAM_START_ADDRESS).unwrap();
    let old = PublicProgram::new(&original, vec![], RAM_START_ADDRESS).unwrap();
    assert_eq!(public.program_digest(), old.program_digest());
    assert_ne!(public.digest(), old.digest());
    let p = ProverPreprocessing::<WhirBits>::new(
        bytecode,
        vec![],
        MachineConfig {
            program: ProgramMode::Committed,
            ..MachineConfig::default()
        },
        (),
        RAM_START_ADDRESS,
    )
    .unwrap();
    assert_eq!(p.key().unwrap().metadata().pad_index, Some(2));
}

// keep: (c) public and committed preprocessing enforce K-PAD throughout the C0 and scoped fixture profiles
#[test]
fn pad_key_admission_covers_both_program_modes() {
    use binary_jolt_prover::key::ProgramKeyError;

    let decoded = [asm::addi(1, 0, 17); 4]
        .into_iter()
        .enumerate()
        .map(|(index, word)| {
            binary_jolt_isa::decode_instruction(
                word,
                RAM_START_ADDRESS + 4 * index as u64,
                false,
                &Profile::RV64I,
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let mut base_count = 0;
    for configuration in (0..=u16::MAX).map_while(Configuration::from_mask) {
        if configuration.zbc() && !configuration.m() {
            assert!(matches!(
                Continuation::check_admission(configuration, true, 6, 5),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
            continue;
        }
        if configuration.xbigint() && rows::fixture(configuration, 1).is_err() {
            continue;
        }
        base_count += usize::from(!configuration.xbigint() && !configuration.zbc());
        let layout = Layout::new_with_configuration(2, 8, 0, configuration).unwrap();
        let original = Bytecode::preprocess(&decoded, &layout).unwrap();
        let bytecode = if configuration.ap() {
            let padded = original.with_continuations().unwrap();
            assert_eq!(padded.log_K(), 3);
            assert_eq!(padded.pad_index(), Some(4));
            assert_eq!(padded.rows()[0].pc + 17, padded.pad_pc().unwrap());
            assert_eq!(padded.rows()[0].pc_plus_imm, padded.rows()[0].pc);
            padded
        } else {
            assert!(matches!(
                original.clone().with_continuations(),
                Err(BytecodeError::ContinuationOption)
            ));
            original
        };
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let admission = Admission::chunk_fixture::<WhirBits>(configuration, mode);
            let preprocess = |code| {
                ProverPreprocessing::<WhirBits>::admitted(
                    code,
                    Vec::new(),
                    MachineConfig {
                        program: mode,
                        ..MachineConfig::default()
                    },
                    (),
                    &admission,
                    RAM_START_ADDRESS,
                )
            };
            let checked = preprocess(bytecode.clone())
                .unwrap_or_else(|error| panic!("{configuration}, {mode:?}: {error:?}"));
            assert_eq!(checked.program().mode(), mode);
            assert_eq!(
                checked.program().metadata().pad_index,
                bytecode.pad_index().map(|index| index as u64)
            );
            if let Some(pad_pc) = bytecode.pad_pc() {
                let mut forged = bytecode.clone();
                let mut row = forged.rows()[0];
                row.fall_through_pc = pad_pc;
                forged.replace_row_for_test(0, row);
                assert!(
                    matches!(
                        preprocess(forged),
                        Err(ProgramKeyError::Program(ProgramError::Key(
                            KeyError::PadPredecessor
                        )))
                    ),
                    "{configuration}, {mode:?}"
                );
            }
        }
    }
    assert_eq!(base_count, 16);
}
