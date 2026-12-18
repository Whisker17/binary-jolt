//! Chunked executions: cuts, seams, joins and emissions against independent guest replays.
use std::sync::{Arc, LazyLock};

use binary_jolt_arith::{Addon, Bytecode, Configuration, CycleFacts, Layout, TraceExponent};
use binary_jolt_isa::{DecodeMode, INSTRUCTION_BYTES};
use binary_jolt_pcs::snapshot::Snapshot;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{
        chunk_execution, ChunkBuilder, ChunkCaps, ChunkWitness, ChunkWitnesses, ChunkingError,
    },
    error::BinaryJoltProverError,
    optimized::source::SourcePreparation,
    plane::BinaryJoltWitness,
    prover::{prove, prove_admitted_in, wire_log, ProverPreprocessing},
    test_programs::{harness, interp, replay::State as ReplayState},
};
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_transcript::{schedule::Item, RegrindingTranscript};
use binary_jolt_verifier::{
    admission::{
        descriptor::envelope::REGISTERED_PREFIX_BYTES, Admission, ContinuationPolicy,
        DescriptorPolicy,
    },
    continuation::{Continuation, Role},
    error::BinaryJoltVerifierError,
    join::{compose, ChunkProof, ExecutionStatement, FlatDecoded, JoinError, NoObserver},
    preprocessing::VerifierPreprocessing,
    program::{MachineConfig, Program, ProgramMode},
    proof::{inspect, inspect_checked, Header, SnapshotValues},
    snapshot::{verify_certificate, SnapshotCertificate, SnapshotContext, SnapshotIdentity},
    statement::{CheckedInputs, Statement},
    transcript::{BinaryJoltTranscript, Identity},
    verifier::{replay_bytes, verify, ByteAdmission, Chunk, Single, VerifiedChunk, VerifyRequest},
    whir::{params::ParameterSet, WhirBits},
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use jolt_field::{One, F128};
use jolt_program::execution::TraceInputs;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::{
    asm,
    certify::certify,
    forged::{assert_honest_prefix_passes_batch, assert_semantic_batch_rejection, ForgedBackend},
    record_block::RecordBlock,
    segment_columns::{assert_chunks_match_serial, expand_chunks},
    segment_replay::{assert_elf_replays, trace_adapt},
};

#[path = "../../support/advice_absence.rs"]
pub(super) mod absence_policy;
mod admission;
mod caps;
mod emissions;
mod fill;
mod groups;
mod image;
mod inventory;
mod io_gap;
mod join;
mod keccak;
mod matrix;
mod ports;
mod roles;
mod roots;
mod run;
mod stream;

pub(super) use matrix::Fixture;
use run::*;

type Preprocessing = ProverPreprocessing<WhirBits>;

const LOG_10: TraceExponent = TraceExponent::literal::<10>();
const LOG_12: TraceExponent = TraceExponent::literal::<12>();
/// One RAM exponent per 1024-row chunk of [`execution`]; only the first two reach word 128.
const SHRINKING: &[u8] = &[9, 10, 7, 6];

static PARAMETERS: LazyLock<ParameterSet> = LazyLock::new(ParameterSet::default);

/// One backend for each test thread, because its kernels are not `Sync`.
fn backend() -> &'static BinaryJoltBackend {
    thread_local! {
        static BACKEND: &'static BinaryJoltBackend =
            Box::leak(Box::new(BinaryJoltBackend::optimized()));
    }
    BACKEND.with(|backend| *backend)
}

struct Execution {
    preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    facts: Vec<CycleFacts>,
    registers_at_cuts: Vec<[u64; 32]>,
    initial_ram: Vec<(u64, u64)>,
    layout: Layout,
    source: BinaryJoltProgram,
    memory: MemoryConfig,
}

impl Execution {
    /// The chunks of the fact cutter, which the source-tracing cutter reproduces.
    fn cut(&self, log_t: TraceExponent, ram_exponents: Option<&[u8]>) -> ChunkWitnesses {
        let (p, s) = (&self.preprocessing, &self.statement);
        let prepared = cut(p, s, log_t, &self.facts, ram_exponents).unwrap();
        let tracer = SourceTracerBackend::for_bytecode(p.bytecode(), DecodeMode::Strict);
        let expanded = expand_chunks(
            builder(p, s, log_t, ram_exponents).unwrap(),
            &tracer,
            &self.source,
            TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), self.memory),
            |scout| assert_eq!(scout.device(), &s.device),
        );
        assert_chunks_match_serial(&expanded, &prepared.chunks);
        prepared
    }
}

fn rv64i(mode: ProgramMode) -> Execution {
    execution(Configuration::RV64I, mode)
}

/// 4096 RV64I cycles that clear word 128 after the first quarter.
fn execution(configuration: Configuration, mode: ProgramMode) -> Execution {
    let words = [
        asm::auipc(2, 0),
        asm::addi(2, 2, -8),
        asm::addi(5, 2, 1000),
        asm::addi(1, 0, 1),
        asm::sd(5, 1, 0),
        asm::addi(3, 0, 700),
        asm::addi(4, 4, 1),
        asm::blt(4, 3, -4),
        asm::sd(5, 0, 0),
        asm::addi(3, 3, 700),
        asm::addi(4, 4, 1),
        asm::blt(4, 3, -4),
        asm::addi(3, 3, 300),
        asm::addi(4, 4, 1),
        asm::blt(4, 3, -4),
        asm::jolt_success(),
    ];
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 0,
        heap_size: 8192,
        program_size: Some((words.len() as u64 * INSTRUCTION_BYTES).next_multiple_of(8)),
    };
    let memory_layout = MemoryLayout::try_new(&memory).unwrap();
    let layout =
        Layout::new_with_configuration(5, 8, memory_layout.get_lowest_address(), configuration)
            .unwrap();
    let program: Vec<_> = words
        .iter()
        .enumerate()
        .map(|(index, &word)| (RAM_START_ADDRESS + 4 * index as u64, word))
        .collect();
    let bytecode = Arc::new(harness::bytecode(&program, &layout));
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    assert_elf_replays(&elf, &[], &memory, DecodeMode::Strict, &bytecode);
    let image: Vec<_> = words
        .chunks(2)
        .enumerate()
        .map(|(index, pair)| {
            (
                4 + index as u64,
                u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32),
            )
        })
        .collect();
    let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
        Arc::clone(&bytecode),
        image,
        MachineConfig {
            program: mode,
            ..MachineConfig::default()
        },
        (),
        &Admission::chunk_fixture::<WhirBits>(configuration, mode),
        RAM_START_ADDRESS,
    )
    .unwrap();
    let statement = Statement {
        device: JoltDevice {
            memory_layout,
            ..JoltDevice::default()
        },
        continuation: None,
    };
    let final_pc = program.last().unwrap().0;
    let checked = CheckedInputs::of_statement(
        preprocessing.verifier(),
        &statement,
        TraceExponent::literal::<12>(),
        8,
        final_pc,
    )
    .unwrap();
    let initial_ram = preprocessing.initial_ram(&checked);
    let mut initial = ReplayState::new(checked.entry_pc());
    for &(word, value) in &initial_ram {
        initial.set_ram_word(word, value);
    }
    let mut machine = harness::machine(&program, &layout, &initial);
    let stall = CycleFacts::stall(&bytecode, final_pc).unwrap();
    let mut facts = Vec::new();
    let mut registers_at_cuts = Vec::new();
    for cycle in 0..4096 {
        if machine.pc() == final_pc {
            facts.push(stall);
        } else {
            let record = machine.step().unwrap();
            facts.push(harness::facts(
                &record,
                bytecode.index_of_pc(record.pc).unwrap(),
            ));
        }
        if (cycle + 1) % 1024 == 0 {
            registers_at_cuts.push(*machine.registers());
            assert_eq!(machine.ram_word(128).unwrap(), u64::from(cycle < 1024));
        }
    }
    assert_eq!(machine.pc(), final_pc);
    assert_eq!(machine.registers()[4], 1700);
    Execution {
        preprocessing,
        statement,
        facts,
        registers_at_cuts,
        initial_ram,
        layout,
        source: BinaryJoltProgram::from_elf_bytes_with_profile(elf, configuration.source_profile()),
        memory,
    }
}

// keep: (e) a join binds every seam, role, snapshot and certificate of four chunks whose RAM domains differ
#[test]
fn four_chunks_join_with_shrinking_snapshots_and_different_ram_domains() {
    let e = rv64i(ProgramMode::Public);
    let p = &e.preprocessing;
    let prepared = e.cut(LOG_10, Some(SHRINKING));
    assert_eq!(prepared.chunks.len(), 4);
    let sizes: Vec<_> = prepared
        .snapshots
        .iter()
        .map(|s| s.identity().n())
        .collect();
    assert_eq!(sizes, [8, 5, 5]);
    for (chunk, registers) in prepared.chunks.iter().zip(&e.registers_at_cuts) {
        assert_eq!(chunk.witness.final_registers(), registers);
    }
    let first = prepared.chunks[0].witness.clone();
    let mut run = Run::prove(p, &e.statement, prepared);
    for (cut, &n) in sizes.iter().enumerate() {
        assert!(n < run.log_ram(cut) && n < run.log_ram(cut + 1));
    }
    groups::check(p.verifier(), &run.execution, &run.chunks, &run.certificates);
    run.reject_edits();

    assert_ne!(first.final_ram()[128], 0);
    let mut omitted = run.chunks[0].statement.clone();
    *snapshot_out(&mut omitted) = Snapshot::commit(&first.final_ram()[..32])
        .unwrap()
        .identity();
    assert_eq!(snapshot_out(&mut omitted).n(), 5);
    assert!(matches!(
        prove(p, &omitted, &first, backend()),
        Err(BinaryJoltProverError::SnapshotWitnessMismatch)
    ));
    // The exponent passes admission, so this rejection does not rely on the prover's size check.
    let proof = &run.chunks[0].proof;
    assert!(inspect_checked(proof, p.verifier(), &omitted).is_ok());
    assert!(matches!(
        verify_chunk(p, &omitted, proof),
        Err(BinaryJoltVerifierError::Batch {
            batch: "spartan.outer",
            ..
        })
    ));
    // Commit the truncated endpoint before proving, keeping the real access trace.
    let mut truncated = first.final_ram().to_vec();
    truncated[32..].fill(0);
    let mut forged = first.clone();
    forged.replace_final_ram_for_test(truncated);
    let forged = forge(p, &omitted, &forged, ForgedBackend::memory_value());
    assert!(inspect_checked(&forged, p.verifier(), &omitted).is_ok());
    let error = verify_chunk(p, &omitted, &forged).err().unwrap();
    assert_semantic_batch_rejection(&error, "memory.value", "omitted high ram");
}

// keep: (a) one chunk emits the unchunked proof bytes, and an undersized RAM request is a typed error
#[test]
fn one_chunk_uses_single_wire_and_rejects_undersized_ram() {
    let e = rv64i(ProgramMode::Public);
    let (p, s) = (&e.preprocessing, &e.statement);
    let prepared = e.cut(LOG_12, Some(&[8]));
    assert!(prepared.snapshots.is_empty());
    assert!(prepared.chunks[0].statement.continuation.is_none());
    let direct = BinaryJoltWitness::from_facts(
        e.layout.clone(),
        p.shared_bytecode().clone(),
        &e.facts,
        e.initial_ram.clone(),
    )
    .unwrap();
    let direct = prove(p, s, &direct, backend()).unwrap();
    verify_single(p, s, &direct).unwrap();
    let chunk = &prepared.chunks[0];
    let single = prove(p, &chunk.statement, &chunk.witness, backend()).unwrap();
    assert_eq!(direct, single);
    join_single(p, &chunk.statement, single).unwrap();
    assert!(matches!(
        cut(p, s, LOG_12, &e.facts, Some(&[5])),
        Err(ChunkingError::RamSize { .. })
    ));
}

// keep: (e) only the genesis chunk of a committed program opens the image
#[test]
fn committed_chunks_authenticate_only_the_genesis_image() {
    let e = rv64i(ProgramMode::Committed);
    let p = &e.preprocessing;
    let prepared = e.cut(LOG_10, Some(SHRINKING));
    for (chunk, registers) in prepared.chunks.iter().zip(&e.registers_at_cuts) {
        assert_eq!(chunk.witness.final_registers(), registers);
    }
    let run = Run::prove(p, &e.statement, prepared);
    let mut genesis_image = Vec::new();
    for (index, (chunk, log)) in run.chunks.iter().zip(&run.logs).enumerate() {
        let mut image = log.iter().filter(|item| item.label == "memory.image");
        let mut malformed = chunk.proof.clone();
        if index == 0 {
            let first = image.next().unwrap();
            let end = image.next_back().unwrap_or(first).range.end;
            genesis_image = malformed.drain(first.range.start..end).collect();
        } else {
            assert!(image.next().is_none());
            let at = site(log, "snapshot.in");
            drop(malformed.splice(at..at, genesis_image.iter().copied()));
        }
        assert!(verify_chunk(p, &chunk.statement, &malformed).is_err());
    }
    absence_policy::check(p.verifier(), &run.execution, &run.chunks, &run.certificates);
}

// keep: (a) a straddle-free Zicclsm key has no PAD, and its short final chunk proves and joins
#[test]
fn zicclsm_only_short_final_chunk_proves_without_pad() {
    let mut e = execution(
        Configuration::RV64I.with(Addon::Zicclsm),
        ProgramMode::Public,
    );
    assert!(!e.layout.configuration().ap());
    let stall = *e.facts.last().unwrap();
    let end = e.facts.iter().position(|fact| *fact == stall).unwrap() + 1;
    assert_ne!(end % 1024, 0);
    e.facts.truncate(end);
    let prepared = e.cut(LOG_10, None);
    assert_eq!(prepared.chunks.len(), end.div_ceil(1024));
    assert!(prepared.chunks.len() > 1, "{end}");
    let _ = Run::prove(&e.preprocessing, &e.statement, prepared);
}
