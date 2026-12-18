#![expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "fixture failures and unexpected publication fail the test"
)]

use binary_jolt_arith_test_support::{asm, harness, replay::State};
use binary_jolt_verifier::join::{compose, FlatDecoded, NoObserver};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use binary_jolt_arith::{Addon, Configuration, CycleFacts, KeccakCall, Layout, TraceExponent};
use binary_jolt_isa::{BigintFlavour, DecodeMode, SourceTraceError};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{AssembledChunk, ChunkBuilder, ChunkingError},
    prover::{CpuBackend, ProverPreprocessing},
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{segment::SegmentError, BinaryJoltProgram};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ALL_XBIGINT, RV64IM_ZICCLSM_XKECCAK},
        Admission,
    },
    continuation::Role,
    join::ExecutionStatement,
    key::ProgramKey,
    preprocessing::VerifierPreprocessing,
    program::{MachineConfig, ProgramMode},
    proof::{advised_single_header, inspect, Header},
    statement::{CheckedInputs, Statement},
    verifier::{verify, Chunk, VerifyRequest},
    whir::WhirBits,
    HashSuite,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{JoltDevice, MemoryConfig, MemoryLayout},
};
use object::{
    write::{Object, Symbol, SymbolSection},
    Architecture, BinaryFormat, Endianness, SymbolFlags, SymbolKind, SymbolScope,
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{
    markers::{
        join_forecast_ms, ChunkIntervals, RunnerMarkerLedger, RunnerMarkerSession, SEAL_FORECAST_MS,
    },
    prove_block_chunks, AdmittedBlockProgram, BlockGuestLayoutError, BlockProgram, BlockSource,
    ChunkPublication, Fixed, ProgramRequest, RamPlan, StreamEvent, StreamPurpose, TestFault,
    CHUNK_CAP,
};
#[cfg(feature = "test-utils")]
use super::{
    ScoutRetention, ScoutRetentionOutcome, ScoutedBlock, DEFAULT_SCOUT_RETENTION_MAX_BYTES,
};
#[cfg(all(feature = "test-utils", feature = "cuda"))]
use super::{WarmBlockInput, WarmProgramRunner};
#[cfg(feature = "test-utils")]
use crate::PipelineResult;
use crate::{prove_program, tree::PlanError, NodeGuest};
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::join::group::AdmittedChunk;

const LOG_T: u8 = 6;

// keep: (a) heterogeneous cuts publish the verified stream's canonical proofs and certificate
#[cfg(feature = "test-utils")]
#[test]
fn rv64im_block_scout_and_prover_agree_on_heterogeneous_cuts() -> PipelineResult<()> {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let request = || {
        let mut guest = BlockGuest::new();
        guest.pad_to(1 << LOG_T);
        guest.words.extend([asm::addi(4, 0, 3), 0x0242_0333]); // mul x6, x4, x4
        guest.observe_register(6, 9);
        ProgramRequest {
            ram: RamPlan::PerChunk(&[12, 13]),
            ..guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"block")
        }
    };
    let mut geometry = Vec::new();
    let (execution, _, admitted_program) =
        request().scout_chunks_with_program(&admission, |prep, statement, cut| {
            let counts = cut.m_record_counts()?;
            assert_eq!(counts.iter().sum::<usize>(), cut.index());
            let families =
                cut.family_descriptor(prep, statement, TraceExponent::literal::<LOG_T>())?;
            geometry.push((
                cut.geometry().role,
                cut.geometry().log_K_ram,
                counts.map(|count| count as u64),
                families.records()?.into_owned(),
                families.has_integer_records(),
                cut.snapshot_out_log_words()?,
            ));
            Ok(())
        })?;
    assert_eq!(execution.device.outputs, 9_u64.to_le_bytes());
    let verifier = admitted_program.preprocessing().verifier();
    let scout_key = verifier.key().ok_or("missing committed key")?.to_bytes();
    let mut baseline = Vec::new();
    let mut cuts = Vec::new();
    request().run_with_backend(
        &admission,
        &CpuBackend,
        StreamPurpose::Flat(None),
        |event| {
            let StreamEvent::Chunk(publication) = event else {
                return Ok(());
            };
            assert_eq!(publication.key, scout_key.as_slice());
            let index = publication.timing.index;
            let chunk = publication.chunks.last().ok_or("empty chunk publication")?;
            let proof_bytes = publication.proof(index)?;
            let statement = publication.statement(index)?;
            let certificate = publication.certificate(index)?;
            let admitted =
                AdmittedChunk::pinned(proof_bytes, verifier, statement, publication.advice, None)?;
            let proof = admitted.header();
            let continuation = statement
                .continuation
                .as_ref()
                .ok_or("missing continuation")?;
            let integer = proof.counts().ok_or("missing M coverage")?;
            let snapshot = chunk
                .receipt()?
                .request_out()
                .map(|request| request.snapshot.n());
            let proved = (
                continuation.role(),
                proof.log_K_ram(),
                integer.integer_counts,
                proof.records().clone(),
                admitted.checked().prepared_integer()?.plan().is_some(),
                snapshot,
            );
            assert_eq!(index, baseline.len());
            assert_eq!(geometry.get(index), Some(&proved));
            assert_eq!(certificate.is_some(), index != 0);
            cuts.push(chunk.cut);
            baseline.push((proof_bytes.to_vec(), certificate.map(ToOwned::to_owned)));
            Ok(())
        },
    )?;
    assert_eq!(baseline.len(), geometry.len());
    assert!(matches!(
        geometry.as_slice(),
        [
            (Role::First, 12, _, _, false, Some(_)),
            (Role::Last, 13, _, _, true, None)
        ]
    ));
    let mut reused = Vec::new();
    let mut markers = Vec::new();
    request().prove_with_backend_markers_admitted(
        admitted_program,
        &admission,
        &CpuBackend,
        "scout-reuse",
        "heterogeneous_cuts",
        "cpu_stream",
        |timing, wire| {
            assert_eq!(timing.index, reused.len());
            reused.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
            Ok(())
        },
        |row| {
            markers.push(row);
            Ok(())
        },
    )?;
    assert_eq!(reused.len(), baseline.len());
    assert_eq!(reused, baseline);
    let summary = markers.last().ok_or("missing reuse summary")?;
    assert_eq!(summary["kind"], "exclusive_summary");
    assert_eq!(summary["chunks"], 2);
    assert_eq!(summary["seams"], 1);
    assert_eq!(summary["released"], true);
    assert_eq!(summary["verified"], true);
    let mut expected = baseline.iter();
    let replay = ProgramRequest {
        replay_cuts: Some((&execution.device.memory_layout, &cuts)),
        ..request()
    };
    replay.prove_with_backend_wire(&admission, &CpuBackend, |_, wire| {
        let (proof, certificate) = expected.next().ok_or("unexpected chunk")?;
        assert_eq!(wire.proof, proof.as_slice());
        assert_eq!(wire.certificate, certificate.as_deref());
        Ok(())
    })?;
    assert!(expected.next().is_none());
    replay::check_replay(
        request,
        &admission,
        &execution.device.memory_layout,
        &mut cuts,
    )
}

// keep: (d) retained cuts preserve advice-dependent RAM across a seam and both wires
#[cfg(feature = "test-utils")]
#[test]
fn retained_cuts_match_live_stream_and_check_halt() -> PipelineResult<()> {
    let configuration = RV64IM_ZICCLSM_XKECCAK;
    let row = rows::continuation_advice_benchmark(configuration)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let mut guest = BlockGuest::new();
    let advice = 9_u64.to_le_bytes();
    let layout = MemoryLayout::try_new(&guest.memory)?;
    guest.address(10, layout.untrusted_advice_start);
    guest.address(11, DATA);
    guest.words.push(asm::ld(6, 10, 0));
    guest.pad_to((1 << LOG_T) - 1);
    guest.words.push(asm::sd(11, 6, 0));
    guest.observe_word(11, 0, 9);
    guest.words.extend([asm::addi(6, 7, 1), asm::sd(11, 6, 0)]);
    guest.observe_word(11, 0, 10);
    let request = ProgramRequest {
        ram: RamPlan::PerChunk(&[12, 13]),
        ..guest.request(configuration, LOG_T, &advice)
    };
    let other = rows::continuation_advice_benchmark(MIXED)?;
    let changed = Admission::admit(DescriptorPolicy::experimental(), &other.encode())?;
    for (policy, expected_retained) in [
        (ScoutRetention::Disabled, false),
        (ScoutRetention::default(), true),
    ] {
        let mut wrong = request.clone();
        wrong.expected_output.clear();
        let Err(error) = wrong.scout_for_proof(&admission, policy, |_, _, _| Ok(())) else {
            return Err("accepted unexpected output".into());
        };
        assert_eq!(error.to_string(), "trace public I/O differs from statement");

        let (_, block) = request
            .clone()
            .scout_for_proof(&admission, policy, |_, _, _| Ok(()))?;
        assert_eq!(block.prepared.plans.is_some(), expected_retained);
        assert_eq!(block.retention().is_retained(), expected_retained);
        let error = block
            .prove_with_backend_markers(
                &changed,
                &CpuBackend,
                "mismatch",
                "block",
                "cpu_stream",
                |_, _| panic!("published under changed admission"),
                |_| panic!("emitted a marker under changed admission"),
            )
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "admitted block program does not match request"
        );
    }

    let mut baseline = Vec::new();
    request
        .clone()
        .prove_with_backend_wire(&admission, &CpuBackend, |_, wire| {
            baseline.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
            Ok(())
        })?;
    assert_eq!(baseline.len(), 2);
    let (_, block) =
        request.scout_for_proof(&admission, ScoutRetention::default(), |_, _, _| Ok(()))?;
    let mut expected = baseline.iter();
    block.prove_with_backend_markers(
        &admission,
        &CpuBackend,
        "retained",
        "block",
        "cpu_stream",
        |_, wire| {
            let (proof, certificate) = expected.next().ok_or("unexpected chunk")?;
            assert_eq!(wire.proof, proof.as_slice());
            assert_eq!(wire.certificate, certificate.as_deref());
            Ok(())
        },
        |_| Ok(()),
    )?;
    assert!(expected.next().is_none());
    Ok(())
}

// keep: (d) early and late retention fallback preserve both wires on heterogeneous cuts
#[cfg(feature = "test-utils")]
#[test]
fn default_scout_retention_and_ceiling_fallback() -> PipelineResult<()> {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let request = || {
        let mut guest = BlockGuest::new();
        guest.pad_to(0x1 << LOG_T);
        guest.words.extend([asm::addi(4, 0, 3), 0x0242_0333]); // mul x6, x4, x4
        guest.observe_register(6, 9);
        ProgramRequest {
            ram: RamPlan::PerChunk(&[12, 13]),
            ..guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"block")
        }
    };
    type Wires = Vec<(Vec<u8>, Option<Vec<u8>>)>;
    let prove_block_wire = |block: ScoutedBlock<'_>| -> PipelineResult<Wires> {
        let mut wire_out = Vec::new();
        block.prove_with_backend_markers(
            &admission,
            &CpuBackend,
            "scout-default",
            "heterogeneous_cuts",
            "cpu_stream",
            |_, wire| {
                wire_out.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
                Ok(())
            },
            |_| Ok(()),
        )?;
        Ok(wire_out)
    };

    let (_, disabled_block) =
        request().scout_for_proof(&admission, ScoutRetention::Disabled, |_, _, _| Ok(()))?;
    assert_eq!(disabled_block.retention(), ScoutRetentionOutcome::Disabled);
    assert!(disabled_block.prepared.plans.is_none());
    let two_pass = prove_block_wire(disabled_block)?;
    assert_eq!(two_pass.len(), 2);

    let (_, default_block) =
        request().scout_for_proof(&admission, ScoutRetention::default(), |_, _, _| Ok(()))?;
    let ScoutRetentionOutcome::Retained { bytes, limit_bytes } = default_block.retention() else {
        panic!("expected default policy to retain heterogeneous cuts");
    };
    assert!(bytes > 0 && bytes <= limit_bytes);
    assert_eq!(limit_bytes, DEFAULT_SCOUT_RETENTION_MAX_BYTES);
    assert_eq!(default_block.prepared.plans.as_ref().map(Vec::len), Some(2));
    assert_eq!(prove_block_wire(default_block)?, two_pass);

    for (ceiling, expected_cut) in [(bytes - 1, 1), (0, 0)] {
        let (_, fallback_block) = request().scout_for_proof(
            &admission,
            ScoutRetention::Bounded { max_bytes: ceiling },
            |_, _, _| Ok(()),
        )?;
        let ScoutRetentionOutcome::FallbackToLive {
            cut,
            bytes: needed,
            limit_bytes,
        } = fallback_block.retention()
        else {
            panic!("expected ceiling {ceiling} to fall back to live mode");
        };
        assert_eq!(limit_bytes, ceiling);
        assert!(needed.is_some_and(|n| n > ceiling));
        assert_eq!(cut, expected_cut);
        assert!(fallback_block.prepared.plans.is_none());
        assert_eq!(prove_block_wire(fallback_block)?, two_pass);
    }
    Ok(())
}

// keep: (e) reusing a pre-admitted program rejects policy cap and request mismatches before callbacks
#[test]
fn admitted_block_program_rejects_policy_and_request_mismatches() {
    let sha3 = rows::scoped_eth_block_for(RV64IM_ALL_XBIGINT, HashSuite::Sha3_256).unwrap();
    let keccak = rows::scoped_eth_block_for(RV64IM_ALL_XBIGINT, HashSuite::Keccak256).unwrap();
    let wide = Admission::admit(DescriptorPolicy::with_continuations(2), &sha3.encode()).unwrap();
    let narrow = Admission::admit(DescriptorPolicy::with_continuations(1), &sha3.encode()).unwrap();
    let other_suite =
        Admission::admit(DescriptorPolicy::with_continuations(2), &keccak.encode()).unwrap();
    assert_eq!(narrow.selected_row().digest(), wide.selected_row().digest());
    assert_ne!(narrow, wide);
    assert_ne!(
        other_suite.selected_row().digest(),
        wide.selected_row().digest()
    );

    let make_request = || {
        let mut guest = BlockGuest::new();
        guest.pad_to((1 << LOG_T) + 1);
        ProgramRequest {
            chunk_cap: 2,
            ..guest.request(RV64IM_ALL_XBIGINT, LOG_T, b"block")
        }
    };
    let mut other_elf = make_request();
    other_elf.program = build_elf64(
        &[asm::addi(1, 0, 1), asm::jolt_success()],
        &[],
        StrtabOrder::GnuLd,
    );
    let mut other_memory = make_request();
    other_memory.memory.heap_size += 4096;
    let mut other_configuration = make_request();
    other_configuration.configuration = RV64IM_ZICCLSM_XKECCAK;

    for (label, request, target_admission) in [
        ("continuation cap", make_request(), &narrow),
        ("elf", other_elf, &wide),
        ("requested memory", other_memory, &wide),
        ("configuration", other_configuration, &wide),
        ("row suite", make_request(), &other_suite),
    ] {
        let base = make_request();
        let admitted =
            AdmittedBlockProgram::admit(base.program, base.memory, base.configuration, &wide)
                .unwrap();
        let mut published = false;
        let mut emitted = false;
        let error = request
            .prove_with_backend_markers_admitted(
                admitted,
                target_admission,
                &CpuBackend,
                "reuse-mismatch",
                label,
                "cpu_stream",
                |_, _| {
                    published = true;
                    Ok(())
                },
                |_| {
                    emitted = true;
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "admitted block program does not match request",
            "wrong error for {label}"
        );
        assert!(!published, "published a chunk for mismatched {label}");
        assert!(!emitted, "emitted a marker for mismatched {label}");
    }
}

// keep: (a) block admission rejects an ELF declaring a mismatched layout
#[test]
fn block_admission_rejects_guest_layout_mismatch() {
    let name = "__jeth_advice_start";
    let mut object = Object::new(BinaryFormat::Elf, Architecture::Riscv64, Endianness::Little);
    let _ = object.add_symbol(Symbol {
        name: name.as_bytes().to_vec(),
        value: RAM_START_ADDRESS,
        size: 0,
        kind: SymbolKind::Label,
        scope: SymbolScope::Linkage,
        weak: false,
        section: SymbolSection::Absolute,
        flags: SymbolFlags::None,
    });
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let error = BlockProgram::admit(
        object.write().unwrap(),
        MemoryConfig::default(),
        Configuration::RV64I,
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    )
    .err()
    .unwrap();
    let error = error.downcast_ref::<BlockGuestLayoutError>().unwrap();
    assert_eq!(error.symbol, name);
    assert_eq!(error.found, Some(RAM_START_ADDRESS));
}

// keep: (b) legacy block callers can supply advice with only an input allocation
#[test]
fn block_admission_accepts_advice_with_input_only_allocation() {
    let elf = build_elf64(
        &[asm::addi(1, 0, 1), asm::jolt_success()],
        &[],
        StrtabOrder::GnuLd,
    );
    let memory = MemoryConfig {
        max_input_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        ..MemoryConfig::default()
    };
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let program = BlockProgram::admit(
        elf,
        super::advised_block_memory(memory),
        row.fields().configuration,
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    )
    .unwrap();
    let genesis = program.genesis(Vec::new(), Vec::new()).unwrap();
    assert_eq!(genesis.device.memory_layout.max_input_size, 0);
    let advice = b"a";
    let parameters = Default::default();
    let builder = ChunkBuilder::new(
        &program.preprocessing,
        &genesis,
        TraceExponent::literal::<LOG_T>(),
        None,
        &parameters,
    )
    .unwrap()
    .with_untrusted_advice(advice, CHUNK_CAP)
    .unwrap();
    let region = builder.advised_execution().unwrap().identity().region();
    assert_eq!(region.byte_length(), advice.len() as u64);
    assert_eq!(region.capacity_bytes(), memory.max_input_size);
}

/// A single-chunk child whose `2^LOG_T` real rows end exactly at its halt
/// instruction, so the chunk has no stall rows.
pub(crate) struct Child {
    pub(crate) preprocessing: ProverPreprocessing<WhirBits>,
    statement: Statement,
    facts: Vec<CycleFacts>,
}

impl Child {
    pub(crate) fn success() -> Self {
        Self::exact_boundary(asm::jolt_success(), false)
    }

    pub(crate) fn ebreak() -> Self {
        Self::exact_boundary(asm::ebreak(), true)
    }

    fn exact_boundary(halt: u32, panic: bool) -> Self {
        let cycles = 1_usize << LOG_T;
        let words: Vec<_> = (0..cycles)
            .map(|_| asm::addi(1, 1, 1))
            .chain([halt])
            .collect();
        let memory_layout = MemoryLayout::try_new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: 8192,
            program_size: Some((words.len() * 4).next_multiple_of(8) as u64),
        })
        .unwrap();
        let layout = Layout::new_with_configuration(
            7,
            8,
            memory_layout.get_lowest_address(),
            Configuration::RV64I,
        )
        .unwrap();
        let program: Vec<_> = words
            .iter()
            .enumerate()
            .map(|(index, &word)| (RAM_START_ADDRESS + 4 * index as u64, word))
            .collect();
        let halt_pc = program.last().unwrap().0;
        let bytecode = Arc::new(harness::bytecode(&program, &layout));
        let text_word = memory_layout
            .remapped_word_address(RAM_START_ADDRESS)
            .unwrap();
        let image = words
            .chunks(2)
            .enumerate()
            .map(|(index, pair)| {
                (
                    text_word + index as u64,
                    u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32),
                )
            })
            .collect();
        let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
            Arc::clone(&bytecode),
            image,
            MachineConfig::default(),
            (),
            &Admission::chunk_fixture::<WhirBits>(bytecode.configuration(), ProgramMode::Public),
            RAM_START_ADDRESS,
        )
        .unwrap();
        let statement = Statement {
            device: JoltDevice {
                memory_layout,
                inputs: Vec::new(),
                outputs: Vec::new(),
                trusted_advice: Vec::new(),
                untrusted_advice: Vec::new(),
                panic,
            },
            continuation: None,
        };
        let checked = CheckedInputs::of_statement(
            preprocessing.verifier(),
            &statement,
            TraceExponent::literal::<LOG_T>(),
            8,
            halt_pc,
        )
        .unwrap();
        let mut initial = State::new(checked.entry_pc());
        for (word, value) in preprocessing.initial_ram(&checked) {
            initial.set_ram_word(word, value);
        }
        let mut machine = harness::machine(&program, &layout, &initial);
        let facts = (0..cycles)
            .map(|_| {
                let record = machine.step().unwrap();
                harness::facts(&record, bytecode.index_of_pc(record.pc).unwrap())
            })
            .collect();
        assert_eq!(machine.pc(), halt_pc);
        Self {
            preprocessing,
            statement,
            facts,
        }
    }

    pub(crate) fn assemble(&self) -> AssembledChunk {
        let parameters = Default::default();
        let mut builder = ChunkBuilder::new(
            &self.preprocessing,
            &self.statement,
            TraceExponent::literal::<LOG_T>(),
            None,
            &parameters,
        )
        .unwrap();
        for &fact in &self.facts {
            assert!(builder.push_assembled(fact).unwrap().is_none());
        }
        builder.finish_assembled(None).unwrap()
    }
}

const DATA: u64 = RAM_START_ADDRESS + 0x1000;
const SHA3_ZERO: [u64; 4] = [
    0x7e55_cc6f_aba1_0f07,
    0x6967_191f_9442_4dd1,
    0x8d2a_04b9_1e55_4830,
    0xe081_5ed7_fb7a_050a,
];
const MIXED: Configuration = RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);

struct BlockGuest {
    words: Vec<u32>,
    memory: MemoryConfig,
    output: Vec<u8>,
}

impl BlockGuest {
    fn new() -> Self {
        Self::with_public_input(0)
    }

    fn with_public_input(bytes: u64) -> Self {
        let memory = MemoryConfig {
            max_input_size: bytes,
            max_output_size: 32,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 256,
            stack_size: 256,
            heap_size: 0x20000,
            program_size: Some(0),
        };
        let layout = MemoryLayout::try_new(&memory).unwrap();
        let mut guest = Self {
            words: Vec::new(),
            memory,
            output: Vec::new(),
        };
        guest.address(20, layout.output_start);
        guest
    }

    fn address(&mut self, register: u8, address: u64) {
        let pc = RAM_START_ADDRESS + 4 * self.words.len() as u64;
        let offset =
            i32::try_from(i64::try_from(address).unwrap() - i64::try_from(pc).unwrap()).unwrap();
        let pages = (offset + 0x800) >> 12;
        self.words.extend([
            asm::auipc(register, pages),
            asm::addi(register, register, offset - (pages << 12)),
        ]);
    }

    fn call_addresses(&mut self, input: u64) {
        self.address(10, input);
        self.words
            .extend([asm::addi(11, 10, 32), asm::addi(12, 10, 64)]);
    }

    fn observe_word(&mut self, address_register: u8, offset: i32, expected: u64) {
        self.words.push(asm::ld(7, address_register, offset));
        self.observe_register(7, expected);
    }

    fn observe_register(&mut self, register: u8, expected: u64) {
        self.words.push(asm::sd(
            20,
            register,
            i32::try_from(self.output.len()).unwrap(),
        ));
        self.output.extend(expected.to_le_bytes());
    }

    fn pad_to(&mut self, rows: usize) {
        assert!(self.words.len() <= rows);
        self.words.resize(rows, asm::addi(0, 0, 0));
    }

    fn request(self, configuration: Configuration, log_T: u8, advice: &[u8]) -> ProgramRequest<'_> {
        self.request_with_halt(configuration, log_T, advice, asm::jolt_success())
    }

    fn request_with_halt(
        mut self,
        configuration: Configuration,
        log_T: u8,
        advice: &[u8],
        halt: u32,
    ) -> ProgramRequest<'_> {
        self.words.push(halt);
        ProgramRequest {
            public_input: Vec::new(),
            chunk_cap: CHUNK_CAP,
            program: build_elf64(&self.words, &[], StrtabOrder::GnuLd),
            advice,
            expected_output: self.output,
            memory: self.memory,
            configuration,
            log_T,
            ram: RamPlan::Automatic,
            replay_cuts: None,
        }
    }
}

fn prove_advised_block(
    request: ProgramRequest<'_>,
    check: impl FnOnce(&[Header<'_>; 2], &VerifierPreprocessing<WhirBits>),
) {
    let cut_pc = RAM_START_ADDRESS + 4 * (1 << request.log_T);
    let mut check = Some(check);
    let mut publications = Vec::new();
    let mut released = false;
    let proved = prove_block_chunks(request, |event| {
        assert!(!released);
        let StreamEvent::Chunk(ChunkPublication {
            configuration,
            key,
            advice,
            chunks,
            proofs: chunk_proofs,
            last,
            ..
        }) = event
        else {
            released = true;
            return Ok(());
        };
        let index = chunks.len() - 1;
        let chunk = &chunks[index];
        let statement = &chunk_proofs[index].statement;
        let role = statement.continuation.as_ref().unwrap().role();
        publications.push(role);
        let receipt = chunk.receipt().unwrap();
        assert_eq!(receipt.request_in().is_some(), role.has_input());
        assert_eq!(receipt.request_out().is_some(), role.has_output());
        assert_eq!(last, role == Role::Last);
        assert_eq!(chunk.certificate.is_some(), last);
        if last {
            let verifier = advised_verifier(configuration, key);
            let pair: &[_; 2] = chunk_proofs.try_into().unwrap();
            let proofs = pair.each_ref().map(|chunk| {
                let header = inspect(&chunk.proof, &verifier, &chunk.statement).unwrap();
                advice.check_binding(header.advice().unwrap()).unwrap();
                header
            });
            let [first, _] = &proofs;
            assert_eq!(first.final_pc(), cut_pc);
            assert_eq!(statement.continuation.as_ref().unwrap().pc_in(), cut_pc);
            check.take().unwrap()(&proofs, &verifier);
        }
        Ok(())
    });
    assert!(
        proved.is_ok(),
        "CPU block stream rejected the execution: {proved:?}"
    );
    assert_eq!(publications, [Role::First, Role::Last]);
    assert!(released);
}

fn advised_verifier(configuration: Configuration, key: &[u8]) -> VerifierPreprocessing<WhirBits> {
    let row = rows::continuation_advice_benchmark(configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let key = ProgramKey::from_bytes_descriptor(&(), row.digest(), key, &admission).unwrap();
    VerifierPreprocessing::committed(key, (), &admission)
}

fn public_block_program(request: ProgramRequest<'_>) -> (BlockProgram, Statement) {
    let ProgramRequest {
        public_input,
        program,
        expected_output,
        memory,
        configuration,
        ..
    } = request;
    let config =
        preprocess_with_configuration(&program, memory, DecodeMode::DataHoles, configuration)
            .unwrap();
    let protected = config.admit_advice_elf(&program).unwrap();
    let machine = MachineConfig {
        program: ProgramMode::Public,
        ..MachineConfig::default()
    };
    let bytecode = if configuration.ap() {
        config.bytecode.with_continuations().unwrap()
    } else {
        config.bytecode
    };
    let preprocessing = ProverPreprocessing::<WhirBits>::admitted(
        bytecode,
        config.image,
        machine,
        (),
        &Admission::chunk_fixture::<WhirBits>(configuration, ProgramMode::Public),
        config.entry_pc,
    )
    .unwrap();
    let program = BlockProgram {
        source: BinaryJoltProgram::from_elf_bytes_with_profile(
            program,
            configuration.source_profile(),
        ),
        preprocessing,
        memory: config.memory_config,
        protected,
    };
    let genesis = program.genesis(public_input, expected_output).unwrap();
    (program, genesis)
}

fn prove_public_block(
    request: ProgramRequest<'_>,
    check: impl Fn(&Header<'_>, &VerifierPreprocessing<WhirBits>),
) {
    let log_trace = TraceExponent::try_from(u64::from(request.log_T)).unwrap();
    let (program, genesis) = public_block_program(request);
    let source = BlockSource {
        genesis: &genesis,
        source: &program.source,
        preprocessing: &program.preprocessing,
        memory: program.memory,
        protected: &program.protected,
        advice: &[],
    };
    let preprocessing = &program.preprocessing;
    let backend = BinaryJoltBackend::optimized();
    let parameters = Default::default();
    let (builder, mut sealer) =
        ChunkBuilder::new(preprocessing, &genesis, log_trace, None, &parameters)
            .unwrap()
            .into_prover(&backend)
            .into_parts();
    let verifier = preprocessing.verifier();
    let mut chunks = Vec::new();
    let mut certificates = Vec::new();
    source
        .assemble(
            builder,
            |source, domains, image| source.start(domains, image),
            (None, &Fixed),
            #[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
            None,
            StreamPurpose::Flat(None),
            None,
            &mut |(witness, _, _, ())| {
                let mut output = sealer.prove_cpu_stream(witness)?;
                let header = inspect(&output.chunk.proof, verifier, &output.chunk.statement)?;
                check(&header, verifier);
                certificates.extend(output.take_certificate_wire()?.map(|wire| wire.decoded));
                chunks.push(output.chunk);
                Ok(())
            },
        )
        .unwrap();
    assert_eq!(verifier.program().mode(), ProgramMode::Public);
    assert_eq!(chunks.len(), 2);
    compose(
        FlatDecoded::new(
            verifier,
            &ExecutionStatement {
                statement: genesis,
                n_max: CHUNK_CAP,
            },
            &chunks,
            &certificates,
        ),
        NoObserver,
    )
    .unwrap();
}

mod ports;
#[cfg(feature = "test-utils")]
mod replay;
mod stream;

// keep: (e) epoch 4 requires a catalogue row for advised chunks
#[test]
fn block_stream_rejects_unlisted_rv64im_admission() {
    assert!(Admission::experimental_rv64im_continuation().is_err());
}

// keep: (a) the advised M program uses a full nonterminal chunk without an aperture
#[test]
fn block_stream_proves_rv64im_advice_across_chunks() {
    let mut guest = BlockGuest::new();
    let layout = MemoryLayout::try_new(&guest.memory).unwrap();
    guest.address(10, layout.untrusted_advice_start);
    guest.words.push(asm::ld(6, 10, 0));
    guest.pad_to(1 << LOG_T);
    guest.words.push(asm::add(7, 6, 6) | 1 << 25); // mul x7, x6, x6
    guest.observe_register(7, 36);

    let configuration = RV64IM_ZICCLSM_XKECCAK;
    let row = rows::continuation_advice_benchmark(configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    guest
        .request(configuration, LOG_T, &6_u64.to_le_bytes())
        .prove_with_backend(&admission, &CpuBackend)
        .unwrap();
}

// keep: (a) an oversized recursive cap is rejected before loading the Node guest
#[test]
fn recursive_prover_rejects_chunk_cap_above_limit_at_ingress() {
    let mut request = BlockGuest::new().request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");
    request.chunk_cap = CHUNK_CAP + 1;
    let error = prove_program(
        request,
        &Admission::admit(
            DescriptorPolicy::experimental(),
            &rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)
                .unwrap()
                .encode(),
        )
        .unwrap(),
        &rows::node().unwrap(),
        NodeGuest::Build(&mut || panic!("loaded the Node guest")),
    )
    .err()
    .unwrap();
    assert_eq!(
        error.downcast_ref(),
        Some(&PlanError::Chunks(CHUNK_CAP as usize + 1))
    );
}

// keep: (a) the scout refuses a single-chunk recursive execution before publishing a proof
#[test]
fn recursive_stream_rejects_single_chunk_at_terminal_cut() {
    let request = BlockGuest::new().request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");
    let row = rows::continuation_advice_benchmark(request.configuration).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let error = request
        .run_admitted(&admission, StreamPurpose::Recursive, |_| {
            panic!("published a single chunk")
        })
        .unwrap_err();
    assert_eq!(error.downcast_ref(), Some(&PlanError::Chunks(1)));
}

fn assert_first_chunk_before_refusal(request: ProgramRequest<'_>, expected: SourceTraceError) {
    let mut published = 0;
    let cut_rows = 1_u64 << request.log_T;
    let error = prove_block_chunks(request, |event| {
        let StreamEvent::Chunk(publication) = event else {
            panic!("the refused execution was released");
        };
        assert!(!publication.last);
        let index = publication.timing.index;
        let statement = publication.statement(index)?;
        let continuation = statement.continuation.as_ref().unwrap();
        assert_eq!(continuation.role(), Role::First);
        assert_eq!(continuation.t_c(), Some(cut_rows));
        let verifier = advised_verifier(publication.configuration, publication.key);
        let receipt = verify(VerifyRequest::chunk_bytes(
            &verifier,
            statement,
            publication.proof(index)?,
            Chunk(Some(publication.advice)),
        ))?;
        assert_eq!(
            receipt.request_out(),
            publication.receipt(index)?.request_out()
        );
        published += 1;
        Ok(())
    })
    .unwrap_err();
    assert_eq!(published, 1);
    let Some(ChunkingError::Source(SegmentError::Step(actual))) =
        error.downcast_ref::<ChunkingError>()
    else {
        panic!("expected {expected:?}, got {error:?}");
    };
    assert_eq!(*actual, expected);
}

// keep: (e) an advised execution that ends at EBREAK has no terminal publication
#[test]
fn block_stream_requires_a_success_halt() {
    let guest = BlockGuest::new();
    let request = guest.request_with_halt(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised", asm::ebreak());
    let mut published = false;
    let error = prove_block_chunks(request, |_| {
        published = true;
        Ok(())
    })
    .unwrap_err();
    assert_eq!(
        error.to_string(),
        "an advised terminal chunk must end at a SUCCESS halt"
    );
    assert!(!published);
}

// keep: (e) the stream refuses a self-loop after publishing the verified prefix
#[test]
fn block_stream_refuses_a_terminal_chunk_without_a_halt() {
    let mut guest = BlockGuest::new();
    let refused = (1 << LOG_T) + 1;
    guest.pad_to(refused);
    assert_first_chunk_before_refusal(
        guest.request_with_halt(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised", asm::jal(0, 0)),
        SourceTraceError::EndedWithoutHalt {
            pc: RAM_START_ADDRESS + 4 * refused as u64,
        },
    );
}

// keep: (e) an inversion of zero refuses its chunk and preserves the cut in the same segment
#[test]
fn block_stream_preserves_cut_before_noninvertible_bigint() {
    const LOG_BIGINT: u8 = 5;
    let mut guest = BlockGuest::new();
    // The first 32 rows of bigint_continuation_moves_the_whole_call_and_verifies_the_public_result.
    guest.words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::lui(10, ((RAM_START_ADDRESS + 0x2000) as i32) >> 12),
        asm::slli(10, 10, 32),
        asm::srli(10, 10, 32),
        asm::addi(10, 10, 0),
        asm::addi(11, 10, 32),
        asm::addi(12, 10, 64),
        asm::addi(2, 0, 2),
        asm::addi(3, 0, 7),
        asm::sd(10, 2, 0),
        asm::sd(11, 3, 0),
        BigintFlavour::from_slot(0, false).unwrap().word(),
    ];
    guest.pad_to(1 << LOG_BIGINT);
    guest
        .words
        .extend([asm::addi(0, 0, 0), asm::addi(10, 10, 96)]);
    let refused = guest.words.len();
    guest
        .words
        .push(BigintFlavour::from_slot(0, true).unwrap().word());
    assert_first_chunk_before_refusal(
        guest.request(MIXED, LOG_BIGINT, b"advised"),
        SourceTraceError::NonInvertibleBigint {
            pc: RAM_START_ADDRESS + 4 * refused as u64,
        },
    );
}

#[cfg(all(feature = "test-utils", feature = "cuda"))]
fn check_streaming_seam(
    check: impl FnOnce(ProgramRequest<'_>, &Admission) -> PipelineResult<()>,
) -> PipelineResult<()> {
    let configuration = RV64IM_ALL_XBIGINT;
    let row = rows::scoped_eth_block_for(configuration, HashSuite::Sha3_256)?;
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
    let advice = 6_u64.to_le_bytes();
    let mut guest = BlockGuest::new();
    let layout = MemoryLayout::try_new(&guest.memory)?;
    guest.address(10, layout.untrusted_advice_start);
    guest.words.push(asm::ld(6, 10, 0));
    guest.pad_to(4096);
    guest.words.push(0x0263_03b3); // mul x7, x6, x6
    guest.observe_register(7, 36);
    let request = guest.request(configuration, 12, &advice);
    check(request, &admission)
}

// keep: (d) advice, both proofs and the seam must survive switching CUDA arenas
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
fn streaming_release_matches_cpu_across_a_seam() -> PipelineResult<()> {
    check_streaming_seam(super::cuda::check_seam)
}

// keep: (b) first-cut snapshot reservation must survive a planner thread delayed past assembly
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
fn streaming_release_survives_delayed_first_cut_plan() -> PipelineResult<()> {
    check_streaming_seam(super::cuda::check_seam_with_late_plan)
}

#[cfg(all(feature = "test-utils", feature = "cuda"))]
type WarmChunkBytes = Vec<(Vec<u8>, Option<Vec<u8>>)>;

#[cfg(all(feature = "test-utils", feature = "cuda"))]
struct WarmParityFixture {
    elf: Vec<u8>,
    memory: MemoryConfig,
    configuration: Configuration,
    admission: Admission,
    advice_a: [u8; 8],
    expected_a: Vec<u8>,
    advice_b: Vec<u8>,
    expected_b: Vec<u8>,
    cold_b: WarmChunkBytes,
}

#[cfg(all(feature = "test-utils", feature = "cuda"))]
impl WarmParityFixture {
    fn new() -> PipelineResult<Self> {
        let configuration = RV64IM_ALL_XBIGINT;
        let row = rows::scoped_eth_block_for(configuration, HashSuite::Sha3_256)?;
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
        let mut guest = BlockGuest::new();
        let layout = MemoryLayout::try_new(&guest.memory)?;
        guest.address(10, layout.untrusted_advice_start);
        guest.words.push(asm::ld(6, 10, 0));
        guest.pad_to(4096);
        guest.words.push(0x0263_03b3); // mul x7, x6, x6
        guest.observe_register(7, 36);
        let memory = guest.memory;
        let elf = guest.request(configuration, 12, &[]).program;

        let advice_a = 6_u64.to_le_bytes();
        let expected_a = 36_u64.to_le_bytes().to_vec();
        let advice_b = [9_u64.to_le_bytes(), 7_u64.to_le_bytes()].concat();
        let expected_b = 81_u64.to_le_bytes().to_vec();

        let mut cold_b = WarmChunkBytes::new();
        let cold_request = ProgramRequest {
            program: elf.clone(),
            public_input: Vec::new(),
            advice: &advice_b,
            chunk_cap: CHUNK_CAP,
            expected_output: expected_b.clone(),
            memory,
            configuration,
            log_T: 12,
            ram: RamPlan::Automatic,
            replay_cuts: None,
        };
        cold_request.with_release_stream(&admission, 16, |block, proving| {
            block.prove_with_backend_markers(
                &admission,
                proving,
                "cold",
                "warm_test",
                "strict_release_cuda_stream",
                |_, wire| {
                    cold_b.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
                    Ok(())
                },
                |_| Ok(()),
            )
        })?;
        assert_eq!(cold_b.len(), 2);
        Ok(Self {
            elf,
            memory,
            configuration,
            admission,
            advice_a,
            expected_a,
            advice_b,
            expected_b,
            cold_b,
        })
    }

    fn runner(&self) -> PipelineResult<WarmProgramRunner> {
        WarmProgramRunner::new(
            self.elf.clone(),
            self.memory,
            self.configuration,
            self.admission.clone(),
            12,
            16,
        )
    }

    fn run_warm_with(
        runner: &mut WarmProgramRunner,
        advice: &[u8],
        expected_output: &[u8],
        after_prove: impl FnOnce(),
    ) -> PipelineResult<WarmChunkBytes> {
        let mut out = WarmChunkBytes::new();
        let adm = runner.admission().clone();
        let input = WarmBlockInput {
            public_input: Vec::new(),
            advice,
            expected_output: expected_output.to_vec(),
            chunk_cap: CHUNK_CAP,
            ram: RamPlan::Automatic,
        };
        let ((), _) = runner.with_release_stream(input, |block, proving| {
            block.prove_with_backend_markers(
                &adm,
                proving,
                "warm",
                "warm_test",
                "strict_release_cuda_stream",
                |_, wire| {
                    out.push((wire.proof.to_vec(), wire.certificate.map(ToOwned::to_owned)));
                    Ok(())
                },
                |_| Ok(()),
            )?;
            after_prove();
            Ok(())
        })?;
        Ok(out)
    }

    fn run_a_with(
        &self,
        runner: &mut WarmProgramRunner,
        after_prove: impl FnOnce(),
    ) -> PipelineResult<WarmChunkBytes> {
        let warm_a = Self::run_warm_with(runner, &self.advice_a, &self.expected_a, after_prove)?;
        assert_eq!(warm_a.len(), 2);
        assert_ne!(warm_a, self.cold_b);
        Ok(warm_a)
    }

    fn assert_b_matches_cold(&self, runner: &mut WarmProgramRunner) -> PipelineResult<()> {
        let warm_b = Self::run_warm_with(runner, &self.advice_b, &self.expected_b, || {})?;
        assert_eq!(warm_b, self.cold_b);
        Ok(())
    }
}

// keep: (d) warm program-only runner reproduces cold bytes across A->B and B->B without retaining block state
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_matches_cold_bytes_across_requests() -> PipelineResult<()> {
    let fixture = WarmParityFixture::new()?;
    let mut runner_ab = fixture.runner()?;
    let _ = fixture.run_a_with(&mut runner_ab, || {})?;
    fixture.assert_b_matches_cold(&mut runner_ab)?;
    drop(runner_ab);

    let mut runner_bb = fixture.runner()?;
    fixture.assert_b_matches_cold(&mut runner_bb)?;
    fixture.assert_b_matches_cold(&mut runner_bb)?;
    Ok(())
}

// keep: (b) VerifierPreprocessing (owning bigint_native_placement) is rebuilt from ProgramKey after A and B matches cold bytes
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_clears_bigint_native_placement_cache() -> PipelineResult<()> {
    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    let before = runner.verifier_generation();
    assert_eq!(before, Some(0));
    let _ = fixture.run_a_with(&mut runner, || {})?;
    assert_eq!(runner.verifier_generation(), Some(1));
    fixture.assert_b_matches_cold(&mut runner)
}

// keep: (b) VerifierPreprocessing (owning shape_plans) is rebuilt from ProgramKey after A and B matches cold bytes
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_clears_shape_plans_cache() -> PipelineResult<()> {
    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    assert_eq!(runner.verifier_generation(), Some(0));
    let _ = fixture.run_a_with(&mut runner, || {})?;
    assert_eq!(runner.verifier_generation(), Some(1));
    fixture.assert_b_matches_cold(&mut runner)?;
    assert_eq!(runner.verifier_generation(), Some(2));
    Ok(())
}

// keep: (b) request-scoped ExpandTableCache drops by request end and B matches cold bytes
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_clears_expand_table_caches() -> PipelineResult<()> {
    use binary_jolt_prover::prover::expand_table_caches_empty;

    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    assert!(expand_table_caches_empty());
    let _ = fixture.run_a_with(&mut runner, || {
        assert!(expand_table_caches_empty());
    })?;
    assert!(expand_table_caches_empty());
    fixture.assert_b_matches_cold(&mut runner)
}

// keep: (b) WarmPool pinned upload slabs are zeroed to hint sizes after A and B matches cold bytes
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_scrubs_pinned_upload_slabs() -> PipelineResult<()> {
    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    let _ = fixture.run_a_with(&mut runner, || {})?;
    assert!(runner.upload_slabs_clean());
    fixture.assert_b_matches_cold(&mut runner)
}

// keep: (b) prover-deferred-drop queue is synchronously drained before request return and B matches cold bytes
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_flushes_deferred_drop_queue() -> PipelineResult<()> {
    use binary_jolt_prover::prover::defer_drop_for_test;
    use std::{thread, time::Duration};

    struct SlowDrop(Arc<AtomicBool>);
    impl Drop for SlowDrop {
        fn drop(&mut self) {
            thread::sleep(Duration::from_millis(50));
            self.0.store(true, Ordering::Release);
        }
    }

    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    let dropped = Arc::new(AtomicBool::new(false));
    let _ = fixture.run_a_with(&mut runner, || {
        defer_drop_for_test(SlowDrop(Arc::clone(&dropped)));
        assert!(!dropped.load(Ordering::Acquire));
    })?;
    assert!(dropped.load(Ordering::Acquire));
    fixture.assert_b_matches_cold(&mut runner)
}

// keep: (b) CPU router REFLECTED_TILE and FETCHED_TILE TLS caches are cleared across all threads and B matches cold bytes
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_clears_router_tile_tls_caches() -> PipelineResult<()> {
    use binary_jolt_prover::prover::{
        router_tile_caches_empty_all_threads, seed_router_tile_caches_for_test,
    };

    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    let _ = fixture.run_a_with(&mut runner, || {
        seed_router_tile_caches_for_test();
        assert!(!router_tile_caches_empty_all_threads());
    })?;
    assert!(router_tile_caches_empty_all_threads());
    fixture.assert_b_matches_cold(&mut runner)
}

// keep: (a) a panic inside the request callback propagates its exact payload, cleans global/TLS caches, and refuses reuse
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_callback_panic_cleans_caches_and_tears_down() -> PipelineResult<()> {
    use binary_jolt_cuda::device::telemetry::telemetry_and_attempts_clean_all_threads;
    use binary_jolt_prover::prover::{
        defer_drop_for_test, expand_table_caches_empty, router_tile_caches_empty_all_threads,
        seed_router_tile_caches_for_test,
    };
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        thread,
        time::Duration,
    };

    const PANIC_TAG: &str = "simulated warm callback panic 0x5741524d";

    struct SlowDrop(Arc<AtomicBool>);
    impl Drop for SlowDrop {
        fn drop(&mut self) {
            thread::sleep(Duration::from_millis(50));
            self.0.store(true, Ordering::Release);
        }
    }

    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    let dropped = Arc::new(AtomicBool::new(false));
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _ = fixture.run_a_with(&mut runner, || {
            seed_router_tile_caches_for_test();
            defer_drop_for_test(SlowDrop(Arc::clone(&dropped)));
            assert!(expand_table_caches_empty());
            assert!(!router_tile_caches_empty_all_threads());
            assert!(!telemetry_and_attempts_clean_all_threads());
            panic!("{PANIC_TAG}");
        });
    }));
    let payload = unwound.unwrap_err();
    let message = payload
        .downcast_ref::<&'static str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
    assert_eq!(message, Some(PANIC_TAG));
    assert!(!runner.is_usable());
    assert!(expand_table_caches_empty());
    assert!(router_tile_caches_empty_all_threads());
    assert!(telemetry_and_attempts_clean_all_threads());
    assert!(dropped.load(Ordering::Acquire));

    let follow_up = fixture.assert_b_matches_cold(&mut runner);
    assert!(follow_up.is_err());

    let mut fresh = fixture.runner()?;
    fixture.assert_b_matches_cold(&mut fresh)
}

// keep: (b) CUDA telemetry totals, local counts, waits, and root attempts reset at request end and B matches cold bytes
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_resets_cuda_telemetry_and_attempts() -> PipelineResult<()> {
    use binary_jolt_cuda::device::telemetry::telemetry_and_attempts_clean_all_threads;

    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    assert!(telemetry_and_attempts_clean_all_threads());
    let _ = fixture.run_a_with(&mut runner, || {
        assert!(!telemetry_and_attempts_clean_all_threads());
    })?;
    assert!(telemetry_and_attempts_clean_all_threads());
    fixture.assert_b_matches_cold(&mut runner)
}

// keep: (b) Keccak schedule, expansion prebuild pool, and program math tables are primed at runner setup before any block
#[cfg(all(feature = "test-utils", feature = "cuda"))]
#[test]
#[ignore = "requires CUDA"]
fn warm_runner_primes_keccak_and_program_tables_at_setup() -> PipelineResult<()> {
    use binary_jolt_cuda::expansion_prebuild_pool_threads;
    use binary_jolt_prover::prover::program_tables_primed;

    let fixture = WarmParityFixture::new()?;
    let mut runner = fixture.runner()?;
    assert!(program_tables_primed());
    let prebuild_threads = expansion_prebuild_pool_threads();
    assert!(prebuild_threads.is_some());
    let _ = fixture.run_a_with(&mut runner, || {})?;
    assert!(program_tables_primed());
    assert_eq!(expansion_prebuild_pool_threads(), prebuild_threads);
    fixture.assert_b_matches_cold(&mut runner)
}

// keep: (a) warm program-only runner refuses process-wide BINARY_JOLT_VRAM_FILE audit mode
#[cfg(all(feature = "cuda-plan", feature = "test-utils"))]
#[test]
fn warm_runner_refuses_vram_audit_env() {
    use std::ffi::OsStr;

    assert!(super::cuda::check_vram_audit_disabled(None).is_ok());
    assert!(super::cuda::check_vram_audit_disabled(Some(OsStr::new(""))).is_ok());
    assert!(super::cuda::check_vram_audit_disabled(Some(OsStr::new("/tmp/vram.tsv"))).is_err());
}

// keep: (b) rejected release-stream requests fail validation before starting the native loader
#[cfg(all(
    feature = "test-utils",
    feature = "cuda-plan",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn rejected_release_stream_request_never_starts_native_loader() -> PipelineResult<()> {
    use binary_jolt_verifier::advice::AdviceError;
    use std::{sync::mpsc::sync_channel, time::Instant};

    use super::cuda::PrestartedScoutInput;

    const OVERSIZED_ADVICE: [u8; 512] = [0; 512];

    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let guest = BlockGuest::new();
    let request = guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");
    let guard = super::native_loader_hook::install(false);

    let mut bad_cap = request.clone();
    bad_cap.chunk_cap = 0;
    let error = bad_cap
        .with_release_stream(&admission, 16, |_, _| Ok(()))
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref(),
        Some(ChunkingError::Dimension)
    ));
    assert_eq!(guard.starts(), 0);

    let mut bad_advice = request.clone();
    bad_advice.advice = OVERSIZED_ADVICE.as_slice();
    let error = bad_advice
        .with_release_stream(&admission, 16, |_, _| Ok(()))
        .unwrap_err();
    assert!(matches!(error.downcast_ref(), Some(AdviceError::Region)));
    assert_eq!(guard.starts(), 0);

    let mut bad_log_t = request.clone();
    bad_log_t.log_T = 0;
    let error = bad_log_t
        .with_release_stream(&admission, 16, |_, _| Ok(()))
        .unwrap_err();
    assert!(error.downcast_ref::<ChunkingError>().is_some());
    assert_eq!(guard.starts(), 0);

    let program = BlockProgram::admit(
        request.program.clone(),
        request.memory,
        request.configuration,
        &admission,
    )
    .unwrap();
    let genesis = program
        .genesis(
            request.public_input.clone(),
            request.expected_output.clone(),
        )
        .unwrap();
    let parameters = program.preprocessing.registered_parameters()?;
    for (advice, chunk_cap, log_t, cancelled) in [
        (request.advice, 0, request.log_T, false),
        (
            OVERSIZED_ADVICE.as_slice(),
            request.chunk_cap,
            request.log_T,
            false,
        ),
        (request.advice, request.chunk_cap, 0, false),
        (request.advice, request.chunk_cap, request.log_T, true),
    ] {
        let (send, _receive) = sync_channel(16);
        let error = super::cuda::run_prestarted_scout(
            PrestartedScoutInput {
                scout: &program,
                genesis: &genesis,
                parameters: &parameters,
                advice,
                ram: request.ram,
                chunk_cap,
                log_t,
                stream_started: Instant::now(),
                cancel: Arc::new(AtomicBool::new(cancelled)),
            },
            send,
        )
        .unwrap_err();
        if cancelled {
            assert_eq!(error.to_string(), "scout cancelled");
        } else {
            assert!(error.downcast_ref::<ChunkingError>().is_some());
        }
        assert_eq!(guard.starts(), 0);
    }
    Ok(())
}

// keep: (a) a panicking native loader returns an error instead of falling back silently
#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn panicking_native_loader_returns_error() -> PipelineResult<()> {
    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let mut guest = BlockGuest::new();
    guest.pad_to((1 << LOG_T) + 1);
    let request = guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");

    let guard = super::native_loader_hook::install(true);
    let error = request
        .clone()
        .prove_with_backend_wire(&admission, &CpuBackend, |_, _| Ok(()))
        .unwrap_err();
    assert_eq!(guard.starts(), 1);
    assert_eq!(error.to_string(), "native loader panicked");
    drop(guard);

    let guard = super::native_loader_hook::install(true);
    let sizing = request.clone();
    let Err(sizing_error) = sizing.scout_chunks_with_program(&admission, |_, _, _| Ok(())) else {
        return Err("expected native loader panic during sizing".into());
    };
    assert_eq!(guard.starts(), 1);
    assert_eq!(sizing_error.to_string(), "native loader panicked");
    drop(guard);

    #[cfg(feature = "cuda-plan")]
    {
        use std::{sync::mpsc::sync_channel, time::Instant};

        use super::cuda::PrestartedScoutInput;

        let program = BlockProgram::admit(
            request.program.clone(),
            request.memory,
            request.configuration,
            &admission,
        )
        .unwrap();
        let genesis = program
            .genesis(
                request.public_input.clone(),
                request.expected_output.clone(),
            )
            .unwrap();
        let parameters = program.preprocessing.registered_parameters()?;
        let guard = super::native_loader_hook::install(true);
        let (send, _receive) = sync_channel(16);
        let error = super::cuda::run_prestarted_scout(
            PrestartedScoutInput {
                scout: &program,
                genesis: &genesis,
                parameters: &parameters,
                advice: request.advice,
                ram: request.ram,
                chunk_cap: request.chunk_cap,
                log_t: request.log_T,
                stream_started: Instant::now(),
                cancel: Arc::new(AtomicBool::new(false)),
            },
            send,
        )
        .unwrap_err();
        assert_eq!(guard.starts(), 1);
        assert_eq!(error.to_string(), "native loader panicked");
    }
    Ok(())
}

// keep: (a) scout sizing from every Rayon worker runs native loading inline without deadlock
#[cfg(all(
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn scout_sizing_from_rayon_workers_loads_inline_without_deadlock() -> PipelineResult<()> {
    use rayon::ThreadPoolBuilder;
    use std::sync::Barrier;

    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let mut guest = BlockGuest::new();
    guest.pad_to((1 << LOG_T) + 1);
    let request = guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");
    let pool = ThreadPoolBuilder::new().num_threads(2).build()?;
    let barrier = Barrier::new(2);
    let guard = super::native_loader_hook::install(false);
    let results = pool.broadcast(|_| {
        let _ = barrier.wait();
        request
            .clone()
            .scout_chunks_with_program(&admission, |_, _, _| Ok(()))
            .map(|_| ())
            .map_err(|error| error.to_string())
    });
    for result in results {
        result?;
    }
    assert_eq!(guard.starts(), 2);
    assert_eq!(guard.rayon_starts(), 2);
    Ok(())
}

// keep: (a) fresh prestarted scout reports key-prep worker panic as an error
#[cfg(all(
    feature = "cuda-plan",
    feature = "test-utils",
    unix,
    any(target_arch = "aarch64", target_arch = "x86_64")
))]
#[test]
fn fresh_key_prep_worker_panic_returns_error() -> PipelineResult<()> {
    use std::{sync::mpsc::sync_channel, time::Instant};

    use super::cuda::PrestartedScoutInput;

    let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK)?;
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode())?;
    let mut guest = BlockGuest::new();
    guest.pad_to((1 << LOG_T) + 1);
    let request = guest.request(RV64IM_ZICCLSM_XKECCAK, LOG_T, b"advised");
    let program = BlockProgram::admit(
        request.program.clone(),
        request.memory,
        request.configuration,
        &admission,
    )
    .unwrap();
    let genesis = program
        .genesis(
            request.public_input.clone(),
            request.expected_output.clone(),
        )
        .unwrap();
    let parameters = program.preprocessing.registered_parameters()?;

    let loader_guard = super::native_loader_hook::install(false);
    let key_guard = super::cuda::key_prep_hook::install(true);
    let (send, _receive) = sync_channel(16);
    let error = super::cuda::run_prestarted_scout(
        PrestartedScoutInput {
            scout: &program,
            genesis: &genesis,
            parameters: &parameters,
            advice: request.advice,
            ram: request.ram,
            chunk_cap: request.chunk_cap,
            log_t: request.log_T,
            stream_started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(false)),
        },
        send,
    )
    .unwrap_err();
    assert_eq!(key_guard.starts(), 1);
    assert_eq!(loader_guard.starts(), 0);
    assert_eq!(error.to_string(), "native key-prep thread panicked");
    drop(key_guard);

    let key_guard = super::cuda::key_prep_hook::install(true);
    let (send, _receive) = sync_channel(16);
    let (cancelled_result, worker_panic) = super::cuda::run_prestarted_scout_checked(
        PrestartedScoutInput {
            scout: &program,
            genesis: &genesis,
            parameters: &parameters,
            advice: request.advice,
            ram: request.ram,
            chunk_cap: request.chunk_cap,
            log_t: request.log_T,
            stream_started: Instant::now(),
            cancel: Arc::new(AtomicBool::new(true)),
        },
        send,
    );
    assert_eq!(key_guard.starts(), 1);
    assert_eq!(loader_guard.starts(), 0);
    assert!(cancelled_result.is_err());
    assert_eq!(worker_panic, Some("native key-prep thread panicked"));
    Ok(())
}
