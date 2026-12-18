use crate::asm;
use crate::segment_columns::{assert_chunks_match_serial, expand_chunks};
use crate::segment_replay::trace_adapt;
use binary_jolt_arith::{
    straddle::StraddleCycle, Addon, Configuration, CycleFacts, TraceExponent, INSTRUCTION_BYTES,
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::transparent::TransparentBits,
    continuation::{ChunkBuilder, ChunkCaps, ChunkWitness, ChunkingError, PlannedCut},
    error::CapacityError,
    prover::ProverPreprocessing,
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{
    segment::{RecordDomains, Scout, SEGMENT_ROWS},
    BinaryJoltProgram, SourceTracerBackend,
};
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::join::{compose, FlatDecoded, NoObserver};

use binary_jolt_verifier::{
    continuation::{Continuation, Role},
    join::{ChunkProof, ExecutionStatement, JoinError},
    program::{MachineConfig, ProgramMode},
    proof::{inspect, stream::ProofReads},
    snapshot::SnapshotCertificate,
    statement::Statement,
    verifier::{verify, Chunk, VerifyRequest},
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_program::execution::TraceInputs;
use rand::{rngs::StdRng, RngCore, SeedableRng};
use sha2::{Digest, Sha256};
use std::io::Write;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

const HIGH_WORD: u64 = 1 << 10;
const CUT_CAPS: ChunkCaps = ChunkCaps {
    log_T: None,
    log_bitz_bits: None,
    family_rows: None,
    keccak_calls: None,
    log_K_ram: Some(31),
};

struct Fixture {
    preprocessing: ProverPreprocessing<TransparentBits>,
    pub log_t: TraceExponent,
    statement: Statement,
    facts: Vec<CycleFacts>,
    straddles: Vec<StraddleCycle>,
    source: BinaryJoltProgram,
    memory: MemoryConfig,
}

fn address(words: &mut Vec<u32>, address: u64) {
    let pc = RAM_START_ADDRESS + 4 * words.len() as u64;
    let delta = address as i64 - pc as i64;
    let pages = (delta + 2048) >> 12;
    words.extend([
        asm::auipc(18, pages as i32),
        asm::addi(18, 18, (delta - (pages << 12)) as i32),
    ]);
}

impl Fixture {
    fn new() -> Self {
        Self::load_at_offset(7)
    }

    fn load_at_offset(offset: u64) -> Self {
        Self::load_with_trailing_nop(offset, false)
    }

    fn load_with_trailing_nop(offset: u64, trailing_nop: bool) -> Self {
        let fixture = Self::program(|lowest| {
            let mut words = vec![asm::addi(0, 0, 0); 4];
            address(&mut words, lowest + 8 * (HIGH_WORD - 1) + offset);
            words.push(asm::ld(0, 18, 0));
            if trailing_nop {
                words.push(asm::addi(0, 0, 0));
            }
            words
        });
        assert_eq!(
            fixture.facts[fixture.facts.len() - 1 - usize::from(trailing_nop)].ram_word_index,
            HIGH_WORD - 1
        );
        fixture
    }

    fn store_and_load(before_store: usize, after_store: usize) -> Self {
        Self::program(|lowest| {
            let mut words = Vec::new();
            address(&mut words, lowest + 8 * (HIGH_WORD - 1));
            words.push(asm::addi(3, 0, 0x123));
            words.resize(words.len() + before_store, asm::addi(0, 0, 0));
            words.push(asm::sd(18, 3, 7));
            words.resize(words.len() + after_store, asm::addi(0, 0, 0));
            words.push(asm::ld(4, 18, 7));
            words
        })
    }

    fn program(code: impl FnOnce(u64) -> Vec<u32>) -> Self {
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 0x4000,
            program_size: Some(0),
        };
        let lowest = MemoryLayout::try_new(&memory).unwrap().get_lowest_address();
        let mut words = code(lowest);
        words.push(asm::jolt_success());
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let configuration = Configuration::RV64I.with(Addon::Zicclsm);
        let program =
            preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
        let output = trace_adapt(
            &elf,
            &[],
            &program.memory_config,
            DecodeMode::Strict,
            &program.bytecode,
            &program.image,
            program.entry_pc,
        )
        .unwrap();
        let halt = program.entry_pc + 4 * (words.len() - 1) as u64;
        let stall = CycleFacts::stall(&program.bytecode, halt).unwrap();
        let mut facts = output.trace.facts;
        facts.truncate(
            facts
                .iter()
                .position(|fact| fact.bytecode_index == stall.bytecode_index)
                .unwrap_or(facts.len()),
        );
        let preprocessing = ProverPreprocessing::admitted(
            program.bytecode,
            program.image,
            MachineConfig::default(),
            (),
            &Admission::chunk_fixture::<TransparentBits>(configuration, ProgramMode::Public),
            program.entry_pc,
        )
        .unwrap();
        Self {
            preprocessing,
            log_t: TraceExponent::literal::<2>(),
            statement: Statement {
                device: output.device,
                continuation: None,
            },
            facts,
            straddles: output.trace.straddles,
            source: BinaryJoltProgram::from_elf_bytes_with_profile(
                elf,
                configuration.source_profile(),
            ),
            memory: program.memory_config,
        }
    }

    fn builder(&self) -> ChunkBuilder<'_, TransparentBits> {
        ChunkBuilder::new(&self.preprocessing, &self.statement, self.log_t, None, &())
            .unwrap()
            .with_caps(CUT_CAPS)
            .unwrap()
    }

    fn start_scout(
        &self,
        domains: RecordDomains,
        image: &[(u64, u64)],
    ) -> Result<Scout, ChunkingError> {
        let bytecode = self.preprocessing.bytecode();
        Ok(
            SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict).start_scout_with_ram(
                &self.source,
                TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), self.memory),
                domains,
                Some(image),
            )?,
        )
    }

    fn plan(&self) -> Vec<PlannedCut> {
        let mut cuts = Vec::new();
        let _ = self
            .builder()
            .plan_execution(
                |domains, image| self.start_scout(domains, image),
                |_| Ok(()),
                |_, plan| {
                    cuts.push(plan.geometry());
                    Ok(true)
                },
            )
            .unwrap();
        cuts
    }

    fn scout_chunks(&self) -> Vec<ChunkWitness> {
        let actual = expand_chunks(
            self.builder(),
            &SourceTracerBackend::for_bytecode(self.preprocessing.bytecode(), DecodeMode::Strict),
            &self.source,
            TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), self.memory),
            |_| {},
        );
        let mut serial = self
            .builder()
            .with_validated_trace_and_ports(&self.facts, &[], &self.straddles)
            .unwrap();
        serial.queue_ports(&[], &self.straddles).unwrap();
        let serial = serial.collect_chunks(&self.facts).unwrap();
        assert_chunks_match_serial(&actual, &serial.chunks);
        actual
    }

    fn prove(
        &self,
        mut proof_bytes: impl FnMut(&[u8]),
    ) -> (
        ExecutionStatement,
        Vec<ChunkProof>,
        Vec<SnapshotCertificate>,
    ) {
        let backend = BinaryJoltBackend::optimized();
        let (builder, mut sealer) = self.builder().into_prover(&backend).into_parts();
        let mut sealed = Vec::new();
        let _ = builder
            .plan_execution(
                |domains, image| self.start_scout(domains, image),
                |_| Ok(()),
                |assembler, plan| {
                    sealed.push(sealer.prove(assembler.build_planned(plan)?)?);
                    Ok(true)
                },
            )
            .unwrap();
        let verifier = self.preprocessing.verifier();
        let mut certificates = Vec::new();
        let chunks: Vec<_> = sealed
            .into_iter()
            .map(|sealed| {
                let ChunkProof { statement, proof } = sealed.chunk;
                if let Some(certificate) = sealed.certificate {
                    certificates.push(certificate);
                }
                proof_bytes(&proof);
                let reads = ProofReads::capture(|| {
                    verify(VerifyRequest::chunk_bytes(
                        verifier,
                        &statement,
                        &proof,
                        Chunk::default(),
                    ))
                    .map(drop)
                })
                .unwrap();
                reads
                    .replay(&proof, || {
                        Ok(inspect(&proof, verifier, &statement)?.body_offset())
                    })
                    .unwrap();
                ChunkProof { statement, proof }
            })
            .collect();
        let execution = ExecutionStatement {
            statement: self.statement.clone(),
            n_max: chunks.len() as u32,
        };
        compose(
            FlatDecoded::new(verifier, &execution, &chunks, &certificates),
            NoObserver,
        )
        .unwrap();
        (execution, chunks, certificates)
    }

    fn cut(&self, exponents: Option<&[u8]>) -> Result<Vec<(u64, u8)>, ChunkingError> {
        let (mut cutter, _) = ChunkBuilder::new(
            &self.preprocessing,
            &self.statement,
            self.log_t,
            exponents,
            &(),
        )?
        .with_caps(CUT_CAPS)?
        .into_stages();
        cutter.queue_ports(&[], &self.straddles)?;
        let mut cuts = Vec::new();
        let mut end = 0;
        let mut rest = &self.facts[..];
        while !rest.is_empty() {
            let (cut, more) = cutter.extend(rest)?;
            if let Some(cut) = cut {
                end += cut.admitted_rows() as u64;
                cuts.push((end, cut.log_K_ram().unwrap()));
            }
            rest = more;
        }
        let cut = cutter.finish(None)?;
        cuts.push((end + cut.admitted_rows() as u64, cut.log_K_ram().unwrap()));
        Ok(cuts)
    }
}

// keep: (c) a fused store and load at a production cut agree with a byte-array oracle
#[test]
fn straddle_on_each_side_of_a_production_cut() {
    let fixture = Fixture::store_and_load(0, 0);
    let chunks = fixture.scout_chunks();
    let [first, last]: &[_; 2] = chunks.as_slice().try_into().unwrap();
    let first_boundary = first.statement.continuation.as_ref().unwrap();
    let end = first_boundary.t_c().unwrap();
    assert_eq!(end as usize, fixture.straddles[1].cycle);
    assert_eq!(fixture.straddles[0].cycle + 1, end as usize);

    let value = 0x123_u64;
    let mut bytes = [0_u8; 16];
    bytes[7..15].copy_from_slice(&value.to_le_bytes());
    let words = [
        u64::from_le_bytes(bytes[..8].try_into().unwrap()),
        u64::from_le_bytes(bytes[8..].try_into().unwrap()),
    ];
    let start = HIGH_WORD as usize - 1;
    let mut registers = [0; 32];
    registers[3] = value;
    registers[18] =
        fixture.statement.device.memory_layout.get_lowest_address() + 8 * (HIGH_WORD - 1);
    assert_eq!(first.witness.final_registers(), registers);
    assert_eq!(last.witness.initial_registers(), registers);
    registers[4] = u64::from_le_bytes(bytes[7..15].try_into().unwrap());
    assert_eq!(last.witness.final_registers(), registers);
    for chunk in [first, last] {
        assert_eq!(&chunk.witness.final_ram()[start..start + 2], words);
    }

    let mut digest = Sha256::new();
    let (execution, proved, certificates) = fixture.prove(|bytes| digest.update(bytes));
    let exponent = HIGH_WORD.ilog2() as u8 + 1;
    let plan = fixture.plan();
    assert_eq!(
        plan.iter()
            .map(|cut| (cut.end, cut.role, cut.log_K_ram))
            .collect::<Vec<_>>(),
        [
            (end, Role::First, exponent),
            (fixture.facts.len() as u64, Role::Last, exponent)
        ]
    );
    for (expected, actual) in chunks.iter().zip(&proved) {
        assert_eq!(expected.statement, actual.statement);
        assert_eq!(
            expected.witness.layout().log_K_ram(),
            usize::from(
                inspect(
                    &actual.proof,
                    fixture.preprocessing.verifier(),
                    &actual.statement
                )
                .unwrap()
                .log_K_ram()
            )
        );
    }
    assert!(compose(
        FlatDecoded::new(
            fixture.preprocessing.verifier(),
            &execution,
            &proved[..1],
            &certificates[..0]
        ),
        NoObserver
    )
    .is_err());
    writeln!(
        std::io::stderr().lock(),
        "cpu/straddle-cut {}",
        hex::encode(digest.finalize())
    )
    .unwrap();
}

// keep: (c) the outgoing snapshot and next chunk start before either straddling store lane
#[test]
fn cut_immediately_before_straddling_store() {
    let fixture = Fixture::store_and_load(1, 0);
    let chunks = fixture.scout_chunks();
    let [first, last]: &[_; 2] = chunks.as_slice().try_into().unwrap();
    let outgoing = first.statement.continuation.as_ref().unwrap();
    let incoming = last.statement.continuation.as_ref().unwrap();
    let snapshot = first.snapshot_out.as_ref().unwrap();
    assert!(fixture.facts.len() < SEGMENT_ROWS);

    let store_pc = fixture.preprocessing.program().metadata().entry_pc + 4 * INSTRUCTION_BYTES;
    assert_eq!(fixture.straddles[0].cycle, 4);
    assert_eq!(outgoing.t_c(), Some(4));
    assert_eq!(outgoing.pc_out(), Some(store_pc));
    assert_eq!(
        last.statement.continuation.as_ref().unwrap().pc_in(),
        store_pc
    );
    assert_eq!(outgoing.snapshot_out(), Some(&snapshot.identity()));
    assert_eq!(incoming.snapshot_in(), Some(&snapshot.identity()));

    let value = 0x123_u64;
    let mut registers = [0; 32];
    registers[3] = value;
    registers[18] =
        fixture.statement.device.memory_layout.get_lowest_address() + 8 * (HIGH_WORD - 1);
    assert_eq!(outgoing.r_out(), Some(registers.as_slice()));
    assert_eq!(incoming.r_in(), Some(registers.as_slice()));
    assert_eq!(first.witness.final_registers(), registers);
    assert_eq!(last.witness.initial_registers(), registers);

    let start = HIGH_WORD as usize - 1;
    for index in start..start + 2 {
        assert_eq!(
            first.witness.final_ram().get(index).copied().unwrap_or(0),
            0
        );
        assert_eq!(
            snapshot
                .rows()
                .get(index / 4)
                .map_or(0, |row| row[index % 4]),
            0
        );
    }
    assert!(last
        .witness
        .initial_ram()
        .iter()
        .all(|&(word, _)| !(HIGH_WORD - 1..=HIGH_WORD).contains(&word)));

    let mut bytes = [0_u8; 16];
    bytes[7..15].copy_from_slice(&value.to_le_bytes());
    assert_eq!(
        &last.witness.final_ram()[start..start + 2],
        [
            u64::from_le_bytes(bytes[..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..].try_into().unwrap()),
        ]
    );
}

// keep: (c) a nonzero high word controls RAM sizing across an untouched chunk
#[test]
fn untouched_high_word_constrains_a_later_chunk_in_production() {
    let fixture = Fixture::store_and_load(0, 4);
    let chunks = fixture.scout_chunks();
    let [first, middle, last]: &[_; 3] = chunks.as_slice().try_into().unwrap();
    let high = HIGH_WORD as usize;
    assert_eq!(first.witness.final_ram()[high], 1);
    assert_eq!(middle.witness.initial_ram().last(), Some(&(HIGH_WORD, 1)));
    assert_eq!(middle.witness.final_ram()[high], 1);
    assert_eq!(last.witness.initial_ram().last(), Some(&(HIGH_WORD, 1)));
    let expected = HIGH_WORD.ilog2() as u8 + 1;
    let plan = fixture.plan();
    let width = fixture.log_t.cycles() as u64;
    assert_eq!(
        plan.iter()
            .map(|cut| (cut.end, cut.role, cut.log_K_ram))
            .collect::<Vec<_>>(),
        [
            (width, Role::First, expected),
            (2 * width, Role::Middle, expected),
            (fixture.facts.len() as u64, Role::Last, expected),
        ]
    );
    for (cut, chunk) in plan.iter().zip(&chunks) {
        assert_eq!(chunk.witness.layout().log_K_ram(), cut.log_K_ram as usize);
        assert_eq!(
            chunk
                .statement
                .continuation
                .as_ref()
                .map(Continuation::role),
            Some(cut.role)
        );
    }
}

// keep: (e) the joined execution checks the certificate for the current RAM seam
#[test]
fn joined_port_chunks_reject_wrong_seam() {
    let fixture = Fixture::store_and_load(0, 4);
    let (execution, chunks, mut certificates) = fixture.prove(|_| {});
    assert_eq!(certificates.len(), 2);
    certificates.swap(0, 1);
    assert!(matches!(
        compose(
            FlatDecoded::new(
                fixture.preprocessing.verifier(),
                &execution,
                &chunks,
                &certificates
            ),
            NoObserver
        ),
        Err(JoinError::Certificate { cut: 1, .. })
    ));
}

// keep: (e) source port order, geometry, coverage and rows bind before assembly
#[test]
fn chunk_stream_rejects_inconsistent_port_events() {
    let fixture = Fixture::store_and_load(0, 0);
    let [store, load]: &[_; 2] = fixture.straddles.as_slice().try_into().unwrap();
    let scan = |events: &[StraddleCycle]| {
        fixture
            .builder()
            .with_validated_trace_and_ports(&fixture.facts, &[], events)
            .map(drop)
    };
    assert!(
        matches!(
            scan(&[]),
            Err(ChunkingError::MissingStraddle { cycle }) if cycle == store.cycle
        ),
        "a straddle fact was admitted without an event"
    );
    assert!(
        matches!(
            scan(&[load.clone(), store.clone()]),
            Err(ChunkingError::Dimension)
        ),
        "out-of-order port events were admitted"
    );
    assert!(
        matches!(
            scan(&[store.clone(), store.clone(), load.clone()]),
            Err(ChunkingError::Dimension)
        ),
        "duplicate port events were admitted"
    );
    let mut malformed = load.clone();
    malformed.words.pre_words.push(0);
    assert!(
        matches!(scan(&[store.clone(), malformed]), Err(ChunkingError::PortEvent { cycle }) if cycle == load.cycle),
        "oversized port geometry was admitted"
    );
    let mut unrelated = store.clone();
    unrelated.cycle -= 1;
    let unrelated_cycle = unrelated.cycle;
    assert!(
        matches!(scan(&[unrelated, load.clone()]), Err(ChunkingError::PortEvent { cycle }) if cycle == unrelated_cycle),
        "port event matched an unrelated row"
    );
    let mut inconsistent = load.clone();
    inconsistent.pair.offset = 6;
    assert!(
        matches!(scan(&[store.clone(), inconsistent]), Err(ChunkingError::PortEvent { cycle }) if cycle == load.cycle),
        "port event disagreed with the executed row"
    );

    let mut orphan = load.clone();
    orphan.cycle = fixture.facts.len();
    let mut builder = fixture.builder();
    builder
        .queue_ports(&[], &[store.clone(), load.clone(), orphan])
        .unwrap();
    for &fact in &fixture.facts {
        let _ = builder.push(fact).unwrap();
    }
    assert!(
        matches!(builder.finish(), Err(ChunkingError::Dimension)),
        "an orphan port event was admitted on terminal flush"
    );
}

// keep: (e) a supplied straddle must read the latest aligned store across validation blocks
#[test]
fn supplied_trace_checks_preceding_block_store_for_straddle() {
    let fixture = Fixture::program(|lowest| {
        let mut words = Vec::new();
        address(&mut words, lowest + 8 * HIGH_WORD);
        words.extend([
            asm::addi(3, 0, 0x123),
            asm::sd(18, 3, 0),
            asm::addi(3, 0, 0x456),
            asm::sd(18, 3, 0),
            asm::addi(19, 18, 8),
            asm::addi(5, 0, 1024),
            asm::sd(19, 3, 0),
            asm::addi(19, 19, 8),
            asm::addi(5, 5, -1),
            asm::bne(5, 0, -12),
            asm::ld(0, 18, -1),
        ]);
        words
    });
    let [load]: &[_; 1] = fixture.straddles.as_slice().try_into().unwrap();
    assert!(load.cycle >= 1 << 12);
    assert_eq!(load.words.pre_words, [0, 0x456]);
    let _ = fixture
        .builder()
        .with_validated_trace_and_ports(&fixture.facts, &[], &fixture.straddles)
        .unwrap();

    let mut forged = load.clone();
    forged.words.pre_words[1] = 0;
    assert!(matches!(
        fixture
            .builder()
            .with_validated_trace_and_ports(&fixture.facts, &[], &[forged]),
        Err(ChunkingError::PortEvent { cycle }) if cycle == load.cycle
    ));
}

// keep: (e) a supplied straddle must see both a store from an earlier window and a later zero store
#[test]
fn supplied_trace_checks_preceding_window_stores_for_straddle() {
    let fixture = Fixture::program(|lowest| {
        let mut words = Vec::new();
        address(&mut words, lowest + 8 * HIGH_WORD);
        words.extend([
            asm::addi(3, 0, 0x456),
            asm::sd(18, 3, -8),
            // The four-row loop rewrites the upper word for more than one window.
            asm::lui(5, 1 << 6),
            asm::addi(5, 5, 1),
            asm::sd(18, 3, 0),
            asm::addi(0, 0, 0),
            asm::addi(5, 5, -1),
            asm::bne(5, 0, -12),
            asm::sd(18, 0, 0),
            // Separate the final store from the load by more than one block.
            asm::lui(5, 1),
            asm::addi(5, 5, -1),
            asm::bne(5, 0, -4),
            asm::ld(0, 18, -1),
        ]);
        words
    });
    let [load]: &[_; 1] = fixture.straddles.as_slice().try_into().unwrap();
    assert!(load.cycle > 1 << 20);
    assert_eq!(load.words.pre_words, [0x456, 0]);
    let validate = |straddles: &[StraddleCycle]| {
        fixture
            .builder()
            .with_validated_trace_and_ports(&fixture.facts, &[], straddles)
    };
    let _ = validate(&fixture.straddles).unwrap();

    let mut forged = load.clone();
    forged.words.pre_words[1] = 0x456;
    assert!(matches!(
        validate(&[forged]),
        Err(ChunkingError::PortEvent { cycle }) if cycle == load.cycle
    ));
}

// keep: (a) even a discarded load sizes RAM using both words
#[test]
fn straddle_high_word_sets_the_production_ram_exponent() {
    let fixture = Fixture::new();
    let cuts = fixture.cut(None).unwrap();
    let expected = HIGH_WORD.ilog2() as u8 + 1;
    assert_eq!(cuts.len(), 2);
    assert_eq!(cuts[1].1, expected);
    assert!(matches!(
        fixture.cut(Some(&[cuts[0].1, expected - 1])),
        Err(ChunkingError::RamSize { chunk: 1, requested, minimum })
            if requested == expected - 1 && minimum == expected
    ));
}

// keep: (a) proof-free planning and cut production size the same straddle
#[test]
fn census_counts_the_straddle_high_word() {
    let fixture = Fixture::new();
    let planned = fixture.plan();
    let plan: Vec<_> = planned.iter().map(|cut| (cut.end, cut.log_K_ram)).collect();
    assert_eq!(plan, fixture.cut(None).unwrap());
    assert_eq!(plan.last().unwrap().1, HIGH_WORD.ilog2() as u8 + 1);
}

// keep: (a) caller-supplied RAM word indices cannot overflow cut sizing
#[test]
fn straddle_cut_sizes_arbitrary_ram_word_indices_without_panicking() {
    let mut fixture = Fixture::new();
    let mut rng = StdRng::seed_from_u64(41);
    for index in [0, HIGH_WORD - 1, u64::MAX - 1, u64::MAX]
        .into_iter()
        .chain((0..64).map(|_| rng.next_u64()))
    {
        fixture.facts.last_mut().unwrap().ram_word_index = index;
        assert!(matches!(
            fixture.cut(None),
            Ok(_) | Err(ChunkingError::Dimension | ChunkingError::PortEvent { .. })
        ));
    }
}

// keep: (c) a fixed-address straddle in each segment fits the native census.
#[test]
fn straddles_admit_whole_segments() {
    let mut fixture = Fixture::program(|lowest| {
        let mut words = Vec::new();
        address(&mut words, lowest + 8 * (HIGH_WORD - 1) + 7);
        for row in [100, 1100, 2100] {
            words.resize(row, asm::addi(0, 0, 0));
            words.push(asm::ld(0, 18, 0));
        }
        words
    });
    fixture.log_t = TraceExponent::literal::<12>();
    assert_eq!(fixture.straddles.len(), 3);
    let mut seen = Vec::new();
    let _ = fixture
        .builder()
        .plan_execution(
            |domains, image| fixture.start_scout(domains, image),
            |_| Ok(()),
            |_, plan| {
                seen.push((plan.admitted_rows(), plan.boundary_replays()));
                Ok(true)
            },
        )
        .unwrap();
    assert_eq!(seen, [(fixture.facts.len(), 0)]);
}

// keep: (c) the skipped cut supplies the incoming RAM and registers of a verified proof.
#[test]
fn skipped_plan_advances_without_expanding() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use tracing::{span::Attributes, Dispatch, Id, Subscriber};
    use tracing_subscriber::{
        layer::{Context, SubscriberExt},
        registry, Layer,
    };

    struct Count(Arc<AtomicUsize>);
    impl<S: Subscriber> Layer<S> for Count {
        fn on_new_span(&self, attrs: &Attributes<'_>, _: &Id, _: Context<'_, S>) {
            if attrs.metadata().name() == "trace.expand" {
                let _ = self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    let fixture = Fixture::store_and_load(0, 4);
    let backend = BinaryJoltBackend::optimized();
    let (builder, mut sealer) = fixture.builder().into_prover(&backend).into_parts();
    let expansions = Arc::new(AtomicUsize::new(0));
    let dispatch = Dispatch::new(registry().with(Count(expansions.clone())));
    tracing::dispatcher::with_default(&dispatch, || {
        let _ = builder
            .plan_execution(
                |domains, image| fixture.start_scout(domains, image),
                |_| Ok(()),
                |assembler, plan| {
                    if plan.index() == 1 {
                        let witness = assembler.build_planned(plan)?;
                        assert_eq!(witness.witness.initial_ram().last(), Some(&(HIGH_WORD, 1)));
                        let sealed = sealer.prove(witness)?;
                        let _ = verify(VerifyRequest::chunk_bytes(
                            fixture.preprocessing.verifier(),
                            &sealed.chunk.statement,
                            &sealed.chunk.proof,
                            Chunk::default(),
                        ))
                        .unwrap();
                    } else {
                        sealer.skip_planned(assembler.skip_planned(plan)?)?;
                    }
                    Ok(true)
                },
            )
            .unwrap();
    });
    assert_eq!(expansions.load(Ordering::Relaxed), 1);
}

// keep: (e) a late RAM cap refuses its chunk and leaves the earlier proof valid.
#[test]
fn late_ram_cap_keeps_verified_prefix() {
    let fixture = Fixture::new();
    let caps = ChunkCaps {
        log_K_ram: Some(fixture.plan()[0].log_K_ram),
        ..ChunkCaps::default()
    };
    let backend = BinaryJoltBackend::optimized();
    let (builder, mut sealer) = fixture
        .builder()
        .with_caps(caps)
        .unwrap()
        .into_prover(&backend)
        .into_parts();
    let mut proved = 0;
    let result = builder.plan_execution(
        |domains, image| fixture.start_scout(domains, image),
        |_| Ok(()),
        |assembler, plan| {
            let sealed = sealer.prove(assembler.build_planned(plan)?)?;
            let _ = verify(VerifyRequest::chunk_bytes(
                fixture.preprocessing.verifier(),
                &sealed.chunk.statement,
                &sealed.chunk.proof,
                Chunk::default(),
            ))
            .unwrap();
            assert_eq!(
                sealed.chunk.statement.continuation.as_ref().unwrap().role(),
                Role::First
            );
            proved += 1;
            Ok(true)
        },
    );
    assert!(matches!(
        result,
        Err(ChunkingError::Capacity(CapacityError::Resource(
            "log_K_ram"
        )))
    ));
    assert_eq!(proved, 1);
}

// keep: (e) the source refuses an unadmitted straddle after the earlier cut proves.
#[test]
fn refused_straddle_keeps_verified_prefix() {
    use binary_jolt_isa::SourceTraceError;
    use binary_jolt_tracer::segment::SegmentError;

    let fixture = Fixture::new();
    let bytecode = fixture.preprocessing.bytecode();
    let backend = BinaryJoltBackend::optimized();
    let (builder, mut sealer) = fixture.builder().into_prover(&backend).into_parts();
    let mut proved = 0;
    let result = builder.plan_execution(
        |domains, image| {
            Ok(
                SourceTracerBackend::for_bytecode(bytecode, DecodeMode::Strict)
                    .with_misaligned_accesses(false)
                    .start_scout_with_ram(
                        &fixture.source,
                        TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), fixture.memory),
                        domains,
                        Some(image),
                    )?,
            )
        },
        |_| Ok(()),
        |assembler, plan| {
            let sealed = sealer.prove(assembler.build_planned(plan)?)?;
            let _ = verify(VerifyRequest::chunk_bytes(
                fixture.preprocessing.verifier(),
                &sealed.chunk.statement,
                &sealed.chunk.proof,
                Chunk::default(),
            ))
            .unwrap();
            proved += 1;
            Ok(true)
        },
    );
    assert!(matches!(
        result,
        Err(ChunkingError::Source(SegmentError::Step(
            SourceTraceError::MisalignedAccess { .. }
        )))
    ));
    assert_eq!(proved, 1);
}

// keep: (e) a success halt cannot finish a chunk whose statement expects a panic.
#[test]
fn census_cutter_refuses_the_wrong_halt() {
    let mut fixture = Fixture::program(|_| vec![asm::addi(0, 0, 0); 5]);
    fixture.statement.device.panic = true;
    let mut ends = Vec::new();
    let result = fixture.builder().plan_execution(
        |domains, image| fixture.start_scout(domains, image),
        |_| Ok(()),
        |_, plan| {
            ends.push(plan.geometry().end);
            Ok(true)
        },
    );
    assert!(matches!(result, Err(ChunkingError::Stall)));
    assert_eq!(ends, [4]);
}

// keep: (c) a store's access and resulting occupancy govern the two sides of an interior cut.
#[test]
fn zero_and_nonzero_stores_on_both_sides_of_a_cut() {
    for (row, value) in [(3, 0), (3, 1), (4, 0), (4, 1)] {
        let fixture = Fixture::program(|lowest| {
            let mut words = Vec::new();
            address(&mut words, lowest + 8 * HIGH_WORD);
            words.push(asm::addi(3, 0, value));
            words.resize(row, asm::addi(0, 0, 0));
            words.push(asm::sd(18, 3, 0));
            words.resize(12, asm::addi(0, 0, 0));
            words
        });
        let plan = fixture.plan();
        let width = HIGH_WORD.ilog2() as u8 + 1;
        for (index, cut) in plan.iter().enumerate() {
            let store_chunk = row / 4;
            let reaches_high_word = index == store_chunk || (value == 1 && index > store_chunk);
            assert_eq!(
                cut.log_K_ram >= width,
                reaches_high_word,
                "store at {row}, value {value}, chunk {index}"
            );
        }
        let chunks = fixture.scout_chunks();
        let incoming = chunks[1]
            .witness
            .initial_ram()
            .iter()
            .find(|(word, _)| *word == HIGH_WORD);
        assert_eq!(
            incoming.copied(),
            (row == 3 && value == 1).then_some((HIGH_WORD, 1))
        );
    }
}
