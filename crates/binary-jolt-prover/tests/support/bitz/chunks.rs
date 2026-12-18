//! Chunk runs of integer guests, proved, checked against the native witness and joined.
use binary_jolt_arith::{integer::MOpcode, Configuration, CycleFacts, TraceExponent};
use binary_jolt_isa::{DecodeMode, PortCall, PortCycle};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{
        chunk_execution_with_ports, ChunkBuilder, ChunkWitness, ChunkWitnesses, ChunkingError,
    },
    prover::{prove, wire_log, ProverPreprocessing},
    test_programs::asm,
};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_tracer::{BinaryJoltProgram, SourceTracerBackend};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    bitz::piop::RecordCounts,
    continuation::Continuation,
    error::BinaryJoltVerifierError,
    join::{compose, ChunkProof, ExecutionStatement, FlatDecoded, JoinError, NoObserver},
    key::ProgramKey,
    program::{MachineConfig, ProgramMode},
    proof::{inspect, inspect_checked, staged_integer_wire_bound, Header},
    snapshot::SnapshotCertificate,
    statement::{CheckedInputs, Statement},
    transcript::Identity,
    verifier::{verify, Chunk, VerifiedChunk, VerifyRequest},
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::execution::TraceInputs;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use super::{
    certify,
    guest::{finish, instruction, operands},
    mode_tag,
};
use crate::{
    segment_columns::{assert_chunks_match_serial, expand_chunks},
    segment_replay::trace_adapt,
};

pub struct Fixture {
    pub preprocessing: ProverPreprocessing<WhirBits>,
    pub log_t: TraceExponent,
    pub statement: Statement,
    pub facts: Vec<CycleFacts>,
    pub ports: Vec<PortCycle>,
    source: BinaryJoltProgram,
    memory: MemoryConfig,
}

pub struct Run {
    pub chunks: Vec<ChunkProof>,
    pub logs: Vec<Vec<Item>>,
    pub certificates: Vec<SnapshotCertificate>,
    pub receipts: Vec<VerifiedChunk>,
}

impl Fixture {
    pub fn new(words: &[u32], configuration: Configuration, mode: ProgramMode, log_t: u8) -> Self {
        let row = rows::fixture(configuration, mode_tag(mode)).unwrap();
        Self::with_row(words, mode, log_t, &row)
    }

    pub fn with_row(
        words: &[u32],
        mode: ProgramMode,
        log_t: u8,
        row: &RegistrationDescriptor,
    ) -> Self {
        let memory = MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 256,
            heap_size: 0x4000,
            program_size: None,
        };
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        Self::trace(&elf, &[], memory, mode, log_t, row)
    }

    /// Preprocesses `elf` under `row` and traces it up to its first stall cycle.
    pub fn trace(
        elf: &[u8],
        input: &[u8],
        memory: MemoryConfig,
        mode: ProgramMode,
        log_t: u8,
        row: &RegistrationDescriptor,
    ) -> Self {
        let configuration = row.fields().configuration;
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let mut program =
            preprocess_with_configuration(elf, memory, DecodeMode::Strict, configuration).unwrap();
        if configuration.ap() {
            program.bytecode = program.bytecode.with_continuations().unwrap();
        }
        let preprocessing = ProverPreprocessing::<WhirBits>::new_descriptor(
            program.bytecode,
            program.image,
            MachineConfig {
                program: mode,
                ..MachineConfig::default()
            },
            (),
            row.digest(),
            &admission,
            program.entry_pc,
        )
        .unwrap_or_else(|error| panic!("{configuration}, {mode:?}, log T {log_t}: {error:?}"));
        if let Some(key) = preprocessing.verifier().key() {
            let decoded = ProgramKey::<WhirBits>::from_bytes_descriptor(
                &(),
                row.digest(),
                &key.to_bytes(),
                &admission,
            )
            .unwrap();
            assert_eq!(decoded.digest(), key.digest());
            assert_eq!(decoded.metadata(), key.metadata());
        }
        let metadata = preprocessing.verifier().program().metadata();
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        let size = program.memory_config.program_size.unwrap_or(0);
        let memory = MemoryConfig {
            program_size: Some(size.max(8 * (image_end - ram_start))),
            ..program.memory_config
        };
        let output = trace_adapt(
            elf,
            input,
            &memory,
            DecodeMode::Strict,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )
        .unwrap();
        assert!(!output.device.panic);
        let mut facts = output.trace.facts;
        let stall = *facts.last().unwrap();
        let real = facts
            .iter()
            .rposition(|fact| fact.bytecode_index != stall.bytecode_index)
            .map_or(0, |index| index + 1);
        assert!(facts[real..].iter().all(|fact| {
            fact.next_pc == stall.next_pc
                && fact.rd_pre_value == fact.rd_post_value
                && fact.ram_pre_value == fact.ram_post_value
        }));
        facts.truncate(real + 1);
        Self {
            preprocessing,
            log_t: TraceExponent::try_from(u64::from(log_t)).unwrap(),
            statement: Statement {
                device: output.device,
                continuation: None,
            },
            facts,
            ports: output.trace.ports,
            source: BinaryJoltProgram::from_elf_bytes_with_profile(
                elf.to_vec(),
                configuration.source_profile(),
            ),
            memory,
        }
    }

    pub fn witnesses(&self) -> ChunkWitnesses {
        self.witnesses_with(self.log_t, &self.ports).unwrap()
    }

    pub fn witnesses_with(
        &self,
        log_t: TraceExponent,
        ports: &[PortCycle],
    ) -> Result<ChunkWitnesses, ChunkingError> {
        chunk_execution_with_ports(
            &self.preprocessing,
            &self.statement,
            log_t,
            &self.facts,
            ports,
            None,
            &self.preprocessing.registered_parameters().unwrap(),
        )
    }

    /// The chunks that the emulator's snapshots expand to, which must equal `serial`.
    pub fn assert_expansion(&self, serial: &ChunkWitnesses) -> Vec<ChunkWitness> {
        let parameters = self.preprocessing.registered_parameters().unwrap();
        let builder = ChunkBuilder::new(
            &self.preprocessing,
            &self.statement,
            self.log_t,
            None,
            &parameters,
        );
        let actual = expand_chunks(
            builder.unwrap(),
            &SourceTracerBackend::for_bytecode(self.preprocessing.bytecode(), DecodeMode::Strict),
            &self.source,
            TraceInputs::new(
                self.statement.device.inputs.clone(),
                Vec::new(),
                Vec::new(),
                self.memory,
            ),
            |_| {},
        );
        assert_chunks_match_serial(&actual, &serial.chunks);
        actual
    }

    pub fn verify(
        &self,
        statement: &Statement,
        proof: &[u8],
    ) -> Result<VerifiedChunk, BinaryJoltVerifierError> {
        verify(VerifyRequest::chunk_bytes(
            self.preprocessing.verifier(),
            statement,
            proof,
            Chunk::default(),
        ))
    }

    pub fn header<'a>(&'a self, chunk: &'a ChunkProof) -> Header<'a> {
        let verifier = self.preprocessing.verifier();
        inspect(&chunk.proof, verifier, &chunk.statement).unwrap()
    }

    pub fn checked<'a>(&'a self, chunk: &'a ChunkProof) -> CheckedInputs<'a, WhirBits> {
        let verifier = self.preprocessing.verifier();
        inspect_checked(&chunk.proof, verifier, &chunk.statement).unwrap()
    }

    pub fn counts(&self, chunk: &ChunkProof) -> RecordCounts {
        self.header(chunk).counts().unwrap().integer_counts
    }

    pub fn has_keccak(&self, chunk: &ChunkProof) -> bool {
        !self.checked(chunk).families().keccak_ports().is_empty()
    }

    pub fn has_binary(&self, chunk: &ChunkProof) -> bool {
        !self.checked(chunk).families().binary().is_empty()
    }

    pub fn execution(&self, n_max: usize) -> ExecutionStatement {
        ExecutionStatement {
            statement: self.statement.clone(),
            n_max: n_max as u32,
        }
    }

    /// Proves every chunk of the execution, after checking the emulator's expansion.
    pub fn prove(&self) -> Run {
        let prepared = self.witnesses();
        drop(self.assert_expansion(&prepared));
        self.prove_chunks(prepared)
    }

    pub fn prove_chunks(&self, prepared: ChunkWitnesses) -> Run {
        let mut run = Run {
            chunks: Vec::new(),
            logs: Vec::new(),
            certificates: Vec::new(),
            receipts: Vec::new(),
        };
        let mut consumed = 0;
        for ChunkWitness {
            statement, witness, ..
        } in prepared.chunks
        {
            let continuation = statement.continuation.as_ref();
            let real = continuation
                .and_then(Continuation::t_c)
                .map_or(self.facts.len() - consumed, |count| count as usize);
            let (proof, mut logs) = wire_log::capture(|| {
                prove(
                    &self.preprocessing,
                    &statement,
                    &witness,
                    &BinaryJoltBackend::optimized(),
                )
                .unwrap()
            });
            let log = logs.pop().unwrap();
            let chunk = ChunkProof { statement, proof };
            assert_eq!(
                self.has_keccak(&chunk),
                self.ports.iter().any(|call| {
                    (consumed..consumed + real).contains(&call.cycle)
                        && matches!(call.call, PortCall::Keccak(_))
                })
            );
            if !self.preprocessing.bytecode().configuration().xbigint() {
                let records = witness.integer_records().unwrap();
                for opcode in MOpcode::ALL {
                    let mut cycles = records.cycles(opcode).iter();
                    assert!(cycles.all(|&cycle| (cycle as usize) < real));
                }
                let expected = records.counts().map(|count| count as u64);
                assert_eq!(self.counts(&chunk), expected);
                self.check_integer_wire(&chunk, &log);
            }
            run.receipts
                .push(self.verify(&chunk.statement, &chunk.proof).unwrap());
            run.chunks.push(chunk);
            run.logs.push(log);
            consumed += real;
        }
        assert_eq!(consumed, self.facts.len());
        let verifier = self.preprocessing.verifier();
        let parameters = self.header(&run.chunks[0]).parameter_set();
        assert!(run
            .chunks
            .iter()
            .all(|chunk| self.header(chunk).parameter_set() == parameters));
        run.certificates = certify(
            prepared.snapshots,
            &run.receipts,
            Identity::from_preprocessing(verifier, parameters),
            verifier.snapshot_key_digest(),
        );
        run.join(self).unwrap();
        run
    }

    /// The optional BitZ sections follow the plan, and the cut preflight bounds the proof.
    fn check_integer_wire(&self, chunk: &ChunkProof, log: &[Item]) {
        let checked = self.checked(chunk);
        let selected = checked.prepared_integer().unwrap().plan();
        let sends = |label| log.iter().any(|item| item.label == label);
        assert_eq!(sends("integer.piop.claims"), selected.is_some());
        if let Some(selected) = selected {
            assert_eq!(sends("bitz.auxiliary"), selected.schedule.aux.is_some());
        }
        let row = self.preprocessing.verifier().registration().unwrap();
        let bound = staged_integer_wire_bound::<WhirBits>(
            row.unwrap(),
            checked.program_shape(),
            checked.families(),
            checked.role(),
            self.header(chunk).parameter_set(),
        )
        .unwrap();
        let size = chunk.proof.len() as u64;
        assert!(size <= bound, "{size} > {bound}");
    }
}

impl Run {
    pub fn join(&self, fixture: &Fixture) -> Result<(), JoinError> {
        self.join_as(fixture, &fixture.execution(self.chunks.len()))
    }

    pub fn join_as(
        &self,
        fixture: &Fixture,
        execution: &ExecutionStatement,
    ) -> Result<(), JoinError> {
        compose(
            FlatDecoded::new(
                fixture.preprocessing.verifier(),
                execution,
                &self.chunks,
                &self.certificates,
            ),
            NoObserver,
        )
    }
}

/// Loads a RAM address into `register`.
pub fn address(words: &mut Vec<u32>, register: u8, value: u64) {
    let upper = (value + 0x800) & !0xfff;
    words.extend([
        asm::lui(register, (upper as u32 as i32) >> 12),
        asm::slli(register, register, 32),
        asm::srli(register, register, 32),
        asm::addi(register, register, (value as i64 - upper as i64) as i32),
    ]);
}

/// One MUL in each of three `2^5`-cycle chunks.
pub fn one_record_per_chunk() -> Vec<u32> {
    let mut words = operands(3, 5);
    let record = instruction(MOpcode::MUL, 16);
    words.push(record);
    for boundary in [32, 64] {
        words.resize(boundary, asm::addi(0, 0, 0));
        words.push(record);
    }
    finish(&mut words, 16);
    words
}
