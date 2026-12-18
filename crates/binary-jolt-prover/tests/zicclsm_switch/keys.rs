use crate::asm;
use crate::forged::ForgedBackend;
use binary_jolt_arith::{
    family::capacity::{RecordEntries, RecordEntry, RecordType},
    Addon, Configuration, FamilyKind, TraceExponent,
};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::prover::wire_log;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    error::BinaryJoltProverError,
    optimized::source::SourcePreparation,
    plane::BinaryJoltWitness,
    prover::{prove, prove_admitted_in, prove_with_transcript, ProverPreprocessing},
    test_programs::{program_fixture_under, Program},
};
use binary_jolt_trace::{preprocess_with_configuration, trace_adapt, Execution};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_transcript::RegrindingTranscript;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::public::routes::without_straddle_control_for_test;
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    error::BinaryJoltVerifierError,
    program::{MachineConfig, ProgramMode},
    proof::{inspect, inspect_checked, stream::ProofReads, Header},
    statement::{CheckedInputs, Statement},
    transcript::RecordedTranscript,
    verifier::{read_router, replay_bytes, verify, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_transcript::{Encoding, TranscriptEvent};
use std::ops::Range;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

pub(super) const ZICCLSM: Configuration = Configuration::RV64I.with(Addon::Zicclsm);
pub(super) const MODES: [ProgramMode; 2] = [ProgramMode::Public, ProgramMode::Committed];
pub(super) const HEAP: u64 = 0x1000;
pub(super) const M: [u64; 2] = [0x8877_6655_4433_2211, 0xffee_ddcc_bbaa_9988];
pub(super) const RD_PRE: u64 = 0x5a5a_0f0f_3c3c_9696;
pub(super) const DATA: u64 = 0x0123_4567_89ab_cdef;

pub(super) fn memory(output_bytes: u64) -> MemoryConfig {
    MemoryConfig {
        max_input_size: 32,
        max_output_size: output_bytes,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 0x4000,
        program_size: None,
    }
}

pub(super) fn input() -> Vec<u8> {
    [M[0], M[1], RD_PRE, DATA]
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect()
}

/// Loads the input words into x5, x6, x8 and x3. x9 points to entry + 0x1000.
pub(super) fn setup(memory: &MemoryConfig) -> Vec<u32> {
    let io = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..*memory
    })
    .unwrap();
    let input_offset = (io.input_start as i64 - RAM_START_ADDRESS as i64 - HEAP as i64) as i32;
    let pages = (input_offset + 0x800) >> 12;
    vec![
        asm::auipc(9, 1),
        asm::lui(4, pages),
        asm::add(4, 4, 9),
        asm::addi(4, 4, input_offset - (pages << 12)),
        asm::ld(5, 4, 0),
        asm::ld(6, 4, 8),
        asm::ld(8, 4, 16),
        asm::ld(3, 4, 24),
    ]
}

pub(super) type TestedTrace = Traced<TransparentBits>;

pub(super) struct Traced<S: BitsCommitmentProver> {
    pub(super) preprocessing: ProverPreprocessing<S>,
    pub(super) statement: Statement,
    pub(super) execution: Execution,
    pub(super) ram_exponent: u8,
}

impl<S: BitsCommitmentProver<ProverSetup = (), VerifierSetup = ()>> Traced<S> {
    pub(super) fn single(
        words: &[u32],
        configuration: Configuration,
        mode: ProgramMode,
        memory: MemoryConfig,
        input: &[u8],
    ) -> Self {
        Self::under(
            words,
            configuration,
            mode,
            memory,
            input,
            &Admission::fixture::<S>(configuration, mode),
        )
    }

    pub(super) fn under(
        words: &[u32],
        configuration: Configuration,
        mode: ProgramMode,
        memory: MemoryConfig,
        input: &[u8],
        admission: &Admission,
    ) -> Self {
        let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
        let program =
            preprocess_with_configuration(&elf, memory, DecodeMode::Strict, configuration).unwrap();
        let bytecode = program.bytecode;
        let config = MachineConfig {
            program: mode,
            ..MachineConfig::default()
        };
        let preprocessing = ProverPreprocessing::<S>::admitted(
            bytecode,
            program.image,
            config,
            (),
            admission,
            program.entry_pc,
        )
        .unwrap();
        let metadata = preprocessing.verifier().program().metadata();
        let image_end = metadata.image_start + (1_u64 << metadata.geometry.log_image_words());
        let ram_start = (RAM_START_ADDRESS - metadata.lowest_address) / 8;
        let memory = MemoryConfig {
            program_size: Some(
                program
                    .memory_config
                    .program_size
                    .unwrap()
                    .max(8 * (image_end - ram_start)),
            ),
            ..program.memory_config
        };
        let output = trace_adapt(
            &elf,
            input,
            &memory,
            DecodeMode::Strict,
            preprocessing.bytecode(),
            &preprocessing.image(),
            program.entry_pc,
        )
        .unwrap();
        assert!(!output.device.panic);
        let statement = Statement {
            continuation: None,
            device: output.device,
        };
        let ram_exponent = output
            .trace
            .log_K_ram
            .max((image_end - 1).bit_width() as u8);
        Self {
            preprocessing,
            statement,
            execution: output.trace,
            ram_exponent,
        }
    }

    pub(super) fn witness_at(
        &self,
        exponent: u8,
    ) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        self.witness_with_straddles(exponent, self.execution.straddles.len())
    }

    fn witness_with_straddles(
        &self,
        exponent: u8,
        recorded_straddles: usize,
    ) -> Result<BinaryJoltWitness, BinaryJoltProverError> {
        let checked = CheckedInputs::of_statement(
            &self.preprocessing,
            &self.statement,
            TraceExponent::try_from(u64::from(self.execution.log_T())).unwrap(),
            exponent,
            self.execution.final_pc(),
        )?;
        BinaryJoltWitness::from_facts_with_ports(
            checked.layout().clone(),
            self.preprocessing.shared_bytecode().clone(),
            &self.execution.facts,
            self.preprocessing.initial_ram(&checked),
            &self.statement.device.memory_layout,
            &self.execution.ports,
            &self.execution.straddles[..recorded_straddles],
        )
    }

    pub(super) fn witness(&self) -> BinaryJoltWitness {
        self.witness_at(self.ram_exponent).unwrap()
    }

    pub(super) fn prove(&self) -> Result<Vec<u8>, BinaryJoltProverError> {
        self.prove_on(&self.witness(), &BinaryJoltBackend::optimized())
    }

    pub(super) fn prove_on(
        &self,
        witness: &BinaryJoltWitness,
        backend: &BinaryJoltBackend,
    ) -> Result<Vec<u8>, BinaryJoltProverError> {
        prove(&self.preprocessing, &self.statement, witness, backend)
    }

    pub(super) fn verify(&self, proof: &[u8]) -> Result<(), BinaryJoltVerifierError> {
        verify(VerifyRequest::bytes(
            self.preprocessing.verifier(),
            &self.statement,
            proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    }

    pub(super) fn header<'a>(&self, proof: &'a [u8]) -> Header<'a> {
        inspect(proof, self.preprocessing.verifier(), &self.statement).unwrap()
    }

    fn round_trip(&self, proof: &[u8]) {
        let reads = ProofReads::capture(|| self.verify(proof)).unwrap();
        reads
            .replay(proof, || Ok(self.header(proof).body_offset()))
            .unwrap();
    }
}

fn capture<R>(prove: impl FnOnce() -> R) -> (R, Vec<Item>) {
    let (result, logs) = wire_log::capture(prove);
    let [items] = logs.try_into().unwrap();
    (result, items)
}

fn router(items: &[Item], kind: &'static str) -> Vec<Range<usize>> {
    items
        .iter()
        .filter(|i| i.label == "router.cycles" && i.kind == kind)
        .map(|i| i.range.clone())
        .collect()
}

/// Contained misaligned accesses. Every access stays inside one RAM word.
fn contained() -> [u32; 7] {
    [
        asm::auipc(18, 1),
        asm::addi(19, 0, 7),
        asm::sd(18, 19, 0),
        asm::lh(20, 18, 3),
        asm::sw(18, 19, 2),
        asm::lwu(21, 18, 1),
        asm::jolt_success(),
    ]
}

fn straddle_capacities(header: &Header<'_>) -> [u32; 2] {
    [FamilyKind::StraddleLoad, FamilyKind::StraddleStore]
        .map(|kind| header.records().family_capacity(kind).try_into().unwrap())
}

fn occupancy(load: bool, store: bool, memory: &MemoryConfig) -> Vec<u32> {
    let mut words = setup(memory);
    words.extend([asm::sd(9, 5, 0), asm::sd(9, 6, 8), asm::addi(1, 8, 0)]);
    if load {
        words.push(asm::ld(1, 9, 7));
    }
    if store {
        words.push(asm::sd(9, 3, 7));
    }
    words.push(asm::jolt_success());
    words
}

// keep: (d) only the native memory router absorbs the load increment
#[test]
fn occupied_straddle_load_absorbs_inc_once() {
    let memory = memory(8);
    let words = occupancy(true, true, &memory);
    let trace = TestedTrace::single(&words, ZICCLSM, ProgramMode::Public, memory, &input());
    let ((proof, recorded), items) = capture(|| {
        prove_with_transcript::<_, RecordedTranscript>(
            &trace.preprocessing,
            &trace.statement,
            &trace.witness(),
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let header = trace.header(&proof);
    let checked =
        inspect_checked(&proof, trace.preprocessing.verifier(), &trace.statement).unwrap();
    let values = read_router::<_, RecordedTranscript>(&checked, &header, None, &[])
        .unwrap()
        .read_cycles(&checked)
        .unwrap()
        .values;
    let straddle = values.straddle.as_ref().unwrap();
    let [code, address] = straddle.cells.unwrap();
    let [load, store] = straddle.families.map(Option::unwrap);
    let inc = values.inc.unwrap();
    let inputs = [load.link, store.link]
        .map(|value| TranscriptEvent::Absorb(value.encode().as_ref().to_vec()));
    let outputs = router(&items, "output")
        .into_iter()
        .map(|range| TranscriptEvent::Absorb(proof[range].to_vec()))
        .collect::<Vec<_>>();
    let tail = [code, address, load.weight, store.weight]
        .map(|value| TranscriptEvent::Absorb(value.encode().as_ref().to_vec()));
    assert!(outputs.ends_with(&tail));
    let native_inc = TranscriptEvent::Absorb(inc.encode().as_ref().to_vec());
    assert_eq!(
        outputs.iter().filter(|event| **event == native_inc).count(),
        1
    );
    let events = recorded.events();
    let first = events
        .windows(inputs.len())
        .position(|w| w == inputs)
        .unwrap();
    let end = events
        .windows(outputs.len())
        .position(|w| w == outputs)
        .unwrap()
        + outputs.len();
    assert!(first + inputs.len() < end - outputs.len());
    assert!(!matches!(&events[end], TranscriptEvent::Absorb(bytes) if bytes.len() == 16));
    verify(VerifyRequest::bytes(
        trace.preprocessing.verifier(),
        &trace.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
}

// keep: (a) both straddle families prove and share a proof format across prover tiers
#[test]
fn zicclsm_only_key_proves_and_verifies_with_straddles() {
    let memory = memory(8);
    let words = occupancy(true, true, &memory);
    for mode in MODES {
        let trace = Traced::<WhirBits>::single(&words, ZICCLSM, mode, memory, &input());
        let witness = trace.witness();
        assert_eq!(witness.final_registers()[1], 0xeedd_ccbb_aa99_8888);
        let heap = trace
            .statement
            .device
            .memory_layout
            .remapped_word_address(trace.preprocessing.program().metadata().entry_pc + HEAP)
            .unwrap() as usize;
        assert_eq!(
            &witness.final_ram()[heap..heap + 2],
            &[0xef77_6655_4433_2211, 0xff01_2345_6789_abcd]
        );
        let optimized = trace
            .prove_on(&witness, &BinaryJoltBackend::optimized())
            .unwrap();
        assert_eq!(straddle_capacities(&trace.header(&optimized)), [1, 1]);
        trace.round_trip(&optimized);
    }
}

// keep: (a) a Zicclsm key whose trace has no straddle proves with both families empty
#[test]
fn zero_occupancy_zicclsm_key_proves_and_verifies() {
    for mode in MODES {
        let trace = TestedTrace::single(&contained(), ZICCLSM, mode, memory(8), &[]);
        let proof = trace.prove().unwrap();
        assert_eq!(trace.header(&proof).records().iter().len(), 0);
        assert!(
            inspect_checked(&proof, trace.preprocessing.verifier(), &trace.statement)
                .unwrap()
                .port_families()
                .is_empty()
        );
        assert_ne!(proof.len(), 0);
        trace.round_trip(&proof);
    }
}

// keep: (d) the public codec omits empty families even when several are configured
#[test]
fn all_empty_zicclsm_zbc_proof_round_trips_through_the_public_codec() {
    let configuration = ZICCLSM.with(Addon::Zbc);
    let (statement, preprocessing, witness) =
        program_fixture_under(Program::Separating, 8, ProgramMode::Public, configuration);
    let key = preprocessing.verifier();
    let proof = prove(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    assert_eq!(
        inspect(&proof, key, &statement)
            .unwrap()
            .records()
            .iter()
            .len(),
        0
    );
    assert_ne!(proof.len(), 0);
    verify(VerifyRequest::bytes(
        key,
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
}

// keep: (b) a straddle port longer than the bytecode keeps the native dimension in the configuration encoder
#[test]
fn straddle_port_longer_than_bytecode_encodes_under_the_configuration() {
    let memory = memory(8);
    let mut words = setup(&memory);
    words.extend([
        asm::sd(9, 5, 0),
        asm::sd(9, 6, 8),
        asm::addi(10, 0, 1024),
        asm::ld(1, 9, 7),
        asm::addi(10, 10, -1),
        asm::bne(10, 0, -8),
        asm::jolt_success(),
    ]);
    let trace = TestedTrace::single(&words, ZICCLSM, ProgramMode::Public, memory, &input());
    let (proof, items) = capture(|| trace.prove().unwrap());
    let key = trace.preprocessing.verifier();
    let shape = key.program().shape();
    let checked = inspect_checked(&proof, key, &trace.statement).unwrap();
    assert!(checked.families().binary().is_empty() && checked.families().keccak_ports().is_empty());
    assert!(
        items
            .iter()
            .filter(|i| i.label == "memory.bytecode" && i.kind == "fields")
            .count()
            > shape.log_K_bytecode()
    );
    assert_ne!(proof.len(), 0);
    trace.round_trip(&proof);
}

// keep: (a) either straddle family can be empty while the other proves
#[test]
fn loads_only_and_stores_only_keys_prove_and_verify() {
    let memory = memory(8);
    for mode in MODES {
        for (load, store) in [(true, false), (false, true)] {
            let trace = TestedTrace::single(
                &occupancy(load, store, &memory),
                ZICCLSM,
                mode,
                memory,
                &input(),
            );
            let proof = trace.prove().unwrap();
            assert_eq!(
                straddle_capacities(&trace.header(&proof)),
                [u32::from(load), u32::from(store)]
            );
            trace.round_trip(&proof);
        }
    }
}

// keep: (e) the last gather and slot multipliers share one protected squeeze
#[test]
fn straddle_gather_prices_the_physical_slot_mix() {
    use binary_jolt_verifier::test_utils::grind_audit::{check_phase_table, record, PhaseLoss};

    let memory = memory(8);
    for (load, store) in [(true, false), (false, true), (true, true)] {
        let trace = Traced::<WhirBits>::single(
            &occupancy(load, store, &memory),
            ZICCLSM,
            ProgramMode::Committed,
            memory,
            &input(),
        );
        let proof = trace.prove().unwrap();
        let key = trace.preprocessing.verifier();
        let phases = record(key, &trace.statement, &proof).unwrap();
        let compared = check_phase_table(key, &trace.statement, &proof, &phases).unwrap();
        assert!(compared >= 2 * (usize::from(load) + usize::from(store)));
        let mut gathers = phases.iter().filter(|p| p.name == "StraddleGather");
        if load && store {
            let first = gathers.next().unwrap();
            assert_eq!((first.squeeze.coordinates, first.bits), (3, 0));
            assert!(matches!(&first.loss, PhaseLoss::Algebraic { price } if price.loss == 1));
        }
        let last = gathers.next().unwrap();
        assert_eq!((last.squeeze.coordinates, last.bits), (7, 1));
        assert!(matches!(&last.loss, PhaseLoss::Algebraic { price } if price.loss == 2));
        assert!(gathers.next().is_none());
    }
}

// keep: (d) a Bigint envelope carries occupied RAM-port fields through the public codec
#[test]
fn load_only_straddle_under_xbigint_key_round_trips_through_the_public_codec() {
    let configuration = ZICCLSM
        .with(Addon::M)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let memory = memory(8);
    let trace = Traced::<WhirBits>::single(
        &occupancy(true, false, &memory),
        configuration,
        ProgramMode::Public,
        memory,
        &input(),
    );
    assert_eq!(trace.execution.ports.len(), 0);
    assert_eq!(trace.execution.straddles.len(), 1);
    let proof = trace.prove().unwrap();
    trace.round_trip(&proof);
}

// keep: (a) straddles, Keccak and Xbigint use one production port proof
#[test]
fn mixed_zicclsm_keccak_xbigint_key_proves_and_verifies() {
    let configuration = ZICCLSM
        .with(Addon::M)
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let memory = memory(8);
    let mut words = occupancy(true, true, &memory);
    assert_eq!(words.pop(), Some(asm::jolt_success()));
    words.extend([
        asm::addi(10, 9, 256),
        asm::addi(11, 10, 256),
        asm::addi(12, 10, 512),
        0xc200_000b, // KECCAK_F
        0xc400_000b, // MULMOD
        asm::jolt_success(),
    ]);
    for mode in MODES {
        let trace = Traced::<WhirBits>::single(&words, configuration, mode, memory, &input());
        assert_eq!(trace.execution.ports.len(), 2);
        assert_eq!(trace.execution.straddles.len(), 2);
        let proof = trace.prove().unwrap();
        assert_eq!(straddle_capacities(&trace.header(&proof)), [1, 1]);
        trace.round_trip(&proof);
    }
}

// keep: (e) the outer zero-check rejects an omitted record in an occupied family
#[test]
fn missing_straddle_record_is_rejected_end_to_end() {
    let memory = memory(8);
    let mut words = occupancy(false, false, &memory);
    assert_eq!(words.pop(), Some(asm::jolt_success()));
    words.extend([asm::ld(1, 9, 7); 4]);
    words.push(asm::jolt_success());
    for mode in MODES {
        let trace = TestedTrace::single(&words, ZICCLSM, mode, memory, &input());
        let honest = trace.prove().unwrap();
        trace.verify(&honest).unwrap();
        assert_eq!(straddle_capacities(&trace.header(&honest)), [4, 0]);
        assert_eq!(trace.execution.straddles.len(), 4);
        let key = trace.preprocessing.verifier();
        let capacities = [4, 0];
        let witness = trace.witness_with_straddles(trace.ram_exponent, 3).unwrap();
        let forged = ForgedBackend::outer();
        trace.preprocessing.registered_parameters().unwrap();
        let _ = prove_admitted_in(
            &trace.preprocessing,
            &trace.statement,
            &witness,
            None,
            &BinaryJoltBackend::optimized(),
            &forged,
            &(),
            SourcePreparation::Cpu,
            |_| {},
        )
        .unwrap_err();
        let proof = forged.take_proof();
        assert_eq!(straddle_capacities(&trace.header(&proof)), capacities);
        assert!(trace.verify(&proof).is_err());
        let error = replay_bytes::<RegrindingTranscript, _>(VerifyRequest::bytes(
            key,
            &trace.statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
        .map(drop)
        .unwrap_err();
        assert!(
            matches!(&error, BinaryJoltVerifierError::Batch { batch: "spartan.outer", source }
            if matches!(source.as_ref(), BinaryJoltVerifierError::TerminalMismatch {
                batch: "spartan.outer"
            })),
            "{mode:?} {capacities:?}: {error:?}"
        );
    }
}

// keep: (e) the declared load family requires its router values
#[test]
fn missing_straddle_router_values_are_rejected_as_proof_shape() {
    let memory = memory(8);
    for mode in MODES {
        let trace = TestedTrace::single(
            &occupancy(true, false, &memory),
            ZICCLSM,
            mode,
            memory,
            &input(),
        );
        let (mut proof, items) = capture(|| trace.prove().unwrap());
        trace.verify(&proof).unwrap();
        assert_eq!(straddle_capacities(&trace.header(&proof)), [1, 0]);
        // The load has a link input, a count after the ten Variant cells,
        // and one final weight. The shared pair of cells stays in place.
        let inputs = router(&items, "input");
        let outputs = router(&items, "output");
        for range in [
            outputs.last().unwrap(),
            &outputs[10],
            inputs.last().unwrap(),
        ] {
            drop(proof.drain(range.clone()));
        }
        assert!(trace.verify(&proof).is_err());
    }
}

// keep: (e) a live record on a contained access is rejected at the bit-3 equality
#[test]
fn extra_record_on_a_contained_access_is_rejected_end_to_end() {
    let memory = memory(8);
    for mode in MODES {
        let mut straddling_guest = contained();
        straddling_guest[3] = asm::lh(20, 18, 7);
        let donor = TestedTrace::single(&straddling_guest, ZICCLSM, mode, memory, &[]);
        assert_eq!(donor.execution.straddles.len(), 1);
        let (donor_proof, items) = capture(|| donor.prove().unwrap());
        donor.verify(&donor_proof).unwrap();
        assert_eq!(straddle_capacities(&donor.header(&donor_proof)), [1, 0]);
        // The 18 native cells, load count, Inc, gather weight, shared pair and link weight.
        assert_eq!(router(&items, "output").len(), 24);
        let trace = TestedTrace::single(&contained(), ZICCLSM, mode, memory, &[]);
        assert_eq!(trace.execution.straddles.len(), 0);
        let records =
            RecordEntries::new(
                [RecordEntry::new(RecordType::StraddleLoad(0), 1, Some(1)).unwrap()],
            )
            .unwrap();
        let proof = crate::forged::outer_with_straddle_loads(
            &trace.preprocessing,
            &trace.statement,
            &trace.witness(),
            records,
            &[donor.execution.straddles[0].cycle],
        );
        assert_eq!(straddle_capacities(&trace.header(&proof)), [1, 0]);
        let error = trace.verify(&proof).unwrap_err();
        assert!(
            matches!(&error, BinaryJoltVerifierError::Batch { batch: "spartan.outer", source }
            if matches!(source.as_ref(), BinaryJoltVerifierError::TerminalMismatch {
                batch: "spartan.outer"
            })),
            "{mode:?}: {error:?}"
        );
    }
}

// keep: (e) a changed count is rejected at the Variant endpoint
#[test]
fn straddle_count_plus_one_is_rejected() {
    for mode in MODES {
        let memory = memory(8);
        let trace = TestedTrace::single(
            &occupancy(true, false, &memory),
            ZICCLSM,
            mode,
            memory,
            &input(),
        );
        let (mut proof, items) = capture(|| trace.prove().unwrap());
        trace.verify(&proof).unwrap();
        let count = router(&items, "output")[10].start;
        proof[count] ^= 1;
        assert!(trace.verify(&proof).is_err());
    }
}

// keep: (e) a crossing load to x0 with empty families requires the bit-3 equality
#[test]
fn crossing_without_records_fails_outer_without_the_negative_control() {
    for mode in MODES {
        let memory = memory(8);
        let mut words = occupancy(false, false, &memory);
        words.insert(words.len() - 1, asm::ld(0, 9, 7));
        let trace = TestedTrace::single(&words, ZICCLSM, mode, memory, &input());
        assert_eq!(trace.execution.straddles.len(), 1);
        let witness = trace.witness_with_straddles(trace.ram_exponent, 0).unwrap();
        let backend = BinaryJoltBackend::optimized();
        let forged = ForgedBackend::outer();
        trace.preprocessing.registered_parameters().unwrap();
        let _ = prove_admitted_in(
            &trace.preprocessing,
            &trace.statement,
            &witness,
            None,
            &backend,
            &forged,
            &(),
            SourcePreparation::Cpu,
            |_| {},
        )
        .unwrap_err();
        let proof = forged.take_proof();
        assert_eq!(trace.header(&proof).records().iter().len(), 0);
        assert!(matches!(
            trace.verify(&proof),
            Err(BinaryJoltVerifierError::Batch {
                batch: "spartan.outer",
                ..
            })
        ));
        without_straddle_control_for_test(|| {
            let proof = trace.prove_on(&witness, &backend).unwrap();
            trace.verify(&proof).unwrap();
        });
    }
}

// keep: (e) two records on one crossing load contribute zero to its count
#[test]
fn duplicate_straddle_record_is_rejected_at_outer() {
    for mode in MODES {
        let memory = memory(8);
        let words = occupancy(true, false, &memory);
        let trace = TestedTrace::single(&words, ZICCLSM, mode, memory, &input());
        trace.verify(&trace.prove().unwrap()).unwrap();
        // Two records on one crossing load XOR to zero count in F_2^128.
        let records =
            RecordEntries::new(
                [RecordEntry::new(RecordType::StraddleLoad(0), 1, Some(1)).unwrap()],
            )
            .unwrap();
        let proof = crate::forged::outer_with_straddle_loads(
            &trace.preprocessing,
            &trace.statement,
            &trace.witness(),
            records,
            &[],
        );
        assert_eq!(straddle_capacities(&trace.header(&proof)), [1, 0]);
        assert!(matches!(
            trace.verify(&proof),
            Err(BinaryJoltVerifierError::Batch {
                batch: "spartan.outer",
                ..
            })
        ));
    }
}

// keep: (d) an empty straddle declaration costs no bytes beyond the common record count
#[test]
fn aligned_zicclsm_has_the_rv64i_schedule() {
    for mode in MODES {
        let memory = memory(8);
        let words = occupancy(false, false, &memory);
        let [(rv, rv_sections, rv_rounds, rv_draws), (z, z_sections, z_rounds, z_draws)] =
            [Configuration::RV64I, ZICCLSM].map(|configuration| {
                let trace = TestedTrace::single(&words, configuration, mode, memory, &input());
                let ((proof, transcript), items) = capture(|| {
                    prove_with_transcript::<_, RecordedTranscript>(
                        &trace.preprocessing,
                        &trace.statement,
                        &trace.witness(),
                        &BinaryJoltBackend::optimized(),
                    )
                    .unwrap()
                });
                trace.verify(&proof).unwrap();
                assert_ne!(proof.len(), 0);
                let header = items
                    .iter()
                    .find(|i| i.label == "proof.header" && i.kind == "header")
                    .unwrap()
                    .range
                    .len();
                let schedule: Vec<_> = items
                    .iter()
                    .filter(|i| i.label != "proof.header")
                    .map(|i| (i.label, i.kind, i.range.len()))
                    .collect();
                let draws: Vec<_> = transcript
                    .events()
                    .iter()
                    .filter_map(|event| match event {
                        TranscriptEvent::Challenges(values) => Some(values.len() * 16),
                        TranscriptEvent::Squeeze(bytes) => Some(*bytes),
                        TranscriptEvent::Absorb(_) => None,
                    })
                    .collect();
                let rounds = [
                    "spartan.outer",
                    "router.slots",
                    "router.cycles",
                    "memory.read",
                    "memory.value",
                    "memory.bytecode",
                    "reduce.cycles",
                ]
                .map(|label| {
                    items
                        .iter()
                        .filter(|i| i.label == label && i.kind == "fields")
                        .count()
                });
                ((header, proof.len()), schedule, rounds, draws)
            });
        assert_eq!(z.0, rv.0, "{mode:?}");
        assert_eq!(
            z.1 - z.0.next_multiple_of(8),
            rv.1 - rv.0.next_multiple_of(8),
            "{mode:?}"
        );
        assert_eq!(z_sections, rv_sections, "{mode:?}");
        assert_eq!(z_rounds, rv_rounds, "{mode:?}");
        assert_eq!(z_draws, rv_draws, "{mode:?}");
    }
}
