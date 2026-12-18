//! A guest with one call of each Keccak flavour, traced into port facts and final RAM.

use super::asm;
use binary_jolt_arith::{
    family::capacity::RecordType, Addon, Bytecode, Configuration, Layout, PortBytecode,
    PortFixture, TraceExponent, Variant,
};
use binary_jolt_isa::{
    decode_elf, DecodeMode, ImageWords, KeccakCall, PortCycle, SourceTraceError,
};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_prover::plane::WitnessTraceRef;
use binary_jolt_trace::adapt_with_keccak_records;
use binary_jolt_tracer::{
    segment::{RecordDomains, SegmentError},
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram, SourceTracerBackend,
};
use binary_jolt_verifier::{
    stages::link::binary::descriptor::KeccakRecordShape, statement::Statement,
};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use common::protected_words::ProtectedWords;
use jolt_program::execution::{JoltProgram, TraceInputs};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::{port_expansion::compare_port_expansion, segment_replay::record_and_assert_replays};

/// Byte offsets from `x5 = RAM_START + 0x1000`: the `KECCAKF` state, the
/// `KECCAKF_XOR` state and its message eight words in, the short hashes' two
/// message halves, the SHA3 digest, and the Keccak-256 range that is both
/// `x10` and `x12`.
pub const STATE: u64 = 0;
pub const XOR_STATE: u64 = 0x100;
pub const XOR_MESSAGE: u64 = XOR_STATE + 0x40;
pub const LOW: u64 = 0x300;
pub const HIGH: u64 = 0x320;
pub const DIGEST: u64 = 0x340;
pub const ALIASED: u64 = 0x380;

pub struct Traced {
    pub calls: Vec<PortCycle>,
    pub events: RamPortEvents,
    pub layout: Layout,
    pub log_T: usize,
    /// RAM words after the trace, indexed `(address − L) / 8`.
    pub final_ram: Vec<u64>,
}

impl Traced {
    /// `words` final RAM words from byte offset `offset` past `x5`.
    pub fn after(&self, offset: u64, words: usize) -> &[u64] {
        let first = (RAM_START_ADDRESS + 0x1000 + offset - self.layout.lowest_address()) / 8;
        &self.final_ram[first as usize..first as usize + words]
    }
}

fn program() -> Vec<u32> {
    let offset = |offset: u64| offset as i32;
    let mut words = vec![
        asm::auipc(5, 1),
        asm::addi(6, 0, 0x5a5),
        asm::addi(7, 0, -3),
    ];
    let stores = [
        (STATE, 6),
        (STATE + 8 * 24, 7),
        (XOR_STATE + 8 * 3, 7),
        (XOR_STATE + 8 * 20, 6),
        (XOR_MESSAGE, 6),
        (XOR_MESSAGE + 8 * 16, 7),
        (LOW + 8, 7),
        (HIGH + 24, 6),
        (DIGEST, 6),
        (ALIASED + 16, 7),
    ];
    words.extend(stores.map(|(at, register)| asm::sd(5, register, offset(at))));
    words.extend([
        asm::addi(10, 5, offset(STATE)),
        KeccakCall::KeccakF.word(),
        asm::addi(10, 5, offset(XOR_STATE)),
        asm::addi(11, 5, offset(XOR_MESSAGE)),
        KeccakCall::KeccakFXor.word(),
        asm::addi(10, 5, offset(LOW)),
        asm::addi(11, 5, offset(HIGH)),
        asm::addi(12, 5, offset(DIGEST)),
        KeccakCall::Sha3_256_64.word(),
        asm::addi(10, 5, offset(ALIASED)),
        asm::addi(12, 5, offset(ALIASED)),
        KeccakCall::Keccak256_64.word(),
        asm::jolt_success(),
    ]);
    words
}

/// Traces [`program`] and assembles it as one chunk.
pub fn trace() -> Traced {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let fixture = PortFixture::new(configuration).unwrap();
    let profile = fixture.configuration().source_profile();
    let words = program();
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let program = decode_elf(&elf, &profile).unwrap();
    let pc = program.entry_address;
    assert_eq!(pc, RAM_START_ADDRESS);
    let config = MemoryConfig {
        max_untrusted_advice_size: 0,
        heap_size: 0x2100,
        program_size: Some(0x1400),
        ..MemoryConfig::default()
    };
    let memory = MemoryLayout::try_new(&config).unwrap();
    let lowest = memory.get_lowest_address();
    let log_K = (words.len().next_power_of_two().trailing_zeros() as usize + 1).max(4);
    let layout = Layout::new_with_configuration(log_K, 6, lowest, configuration).unwrap();
    let image = ImageWords::image_words(&program, lowest).unwrap();
    let bytecode = PortBytecode::preprocess(&program.instructions, &layout, fixture).unwrap();
    let source = JoltProgram::from_elf_bytes_with_profile(elf, profile.program_isa());
    let domain = memory.max_ram_k().unwrap() as u64;
    let protected = ProtectedWords::new(&memory, pc, bytecode.extent(), domain).unwrap();
    let backend = SourceTracerBackend::for_bytecode(bytecode.bytecode(), DecodeMode::Strict)
        .with_protected_words(protected.clone());
    let inputs = TraceInputs::new(vec![], vec![], vec![], config);
    let serial = record_and_assert_replays(
        &backend,
        &source,
        inputs.clone(),
        bytecode.bytecode(),
        DecodeMode::Strict,
        Some(protected),
    );
    let execution = adapt_with_keccak_records(
        bytecode.bytecode(),
        &image,
        &serial.device.memory_layout,
        pc,
        serial.trace,
    )
    .unwrap();
    let log_T = execution.source_rows.next_power_of_two().ilog2() as usize;
    let statement = Statement {
        // Single proofs in this profile need room for the Keccak record floor.
        device: serial.device,
        continuation: None,
    };
    let chunks = compare_port_expansion(
        &bytecode,
        &statement,
        TraceExponent::try_from(log_T.max(KeccakRecordShape::MIN_RECORDS) as u64).unwrap(),
        pc,
        &image,
        &backend,
        &source,
        inputs,
        &execution,
    );
    let [chunk] = <[_; 1]>::try_from(chunks).unwrap_or_else(|_| panic!("expected one chunk"));
    let witness = chunk.witness;
    let view = match witness.trace() {
        WitnessTraceRef::Narrow(trace) => trace.plane_view(),
        WitnessTraceRef::Wide(trace) => trace.plane_view(),
    };
    Traced {
        events: view.ram_port_events().clone(),
        calls: execution.ports,
        layout: witness.layout().clone(),
        log_T,
        final_ram: witness.final_ram().to_vec(),
    }
}

// keep: (c) the native scout refuses the ELF's port call when the interpreter's lowered plan does not register it
#[test]
fn native_segment_scout_refuses_unregistered_keccak_call() {
    let configuration = Configuration::RV64I.with(Addon::Xkeccak);
    let fixture = PortFixture::new(configuration).unwrap();
    let profile = configuration.source_profile();
    let config = MemoryConfig {
        heap_size: 0x2100,
        program_size: Some(0x1400),
        ..MemoryConfig::default()
    };
    let words = [
        asm::auipc(10, 1),
        KeccakCall::KeccakF.word(),
        asm::jolt_success(),
    ];
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let source = decode_elf(&elf, &profile).unwrap();
    let call_pc = source.entry_address + 4;
    let lowest = MemoryLayout::try_new(&config).unwrap().get_lowest_address();
    let layout = Layout::new_with_configuration(4, 6, lowest, configuration).unwrap();
    let registered = PortBytecode::preprocess(&source.instructions, &layout, fixture).unwrap();
    let mut rows = registered.rows().to_vec();
    let call = rows.iter_mut().find(|row| row.pc == call_pc).unwrap();
    assert_eq!(call.variant, Some(Variant::ADVICE));
    call.variant = Some(Variant::NOOP);
    let bytecode = Bytecode::with_rows_for_test(rows, &layout);

    let mode = DecodeMode::Strict;
    let domains = RecordDomains::new(Vec::new(), [0; RecordType::STRADDLE_CLASSES], 1).unwrap();
    let inputs = TraceInputs::new(vec![], vec![], vec![], config);
    let guest = BinaryJoltProgram::from_elf_bytes_with_profile(elf, profile);
    let backend = SourceTracerBackend::for_bytecode(&bytecode, mode);
    let program = NativeSegmentProgram::compile(
        &guest,
        mode,
        &bytecode,
        None,
        &domains,
        NativeSegmentOptions::default(),
    )
    .unwrap();
    let mut interpreter = backend
        .start_scout(&guest, inputs.clone(), domains)
        .unwrap();
    let mut native = program.start(inputs).unwrap();
    let prefix = interpreter.next_segment().unwrap().unwrap();
    assert_eq!(native.next_segment().unwrap(), Some(prefix));
    assert_eq!(native.data().ports, []);
    assert_eq!(native.data().checkpoints, interpreter.data().checkpoints);
    let Err(SegmentError::Step(expected)) = interpreter.next_segment() else {
        panic!("the interpreter should refuse the unregistered call");
    };
    assert!(
        matches!(expected, SourceTraceError::UnsupportedInstruction { pc, .. } if pc == call_pc)
    );
    assert!(matches!(
        native.next_segment(),
        Err(SegmentError::Step(error)) if error == expected
    ));
}
