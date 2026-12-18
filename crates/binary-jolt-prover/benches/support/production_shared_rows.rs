use binary_jolt_arith::integer::MOpcode;
use binary_jolt_isa::INSTRUCTION_BYTES;
use binary_jolt_verifier::{
    preprocessing::VerifierPreprocessing,
    proof::{inspect, stream::ProofReads},
    statement::Statement,
    verifier::{verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[expect(
    dead_code,
    reason = "the shared assembler covers the full instruction suite"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
pub(super) mod asm;

pub const LOG_T: u8 = 24;
pub const COUNTS: [u64; MOpcode::ALL.len()] = {
    let mut counts = [0; MOpcode::ALL.len()];
    counts[MOpcode::REM as usize] = 8_388_609;
    counts[MOpcode::DIV as usize] = 4_194_305;
    counts[MOpcode::REMU as usize] = 2_097_153;
    counts
};

pub fn memory_config() -> MemoryConfig {
    MemoryConfig {
        max_input_size: 0,
        max_output_size: 16,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: 4096,
        program_size: None,
    }
}

fn emit_loop(words: &mut Vec<u32>, function: u32, count: u64) {
    const UNROLL: i32 = 32;
    let iterations = (count / UNROLL as u64) as i32;
    let upper = (iterations + 2048) >> 12;
    words.extend([
        asm::lui(7, upper),
        asm::addi(7, 7, iterations - (upper << 12)),
    ]);

    let operation = (1 << 25) | (4 << 20) | (2 << 15) | (function << 12) | (13 << 7) | 0x33;
    words.extend(std::iter::repeat_n(operation, UNROLL as usize));
    words.extend([
        asm::addi(7, 7, -1),
        asm::bne(7, 0, -(INSTRUCTION_BYTES as i32) * (UNROLL + 1)),
    ]);
    words.extend(std::iter::repeat_n(
        operation,
        count as usize % UNROLL as usize,
    ));
}

#[expect(
    clippy::unwrap_used,
    reason = "known guest memory geometry and I/O offsets"
)]
pub fn guest() -> (Vec<u8>, [u8; 8]) {
    let memory = MemoryLayout::try_new(&MemoryConfig {
        program_size: Some(0),
        ..memory_config()
    })
    .unwrap();
    let offset = |address: u64| (address as i64 - RAM_START_ADDRESS as i64) as i32;
    let mut words = vec![asm::auipc(20, 0), asm::addi(2, 0, -17), asm::addi(4, 0, 3)];
    // The 32-instruction loop bodies leave enough space for loop control at T24.
    for (opcode, function) in [(MOpcode::REM, 6), (MOpcode::DIV, 4), (MOpcode::REMU, 7)] {
        emit_loop(&mut words, function, COUNTS[opcode as usize]);
    }
    words.extend([
        asm::sd(20, 13, offset(memory.output_start)),
        asm::jolt_success(),
    ]);
    (
        build_elf64(&words, &[], StrtabOrder::GnuLd),
        ((-17_i64 as u64) % 3).to_le_bytes(),
    )
}

#[expect(
    clippy::indexing_slicing,
    reason = "the admitted shared proof has one outer round and coefficient"
)]
pub fn rejects_tampered_proof(
    preprocessing: &VerifierPreprocessing<WhirBits>,
    statement: &Statement,
    bytes: &[u8],
) -> bool {
    let verify_bytes = |wire: &[u8]| {
        verify(VerifyRequest::bytes(
            preprocessing,
            statement,
            wire,
            ByteAdmission::Execution,
            Single::default(),
        ))
    };
    let Ok(reads) = ProofReads::capture(|| verify_bytes(bytes)) else {
        return false;
    };
    let Some(at) = reads.residue_round_offsets().next() else {
        return false;
    };
    let mut tampered = bytes.to_vec();
    let coefficient = &mut tampered[at..at + 16];
    if let Some(first) = coefficient.iter_mut().find(|byte| **byte != 0) {
        *first &= *first - 1;
    } else {
        coefficient[0] = 1;
    }
    if bytes.len() != tampered.len()
        || bytes
            .iter()
            .zip(&tampered)
            .filter(|(original, changed)| original != changed)
            .count()
            != 1
    {
        return false;
    }
    reads
        .replay(&tampered, || {
            Ok(inspect(&tampered, preprocessing, statement)?.body_offset())
        })
        .is_ok()
        && verify_bytes(&tampered).is_err()
}
