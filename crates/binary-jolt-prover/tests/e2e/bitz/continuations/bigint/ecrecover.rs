use binary_jolt_arith::Addon;
use binary_jolt_verifier::{
    admission::descriptor::rows, continuation::Role, join::ChunkProof, program::ProgramMode,
};
use common::jolt_device::MemoryConfig;
use ecrecover_guest::{batch, RECOVERY_INPUT_BYTES};
use sha3::{Digest, Keccak256};

use super::{assert_bigint_expansion, Fixture};
use crate::bitz::support::RV64IM;

const ELF: &[u8] = include_bytes!("../../../../fixtures/real/ecrecover-xbigint.elf");
const LOG_T: u8 = 16;

/// The example's signer key `x ‖ y`, whose Ethereum address the test checks.
const KEY: [u8; 64] = [
    0xf5, 0x7c, 0x1d, 0x4c, 0x96, 0x10, 0x24, 0xe9, 0x98, 0xea, 0xec, 0x4b, 0x6b, 0xeb, 0xec, 0x90,
    0xe7, 0x88, 0xef, 0x5a, 0xde, 0x22, 0xe6, 0x36, 0xce, 0x76, 0x11, 0x1b, 0x60, 0xdb, 0x10, 0x7d,
    0x4c, 0x34, 0x04, 0xb9, 0x90, 0x8a, 0x2f, 0x35, 0x7c, 0x84, 0xcc, 0xb4, 0x8c, 0xf4, 0x12, 0xbe,
    0x41, 0xd0, 0x95, 0x74, 0xa9, 0x29, 0x1c, 0x9c, 0x7e, 0xb5, 0x17, 0x3c, 0xcf, 0x2a, 0x33, 0x9f,
];

// keep: (d) the committed recovery ELF proves a batch across First, Middle and Last chunks
#[test]
fn bigint_ecrecover_continuation_verifies_first_middle_and_last() {
    let row = rows::fixture(RV64IM.with(Addon::Xbigint), 1).unwrap();
    let memory = MemoryConfig {
        max_input_size: RECOVERY_INPUT_BYTES,
        max_output_size: 96,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 65_536,
        heap_size: 0,
        program_size: None,
    };
    let fixture = Fixture::trace(
        ELF,
        &recovery_input(),
        memory,
        ProgramMode::Public,
        LOG_T,
        &row,
    );
    let witnesses = fixture.witnesses();
    assert_bigint_expansion(&fixture, &witnesses);
    let run = fixture.prove_chunks(witnesses);
    let role = |chunk: &ChunkProof| chunk.statement.continuation.as_ref().unwrap().role();
    let [first, middle @ .., last] = &run.chunks[..] else {
        panic!("expected First, Middle and Last chunks");
    };
    assert!(!middle.is_empty());
    assert_eq!(role(first), Role::First);
    assert!(middle.iter().all(|chunk| role(chunk) == Role::Middle));
    assert_eq!(role(last), Role::Last);

    assert_eq!(last.statement.device.outputs, batch::digest([KEY]));
    assert_eq!(
        Keccak256::digest(KEY)[12..],
        [
            0x71, 0x56, 0x52, 0x6f, 0xbd, 0x7a, 0x3c, 0x72, 0x96, 0x9b, 0x54, 0xf6, 0x4e, 0x42,
            0xc1, 0x0f, 0xbb, 0x76, 0x8c, 0x8a,
        ]
    );
}

fn recovery_input() -> Vec<u8> {
    // Solidity's ecrecover example, as documented in bigint-ecrecover-benchmarks.md.
    const Z_R_S: [u64; 12] = [
        0x456e_9aea_5e19_7a1f,
        0x1af7_a3e8_5a32_12fa,
        0x4049_a3ba_34c2_289b,
        0x4c86_0fc0_b0c6_4ef3,
        0x9242_685b_f161_793c,
        0xc256_03c2_31bc_2f56,
        0x8eb6_30ea_16aa_137d,
        0x2664_ac80_3882_5608,
        0x4f8a_e3bd_7535_248d,
        0x0bd4_4829_8cc2_e207,
        0x1e56_992d_0774_dc34,
        0x0c36_8ae9_5085_2ada,
    ];
    1_u64
        .to_le_bytes()
        .into_iter()
        .chain(Z_R_S.into_iter().flat_map(u64::to_be_bytes))
        .chain(1_u64.to_le_bytes())
        .collect()
}
