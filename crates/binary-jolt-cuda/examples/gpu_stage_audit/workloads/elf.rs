use binary_jolt_isa::DecodeMode;
use common::jolt_device::MemoryConfig;
use sha2::{Digest, Sha256};

use crate::Failure;

const SHA2: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../binary-jolt-prover/tests/fixtures/standard/software-sha2-chain.elf"
));
const BTREEMAP: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../binary-jolt-prover/tests/fixtures/standard/btreemap.elf"
));

pub(crate) struct Guest {
    pub elf: Vec<u8>,
    pub input: Vec<u8>,
    pub memory: MemoryConfig,
    pub decode: DecodeMode,
    pub iterations: u32,
}

// The SDK fixture ABI encodes u32 with Postcard's unsigned varint.
fn append_count(input: &mut Vec<u8>, mut count: u32) {
    while count >= 128 {
        input.push((count as u8 & 0x7f) | 0x80);
        count >>= 7;
    }
    input.push(count as u8);
}

pub(crate) fn sha2(log_t: u8) -> Result<Guest, Failure> {
    // Each hash adds 3575 cycles. Leave room for the SDK entry, I/O and
    // variable-length decoding of the count.
    let iterations = match log_t {
        18 => 73,
        20 => 293,
        22 => 1_173,
        26 => 18_771,
        _ => return Err(format!("no SHA-2 workload at log T {log_t}").into()),
    };
    // Postcard serializes ([u8; 32], u32) as the seed bytes then the count.
    let mut input = vec![5; 32];
    append_count(&mut input, iterations);
    Ok(Guest {
        elf: SHA2.to_vec(),
        input,
        memory: MemoryConfig {
            stack_size: 8192,
            heap_size: 32_768,
            ..MemoryConfig::default()
        },
        decode: DecodeMode::DataHoles,
        iterations,
    })
}

pub(super) fn check_sha2_output(iterations: u32, output: &[u8]) -> Result<(), Failure> {
    let mut hash = [5; 32];
    for _ in 0..iterations {
        hash = Sha256::digest(hash).into();
    }
    if output != hash {
        return Err("SHA-2 guest output differs from the host chain".into());
    }
    Ok(())
}

pub(crate) fn btreemap(log_t: u8) -> Result<Guest, Failure> {
    // Calibrated with real_programs/btreemap --prepare-only. The tree depth
    // changes with the input size, so a fixed instruction cost per key does
    // not predict the cycle count.
    let iterations = match log_t {
        18 => 211,
        20 => 811,
        26 => 44_785,
        _ => return Err(format!("no BTreeMap workload at log T {log_t}").into()),
    };
    let mut input = Vec::new();
    append_count(&mut input, iterations);
    Ok(Guest {
        elf: BTREEMAP.to_vec(),
        input,
        memory: MemoryConfig {
            stack_size: 10_000,
            heap_size: 10_000_000,
            ..MemoryConfig::default()
        },
        decode: DecodeMode::DataHoles,
        iterations,
    })
}
