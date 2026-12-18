use std::borrow::Cow;

use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::program::ProgramMode;
use common::jolt_device::MemoryConfig;

use super::{
    workload::{Profile, Workload},
    BenchResult,
};

#[path = "../../../binary-jolt-prover/benches/guests/mext/algorithms.rs"]
mod algorithms;
pub(super) struct Guest {
    pub name: &'static str,
    pub elf: Cow<'static, [u8]>,
    pub memory: MemoryConfig,
    pub input: Vec<u8>,
    pub output: Vec<u8>,
}

impl Workload {
    pub(super) fn configuration(self) -> Configuration {
        match self.profile {
            Profile::InputLoop | Profile::Rv64iPublic => Configuration::RV64I,
            Profile::Rv64im => Configuration::RV64I.with(Addon::M),
            Profile::AllFeaturesProduction | Profile::AllFeaturesFixture => {
                Configuration::ALL_ON.with(Addon::Xbigint)
            }
            Profile::AllOnBenchmark => Configuration::ALL_ON,
        }
    }

    pub(super) fn mode(self) -> ProgramMode {
        match self.profile {
            Profile::InputLoop | Profile::Rv64iPublic => ProgramMode::Public,
            Profile::Rv64im
            | Profile::AllFeaturesProduction
            | Profile::AllFeaturesFixture
            | Profile::AllOnBenchmark => ProgramMode::Committed,
        }
    }

    pub(super) fn guest(self) -> BenchResult<Guest> {
        match self.profile {
            Profile::InputLoop => Ok(Guest::input_loop(self.iterations)),
            Profile::Rv64iPublic => Guest::compiled(
                "sha256-chain",
                include_bytes!(
                    "../../../binary-jolt-prover/benches/guests/mext/sha256-chain/guest-i.elf"
                ),
                self.iterations,
            ),
            Profile::Rv64im => Guest::compiled(
                "modmul256",
                include_bytes!(
                    "../../../binary-jolt-prover/benches/guests/mext/modmul256/guest-m.elf"
                ),
                self.iterations,
            ),
            Profile::AllFeaturesProduction
            | Profile::AllFeaturesFixture
            | Profile::AllOnBenchmark => Guest::mix(self.iterations),
        }
    }
}

impl Guest {
    fn input_loop(iterations: u32) -> Self {
        let count = u64::from(iterations);
        Self {
            name: "input-loop",
            elf: Cow::Borrowed(include_bytes!(
                "../../../binary-jolt-prover/tests/fixtures/real/input-loop.elf"
            )),
            memory: MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 4096,
                program_size: None,
            },
            input: count.to_le_bytes().to_vec(),
            output: (count * count.saturating_sub(1) / 2).to_le_bytes().to_vec(),
        }
    }

    fn compiled(name: &'static str, elf: &'static [u8], iterations: u32) -> BenchResult<Self> {
        let seed = 0xd1b5_4a32_d192_ed03;
        let iterations = u64::from(iterations);
        let output = algorithms::run(name, iterations, seed)
            .ok_or("missing guest output oracle")?
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        Ok(Self {
            name,
            elf: Cow::Borrowed(elf),
            input: [iterations, seed]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect(),
            output,
            memory: MemoryConfig {
                max_input_size: 16,
                max_output_size: 32,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 65_536,
                heap_size: 4096,
                program_size: None,
            },
        })
    }

    fn mix(iterations: u32) -> BenchResult<Self> {
        const ITERATION_OFFSET: usize = include!(concat!(env!("OUT_DIR"), "/mixed_offset.rs"));
        let mut elf = include_bytes!(concat!(env!("OUT_DIR"), "/mixed.elf")).to_vec();
        let instructions = elf
            .get_mut(ITERATION_OFFSET..)
            .and_then(|tail| tail.get_mut(..32))
            .ok_or("mixed guest iteration instructions missing from ELF template")?;
        // Each byte goes into ADDI's immediate in the corresponding SLLI/ADDI pair.
        for (pair, byte) in instructions
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(iterations.to_be_bytes())
        {
            pair[6] |= byte << 4;
            pair[7] |= byte >> 4;
        }
        Ok(Self {
            name: "m-keccak-mix-extended",
            elf: Cow::Owned(elf),
            memory: MemoryConfig {
                max_input_size: 8,
                max_output_size: 8,
                max_trusted_advice_size: 0,
                max_untrusted_advice_size: 0,
                stack_size: 4096,
                heap_size: 0x4000,
                program_size: None,
            },
            input: Vec::new(),
            output: 0xf125_8f79_40e1_ddf6_u64.to_le_bytes().to_vec(),
        })
    }
}
