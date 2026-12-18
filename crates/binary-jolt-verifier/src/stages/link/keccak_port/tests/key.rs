//! The key and statement of `fixture_proof`'s zero body, shared by the
//! port-plan tests here and in `ids::tests`.

use crate::commitment::StaticGeometry;
use crate::key::{ProgramMetadata, StaticProfile};
use crate::preprocessing::VerifierPreprocessing;
use crate::statement::tests::{bytecode, committed_fixture, FixtureScheme};
use crate::statement::Statement;
use binary_jolt_arith::Configuration;
use common::jolt_device::{JoltDevice, MemoryConfig};

pub(crate) struct ZeroBodyKey {
    pub(crate) preprocessing: VerifierPreprocessing<FixtureScheme>,
    pub(crate) statement: Statement,
}

impl ZeroBodyKey {
    pub(crate) fn new() -> Self {
        let device = JoltDevice::new(&MemoryConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 16,
            stack_size: 8,
            heap_size: 8,
            program_size: Some(8),
        });
        let lowest = device.memory_layout.get_lowest_address();
        let bytecode = bytecode(lowest);
        let metadata = ProgramMetadata {
            pad_index: None,
            profile: StaticProfile::RV64I,
            pc_base: bytecode.pc_base(),
            entry_pc: bytecode.pc_base(),
            geometry: StaticGeometry::for_image_words(Configuration::RV64I, 1, 1).unwrap(),
            extent: bytecode.extent(),
            lowest_address: lowest,
            image_start: 8,
            families: Vec::new(),
        };
        let preprocessing = committed_fixture(metadata);
        let statement = Statement {
            continuation: None,
            device,
        };
        Self {
            preprocessing,
            statement,
        }
    }
}
