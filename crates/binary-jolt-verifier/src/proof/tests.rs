use super::*;
use crate::{
    bitz::bigint::BigintHeader,
    commitment::BitsWire,
    key::FamilyEntry,
    proof::stream::Stream,
    statement::tests::{fixture_header, EmptyWire, FixtureScheme},
    whir::wire::WhirCommitment,
};

fn empty_counts() -> BigintHeader {
    BigintHeader {
        counts: Default::default(),
        integer_counts: Default::default(),
    }
}

fn header_bytes<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Vec<u8> {
    let mut bytes = Vec::new();
    write_header(checked, None, &empty_counts(), |_, _, b| {
        bytes.extend_from_slice(b);
    })
    .unwrap();
    bytes
}

fn registered_envelope_context<C: BitsWire + From<WhirCommitment>>(
    configuration: Configuration,
    log_K_bytecode: usize,
) -> (Statement, VerifierPreprocessing<FixtureScheme<true, C>>) {
    use crate::admission::descriptor::{admission::Admission, rows};
    use crate::admission::DescriptorPolicy;
    use crate::key::{ProgramKey, ProgramMetadata, StaticProfile};
    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::{JoltDevice, MemoryConfig};

    let statement = Statement {
        continuation: None,
        device: JoltDevice::new(&MemoryConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            max_output_size: 16,
            stack_size: 8,
            heap_size: 512,
            program_size: Some(8),
        }),
    };
    let memory = &statement.device.memory_layout;
    let metadata = ProgramMetadata {
        entry_pc: RAM_START_ADDRESS,
        profile: StaticProfile::new(configuration),
        pc_base: RAM_START_ADDRESS,
        geometry: StaticGeometry::configured(configuration, log_K_bytecode, 2).unwrap(),
        extent: 1,
        lowest_address: memory.get_lowest_address(),
        image_start: memory.remapped_word_address(RAM_START_ADDRESS).unwrap(),
        families: FamilyEntry::of(configuration),
        pad_index: None,
    };
    let row = rows::fixture(configuration, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let key =
        ProgramKey::new_descriptor(&(), row.digest(), [0; 32], metadata, EmptyWire, &admission)
            .unwrap();
    (
        statement,
        VerifierPreprocessing::committed(key, (), &admission),
    )
}

// keep: (e) statement decoding rejects a final PC past the keyed extent
#[test]
fn statement_decoding_rejects_a_final_pc_past_the_keyed_extent() {
    use crate::format::ProofKind;
    use binary_jolt_arith::Addon;
    use common::constants::RAM_START_ADDRESS;
    let configuration = Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc);
    let (statement, preprocessing) = registered_envelope_context::<EmptyWire>(configuration, 4);
    let (pc_base, extent) = (RAM_START_ADDRESS, 1);
    let final_pc = pc_base + 4 * extent;
    let mut bytes = Vec::new();
    ProofKind::RegisteredNative.write(&mut bytes);
    bytes.extend(preprocessing.descriptor_digest().unwrap().0);
    bytes.extend([5, 6, 0].into_iter().chain(final_pc.to_le_bytes()));
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    assert!(matches!(
        inspect(&bytes, &preprocessing, &statement),
        Err(BinaryJoltVerifierError::FinalPcPastExtent { final_pc: pc, pc_base: base, extent: e })
            if (pc, base, e) == (final_pc, pc_base, extent)
    ));
}

mod envelope;
mod widths;
mod writers;

#[cfg(feature = "test-utils")]
mod hosting;
