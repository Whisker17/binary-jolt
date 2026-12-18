#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "literal ELF64 gABI fixture fields and typed admission assertions"
)]

use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{key::AdviceKeyError, prover::ProverPreprocessing};
use binary_jolt_trace::preprocess_with_configuration;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{self, RV64IM_ZICCLSM_XKECCAK},
        Admission,
    },
    whir::WhirBits,
};
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryConfig};
use jolt_program::ProgramError;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[test]
fn scoped_elf_preprocessing_rejects_writable_data_and_bss_in_source_holes() {
    for section_type in [1_u32, 8] {
        let mut elf = build_elf64(&[0x13, 0, 0, 0, 0x6f], &[], StrtabOrder::GnuLd);
        let headers = u64::from_le_bytes(elf[40..48].try_into().unwrap()) as usize;
        // Reuse the symbol-table section's zero data as a writable source hole.
        let section = &mut elf[headers + 128..headers + 192];
        section[4..8].copy_from_slice(&section_type.to_le_bytes());
        section[8..16].copy_from_slice(&3_u64.to_le_bytes());
        section[16..24].copy_from_slice(&(RAM_START_ADDRESS + 8).to_le_bytes());
        section[32..40].copy_from_slice(&8_u64.to_le_bytes());
        section[40..48].fill(0);
        section[56..64].fill(0);
        let config = MemoryConfig::default();
        let row = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
        assert!(preprocess_with_configuration(
            &elf,
            config,
            DecodeMode::DataHoles,
            row.fields().configuration,
        )
        .is_ok());
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        assert!(matches!(
            ProverPreprocessing::<WhirBits>::new_advice_descriptor(
                &elf,
                config,
                DecodeMode::DataHoles,
                (),
                true,
                row.fields().configuration,
                &admission,
            ),
            Err(AdviceKeyError::Elf(ProgramError::MalformedImage(
                "writable section overlaps the protected code region"
            )))
        ));
    }
}
