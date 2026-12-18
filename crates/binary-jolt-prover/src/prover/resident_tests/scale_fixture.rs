#![expect(
    clippy::unwrap_used,
    reason = "fixture construction failures fail the test"
)]

use super::{trace_record_bytecode, WitnessAdmission};
use binary_jolt_arith::Configuration;
use binary_jolt_isa::DecodeMode;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::{
    admission::{
        descriptor::rows::{benchmark, RV64IM_ZICCLSM_XKECCAK},
        Admission,
    },
    program::ProgramMode,
    whir::WhirBits,
};
use common::jolt_device::MemoryConfig;

#[expect(
    dead_code,
    reason = "the shared fixture also supports other real guests"
)]
mod real_programs {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/real_programs.rs"
    ));
}
use real_programs::Prepared as RealPrepared;

const DIV: &[u8] = include_bytes!("../../../tests/fixtures/real/signed-div-loop.elf");
const CONTROL: &[u8] = include_bytes!("../../../tests/fixtures/real/input-loop.elf");

pub(super) fn prepare_scale(trace_bits: u8, signed_division: bool) -> RealPrepared<WhirBits> {
    let iterations = 1_u64 << (trace_bits - 3);
    let (elf, configuration) = if signed_division {
        (DIV, RV64IM_ZICCLSM_XKECCAK)
    } else {
        (CONTROL, Configuration::RV64I)
    };
    let row = benchmark(configuration, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let memory = MemoryConfig {
        max_input_size: 8,
        max_output_size: 8,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        stack_size: 4096,
        heap_size: 4096,
        program_size: None,
    };
    let prepared = real_programs::prepare_with::<WhirBits>(
        elf,
        memory,
        DecodeMode::Strict,
        configuration,
        &iterations.to_le_bytes(),
        ProgramMode::Committed,
        (),
        None,
        &admission,
    )
    .unwrap();
    let statement = &prepared.statement;
    assert_eq!(prepared.witness.trace_exponent().unwrap().get(), trace_bits);
    assert!(!statement.device.panic);
    assert_eq!(
        statement.device.outputs,
        (iterations * (iterations - 1) / 2).to_le_bytes(),
    );
    prepared
}

// keep: (b) the scale guest's standalone bytecode can be padded for resident M replay.
#[test]
fn resident_bitz_scale_fixture_admits_record_bytecode() {
    let RealPrepared {
        preprocessing,
        statement,
        witness,
        ..
    } = prepare_scale(7, true);
    let (_, admission) = WitnessAdmission::new(&preprocessing, &statement, &witness).unwrap();
    let trace = admission.trace(&witness).unwrap();
    let code = trace_record_bytecode(trace).unwrap();
    assert!(code.pad_index().is_some());
    assert_eq!(
        code.log_K(),
        trace
            .host_trace()
            .unwrap()
            .layout()
            .layout()
            .log_K_bytecode()
    );
}
