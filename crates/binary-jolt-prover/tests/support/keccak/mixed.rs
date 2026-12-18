//! One proof with Keccak, RV64M and GF(2^128) records, shared by the matrix and the grind audit.
use binary_jolt_arith::{Addon, Configuration, KeccakCall};
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    program::ProgramMode,
    whir::WhirBits,
};

use super::fixture::{literal_guest, prepare_with_scheme, Prepared};

pub fn fixture_admission(configuration: Configuration, mode: ProgramMode) -> Admission {
    let row = rows::fixture(
        configuration,
        match mode {
            ProgramMode::Public => 1,
            ProgramMode::Committed => 2,
        },
    )
    .unwrap();
    Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap()
}

pub fn mixed_keccak_gate_fixture() -> Prepared<WhirBits> {
    mixed_keccak_fixture(Configuration::RV64I)
}

/// The mixed fixture over `base` with M, Xgf128 and Xkeccak.
pub fn mixed_keccak_fixture(base: Configuration) -> Prepared<WhirBits> {
    let configuration = base.with(Addon::M).with(Addon::Xgf128).with(Addon::Xkeccak);
    let mode = ProgramMode::Committed;
    prepare_with_scheme::<WhirBits>(
        &literal_guest(configuration, KeccakCall::Sha3_256_64),
        configuration,
        mode,
        &[],
        Some(12),
        (),
        &fixture_admission(configuration, mode),
    )
}
