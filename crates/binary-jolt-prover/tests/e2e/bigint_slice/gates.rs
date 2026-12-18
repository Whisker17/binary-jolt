//! Inputs shared by the wire vectors, grinding replays and Xbigint tests.
use super::fixture::{self, Call};
use crate::bitz::support::{fixture_admission, Prepared};
use binary_jolt_arith::Addon;
use binary_jolt_verifier::program::ProgramMode;
use num_bigint::BigUint;

pub(crate) fn bigint_gate_inputs() -> Prepared {
    let admission = fixture_admission(fixture::configuration(false), ProgramMode::Public);
    let max = (BigUint::from(1u64) << 256usize) - 1u64;
    assert_eq!(fixture::encode(&max, &max)[20], 1);
    fixture::trace_calls(
        6,
        &[
            Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0]),
            Call::MulMod(0, [u64::MAX; 4], [u64::MAX; 4]),
            Call::MulMod(0, [0; 4], [u64::MAX; 4]),
        ],
        false,
        &admission,
    )
}

pub(crate) fn bigint_with_m_gate_inputs() -> Prepared {
    let configuration = fixture::configuration(false).with(Addon::M);
    let admission = fixture_admission(configuration, ProgramMode::Public);
    fixture::trace_configured_calls(
        6,
        &[Call::MulMod(0, [21, 0, 0, 0], [37, 0, 0, 0])],
        configuration,
        &admission,
    )
}
