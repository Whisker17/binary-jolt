#![expect(
    clippy::unwrap_used,
    reason = "tests assert bounded continuation admission"
)]

use super::Continuation;
use crate::error::BinaryJoltVerifierError;
use binary_jolt_arith::Configuration;

// keep: (e) Zbc chunk admission rejects unsupported geometry
#[test]
fn zbc_chunks_keep_pad_and_atomic_block_dimensions() {
    for configuration in Configuration::ALL.into_iter().filter(|c| c.zbc()) {
        let minimum = 1;
        if !configuration.m() {
            assert!(matches!(
                Continuation::check_admission(configuration, true, minimum, 31),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
            continue;
        }
        Continuation::check_admission(configuration, true, minimum, 31).unwrap();
        let without_pad = Continuation::check_admission(configuration, false, minimum, 6);
        if configuration.ap() {
            assert!(matches!(
                without_pad,
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
        } else {
            without_pad.unwrap();
        }
        for (pad, log_t, log_ram) in [(true, minimum - 1, 6), (true, minimum, 32)] {
            assert!(matches!(
                Continuation::check_admission(configuration, pad, log_t, log_ram),
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 })
            ));
        }
    }
}
