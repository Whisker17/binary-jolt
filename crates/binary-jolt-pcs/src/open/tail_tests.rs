#![expect(
    clippy::unwrap_used,
    reason = "tests assert certified shapes and transcript contracts"
)]
#[cfg(feature = "test-utils")]
use super::fault::HostClosingWork;
use super::test_closing;
use super::test_support::{Call, Recorded, RecordedExt};
use crate::rounds::RoundState;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::commitment::BitsGeometry;
use binary_jolt_verifier::grinding::{check, GrindBits};
use binary_jolt_verifier::whir::challenge::append_elements;
use binary_jolt_verifier::whir::error::{WhirError, WhirPart};
use binary_jolt_verifier::whir::fold::RoundRecord;
use binary_jolt_verifier::whir::params::{OpeningParameters, Queries, Schedule};
use jolt_field::{Zero, F128};
use jolt_transcript::{FieldTranscript, Transcript};

// keep: (d) closing values use the certified wire order
#[test]
fn closing_tail_matches_certified_shapes_and_preserves_final_values() {
    // Certified default-set public trace rows of the verifier's
    // `trace_johnson` table; no trace-sized allocation is needed here.
    for (t, residual, len, combined_bytes) in [
        (7, 3, 8, 256),
        (14, 10, 1_024, 32_768),
        (15, 8, 256, 8_192),
        (16, 8, 256, 8_192),
        (17, 9, 512, 16_384),
        (22, 9, 512, 16_384),
    ] {
        let schedule = Schedule::new(BitsGeometry { log_rows: t }).unwrap();
        assert_eq!(schedule.res(), residual);
        let message: Vec<_> = (0..len)
            .map(|i| {
                let word = u64::try_from(i).unwrap();
                F128::from_raw(
                    (u128::from(word ^ 0xfedc_ba98_7654_3210) << 64)
                        | u128::from(word ^ 0x0123_4567_89ab_cdef),
                )
            })
            .collect();
        let expected_bytes: Vec<_> = message
            .iter()
            .flat_map(|value| value.to_raw().to_le_bytes())
            .collect();
        let dense = RoundState {
            message: message.clone(),
            weight: vec![F128::zero(); len],
        };
        assert_eq!(
            (dense.message.len() + dense.weight.len()) * std::mem::size_of::<F128>(),
            combined_bytes
        );
        let mut transcript = Recorded::new(b"whir_closing_contract");
        #[cfg(feature = "test-utils")]
        let host_before = HostClosingWork::current();
        let (rounds, nonces) = test_closing(&schedule, dense, &mut transcript).unwrap();
        #[cfg(feature = "test-utils")]
        {
            let host_after = HostClosingWork::current();
            assert!(host_after.coefficient_elements > host_before.coefficient_elements);
            assert!(host_after.fold_elements > host_before.fold_elements);
        }
        assert_eq!(
            transcript.events().first(),
            Some(&Call::Absorb(expected_bytes))
        );
        assert_eq!(rounds, vec![[F128::zero(); 2]; residual]);
        assert_eq!(nonces.len(), residual);
        assert!(nonces.iter().all(Option::is_some));
        let mut expected = vec![GrindBits::new(1); residual - 1];
        expected.push(GrindBits::new(4));
        assert_eq!(schedule.parameters().closing_grind_bits, expected);
    }
}

// keep: (d) closing transcript includes each scheduled grind
#[test]
fn closing_tail_uses_each_scheduled_grinding_site() {
    let bits = [None, GrindBits::new(2), GrindBits::new(1)];
    let schedule = Schedule::from_levels_with_parameters(
        BitsGeometry { log_rows: 7 },
        &[(5, 3, 6, Queries::All, None)],
        OpeningParameters {
            bridge_grind_bits: None,
            closing_grind_bits: bits.to_vec(),
        },
    )
    .unwrap();
    let dense = RoundState {
        message: vec![F128::from_raw(1 << 127); 8],
        weight: vec![F128::zero(); 8],
    };
    let mut transcript = Recorded::new(b"whir_nonuniform_closing_contract");
    let mut expected = transcript.fork();
    append_elements(&mut expected, &dense.message).unwrap();
    let (rounds, nonces) = test_closing(&schedule, dense, &mut transcript).unwrap();
    assert_eq!(rounds, [[F128::zero(); 2]; 3]);
    assert_eq!(nonces.len(), 3);
    for (bits, nonce) in bits.into_iter().zip(nonces) {
        RoundRecord::Scalar([F128::zero(); 2]).append(&mut expected);
        assert_eq!(nonce.is_some(), bits.is_some());
        if let (Some(bits), Some(nonce)) = (bits, nonce) {
            check(&mut expected, bits, nonce).unwrap();
        }
        let _challenge = expected.challenge().unwrap();
    }
    assert_eq!(transcript.events(), expected.events());
    assert_eq!(transcript.state(), expected.state());
}

// keep: (b) closing tail accepted wrong residual lengths
#[test]
fn closing_tail_rejects_each_wrong_array_before_transcript_effects() {
    let schedule = Schedule::new(BitsGeometry { log_rows: 7 }).unwrap();
    for (message_len, weight_len, part, actual) in [
        (7, 8, WhirPart::FinalValues, 7),
        (9, 8, WhirPart::FinalValues, 9),
        (8, 7, WhirPart::LaneValues, 7),
        (8, 9, WhirPart::LaneValues, 9),
        (4, 4, WhirPart::FinalValues, 4),
        (16, 16, WhirPart::FinalValues, 16),
    ] {
        let dense = RoundState {
            message: vec![F128::zero(); message_len],
            weight: vec![F128::zero(); weight_len],
        };
        let mut transcript = Recorded::new(b"whir_closing_refusal_contract");
        transcript.append_bytes(b"existing opening prefix");
        let _challenge = transcript.challenge().unwrap();
        let before = transcript.fork();
        let error = test_closing(&schedule, dense, &mut transcript).unwrap_err();
        assert_eq!(
            error,
            WhirError::Shape {
                part,
                expected: 8,
                actual,
            }
        );
        assert_eq!(transcript.events(), before.events());
        assert_eq!(transcript.state(), before.state());
    }
}
