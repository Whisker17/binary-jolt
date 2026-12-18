use super::{commit, commit_schedule, WhirError, WhirPart};
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::commitment::{BitsGeometry, BitsWire};
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::params::{Schedule, OOD_SAMPLES};
use binary_jolt_verifier::whir::{wire::WhirCommitment, WhirBits};
use jolt_transcript::Transcript;
use sha3::{Digest, Sha3_256};
use std::sync::Arc;

// keep: (a) commit schedule uses only sample counts and rejects layouts that cannot fit
#[test]
fn commit_schedule_geometry_is_checked() -> Result<(), WhirError> {
    let max_count = u32::MAX as usize;
    let boundaries = [0, 1, max_count, max_count.saturating_add(1), usize::MAX];
    let spread = (0..1024).map(|i| i * (usize::MAX / 1024));
    for count in boundaries.into_iter().chain(spread) {
        let schedule = commit_schedule(count);
        if count <= max_count {
            assert_eq!(schedule?.slot_counts(), (count as u32, 1, 0));
        } else {
            assert!(matches!(
                schedule,
                Err(WhirError::LengthOverflow {
                    part: WhirPart::CommitSamples
                })
            ));
        }
    }
    Ok(())
}

fn commit_fixture(log_rows: usize, row_count: usize) -> Result<Vec<u8>, WhirError> {
    let geometry = BitsGeometry { log_rows };
    let rows: Arc<[[u64; 4]]> = (1..=row_count as u64)
        .map(|row| std::array::from_fn(|lane| row.rotate_left(13 * lane as u32)))
        .collect::<Vec<_>>()
        .into();
    let mut prover = recorded_fixture(b"whir_commit_fixture");
    prover.append(&(log_rows as u64));
    let mut verifier = prover.fork();
    let (commitment, _) = commit(geometry, &rows, &mut prover)?;
    let mut bytes = Vec::new();
    commitment.write(&mut bytes);
    assert_eq!(bytes.get(..2), Some([0xff, 5].as_slice()));
    assert_eq!(
        WhirCommitment::read(&bytes, geometry),
        Some(commitment.clone())
    );
    let _ = WhirBits::verify_commit_with_schedule(
        geometry,
        Schedule::new(geometry)?,
        &commitment,
        &mut verifier,
    )?;
    assert_eq!(prover.state(), verifier.state());
    Ok(bytes)
}

// keep: (d) the exact and sampled commit wire has the verifier's transcript effects
#[test]
fn exact_and_sampled_commit_bytes() -> Result<(), WhirError> {
    let exact = commit_fixture(6, 64)?;
    let sampled = commit_fixture(12, 4096)?;
    assert_eq!(exact.len(), 2 + 32);
    assert_eq!(sampled.len(), 2 + 32 + 16 * OOD_SAMPLES);
    {
        let fingerprints: [[u8; 32]; 2] =
            [exact, sampled].map(|bytes| Sha3_256::digest(bytes).into());
        assert_eq!(
            fingerprints,
            [
                [
                    111, 46, 148, 128, 8, 233, 144, 112, 131, 133, 153, 96, 39, 144, 78, 67, 38,
                    33, 228, 155, 251, 254, 147, 118, 84, 110, 119, 24, 150, 171, 131, 70
                ],
                [
                    48, 204, 188, 213, 176, 61, 222, 51, 103, 254, 189, 14, 183, 240, 26, 137, 107,
                    91, 19, 91, 150, 86, 97, 204, 112, 105, 184, 20, 254, 34, 132, 114
                ]
            ]
        );
    }
    Ok(())
}
