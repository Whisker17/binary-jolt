use super::*;
use crate::{proof::stream::Stream, whir::verify::OpeningBody};

// keep: (e) Streamed openings authenticate exact hint slices and preserve the transcript.
#[test]
fn streamed_opening_preserves_transcript_and_authenticates_hints() {
    for t in [6, 16] {
        let geometry = BitsGeometry { log_rows: t };
        let schedule = Schedule::new(geometry).unwrap();
        let (commitment, mut proof) = zero_fixture_schedule(&schedule);
        let encode = |proof: &WhirOpeningProof| {
            let mut bytes = Vec::new();
            proof.write_body(&mut bytes, &schedule, false);
            bytes
        };
        let mut bytes = encode(&proof);
        let request = BitsOpening {
            geometry,
            column_point: &[F128::zero(); 8],
            row_point: &vec![F128::zero(); t],
            columns: &[F128::zero(); 256],
        };
        let streamed = |bytes: &[u8]| -> Result<Recording, WhirError> {
            let mut transcript = recording();
            let state = WhirBits::verify_commit(
                &(),
                HashSuite::Sha3_256,
                geometry,
                TraceOpening::Public,
                &commitment,
                &mut transcript,
            )?;
            let mut input = Stream::new(bytes, 0);
            let body = OpeningBody::streamed(&schedule, &state, &mut input)?;
            WhirBits::opening_body(
                &state,
                &request,
                body,
                &mut transcript,
                &mut MerkleScratch::default(),
            )?;
            input.finish().map_err(WhirError::wire)?;
            Ok(transcript)
        };
        let transcript = streamed(&bytes).unwrap();
        if t == 6 {
            assert_eq!(
                call_order(&transcript),
                "B32 B8 S8 D1 B32 B8 S8 D1 B32 B8 S8 D1 B32 B8 S8 D1 B32 B8 S8 D1 B128 B32 B8 S8 D1 B32 B8 S8 D1 B32 B8 S8 D1",
            );
        }
        assert!(matches!(
            streamed(&bytes[..bytes.len() - 1]),
            Err(WhirError::Wire { .. })
        ));
        bytes.push(0);
        assert!(matches!(streamed(&bytes), Err(WhirError::Wire { .. })));

        let original = proof.levels[0].leaves.clone();
        let mut lanes = original.lanes().to_vec();
        lanes[0] ^= 1;
        proof.levels[0].leaves = Leaves::new(lanes, original.width()).unwrap();
        assert!(matches!(
            streamed(&encode(&proof)),
            Err(WhirError::MerkleAuthentication { level: 0 })
        ));
        proof.levels[0].leaves = original;
        if let Some(digest) = proof.levels[0].digests.first_mut() {
            digest[0] ^= 1;
            assert!(matches!(
                streamed(&encode(&proof)),
                Err(WhirError::MerkleAuthentication { level: 0 })
            ));
        }
    }
}
