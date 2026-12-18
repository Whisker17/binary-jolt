#![expect(clippy::unwrap_used, reason = "test assertions")]

use jolt_transcript::{record_digest_work, record_static_transcript, LaneWork};

#[test]
fn static_transcript_snapshots_require_an_active_scope() {
    use crate::{inspect_prover_lane_work, LaneKeccak};
    use jolt_transcript::{protocol_tag, session_id, ProverState};

    let transcript =
        ProverState::<LaneKeccak>::new(&session_id(), &protocol_tag(b"c3-static-work"));
    record_static_transcript(inspect_prover_lane_work(&transcript));
    let ((), empty) = record_digest_work(|| ()).unwrap();
    assert_eq!(empty.public_static_transcripts, [] as [LaneWork; 0]);
    let ((), observed) =
        record_digest_work(|| record_static_transcript(inspect_prover_lane_work(&transcript)))
            .unwrap();
    assert_eq!(
        observed.public_static_transcripts,
        [inspect_prover_lane_work(&transcript)]
    );
    assert_eq!(
        observed
            .public_static_transcripts
            .first()
            .unwrap()
            .initializations,
        1
    );
    assert_eq!(observed.finalized_hashes, 0);
    assert_eq!(observed.shake_hashes, 0);
}

#[test]
fn lane_counts_absorb_permutations_across_fast_and_partial_paths() {
    use spongefish::DuplexSpongeInterface;

    use crate::{LaneKeccak, LANE_RATE_BYTES as RATE};

    let mut sponge = LaneKeccak::default();
    let _ = sponge.absorb(&[0; RATE + 1]);
    assert_eq!(sponge.work_counts().permutations, 1);
    let _ = sponge.absorb(&[0; RATE - 1]);
    assert_eq!(sponge.work_counts().permutations, 1);
    let _ = sponge.squeeze(&mut [0; 8]);
    assert_eq!(sponge.work_counts().permutations, 2);
    let _ = sponge.absorb(&[0; 3 * RATE + 1]);
    assert_eq!(sponge.work_counts().permutations, 5);
    let _ = sponge.squeeze(&mut [0; RATE + 1]);
    assert_eq!(sponge.work_counts().permutations, 7);
    assert_eq!(sponge.work_counts().absorbed_bytes, 5 * RATE as u64 + 1);
    assert_eq!(sponge.work_counts().squeezed_bytes, RATE as u64 + 9);
}

#[test]
fn lane_owner_counts_empty_operations_and_clones_independently() {
    use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

    use crate::{LaneKeccak, LANE_RATE_BYTES};

    let mut sponge = LaneKeccak::init(&[0; 32]);
    let initial = sponge.work_counts();
    assert_eq!(initial.initializations, 1);
    assert_eq!(initial.absorb_calls, 1);
    assert_eq!(initial.absorbed_bytes, 32);
    assert_eq!(initial.permutations, 0);
    let before = sponge.inspect();
    let _ = sponge.absorb(&[]).squeeze(&mut []);
    assert_eq!(sponge.inspect(), before);
    assert_eq!(sponge.work_counts().empty_absorbs, 1);
    assert_eq!(sponge.work_counts().empty_squeezes, 1);
    let _ = sponge.absorb(&[0; LANE_RATE_BYTES - 32]);
    assert_eq!(sponge.work_counts().permutations, 0);
    let _ = sponge.squeeze(&mut [0; 137]);
    assert_eq!(sponge.work_counts().permutations, 2);
    assert_eq!(sponge.work_counts().squeezed_bytes, 137);
    let live = sponge.work_counts();
    let mut candidate = sponge.clone();
    let _ = candidate.absorb(&[0; 8]).squeeze(&mut [0; 8]);
    assert_eq!(sponge.work_counts(), live);
    assert_eq!(candidate.work_counts().permutations, 3);
}
