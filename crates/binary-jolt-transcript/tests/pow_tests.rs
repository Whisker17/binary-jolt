use binary_jolt_transcript::LaneKeccak;
use jolt_transcript::sponge_checks;

// keep: (e) the lane verifier rejects forged proof-of-work nonces.
#[test]
fn lane_sponge_grinds_and_rejects_forgeries() {
    sponge_checks::<LaneKeccak>();
}
