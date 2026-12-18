use binary_jolt_verifier::bitz::plan::{plan, BitzVersion, IntegerClass, IntegerShape};
use sha3::{Digest, Sha3_256};

// keep: (d) pin the Epoch 5 BitZ plans for the retired MUL and MULHU fixture shapes
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the retired fixtures all have an admitted plan"
)]
fn online_schedule_matches_the_retired_pinned_schedule() {
    let hashes = [
        (20, 62_965, 60_000),
        (24, 965_171, 920_000),
        (26, 3_860_709, 3_680_000),
    ]
    .map(|(log_T, mul, mulhu)| {
        let counts = IntegerClass::ALL.map(|class| match class {
            IntegerClass::Mul => mul,
            IntegerClass::Mulhu => mulhu,
            _ => 0,
        });
        let shape = IntegerShape { counts, log_T };
        let plan = plan(&shape, &BitzVersion::DEFAULT).unwrap().unwrap();
        hex::encode(Sha3_256::digest(serde_json::to_vec(&plan).unwrap()))
    });
    assert_eq!(
        hashes,
        [
            "f550d1434faa114a8d174349162b6a09601ebe18e451142be60a8694e72caa3b",
            "1c9b283b0a78d5aec30cb49c63a0d17ae15054172ec38f23630fbcd9005d9683",
            "c5a2c1b9d762a5c1a7ac1dfe18177cd65998851e81e73a4947f1d1f54e499c09",
        ],
    );
}
