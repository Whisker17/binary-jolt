//! A consumer commits the bridge's packed bit layout and discharges every claim
//! without word-tail or slice-batch algebra outside the crate.
use binary_jolt_keccak_gkr::{
    gkr_schedule, prove, verify, Challenger, Opening, OutputClaim, Shape, TestChallenger,
    TranscriptPolicy, Witness, F128,
};
use jolt_field::{One, Zero};
use keccak::Keccak;

#[path = "support/transcript.rs"]
mod scheduled;

use scheduled::{tape, POLICY};

// Independent multilinear-evaluation oracle; it implements no GKR equations.
fn equality(point: &[F128]) -> Vec<F128> {
    let mut weights = vec![F128::one()];
    for &r in point {
        let n = weights.len();
        for i in 0..n {
            weights.push(weights[i] * r);
            weights[i] *= F128::one() + r;
        }
    }
    weights
}

// The bridge stores 32 lanes per state, little-endian bits, then instances.
// Evaluating this storage only requires a coordinate permutation from the API's
// documented Q(instance, slot, bit) order. No GKR algebra is needed here.
fn evaluate(bits: &[bool], n: usize, slots: usize, opening: &Opening) -> F128 {
    assert_eq!(opening.point.len(), n + slots + 6);
    let bit_weights = equality(&opening.point[n + slots..]);
    let lane_weights = equality(&opening.point[n..n + slots]);
    let instance_weights = equality(&opening.point[..n]);
    let mut value = F128::zero();
    for (instance, &wi) in instance_weights.iter().enumerate() {
        let mut state = F128::zero();
        for (slot, &wl) in lane_weights.iter().enumerate() {
            let base = (instance * (1 << slots) + slot) * 64;
            let word: F128 = bit_weights
                .iter()
                .enumerate()
                .filter(|(z, _)| bits[base + z])
                .map(|(_, &w)| w)
                .sum();
            state += wl * word;
        }
        value += wi * state;
    }
    value
}

#[test]
fn consumer_commits_and_discharges_complete_bit_table_claims() {
    let shape = Shape::new(9, 12).unwrap();
    let inputs: Vec<[u64; 25]> = (0..shape.n())
        .map(|i| {
            std::array::from_fn(|lane| {
                (i as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .rotate_left(u32::try_from(lane).unwrap())
            })
        })
        .collect();
    let witness = Witness::generate(shape, &inputs).unwrap();
    let words: Vec<_> = witness.committed().collect();
    let slots = 1 << shape.slot_log();
    let bits: Vec<_> = (0..shape.n() * slots * 64)
        .map(|index| {
            let (z, slot, instance) = (index % 64, index / 64 % slots, index / (64 * slots));
            words[slot * shape.n() + instance] >> z & 1 != 0
        })
        .collect();
    // The caller also commits the outputs used by its enclosing computation.
    let outputs: Vec<_> = inputs
        .iter()
        .map(|&input| {
            let mut output = input;
            Keccak::new().with_f1600(|f1600| f1600(&mut output));
            output
        })
        .collect();
    let output_bits: Vec<_> = outputs
        .iter()
        .flat_map(|state| {
            (0..32 * 64).map(move |i| i / 64 < 25 && state[i / 64] >> (i % 64) & 1 != 0)
        })
        .collect();
    // A deterministic test commitment digest; this example has no PCS.
    let mut digest = TestChallenger::new(b"consumer/commit-bits");
    for chunk in bits.chunks(128).chain(output_bits.chunks(128)) {
        let packed = chunk
            .iter()
            .enumerate()
            .fold(0u128, |acc, (i, &bit)| acc | (u128::from(bit) << i));
        digest.observe(F128::from_raw(packed));
    }
    let digest = digest.sample();
    let mut pc = TestChallenger::new(b"consumer");
    pc.observe(digest);
    let instance: Vec<_> = (0..shape.n_log()).map(|_| pc.sample()).collect();
    let output = OutputClaim::of_inputs(shape, &inputs, instance.clone()).unwrap();
    let (messages, expected, _) =
        prove(&mut tape(&mut pc, shape), &witness, &output, POLICY).unwrap();
    let mut vc = TestChallenger::new(b"consumer");
    vc.observe(digest);
    let verifier_instance: Vec<_> = (0..shape.n_log()).map(|_| vc.sample()).collect();
    assert_eq!(instance, verifier_instance);
    let claims = verify(&mut vc, shape, &output, &messages).unwrap();
    assert_eq!(claims, expected);
    assert_eq!(pc.sample(), vc.sample());
    let mut tampered = bits.clone();
    tampered[0] ^= true;
    for claim in claims.middle.iter().chain([&claims.inputs]) {
        assert_eq!(
            evaluate(&bits, shape.n_log(), shape.slot_log(), claim),
            claim.value
        );
        assert_ne!(
            evaluate(&tampered, shape.n_log(), shape.slot_log(), claim),
            claim.value
        );
    }
    assert_eq!(
        evaluate(&output_bits, shape.n_log(), 5, &claims.output),
        claims.output.value
    );
    let mut tampered_output = output_bits.clone();
    tampered_output[0] ^= true;
    assert_ne!(
        evaluate(&tampered_output, shape.n_log(), 5, &claims.output),
        claims.output.value
    );

    // The conversion must also expose a false caller-supplied output claim.
    let mut false_output = output.clone();
    false_output.lanes[0] += F128::one();
    let (_, false_claims, _) = prove(
        &mut tape(&mut TestChallenger::new(b"false-output"), shape),
        &witness,
        &false_output,
        POLICY,
    )
    .unwrap();
    assert_ne!(
        evaluate(&output_bits, shape.n_log(), 5, &false_claims.output),
        false_claims.output.value
    );
}
