use crate::keccak::{along, BITS, LANES, LANE_VARS, LOCAL_VARS, STATE_SLOTS, WORD_VARS};
use crate::power::PowerField;
use crate::protocol::Claim;
use crate::prover::CpuBackend;
use crate::verify::ProofLayout;
use crate::witness::{slice_block, Extent, BLOCK, BLOCK_LEN, BLOCK_WORDS};
use crate::{
    primitives::{multilinear::eq_table, test_rng::Rng},
    transcript::test_challenger::TestChallenger,
    *,
};
use jolt_field::{CanonicalBytes, One, Zero};
use std::vec::IntoIter;

#[path = "../tests/support/transcript.rs"]
mod scheduled;
mod scheduled_ops;

use binary_jolt_transcript::schedule::{Failure, Op};
use scheduled::{tape, POLICY};

pub(crate) fn prove(
    ch: &mut dyn Challenger,
    witness: &Witness,
    output: &OutputClaim,
) -> Result<(Vec<F128>, Claims), ProveError> {
    crate::prove(&mut tape(ch, witness.shape), witness, output, POLICY)
        .map(|(messages, claims, _)| (messages, claims))
}

pub(crate) fn prove_with_backend<B: ProverBackend>(
    ch: &mut dyn Challenger,
    backend: &mut B,
    output: &OutputClaim,
) -> Result<(Vec<F128>, Claims), BackendError<B::Error>> {
    crate::prove_with_backend(&mut tape(ch, backend.shape()), backend, output, POLICY)
        .map(|(messages, claims, _)| (messages, claims))
}

#[test]
fn carryless_multiply_matches_the_portable_product() {
    use crate::primitives::packed::gf2_64::{mul_wide, portable};
    let mut rng = Rng::new(5);
    for (a, b) in [
        (0, 0),
        (u64::MAX, u64::MAX),
        (1 << 63, 1 << 63),
        (u64::MAX, 1),
    ]
    .into_iter()
    .chain((0..1000).map(|_| (rng.next_u64(), rng.next_u64())))
    {
        assert_eq!(mul_wide(a, b), portable(a, b), "{a:#x} * {b:#x}");
    }
}

#[test]
fn power_basis_preserves_field_arithmetic() {
    let mut rng = Rng::new(17);
    for _ in 0..5 {
        let s = rng.ext();
        let p = power::PowerField::new(s).unwrap();
        for _ in 0..100 {
            let a = rng.ext();
            let b = rng.ext();
            let ap = p.encode(a);
            let bp = p.encode(b);
            assert_eq!(p.to_field(&ap), a);
            assert_eq!(p.to_field(&p.mul_split(&ap, &p.split(&bp))), a * b);
        }
    }
    assert!(PowerField::new(F128::one()).is_none());
}

/// The sliced state after `round` rounds.
fn state_after(witness: &Witness, round: usize) -> Vec<u64> {
    let shape = witness.shape;
    let mut out = vec![0; shape.n_blocks() * BLOCK_LEN];
    for (block, rows) in out.as_chunks_mut::<BLOCK_LEN>().0.iter_mut().enumerate() {
        let states: Vec<_> = (block * BLOCK..(block + 1) * BLOCK)
            .map(|instance| {
                let mut state = witness.committed.state(shape, 0, instance);
                crate::round_state::forward(&mut state, 0..round);
                state
            })
            .collect();
        slice_block(rows, |i, lane| states[i][lane]);
    }
    out
}

/// A claim's value, from its definition.
pub(crate) fn evaluate(shape: Shape, states: &[Vec<u64>], claim: &Claim) -> F128 {
    let eq = eq_table(&claim.point);
    let mut acc = F128::zero();
    for (segment, state) in states.iter().enumerate() {
        for (g, block) in state.as_chunks::<BLOCK_LEN>().0.iter().enumerate() {
            for j in 0..BITS {
                let mut inner = F128::zero();
                for w in 0..BLOCK_WORDS {
                    let word = block[j * BLOCK_WORDS + w];
                    for p in 0..4 {
                        let within = 4 * w + p + 32 * g;
                        if within >= shape.n() / 16 {
                            continue;
                        }
                        let pack = within + (shape.n() / 16) * segment;
                        for i in 0..16 {
                            if word >> (16 * p + i) & 1 == 1 {
                                inner += eq[pack] * claim.mu[i];
                            }
                        }
                    }
                }
                acc += inner * claim.weights[j];
            }
        }
    }
    acc
}

/// The prover's layers end on a claim the committed inputs satisfy.
fn layers_round_trip(n_instances: usize, depth: usize) {
    let mut rng = Rng::new(21 + depth as u64);
    let inputs: Vec<[u64; LANES]> = (0..n_instances)
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let shape = Shape::new(
        n_instances.max(512).next_power_of_two().ilog2() as usize,
        depth,
    )
    .unwrap();
    let witness = Witness::generate(shape, &inputs).unwrap();
    let output = OutputClaim::of_inputs(shape, &inputs, rng.ext_vec(shape.n_log())).unwrap();
    let mut backend = CpuBackend::new(&witness).unwrap();
    let segment_ends: Vec<_> = (0..shape.segments())
        .map(|m| state_after(&witness, depth * (m + 1)))
        .collect();
    let segment_inputs: Vec<_> = (0..shape.segments())
        .map(|m| state_after(&witness, depth * m))
        .collect();

    let mut ch = TestChallenger::new(b"keccak-gkr-test");
    let plan = gkr_schedule(shape, POLICY).unwrap();
    let mut tape = tape(&mut ch, shape);
    let mut proving = plan.prove_head(&mut tape, &mut backend, &output).unwrap();
    let first_claim = proving.layer_claim().unwrap();
    assert_eq!(
        first_claim.value,
        evaluate(shape, &segment_ends, first_claim),
        "the prover's first claim holds"
    );
    for _ in 0..depth {
        proving.prove_layer(&mut tape).unwrap();
    }
    let claim = proving.layer_claim().unwrap();
    assert_eq!(
        claim.value,
        evaluate(shape, &segment_inputs, claim),
        "the prover's last claim holds"
    );
    let _ = proving.prove_tail(&mut tape).unwrap();
}

#[test]
fn layers_reduce_segment_ends_to_inputs() {
    layers_round_trip(700, 8);
}

#[test]
fn one_segment_and_two_blocks() {
    layers_round_trip(1024, 24);
}

pub(crate) fn setup(n: usize, depth: usize) -> (Witness, OutputClaim) {
    let mut rng = Rng::new(77);
    let inputs: Vec<[u64; 25]> = (0..n)
        .map(|_| std::array::from_fn(|_| rng.next_u64()))
        .collect();
    let shape = Shape::new(n.max(512).next_power_of_two().ilog2() as usize, depth).unwrap();
    let witness = Witness::generate(shape, &inputs).unwrap();
    let output = OutputClaim::of_inputs(shape, &inputs, rng.ext_vec(shape.n_log())).unwrap();
    (witness, output)
}

pub(crate) fn transcript(witness: &Witness, output: &OutputClaim) -> TestChallenger {
    let mut digest = TestChallenger::new(b"committed-words");
    for word in witness.committed() {
        digest.observe(F128::from_raw(u128::from(word)));
    }
    let mut ch = TestChallenger::new(b"gkr-test");
    ch.observe(digest.sample());
    for &coordinate in &output.instance {
        ch.observe(coordinate);
    }
    ch
}

fn evaluate_bits(witness: &Witness, opening: &Opening) -> F128 {
    let split = witness.shape.stack_log();
    let weights = eq_table(&opening.point[..split]);
    let bits = eq_table(&opening.point[split..]);
    witness
        .committed()
        .zip(weights)
        .map(|(word, weight)| {
            weight
                * bits
                    .iter()
                    .enumerate()
                    .filter(|(z, _)| word >> z & 1 == 1)
                    .map(|(_, &w)| w)
                    .sum::<F128>()
        })
        .sum()
}

pub(crate) fn endpoints_hold(witness: &Witness, claims: &Claims) -> bool {
    claims
        .middle
        .iter()
        .chain([&claims.inputs])
        .all(|c| evaluate_bits(witness, c) == c.value)
}

#[test]
fn proof_verifies_against_the_commitment() {
    for (n, depth) in [(600, 8), (1024, 24), (8192, 12), (8192, 6)] {
        let (witness, output) = setup(n, depth);
        let mut pc = transcript(&witness, &output);
        let (messages, expected) = prove(&mut pc, &witness, &output).unwrap();
        let mut vc = transcript(&witness, &output);
        let claims = verify(&mut vc, witness.shape, &output, &messages).unwrap();
        assert_eq!(claims, expected);
        assert_eq!(pc.sample(), vc.sample());
        assert!(endpoints_hold(&witness, &claims));
    }
}

fn verified_backend_proof(
    witness: &Witness,
    output: &OutputClaim,
    backend: &mut CpuBackend<'_, Vec<u64>>,
) -> Vec<u8> {
    let mut ch = transcript(witness, output);
    let (messages, expected) = prove_with_backend(&mut ch.clone(), backend, output).unwrap();
    let claims = verify(&mut ch, witness.shape, output, &messages).unwrap();
    assert_eq!(claims, expected);
    assert!(endpoints_hold(witness, &claims));
    let mut bytes = vec![0; messages.len() * F128::NUM_BYTES];
    let (chunks, _) = bytes.as_chunks_mut::<{ F128::NUM_BYTES }>();
    for (message, dst) in messages.iter().zip(chunks) {
        message.to_bytes_le(dst);
    }
    bytes
}

// keep: (b) A second proof must restore the segment ends after the input opening.
#[test]
fn cpu_backend_proves_twice() {
    let (witness, output) = setup(BLOCK, 12);
    let zeros = vec![[0; LANES]; BLOCK];
    let zero_witness = Witness::generate(witness.shape, &zeros).unwrap();
    let zero_output =
        OutputClaim::of_inputs(witness.shape, &zeros, output.instance.clone()).unwrap();
    for (witness, output) in [(witness, output), (zero_witness, zero_output)] {
        let mut backend = witness.cpu_backend().unwrap();
        let first = verified_backend_proof(&witness, &output, &mut backend);
        assert_eq!(
            first,
            verified_backend_proof(&witness, &output, &mut backend)
        );
    }
}

// keep: (b) Restarting a partial walk must restore the segment ends after inverse steps.
#[test]
fn cpu_backend_restarts_an_incomplete_walk() {
    let (witness, output) = setup(BLOCK, 12);
    let mut backend = witness.cpu_backend().unwrap();
    {
        let plan = gkr_schedule(witness.shape, POLICY).unwrap();
        let mut ch = transcript(&witness, &output);
        let mut tape = tape(&mut ch, witness.shape);
        let mut walk = plan.prove_head(&mut tape, &mut backend, &output).unwrap();
        walk.prove_layer(&mut tape).unwrap();
        walk.prove_layer(&mut tape).unwrap();
    }
    let mut fresh = witness.cpu_backend().unwrap();
    assert_eq!(
        verified_backend_proof(&witness, &output, &mut backend),
        verified_backend_proof(&witness, &output, &mut fresh),
    );
}

#[test]
fn every_message_mutation_is_rejected() {
    let (witness, output) = setup(512, 12);
    let initial = transcript(&witness, &output);
    let (messages, _) = prove(&mut initial.clone(), &witness, &output).unwrap();
    for at in 0..messages.len() {
        let mut bad = messages.clone();
        bad[at] += F128::one();
        assert!(
            verify(&mut initial.clone(), witness.shape, &output, &bad).is_err(),
            "message {at}"
        );
    }
}

#[test]
fn a_broken_committed_state_is_rejected() {
    let (mut witness, output) = setup(600, 6);
    let (honest, _) = setup(600, 6);
    for slot in [3, 32 + 3, 64 + 3, 96 + 3] {
        let at = slot * witness.shape.n() + 17;
        witness.committed[at] ^= 1 << 40;
        let (messages, _) = {
            let mut backend = CpuBackend::new(&honest).unwrap();
            backend.committed = &witness.committed;
            prove_with_backend(&mut transcript(&witness, &output), &mut backend, &output).unwrap()
        };
        let result = verify(
            &mut transcript(&witness, &output),
            witness.shape,
            &output,
            &messages,
        );
        assert!(
            result.is_err() || !endpoints_hold(&witness, &result.unwrap()),
            "slot {slot}"
        );
        witness.committed[at] ^= 1 << 40;
    }
}

#[test]
fn false_output_with_true_committed_witness_is_rejected() {
    let (witness, mut output) = setup(512, 12);
    output.lanes[7] += F128::one();
    let (messages, claims) = prove(&mut transcript(&witness, &output), &witness, &output).unwrap();
    assert!(endpoints_hold(&witness, &claims));
    assert!(verify(
        &mut transcript(&witness, &output),
        witness.shape,
        &output,
        &messages
    )
    .is_err());
}

#[test]
fn orthogonal_output_forgery_is_bound() {
    let (witness, output) = setup(512, 12);
    let (messages, claims) = prove(&mut transcript(&witness, &output), &witness, &output).unwrap();
    let weights = eq_table(claims.lane_point());
    let mut forged = output.lanes;
    forged[0] += weights[1];
    forged[1] += weights[0];
    assert_ne!(forged, output.lanes);
    assert_eq!(
        primitives::multilinear::dot(&weights[..25], &forged),
        primitives::multilinear::dot(&weights[..25], &output.lanes)
    );
    assert!(verify(
        &mut transcript(&witness, &output),
        witness.shape,
        &OutputClaim {
            instance: output.instance.clone(),
            lanes: forged
        },
        &messages
    )
    .is_err());
}

// Replay fixes future challenges to isolate each algebraic check from Fiat–Shamir
// propagation. This deliberately noncryptographic challenger is only a test oracle.
struct Record {
    inner: TestChallenger,
    samples: Vec<F128>,
}
impl Challenger for Record {
    fn observe_label(&mut self, label: &[u8]) {
        self.inner.observe_label(label);
    }
    fn observe(&mut self, x: F128) {
        self.inner.observe(x);
    }
    fn sample(&mut self) -> F128 {
        let x = self.inner.sample();
        self.samples.push(x);
        x
    }
    fn redraw(&mut self) -> F128 {
        self.sample()
    }
}
struct Replay(IntoIter<F128>);
impl Challenger for Replay {
    fn observe_label(&mut self, _: &[u8]) {}
    fn observe(&mut self, _: F128) {}
    fn sample(&mut self) -> F128 {
        self.0.next().unwrap()
    }
    fn redraw(&mut self) -> F128 {
        self.sample()
    }
}

#[test]
fn each_terminal_check_rejects_its_own_inconsistency() {
    let (witness, output) = setup(512, 12);
    let mut ch = Record {
        inner: transcript(&witness, &output),
        samples: Vec::new(),
    };
    let (messages, _) = prove(&mut ch, &witness, &output).unwrap();
    let shape = witness.shape;
    assert_eq!(messages.len(), shape.proof_len());
    let layout = ProofLayout::new(shape);
    let mut cases = Vec::new();
    for step in 0..shape.depth() {
        cases.push((layout.position_terminal(step), VerifierError::KeccakLayer));
        cases.push((layout.product(step), VerifierError::KeccakProduct));
    }
    cases.push((layout.middle_word(), VerifierError::KeccakMiddleOpening));
    cases.push((messages.len() - 1, VerifierError::KeccakInputOpening));
    // Fixed challenges ensure a missing check cannot hide behind transcript drift.
    for (at, expected) in cases {
        let mut bad = messages.clone();
        bad[at] += F128::one();
        let result = verify(
            &mut Replay(ch.samples.clone().into_iter()),
            witness.shape,
            &output,
            &bad,
        );
        assert_eq!(result, Err(expected), "message {at}");
    }
}

struct FixedPrefix<I> {
    ch: TestChallenger,
    prefix: I,
}
impl<I: Iterator<Item = F128>> Challenger for FixedPrefix<I> {
    fn observe_label(&mut self, x: &[u8]) {
        self.ch.observe_label(x);
    }
    fn observe(&mut self, x: F128) {
        self.ch.observe(x);
    }
    fn sample(&mut self) -> F128 {
        let x = self.ch.sample();
        self.prefix.next().unwrap_or(x)
    }
    fn redraw(&mut self) -> F128 {
        self.sample()
    }
}

#[test]
fn zero_instance_and_segment_coordinates_work() {
    let (witness, mut output) = setup(512, 12);
    output.instance.fill(F128::zero());
    // The true output at instance zero is obtained independently from the words.
    let words: Vec<_> = witness.committed().collect();
    let mut state = std::array::from_fn(|lane| words[lane * witness.shape.n()]);
    binary_jolt_keccak_f::permute_one(&mut state);
    output.lanes = state.map(|word| F128::from_raw(u128::from(word)));
    let make = || FixedPrefix {
        ch: transcript(&witness, &output),
        prefix: [F128::zero()].into_iter(),
    };
    let (messages, claims) = prove(&mut make(), &witness, &output).unwrap();
    assert_eq!(
        verify(&mut make(), witness.shape, &output, &messages).unwrap(),
        claims
    );
    assert!(endpoints_hold(&witness, &claims));
}

// keep: (c) the verifier and committed words check live and padded groups across later folds.
#[test]
fn absent_segment_group_matches_verifier_and_commitment() {
    let (witness, output) = setup(4096, 8);
    for low in [F128::zero(), F128::one()] {
        let make = || FixedPrefix {
            ch: transcript(&witness, &output),
            prefix: [low, F128::one()].into_iter(),
        };
        let (messages, claims) = prove(&mut make(), &witness, &output).unwrap();
        assert_eq!(
            verify(&mut make(), witness.shape, &output, &messages).unwrap(),
            claims
        );
        assert!(endpoints_hold(&witness, &claims));
    }
}

#[test]
fn word_tail_matches_each_basis_bit() {
    let opening = claims::word_claim(Vec::new(), F128::one());
    let weights = eq_table(&opening.point);
    let gamma = F128::from_raw(u128::from(u64::MAX));
    for (z, weight) in weights.into_iter().enumerate() {
        assert_eq!(gamma * weight, F128::from_raw(1 << z));
    }
    assert_eq!(gamma * opening.value, F128::one());
}

#[test]
fn malformed_lengths_are_errors() {
    let (witness, output) = setup(512, 12);
    let initial = transcript(&witness, &output);
    let (messages, _) = prove(&mut initial.clone(), &witness, &output).unwrap();
    for at in 0..messages.len() {
        assert_eq!(
            verify(
                &mut initial.clone(),
                witness.shape,
                &output,
                &messages[..at]
            ),
            Err(VerifierError::Truncated)
        );
    }
    let mut long = messages.clone();
    long.push(F128::zero());
    assert_eq!(
        verify(&mut initial.clone(), witness.shape, &output, &long),
        Err(VerifierError::Trailing)
    );
    for n in [0, 8, 10] {
        assert_eq!(
            verify(
                &mut initial.clone(),
                witness.shape,
                &OutputClaim {
                    instance: vec![F128::zero(); n],
                    lanes: output.lanes
                },
                &messages
            ),
            Err(VerifierError::Shape)
        );
    }
}

#[test]
fn partial_witness_blocks_roundtrip() {
    let mut rng = Rng::new(39);
    for (log, depth, count) in [
        (9, 1, 509),
        (9, 2, 509),
        (9, 3, 509),
        (9, 4, 509),
        (9, 6, 509),
        (9, 8, 509),
        (9, 12, 509),
        (9, 24, 509),
        (10, 8, 1021),
        (11, 6, 2045),
        (10, 8, 0),
        (11, 6, 513),
    ] {
        let shape = Shape::new(log, depth).unwrap();
        let inputs: Vec<[u64; 25]> = (0..count)
            .map(|_| std::array::from_fn(|_| rng.next_u64()))
            .collect();
        let witness = Witness::generate(shape, &inputs).unwrap();
        let output = OutputClaim::of_inputs(shape, &inputs, rng.ext_vec(log)).unwrap();
        let (messages, claims) =
            prove(&mut transcript(&witness, &output), &witness, &output).unwrap();
        let got = verify(
            &mut transcript(&witness, &output),
            shape,
            &output,
            &messages,
        )
        .unwrap();
        assert_eq!(claims, got);
        assert!(endpoints_hold(&witness, &claims));
    }
}

#[test]
fn partial_blocks_match_independent_layer_oracle() {
    layers_round_trip(64, 8);
    layers_round_trip(256, 24);
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TranscriptEvent {
    Label(Vec<u8>),
    Observe(F128),
    Sample,
    Redraw,
}
struct RecordingChallenger {
    inner: TestChallenger,
    events: Vec<TranscriptEvent>,
}
impl Challenger for RecordingChallenger {
    fn observe_label(&mut self, label: &[u8]) {
        self.events.push(TranscriptEvent::Label(label.to_vec()));
        self.inner.observe_label(label);
    }
    fn observe(&mut self, value: F128) {
        self.events.push(TranscriptEvent::Observe(value));
        self.inner.observe(value);
    }
    fn sample(&mut self) -> F128 {
        self.events.push(TranscriptEvent::Sample);
        self.inner.sample()
    }
    fn redraw(&mut self) -> F128 {
        self.events.push(TranscriptEvent::Redraw);
        self.inner.redraw()
    }
}

#[test]
fn transcript_observations_follow_the_protocol_schedule() {
    use TranscriptEvent::{Label, Observe, Sample};
    for depth in [12, 24, 8] {
        let (witness, output) = setup(512, depth);
        let shape = witness.shape;
        let make = || RecordingChallenger {
            inner: transcript(&witness, &output),
            events: Vec::new(),
        };
        let mut pc = make();
        let (messages, expected_claims) = prove(&mut pc, &witness, &output).unwrap();
        assert_eq!(messages.len(), shape.proof_len());
        let mut expected = vec![
            Label(GKR_DOMAIN.to_vec()),
            Observe(F128::from_raw(shape.n_log() as u128)),
            Observe(F128::from_raw(depth as u128)),
        ];
        expected.extend(output.lanes.map(Observe));
        expected.extend(vec![Sample; shape.seg_log() + LANE_VARS]);
        let mut messages_iter = messages.iter().copied();
        let mut observe = |events: &mut Vec<_>, count| {
            for _ in 0..count {
                events.push(Observe(messages_iter.next().unwrap()));
            }
        };
        if shape.segments() > 1 {
            observe(&mut expected, 1);
        } // c_M
        for _ in 0..depth {
            observe(&mut expected, 47);
            expected.push(Sample); // product evaluation
            for _ in 0..shape.y_vars() {
                observe(&mut expected, 2);
                expected.push(Sample);
            }
            for _ in 0..LOCAL_VARS {
                observe(&mut expected, 3);
                expected.push(Sample);
            }
            observe(&mut expected, 3);
            expected.push(Sample); // shifted-table batch
        }
        if shape.segments() > 1 {
            for _ in 0..shape.slot_log() {
                observe(&mut expected, 2);
                expected.push(Sample);
            }
            observe(&mut expected, 1); // middle word
        }
        for _ in 0..4 + shape.slot_log() {
            observe(&mut expected, 2);
            expected.push(Sample);
        }
        observe(&mut expected, 64); // every slice precedes its batching challenges
        expected.extend(vec![Sample; WORD_VARS]);
        assert_eq!(messages_iter.next(), None);
        assert_eq!(pc.events, expected, "prover depth {depth}");
        let mut vc = make();
        assert_eq!(
            verify(&mut vc, shape, &output, &messages).unwrap(),
            expected_claims
        );
        assert_eq!(vc.events, expected, "verifier depth {depth}");
    }
}

#[test]
fn degenerate_coordinates_in_every_layer_preserve_completeness() {
    for depth in [12, 24] {
        let (witness, output) = setup(512, depth);
        let shape = witness.shape;
        let mut ch = Record {
            inner: transcript(&witness, &output),
            samples: Vec::new(),
        };
        let _proof = prove(&mut ch, &witness, &output).unwrap();
        let first_product = shape.seg_log() + LANE_VARS;
        let layer_samples = 1 + shape.y_vars() + LOCAL_VARS + 1;
        for coordinate in [F128::zero(), F128::one()] {
            let mut samples = vec![coordinate; ch.samples.len()];
            // Only product-evaluation challenges need full field degree. Every other
            // challenge may be zero or one, including coordinates of later layers
            // and equality factors that vanish. This exercises the direct h(1) path.
            for step in 0..depth {
                let index = first_product + step * layer_samples;
                samples[index] = ch.samples[index];
            }
            let (messages, claims) =
                prove(&mut Replay(samples.clone().into_iter()), &witness, &output).unwrap();
            let actual =
                verify(&mut Replay(samples.into_iter()), shape, &output, &messages).unwrap();
            assert_eq!(actual, claims);
            assert!(endpoints_hold(&witness, &claims));
        }
    }
}

#[test]
fn single_zero_coordinates_preserve_completeness() {
    // Bound the tiny fixtures' Rayon overhead independently of the host's core count.
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(|| {
            for depth in [12, 24] {
                let (witness, output) = setup(512, depth);
                let shape = witness.shape;
                let mut ch = Record {
                    inner: transcript(&witness, &output),
                    samples: Vec::new(),
                };
                let _proof = prove(&mut ch, &witness, &output).unwrap();
                // Build the caller's separate output bit table using the native permutation.
                let mut output_words = vec![0; shape.n() * STATE_SLOTS];
                for i in 0..shape.n() {
                    let mut state = std::array::from_fn(|l| witness.committed[l * shape.n() + i]);
                    binary_jolt_keccak_f::permute_one(&mut state);
                    for (l, word) in state.into_iter().enumerate() {
                        output_words[l * shape.n() + i] = word;
                    }
                }
                let first_product = shape.seg_log() + LANE_VARS;
                let layer_samples = 1 + shape.y_vars() + LOCAL_VARS + 1;
                let mut indices = Vec::new();
                // The initial segment coordinate feeds the first layer's fold path.
                indices.extend(0..shape.seg_log());
                for step in 0..depth {
                    let first_sumcheck = first_product + step * layer_samples + 1;
                    indices.push(first_sumcheck);
                    if step + 1 < depth {
                        // These become the next layer's incoming table/fold coordinates.
                        // Earlier pack coordinates use the division-free skipped rounds.
                        indices.extend(
                            first_sumcheck + kernels::SKIP..first_sumcheck + shape.y_vars(),
                        );
                    }
                }
                for index in indices {
                    let mut samples = ch.samples.clone();
                    assert_ne!(samples[index], F128::zero());
                    samples[index] = F128::zero();
                    // Every other challenge stays honest, including the nonzero sample
                    // that evaluates the direct h(1) coefficient in the following layer.
                    let (messages, claims) =
                        prove(&mut Replay(samples.clone().into_iter()), &witness, &output).unwrap();
                    let actual =
                        verify(&mut Replay(samples.into_iter()), shape, &output, &messages)
                            .unwrap_or_else(|e| panic!("depth {depth}, sample {index}: {e:?}"));
                    assert_eq!(actual, claims, "depth {depth}, sample {index}");
                    assert!(
                        endpoints_hold(&witness, &actual),
                        "depth {depth}, sample {index}"
                    );
                    let split = shape.n_log() + LANE_VARS;
                    let weights = eq_table(&actual.output.point[..split]);
                    let bits = eq_table(&actual.output.point[split..]);
                    let value: F128 = output_words
                        .iter()
                        .zip(weights)
                        .map(|(&word, weight)| {
                            weight
                                * bits
                                    .iter()
                                    .enumerate()
                                    .filter(|(z, _)| word >> z & 1 == 1)
                                    .map(|(_, &bit)| bit)
                                    .sum::<F128>()
                        })
                        .sum();
                    assert_eq!(value, actual.output.value, "depth {depth}, sample {index}");
                }
            }
        });
}

/// Records every challenge in call order and returns `forced` in place of the
/// product sample at call `at` and the redraws that follow it.
struct Forced {
    inner: TestChallenger,
    at: usize,
    values: IntoIter<F128>,
    calls: usize,
    draws: Vec<F128>,
    redraws: usize,
}
impl Forced {
    fn new(inner: TestChallenger, at: usize, forced: Vec<F128>) -> Self {
        Self {
            inner,
            at,
            values: forced.into_iter(),
            calls: 0,
            draws: Vec::new(),
            redraws: 0,
        }
    }
    fn draw(&mut self, honest: F128, forced: bool) -> F128 {
        let x = if forced {
            self.values.next().unwrap_or(honest)
        } else {
            honest
        };
        self.draws.push(x);
        x
    }
}
impl Challenger for Forced {
    fn observe_label(&mut self, label: &[u8]) {
        self.inner.observe_label(label);
    }
    fn observe(&mut self, x: F128) {
        self.inner.observe(x);
    }
    fn sample(&mut self) -> F128 {
        self.calls += 1;
        let honest = self.inner.sample();
        self.draw(honest, self.calls - 1 == self.at)
    }
    fn redraw(&mut self) -> F128 {
        self.redraws += 1;
        let honest = self.inner.redraw();
        self.draw(honest, true)
    }
}

// keep: (c) the pack/segment rounds send the cofactor without the equality prefix, checked by brute force
#[test]
fn equality_rounds_send_the_unscaled_cofactor() {
    let (witness, output) = setup(512, 12);
    let shape = witness.shape;
    let mut backend = CpuBackend::new(&witness).unwrap();
    let mut ch = Record {
        inner: transcript(&witness, &output),
        samples: Vec::new(),
    };
    let (messages, _) = prove_with_backend(&mut ch, &mut backend, &output).unwrap();
    let messages = &messages[ProofLayout::new(shape).product(0)..];
    let (segment, draws) = ch.samples.split_at(shape.seg_log());
    let (lane, draws) = draws.split_at(LANE_VARS);
    let claim = first(shape, &output, segment, lane);
    let (s, rho) = (draws[0], draws[1]);

    // T[y][j]: bit j of every instance of pack y before chi, embedded at s.
    let mu = protocol::mu_at(s);
    let kappa: F128 = mu.iter().copied().sum();
    let packs = shape.n() / 16;
    let mut table = vec![vec![F128::zero(); BITS]; 1 << shape.y_vars()];
    let mut extent = Extent::from_committed(&witness).unwrap();
    extent.advance(0, &witness.committed);
    for segment in 0..shape.segments() {
        for g in 0..shape.n_blocks() {
            let block = extent.block(segment, g);
            for j in 0..BITS {
                for w in 0..BLOCK_WORDS {
                    for p in 0..4 {
                        let within = 4 * w + p + 32 * g;
                        if within >= packs {
                            continue;
                        }
                        let word = block[j * BLOCK_WORDS + w] >> (16 * p);
                        table[within + packs * segment][j] += (0..16)
                            .filter(|i| word >> i & 1 == 1)
                            .map(|i| mu[i])
                            .sum::<F128>();
                    }
                }
            }
        }
    }
    let chi = |t: &[F128]| -> F128 {
        (0..BITS)
            .map(|j| claim.weights[j] * (kappa * t[j] + (kappa + t[along(j, 1)]) * t[along(j, 2)]))
            .sum()
    };
    let eq = eq_table(&claim.point);
    let total: F128 = table.iter().zip(&eq).map(|(t, &e)| e * chi(t)).sum();
    assert_eq!(
        total,
        primitives::multilinear::poly_eval(&messages[..47], s)
    );

    // The cofactor of the round on the table's low variable, as [c1, c2]: the
    // constant is the round's sum at 0, the leading term the product of differences.
    let round = |table: &[Vec<F128>], rest: &[F128]| -> [F128; 2] {
        let eq = eq_table(rest);
        let (mut zero, mut one, mut leading) = (F128::zero(), F128::zero(), F128::zero());
        for (pair, &e) in table.chunks(2).zip(&eq) {
            zero += e * chi(&pair[0]);
            one += e * chi(&pair[1]);
            let delta: Vec<F128> = (0..BITS).map(|j| pair[0][j] + pair[1][j]).collect();
            leading += e
                * (0..BITS)
                    .map(|j| claim.weights[j] * delta[along(j, 1)] * delta[along(j, 2)])
                    .sum::<F128>();
        }
        [zero + one + leading, leading]
    };
    let bound: Vec<Vec<F128>> = table
        .chunks(2)
        .map(|pair| {
            (0..BITS)
                .map(|j| pair[0][j] + rho * (pair[0][j] + pair[1][j]))
                .collect()
        })
        .collect();
    assert_eq!(messages[47..49], round(&table, &claim.point[1..]));
    assert_eq!(messages[49..51], round(&bound, &claim.point[2..]));
}

// keep: (e) the verifier rejects a round sent in the old prefix-scaled convention
#[test]
fn a_prefix_scaled_round_is_rejected() {
    let (witness, output) = setup(512, 12);
    let shape = witness.shape;
    let mut ch = Record {
        inner: transcript(&witness, &output),
        samples: Vec::new(),
    };
    let (messages, _) = prove(&mut ch, &witness, &output).unwrap();
    let first_round = ProofLayout::new(shape).product(0) + 47;
    let r = output.instance[4];
    let rho = ch.samples[shape.seg_log() + LANE_VARS + 1];
    let mut bad = messages.clone();
    for message in &mut bad[first_round + 2..first_round + 4] {
        *message *= F128::one() + r + rho;
    }
    let replay = |messages: &[F128]| {
        verify(
            &mut Replay(ch.samples.clone().into_iter()),
            shape,
            &output,
            messages,
        )
    };
    assert!(replay(&messages).is_ok());
    assert_eq!(replay(&bad), Err(VerifierError::KeccakLayer));
}

// keep: (a) a proper-subfield product sample is redrawn on both sides from the same transcript
#[test]
fn subfield_product_samples_are_redrawn() {
    let (witness, output) = setup(512, 12);
    let shape = witness.shape;
    let product = shape.seg_log() + LANE_VARS + 1 + shape.y_vars() + LOCAL_VARS + 1;
    let make = || Forced::new(transcript(&witness, &output), product, vec![F128::one()]);
    let mut pc = make();
    let (messages, claims) = prove(&mut pc, &witness, &output).unwrap();
    let mut vc = make();
    assert_eq!(verify(&mut vc, shape, &output, &messages).unwrap(), claims);
    assert_eq!((pc.redraws, vc.redraws), (1, 1));
    assert_eq!(pc.draws, vc.draws);
    assert!(endpoints_hold(&witness, &claims));
    // The layer runs on the redrawn value: replaying the draws without the
    // subfield element gives the same proof.
    let mut draws = pc.draws.clone();
    assert_eq!(draws.remove(product), F128::one());
    assert_eq!(
        prove(&mut Replay(draws.into_iter()), &witness, &output).unwrap(),
        (messages, claims)
    );
}

// keep: (e) four subfield draws end proving and verification with a typed error
#[test]
fn four_subfield_product_samples_are_rejected() {
    let (witness, output) = setup(512, 12);
    let shape = witness.shape;
    let (messages, _) = prove(&mut transcript(&witness, &output), &witness, &output).unwrap();
    let product = shape.seg_log() + LANE_VARS;
    let subfield = vec![F128::zero(), F128::one(), F128::zero(), F128::one()];
    let make = || Forced::new(transcript(&witness, &output), product, subfield.clone());
    let mut pc = make();
    let plan = gkr_schedule(shape, POLICY).unwrap();
    let op_index = plan
        .schedule()
        .ops()
        .iter()
        .position(|op| matches!(op, Op::SqueezeFiltered { .. }))
        .unwrap();
    let Err(ProveError::Schedule(error)) = prove(&mut pc, &witness, &output) else {
        panic!("the filtered draw must report exhaustion");
    };
    assert_eq!(error.kind, Failure::DrawExhausted);
    assert_eq!(error.op_index, op_index);
    let mut vc = make();
    assert_eq!(
        verify(&mut vc, shape, &output, &messages),
        Err(VerifierError::SubfieldChallenge)
    );
    assert_eq!((pc.redraws, vc.redraws), (3, 3));
}
