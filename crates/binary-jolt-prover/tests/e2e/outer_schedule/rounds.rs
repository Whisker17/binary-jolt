//! Round messages and grinding against an independent sponge.

use binary_jolt_transcript::sumcheck::{BinaryDegreeSchedule, BINARY_ROUND_ENCODING};
use binary_jolt_transcript::{inspect_prover_lane, LaneKeccak, StockKeccakInspection};
use binary_jolt_verifier::{
    bitz::{
        exponent::{
            gkr::{verify_forest_proof, ForestClaim},
            proof::ProofWriter,
            BitzError,
        },
        plan::TreeShape,
    },
    transcript::{absorb, Fields128},
};
use jolt_field::{One, Zero, F128};
use jolt_poly::{Point, UnivariatePoly};
use jolt_sumcheck::{
    prove_batch, prove_single, round_pow_bits, verify_single, BatchMember, BatchPrelude,
    ClearSumcheckRecorder, DegreeSchedule, ProveRounds, SequentialRounds, SingleFormat,
    SingleInstance, SumcheckError, SumcheckRecorder,
};
use jolt_transcript::{
    protocol_tag, session_id, FieldTranscript, PrivateChannel, ProverState, ProverTranscript,
};

fn transcript() -> ProverState<LaneKeccak> {
    ProverState::new(&session_id(), &protocol_tag(b"binary-round-fixture"))
}
fn reference() -> StockKeccakInspection {
    let mut stock = StockKeccakInspection::new(session_id().as_ref().try_into().unwrap());
    stock.absorb(&protocol_tag(b"binary-round-fixture"));
    stock
}
fn polynomial(values: &[u128]) -> UnivariatePoly<F128> {
    UnivariatePoly::new(values.iter().copied().map(F128::from_raw).collect())
}
/// Sends one fixed round message.
struct Fixed(&'static [u128]);

impl ProveRounds<F128> for Fixed {
    fn num_rounds(&self) -> usize {
        1
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        _: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        assert_eq!((bind, round), (None, 0));
        Ok(polynomial(self.0))
    }
    fn finish_rounds(&mut self, _: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

// keep: (d) the recorder keeps the scheduled round width
#[test]
fn ordinary_recorder_restores_schedule_width_after_engine_trim() {
    let head = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: F128::from_raw(7),
            coefficient: F128::one(),
            windows: vec![(0, 1)],
        }],
        DegreeSchedule::binary_uniform(1, 3),
    )
    .unwrap();
    // The engine trims these zero tails before calling its recorder.
    let mut source = Fixed(&[5, 7, 0, 0]);
    let mut recorder = ClearSumcheckRecorder::new();
    let mut transcript = transcript();
    let proved = prove_batch(
        &head,
        &mut [&mut source],
        &mut SequentialRounds,
        &mut recorder,
        &mut transcript,
    )
    .unwrap();
    let proof = recorder
        .finish(&proved.member_claims, &mut transcript)
        .unwrap()
        .proof;
    assert_eq!(
        proof.round_polynomials[0].coeffs_except_linear_term(),
        &[F128::from_raw(5), F128::zero(), F128::zero()]
    );
    assert_eq!(proof.pow_nonces.len(), 1);
}

// keep: (d) fixed-width rounds against the stock Keccak sponge
#[test]
fn ordinary_fixed_width_round_matches_spongefish_vector() {
    let mut transcript = transcript();
    let mut recorder = ClearSumcheckRecorder::new();
    let challenge = recorder
        .absorb_round_with_encoding(
            &polynomial(&[5, 7]),
            3,
            BINARY_ROUND_ENCODING,
            &mut transcript,
        )
        .unwrap();
    let proof = recorder.finish(&[], &mut transcript).unwrap().proof;
    let mut stock = reference();
    for value in [5u128, 0, 0] {
        stock.absorb(&value.to_le_bytes());
    }
    let mut least = None;
    for candidate in 0..512u64 {
        let mut candidate_state = reference();
        for value in [5u128, 0, 0] {
            candidate_state.absorb(&value.to_le_bytes());
        }
        candidate_state.absorb(&candidate.to_le_bytes());
        let mut check = [0; 8];
        candidate_state.squeeze(&mut check);
        if u64::from_le_bytes(check).trailing_zeros() >= 2 {
            least = Some(candidate);
            break;
        }
    }
    assert_eq!(proof.pow_nonces, [least.unwrap()]);
    stock.absorb(&least.unwrap().to_le_bytes());
    stock.squeeze(&mut [0; 8]);
    let mut bytes = [0; 16];
    stock.squeeze(&mut bytes);
    assert_eq!(challenge, F128::from_raw(u128::from_le_bytes(bytes)));
    assert_eq!(inspect_prover_lane(&transcript), stock.inspect());
}
fn factored(sum: u128, rho: u128) -> SingleInstance<F128> {
    SingleInstance {
        input_claim: F128::from_raw(sum),
        rounds: 1,
        degree: 2,
        format: SingleFormat::EqFactored {
            equality_point: Point::low_to_high(vec![F128::from_raw(rho)]),
        },
    }
}

// keep: (d) prover and verifier absorb the factored round alike
#[test]
fn factored_driver_and_verifier_share_fixed_width_effects() {
    // The fixed quotient is 5+7X; the public bound retains its quadratic zero.
    for (rho, sum) in [(0, 5), (1, 2), (2, 11)] {
        let instance = factored(sum, rho);
        let mut prover = transcript();
        let (proof, reduction) =
            prove_single(&mut Fixed(&[5, 7, 0]), &instance, &mut prover).unwrap();
        assert_eq!(proof.rounds, vec![vec![F128::from_raw(7), F128::zero()]]);
        let challenge = reduction.challenges[0];
        assert_eq!(
            reduction.output_claim,
            polynomial(&[5, 7, 0]).evaluate(challenge)
        );
        let mut verifier = transcript();
        let reduced = verify_single(&instance, &proof, &mut verifier).unwrap();
        assert_eq!(reduced, reduction);
        assert_eq!(inspect_prover_lane(&prover), inspect_prover_lane(&verifier));
    }
}

// keep: (e) a changed terminal claim fails the layer product
#[test]
fn factored_final_relation_rejects_changed_terminal_claim() {
    // Clear GKR starts with the round itself. The prefix fixes the root.
    let mut before_selector = transcript();
    let round = [F128::from_raw(7), F128::zero()];
    before_selector.append_private(&round);
    let bits = round_pow_bits::<F128, ProverState<LaneKeccak>>(2).unwrap();
    let nonce = before_selector.public_grind(bits).unwrap();
    let challenge: F128 = before_selector.challenge().unwrap();
    let shape = TreeShape::binary(1, 1);
    let root = ForestClaim {
        point: vec![F128::from_raw(2)],
        value: F128::from_raw(11),
    };
    let children = [
        polynomial(&[5, 7, 0]).evaluate(challenge) + F128::one(),
        F128::one(),
    ];
    let mut writer = ProofWriter::default();
    writer.values(&round);
    writer.nonce(bits, nonce).unwrap();
    writer.values(&children);
    let mut verifier = transcript();
    assert!(matches!(
        verify_forest_proof(shape, root, &writer.finish(), &mut verifier),
        Err(BitzError::LayerProduct { layer: 0 })
    ));
    absorb(&mut before_selector, &Fields128::new(&children, 2).unwrap());
    assert_eq!(
        inspect_prover_lane(&verifier),
        inspect_prover_lane(&before_selector)
    );
}
