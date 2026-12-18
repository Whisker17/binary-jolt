//! The workspace sumcheck prover and verifier, jolt-poly's dense polynomial
//! and the spongefish transcript run over a runtime prime through the modulus
//! lease, with no new driver; the terminal claim is checked against the
//! multilinear extensions evaluated directly.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures and assertions fail by panicking"
)]

use binary_jolt_integer::{Modulus, Residue};
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_field::{Accumulator, WithAccumulator};
use jolt_poly::{Polynomial, UnivariatePoly};
use jolt_sumcheck::{
    prove_batch, round_pow_bits, BatchMember, BatchPrelude, BooleanHypercube,
    ClearSumcheckRecorder, DegreeSchedule, ProveRounds, SequentialRounds, SumcheckError,
    SumcheckRecorder, SumcheckVerifier,
};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, FieldTranscript, Keccak, ProverState,
    Transcript,
};
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha20Rng;

/// q0(10) = 18014398509481932 * 2^64 + 1, the word-only Proth prime for r = 10.
const PROTH_Q: u128 = (18_014_398_509_481_932u128 << 64) | 1;
/// 2^118 - 5, a prime with no special form.
const GENERIC_Q: u128 = (1u128 << 118) - 5;
const SESSION: &[u8] = b"zq-lease-product-sumcheck";
const NUM_VARS: usize = 6;

struct ProductRounds<'q> {
    a: Polynomial<Residue<'q>>,
    b: Polynomial<Residue<'q>>,
}

impl<'q> ProveRounds<Residue<'q>> for ProductRounds<'q> {
    fn num_rounds(&self) -> usize {
        NUM_VARS
    }

    fn prove_round(
        &mut self,
        bind: Option<Residue<'q>>,
        _round: usize,
        _previous_claim: Residue<'q>,
    ) -> Result<UnivariatePoly<Residue<'q>>, SumcheckError<Residue<'q>>> {
        if let Some(r) = bind {
            self.a.bind(r);
            self.b.bind(r);
        }
        let half = self.a.len() / 2;
        let (a, b) = (self.a.evals(), self.b.evals());
        let mut c = [<Residue<'q> as WithAccumulator>::Accumulator::default(); 3];
        for i in 0..half {
            let (a0, b0) = (a[i], b[i]);
            let (da, db) = (a[i + half] - a0, b[i + half] - b0);
            c[0].fmadd(a0, b0);
            c[1].fmadd(a0, db);
            c[1].fmadd(da, b0);
            c[2].fmadd(da, db);
        }
        Ok(UnivariatePoly::new(c.map(Accumulator::reduce).to_vec()))
    }

    fn finish_rounds(&mut self, bind: Residue<'q>) -> Result<(), SumcheckError<Residue<'q>>> {
        self.a.bind(bind);
        self.b.bind(bind);
        Ok(())
    }
}

fn product_sumcheck_round_trip(q: u128) {
    Modulus::new(q)
        .unwrap()
        .with_lease(|_fq| {
            let mut rng = ChaCha20Rng::seed_from_u64(q as u64);
            let a = Polynomial::<Residue<'_>>::random(NUM_VARS, &mut rng);
            let b = Polynomial::<Residue<'_>>::random(NUM_VARS, &mut rng);
            let sum: Residue<'_> = a.evals().iter().zip(b.evals()).map(|(x, y)| *x * *y).sum();
            let mut prover_state = prover_transcript::<Keccak>(&protocol_tag(SESSION), &sum);
            let mut recorder = ClearSumcheckRecorder::<Residue<'_>>::new();
            recorder.absorb_input_claims(&[sum], &mut prover_state);
            let coefficient: Residue<'_> = prover_state.challenge().unwrap();
            let prelude = BatchPrelude::try_new_scheduled(
                vec![BatchMember {
                    input_claim: sum,
                    coefficient,
                    windows: vec![(0, NUM_VARS)],
                }],
                DegreeSchedule::binary_uniform(NUM_VARS, 2),
            )
            .unwrap();
            let mut member = ProductRounds {
                a: a.clone(),
                b: b.clone(),
            };
            let mut members: [&mut dyn ProveRounds<Residue<'_>>; 1] = [&mut member];
            let proved = prove_batch(
                &prelude,
                &mut members,
                &mut SequentialRounds,
                &mut recorder,
                &mut prover_state,
            )
            .unwrap();
            let proof = recorder
                .finish(&proved.member_claims, &mut prover_state)
                .unwrap()
                .proof;
            // q < 2^128 cannot reach 128-bit security alone, so every round
            // carries a nonce whose difficulty was priced from q at run time.
            let bits = round_pow_bits::<Residue<'_>, ProverState<Keccak>>(2).unwrap();
            assert!(bits > 0);
            assert_eq!(proof.pow_nonces.len(), NUM_VARS);
            let narg = prover_state.narg_string().to_vec();

            let mut verifier_state =
                verifier_transcript::<Keccak>(&protocol_tag(SESSION), &sum, &narg);
            verifier_state.append(&sum);
            let verifier_coefficient: Residue<'_> = verifier_state.challenge().unwrap();
            assert_eq!(verifier_coefficient, coefficient);
            let reduced = SumcheckVerifier::verify_compressed_scheduled(
                verifier_coefficient * sum,
                prelude.degree_schedule(),
                &proof,
                BooleanHypercube,
                &mut verifier_state,
            )
            .unwrap();
            for opening_claim in &proved.member_claims {
                verifier_state.append(opening_claim);
            }
            verifier_state.check_eof().unwrap();

            // Independent ground truth: the multilinear extensions at the point.
            let point = reduced.point.as_slice();
            let expected = a.evaluate(point) * b.evaluate(point);
            assert_eq!(reduced.value, coefficient * expected);
            assert_eq!(proved.member_claims, vec![expected]);
            assert_eq!(member.a.evals(), &[a.evaluate(point)]);
        })
        .unwrap();
}

// keep: (c) Proth sumcheck claim against direct multilinear evaluation
#[test]
fn product_sumcheck_over_proth_prime() {
    product_sumcheck_round_trip(PROTH_Q);
}

// keep: (c) generic prime sumcheck claim against direct multilinear evaluation
#[test]
fn product_sumcheck_over_generic_prime() {
    product_sumcheck_round_trip(GENERIC_Q);
}
