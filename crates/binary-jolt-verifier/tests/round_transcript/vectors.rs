#![expect(
    clippy::indexing_slicing,
    clippy::panic,
    clippy::unwrap_used,
    reason = "literal independent round vectors and native test transcript inspection"
)]

use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use binary_jolt_transcript::{inspect_verifier_lane, LaneInspection, StockKeccakInspection};
use binary_jolt_verifier::{
    stages::hosted::{verify_standalone, HostedMember},
    sumcheck::{degree_schedule, validate_ordinary},
    transcript::{BinaryJoltTranscript, BinaryJoltVerifierTranscript},
};
use jolt_field::F128;
use jolt_poly::{CompressedPoly, Point};
use jolt_sumcheck::{
    round_pow_bits, verify_single, BooleanHypercube, CompressedSumcheckProof, DegreeSchedule,
    SingleFormat, SingleInstance, SingleSumcheckProof, SumcheckError, SumcheckVerifier,
};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use spongefish::SessionId;

const SEED: [u8; 32] = [0x35; 32];
const INSTANCE: [u8; 16] = [0x79; 16];

fn f(raw: u128) -> F128 {
    F128::from_raw(raw)
}

enum Effect {
    Absorb(Vec<u8>),
    Squeeze(usize),
}

#[derive(Default)]
struct Reference {
    effects: Vec<Effect>,
}

impl Reference {
    fn replay(&self) -> StockKeccakInspection {
        let mut state = StockKeccakInspection::new(&SEED);
        state.absorb(&INSTANCE);
        for effect in &self.effects {
            match effect {
                Effect::Absorb(bytes) => state.absorb(bytes),
                Effect::Squeeze(count) => state.squeeze(&mut vec![0; *count]),
            }
        }
        state
    }

    fn absorb(&mut self, bytes: Vec<u8>) {
        self.effects.push(Effect::Absorb(bytes));
    }

    fn squeeze<const N: usize>(&mut self) -> [u8; N] {
        let mut bytes = [0; N];
        self.replay().squeeze(&mut bytes);
        self.effects.push(Effect::Squeeze(N));
        bytes
    }

    fn round(&mut self, stored: &[F128]) {
        self.absorb(
            stored
                .iter()
                .flat_map(|coefficient| coefficient.to_raw().to_le_bytes())
                .collect(),
        );
    }

    fn nonce(&mut self, bits: u32) -> Option<u64> {
        if bits == 0 {
            return None;
        }
        let mask = (1u64 << bits) - 1;
        for nonce in 0..1u64 << (bits + 7) {
            let mut candidate = self.replay();
            candidate.absorb(&nonce.to_le_bytes());
            let mut check = [0; 8];
            candidate.squeeze(&mut check);
            if u64::from_le_bytes(check) & mask == 0 {
                self.absorb(nonce.to_le_bytes().to_vec());
                assert_eq!(self.squeeze::<8>(), check);
                return Some(nonce);
            }
        }
        panic!("independent tiny-difficulty vector has no successful nonce");
    }

    fn challenge(&mut self) -> F128 {
        f(u128::from_le_bytes(self.squeeze::<16>()))
    }

    fn inspect(&self) -> LaneInspection {
        self.replay().inspect()
    }
}

fn native() -> BinaryJoltVerifierTranscript<'static> {
    BinaryJoltVerifierTranscript::new(&SessionId::from_bytes(SEED), &INSTANCE, &[])
}

fn evaluate(coefficients: &[u128], point: F128) -> F128 {
    coefficients
        .iter()
        .rev()
        .fold(f(0), |acc, &coefficient| acc * point + f(coefficient))
}

// keep: (e) ordinary round rejects a truncated coefficient vector
#[test]
fn ordinary_fixed_width_round_matches_spongefish_vector() {
    // p=[5,14,7,0], p(0)+p(1)=9; the trailing cubic zero is retained.
    let stored = vec![f(5), f(7), f(0)];
    let mut reference = Reference::default();
    reference.round(&stored);
    let nonce = reference.nonce(2).unwrap();
    let challenge = reference.challenge();
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![CompressedPoly::new(stored)],
        pow_nonces: vec![nonce],
    };
    validate_ordinary::<BinaryJoltTranscript>(&proof, 1, 3).unwrap();
    let mut transcript = native();
    let reduction = SumcheckVerifier::verify_compressed_scheduled(
        f(9),
        &DegreeSchedule::binary_uniform(1, 3),
        &proof,
        BooleanHypercube,
        &mut transcript,
    )
    .unwrap();
    assert_eq!(reduction.point.as_slice(), &[challenge]);
    assert_eq!(reduction.value, evaluate(&[5, 14, 7, 0], challenge));
    assert_eq!(inspect_verifier_lane(&transcript), reference.inspect());
    let mut short = proof;
    short.round_polynomials[0] = CompressedPoly::new(vec![f(5), f(7)]);
    assert!(validate_ordinary::<BinaryJoltTranscript>(&short, 1, 3).is_err());
}

fn factored(claim: u128, rho: u128, degree: usize) -> SingleInstance<F128> {
    SingleInstance {
        input_claim: f(claim),
        rounds: 1,
        degree,
        format: SingleFormat::EqFactored {
            equality_point: Point::low_to_high(vec![f(rho)]),
        },
    }
}

// keep: (d) fixed-width factored rounds against independent vectors
#[test]
fn factored_fixed_width_round_vectors() {
    // Quotients and their weighted Boolean sums are literal independent vectors.
    for (rho, sum, quotient, stored) in [
        (0, 5, [5, 7, 11], [7, 11]),
        (1, 9, [5, 7, 11], [7, 11]),
        (2, 29, [5, 7, 11], [7, 11]),
        (0, 5, [5, 7, 0], [7, 0]),
        (1, 2, [5, 7, 0], [7, 0]),
        (2, 11, [5, 7, 0], [7, 0]),
    ] {
        let stored = stored.map(f).to_vec();
        let instance = factored(sum, rho, 2);
        let mut reference = Reference::default();
        reference.absorb(sum.to_le_bytes().to_vec());
        reference.round(&stored);
        let nonce = reference.nonce(1).unwrap();
        let challenge = reference.challenge();
        let proof = SingleSumcheckProof {
            rounds: vec![stored],
            pow_nonces: vec![nonce],
        };
        let mut transcript = native();
        let reduction = verify_single(&instance, &proof, &mut transcript).unwrap();
        assert_eq!(
            reduction.output_claim,
            evaluate(&quotient, challenge),
            "rho={rho}"
        );
        assert_eq!(reduction.challenges, [challenge]);
        assert_eq!(inspect_verifier_lane(&transcript), reference.inspect());
    }
    // A constant quotient still occupies its public degree-one wire slot.
    let instance = factored(5, 2, 1);
    let proof = SingleSumcheckProof {
        rounds: vec![vec![f(0)]],
        pow_nonces: vec![],
    };
    let mut reference = Reference::default();
    reference.absorb(5u128.to_le_bytes().to_vec());
    reference.round(&[f(0)]);
    let challenge = reference.challenge();
    let mut transcript = native();
    let reduction = verify_single(&instance, &proof, &mut transcript).unwrap();
    assert_eq!(reduction.output_claim, f(5));
    assert_eq!(reduction.challenges, [challenge]);
    assert_eq!(inspect_verifier_lane(&transcript), reference.inspect());
}

// keep: (e) factored round rejects a missing quotient-degree nonce
#[test]
fn factored_round_uses_quotient_degree_for_pow() {
    assert_eq!(round_pow_bits::<F128, BinaryJoltTranscript>(2).unwrap(), 1);
    assert_eq!(round_pow_bits::<F128, BinaryJoltTranscript>(3).unwrap(), 2);
    let stored = vec![f(7), f(11)];
    let mut reference = Reference::default();
    reference.absorb(29u128.to_le_bytes().to_vec());
    reference.round(&stored);
    let nonce = reference.nonce(1).unwrap();
    let proof = SingleSumcheckProof {
        rounds: vec![stored],
        pow_nonces: vec![nonce],
    };
    let mut transcript = native();
    let _ = verify_single(&factored(29, 2, 2), &proof, &mut transcript).unwrap();
    let _ = reference.challenge();
    assert_eq!(inspect_verifier_lane(&transcript), reference.inspect());

    let missing = SingleSumcheckProof {
        pow_nonces: vec![],
        ..proof
    };
    let mut untouched = native();
    let before = inspect_verifier_lane(&untouched);
    assert!(matches!(
        verify_single(&factored(29, 2, 2), &missing, &mut untouched),
        Err(SumcheckError::WrongNumberOfPowNonces {
            expected: 1,
            got: 0
        })
    ));
    assert_eq!(inspect_verifier_lane(&untouched), before);
}

// keep: (e) scheduled ordinary rounds reject an incompatible width
#[test]
fn scheduled_ordinary_rounds_use_bound_widths() {
    let degrees = degree_schedule(&[3, 2, 1]).unwrap();
    let rounds = vec![vec![f(5), f(7), f(0)], vec![f(7), f(11)], vec![f(0)]];
    let mut reference = Reference::default();
    let mut challenges = Vec::new();
    let mut nonces = Vec::new();
    for (round, bits) in rounds.iter().zip([2, 1, 0]) {
        reference.round(round);
        nonces.extend(reference.nonce(bits));
        challenges.push(reference.challenge());
    }
    let proof = CompressedSumcheckProof {
        round_polynomials: rounds.into_iter().map(CompressedPoly::new).collect(),
        pow_nonces: nonces,
    };
    let mut transcript = native();
    let reduction = SumcheckVerifier::verify_compressed_scheduled(
        f(9),
        &degrees,
        &proof,
        BooleanHypercube,
        &mut transcript,
    )
    .unwrap();
    let first = evaluate(&[5, 14, 7, 0], challenges[0]);
    let second = f(7) + (first + f(11)) * challenges[1] + f(11) * challenges[1] * challenges[1];
    assert_eq!(reduction.value, challenges[2] * second);
    assert_eq!(reduction.point.as_slice(), challenges.as_slice());
    assert_eq!(inspect_verifier_lane(&transcript), reference.inspect());
    let mut untouched = native();
    let before = inspect_verifier_lane(&untouched);
    assert!(SumcheckVerifier::verify_compressed_scheduled(
        f(9),
        &degree_schedule(&[2, 2, 1]).unwrap(),
        &proof,
        BooleanHypercube,
        &mut untouched,
    )
    .is_err());
    assert_eq!(inspect_verifier_lane(&untouched), before);
}

// keep: (e) factored rounds reject bad shapes and nonces
#[test]
fn factored_round_rejects_wrong_form_rho_shape_and_nonce() {
    let instance = factored(29, 2, 2);
    let stored = vec![f(7), f(11)];
    let mut reference = Reference::default();
    reference.absorb(29u128.to_le_bytes().to_vec());
    reference.round(&stored);
    let nonce = reference.nonce(1).unwrap();
    let challenge = reference.challenge();
    let proof = SingleSumcheckProof {
        rounds: vec![stored],
        pow_nonces: vec![nonce],
    };
    let mut bad_proofs = Vec::new();
    let mut bad = proof.clone();
    bad.rounds[0].push(f(0));
    bad_proofs.push(bad);
    let mut bad = proof.clone();
    let _ = bad.rounds[0].pop();
    bad_proofs.push(bad);
    let mut bad = proof.clone();
    bad.rounds.clear();
    bad_proofs.push(bad);
    let mut bad = proof.clone();
    bad.pow_nonces.clear();
    bad_proofs.push(bad);
    let mut bad = proof.clone();
    bad.pow_nonces.push(nonce);
    bad_proofs.push(bad);
    for bad in bad_proofs {
        let mut transcript = native();
        let before = inspect_verifier_lane(&transcript);
        assert!(verify_single(&instance, &bad, &mut transcript).is_err());
        assert_eq!(inspect_verifier_lane(&transcript), before);
    }
    for degree in [0, usize::MAX] {
        let mut transcript = native();
        let before = inspect_verifier_lane(&transcript);
        assert!(verify_single(&factored(29, 2, degree), &proof, &mut transcript).is_err());
        assert_eq!(inspect_verifier_lane(&transcript), before);
    }
    let mut ordinary = instance.clone();
    ordinary.degree = 3;
    ordinary.format = SingleFormat::Compressed;
    assert!(verify_single(&ordinary, &proof, &mut native()).is_err());
    let wrong_rho = verify_single(&factored(29, 0, 2), &proof, &mut native()).unwrap();
    assert_ne!(wrong_rho.output_claim, evaluate(&[5, 7, 11], challenge));

    let mut prefix = Reference::default();
    prefix.absorb(29u128.to_le_bytes().to_vec());
    prefix.round(&proof.rounds[0]);
    let mut bad = proof.clone();
    bad.pow_nonces[0] = u64::MAX;
    let mut transcript = native();
    assert!(matches!(
        verify_single(&instance, &bad, &mut transcript),
        Err(SumcheckError::ProofOfWorkRejected { round: 0 })
    ));
    assert_eq!(inspect_verifier_lane(&transcript), prefix.inspect());

    let failing_nonce = (0..256u64)
        .find(|nonce| {
            let mut state = prefix.replay();
            state.absorb(&nonce.to_le_bytes());
            let mut check = [0; 8];
            state.squeeze(&mut check);
            u64::from_le_bytes(check) & 1 != 0
        })
        .unwrap();
    bad.pow_nonces[0] = failing_nonce;
    let mut transcript = native();
    assert!(matches!(
        verify_single(&instance, &bad, &mut transcript),
        Err(SumcheckError::ProofOfWorkRejected { round: 0 })
    ));
    prefix.absorb(failing_nonce.to_le_bytes().to_vec());
    let _ = prefix.squeeze::<8>();
    assert_eq!(
        inspect_verifier_lane(&transcript),
        prefix.inspect(),
        "no challenge after the first failed check"
    );
}

struct TerminalMember {
    expected: F128,
    outputs: [F128; 1],
}

impl HostedMember for TerminalMember {
    fn degrees(&self) -> &[usize] {
        &[2]
    }
    fn input_claim(&self) -> F128 {
        f(29)
    }
    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }
    fn expected_final_claim(&self, _: &[F128]) -> Result<F128, VerifierError> {
        Ok(self.expected)
    }
}

// keep: (e) hosted verifier rejects a changed terminal claim
#[test]
fn ordinary_final_relation_rejects_changed_terminal_claim() {
    let mut reference = Reference::default();
    reference.absorb(29u128.to_le_bytes().to_vec());
    let coefficient = reference.challenge();
    let stored = vec![coefficient * f(7), coefficient * f(11)];
    reference.round(&stored);
    let nonce = reference.nonce(1).unwrap();
    let challenge = reference.challenge();
    let expected = evaluate(&[7, 0x1d ^ 0x0b, 11], challenge);
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![CompressedPoly::new(stored)],
        pow_nonces: vec![nonce],
    };
    let schedule = degree_schedule(&[2]).unwrap();
    let mut member = TerminalMember {
        expected: expected + f(1),
        outputs: [f(0x987)],
    };
    let mut transcript = native();
    assert!(verify_standalone(
        "round-vector",
        &[&member],
        &schedule,
        &proof,
        &mut transcript
    )
    .is_err());
    assert_eq!(
        inspect_verifier_lane(&transcript),
        reference.inspect(),
        "terminal failure absorbs no output claims"
    );
    member.expected = expected;
    let mut accepted = native();
    let _ =
        verify_standalone("round-vector", &[&member], &schedule, &proof, &mut accepted).unwrap();
    reference.absorb(0x987u128.to_le_bytes().to_vec());
    assert_eq!(inspect_verifier_lane(&accepted), reference.inspect());
    let successor: F128 = accepted.challenge().unwrap();
    assert_ne!(successor, f(0));
}
