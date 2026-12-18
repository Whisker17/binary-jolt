//! The BitZ integer PIOP end to end: honest proofs verify and
//! leave a query that matches the logical bit vector built directly from the
//! catalog's views; each tampering is rejected.
use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_integer::{Modulus, ProofPrime, Residue};
use binary_jolt_prover::bitz::piop::{prove, Witness};
use binary_jolt_transcript::{inspect_verifier_lane, LaneKeccak};
use binary_jolt_verifier::bitz::piop::{verify, IntegerLayout, PiopError, PiopProof};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, Integers128};
use jolt_transcript::{protocol_tag, prover_transcript, verifier_transcript, VerifierState};

/// 2^118 - 5, a prime with no special form.
const Q: u128 = (1 << 118) - 5;
/// The word-only Proth prime 18014398509481932 * 2^64 + 1.
const OTHER_Q: u128 = (18_014_398_509_481_932 << 64) | 1;
const SESSION: &[u8] = b"bitz-piop-tests";

/// The transcript after `spartan.integer-prime` has bound q.
fn prover_state(q: u128) -> BinaryJoltTranscript {
    prover_transcript::<LaneKeccak>(&protocol_tag(SESSION), &Integers128::new(&[q], 1).unwrap())
}

fn verifier_state(q: u128, narg: &[u8]) -> VerifierState<'_, LaneKeccak> {
    verifier_transcript::<LaneKeccak>(
        &protocol_tag(SESSION),
        &Integers128::new(&[q], 1).unwrap(),
        narg,
    )
}

/// xorshift64*, enough to spread operands.
struct Operands(u64);

impl Operands {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Honest records with zero divisors and signed overflow mixed in.
    fn records(&mut self, opcode: MOpcode, count: usize) -> Vec<Record> {
        (0..count)
            .map(|index| match index % 7 {
                3 => opcode.encode(self.next(), 0),
                5 => opcode.encode(i64::MIN as u64, u64::MAX),
                _ => opcode.encode(self.next(), self.next()),
            })
            .collect()
    }
}

fn witness(counts: &[(MOpcode, usize)]) -> Witness {
    let mut operands = Operands(0x9e37_79b9_7f4a_7c15);
    let mut witness = Witness::default();
    for &(opcode, count) in counts {
        witness.records[opcode as usize] = operands.records(opcode, count);
    }
    witness
}

/// `x(point)` from the logical bit vector placed by the layout's documented
/// coordinate map, each bit read from the catalog's view values.
fn expected_value<'q>(
    fq: &ProofPrime<'q>,
    layout: &IntegerLayout,
    witness: &Witness,
    point: &[Residue<'q>],
) -> Residue<'q> {
    let mut x = vec![fq.zero(); 1 << layout.log_bits()];
    for rectangle in layout.rectangles() {
        let block = &layout.blocks()[rectangle.block];
        let opcode = block.opcode().unwrap();
        let class = opcode.class();
        let first = layout.rank_start(rectangle.block) as usize;
        for slot in 0..1usize << block.log_capacity {
            let record = witness.records[opcode as usize]
                .get(first + slot)
                .copied()
                .unwrap_or_else(|| opcode.dummy());
            let values = class.view_values(&record);
            for t in 0..1u32 << rectangle.log_width {
                let bit = rectangle.first_bit + t;
                let set = class.views().iter().zip(&values).any(|(view, &value)| {
                    let width = view.kind.width(class.width());
                    (view.offset..view.offset + width).contains(&bit)
                        && value >> (bit - view.offset) & 1 == 1
                });
                if set {
                    x[rectangle.offset as usize + t as usize + (slot << rectangle.log_width)] =
                        fq.one();
                }
            }
        }
    }
    for &r in point {
        x = x
            .chunks(2)
            .map(|pair| fq.add(pair[0], fq.mul(r, fq.sub(pair[1], pair[0]))))
            .collect();
    }
    x[0]
}

/// Proves `witness` under [`Q`]; the query must match the bit vector.
fn proved(witness: &Witness) -> (IntegerLayout, PiopProof, Vec<u8>) {
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let (proof, narg) = Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            let pool = fq.lease_pool(2).unwrap();
            let mut transcript = prover_state(Q);
            let proved = prove(&fq, &pool, &layout, witness, &mut transcript).unwrap();
            let expected = expected_value(&fq, &layout, witness, &proved.query.point);
            assert_eq!(proved.query.value, expected);
            (proved.proof, transcript.narg_string().to_vec())
        })
        .unwrap();
    (layout, proof, narg)
}

/// Proves `witness`, applies `tamper`, and verifies the proof's bytes under
/// `verifier_q`; an accepted proof's query must match the bit vector.
fn run(
    witness: &Witness,
    tamper: impl FnOnce(&mut PiopProof),
    verifier_q: u128,
) -> Result<(), PiopError> {
    let (layout, mut proof, narg) = proved(witness);
    tamper(&mut proof);
    let proof = PiopProof::from_bytes(&proof.to_bytes().map_err(|_| PiopError::Wire)?, &layout)?;
    Modulus::new(verifier_q)
        .unwrap()
        .with_lease(|fq| {
            let mut transcript = verifier_state(Q, &narg);
            let query = verify(&fq, &layout, &proof, &mut transcript)?;
            transcript.check_eof().unwrap();
            assert_eq!(
                query.value,
                expected_value(&fq, &layout, witness, &query.point)
            );
            Ok(())
        })
        .unwrap()
}

fn mixed() -> Witness {
    witness(&[
        (MOpcode::MUL, 5),
        (MOpcode::MULHU, 9),
        (MOpcode::DIV, 3),
        (MOpcode::REMU, 7),
        (MOpcode::MULW, 1),
        (MOpcode::DIVW, 2),
    ])
}

#[test]
fn honest_mixed_opcodes_with_padding_and_empty_classes() {
    run(&mixed(), |_| {}, Q).unwrap();
}

#[test]
fn honest_every_opcode() {
    let counts: Vec<_> = MOpcode::ALL
        .iter()
        .enumerate()
        .map(|(index, &opcode)| (opcode, index + 1))
        .collect();
    run(&witness(&counts), |_| {}, Q).unwrap();
}

#[test]
fn honest_single_record_has_no_slot_variable() {
    let witness = witness(&[(MOpcode::REM, 1)]);
    assert_eq!(
        IntegerLayout::new(&witness.counts()).unwrap().log_slots(),
        0
    );
    run(&witness, |_| {}, Q).unwrap();
}

#[test]
fn singleton_zerocheck_rejects_a_tampered_terminal_claim() {
    let witness = witness(&[(MOpcode::REM, 1)]);
    assert!(matches!(
        run(
            &witness,
            |proof| proof.claims[2] = (proof.claims[2] + 1) % Q,
            Q
        ),
        Err(PiopError::OuterCheck)
    ));
}

#[test]
fn singleton_zerocheck_rejects_rounds_and_nonces_before_absorbing() {
    let (layout, proof, narg) = proved(&witness(&[(MOpcode::REM, 1)]));
    assert_eq!(proof.outer.rounds, [] as [[u128; 2]; 0]);
    assert_eq!(proof.outer.pow_nonces, [] as [u64; 0]);
    for extra_round in [false, true] {
        let mut malformed = proof.clone();
        if extra_round {
            malformed.outer.rounds.push([0; 2]);
        } else {
            malformed.outer.pow_nonces.push(0);
        }
        Modulus::new(Q)
            .unwrap()
            .with_lease(|fq| {
                let mut transcript = verifier_state(Q, &narg);
                let before = inspect_verifier_lane(&transcript);
                assert!(matches!(
                    verify(&fq, &layout, &malformed, &mut transcript),
                    Err(PiopError::OuterSumcheck)
                ));
                assert_eq!(inspect_verifier_lane(&transcript), before);
            })
            .unwrap();
    }
}

/// DIV's guard rows on its one slot, beside a MUL block and an empty half
/// of the slot range.
fn guarded_singleton() -> Witness {
    witness(&[(MOpcode::MUL, 64), (MOpcode::DIV, 1)])
}

#[test]
fn honest_guarded_singleton_beside_a_large_block() {
    run(&guarded_singleton(), |_| {}, Q).unwrap();
}

#[test]
fn rejects_a_wrong_guarded_singleton() {
    let mut witness = guarded_singleton();
    let record = &mut witness.records[MOpcode::DIV as usize][0];
    record.zero_divisor = !record.zero_divisor;
    assert_eq!(run(&witness, |_| {}, Q), Err(PiopError::OuterCheck));
}

#[test]
fn rejects_a_wrong_output() {
    let mut witness = mixed();
    witness.records[MOpcode::MUL as usize][2].rd ^= 1 << 40;
    assert_eq!(run(&witness, |_| {}, Q), Err(PiopError::OuterCheck));
}

#[test]
fn rejects_a_flipped_hint_bit() {
    let mut witness = mixed();
    witness.records[MOpcode::MULHU as usize][4].advice ^= 1;
    assert_eq!(run(&witness, |_| {}, Q), Err(PiopError::OuterCheck));
}

#[test]
fn rejects_tampered_rounds() {
    let bump = |value: &mut u128| *value = (*value + 1) % Q;
    let outer = run(&mixed(), |proof| bump(&mut proof.outer.rounds[1][0]), Q);
    assert!(
        matches!(outer, Err(PiopError::OuterSumcheck | PiopError::OuterCheck)),
        "{outer:?}"
    );
    let inner = run(&mixed(), |proof| bump(&mut proof.inner.rounds[2][1]), Q);
    assert!(
        matches!(inner, Err(PiopError::InnerSumcheck | PiopError::InnerCheck)),
        "{inner:?}"
    );
}

#[test]
fn rejects_a_wrong_bit_query_value() {
    let result = run(&mixed(), |proof| proof.value = (proof.value + 1) % Q, Q);
    assert_eq!(result, Err(PiopError::InnerCheck));
}

/// Swapping `A_0(rho)` and `B_0(rho)` keeps the zerocheck's terminal product,
/// so only the transcript, which absorbed them in order, can reject it.
#[test]
fn rejects_reordered_claims() {
    let result = run(&mixed(), |proof| proof.claims.swap(0, 1), Q);
    assert!(
        matches!(
            result,
            Err(PiopError::InnerGrind | PiopError::InnerSumcheck | PiopError::InnerCheck)
        ),
        "{result:?}"
    );
}

#[test]
fn rejects_residues_from_another_modulus() {
    assert!(run(&mixed(), |_| {}, OTHER_Q).is_err());
}

/// The verifier's F_q multiplications equal the count that the planner
/// prices (`BitzPlan::fq_multiplications`). Run with
/// `--features bitz-mul-count`.
#[cfg(feature = "bitz-mul-count")]
#[test]
fn verifier_multiplications() {
    use binary_jolt_integer::field::mul_count;
    use binary_jolt_verifier::bitz::plan::{plan, BitzVersion, IntegerClass, IntegerShape};

    for witness in [mixed(), witness(&[(MOpcode::REM, 1)])] {
        let (layout, proof, narg) = proved(&witness);
        let used = Modulus::new(Q)
            .unwrap()
            .with_lease(|fq| {
                let mut transcript = verifier_state(Q, &narg);
                let _ = mul_count::take();
                let _ = verify(&fq, &layout, &proof, &mut transcript).unwrap();
                mul_count::take()
            })
            .unwrap();
        let mut counts = [0; IntegerClass::COUNT];
        for (opcode, records) in MOpcode::ALL.into_iter().zip(witness.counts()) {
            counts[IntegerClass::of_opcode(opcode) as usize] = records;
        }
        let shape = IntegerShape { counts, log_T: 20 };
        let planned = plan(&shape, &BitzVersion::DEFAULT).unwrap().unwrap();
        assert_eq!(used, planned.fq_multiplications, "{:?}", witness.counts());
        if layout.zerocheck_rounds().is_none() {
            assert_eq!(used, 93, "the scalar REM verifier multiplication count");
        }
    }
}

#[test]
fn empty_joint_draw_carries_no_nonce_and_rejects_a_supplied_nonce() {
    for opcode in [MOpcode::MUL, MOpcode::MULW] {
        let witness = witness(&[(opcode, 1)]);
        let (layout, proof, _) = proved(&witness);
        assert_eq!(layout.outer_draw_loss(), 0);
        assert_eq!(proof.outer_nonce, None);
        assert_eq!(run(&witness, |_| {}, Q), Ok(()));
        assert_eq!(
            run(&witness, |proof| proof.outer_nonce = Some(0), Q),
            Err(PiopError::Wire)
        );
    }
}
