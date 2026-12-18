//! Each round of both BitZ PIOP sumchecks decodes under jolt-sumcheck's wire
//! formats: jolt-poly's `eval_round_wire` turns the sent coefficients and
//! the running claim back into the prover's quadratic, which passes
//! jolt-sumcheck's round-sum check for its format.
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures fail by panicking"
)]

use super::query::BitQuery;
use super::witness::BlockWitness;
use super::zerocheck::Zerocheck;
use super::{BigintRows, QuadraticRounds, Witness};
use crate::bitz::witness::PackedLogical;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, ProofPrime, Residue};
use binary_jolt_verifier::bitz::piop::{
    batched_claim, block_weights, coefficient_at, eq_at_index, IntegerLayout, OuterChallenges,
};
use jolt_poly::{eval_round_wire, UnivariatePoly, WireFormat};
use jolt_sumcheck::{BooleanHypercube, EqFactoredRound, SumcheckDomain};

/// 2^118 - 5.
const Q: u128 = (1 << 118) - 5;

fn residues<'q>(fq: &ProofPrime<'q>, count: usize, salt: u64) -> Vec<Residue<'q>> {
    (salt..salt + count as u64)
        .map(|i| {
            fq.reduce_u128(u128::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835))
        })
        .collect()
}

/// Runs `rounds` at `challenges` from `claim`, checking every round's
/// message against the prover's quadratic, and returns the final claim.
fn decode_rounds<'q>(
    fq: &ProofPrime<'q>,
    rounds: &mut impl QuadraticRounds<'q>,
    challenges: &[Residue<'q>],
    mut claim: Residue<'q>,
    equality_point: Option<&[Residue<'q>]>,
) -> Residue<'q> {
    for (round, &r) in challenges.iter().enumerate() {
        let format = equality_point.map_or(WireFormat::Compressed, |tau| WireFormat::EqFactored {
            tau: tau[round],
        });
        let coefficients = rounds.coefficients(round, claim).unwrap();
        let [c0, c1, c2] = coefficients;
        let message = match format {
            WireFormat::Compressed => [c0, c2],
            WireFormat::EqFactored { .. } => [c1, c2],
        };
        let quadratic = UnivariatePoly::new(coefficients.to_vec());
        match format {
            WireFormat::Compressed => BooleanHypercube.check_round_sum(round, claim, &quadratic),
            WireFormat::EqFactored { tau } => {
                EqFactoredRound { tau }.check_round_sum(round, claim, &quadratic)
            }
        }
        .unwrap();
        for x in residues(fq, 3, 5).into_iter().chain([fq.zero(), fq.one()]) {
            assert_eq!(
                eval_round_wire(format, &message, claim, x),
                quadratic.evaluate(x),
                "round {round}"
            );
        }
        claim = quadratic.evaluate(r);
        rounds.bind(r).unwrap();
    }
    claim
}

#[test]
fn rounds_decode_with_the_jolt_sumcheck_wire() {
    let mut witness = Witness::default();
    for (opcode, count) in [(MOpcode::MUL, 5), (MOpcode::DIVU, 3), (MOpcode::REMW, 6)] {
        witness.records[opcode as usize] = (0..count)
            .map(|i| opcode.encode(0x1234_5678_9abc_def0 ^ (i << 40), 0x0fed_cba9 + i))
            .collect();
    }
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let logical = PackedLogical::new(&layout, &witness).unwrap();
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                let (log_slots, slots) = (layout.log_slots(), layout.equation_slots());
                let mut draw = residues(&fq, log_slots + slots - 1, 1);
                // A zero coordinate takes the round's `h(1)` from the tables.
                draw[1] = fq.zero();
                let challenges = OuterChallenges::new(&fq, draw, log_slots);
                let blocks = BlockWitness::all(&fq, &layout, &logical).unwrap();
                let rho = residues(&fq, log_slots, 100);
                let mut zerocheck = Zerocheck::new(fq, &blocks, &challenges);
                let _ = decode_rounds(&fq, &mut zerocheck, &rho, fq.zero(), Some(&challenges.tau));
                let claims = zerocheck.claims();
                let lambdas = residues(&fq, 3 * slots, 200);
                let mut query = BitQuery::new(fq, &layout, &logical, &rho, &lambdas).unwrap();
                let weights = block_weights(&fq, &layout, &rho);
                let claim = batched_claim(&fq, &layout, &weights, &lambdas, &claims);
                let point = residues(&fq, layout.log_bits(), 300);
                let _ = decode_rounds(&fq, &mut query, &point, claim, None);
            });
        })
        .unwrap();
}

#[test]
fn shared_rows_reduce_to_the_live_boolean_bit_table() {
    type ClassInput = (MOpcode, u64, &'static [(u64, u64)]);
    let mut witness = Witness::default();
    let classes: [ClassInput; 3] = [
        (MOpcode::DIV, 0, &[(1 << 63, u64::MAX), (19, 0)]),
        (MOpcode::REM, 2, &[(u64::MAX - 27, 11), (1 << 63, 0)]),
        (MOpcode::MULW, 4, &[(u64::MAX, 3), (1 << 31, 1), (7, 9)]),
    ];
    for (opcode, _, pairs) in classes {
        witness.records[opcode as usize] =
            pairs.iter().map(|&(x, y)| opcode.encode(x, y)).collect();
    }
    let layout = IntegerLayout::from_shared(&witness.counts(), 3, 9).unwrap();
    let logical = PackedLogical::new(&layout, &witness).unwrap();
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                let slots = layout.equation_slots();
                let log_slots = layout.log_slots();
                let draw = residues(&fq, log_slots + slots - 1, 1);
                let challenges = OuterChallenges::new(&fq, draw, log_slots);
                let blocks = BlockWitness::all(&fq, &layout, &logical).unwrap();
                let rho = residues(&fq, log_slots, 100);
                let mut zerocheck = Zerocheck::new(fq, &blocks, &challenges);
                let outer =
                    decode_rounds(&fq, &mut zerocheck, &rho, fq.zero(), Some(&challenges.tau));
                let claims = zerocheck.claims();
                challenges
                    .check_residual(&fq, slots, &claims, outer)
                    .unwrap();
                let lambdas = residues(&fq, 3 * slots, 200);
                let mut query = BitQuery::new(fq, &layout, &logical, &rho, &lambdas).unwrap();
                let weights = block_weights(&fq, &layout, &rho);
                let claim = batched_claim(&fq, &layout, &weights, &lambdas, &claims);
                let point = residues(&fq, layout.log_bits(), 300);
                let inner = decode_rounds(&fq, &mut query, &point, claim, None);
                let mut value = fq.zero();
                for (opcode, start, _) in classes {
                    for (rank, record) in witness.records[opcode as usize].iter().enumerate() {
                        let row = (start + rank as u64) << 9;
                        for view in opcode.class().views() {
                            let word = view.kind.value(opcode.width(), record);
                            for bit in 0..view.kind.width(opcode.width()) {
                                if word >> bit & 1 != 0 {
                                    let index = row + u64::from(view.offset + bit);
                                    value = fq.add(value, eq_at_index(&fq, &point, index));
                                }
                            }
                        }
                    }
                }
                assert_eq!(query.value(), value);
                let weight = coefficient_at(&fq, &layout, &weights, &rho, &lambdas, &point);
                assert_eq!(inner, fq.mul(weight, value));
            });
        })
        .unwrap();
}

// keep: (c) an entirely dead Bigint span folds like explicit class dummies in every round.
#[test]
fn reserved_dummy_span_matches_explicit_rows() {
    let full = IntegerLayout::new_bigint(4).unwrap();
    let mut blocks = full.blocks().to_vec();
    blocks[0].records = 0;
    let empty = IntegerLayout::from_schedule(
        full.log_slots(),
        full.log_bits(),
        full.equation_slots(),
        &blocks,
        full.rectangles(),
    );
    let witness = Witness::default();
    let mut rows = BigintRows::fixture_classes();
    let implicit = PackedLogical::new_bigint(&empty, &witness, &rows).unwrap();
    let dummy = full.bigint().unwrap().0.dummy();
    for _ in 0..4 {
        rows[0].push(dummy.logical_words()).unwrap();
    }
    let explicit = PackedLogical::new_bigint(&full, &witness, &rows).unwrap();
    assert_eq!(implicit.words(), explicit.words());
    Modulus::new(Q)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                let rho = residues(&fq, full.log_slots(), 1);
                let draw = residues(&fq, full.log_slots() + full.equation_slots() - 1, 47);
                let challenges = OuterChallenges::new(&fq, draw, full.log_slots());
                let outer = |logical| {
                    let mut kernel = Zerocheck::new_bigint(fq, &[], logical, &challenges).unwrap();
                    let claim =
                        decode_rounds(&fq, &mut kernel, &rho, fq.zero(), Some(&challenges.tau));
                    (claim, kernel.claims())
                };
                assert_eq!(outer(&implicit), outer(&explicit));
                let lambdas = residues(&fq, 3 * full.equation_slots(), 100);
                let mut a = BitQuery::new(fq, &empty, &implicit, &rho, &lambdas).unwrap();
                let mut b = BitQuery::new(fq, &full, &explicit, &rho, &lambdas).unwrap();
                for (round, r) in residues(&fq, full.log_bits(), 200).into_iter().enumerate() {
                    assert_eq!(
                        a.coefficients(round, fq.zero()).unwrap(),
                        b.coefficients(round, fq.zero()).unwrap()
                    );
                    a.bind(r).unwrap();
                    b.bind(r).unwrap();
                }
                assert_eq!(a.value(), b.value());
            });
        })
        .unwrap();
}

#[path = "dense_fixture.rs"]
mod dense_fixture;
