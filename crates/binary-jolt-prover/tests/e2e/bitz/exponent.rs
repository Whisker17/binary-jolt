//! Recursive BitZ: honest proofs verify and return bit claims that hold on the
//! true tables, cheats are caught by the verifier or leave a false claim, and
//! the proof size and verifier work match the batched circuit counts. Ground
//! truth is num-bigint arithmetic on the protocol's definitions, not the
//! prover's tables.
use binary_jolt_integer::with_modulus;
use binary_jolt_prover::bitz::{
    auxiliary::commit,
    exponent::{prove, BitzProveError, BitzWitness},
};
use binary_jolt_verifier::{
    bitz::{
        auxiliary::{commit_session, AuxSource},
        exponent::{
            batch::{Batch, ARITY},
            claims::{BitClaim, ClaimKind},
            verify, BitzError, PublicInput,
        },
        plan::{plan, AuxRoot, BitzVersion, IntegerClass, IntegerShape},
        tensor::CoefficientTensor,
    },
    error::ProofDecodeError,
};
use jolt_field::F128;
use jolt_sumcheck::SumcheckError;
use jolt_transcript::{protocol_tag, prover_transcript, verifier_transcript, Keccak};
use num_bigint::BigUint;
use std::{ops::Range, sync::Arc};

use super::oracle::{eq_at, instance, levels, tensor, words, Q};

const SESSION: &[u8] = b"bitz-exponent-tests";

/// One instance: the first level's tensor factors (canonical residues, low
/// coordinate first) and its input bits, with column 0 all zero.
struct Case {
    shape: Vec<(u8, u8)>,
    factors: Vec<[u128; 2]>,
    bits: Vec<bool>,
}

impl Case {
    fn random(shape: &[(u8, u8)], seed: u64) -> Self {
        let (factors, bits) = instance(shape, seed);
        Self {
            shape: shape.to_vec(),
            factors,
            bits,
        }
    }
}

/// The protocol's integers: per level `T_j = sum_i lift(a_i) x_ij` with `a_i`,
/// `c_j` products of the level's tensor factors; level k + 1 reads the bits
/// of level k's partials under the factors `(1, 2^(2^v))`, v < 7, then level
/// k's column factors. `tamper` edits a level's partials before the next
/// level reads them; the target follows the edited chain.
type Tamper<'a> = &'a dyn Fn(usize, &mut Vec<u128>);

struct Truth {
    tables: Vec<Vec<bool>>,
    partials: Vec<Vec<u128>>,
    target: u128,
}

fn truth(case: &Case, tamper: Tamper<'_>) -> Truth {
    let q = BigUint::from(Q);
    let mut factors = case
        .factors
        .iter()
        .map(|pair| pair.map(BigUint::from))
        .collect::<Vec<_>>();
    let mut tables = vec![case.bits.clone()];
    let mut partials = Vec::new();
    let mut target = BigUint::ZERO;
    for (level, &(n, r)) in case.shape.iter().enumerate() {
        let (n, r) = (usize::from(n), usize::from(r));
        let coefficient = |range: Range<usize>, index: usize| {
            factors[range.clone()]
                .iter()
                .enumerate()
                .fold(BigUint::from(1u8), |product, (v, pair)| {
                    product * &pair[(index >> v) & 1] % &q
                })
        };
        let rows = (0..1usize << r)
            .map(|i| coefficient(0..r, i))
            .collect::<Vec<_>>();
        let columns = (0..1usize << (n - r))
            .map(|j| coefficient(r..n, j))
            .collect::<Vec<_>>();
        let table = tables.last().unwrap();
        let mut level_partials = (0..columns.len())
            .map(|j| {
                let sum = (0..rows.len())
                    .filter(|&i| table[i + (j << r)])
                    .map(|i| &rows[i])
                    .sum::<BigUint>();
                u128::try_from(sum).unwrap()
            })
            .collect::<Vec<_>>();
        tamper(level, &mut level_partials);
        if level + 1 == case.shape.len() {
            target = columns
                .iter()
                .zip(&level_partials)
                .map(|(c, &t)| c * BigUint::from(t))
                .sum::<BigUint>()
                % &q;
        } else {
            tables.push(
                level_partials
                    .iter()
                    .flat_map(|&t| (0..128).map(move |b| (t >> b) & 1 == 1))
                    .collect(),
            );
            let doubling = (0..7).map(|v| {
                [
                    BigUint::from(1u8),
                    BigUint::from(2u8).modpow(&BigUint::from(1u32 << v), &q),
                ]
            });
            factors = doubling.chain(factors[r..].iter().cloned()).collect();
        }
        partials.push(level_partials);
    }
    Truth {
        tables,
        partials,
        target: u128::try_from(target).unwrap(),
    }
}

/// Evaluates a claim's linear form on the true tables.
fn holds(claim: &BitClaim, tables: &[Vec<bool>]) -> bool {
    let sum = claim
        .terms
        .iter()
        .map(|term| {
            let table = &tables[term.table];
            let rows = term.rows.len();
            assert_eq!(rows << term.columns.len(), table.len());
            let columns = (0..table.len() / rows)
                .map(|j| eq_at(&term.columns, j))
                .collect::<Vec<_>>();
            table
                .iter()
                .enumerate()
                .filter(|&(_, &bit)| bit)
                .map(|(s, _)| term.rows[s % rows] * columns[s / rows])
                .sum::<F128>()
        })
        .sum::<F128>();
    sum == claim.value
}

struct Run {
    truth: Truth,
    partials: Vec<u128>,
    bytes: Vec<u8>,
    claims: Vec<BitClaim>,
}

/// A tampered case uses an unchecked witness built from its edited partials.
fn try_run(case: &Case, tamper: Option<Tamper<'_>>) -> Result<Run, BitzProveError> {
    let truth = truth(case, tamper.unwrap_or(&|_, _| {}));
    let input_words = words(&case.bits);
    with_modulus(Q, |prime| {
        let tensor = tensor(prime, &case.factors);
        let levels = levels(&case.shape);
        let input = PublicInput {
            prime,
            tensor: &tensor,
            target: prime.reduce_u128(truth.target),
            levels: &levels,
        };
        let root = AuxRoot::planned(&levels, &BitzVersion::DEFAULT).unwrap();
        let source = AuxSource::new(&levels, root.as_ref()).unwrap();
        let witness = if tamper.is_some() {
            BitzWitness::supplied_with_source(
                &levels,
                &input_words,
                truth.partials.clone(),
                source.as_ref(),
            )
            .unwrap()
        } else {
            let witness = BitzWitness::new(&input, &input_words).unwrap();
            assert_eq!(
                witness.terminal_partials(),
                truth.partials.last().map_or(&[][..], Vec::as_slice)
            );
            if let Some(rows) = witness.rows() {
                let payload = rows.as_flattened();
                let committed = truth.tables[1..]
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
                assert_eq!(&payload[..committed.len().div_ceil(64)], words(&committed));
                assert!(payload[committed.len().div_ceil(64)..]
                    .iter()
                    .all(|&word| word == 0));
            }
            witness
        };
        let mut transcript = prover_transcript::<Keccak>(&protocol_tag(SESSION), b"");
        let proof = prove(&input, &witness, &mut transcript)?;
        assert_eq!(transcript.narg_string(), b"");
        Ok(Run {
            partials: witness.terminal_partials().to_vec(),
            truth,
            bytes: proof.bytes,
            claims: proof.claims,
        })
    })
    .unwrap()
}

fn run(case: &Case, tamper: Option<Tamper<'_>>) -> Run {
    try_run(case, tamper).unwrap()
}

fn verify_run(
    case: &Case,
    target: u128,
    partials: &[u128],
    bytes: &[u8],
) -> Result<Vec<BitClaim>, BitzError> {
    with_modulus(Q, |prime| {
        let tensor = tensor(prime, &case.factors);
        let levels = levels(&case.shape);
        let input = PublicInput {
            prime,
            tensor: &tensor,
            target: prime.reduce_u128(target),
            levels: &levels,
        };
        let mut transcript = verifier_transcript::<Keccak>(&protocol_tag(SESSION), b"", &[]);
        verify(&input, partials, bytes, &mut transcript)
    })
    .unwrap()
}

/// Per case, the proof's field element count, sumcheck rounds and positive-difficulty sites.
type Shape = (&'static str, &'static [(u8, u8)], usize, usize, usize);

const CASES: [Shape; 11] = [
    ("terminal, n=12 r=8", &[(12, 8)], 129, 28, 33),
    ("terminal, one column", &[(10, 10)], 101, 20, 25),
    ("terminal, odd r", &[(11, 5)], 109, 24, 28),
    ("terminal, r=3", &[(9, 3)], 65, 14, 17),
    ("terminal, one row bit", &[(5, 1)], 21, 4, 6),
    ("terminal, n=13 r=11", &[(13, 11)], 193, 42, 49),
    ("one nonterminal", &[(16, 8), (15, 9)], 304, 70, 77),
    ("two nonterminal", &[(18, 9), (16, 8), (15, 7)], 347, 80, 87),
    (
        "terminal, one column after a nonterminal level",
        &[(9, 8), (8, 8)],
        116,
        24,
        29,
    ),
    ("terminal, no sumcheck rounds", &[(1, 1)], 5, 0, 1),
    (
        "terminal with widest columns",
        &[(10, 8), (9, 3)],
        196,
        44,
        50,
    ),
];

#[test]
fn honest_proofs_verify_with_true_claims() {
    for (seed, (name, shape, elements, rounds, sites)) in CASES.into_iter().enumerate() {
        let case = Case::random(shape, seed as u64);
        let run = run(&case, None);
        let claims = verify_run(&case, run.truth.target, &run.partials, &run.bytes).unwrap();
        assert_eq!(claims, run.claims, "{name}");
        assert_eq!(claims.len(), 3 * shape.len() - 1, "{name}");
        for (index, _) in shape.iter().enumerate() {
            let left = &claims[3 * index];
            let parity = &claims[(3 * index + 2).min(claims.len() - 1)];
            assert_eq!(left.kind, ClaimKind::LeftLeaf);
            assert_eq!(parity.kind, ClaimKind::Parity);
            assert_eq!(left.terms[0].columns, parity.terms[0].columns, "{name}");
        }
        let shared_columns = claims
            .iter()
            .flat_map(|claim| claim.terms.iter().map(|term| &term.columns))
            .max_by_key(|columns| columns.len())
            .unwrap();
        for claim in &claims {
            assert!(holds(claim, &run.truth.tables), "{name}: {claim:?}");
            assert!(claim
                .terms
                .iter()
                .all(|term| shared_columns.starts_with(&term.columns)));
        }
        let levels = levels(shape);
        let batch = Batch::new(&levels);
        assert_eq!(batch.sent_values(), elements as u64, "{name}");
        assert_eq!(
            batch
                .layers()
                .map(|layer| layer.parent_vars())
                .sum::<usize>(),
            rounds,
            "{name}"
        );
        let nonces = run.bytes.len() - 16 * elements;
        assert_eq!(nonces, sites * 8, "{name}");
    }
}

#[test]
fn absent_family_skips_the_prelude() {
    let case = Case::random(&[], 0);
    let run = run(&case, None);
    assert!(run.bytes.is_empty() && run.claims.is_empty() && run.partials.is_empty());
    assert_eq!(verify_run(&case, 0, &[], &[]).unwrap(), Vec::new());
    assert!(matches!(
        verify_run(&case, 0, &[], &[0]),
        Err(BitzError::AbsentFamily)
    ));
}

/// `T_0 = 0` replaced by `M = 2^128 - 1`: equal modulo M, so every forest
/// verifies, but odd, so the parity claim is false on the true bits.
#[test]
fn parity_catches_a_partial_right_mod_m_wrong_mod_two() {
    for levels in [&[(12, 8)][..], &[(16, 8), (15, 9)]] {
        let case = Case::random(levels, 7);
        let honest = truth(&case, &|_, _| {});
        let run = run(
            &case,
            Some(&|level, partials: &mut Vec<u128>| {
                if level == 0 {
                    assert_eq!(partials[0], 0);
                    partials[0] = u128::MAX;
                }
            }),
        );
        let claims = verify_run(&case, run.truth.target, &run.partials, &run.bytes).unwrap();
        let tables = if levels.len() == 1 {
            &honest.tables
        } else {
            &run.truth.tables
        };
        for claim in &claims {
            let parity_level_zero = claim.kind == ClaimKind::Parity && claim.level == 0;
            assert_eq!(
                holds(claim, tables),
                !parity_level_zero,
                "{levels:?} {claim:?}"
            );
        }
    }
}

/// `T_1 + 2` preserves parity but violates the forest relation.
#[test]
fn forests_catch_a_partial_right_mod_two_wrong_mod_m() {
    for levels in [&[(12, 8)][..], &[(16, 8), (15, 9)]] {
        let case = Case::random(levels, 8);
        let result = try_run(
            &case,
            Some(&|level, partials: &mut Vec<u128>| {
                if level == 0 {
                    partials[1] += 2;
                }
            }),
        );
        assert!(
            matches!(
                result.as_ref(),
                Err(
                    BitzProveError::Sumcheck(SumcheckError::RoundCheckFailed { round: 0, .. })
                        | BitzProveError::Bitz(BitzError::LayerProduct { layer: 0 })
                )
            ),
            "{levels:?}: {:?}",
            result.err()
        );
    }
}

#[test]
fn claims_bind_every_bit_table() {
    let case = Case::random(&[(16, 8), (15, 9)], 9);
    let run = run(&case, None);
    for (table, bit) in [(0, 300), (1, 129)] {
        let mut tables = run.truth.tables.clone();
        tables[table][bit] ^= true;
        assert!(
            run.claims.iter().any(|claim| !holds(claim, &tables)),
            "table {table}"
        );
    }
}

#[test]
fn verifier_rejects_tampered_messages_and_partials() {
    let case = Case::random(&[(16, 8), (15, 9)], 10);
    let run = run(&case, None);
    let verify =
        |partials: &[u128], bytes: &[u8]| verify_run(&case, run.truth.target, partials, bytes);
    let levels = levels(&case.shape);
    let batch = Batch::new(&levels);
    let first_layer = batch.layers().next().unwrap();
    let root_start = 8;
    let round_start = root_start + 16 * batch.asserted_root_count() + 8;
    let child_start = round_start + (16 * ARITY + 8) * first_layer.parent_vars();
    for (message, at) in [
        ("asserted root", root_start),
        ("round quotient", round_start),
        ("child tuple", child_start),
    ] {
        let mut bytes = run.bytes.clone();
        bytes[at] ^= 1;
        assert!(verify(&run.partials, &bytes).is_err(), "{message}");
    }
    let first_leaf = run.bytes.len() - 16 * batch.forest_count();
    let mut bytes = run.bytes.clone();
    bytes[first_leaf] ^= 1;
    assert!(matches!(
        verify(&run.partials, &bytes),
        Err(BitzError::LeafClaim)
    ));
    let mut partials = run.partials.clone();
    partials[3] += 1;
    assert!(matches!(
        verify(&partials, &run.bytes),
        Err(BitzError::Target)
    ));
    let mut bytes = run.bytes.clone();
    bytes.push(0);
    assert!(matches!(
        verify(&run.partials, &bytes),
        Err(BitzError::Decode(ProofDecodeError::TrailingBytes))
    ));
    assert!(verify(&run.partials, &run.bytes[..run.bytes.len() - 1]).is_err());
}

/// The planned source of a multilevel family shares its rows with the auxiliary commitment.
#[test]
fn planned_witness_shares_its_rows_with_the_auxiliary_commit_path() {
    let mut counts = [0; IntegerClass::COUNT];
    counts[IntegerClass::Secp256k1MulMod as usize] = 4096;
    let planned = plan(&IntegerShape { counts, log_T: 20 }, &BitzVersion::DEFAULT);
    let schedule = planned.unwrap().unwrap().schedule;
    let source = AuxSource::new(&schedule.levels, schedule.aux.as_ref())
        .unwrap()
        .unwrap();
    let n = usize::from(schedule.levels.first().unwrap().n());
    let zeros = vec![0; (1usize << n).div_ceil(64)];
    with_modulus(Q, |prime| {
        let input = PublicInput {
            prime,
            tensor: &CoefficientTensor::new(vec![[prime.one(); 2]; n]),
            target: prime.zero(),
            levels: &schedule.levels,
        };
        assert!(BitzWitness::new_with_source(&input, &zeros, None).is_err());
        let witness = BitzWitness::new_with_source(&input, &zeros, Some(&source)).unwrap();
        let rows = witness.rows().unwrap();
        assert!(Arc::ptr_eq(&rows, &witness.rows().unwrap()));
        assert_eq!(rows.len(), 1usize << source.geometry().log_rows);
        assert!(rows.as_flattened().iter().all(|&word| word == 0));
        let tag = protocol_tag(SESSION);
        let mut transcript = prover_transcript::<Keccak>(&tag, b"");
        let (bytes, _) = commit(source.clone(), rows, &mut transcript).unwrap();
        let mut verifier = verifier_transcript::<Keccak>(&tag, b"", transcript.narg_string());
        let session = commit_session(Some(source.clone()), Some(&bytes), &mut verifier).unwrap();
        assert!(session.is_some());
        verifier.check_eof().unwrap();
    })
    .unwrap();
}

/// A proof whose transcript bound the terminal partials in another order.
#[test]
fn verifier_rejects_a_reordered_absorb() {
    let mut case = Case::random(&[(12, 8)], 11);
    // Unit column coefficients keep the target fixed after reordering the partials.
    case.factors[8..].fill([1, 1]);
    let run = run(&case, None);
    let mut reordered = run.partials.clone();
    assert_ne!(reordered[1], reordered[2]);
    reordered.swap(1, 2);
    let result = verify_run(&case, run.truth.target, &reordered, &run.bytes);
    assert!(
        matches!(
            result,
            Err(BitzError::Transcript(_)
                | BitzError::Sumcheck(SumcheckError::ProofOfWorkRejected { .. })
                | BitzError::LayerProduct { .. }
                | BitzError::LeafClaim)
        ),
        "{result:?}"
    );
}

#[test]
fn zero_variable_top_layer_checks_the_child_product() {
    for shape in [&[(12, 12)][..], &[(12, 8)]] {
        let case = Case::random(shape, 13);
        let run = run(&case, None);
        let _ = verify_run(&case, run.truth.target, &run.partials, &run.bytes).unwrap();
        let levels = levels(shape);
        let batch = Batch::new(&levels);
        let layer = batch.layers().next().unwrap();
        // These single-level forests send a root nonce only for the multi-column case.
        let root_nonce = 8 * usize::from(batch.column_log() != 0);
        let first_child = root_nonce + (16 * ARITY + 8) * layer.parent_vars();
        let mut tampered = run.bytes;
        tampered[first_child] ^= 1;
        assert!(matches!(
            verify_run(&case, run.truth.target, &run.partials, &tampered),
            Err(BitzError::LayerProduct { layer: 0 })
        ));
    }
}

/// Verifier F128 products on all-ones tensors, where every first-level
/// exponentiation is one window. The batch costs five products per round and
/// six per layer, plus the root and leaf interpolations. Each real leaf uses
/// `2R - 2` products for its bit claim. The remaining products are for the
/// terminal root and parity, the nonzero upper 11-bit windows of `g^T_j`, and on later
/// levels one product per modular-doubling overflow plus `g^(-q)` once.
#[cfg(feature = "binary-mul-count")]
#[test]
fn verifier_products_match_the_cost_formula() {
    use binary_jolt_verifier::bitz::{
        generator::{partial_bases, pow_g},
        plan::BitzVersion,
    };
    assert_eq!(BitzVersion::DEFAULT.gkr_round_h, [2 + 1, 4 + 1]);
    assert_eq!(BitzVersion::DEFAULT.gkr_layer_h, [2 * 2 - 2, 2 * 4 - 2]);
    for levels in [
        &[(1, 1)][..],
        &[(12, 12)][..],
        &[(12, 8)][..],
        &[(11, 5)][..],
        &[(16, 8), (15, 9)][..],
        &[(18, 9), (16, 8), (15, 7)][..],
    ] {
        let mut case = Case::random(levels, 12);
        // Every row lift is 1, so every first-level exponentiation is a single window.
        case.factors.fill([1, 1]);
        let run = run(&case, None);
        let _ = (pow_g(1), partial_bases());
        let _ = F128::take_multiplication_counts();
        let _ = verify_run(&case, run.truth.target, &run.partials, &run.bytes).unwrap();
        let measured = F128::take_multiplication_counts().iter().sum::<u64>();
        let terminal = run.truth.partials.last().unwrap();
        assert_eq!(measured, expected_products(levels, terminal), "{levels:?}");
    }
}

#[cfg(feature = "binary-mul-count")]
fn expected_products(levels: &[(u8, u8)], terminal: &[u128]) -> u64 {
    let pairs = (levels.len() - 1) as u64;
    let columns = u64::from(levels.iter().map(|&(n, r)| n - r).max().unwrap());
    let max_rows = u64::from(levels.iter().map(|&(_, r)| r).max().unwrap());
    let layers = max_rows.div_ceil(2);
    let padded_rows = 2 * layers;
    let slots = u64::from((2 * pairs).bit_width());
    let rounds = layers * (columns + slots + layers - 1);
    let root_products = if slots == 0 {
        0
    } else {
        // An equal pair cancels the low slot coordinate. The terminal uses every coordinate.
        pairs * (slots - 1) + slots
    };
    let padded_leaf_products =
        |rows: u64| slots.saturating_sub(1) + (padded_rows - rows).saturating_sub(1) + 2;
    let q = BigUint::from(Q);
    let overflows = (0..127u32)
        .filter(|&b| BigUint::from(2u8).modpow(&BigUint::from(b), &q) * 2u8 >= q)
        .count() as u64;
    let window_products = |exponent: u128| {
        (11..u128::BITS)
            .step_by(11)
            .filter(|shift| (exponent >> shift) & 0x7ff != 0)
            .count() as u64
    };
    let mut products = 5 * rounds + 6 * layers + root_products;
    products += terminal.iter().map(|&t| window_products(t)).sum::<u64>();
    if levels.len() > 1 {
        products += window_products(u128::MAX - Q);
    }
    for (index, &(n, r)) in levels.iter().enumerate() {
        let (n, r) = (u32::from(n), u32::from(r));
        let c = n - r;
        products += padded_leaf_products(u64::from(r)) + (2 << r) - 2;
        if index > 0 && r >= 7 {
            products += overflows << (r - 7);
        }
        if index + 1 == levels.len() {
            products += if c == 0 {
                1
            } else {
                2 * ((1 << c) - 2) + (1 << c)
            };
        } else {
            products += padded_leaf_products(7) + 254;
        }
    }
    products
}
