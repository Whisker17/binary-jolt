use super::{case, element, fields, ok, outcome, SEED};
use binary_jolt_verifier::{
    commitment::{BitsGeometry, FaceClaim},
    points::eq_index,
    whir::{
        bridge::{slice_claims, tau, BridgeWeight},
        challenge::ClaimCoefficients,
        code::{encode_by_definition, DomainTable},
        error::WhirError,
        fold::{fold_leaf, position_point, FoldChallenges, RoundRecord},
        projection::overflow_correction,
        sample::{sample_coordinates, sample_value, sample_weight},
    },
};
use jolt_field::{One, Zero, F128};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde_json::{json, Value};

fn random(rng: &mut StdRng, n: usize) -> Vec<F128> {
    (0..n).map(|_| F128::from_raw(rng.gen())).collect()
}

fn folds(cases: &mut Vec<Value>, rng: &mut StdRng) {
    for affine in [false, true] {
        let form = if affine { "affine" } else { "scalar" };
        for k in 0..=5 {
            let mut lanes = random(rng, 1 << k);
            let initial = F128::from_raw(rng.gen());
            let mut sigma = initial;
            let mut rounds = vec![];
            let mut challenges = vec![];
            let mut claims = vec![];
            for i in 0..k {
                let a = if k == 2 {
                    F128::from_raw(i)
                } else {
                    F128::from_raw(rng.gen())
                };
                let b = F128::from_raw(rng.gen());
                let record = if affine {
                    RoundRecord::Affine(rng.gen::<[u128; 4]>().map(F128::from_raw))
                } else {
                    RoundRecord::Scalar(rng.gen::<[u128; 2]>().map(F128::from_raw))
                };
                let ch = if affine {
                    FoldChallenges::Affine { a, b }
                } else {
                    FoldChallenges::Scalar { a }
                };
                sigma = ch.next_claim(sigma, &record).unwrap();
                claims.push(element(sigma));
                rounds.push(json!({"message":fields(record.values()),"a":element(a),"b":affine.then(||element(b))}));
                challenges.push(ch);
            }
            let x = 0x8000_0035;
            let input = json!({"x":x,"form":form,"sigma":element(initial),"lanes":fields(&lanes),"rounds":rounds});
            let leaf = fold_leaf(&mut lanes, &challenges, position_point(x)).unwrap();
            cases.push(case(
                "fold",
                format!("{form}_{k}"),
                input,
                ok(json!({"claims":claims,"leaf":element(leaf)})),
            ));
        }
        let a = F128::one();
        let (ch, record) = if affine {
            (
                FoldChallenges::Affine { a, b: a },
                RoundRecord::Scalar([a; 2]),
            )
        } else {
            (FoldChallenges::Scalar { a }, RoundRecord::Affine([a; 4]))
        };
        let input = json!({
            "sigma": element(a), "message": fields(record.values()),
            "a": element(a), "b": affine.then(||element(a)),
        });
        cases.push(case(
            "next_claim",
            format!("{form}_mismatch"),
            input,
            outcome(ch.next_claim(a, &record).map(element)),
        ));
    }
    let mut lanes = random(rng, 3);
    let a = F128::one();
    cases.push(case(
        "fold_leaf",
        "wrong_lanes",
        json!({"lanes":fields(&lanes),"x":1,"a":element(a)}),
        outcome(fold_leaf(&mut lanes, &[FoldChallenges::Scalar { a }], a).map(element)),
    ));
}

// The small-domain oracle also supplies the position guard from
// whir/code/tests.rs::final_code_evaluation_literal_and_shape.
fn code(c: usize, d: usize, xs: &[usize], g: &[F128]) -> Result<Vec<String>, WhirError> {
    let table = DomainTable::<F128>::new(c, d)?;
    let full = if d <= 8 {
        Some(encode_by_definition(g, c, d, 1)?)
    } else {
        None
    };
    xs.iter()
        .map(|&position| {
            let value = sample_value(position_point(position), g).unwrap();
            if let Some(full) = &full {
                let expected = full
                    .get(position)
                    .ok_or(WhirError::FinalCodeMismatch { position })?;
                assert_eq!(&value, expected);
            }
            let direct = g
                .iter()
                .enumerate()
                .map(|(j, &v)| {
                    (0..c)
                        .filter(|l| j >> l & 1 == 1)
                        .fold(v, |p, l| p * table.w_hat(l, position as u32))
                })
                .sum::<F128>();
            assert_eq!(value, direct);
            Ok(element(value))
        })
        .collect()
}

fn codes(cases: &mut Vec<Value>, rng: &mut StdRng) {
    for (c, n) in [
        (0, 0),
        (32, 0),
        (0, 1),
        (3, 5),
        (6, 64),
        (31, 64),
        (32, 1),
        (2, 5),
        (7, 65),
    ] {
        let h = random(rng, n);
        let x = u32::MAX as usize;
        cases.push(case(
            "overflow",
            format!("{c}_{n}"),
            json!({"c":c,"x":x,"h":fields(&h)}),
            outcome(overflow_correction(c, &h, x).map(element)),
        ));
    }
    let literal = [1, 2, 4, 8].map(F128::from_raw);
    for (id, c, d, xs, g) in [
        ("constant", 0, 0, vec![0], random(rng, 1)),
        ("empty", 2, 3, vec![], literal.to_vec()),
        ("unsorted", 2, 3, vec![4, 2, 4], literal.to_vec()),
        ("full", 4, 4, (0..16).collect(), random(rng, 16)),
        (
            "high",
            3,
            32,
            vec![0, 7, 0x80000005, 0xfffffff0, 0xfffffff3, 0xffffffff],
            random(rng, 8),
        ),
        ("c_above_d", 2, 1, vec![0], literal.to_vec()),
        ("d_above_32", 0, 33, vec![0], random(rng, 1)),
        ("short", 2, 3, vec![0], literal[..3].to_vec()),
        ("outside", 2, 3, vec![2, 8], literal.to_vec()),
    ] {
        cases.push(case(
            "final_code",
            id,
            json!({"c":c,"d":d,"positions":xs,"values":fields(&g)}),
            outcome(code(c, d, &xs, &g)),
        ));
    }
}

fn weighted(seed: F128, terms: &[F128]) -> (Vec<String>, F128) {
    let mut coefficients = ClaimCoefficients::new(seed);
    let powers: Vec<_> = terms.iter().map(|_| coefficients.next_query()).collect();
    let sum = powers.iter().zip(terms).map(|(&p, &v)| p * v).sum::<F128>();
    assert_eq!(
        sum,
        terms
            .iter()
            .rev()
            .fold(F128::zero(), |acc, &v| (acc + v) * seed)
    );
    (fields(&powers), sum)
}

fn batches(cases: &mut Vec<Value>, rng: &mut StdRng) {
    let q = random(rng, 34);
    let z = F128::from_raw(rng.gen());
    for n in [0, 1, 33, 34] {
        let weight = sample_weight(z, &q[..n]);
        let result = match weight {
            Some(w) => {
                let mut coords = vec![F128::zero(); n];
                sample_coordinates(z, &mut coords);
                ok(json!({"coordinates":fields(&coords),"weight":element(w)}))
            }
            None => json!({"error":"None"}),
        };
        cases.push(case(
            "sample",
            n.to_string(),
            json!({"z":element(z),"q":fields(&q[..n])}),
            result,
        ));
    }
    let q = &q[..6];
    for (id, offset, xs, n) in [
        ("commit", 0, vec![], 2),
        ("both", 2, vec![1, 3, 17, 31], 2),
        ("queries", 4, vec![2, 4, 7], 0),
        ("empty_suffix", 6, vec![0], 0),
    ] {
        let suffix = &q[offset..];
        let [lambda, gamma] = rng.gen::<[u128; 2]>().map(F128::from_raw);
        let values = random(rng, xs.len());
        let zs = random(rng, n);
        let ys = random(rng, n);
        let (lp, queries) = weighted(lambda, &values);
        let (gp, samples) = weighted(gamma, &ys);
        let weights = |points: &[F128]| {
            points
                .iter()
                .map(|&z| sample_weight(z, suffix).unwrap())
                .collect::<Vec<_>>()
        };
        let qw = weights(&xs.iter().copied().map(position_point).collect::<Vec<_>>());
        let sw = weights(&zs);
        let weight = weighted(lambda, &qw).1 + weighted(gamma, &sw).1;
        let input = json!({
            "q": fields(q), "offset": offset, "positions": xs, "values": fields(&values),
            "z": fields(&zs), "y": fields(&ys), "lambda": element(lambda), "gamma": element(gamma),
        });
        let result = json!({
            "suffix": fields(suffix), "lambda_powers": lp, "gamma_powers": gp,
            "query_weights": fields(&qw), "sample_weights": fields(&sw),
            "claim": element(queries+samples), "weight": element(weight),
        });
        cases.push(case("batch", id, input, ok(result)));
        let mut g = random(rng, 1 << suffix.len());
        let input = json!({"values":fields(&g),"q":fields(q),"offset":offset});
        let direct = g
            .iter()
            .enumerate()
            .map(|(i, &v)| v * eq_index(suffix, i).unwrap())
            .sum::<F128>();
        let rounds: Vec<_> = suffix
            .iter()
            .map(|&a| FoldChallenges::Scalar { a })
            .collect();
        let value = fold_leaf(&mut g, &rounds, F128::zero()).unwrap();
        assert_eq!(value, direct);
        cases.push(case("closing", id, input, ok(element(value))));
    }
}

fn bridge(cases: &mut Vec<Value>, rng: &mut StdRng) {
    let columns = random(rng, 256);
    let rho = random(rng, 8);
    let row = random(rng, 3);
    let face = FaceClaim {
        column_point: &rho,
        row_point: &row,
        columns: &columns,
    };
    let s = slice_claims(
        &face,
        BitsGeometry {
            log_rows: row.len(),
        },
    )
    .unwrap();
    let transpose: Vec<_> = (0..128)
        .map(|j| {
            F128::from_raw(
                s.iter()
                    .enumerate()
                    .fold(0, |t, (b, v)| t | (((v.to_raw() >> j) & 1) << b)),
            )
        })
        .collect();
    for (b, &v) in s.iter().enumerate() {
        assert_eq!(
            v,
            (F128::one() + rho[7]) * columns[b] + rho[7] * columns[b + 128]
        );
    }
    let alpha = F128::from_raw(rng.gen());
    let tau_value = tau(&s, alpha);
    let mut power = F128::one();
    let mut sum = F128::zero();
    for &t in &transpose {
        sum += power * t;
        power *= alpha;
    }
    assert_eq!(tau_value, sum);
    let input = json!({
        "columns": fields(&columns), "rho": fields(&rho), "row": fields(&row), "alpha": element(alpha),
    });
    let result =
        json!({"partials":fields(&s),"transpose":fields(&transpose),"tau":element(tau_value)});
    cases.push(case("partials", "transpose", input, ok(result)));
    let boolean = [0, 1, 1, 0].map(F128::from_raw);
    let conjugate = (0..37).fold(F128::from_raw(2), |a, _| a * a);
    for (id, r, q, a) in [
        ("random", random(rng, 5), random(rng, 5), alpha),
        ("boolean", boolean.to_vec(), boolean.to_vec(), alpha),
        ("mixed", boolean.to_vec(), random(rng, 4), alpha),
        ("conjugate", random(rng, 4), random(rng, 4), conjugate),
    ] {
        let mut bridge = BridgeWeight::new();
        for (&x, &y) in r.iter().zip(&q) {
            bridge.absorb(x, y);
        }
        let weight = bridge.finish(a);
        let direct = (0..1 << q.len())
            .map(|z| {
                let bits = eq_index(&r, z).unwrap().to_raw();
                let mut power = F128::one();
                let mut phi = F128::zero();
                for h in 0..128 {
                    if bits >> h & 1 == 1 {
                        phi += power;
                    }
                    power *= a;
                }
                eq_index(&q, z).unwrap() * phi
            })
            .sum::<F128>();
        assert_eq!(weight, direct);
        cases.push(case(
            "bridge",
            id,
            json!({"r":fields(&r),"q":fields(&q),"alpha":element(a)}),
            ok(element(weight)),
        ));
    }
}

pub(super) fn vectors() -> Vec<Value> {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut cases = Vec::new();
    folds(&mut cases, &mut rng);
    codes(&mut cases, &mut rng);
    batches(&mut cases, &mut rng);
    bridge(&mut cases, &mut rng);
    cases
}
