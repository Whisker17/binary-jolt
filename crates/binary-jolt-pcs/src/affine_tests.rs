#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests fold fixed-length vectors"
)]

use super::{AffineResponse, BLOCK_LEN};
use crate::induce::inner_product;
use crate::open::test_support::on_threads;
use crate::rounds::RoundState;
use binary_jolt_verifier::whir::code::DomainTable;
use binary_jolt_verifier::whir::fold::{fold_leaf, position_point, FoldChallenges, RoundRecord};
use binary_jolt_verifier::whir::projection::{overflow_correction, Projection};
use jolt_field::{One, Zero, F128};
use rayon::ThreadPoolBuilder;

fn element(seed: u128) -> F128 {
    F128::from_raw(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15_f39c_c060_5ced_c835) ^ (seed << 64))
}

/// `X_t(x) = Π_{l ∈ bits(t)} Ŵ_l(x)`, by the definition of the novel basis.
fn basis(table: &DomainTable<F128>, t: usize, x: u32) -> F128 {
    (0..usize::BITS as usize)
        .filter(|l| t >> l & 1 == 1)
        .map(|l| table.w_hat(l, x))
        .fold(F128::one(), |p, w| p * w)
}

fn evaluate(table: &DomainTable<F128>, coefficients: &[F128], offset: usize, x: u32) -> F128 {
    coefficients
        .iter()
        .enumerate()
        .map(|(t, g)| *g * basis(table, offset + t, x))
        .sum()
}

/// Folds `2^k` random lane polynomials of `K = 2^c` coefficients through `k`
/// affine rounds and checks the prover's message, overflow and records
/// against direct evaluation at `points` positions.
fn check_level(c: usize, k: usize, threads: usize, points: &[u32]) {
    let (rows, lanes) = (1usize << c, 1usize << k);
    let table = DomainTable::<F128>::new(c + 2, c + 3).unwrap();
    let message: Vec<F128> = (0..rows * lanes).map(|i| element(i as u128 + 1)).collect();
    let weight: Vec<F128> = (0..rows * lanes)
        .map(|i| element(3 * i as u128 + 7))
        .collect();
    // Lane u is the polynomial Σ_w m[w·L + u]·X_w.
    let lane = |u: usize| -> Vec<F128> { (0..rows).map(|w| message[w * lanes + u]).collect() };
    let mut sigma = inner_product(&message, &weight).unwrap();
    let mut folded_weight = weight.clone();
    let mut state = RoundState::new(message.clone(), weight).unwrap();
    let mut challenges = Vec::new();
    let mut seed = 1000 * (c + k) as u128;
    let next = |seed: &mut u128| {
        *seed += 1;
        element(*seed)
    };
    let (overflow, _) = on_threads(threads, || {
        state.run_affine_level(c, k, false, &mut |record| {
            let (a, b) = (next(&mut seed), next(&mut seed));
            let round = FoldChallenges::Affine { a, b };
            sigma = round.next_claim(sigma, &RoundRecord::Affine(record))?;
            folded_weight = folded_weight
                .chunks(2)
                .map(|w| w[0] + round.a() * (w[0] + w[1]))
                .collect();
            challenges.push(round);
            Ok(AffineResponse { a, b })
        })
    })
    .unwrap();
    assert_eq!(state.message.len(), rows);
    assert_eq!(overflow.len(), k);
    // The claim update tracks the folded inner product.
    assert_eq!(state.weight, folded_weight);
    assert_eq!(
        inner_product(&state.message, &folded_weight).unwrap(),
        sigma
    );
    for &x in points {
        let z = position_point::<F128>(x as usize);
        // The full unprojected fold, evaluated pointwise: Y(β(x)) = β(x).
        let mut values: Vec<F128> = (0..lanes)
            .map(|u| evaluate(&table, &lane(u), 0, x))
            .collect();
        for round in &challenges {
            let FoldChallenges::Affine { a, b } = *round else {
                unreachable!()
            };
            values = values
                .chunks(2)
                .map(|p| (F128::one() + a) * p[0] + a * p[1] + b * z * p[1])
                .collect();
        }
        let full = values[0];
        let projected = evaluate(&table, &state.message, 0, x);
        assert_eq!(
            projected + evaluate(&table, &overflow, rows, x),
            full,
            "message and overflow at {x}"
        );
        let leaves: Vec<F128> = (0..lanes)
            .map(|u| evaluate(&table, &lane(u), 0, x))
            .collect();
        let v_x = fold_leaf(&mut leaves.clone(), &challenges, z).unwrap();
        assert_eq!(v_x, full, "leaf fold at {x}");
        assert_eq!(
            v_x + overflow_correction(c, &overflow, x as usize).unwrap(),
            projected,
            "overflow correction at {x}"
        );
    }
}

// keep: (c) affine projection against direct polynomial folding
#[test]
fn affine_level_matches_the_unprojected_fold_and_the_claim() {
    for (c, k) in [(0, 1), (1, 2), (2, 4), (3, 3), (4, 2)] {
        let points: Vec<u32> = (0..4u32 << c).collect();
        check_level(c, k, 1, &points);
    }
    // 2^16 elements on eight threads fold in sixteen blocks of 128 rows, so
    // a block's first row reads the last row of a later block.
    check_level(11, 5, 8, &[0, 1, 2047, 2048, 6000, 8191]);
}

/// One affine level from the definitions, on rows of lanes: each round's
/// record `u_0 = Σ m_e·ω_e`, `u_2 = Σ (m_e + m_o)·(ω_e + ω_o)`,
/// `e_0 = Σ N(m_o)·ω_e`, `e_1 = Σ N(m_o)·ω_o`; the folds
/// `(1+a)·m_e + a·m_o + b·N(m_o)` and `(1+a)·ω_e + a·ω_o`; and the overflow
/// `h' = (1+a)·h_e + a·h_o + b·(N(h_o) + κ̄_c·m_o[K−1]·[s = 0])` with `N`
/// untruncated. Returns the records, message, weight and overflow.
fn naive_level(
    message: &[F128],
    weight: &[F128],
    c: usize,
    rounds: &[AffineResponse<F128>],
) -> [Vec<F128>; 4] {
    let projection = Projection::<F128>::new(c).unwrap();
    let rows = 1 << c;
    let lanes = message.len() / rows;
    let mut m: Vec<Vec<F128>> = message.chunks(lanes).map(<[F128]>::to_vec).collect();
    let mut w: Vec<Vec<F128>> = weight.chunks(lanes).map(<[F128]>::to_vec).collect();
    let mut h: Vec<Vec<F128>> = Vec::new();
    let mut records = Vec::new();
    for &AffineResponse { a, b } in rounds {
        let half = m[0].len() / 2;
        let odd = |row: &[F128]| -> Vec<F128> { (0..half).map(|u| row[2 * u + 1]).collect() };
        let image = |values: &dyn Fn(usize) -> Vec<F128>, s: usize| -> Option<Vec<F128>> {
            projection.gather(s).map(|g| {
                let (p, q) = (values(g.previous), values(g.partner));
                (0..half).map(|u| g.scale * (p[u] + q[u])).collect()
            })
        };
        let v: Vec<Vec<F128>> = m.iter().map(|row| odd(row)).collect();
        let n: Vec<Vec<F128>> = (0..rows)
            .map(|s| image(&|r| v[r].clone(), s).unwrap_or_else(|| vec![F128::zero(); half]))
            .collect();
        let mut record = [F128::zero(); 4];
        for r in 0..rows {
            for u in 0..half {
                let [me, mo, we, wo] = [m[r][2 * u], m[r][2 * u + 1], w[r][2 * u], w[r][2 * u + 1]];
                record[0] += me * we;
                record[1] += (me + mo) * (we + wo);
                record[2] += n[r][u] * we;
                record[3] += n[r][u] * wo;
            }
        }
        records.extend(record);
        let held = h.len();
        let vh = |t: usize| {
            if t < held {
                odd(&h[t])
            } else {
                vec![F128::zero(); half]
            }
        };
        let fold = |row: &[F128], u: usize| (F128::one() + a) * row[2 * u] + a * row[2 * u + 1];
        h = (0..=held)
            .map(|s| {
                let gathered = image(&vh, s).unwrap_or_else(|| {
                    v[rows - 1]
                        .iter()
                        .map(|v| projection.carry() * *v)
                        .collect()
                });
                (0..half)
                    .map(|u| {
                        let base = if s < held {
                            fold(&h[s], u)
                        } else {
                            F128::zero()
                        };
                        base + b * gathered[u]
                    })
                    .collect()
            })
            .collect();
        m = (0..rows)
            .map(|r| (0..half).map(|u| fold(&m[r], u) + b * n[r][u]).collect())
            .collect();
        w = w
            .iter()
            .map(|row| (0..half).map(|u| fold(row, u)).collect())
            .collect();
    }
    [records, m.concat(), w.concat(), h.concat()]
}

/// The engine against [`naive_level`] for every `(c, k)` with `k ≤ 5`,
/// `k ≤ K` and `c + k ≤ 14`, and for `(16, 2)`, a message of `2^18` values,
/// in blocks of two rows, of `2^8` values and of [`BLOCK_LEN`] values, on one
/// and seven threads, with and without a level boundary.
// keep: (c) affine fold definitions and buffer reuse across block layouts
#[test]
fn affine_level_matches_the_fold_definitions_in_every_block_layout() {
    let mut shapes: Vec<(usize, usize)> = (0..=13)
        .flat_map(|c| (1..=5).map(move |k| (c, k)))
        .filter(|&(c, k)| k <= 1 << c && c + k <= 14)
        .collect();
    shapes.push((16, 2));
    for (threads, block_len) in [1, 7]
        .into_iter()
        .flat_map(|threads| [4, 1 << 8, BLOCK_LEN].map(|block_len| (threads, block_len)))
    {
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for &(c, k) in &shapes {
            let len = 1usize << (c + k);
            let seed = (len as u128) << 4 | k as u128;
            let message: Vec<F128> = (0..len).map(|i| element(seed + i as u128)).collect();
            let weight: Vec<F128> = (0..len)
                .map(|i| element(seed + (len + i) as u128))
                .collect();
            let mut draws = (0..).map(|i| element(seed + (2 * len + i) as u128));
            let rounds: Vec<_> = (0..k)
                .map(|_| AffineResponse {
                    a: draws.next().unwrap(),
                    b: draws.next().unwrap(),
                })
                .collect();
            let expected = naive_level(&message, &weight, c, &rounds);
            for release in [false, true] {
                let mut state = RoundState::new(message.clone(), weight.clone()).unwrap();
                let pointer = state.message.as_ptr();
                let mut records = Vec::new();
                let mut responses = rounds.iter().copied();
                let (overflow, old) = pool
                    .install(|| {
                        let respond = &mut |record| {
                            records.extend(record);
                            Ok(responses.next().unwrap())
                        };
                        state.run_affine_blocks(c, k, release, block_len, respond)
                    })
                    .unwrap();
                let shape =
                    format!("c={c} k={k} threads={threads} block={block_len} release={release}");
                assert_eq!(records, expected[0], "records {shape}");
                assert_eq!(state.message, expected[1], "message {shape}");
                assert_eq!(state.weight, expected[2], "weight {shape}");
                assert_eq!(overflow, expected[3], "overflow {shape}");
                if let Some((old_message, old_weight)) = old {
                    assert!(release, "{shape}");
                    assert_eq!(old_message.as_ptr(), pointer, "{shape}");
                    assert_eq!([old_message.capacity(), old_weight.capacity()], [len; 2]);
                    assert_eq!(state.message.capacity(), len >> k, "{shape}");
                } else {
                    assert!(!release, "{shape}");
                    assert_eq!(state.message.as_ptr(), pointer, "{shape}");
                }
            }
        }
    }
}
