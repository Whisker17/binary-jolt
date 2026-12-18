//! `ChunkMirror` in batch `reduce.cycles`: the squeeze order, and rejection of
//! a chunk that is not one-hot on one cycle.

use super::read_checking_support::point;
use crate::support;
use binary_jolt_arith::{mirror_pair, BitsRow, Chunk, DigitZero, Layout, SHEET_COLUMNS};
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_transcript::sumcheck::BINARY_ROUND_ENCODING;
use binary_jolt_transcript::ScriptedLaneInspection;
use binary_jolt_verifier::points;
use binary_jolt_verifier::stages::reduce::cycles::{
    BitsReductionChallenges, BitsReductionOutputClaims, ChunkMirror, RamRaProductChallenges,
    ReduceCyclesBatchChallenges, ReduceCyclesBatchInputClaims, ReduceCyclesBatchInputPoints,
    ReduceCyclesBatchOutputClaims, ReduceCyclesBatchSumchecks,
};
use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_protocol_traits::claims::SumcheckChallenges;
use jolt_sumcheck::{ClearSumcheckRecorder, SumcheckProof, SumcheckRecorder};
use jolt_transcript::NoCommitment;
use jolt_transcript::{protocol_tag, prover_transcript, FieldTranscript, Keccak};
use rand::{rngs::StdRng, SeedableRng};

fn relation(layout: &Layout, log_t: usize, seed: u64) -> ChunkMirror<F128> {
    let rng = &mut StdRng::seed_from_u64(seed);
    ChunkMirror::new(
        layout,
        &point(rng, layout.log_K_bytecode()),
        &point(rng, layout.log_K_ram()),
        &point(rng, 17),
        point(rng, log_t),
    )
    .unwrap()
}

// keep: (c) the batch draws the five reduction coefficients, then `c.Read, c.Val`, then
// one `μ_c` per chunk in chunk order, and nothing else
#[test]
fn coefficients_are_drawn_after_the_ram_coefficients_in_chunk_order() {
    let (_, _, witness) = support::separating_fixture();
    let layout = witness.layout();
    let log_t = witness.cycle_count().ilog2() as usize;
    let mut batch = ReduceCyclesBatchSumchecks::<F128>::for_geometry(log_t, layout).unwrap();
    batch.chunk_mirror = relation(layout, log_t, 7);
    let mut transcript = recorded_fixture(b"chunk-mirror-squeeze");
    let challenges = batch.draw_challenges(&mut transcript).unwrap();
    let b = challenges.bits_reduction;
    let mut actual = vec![
        b.variant_bits,
        b.pos_ra_0,
        b.pos_ra_1,
        b.should_branch,
        b.inc,
        challenges.ram_ra_product.read,
        challenges.ram_ra_product.val,
    ];
    assert_eq!(b.inc_link, None);
    assert_eq!(challenges.chunk_mirror.mu.len(), layout.chunks().count());
    actual.extend(challenges.chunk_mirror.mu);
    let mut twin = recorded_fixture(b"chunk-mirror-squeeze");
    let expected: Vec<F128> = (0..actual.len())
        .map(|_| FieldTranscript::<F128>::challenge(&mut twin).unwrap())
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(transcript.state(), twin.state());
}

/// Committed rows with chunk `bad.1` of cycle `bad.0` holding stored
/// indicators 1 and 2 as well: weight two under affine digit zero.
fn tampered(witness: &BinaryJoltWitness, bad: Option<(usize, Chunk)>) -> Vec<BitsRow> {
    let mut rows = witness.bits().to_vec();
    if let Some((cycle, chunk)) = bad {
        let start = usize::from(chunk.start());
        for column in [start, start + 1] {
            let row = &mut rows[column / SHEET_COLUMNS * witness.cycle_count() + cycle];
            row[(column % SHEET_COLUMNS) / 64] |= 1 << (column % 64);
        }
    }
    rows
}

/// `[A_c, Ā_c]` over the cycles, read from `rows`.
fn mirror_tables(
    relation: &ChunkMirror<F128>,
    rows: &[BitsRow],
    cycles: usize,
) -> Vec<[Vec<F128>; 2]> {
    relation
        .chunks()
        .iter()
        .map(|(chunk, point)| {
            let sheet = usize::from(chunk.start()) / SHEET_COLUMNS * cycles;
            let mut tables = [Vec::new(), Vec::new()];
            for row in &rows[sheet..sheet + cycles] {
                let stored = chunk.stored(row);
                let table: Vec<F128> = (0..chunk.indicators())
                    .map(|k| F128::from_raw(u128::from((stored >> k) & 1)))
                    .collect();
                let [value, flip] = mirror_pair(&table, point, DigitZero::Affine).unwrap();
                tables[0].push(value);
                tables[1].push(flip);
            }
            tables
        })
        .collect()
}

/// Product of three linear polynomials `lo + (lo + hi)·X`, as coefficients.
fn cubic(factors: [(F128, F128); 3]) -> [F128; 4] {
    let mut product = [F128::one(), F128::zero(), F128::zero(), F128::zero()];
    for (lo, hi) in factors {
        let slope = lo + hi;
        let mut next = [F128::zero(); 4];
        for (degree, &coefficient) in product.iter().enumerate().take(3) {
            next[degree] += coefficient * lo;
            next[degree + 1] += coefficient * slope;
        }
        product = next;
    }
    product
}

fn bind(table: &mut Vec<F128>, r: F128) {
    *table = table
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| pair[0] + r * (pair[0] + pair[1]))
        .collect();
}

/// Runs batch `reduce.cycles` with every member but `ChunkMirror` weighted
/// zero. The prover is honest about the summand of `rows`: its round
/// polynomials are `β_4` times the mirror's, and its columns are `rows`
/// evaluated at the endpoint. Returns whether the verifier accepts.
fn isolated_batch_accepts(witness: &BinaryJoltWitness, rows: &[BitsRow], mirror: bool) -> bool {
    let layout = witness.layout();
    let cycles = witness.cycle_count();
    let log_t = cycles.ilog2() as usize;
    let mut batch = ReduceCyclesBatchSumchecks::<F128>::for_geometry(log_t, layout).unwrap();
    batch.chunk_mirror = relation(layout, log_t, 11);
    let input_points = ReduceCyclesBatchInputPoints {
        bytecode_read_cycle: batch.bytecode_read_cycle.input_points(),
        ram_ra_product: batch.ram_ra_product.input_points(),
        bits_reduction: batch.bits_reduction.input_points(),
        chunk_mirror: batch.chunk_mirror.input_points(),
    };
    let inputs = ReduceCyclesBatchInputClaims {
        bytecode_read_cycle: Default::default(),
        ram_ra_product: Default::default(),
        bits_reduction: Default::default(),
        chunk_mirror: Default::default(),
    };
    let isolate = |mut challenges: ReduceCyclesBatchChallenges<F128>| {
        challenges.ram_ra_product =
            RamRaProductChallenges::from_transcript_values(std::iter::repeat_n(F128::zero(), 2))
                .unwrap();
        challenges.bits_reduction =
            BitsReductionChallenges::from_transcript_values(std::iter::repeat_n(F128::zero(), 6))
                .unwrap();
        if !mirror {
            challenges.chunk_mirror.mu.fill(F128::zero());
        }
        challenges
    };
    let transcript = || prover_transcript::<Keccak>(&protocol_tag(b"chunk-mirror-tamper"), b"");
    let mut prover = transcript();
    let challenges = isolate(batch.draw_challenges(&mut prover).unwrap());
    let mut recorder = ClearSumcheckRecorder::new();
    let (head, coefficients) = batch
        .begin_batch(&inputs, &challenges, &mut recorder, &mut prover)
        .unwrap();
    let beta = coefficients.chunk_mirror;
    let mut eq = points::equality_table(batch.chunk_mirror.r_3()).unwrap();
    let mut tables = mirror_tables(&batch.chunk_mirror, rows, cycles);
    let mut endpoint = Vec::with_capacity(log_t);
    for _ in 0..log_t {
        let mut message = vec![F128::zero(); head.max_degree + 1];
        for (pair, eq) in eq.as_chunks::<2>().0.iter().enumerate() {
            for ([value, flip], &weight) in tables.iter().zip(&challenges.chunk_mirror.mu) {
                let terms = cubic([
                    (eq[0], eq[1]),
                    (value[2 * pair], value[2 * pair + 1]),
                    (flip[2 * pair], flip[2 * pair + 1]),
                ]);
                for (coefficient, term) in message.iter_mut().zip(terms) {
                    *coefficient += beta * weight * term;
                }
            }
        }
        let r = recorder
            .absorb_round_with_encoding(
                &UnivariatePoly::new(message),
                head.max_degree,
                BINARY_ROUND_ENCODING,
                &mut prover,
            )
            .unwrap();
        bind(&mut eq, r);
        for [value, flip] in &mut tables {
            bind(value, r);
            bind(flip, r);
        }
        endpoint.push(r);
    }
    let equality = points::equality_table(&endpoint).unwrap();
    let columns: Vec<F128> = (0..layout.columns())
        .map(|column| {
            equality
                .iter()
                .enumerate()
                .map(|(cycle, &weight)| {
                    let row = &rows[column / SHEET_COLUMNS * cycles + cycle];
                    weight
                        * F128::from_raw(u128::from(
                            (row[(column % SHEET_COLUMNS) / 64] >> (column % 64)) & 1,
                        ))
                })
                .sum()
        })
        .collect();
    let outputs = ReduceCyclesBatchOutputClaims {
        bytecode_read_cycle: batch.bytecode_read_cycle.project(&columns).unwrap(),
        ram_ra_product: batch.ram_ra_product.project(&columns).unwrap(),
        chunk_mirror: batch.chunk_mirror.project(&columns).unwrap(),
        bits_reduction: BitsReductionOutputClaims { columns },
    };
    let recorded = recorder.finish(&[], &mut prover).unwrap();
    let mut verifier = transcript();
    let challenges = isolate(batch.draw_challenges(&mut verifier).unwrap());
    batch
        .verify_clear(
            &inputs,
            &input_points,
            &challenges,
            &outputs,
            &SumcheckProof::<F128, NoCommitment>::from(recorded.proof),
            &mut verifier,
            0,
        )
        .is_ok()
}

// keep: (e) a weight-two chunk on one cycle is rejected for bytecode, RAM and both
// `Pos` chunks, and only the mirror term rejects it: with `μ = 0` the same
// isolated batch accepts
#[test]
fn a_chunk_that_is_not_one_hot_on_one_cycle_is_rejected() {
    let (_, _, witness) = support::separating_fixture();
    let layout = witness.layout();
    let honest = tampered(&witness, None);
    assert!(isolated_batch_accepts(&witness, &honest, true));
    let [pos_0, pos_1] = layout.pos_ra();
    let bytecode = layout.bytecode_ra();
    let ram = layout.ram_ra();
    let cases = [
        ("first bytecode", bytecode[0]),
        ("last bytecode", bytecode[bytecode.len() - 1]),
        ("first RAM", ram[0]),
        ("last RAM", ram[ram.len() - 1]),
        ("low Pos", pos_0),
        ("high Pos", pos_1),
    ];
    for (name, chunk) in cases {
        assert!(chunk.indicators() >= 2, "{name} chunk stores one indicator");
        let cycle = witness.cycle_count() / 2 + 1;
        let rows = tampered(&witness, Some((cycle, chunk)));
        assert!(
            chunk
                .checked_digit(
                    &rows[usize::from(chunk.start()) / SHEET_COLUMNS * witness.cycle_count()
                        + cycle]
                )
                .is_err(),
            "{name}"
        );
        assert!(
            !isolated_batch_accepts(&witness, &rows, true),
            "{name} chunk accepted"
        );
        assert!(
            isolated_batch_accepts(&witness, &rows, false),
            "{name} control rejected"
        );
    }
}
