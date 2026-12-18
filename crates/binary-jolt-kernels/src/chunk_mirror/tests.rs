use super::*;
use binary_jolt_arith::ROW_WORDS;
use binary_jolt_transcript::sumcheck::BinaryDegreeSchedule;
use jolt_kernel_algorithms::TableError;
use jolt_sumcheck::{
    prove_batch, BatchMember, BatchPrelude, ClearSumcheckRecorder, DegreeSchedule,
    SequentialRounds, SumcheckRecorder,
};
use jolt_transcript::{protocol_tag, prover_transcript, Keccak};

const ONE: F128 = F128::from_raw(1);

/// A seeded splitmix stream.
struct Stream(u64);
impl Stream {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn digit(&mut self, bits: usize) -> u8 {
        (self.next() & ((1 << bits) - 1)) as u8
    }
}

fn random(rng: &mut Stream) -> F128 {
    F128::from_raw(u128::from(rng.next()) << 64 | u128::from(rng.next()))
}

/// `eq(x, k)` with `x` low-variable first.
fn eq_at(x: &[F128], k: usize) -> F128 {
    x.iter().enumerate().fold(ONE, |product, (h, &x_h)| {
        product * if k >> h & 1 == 1 { x_h } else { ONE + x_h }
    })
}

fn flip(point: &[F128]) -> Vec<F128> {
    point.iter().map(|&x| ONE + x).collect()
}

struct Case {
    widths: Vec<usize>,
    bytes: Vec<u8>,
    points: Vec<Vec<F128>>,
    mu: Vec<F128>,
    r_3: Vec<F128>,
    challenges: Vec<F128>,
}

impl Case {
    fn random(widths: Vec<usize>, log_t: usize, rng: &mut Stream) -> Self {
        let bytes = (0..1 << log_t)
            .flat_map(|_| widths.iter().map(|&w| rng.digit(w)).collect::<Vec<_>>())
            .collect();
        let points = widths
            .iter()
            .map(|&w| (0..w).map(|_| random(rng)).collect())
            .collect();
        let mu = (0..widths.len()).map(|_| random(rng)).collect();
        let r_3 = (0..log_t).map(|_| random(rng)).collect();
        let challenges = (0..log_t).map(|_| random(rng)).collect();
        Self {
            widths,
            bytes,
            points,
            mu,
            r_3,
            challenges,
        }
    }

    fn check(self) {
        let cycles = 1 << self.r_3.len();
        let chunks = self.widths.len();
        let a = (0..chunks)
            .map(|c| {
                (0..cycles)
                    .map(|j| eq_at(&self.points[c], usize::from(self.bytes[j * chunks + c])))
                    .collect()
            })
            .collect();
        let b = (0..chunks)
            .map(|c| {
                let complement = flip(&self.points[c]);
                (0..cycles)
                    .map(|j| eq_at(&complement, usize::from(self.bytes[j * chunks + c])))
                    .collect()
            })
            .collect();
        let digits = MirrorDigits::new(self.widths, cycles, self.bytes).unwrap();
        let core = ChunkMirrorCore::new(digits, &self.points, self.mu.clone(), &self.r_3)
            .unwrap()
            .with_memory_policy(RetainedMemoryPolicy::Retain);
        check_rounds(core, a, b, &self.mu, &self.r_3, &self.challenges);
    }
}

/// Checks the defining sum over the partially bound cycle cube, independently
/// of the core's representation and claim recovery, including unweighted terminals.
fn check_rounds(
    mut core: ChunkMirrorCore,
    mut a: Vec<Vec<F128>>,
    mut b: Vec<Vec<F128>>,
    mu: &[F128],
    r_3: &[F128],
    challenges: &[F128],
) {
    let log_t = r_3.len();
    let chunks = mu.len();
    let cycles = 1 << log_t;
    let mut e: Vec<F128> = (0..cycles).map(|j| eq_at(r_3, j)).collect();
    let mut claim: F128 = (0..cycles)
        .map(|j| e[j] * (0..chunks).map(|c| mu[c] * a[c][j] * b[c][j]).sum::<F128>())
        .sum();
    let mut bind = None;
    for (round, &r) in challenges.iter().enumerate() {
        let message = core.prove_round(bind, round, claim).unwrap();
        assert_eq!(message.coefficients().len(), 4);
        let at = |x: F128| -> F128 {
            (0..e.len() / 2)
                .map(|i| {
                    let lerp = |t: &[F128]| t[2 * i] + x * (t[2 * i] + t[2 * i + 1]);
                    lerp(&e)
                        * (0..chunks)
                            .map(|c| mu[c] * lerp(&a[c]) * lerp(&b[c]))
                            .sum::<F128>()
                })
                .sum()
        };
        for x in [
            F128::from_raw(0),
            ONE,
            F128::from_raw(2),
            F128::from_raw(3),
            r,
        ] {
            assert_eq!(message.evaluate(x), at(x), "log_t {log_t}, round {round}");
        }
        assert_eq!(
            message.evaluate(F128::from_raw(0)) + message.evaluate(ONE),
            claim
        );
        claim = message.evaluate(r);
        let fold = |t: &mut Vec<F128>| {
            *t = (0..t.len() / 2)
                .map(|i| t[2 * i] + r * (t[2 * i] + t[2 * i + 1]))
                .collect();
        };
        fold(&mut e);
        a.iter_mut().for_each(fold);
        b.iter_mut().for_each(fold);
        bind = Some(r);
        if round + 1 == log_t {
            core.finish_rounds(r).unwrap();
        }
    }
    let (eq, chunks_at, flips_at) = core.final_values().unwrap();
    assert_eq!(eq, e[0]);
    assert_eq!(chunks_at, a.iter().map(|t| t[0]).collect::<Vec<_>>());
    assert_eq!(flips_at, b.iter().map(|t| t[0]).collect::<Vec<_>>());
    assert_eq!(
        claim,
        eq * (0..chunks)
            .map(|c| mu[c] * chunks_at[c] * flips_at[c])
            .sum::<F128>()
    );
}

#[test]
fn messages_match_the_direct_reference_sum() {
    let mut rng = Stream(0x6d69_7272);
    for bits in 1..=MAX_MIRROR_BITS {
        for log_t in [1, 3, 6] {
            Case::random(vec![bits], log_t, &mut rng).check();
        }
    }
    // Width-one domains cross to dense on binds one through four, including
    // both a storage crossover and the maximum lazy branch width.
    for log_t in 1..=10 {
        Case::random(vec![1], log_t, &mut rng).check();
    }
    Case::random((1..=MAX_MIRROR_BITS).collect(), 10, &mut rng).check();
    Case::random(vec![4, 4, 1, 6, 8, 3, 3], 6, &mut rng).check();
}

#[test]
fn paired_materialization_matches_the_defining_sum() {
    let mut rng = Stream(0x7061_6972_6564);
    Case::random(vec![4; 8], 16, &mut rng).check();
}

#[test]
fn constant_suffix_matches_the_defining_sum_across_the_fold_boundary() {
    let mut rng = Stream(0x7461_696c);
    for prefix_cycles in [0, 37] {
        let mut case = Case::random(vec![2, 3, 1], 10, &mut rng);
        for row in case.bytes[prefix_cycles * 3..].as_chunks_mut::<3>().0 {
            *row = [1, 2, 1];
        }
        case.r_3[3] = F128::zero();
        case.check();
    }
    let mut paired = Case::random(vec![4; 8], 17, &mut rng);
    paired.bytes[((1 << 16) + 1) * 8..].fill(3);
    paired.check();
}

#[test]
fn zero_coefficients_preserve_unweighted_terminal_values() {
    let mut rng = Stream(0x7a65_726f_6d75);
    for all_zero in [false, true] {
        let mut case = Case::random((1..=MAX_MIRROR_BITS).collect(), 6, &mut rng);
        for (chunk, coefficient) in case.mu.iter_mut().enumerate() {
            if all_zero || chunk.is_multiple_of(2) {
                *coefficient = F128::from_raw(0);
            }
        }
        case.check();
    }
}

#[test]
fn zero_batch_coefficient_preserves_native_claim_and_unweighted_terminals() {
    let zero = F128::from_raw(0);
    let point = vec![F128::from_raw(2)];
    let complement = flip(&point);
    let r_3 = [zero, F128::from_raw(7)];
    let bytes = [0, 1, 1, 0];
    let input_claim = point[0] * (ONE + point[0]);
    assert_ne!(input_claim, zero);
    let mut core = ChunkMirrorCore::new(
        MirrorDigits::new(vec![1], bytes.len(), bytes.to_vec()).unwrap(),
        std::slice::from_ref(&point),
        vec![ONE],
        &r_3,
    )
    .unwrap();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim,
            coefficient: zero,
            windows: vec![(0, r_3.len())],
        }],
        DegreeSchedule::binary_uniform(r_3.len(), 3),
    )
    .unwrap();
    assert_eq!(prelude.claimed_sum, zero);
    let mut recorder = ClearSumcheckRecorder::<F128>::new();
    let mut transcript =
        prover_transcript::<Keccak>(&protocol_tag(b"mirror-zero-batch-coefficient"), b"");
    recorder.absorb_input_claims(&[input_claim], &mut transcript);
    let proved = prove_batch(
        &prelude,
        &mut [&mut core],
        &mut SequentialRounds,
        &mut recorder,
        &mut transcript,
    )
    .unwrap();
    let mut expected_a = zero;
    let mut expected_b = zero;
    let mut expected_eq = zero;
    for (cycle, &digit) in bytes.iter().enumerate() {
        let weight = eq_at(&proved.challenges, cycle);
        expected_a += weight * eq_at(&point, usize::from(digit));
        expected_b += weight * eq_at(&complement, usize::from(digit));
        expected_eq += weight * eq_at(&r_3, cycle);
    }
    assert_eq!(
        core.final_values().unwrap(),
        (expected_eq, vec![expected_a], vec![expected_b])
    );
    assert_eq!(
        proved.member_claims,
        vec![expected_eq * expected_a * expected_b]
    );
    assert_eq!(proved.final_claim, zero);
}

#[test]
fn zero_points_and_boolean_challenges_match_the_defining_sum() {
    let mut rng = Stream(0x626f_6f6c_6561_6e73);
    for coordinate in [F128::from_raw(0), ONE] {
        let mut case = Case::random((1..=MAX_MIRROR_BITS).collect(), 6, &mut rng);
        for point in &mut case.points {
            point[0] = coordinate;
        }
        for (round, challenge) in case.challenges.iter_mut().enumerate() {
            *challenge = F128::from_raw((round % 2) as u128);
        }
        case.check();
    }
}

#[test]
fn singular_equality_endpoints_match_the_defining_sum() {
    let mut rng = Stream(0x7369_6e67_756c_6172);
    for vanish_after_first_bind in [false, true] {
        let mut case = Case::random((1..=MAX_MIRROR_BITS).collect(), 6, &mut rng);
        case.r_3.fill(F128::from_raw(0));
        if vanish_after_first_bind {
            case.challenges[0] = ONE;
        } else {
            case.challenges.fill(F128::from_raw(0));
        }
        case.check();
    }
}

#[test]
fn singular_equality_rejects_inconsistent_claims() {
    for round in [0, 1] {
        let digits = MirrorDigits::new(vec![1], 4, vec![0, 1, 1, 0]).unwrap();
        let mut core = ChunkMirrorCore::new(
            digits,
            &[vec![F128::from_raw(0)]],
            vec![ONE],
            &[F128::from_raw(0), ONE],
        )
        .unwrap();
        let bind = if round == 1 {
            let message = core.prove_round(None, 0, F128::from_raw(0)).unwrap();
            assert_eq!(message.evaluate(ONE), F128::from_raw(0));
            Some(ONE)
        } else {
            None
        };
        assert!(matches!(
            core.prove_round(bind, round, ONE),
            Err(SumcheckError::RoundCheckFailed {
                round: failed_round,
                expected,
                actual,
            }) if failed_round == round && expected == ONE && actual == F128::from_raw(0)
        ));
        assert!(matches!(
            core.prove_round(bind, round, F128::from_raw(0)),
            Err(SumcheckError::WrongNumberOfRounds { .. })
        ));
    }
}

#[test]
fn dense_affine_indicators_match_their_actual_defining_sum() {
    let mut rng = Stream(0x6166_6669_6e65);
    let cycles = 16;
    let point: Vec<F128> = (0..3).map(|_| random(&mut rng)).collect();
    let complement = flip(&point);
    let mut a = Vec::with_capacity(cycles);
    let mut b = Vec::with_capacity(cycles);
    for cycle in 0..cycles {
        // The first two stored indicators are both set, so no digit describes
        // this affine row. The core receives its actual defining claim.
        let indicators = 3 | ((cycle & 7) << 2);
        let affine = |point: &[F128]| {
            let zero = eq_at(point, 0);
            (1..8).fold(zero, |value, digit| {
                if indicators >> (digit - 1) & 1 == 1 {
                    value + eq_at(point, digit) + zero
                } else {
                    value
                }
            })
        };
        a.push(affine(&point));
        b.push(affine(&complement));
    }
    let mut tables = vec![vec![F128::from_raw(0); 256]; 2];
    for cycle in 0..cycles {
        tables[0][cycle] = a[cycle];
        tables[1][cycle ^ 255] = b[cycle];
    }
    // Duplicate each row and bind once through the public lazy-column API;
    // its storage crossover constructs opaque dense columns without a test hook.
    let digits = MirrorDigits::new(
        vec![8],
        2 * cycles,
        (0..2 * cycles).map(|cycle| (cycle / 2) as u8).collect(),
    )
    .unwrap();
    let mut columns = LazyFoldedRa::try_new(tables, digits).unwrap();
    columns
        .bind_with_memory_policy(F128::from_raw(0), RetainedMemoryPolicy::Retain)
        .unwrap();
    let mu = vec![random(&mut rng)];
    let r_3: Vec<F128> = (0..4).map(|_| random(&mut rng)).collect();
    let challenges: Vec<F128> = (0..4).map(|_| random(&mut rng)).collect();
    let mut core = ChunkMirrorCore::new(
        MirrorDigits::new(vec![3], cycles, vec![0; cycles]).unwrap(),
        &[point],
        mu.clone(),
        &r_3,
    )
    .unwrap();
    core.columns = columns;
    // The injected affine table has no certified constant suffix.
    core.prefix_cycles = cycles;
    check_rounds(core, vec![a], vec![b], &mu, &r_3, &challenges);
}

#[test]
fn gather_hooks_match_weighted_digit_evaluations_at_every_branch_width() {
    let mut rng = Stream(0x6761_7468_6572);
    let widths: Vec<usize> = (1..=MAX_MIRROR_BITS).collect();
    let cycles = 64;
    let bytes = (0..cycles)
        .flat_map(|_| {
            widths
                .iter()
                .map(|&bits| rng.digit(bits))
                .collect::<Vec<_>>()
        })
        .collect();
    let digits = MirrorDigits::new(widths.clone(), cycles, bytes).unwrap();
    let base: Vec<Vec<F128>> = widths
        .iter()
        .flat_map(|&bits| {
            (0..2)
                .map(|_| (0..1 << bits).map(|_| random(&mut rng)).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        })
        .collect();
    for branches in [1, 2, 4, 8, 16, 32] {
        let weights: Vec<Vec<F128>> = (0..base.len())
            .map(|_| (0..branches).map(|_| random(&mut rng)).collect())
            .collect();
        let tables: Vec<Vec<F128>> = base
            .iter()
            .zip(&weights)
            .map(|(table, weights)| {
                weights
                    .iter()
                    .flat_map(|&weight| table.iter().map(move |&value| weight * value))
                    .collect()
            })
            .collect();
        for row in 0..cycles / (2 * branches) {
            let mut pairs = vec![(F128::from_raw(0), F128::from_raw(0)); base.len()];
            digits
                .gather_pairs(&tables, branches, row, &mut pairs)
                .unwrap();
            for side in 0..2 {
                let mut values = vec![vec![ONE; 3]; base.len()];
                let mut output: Vec<&mut [F128]> =
                    values.iter_mut().map(Vec::as_mut_slice).collect();
                digits
                    .gather_values(&tables, branches, 2 * row + side, &mut output, 1)
                    .unwrap();
                for column in 0..base.len() {
                    let expected: F128 = (0..branches)
                        .map(|branch| {
                            let cycle = (2 * row + side) * branches + branch;
                            let index = digits.index(column, cycle).unwrap();
                            weights[column][branch] * base[column][index]
                        })
                        .sum();
                    assert_eq!(values[column], vec![ONE, expected, ONE]);
                    assert_eq!(
                        if side == 0 {
                            pairs[column].0
                        } else {
                            pairs[column].1
                        },
                        expected,
                        "branches {branches}, row {row}, column {column}, side {side}"
                    );
                }
            }
        }
    }
}

#[test]
fn digits_outside_their_width_and_bad_shapes_are_rejected() {
    assert_eq!(
        MirrorDigits::new(vec![2, 3], 2, vec![3, 7, 4, 0]).unwrap_err(),
        ChunkMirrorError::Digit {
            chunk: 0,
            cycle: 1,
            digit: 4
        }
    );
    assert_eq!(
        MirrorDigits::new(vec![2], 3, vec![0; 3]).unwrap_err(),
        ChunkMirrorError::Cycles { cycles: 3 }
    );
    assert_eq!(
        MirrorDigits::new(vec![9], 2, vec![0; 2]).unwrap_err(),
        ChunkMirrorError::Width { chunk: 0, bits: 9 }
    );
    assert_eq!(
        MirrorDigits::new(Vec::new(), 2, Vec::new()).unwrap_err(),
        ChunkMirrorError::Chunks { chunks: 0 }
    );
    assert_eq!(
        MirrorDigits::new(vec![2], 2, vec![0]).unwrap_err(),
        ChunkMirrorError::Count {
            what: "digit bytes",
            expected: 2,
            actual: 1,
        }
    );
    let digits = MirrorDigits::new(vec![2], 4, vec![0; 4]).unwrap();
    assert!(matches!(
        ChunkMirrorCore::new(digits, &[vec![ONE; 2]], vec![ONE], &[ONE]),
        Err(ChunkMirrorError::CyclePoint {
            expected: 2,
            actual: 1
        })
    ));
}

#[test]
fn committed_rows_decode_in_sheet_order_and_reject_missing_sheets() {
    let chunks = [
        Chunk::new(63, 2).unwrap(),
        Chunk::new(SHEET_COLUMNS as u16, 1).unwrap(),
    ];
    let mut rows = [[0; ROW_WORDS]; 4];
    rows[0][1] = 2;
    rows[2][0] = 1;
    let digits = MirrorDigits::from_committed_rows(&chunks, 2, &rows).unwrap();
    assert_eq!(digits.widths(), &[2, 1]);
    assert_eq!(digits.bytes, [3, 1, 0, 0]);
    assert_eq!(
        MirrorDigits::from_committed_rows(&chunks, 2, &rows[..2]).unwrap_err(),
        ChunkMirrorError::MissingSheet { chunk: 1, sheet: 1 }
    );
}

#[test]
fn committed_rows_reject_multiple_indicators_across_words() {
    let chunk = Chunk::new(63, 2).unwrap();
    let mut rows = [[0; ROW_WORDS]; 2];
    rows[0][0] = 1 << 63;
    rows[0][1] = 1;
    assert_eq!(
        MirrorDigits::from_committed_rows(&[chunk], 2, &rows).unwrap_err(),
        ChunkMirrorError::MultipleIndicators { chunk: 0, cycle: 0 }
    );
}

#[test]
fn public_digit_constructors_reject_out_of_range_and_invalid_shapes() {
    assert_eq!(
        MirrorDigits::new(vec![1], 2, vec![2, 0]).unwrap_err(),
        ChunkMirrorError::Digit {
            chunk: 0,
            cycle: 0,
            digit: 2
        }
    );
    let chunk = Chunk::new(0, 1).unwrap();
    assert_eq!(
        MirrorDigits::from_committed_rows(&[chunk], 3, &[]).unwrap_err(),
        ChunkMirrorError::Cycles { cycles: 3 }
    );
    assert_eq!(
        MirrorDigits::from_committed_rows(&[], 2, &[]).unwrap_err(),
        ChunkMirrorError::Chunks { chunks: 0 }
    );
    let cycles = 1_usize << (usize::BITS - 1);
    assert_eq!(
        MirrorDigits::new(vec![1; 3], cycles, vec![]).unwrap_err(),
        ChunkMirrorError::CountOverflow { cycles, chunks: 3 }
    );
}

#[test]
fn gather_hooks_require_matching_column_prefixes() {
    let digits = MirrorDigits::new(vec![1, 2], 4, vec![0, 1, 1, 2, 0, 3, 1, 0]).unwrap();
    for width in [1, 2] {
        let tables: Vec<Vec<F128>> = (0..4)
            .map(|column| {
                let stride = digits.index_bound(column).unwrap();
                (0..stride * width)
                    .map(|i| F128::from_raw(((column + 1) * 16 + i) as u128))
                    .collect()
            })
            .collect();
        for table_count in 0..=4 {
            for output_count in 0..=4 {
                let result = if table_count == output_count {
                    Ok(())
                } else {
                    Err(LazyRaError::Table(TableError::RowShape))
                };
                let mut pairs = vec![(ONE, ONE); output_count];
                assert_eq!(
                    digits.gather_pairs(&tables[..table_count], width, 0, &mut pairs),
                    result
                );
                for side in 0..2 {
                    let mut values = vec![vec![ONE; 3]; output_count];
                    let mut output: Vec<&mut [F128]> =
                        values.iter_mut().map(Vec::as_mut_slice).collect();
                    assert_eq!(
                        digits.gather_values(&tables[..table_count], width, side, &mut output, 1),
                        result
                    );
                    for column in 0..output_count {
                        let expected = if result.is_ok() {
                            let stride = tables[column].len() / width;
                            (0..width)
                                .map(|branch| {
                                    let index =
                                        digits.index(column, side * width + branch).unwrap();
                                    tables[column][branch * stride + index]
                                })
                                .sum()
                        } else {
                            ONE
                        };
                        assert_eq!(values[column], [ONE, expected, ONE]);
                        assert_eq!(
                            if side == 0 {
                                pairs[column].0
                            } else {
                                pairs[column].1
                            },
                            expected
                        );
                    }
                }
            }
        }
    }
}

// keep: (c) grouped-width row-major materializer preserves optional absence, suffix, and nonpaired paths
#[test]
fn grouped_row_major_materializer_preserves_absence_mixed_widths_and_suffix() {
    use materialize::{bind_lazy_row_major, RowMajorSource};

    struct OptionalMixed {
        strides: Vec<usize>,
        cycles: usize,
        prefix: usize,
        entries: Vec<Vec<Option<usize>>>,
    }
    impl ChunkIndexSource for OptionalMixed {
        fn num_columns(&self) -> usize {
            self.strides.len()
        }
        fn cycles(&self) -> usize {
            self.cycles
        }
        fn constant_suffix_start(&self) -> usize {
            self.prefix
        }
        fn index(&self, col: usize, cycle: usize) -> Option<usize> {
            self.entries[col][cycle]
        }
        fn index_bound(&self, col: usize) -> Option<usize> {
            Some(self.strides[col])
        }
    }
    impl RowMajorSource for OptionalMixed {}

    let mut rng = Stream(0x6d61_7472);
    let strides = vec![4, 16, 32];
    let cycles = 1 << 10;
    let prefix = 700;
    let entries: Vec<Vec<Option<usize>>> = strides
        .iter()
        .map(|&stride| {
            let tail = Some(stride - 1);
            (0..cycles)
                .map(|c| {
                    if c >= prefix {
                        tail
                    } else {
                        let v = rng.next() as usize % (stride + 1);
                        (v < stride).then_some(v)
                    }
                })
                .collect()
        })
        .collect();
    let tables: Vec<Vec<F128>> = strides
        .iter()
        .map(|&s| (0..s).map(|_| random(&mut rng)).collect())
        .collect();
    let mut dense: Vec<Vec<F128>> = entries
        .iter()
        .zip(&tables)
        .map(|(col, table)| {
            col.iter()
                .map(|opt| opt.map_or(ZERO, |idx| table[idx]))
                .collect()
        })
        .collect();
    let source = OptionalMixed {
        strides,
        cycles,
        prefix,
        entries,
    };
    let mut family = LazyFoldedRa::try_new(tables, source).unwrap();
    for _ in 0..5 {
        let r = random(&mut rng);
        bind_lazy_row_major(&mut family, r, RetainedMemoryPolicy::Retain).unwrap();
        for col in &mut dense {
            *col = col
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[lo, hi]| lo + r * (lo + hi))
                .collect();
        }
    }
    assert!(matches!(family, LazyFoldedRa::Rows(_)));
    for (col, expected) in dense.iter().enumerate() {
        for (row, &want) in expected.iter().enumerate() {
            assert_eq!(family.value(col, row).unwrap(), want);
        }
    }
}
