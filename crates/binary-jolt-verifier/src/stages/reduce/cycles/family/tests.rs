use super::terminal::TerminalPlan;
use super::*;
use crate::points::{eq_index, equality_table};
use crate::stages::hosted::{HostedEndpoint, HostedMember};
use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_transcript::LaneKeccak;
use std::ops::Range;

/// A seeded linear congruential stream; the tests need no statistical quality.
struct StdRng(u64);
impl StdRng {
    fn seed_from_u64(seed: u64) -> Self {
        Self(seed)
    }
    fn word(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn gen_range(&mut self, range: Range<usize>) -> usize {
        range.start + (self.word() as usize) % (range.end - range.start)
    }
    fn gen_bool(&mut self) -> bool {
        self.word() & 1 == 1
    }
    fn gen_ratio(&mut self, numerator: u64, denominator: u64) -> bool {
        self.word() % denominator < numerator
    }
}

fn random(rng: &mut StdRng) -> F128 {
    F128::from_raw(u128::from(rng.word()) << 64 | u128::from(rng.word()))
}

pub(crate) fn check_producer_terminal(
    claims: Vec<TensorClaim>,
    cells: Vec<Vec<(usize, u64, F128)>>,
    (log_t, log_sheets, log_trace_sheets): (usize, usize, usize),
    seed: u64,
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut transcript = jolt_transcript::prover_transcript::<LaneKeccak>(&[6; 32], &seed);
    assert_eq!(cells.len(), claims.len());
    let member = FamilyMember::draw(claims, log_t, log_sheets, log_trace_sheets, &mut transcript)
        .unwrap();
    let cycle: Vec<_> = (0..log_t).map(|_| random(&mut rng)).collect();
    let eq = equality_table(&cycle).unwrap();
    let mut expected = vec![F128::zero(); member.committed_columns()];
    for (cells, &gamma) in cells.into_iter().zip(member.gammas()) {
        for (column, row, weight) in cells {
            let row = row as usize;
            let z = (row >> log_t) * SHEET_COLUMNS + column;
            expected[z] += gamma * weight * eq[row & ((1 << log_t) - 1)];
        }
    }
    assert_eq!(member.column_weights(&cycle).unwrap(), expected);
    if member.grows() {
        let columns: Vec<_> = (0..SHEET_COLUMNS).map(|_| random(&mut rng)).collect();
        let sheets: Vec<_> = (0..1 << log_sheets).map(|_| random(&mut rng)).collect();
        let value: F128 = expected
            .as_chunks::<SHEET_COLUMNS>()
            .0
            .iter()
            .zip(&sheets)
            .map(|(weights, &sheet)| {
                sheet * weights.iter().zip(&columns).map(|(&w, &c)| w * c).sum::<F128>()
            })
            .sum();
        assert_eq!(
            member.evaluate_column_weights(&cycle, &columns, &sheets).unwrap(),
            value,
        );
    } else {
        let columns: Vec<_> = expected.iter().map(|_| random(&mut rng)).collect();
        let value: F128 = expected.iter().zip(&columns).map(|(&w, &c)| w * c).sum();
        assert_eq!(member.trace_terminal(&cycle, &columns).unwrap(), value);
    }
}

/// Windows of every kind covering `s` variables: `Eq` at a field point, `Eq` at a Boolean
/// point and `Table`, the last one crossing the column/row boundary when it can.
fn windows(s: usize, rng: &mut StdRng) -> Vec<Window> {
    let mut windows = Vec::new();
    let mut left = s;
    let mut kind = 0;
    while left > 0 {
        let v = (1 + rng.gen_range(0..4)).min(left);
        windows.push(match kind % 5 {
            0 => Window::Eq((0..v).map(|_| random(rng)).collect()),
            1 => Window::Eq((0..v).map(|_| boolean(rng.gen_bool())).collect()),
            2 => Window::Table((0..1 << v).map(|_| random(rng)).collect()),
            3 => Window::AffineEq {
                point: (0..v).map(|_| random(rng)).collect(),
                constant: random(rng),
            },
            _ => Window::SharedEq(Arc::new((0..v).map(|_| random(rng)).collect())),
        });
        left -= v;
        kind += 1;
    }
    windows
}

fn claim(rect: Rect, rng: &mut StdRng) -> TensorRead {
    let s = (rect.log_columns + rect.log_rows) as usize;
    let omitted = (0..1usize << rect.log_columns)
        .filter(|_| rng.gen_ratio(1, 4))
        .collect();
    TensorRead {
        rect,
        windows: windows(s, rng),
        omitted,
    }
}

/// Rectangles of every shape at `log T = 3` in a table of four committed sheets,
/// with `s ∈ {1, 2, 7, 8, 13}` among them.
fn rects() -> Vec<Rect> {
    let rect = |column, row, log_columns, log_rows| Rect {
        column,
        row,
        log_columns,
        log_rows,
    };
    vec![
        rect(231, 0, 0, 1),
        rect(232, 4, 1, 1),
        rect(240, 0, 4, 3),
        rect(0, 8, 7, 0),
        rect(128, 8, 5, 3),
        rect(0, 16, 8, 4),
        rect(64, 8, 6, 2),
        rect(0, 0, 8, 5),
    ]
}

// keep: (c) lifted reads match dense interpolation across row and column bits
#[test]
fn lifted_weights_match_dense_evaluation_of_their_cells() {
    let mut rng = StdRng::seed_from_u64(5);
    let log_t = 3;
    let mut claims: Vec<TensorRead> = rects()
        .into_iter()
        .map(|rect| claim(rect, &mut rng))
        .collect();
    // A table window on local bits 4..6 crosses the column/row boundary at bit 5.
    claims.push(TensorRead {
        rect: rects()[4],
        windows: vec![
            Window::Eq((0..4).map(|_| random(&mut rng)).collect()),
            Window::Table((0..4).map(|_| random(&mut rng)).collect()),
            Window::Eq(vec![F128::one(), random(&mut rng)]),
        ],
        omitted: vec![3],
    });
    for claim in claims {
        let rect = claim.rect;
        claim.check(log_t + 2).unwrap();
        let cycle: Vec<F128> = (0..log_t).map(|_| random(&mut rng)).collect();
        for sheet in 0..4u64 {
            for column in 0..SHEET_COLUMNS {
                let dense: F128 = (0..1u64 << log_t)
                    .map(|x| {
                        claim.lifted_at_cell(column, (sheet << log_t) + x)
                            * eq_index(&cycle, x as usize).unwrap()
                    })
                    .sum();
                assert_eq!(claim.lifted(&cycle, column, sheet), dense, "{rect:?}");
            }
        }
    }
}

/// `Σ_z Ω(cycle, z) eq(column, z)` on one sheet, through the `open.columns` evaluation.
fn omega_at(member: &FamilyMember, cycle: &[F128], column: &[F128]) -> F128 {
    member
        .evaluate_column_weights(cycle, &equality_table(column).unwrap(), &[F128::one()])
        .unwrap()
}

// keep: (c) masked column weights match the Boolean-cube extension
#[test]
fn masked_column_weights_match_the_boolean_cube() {
    let mut rng = StdRng::seed_from_u64(51);
    let cycle: Vec<_> = (0..3).map(|_| random(&mut rng)).collect();
    let column: Vec<_> = (0..8).map(|_| random(&mut rng)).collect();
    let gamma = random(&mut rng);
    let rect = rects()[2];
    for omitted in [vec![], vec![0, 5, 10], (0..16).collect()] {
        let read = TensorRead {
            rect,
            windows: vec![
                Window::Table((0..32).map(|_| random(&mut rng)).collect()),
                Window::AffineEq {
                    point: vec![random(&mut rng), random(&mut rng)],
                    constant: random(&mut rng),
                },
            ],
            omitted,
        };
        read.check(3).unwrap();
        let expected: F128 = (0..SHEET_COLUMNS)
            .map(|z| {
                let column_selector = eq_index(&column, z).unwrap();
                let weight: F128 = (0..8)
                    .map(|t| read.lifted_at_cell(z, t) * eq_index(&cycle, t as usize).unwrap())
                    .sum();
                column_selector * weight
            })
            .sum();
        let claims = vec![TensorClaim {
            reads: vec![read],
            value: F128::zero(),
        }];
        let member = FamilyMember {
            terminal: TerminalPlan::new(&claims, 3, 0).unwrap(),
            claims,
            gammas: vec![gamma],
            deferred_keccak: Vec::new(),
            deferred_gammas: Vec::new(),
            log_t: 3,
            log_committed_sheets: 0,
            log_trace_sheets: 0,
        };
        assert_eq!(omega_at(&member, &cycle, &column), gamma * expected);
    }
}

// keep: (c) grouped indicators match committed cells at both terminals
#[test]
fn grouped_indicators_match_their_committed_cells_at_both_terminals() {
    let mut rng = StdRng::seed_from_u64(52);
    let cycle: Vec<_> = (0..4).map(|_| random(&mut rng)).collect();
    let column: Vec<_> = (0..8).map(|_| random(&mut rng)).collect();
    let trace: Vec<_> = (0..SHEET_COLUMNS).map(|_| random(&mut rng)).collect();
    let record_point = Arc::new(vec![random(&mut rng), random(&mut rng)]);
    let other_point = Arc::new(vec![random(&mut rng), random(&mut rng)]);
    let rect = Rect {
        column: 12,
        row: 8,
        log_columns: 1,
        log_rows: 3,
    };
    let indicators = [
        (0, &record_point),
        (1, &record_point),
        (3, &record_point),
        (0, &record_point),
        (2, &other_point),
    ];
    let gammas: Vec<_> = indicators.iter().map(|_| random(&mut rng)).collect();
    let claims: Vec<_> = indicators
        .iter()
        .map(|&(vertex, point)| TensorClaim {
            reads: vec![TensorRead {
                rect,
                windows: vec![
                    Window::Eq((0..2).map(|bit| boolean(vertex >> bit & 1 == 1)).collect()),
                    Window::SharedEq(Arc::clone(point)),
                ],
                omitted: Vec::new(),
            }],
            value: F128::zero(),
        })
        .collect();
    let member = FamilyMember {
        terminal: TerminalPlan::new(&claims, 4, 0).unwrap(),
        claims,
        gammas: gammas.clone(),
        deferred_keccak: Vec::new(),
        deferred_gammas: Vec::new(),
        log_t: 4,
        log_committed_sheets: 0,
        log_trace_sheets: 0,
    };
    let mut trace_terminal = F128::zero();
    let mut omega = F128::zero();
    for ((indicator, point), gamma) in indicators.into_iter().zip(gammas) {
        for record in 0..4 {
            let (z, x) = rect.cell(((record << 2) | indicator) as u64);
            let weight =
                gamma * eq_index(point, record).unwrap() * eq_index(&cycle, x as usize).unwrap();
            trace_terminal += trace[z] * weight;
            omega += eq_index(&column, z).unwrap() * weight;
        }
    }
    assert_eq!(
        member.trace_terminal(&cycle, &trace).unwrap(),
        trace_terminal
    );
    assert_eq!(omega_at(&member, &cycle, &column), omega);
}

// keep: (c) split pointer blocks contract each rectangle once and keep both terminals
#[test]
fn split_blocks_merge_to_one_read_per_rectangle() {
    let mut rng = StdRng::seed_from_u64(61);
    let cycle: Vec<_> = (0..4).map(|_| random(&mut rng)).collect();
    let column: Vec<_> = (0..8).map(|_| random(&mut rng)).collect();
    let trace: Vec<_> = (0..SHEET_COLUMNS).map(|_| random(&mut rng)).collect();
    let point = Arc::new(vec![random(&mut rng), random(&mut rng)]);
    let other = Arc::new(vec![random(&mut rng), random(&mut rng)]);
    // Spans of 8 and 2 cells for four records: aligned blocks of 1, 2 and 4 cells.
    let wide = Rect {
        column: 32,
        row: 0,
        log_columns: 3,
        log_rows: 2,
    };
    let narrow = Rect {
        column: 40,
        row: 4,
        log_columns: 1,
        log_rows: 2,
    };
    let block =
        |rect, start: usize, log: u32, span: u32, point: &Arc<Vec<F128>>, rng: &mut StdRng| {
            TensorRead {
                rect,
                windows: vec![
                    Window::Table((0..1 << log).map(|_| random(rng)).collect()),
                    Window::Eq(
                        (log..span)
                            .map(|bit| boolean(start >> bit & 1 == 1))
                            .collect(),
                    ),
                    Window::SharedEq(Arc::clone(point)),
                ],
                omitted: Vec::new(),
            }
        };
    let mut claims: Vec<_> = (0..3)
        .map(|_| TensorClaim {
            reads: vec![
                block(wide, 1, 0, 3, &point, &mut rng),
                block(wide, 2, 1, 3, &point, &mut rng),
                block(wide, 4, 2, 3, &point, &mut rng),
                block(narrow, 0, 1, 1, &point, &mut rng),
            ],
            value: F128::zero(),
        })
        .collect();
    claims.push(TensorClaim {
        reads: vec![block(wide, 0, 3, 3, &other, &mut rng)],
        value: F128::zero(),
    });
    let gammas: Vec<_> = claims.iter().map(|_| random(&mut rng)).collect();
    let terminal = TerminalPlan::new(&claims, 4, 0).unwrap();
    assert_eq!(terminal.group_count(), 3);
    let member = FamilyMember {
        terminal,
        claims,
        gammas,
        deferred_keccak: Vec::new(),
        deferred_gammas: Vec::new(),
        log_t: 4,
        log_committed_sheets: 0,
        log_trace_sheets: 0,
    };
    let (mut trace_terminal, mut omega) = (F128::zero(), F128::zero());
    for (z, &value) in trace.iter().enumerate() {
        for x in 0..16 {
            let weight = member.weight_at_cell(z, x as u64) * eq_index(&cycle, x).unwrap();
            trace_terminal += value * weight;
            omega += eq_index(&column, z).unwrap() * weight;
        }
    }
    assert_eq!(
        member.trace_terminal(&cycle, &trace).unwrap(),
        trace_terminal
    );
    assert_eq!(omega_at(&member, &cycle, &column), omega);
}

// keep: (e) closure rejects invalid residuals and point widths
#[test]
fn the_closure_follows_the_branch_and_its_residual() {
    let mut rng = StdRng::seed_from_u64(11);
    let claims = vec![TensorClaim {
        reads: vec![claim(rects()[2], &mut rng)],
        value: F128::zero(),
    }];
    let mut transcript = jolt_transcript::prover_transcript::<LaneKeccak>(&[7; 32], &0u64);
    let trace = FamilyMember::draw(claims.clone(), 3, 2, 2, &mut transcript).unwrap();
    let growth = FamilyMember::draw(claims, 3, 2, 0, &mut transcript).unwrap();
    let point: Vec<F128> = (0..3).map(|_| random(&mut rng)).collect();
    let (coefficient, scale, residual) = (random(&mut rng), random(&mut rng), random(&mut rng));
    let endpoint = |residual| HostedEndpoint {
        point: point.clone(),
        coefficient,
        scale,
        residual,
    };
    assert!(!trace.hosted(&[]).defers() && growth.hosted(&[]).defers());
    assert_eq!(trace.closure(&endpoint(None)).unwrap(), Closure::Checked);
    assert_eq!(
        growth.closure(&endpoint(Some(residual))).unwrap(),
        Closure::Columns {
            point: point.clone(),
            weight: coefficient * scale,
            residual,
        }
    );
    // A residual on the wrong branch, or none where one is due, is refused.
    assert!(trace.closure(&endpoint(Some(residual))).is_err());
    assert!(growth.closure(&endpoint(None)).is_err());
    let mut short = endpoint(Some(residual));
    short.point.truncate(2);
    assert!(growth.closure(&short).is_err());
}

// keep: (e) tensor claims reject invalid placement and dimensions
#[test]
fn claims_outside_the_table_or_with_uncovered_variables_are_refused() {
    let mut rng = StdRng::seed_from_u64(9);
    let good = claim(rects()[2], &mut rng);
    good.check(3).unwrap();
    let mut short = good.clone();
    short.windows.truncate(short.windows.len() - 1);
    assert!(short.check(3).is_err());
    let mut tall = good.clone();
    tall.rect.row = 8;
    assert!(tall.check(3).is_err());
    let mut unaligned = good.clone();
    unaligned.rect.column = 236;
    assert!(unaligned.check(3).is_err());
    let mut masked = good.clone();
    masked.omitted.push(16);
    assert!(masked.check(3).is_err());
    let mut table = good;
    table.windows = vec![
        Window::Table(vec![F128::one(); 3]),
        Window::Eq(vec![F128::one(); 5]),
    ];
    assert!(table.check(3).is_err());
}

// keep: (c) factored columns match dense contraction at trace and growth terminals
#[test]
fn contracted_columns_match_lifted_reads_on_random_placements_and_growth() {
    let mut rng = StdRng::seed_from_u64(29);
    for log_trace_sheets in [0, 2] {
        for sample in 0..12 {
            let claims = rects()
                .into_iter()
                .map(|rect| {
                    let mut read = claim(rect, &mut rng);
                    match sample {
                        0 => read.omitted.clear(),
                        1 => {
                            if let Some(&first) = read.omitted.first() {
                                read.omitted.push(first);
                            }
                        }
                        _ => {}
                    }
                    TensorClaim {
                        reads: vec![read],
                        value: random(&mut rng),
                    }
                })
                .collect::<Vec<_>>();
            let gammas = claims.iter().map(|_| random(&mut rng)).collect();
            let member = FamilyMember {
                terminal: TerminalPlan::new(&claims, 3, 2).unwrap(),
                claims,
                gammas,
                deferred_keccak: Vec::new(),
                deferred_gammas: Vec::new(),
                log_t: 3,
                log_committed_sheets: 2,
                log_trace_sheets,
            };
            let point: Vec<_> = (0..3)
                .map(|_| match sample {
                    0 => F128::zero(),
                    1 => F128::one(),
                    _ => random(&mut rng),
                })
                .collect();
            let expected: Vec<_> = (0..member.committed_columns())
                .map(|z| {
                    member
                        .claims
                        .iter()
                        .zip(&member.gammas)
                        .map(|(claim, &gamma)| {
                            gamma
                                * claim.lifted(
                                    &point,
                                    z % SHEET_COLUMNS,
                                    (z / SHEET_COLUMNS) as u64,
                                )
                        })
                        .sum::<F128>()
                })
                .collect();
            assert_eq!(member.column_weights(&point).unwrap(), expected);
            if member.grows() {
                let columns: Vec<_> = (0..SHEET_COLUMNS).map(|_| random(&mut rng)).collect();
                let sheets: Vec<_> = (0..4).map(|_| random(&mut rng)).collect();
                let endpoint = expected
                    .iter()
                    .enumerate()
                    .map(|(z, &weight)| {
                        weight * columns[z % SHEET_COLUMNS] * sheets[z / SHEET_COLUMNS]
                    })
                    .sum::<F128>();
                assert_eq!(
                    member
                        .evaluate_column_weights(&point, &columns, &sheets)
                        .unwrap(),
                    endpoint
                );
            } else {
                let columns: Vec<_> = expected.iter().map(|_| random(&mut rng)).collect();
                let terminal: F128 = expected.iter().zip(&columns).map(|(&w, &v)| w * v).sum();
                assert_eq!(member.trace_terminal(&point, &columns).unwrap(), terminal);
            }
        }
    }
}

// keep: (c) affine windows contract correctly across column and row splits
#[test]
fn affine_first_window_all_column_row_splits() {
    let mut rng = StdRng::seed_from_u64(0xaff1);
    for rect in rects() {
        let variables = (rect.log_columns + rect.log_rows) as usize;
        for width in 0..=variables.min(12) {
            let digit: Vec<_> = (0..width).map(|_| random(&mut rng)).collect();
            let tail: Vec<_> = (width..variables).map(|_| random(&mut rng)).collect();
            for gamma in [F128::zero(), F128::one(), random(&mut rng)] {
                for constant in [F128::zero(), F128::one(), random(&mut rng)] {
                    let read = TensorRead {
                        rect,
                        windows: vec![
                            Window::AffineEq {
                                point: digit.clone(),
                                constant,
                            },
                            Window::SharedEq(Arc::new(tail.clone())),
                        ],
                        omitted: (0..1usize << rect.log_columns)
                            .filter(|index| index % 7 == 0)
                            .collect(),
                    };
                    read.check(5).unwrap();
                    let claims = vec![TensorClaim {
                        reads: vec![read],
                        value: F128::zero(),
                    }];
                    let member = FamilyMember {
                        terminal: TerminalPlan::new(&claims, 3, 2).unwrap(),
                        claims,
                        gammas: vec![gamma],
                        deferred_keccak: Vec::new(),
                        deferred_gammas: Vec::new(),
                        log_t: 3,
                        log_committed_sheets: 2,
                        log_trace_sheets: 0,
                    };
                    let cycle: Vec<_> = (0..3).map(|_| random(&mut rng)).collect();
                    let expected: Vec<_> = (0..member.committed_columns())
                        .map(|z| {
                            gamma
                                * member.claims[0].lifted(
                                    &cycle,
                                    z % SHEET_COLUMNS,
                                    (z / SHEET_COLUMNS) as u64,
                                )
                        })
                        .collect();
                    assert_eq!(
                        member.column_weights(&cycle).unwrap(),
                        expected,
                        "rect={rect:?} width={width}"
                    );
                }
            }
        }
    }
}

// keep: (c) reused equality points contract correctly across different geometries
#[test]
fn shared_equality_cache_hits_and_geometry_separation() {
    let mut rng = StdRng::seed_from_u64(0xcace);
    let shared = Arc::new((0..3).map(|_| random(&mut rng)).collect::<Vec<_>>());
    let mut claims = Vec::new();
    for rect in rects() {
        let variables = (rect.log_columns + rect.log_rows) as usize;
        if variables < shared.len() {
            continue;
        }
        for prefix in 0..=variables - shared.len() {
            let read = TensorRead {
                rect,
                windows: vec![
                    Window::Eq((0..prefix).map(|_| random(&mut rng)).collect()),
                    Window::SharedEq(Arc::clone(&shared)),
                    Window::Eq(
                        (prefix + shared.len()..variables)
                            .map(|_| random(&mut rng))
                            .collect(),
                    ),
                ],
                omitted: vec![],
            };
            read.check(5).unwrap();
            // Adjacent reads exercise an actual cache hit, and later reads
            // reuse the Arc with different column splits and row offsets.
            claims.push(TensorClaim {
                reads: vec![read.clone()],
                value: F128::zero(),
            });
            claims.push(TensorClaim {
                reads: vec![read],
                value: F128::zero(),
            });
        }
    }
    let gammas = claims.iter().map(|_| random(&mut rng)).collect();
    let member = FamilyMember {
        terminal: TerminalPlan::new(&claims, 3, 2).unwrap(),
        claims,
        gammas,
        deferred_keccak: Vec::new(),
        deferred_gammas: Vec::new(),
        log_t: 3,
        log_committed_sheets: 2,
        log_trace_sheets: 0,
    };
    for mode in 0..3 {
        let cycle: Vec<_> = (0..3)
            .map(|_| match mode {
                0 => F128::zero(),
                1 => F128::one(),
                _ => random(&mut rng),
            })
            .collect();
        let expected: Vec<_> = (0..member.committed_columns())
            .map(|z| {
                member
                    .claims
                    .iter()
                    .zip(&member.gammas)
                    .map(|(claim, &gamma)| {
                        gamma * claim.lifted(&cycle, z % SHEET_COLUMNS, (z / SHEET_COLUMNS) as u64)
                    })
                    .sum::<F128>()
            })
            .collect();
        assert_eq!(member.column_weights(&cycle).unwrap(), expected);
    }
}

// keep: (c) column block counts agree with division across the supported width and length edges
#[test]
fn column_factor_block_count_matches_division() {
    for column_bits in 0..=LOG_SHEET_COLUMNS {
        let width = 1 << column_bits;
        for len in [
            0,
            1,
            width - 1,
            width,
            width + 1,
            2 * width - 1,
            2 * width,
            usize::MAX,
        ] {
            assert_eq!(terminal::column_block_count(len, column_bits), len / width);
        }
    }
}

// keep: (c) planned terminal matches dense interpolation over randomized trace and sheet exponents
#[test]
fn terminal_plan_matches_randomized_header_dimensions() {
    let mut rng = StdRng::seed_from_u64(0x5244_3601);
    for _ in 0..24 {
        let log_t = rng.gen_range(1..6);
        let log_sheets = rng.gen_range(0..3);
        let height = rng.gen_range(1..log_t + log_sheets + 1);
        let columns = rng.gen_range(0..5);
        let rect = Rect {
            column: rng.gen_range(0..SHEET_COLUMNS >> columns) << columns,
            row: (rng.gen_range(0..1 << (log_t + log_sheets - height)) << height) as u64,
            log_columns: columns as u32,
            log_rows: height as u32,
        };
        let log_prefix = rng.gen_range(0..columns + height);
        let record = (log_prefix..columns + height)
            .map(|_| random(&mut rng))
            .collect();
        let records = RecordWindows::new(vec![record], vec![(rect, 0)]);
        let record = records.window(0).unwrap();
        let claims = (0..6)
            .map(|_| {
                let table_log = rng.gen_range(0..log_prefix + 1);
                TensorClaim {
                    reads: vec![TensorRead {
                        rect,
                        windows: vec![
                            Window::Table((0..1 << table_log).map(|_| random(&mut rng)).collect()),
                            Window::Eq(
                                (table_log..log_prefix)
                                    .map(|_| boolean(rng.gen_bool()))
                                    .collect(),
                            ),
                            record.clone(),
                        ],
                        omitted: Vec::new(),
                    }],
                    value: random(&mut rng),
                }
            })
            .collect();
        let mut transcript = jolt_transcript::prover_transcript::<LaneKeccak>(&[6; 32], &0u64);
        let member =
            FamilyMember::draw(claims, log_t, log_sheets, log_sheets, &mut transcript).unwrap();
        let cycle: Vec<_> = (0..log_t).map(|_| random(&mut rng)).collect();
        let opened: Vec<_> = (0..member.trace_columns())
            .map(|_| random(&mut rng))
            .collect();
        let expected = opened
            .iter()
            .enumerate()
            .map(|(z, &value)| {
                let (sheet, column) = (z / SHEET_COLUMNS, z % SHEET_COLUMNS);
                let weight: F128 = member
                    .claims()
                    .iter()
                    .zip(member.gammas())
                    .map(|(claim, &gamma)| gamma * claim.lifted(&cycle, column, sheet as u64))
                    .sum();
                weight * value
            })
            .sum();
        assert_eq!(member.trace_terminal(&cycle, &opened).unwrap(), expected);
    }
}

// keep: (b) rank prefixes sharing storage must use distinct terminal equalities
#[test]
fn shared_record_prefixes_match_dense_terminal_weights() {
    let rects = [(0, 3), (8, 2), (12, 0)].map(|(row, log_rows)| Rect {
        row,
        column: 0,
        log_rows,
        log_columns: 0,
    });
    let points = [
        (2..6).map(F128::from_raw).collect::<Vec<_>>(),
        vec![F128::zero(), F128::zero(), F128::zero(), F128::one()],
    ];
    for (case, point) in points.into_iter().enumerate() {
        let cells: Vec<_> = (0..13)
            .map(|i| (0, i as u64, eq_index(&point, i).unwrap()))
            .collect();
        let pieces = RecordPieces::new(13, point, &rects).unwrap();
        let mut unfused_reads = Vec::new();
        pieces
            .append(&mut unfused_reads, 0, vec![Window::Table(vec![F128::one()])], 0)
            .unwrap();
        let mut fused_reads = Vec::new();
        pieces
            .append_fused(&mut fused_reads, 0, vec![Window::Table(vec![F128::one()])], 0)
            .unwrap();
        let unfused = TensorClaim {
            reads: unfused_reads,
            value: F128::zero(),
        };
        let fused = TensorClaim {
            reads: fused_reads,
            value: F128::zero(),
        };
        for row in 0..16u64 {
            let expected = if row < 13 { cells[row as usize].2 } else { F128::zero() };
            assert_eq!(unfused.lifted_at_cell(0, row), expected);
            assert_eq!(fused.lifted_at_cell(0, row), expected);
        }
        let mut rng = StdRng::seed_from_u64(130 + case as u64);
        for dims in [(4, 0, 0), (2, 2, 0)] {
            let (log_t, log_sheets, _) = dims;
            let cycle: Vec<_> = (0..log_t).map(|_| random(&mut rng)).collect();
            for sheet in 0..(1u64 << log_sheets) {
                let dense: F128 = (0..1u64 << log_t)
                    .map(|x| {
                        fused.lifted_at_cell(0, (sheet << log_t) + x)
                            * eq_index(&cycle, x as usize).unwrap()
                    })
                    .sum();
                assert_eq!(unfused.lifted(&cycle, 0, sheet), dense);
                assert_eq!(fused.lifted(&cycle, 0, sheet), dense);
            }
            for claim in [&unfused, &fused] {
                let mut transcript =
                    jolt_transcript::prover_transcript::<LaneKeccak>(&[6; 32], &(13 + case as u64));
                let member =
                    FamilyMember::draw(vec![claim.clone()], dims.0, dims.1, dims.2, &mut transcript)
                        .unwrap();
                let gamma = member.gammas()[0];
                for row in 0..16u64 {
                    let expected = if row < 13 {
                        gamma * cells[row as usize].2
                    } else {
                        F128::zero()
                    };
                    assert_eq!(member.weight_at_cell(0, row), expected);
                }
                check_producer_terminal(vec![claim.clone()], vec![cells.clone()], dims, 13);
            }
        }
    }
}

// keep: (c) ordinary fused reads with affine prefixes agree across cell, lifted, Trace and Growth paths
#[test]
fn ordinary_fused_reads_match_dense_oracle() {
    let rects = [(0, 3), (8, 2), (12, 0)].map(|(row, log_rows)| Rect {
        row,
        column: 0,
        log_rows,
        log_columns: 1,
    });
    let point = vec![F128::zero(), F128::zero(), F128::zero(), F128::one()];
    let affine_point = vec![F128::from_raw(7)];
    let affine_constant = F128::from_raw(11);
    let prefix_window = Window::AffineEq {
        point: affine_point.clone(),
        constant: affine_constant,
    };
    let pieces = RecordPieces::new(13, point.clone(), &rects).unwrap();
    let mut fused_reads = Vec::new();
    pieces
        .append_fused(
            &mut fused_reads,
            0,
            vec![Window::Table(vec![F128::from_raw(3)]), prefix_window],
            0,
        )
        .unwrap();
    fused_reads[0].omitted.push(1);
    let claim = TensorClaim {
        reads: fused_reads,
        value: F128::zero(),
    };
    let cells: Vec<_> = (0..13)
        .map(|i| {
            let prefix = F128::from_raw(3) * (F128::one() + affine_point[0] + affine_constant);
            (0, i as u64, prefix * eq_index(&point, i).unwrap())
        })
        .collect();
    for row in 0..16u64 {
        let expected = if row < 13 { cells[row as usize].2 } else { F128::zero() };
        assert_eq!(claim.lifted_at_cell(0, row), expected);
        assert_eq!(claim.lifted_at_cell(1, row), F128::zero());
    }
    for dims in [(4, 0, 0), (2, 2, 0)] {
        check_producer_terminal(vec![claim.clone()], vec![cells.clone()], dims, 29);
    }
}

// keep: (b) vertex equality interning distinguishes offsets at and above 2^20
#[test]
fn vertex_interning_distinguishes_offsets_above_twenty_bits() {
    let rect = Rect {
        column: 0,
        row: 0,
        log_columns: 1,
        log_rows: 20,
    };
    let make_claim = |offset: usize| TensorClaim {
        reads: vec![TensorRead {
            rect,
            windows: vec![
                Window::vertex(offset, 21).unwrap(),
                Window::Table(vec![F128::one()]),
            ],
            omitted: Vec::new(),
        }],
        value: F128::zero(),
    };
    let mut transcript = jolt_transcript::prover_transcript::<LaneKeccak>(&[7; 32], &1u64);
    let member = FamilyMember::draw(
        vec![make_claim(0), make_claim(1 << 20)],
        20,
        0,
        0,
        &mut transcript,
    )
    .unwrap();
    let x = F128::from_raw(0x1234_5678);
    let mut cycle = vec![F128::zero(); 20];
    cycle[19] = x;
    let weights = member.column_weights(&cycle).unwrap();
    let expected = member.gammas()[0] * (F128::one() + x) + member.gammas()[1] * x;
    assert_eq!(weights[0], expected);
}
