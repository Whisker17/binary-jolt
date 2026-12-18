mod geometry;

use super::banks::BankRecipe;
use super::sources::{equality_range, SourceDiscovery, SourcePattern, ZeroInterval};
use super::{CompiledRead, FamilyProver, FamilyState};
use crate::prover::backend::{HostedDeviceSpec, HostedProver};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::BitsRow;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::stages::reduce::cycles::family::{TensorRead, Window};
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::ProveRounds;
use std::sync::Arc;

// keep: (b) each original rectangle is scanned once, however many folded banks read it
#[test]
fn folded_banks_share_one_discovery_scan() {
    let slot_bits = 1;
    let log_rows = 6;
    let rows: Vec<BitsRow> = (0..2 << log_rows)
        .map(|row| [u64::from(row % 64 == 32) << 5, 0, 0, 0])
        .collect();
    let rect = |row, log_rows| Rect {
        column: 0,
        row,
        log_columns: 6,
        log_rows,
    };
    let mut source = SourceDiscovery::default();
    for base in [0, 64] {
        let discovery = rect(base, log_rows);
        let mut retained = Vec::new();
        for (row, log_rows) in [(base, 5), (base + 32, 5), (base + 48, 4)] {
            let recipe = BankRecipe {
                rect: rect(row, log_rows),
                discovery,
                slot_bits,
                point: Vec::new(),
                phi: Vec::new(),
            };
            let pattern = source.pattern(&rows, 0, 0, &recipe);
            let (start, end) = (row as usize, row as usize + (1 << log_rows));
            let period = pattern.pattern.len();
            assert_eq!(period, 1 << slot_bits);
            assert!(rows[end - period..end]
                .iter()
                .map(|row| row[0])
                .eq(pattern.pattern.iter().copied()));
            for (offset, row) in rows[start..end]
                .iter()
                .enumerate()
                .skip(pattern.retained_rows)
            {
                assert_eq!(row[0], pattern.pattern[offset % period]);
            }
            retained.push(pattern.retained_rows);
        }
        assert_eq!(retained, [32, 2, 0]);
    }
    assert_eq!(source.scans.len(), 2);
    let scanned: usize = [0, 64]
        .map(|start| {
            SourcePattern::new(&rows, 0, start, log_rows as usize, slot_bits).discovery_words
        })
        .iter()
        .sum();
    assert_eq!(source.discovery_words(), scanned);
}

#[test]
fn compact_equality_ranges_match_hypercube_weights() {
    for variables in [0, 1, 7, 13] {
        let capacity = 1 << variables;
        let point: Vec<_> = (0..variables)
            .map(|i| F128::from_raw((17 * i + 3) as u128))
            .collect();
        for (start, len) in [
            (0, capacity),
            (capacity / 3, capacity / 2),
            (capacity - 1, 1),
            (capacity, 0),
        ] {
            let weights = equality_range(&point, start, len).unwrap();
            for (offset, &weight) in weights.iter().enumerate() {
                assert_eq!(weight, eq_index(&point, start + offset).unwrap());
            }
        }
    }
}

// keep: (c) equality ranges with Boolean coordinates match dense weights across block boundaries
#[test]
fn equality_ranges_match_dense_weights_with_boolean_coordinates() {
    let point = [
        F128::from_raw(3),
        F128::from_raw(17),
        F128::from_raw(9),
        F128::one(),
        F128::zero(),
    ];
    let dense: Vec<_> = (0..1 << point.len())
        .map(|index| eq_index(&point, index).unwrap())
        .collect();
    for (start, len) in [(0, 32), (7, 10), (8, 8), (15, 1), (16, 9)] {
        assert_eq!(
            equality_range(&point, start, len).unwrap(),
            dense[start..start + len],
            "start={start}, len={len}"
        );
    }
    assert_eq!(equality_range(&[], 0, 1).unwrap(), [F128::one()]);
}

#[test]
fn zero_extended_interval_binding_matches_the_full_mle() {
    let point: Vec<_> = (0..13)
        .map(|i| F128::from_raw((31 * i + 7) as u128))
        .collect();
    for start in [0, 1, 17] {
        for len in [0, 1, 3, 4095] {
            let values: Vec<_> = (0..len)
                .map(|i| F128::from_raw((11 * i + 5) as u128))
                .collect();
            let expected: F128 = values
                .iter()
                .enumerate()
                .map(|(i, &value)| value * eq_index(&point, start + i).unwrap())
                .sum();
            let mut interval = ZeroInterval { start, values };
            for &challenge in &point {
                interval.bind(challenge);
            }
            assert_eq!(interval.at(0), expected, "start={start}, len={len}");
        }
    }
}

#[test]
fn contracted_banks_preserve_full_table_products_and_off_rectangle_siblings() {
    for (log_columns, column, slot_bits, owner_bits) in
        [(6, 64), (4, 16), (5, 96), (7, 128), (8, 0)]
            .into_iter()
            .flat_map(|(width, column)| {
                [0, 1, 2, 4, 5].map(move |slots| (width, column, slots, slots + width as usize))
            })
            .chain([
                (3, 248, 7, 10),
                (3, 248, 8, 11),
                (8, 0, 0, 6),
                (8, 0, 0, 7),
                (4, 16, 0, 1),
                (5, 96, 0, 4),
            ])
    {
        for boolean_challenges in [false, true] {
            for source_kind in ["arbitrary", "periodic", "zero"] {
                let log_t = slot_bits + 3;
                let cycles = 1 << log_t;
                let sheet_start = cycles;
                let rect = Rect {
                    column,
                    row: (sheet_start + (1 << (slot_bits + 1))) as u64,
                    log_columns,
                    log_rows: (slot_bits + 1) as u32,
                };
                let point: Vec<_> = (0..=(log_columns as usize).saturating_sub(owner_bits))
                    .map(|bit| {
                        if boolean_challenges {
                            if (slot_bits + bit) & 1 == 0 {
                                F128::zero()
                            } else {
                                F128::one()
                            }
                        } else {
                            F128::from_raw(13 + 2 * bit as u128)
                        }
                    })
                    .collect();
                let width = 1usize << log_columns;
                let mut reads: Vec<_> = [
                    (5.min(owner_bits), F128::from_raw(3)),
                    (owner_bits, F128::from_raw(7)),
                ]
                .into_iter()
                .enumerate()
                .map(|(index, (table_bits, gamma))| {
                    (
                        TensorRead {
                            rect: Rect {
                                column: if index == 1 && width < 64 {
                                    column ^ width
                                } else {
                                    column
                                },
                                ..rect
                            },
                            windows: vec![
                                Window::Table(
                                    (0..1 << table_bits)
                                        .map(|i| F128::from_raw((17 * i + 9) as u128))
                                        .collect(),
                                ),
                                Window::Eq(
                                    (table_bits..owner_bits)
                                        .map(|i| {
                                            if i % 2 == 0 {
                                                F128::one()
                                            } else {
                                                F128::zero()
                                            }
                                        })
                                        .collect(),
                                ),
                                Window::Eq(point.clone()),
                            ],
                            omitted: vec![3, width / 2 - 1, width - 1],
                        },
                        gamma,
                    )
                })
                .collect();
                let nested_point = if source_kind == "arbitrary" {
                    vec![F128::from_raw(29)]
                } else {
                    Vec::new()
                };
                reads.push((
                    TensorRead {
                        rect: Rect {
                            row: rect.row + if nested_point.is_empty() { 1 } else { 2 },
                            log_rows: nested_point.len() as u32,
                            ..rect
                        },
                        windows: vec![
                            Window::Table(
                                (0..width)
                                    .map(|i| F128::from_raw((i * 7 + 3) as u128))
                                    .collect(),
                            ),
                            Window::Eq(Vec::new()),
                            Window::Eq(nested_point.clone()),
                        ],
                        omitted: vec![17.min(width - 1)],
                    },
                    F128::from_raw(11),
                ));
                let mut source_rows: Vec<BitsRow> = (0..2 * cycles)
                    .map(|row| {
                        std::array::from_fn(|word| {
                            (0x936d_a521_5ec8_47b3u64
                                .wrapping_mul((row * 13 + word * 7 + 1) as u64))
                            .rotate_left((row % 64) as u32)
                        })
                    })
                    .collect();
                let words = column / 64..(column + width).div_ceil(64);
                if source_kind != "arbitrary" {
                    let slots = 1 << slot_bits;
                    for (cycle, row) in source_rows[sheet_start..]
                        .iter_mut()
                        .take(cycles)
                        .enumerate()
                    {
                        let slot = cycle & (slots - 1);
                        let mut value = if source_kind == "zero" {
                            0
                        } else if cycle < 2 * slots {
                            u64::from(slot == 0)
                        } else if cycle < 4 * slots {
                            if slot == slots - 1 {
                                0x8000_0000_0000_0001
                            } else {
                                0
                            }
                        } else if slot == 0 {
                            0x0040_0000_0000_0200
                        } else {
                            0
                        };
                        if source_kind == "periodic" {
                            if cycle == 2 * slots {
                                value ^= 0x1234_5678;
                            }
                            if cycle == 4 * slots + 1 {
                                value ^= 0x8000_0000_0000_0000;
                            }
                        }
                        row[words.clone()].fill(value);
                    }
                } else {
                    let start = (rect.row + 2) as usize;
                    let (before, after) = source_rows.split_at_mut(start + 1);
                    for (low, &high) in before[start][words.clone()]
                        .iter_mut()
                        .zip(&after[0][words])
                    {
                        *low = high ^ 1;
                    }
                }
                let rows: Arc<[BitsRow]> = source_rows.into();
                let compiled = CompiledRead::new(&reads[0].0, log_t).unwrap();
                assert_eq!(compiled.slot_bits, slot_bits);
                let full = CompiledRead::new(&reads[1].0, log_t).unwrap();
                let mut recipes: Vec<_> = full
                    .bank_rects()
                    .map(|rect| BankRecipe {
                        rect,
                        discovery: rect,
                        slot_bits,
                        point: full.point.clone(),
                        phi: vec![[F128::zero(); 64]; 1 << slot_bits],
                    })
                    .collect();
                for recipe in &mut recipes {
                    recipe.add(&compiled, reads[0].1).unwrap();
                    recipe.add(&full, reads[1].1).unwrap();
                }
                let compiled = CompiledRead::new(&reads[2].0, log_t).unwrap();
                for rect in compiled.bank_rects() {
                    let mut nested = BankRecipe {
                        rect,
                        discovery: rect,
                        slot_bits: 0,
                        point: nested_point.clone(),
                        phi: vec![[F128::zero(); 64]],
                    };
                    nested.add(&compiled, reads[2].1).unwrap();
                    recipes.push(nested);
                }
                let weights: Vec<Vec<F128>> = (0..256)
                    .map(|column| {
                        (0..cycles)
                            .map(|cycle| {
                                reads
                                    .iter()
                                    .map(|(read, gamma)| {
                                        *gamma
                                            * read.lifted_at_cell(
                                                column,
                                                (sheet_start + cycle) as u64,
                                            )
                                    })
                                    .sum()
                            })
                            .collect()
                    })
                    .collect();
                let initial: F128 = weights
                    .iter()
                    .enumerate()
                    .map(|(column, weights)| {
                        weights
                            .iter()
                            .enumerate()
                            .filter(|(cycle, _)| {
                                rows[sheet_start + cycle][column / 64] >> (column % 64) & 1 == 1
                            })
                            .map(|(_, &weight)| weight)
                            .sum::<F128>()
                    })
                    .sum();
                let mut prover =
                    FamilyProver::from_recipes(vec![2; log_t], initial, recipes, Arc::clone(&rows))
                        .unwrap();
                let mut bound = Vec::new();
                let mut previous = initial;
                let mut bind = None;
                for round in 0..log_t {
                    let polynomial = prover.prove_round(bind, round, previous).unwrap();
                    for x in [
                        F128::zero(),
                        F128::one(),
                        F128::from_raw(7),
                        F128::from_raw(37),
                    ] {
                        let mut prefix = bound.clone();
                        prefix.push(x);
                        let expected: F128 = (0..1 << (log_t - round - 1))
                            .map(|suffix| {
                                let start = suffix << (round + 1);
                                let end = (suffix + 1) << (round + 1);
                                (0..256)
                                    .map(|column| {
                                        let mut weight = F128::zero();
                                        let mut bits = F128::zero();
                                        for (index, &value) in
                                            weights[column][start..end].iter().enumerate()
                                        {
                                            let equality = eq_index(&prefix, index).unwrap();
                                            weight += equality * value;
                                            if rows[sheet_start + start + index][column / 64]
                                                >> (column % 64)
                                                & 1
                                                == 1
                                            {
                                                bits += equality;
                                            }
                                        }
                                        weight * bits
                                    })
                                    .sum::<F128>()
                            })
                            .sum();
                        assert_eq!(
                    polynomial.evaluate(x),
                    expected,
                    "width={width}, column={column}, owner_bits={owner_bits}, slots={slot_bits}, boolean={boolean_challenges}, source={source_kind}, round={round}"
                );
                    }
                    let challenge = if boolean_challenges && round < 2 {
                        if round == 0 {
                            F128::zero()
                        } else {
                            F128::one()
                        }
                    } else {
                        F128::from_raw((19 * round + 23) as u128)
                    };
                    previous = polynomial.evaluate(challenge);
                    bind = Some(challenge);
                    bound.push(challenge);
                }
            }
        }
    }
}

#[test]
fn sheet_banks_match_dense_tall_and_keccak_read_products() {
    let log_t = 3;
    let cycles = 1 << log_t;
    let rect = Rect {
        column: 248,
        row: 32,
        log_columns: 3,
        log_rows: 5,
    };
    let point = |bits| {
        (0..bits)
            .map(|i| F128::from_raw(13 + 2 * i as u128))
            .collect::<Vec<_>>()
    };
    let table = |bits: usize| {
        Window::Table(
            (0..1usize << bits)
                .map(|i| F128::from_raw((7 * i + 3) as u128))
                .collect(),
        )
    };
    let mut reads = vec![
        TensorRead {
            rect,
            windows: vec![
                table(3),
                Window::Eq(vec![F128::one()]),
                Window::Eq(point(4)),
            ],
            omitted: vec![1, 6],
        },
        TensorRead {
            rect,
            windows: vec![
                table(6),
                Window::Eq(vec![F128::one(), F128::zero()]),
                Window::Eq(vec![]),
            ],
            omitted: vec![3],
        },
        TensorRead {
            rect,
            windows: vec![table(7), Window::Eq(vec![]), Window::Eq(point(1))],
            omitted: vec![],
        },
    ];
    let word_rect = Rect {
        column: 0,
        log_columns: 8,
        ..rect
    };
    reads.extend([
        TensorRead {
            rect: word_rect,
            windows: vec![
                Window::Eq(point(6)),
                Window::Table(
                    (0..32)
                        .map(|i| {
                            if i < 25 {
                                eq_index(&point(5), i).unwrap()
                            } else {
                                F128::zero()
                            }
                        })
                        .collect(),
                ),
                Window::Eq(point(2)),
            ],
            omitted: vec![],
        },
        TensorRead {
            rect: word_rect,
            windows: vec![
                table(6),
                Window::Eq(point(5)),
                Window::SharedEq(Arc::new(point(2))),
            ],
            omitted: vec![],
        },
        TensorRead {
            rect: word_rect,
            windows: vec![
                Window::Eq(point(6)),
                Window::Eq(point(5)),
                Window::Eq(point(2)),
            ],
            omitted: vec![],
        },
    ]);
    reads.extend([
        TensorRead {
            rect: word_rect,
            windows: vec![Window::AffineEq {
                point: point(13),
                constant: F128::from_raw(7),
            }],
            omitted: vec![7],
        },
        TensorRead {
            rect: word_rect,
            windows: vec![
                Window::Eq(point(6)),
                Window::Eq(vec![F128::one(), F128::zero(), F128::one()]),
                table(4),
            ],
            omitted: vec![1, 17],
        },
        TensorRead {
            rect,
            windows: vec![Window::Eq(point(3)), table(5)],
            omitted: vec![3],
        },
        TensorRead {
            rect: Rect {
                column: 1,
                row: 1,
                log_columns: 0,
                log_rows: 0,
            },
            windows: Vec::new(),
            omitted: Vec::new(),
        },
    ]);
    let rows: Arc<[BitsRow]> = (0..64)
        .map(|row| {
            std::array::from_fn(|word| {
                0x936d_a521_5ec8_47b3u64
                    .wrapping_mul((13 * row + 7 * word + 1) as u64)
                    .rotate_left((row % 64) as u32)
            })
        })
        .collect::<Vec<_>>()
        .into();
    let mut recipes = Vec::new();
    for read in &reads {
        read.check(6).unwrap();
        let compiled = CompiledRead::new(read, log_t).unwrap();
        for rect in compiled.bank_rects() {
            let mut recipe = BankRecipe {
                rect,
                discovery: rect,
                slot_bits: compiled.bank_slot_bits(),
                point: compiled.bank_point().to_vec(),
                phi: vec![[F128::zero(); 64]; 1 << compiled.bank_slot_bits()],
            };
            recipe.add(&compiled, F128::one()).unwrap();
            recipes.push(recipe);
        }
    }
    let weights: Vec<Vec<F128>> = (0..8 * 256)
        .map(|z| {
            (0..cycles)
                .map(|cycle| {
                    reads
                        .iter()
                        .map(|read| {
                            read.lifted_at_cell(z % 256, ((z / 256) * cycles + cycle) as u64)
                        })
                        .sum()
                })
                .collect()
        })
        .collect();
    let initial = weights
        .iter()
        .enumerate()
        .map(|(z, weight)| {
            weight
                .iter()
                .enumerate()
                .filter(|(cycle, _)| {
                    rows[(z / 256) * cycles + cycle][z % 256 / 64] >> (z % 64) & 1 == 1
                })
                .map(|(_, &value)| value)
                .sum::<F128>()
        })
        .sum();
    let mut prover = FamilyProver::defer(vec![2; log_t], initial, recipes, Arc::clone(&rows));
    assert!(match HostedProver::device_spec(&prover) {
        Some(HostedDeviceSpec::FamilyReduction(spec)) => {
            let mut banks = spec.banks();
            spec.rows == Some(rows.as_ref())
                && banks.len() > 0
                && banks.all(|bank| {
                    bank.retained_rows == 1 << bank.rect.log_rows && bank.pattern.is_empty()
                })
        }
        _ => false,
    });
    let mut bound = Vec::new();
    let mut previous = initial;
    let mut bind = None;
    for round in 0..log_t {
        let polynomial = prover.prove_round(bind, round, previous).unwrap();
        for x in [
            F128::zero(),
            F128::one(),
            F128::from_raw(7),
            F128::from_raw(37),
        ] {
            let mut prefix = bound.clone();
            prefix.push(x);
            let expected: F128 = (0..1 << (log_t - round - 1))
                .map(|suffix| {
                    let start = suffix << (round + 1);
                    weights
                        .iter()
                        .enumerate()
                        .map(|(z, weight)| {
                            let mut w = F128::zero();
                            let mut bit = F128::zero();
                            for i in 0..1 << (round + 1) {
                                let equality = eq_index(&prefix, i).unwrap();
                                w += equality * weight[start + i];
                                if rows[(z / 256) * cycles + start + i][z % 256 / 64] >> (z % 64)
                                    & 1
                                    == 1
                                {
                                    bit += equality;
                                }
                            }
                            w * bit
                        })
                        .sum::<F128>()
                })
                .sum();
            assert_eq!(polynomial.evaluate(x), expected, "round={round}, x={x:?}");
        }
        let challenge = F128::from_raw((19 * round + 23) as u128);
        previous = polynomial.evaluate(challenge);
        bind = Some(challenge);
        bound.push(challenge);
    }
}

#[test]
fn shared_source_basis_matches_the_defining_sum_with_distinct_row_points() {
    let log_t = 14;
    let cycles = 1 << log_t;
    let rows: Arc<[BitsRow]> = (0..cycles)
        .map(|row| {
            let mut word = (row as u64 + 17)
                .wrapping_mul(0x936d_a521_5ec8_47b3)
                .rotate_left(row as u32);
            if (1 << 12..1 << 13).contains(&row) {
                let source_mask = (1 << 1) | (1 << 7) | (1 << 17) | (1 << 42) | (1 << 63);
                word = (word & !source_mask) | (1 << 17);
            }
            [0, word, 0, 0]
        })
        .collect::<Vec<_>>()
        .into();
    let inputs = [
        (4, vec![F128::from_raw(11), F128::from_raw(5)], [1, 17, 63]),
        (
            1 << 13,
            (0..13).map(|i| F128::from_raw(19 * i + 3)).collect(),
            [7, 17, 42],
        ),
    ];
    let mut recipes = Vec::new();
    let mut tables = Vec::new();
    for (start, point, mask) in inputs {
        let mut phi = [F128::zero(); 64];
        for (index, bit) in mask.into_iter().enumerate() {
            phi[bit] = F128::from_raw((11 * index + 3) as u128);
        }
        let end = start + (1 << point.len());
        let weights = (0..cycles)
            .map(|row| {
                if (start..end).contains(&row) {
                    eq_index(&point, row - start).unwrap()
                } else {
                    F128::zero()
                }
            })
            .collect::<Vec<_>>();
        let bits = rows
            .iter()
            .map(|row| {
                mask.iter()
                    .filter(|&&bit| row[1] >> bit & 1 == 1)
                    .map(|&bit| phi[bit])
                    .sum::<F128>()
            })
            .collect::<Vec<_>>();
        tables.push((weights, bits));
        let rect = Rect {
            column: 64,
            row: start as u64,
            log_columns: 6,
            log_rows: point.len() as u32,
        };
        recipes.push(BankRecipe {
            rect,
            discovery: rect,
            slot_bits: 0,
            point,
            phi: vec![phi],
        });
    }
    let initial = tables
        .iter()
        .flat_map(|(weights, bits)| weights.iter().zip(bits))
        .map(|(&weight, &bit)| weight * bit)
        .sum();
    let mut prover = FamilyProver::from_recipes(vec![2; log_t], initial, recipes, rows).unwrap();
    let FamilyState::Cpu(cpu) = &prover.state else {
        unreachable!("CPU source restrictions were not prepared");
    };
    assert_eq!(cpu.sources.len(), 1);
    assert_eq!(cpu.sources[0].schedule.cut, 12);
    let mut bind = None;
    let mut previous = initial;
    for round in 0..log_t {
        let message = prover.prove_round(bind, round, previous).unwrap();
        let challenge = F128::from_raw((37 * round + 23) as u128);
        for x in [F128::zero(), F128::one(), challenge] {
            let expected = tables
                .iter()
                .flat_map(|(weights, bits)| {
                    weights
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .zip(bits.as_chunks::<2>().0)
                })
                .map(|(w, b)| {
                    let y = F128::one() - x;
                    (y * w[0] + x * w[1]) * (y * b[0] + x * b[1])
                })
                .sum();
            assert_eq!(message.evaluate(x), expected, "round {round}");
        }
        for (weights, bits) in &mut tables {
            for table in [weights, bits] {
                *table = table
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| (F128::one() - challenge) * pair[0] + challenge * pair[1])
                    .collect();
            }
        }
        previous = message.evaluate(challenge);
        bind = Some(challenge);
    }
    prover.finish_rounds(bind.unwrap()).unwrap();
}

#[test]
fn source_basis_above_tile_cut_preserves_later_slot_bits() {
    let log_t = 14;
    let collapse = 13;
    let sibling = 1 << collapse;
    let second_tile = sibling + (1 << 12);
    let rows: Arc<[BitsRow]> = (0..1 << log_t)
        .map(|row| {
            let word = if row >= second_tile || row == 3 {
                1 << 17
            } else if row == second_tile - 1 {
                1 << 42
            } else {
                u64::from(row == 0) << 7
            };
            [0, word, 0, 0]
        })
        .collect::<Vec<_>>()
        .into();
    let mut phi = [[F128::zero(); 64]; 2];
    phi[0][7] = F128::from_raw(5);
    phi[1][17] = F128::from_raw(7);
    phi[1][42] = F128::from_raw(11);
    let point: Vec<_> = (0..collapse - 1)
        .map(|i| F128::from_raw(19 * i as u128 + 3))
        .collect();
    let slot_value = |slot: usize, word: u64| -> F128 {
        phi[slot]
            .iter()
            .enumerate()
            .filter(|&(bit, _)| word >> bit & 1 == 1)
            .map(|(_, &coefficient)| coefficient)
            .sum()
    };
    let initial = rows[..sibling]
        .iter()
        .enumerate()
        .map(|(row, words)| eq_index(&point, row >> 1).unwrap() * slot_value(row & 1, words[1]))
        .sum();
    let rect = Rect {
        column: 64,
        row: 0,
        log_columns: 6,
        log_rows: collapse as u32,
    };
    let recipe = BankRecipe {
        rect,
        discovery: rect,
        slot_bits: 1,
        point: point.clone(),
        phi: phi.to_vec(),
    };
    let mut prover =
        FamilyProver::from_recipes(vec![2; log_t], initial, vec![recipe], Arc::clone(&rows))
            .unwrap();
    let FamilyState::Cpu(cpu) = &prover.state else {
        unreachable!("CPU source restrictions were not prepared");
    };
    assert_eq!(cpu.sources[0].schedule.first_collapse, collapse);
    assert_eq!(cpu.sources[0].schedule.cut, collapse);

    let mut previous = initial;
    let mut bind = None;
    let mut challenges: Vec<_> = (0..log_t)
        .map(|round| F128::from_raw(37 * round as u128 + 23))
        .collect();
    for (round, &challenge) in challenges[..collapse].iter().enumerate() {
        let message = prover.prove_round(bind, round, previous).unwrap();
        previous = message.evaluate(challenge);
        bind = Some(challenge);
    }
    let message = prover.prove_round(bind, collapse, previous).unwrap();
    for x in [F128::zero(), F128::one(), challenges[collapse]] {
        challenges[collapse] = x;
        let source: F128 = rows
            .iter()
            .enumerate()
            .map(|(row, words)| {
                let coefficient: F128 = (0..phi.len())
                    .map(|slot| {
                        eq_index(&challenges[..1], slot).unwrap() * slot_value(slot, words[1])
                    })
                    .sum();
                eq_index(&challenges, row).unwrap() * coefficient
            })
            .sum();
        let weight: F128 = (0..sibling)
            .map(|row| eq_index(&challenges, row).unwrap() * eq_index(&point, row >> 1).unwrap())
            .sum();
        assert_eq!(
            message.evaluate(x),
            weight * source,
            "round {collapse}, x={x:?}"
        );
    }
    prover.finish_rounds(challenges[collapse]).unwrap();
}

// keep: (d) The column continuation derives its input and sends each nonce before the next round.
#[test]
fn column_stream_matches_recorded_rounds_and_terminal_partials() {
    use super::{prove_columns, prove_columns_stream, FamilyMember, TensorClaim, Wire};
    use binary_jolt_verifier::transcript::recorded_fixture;

    let zero = F128::zero();
    let read = TensorRead {
        rect: Rect {
            column: 0,
            row: 2,
            log_columns: 0,
            log_rows: 1,
        },
        windows: vec![Window::Eq(vec![zero])],
        omitted: Vec::new(),
    };
    let member = FamilyMember::draw(
        vec![TensorClaim {
            reads: vec![read],
            value: zero,
        }],
        1,
        1,
        0,
        &mut recorded_fixture(b"family"),
    )
    .unwrap();
    let mut rows = [BitsRow::default(); 4];
    rows[0][0] = 1;
    let mut columns = vec![zero; member.trace_columns()];
    columns[0] = F128::one();
    let mut reference = recorded_fixture(b"open-columns");
    let (proof, expected) = prove_columns(
        &member,
        &rows,
        &[zero],
        &columns,
        F128::one(),
        zero,
        &mut reference,
    )
    .unwrap();
    let mut transcript = recorded_fixture(b"open-columns");
    let mut wire = Wire::default();
    let actual = prove_columns_stream(
        &member,
        &rows,
        &[zero],
        &columns,
        F128::one(),
        zero,
        (&mut transcript, &mut wire),
    )
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(transcript.events(), reference.events());

    let mut bytes = Wire::default();
    let rounds = proof.rounds.round_polynomials;
    assert_eq!(rounds.len(), proof.rounds.pow_nonces.len());
    for (round, nonce) in rounds.iter().zip(&proof.rounds.pow_nonces) {
        bytes.fields("round", round.coeffs_except_linear_term());
        bytes.send("grind", &nonce.to_le_bytes());
    }
    bytes.fields("partials", &proof.partials);
    assert_eq!(wire.into_bytes(), bytes.into_bytes());
}
