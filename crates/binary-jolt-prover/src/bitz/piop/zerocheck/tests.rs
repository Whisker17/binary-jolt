#![expect(clippy::unwrap_used, reason = "tests assert successful construction")]

use super::{
    Block, BlockValues, BlockWitness, Materialize, PrimeRecipe, RoundSums, SplitEq, Tables,
    TailColumn, Terms, Zerocheck,
};
use crate::bitz::piop::{ProverError, QuadraticRounds, Witness};
use crate::bitz::witness::PackedLogical;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_integer::{Modulus, ResidueSum};
use binary_jolt_kernels::round::recipe::{self, EqEndpoint};
use binary_jolt_verifier::bitz::piop::{slot_form, InField, IntegerLayout, OuterChallenges, Side};

#[test]
fn rank_one_round_matches_defining_sum_with_odd_prefix_and_constant_tail() {
    for q in [
        (18_014_398_509_481_932 << 64) | 1,
        (1 << 118) - 5,
        u128::MAX - 158,
    ] {
        Modulus::new(q)
            .unwrap()
            .with_lease(|fq| {
                fq.lease_pool(2).unwrap().install(|| {
                    let tail_a = fq.reduce_u128(q - 2);
                    let tail_b = fq.reduce_u128(q - 3);
                    let tails = [tail_a, tail_b, fq.mul(tail_a, tail_b)];
                    let prefixes = [[q - 1, 7, 11], [13, q - 2, 17], [19, 23, q - 3]];
                    let columns = prefixes.map(|values| values.map(|v| fq.reduce_u128(v)).to_vec());
                    let tables = Tables(vec![std::array::from_fn(|k| {
                        TailColumn::new(columns[k].clone(), 8, tails[k]).unwrap()
                    })]);
                    let weights = [3, q - 1, q - 2, 7].map(|v| fq.reduce_u128(v));
                    let split_weights = SplitEq::from_flat(&fq, weights.to_vec());
                    let defining_sum = |x| {
                        (0..4).fold(fq.zero(), |sum, pair| {
                            let [a, b, c] = std::array::from_fn(|k| {
                                let low = tables.0[0][k].get(2 * pair).unwrap();
                                let high = tables.0[0][k].get(2 * pair + 1).unwrap();
                                fq.add(fq.mul(fq.sub(fq.one(), x), low), fq.mul(x, high))
                            });
                            fq.add(sum, fq.mul(weights[pair], fq.sub(fq.mul(a, b), c)))
                        })
                    };
                    for tau in [fq.zero(), fq.one(), fq.reduce_u128(q - 1)] {
                        let terms = if tau == fq.zero() {
                            Terms::Endpoint
                        } else {
                            Terms::Nodes
                        };
                        let [value, lead] = fq.run_lazy(RoundSums {
                            fq,
                            weights: &split_weights,
                            tables: &tables,
                            terms,
                        })[0]
                            .map(|sum| sum.reduce(&fq));
                        let endpoint = if tau == fq.zero() {
                            EqEndpoint::One { value }
                        } else {
                            EqEndpoint::Zero {
                                value,
                                inverse_coordinate: fq.inverse(tau).unwrap(),
                            }
                        };
                        let claim = fq.add(
                            fq.mul(fq.sub(fq.one(), tau), defining_sum(fq.zero())),
                            fq.mul(tau, defining_sum(fq.one())),
                        );
                        let [c0, c1, c2] =
                            recipe::fq_zerocheck(&PrimeRecipe(&fq), tau, claim, endpoint, lead);
                        for x in [fq.zero(), fq.one(), fq.from_u64(11), fq.reduce_u128(q - 1)] {
                            assert_eq!(
                                fq.add(c0, fq.mul(x, fq.add(c1, fq.mul(x, c2)))),
                                defining_sum(x)
                            );
                        }
                    }
                });
            })
            .unwrap();
    }
}

#[test]
fn point_round_matches_defining_sum_with_missing_siblings_and_equations() {
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_lease(|fq| {
            let row = |values: [u64; 3]| values.map(|v| fq.from_u64(v));
            // The first pair lacks its odd point; the second pair has unequal
            // equation counts; the third lacks its even point.
            let points = vec![
                (0, vec![row([2, 3, 7]), row([11, 13, 17])]),
                (2, vec![row([19, 23, 29])]),
                (3, vec![row([31, 37, 41]), row([43, 47, 53])]),
                (5, vec![row([59, 61, 67])]),
            ];
            for tau in [fq.zero(), fq.one(), fq.from_u64(7)] {
                let challenges = OuterChallenges {
                    tau: vec![tau, fq.from_u64(5), fq.from_u64(11)],
                    eta: vec![fq.one(), fq.from_u64(13)],
                };
                let mut prover = Zerocheck::new(fq, &[], &challenges);
                prover.points = points.clone();
                let defining_sum = |x| {
                    let at = |index, equation| {
                        points
                            .iter()
                            .find(|(i, _)| *i == index)
                            .and_then(|(_, values)| values.get(equation))
                            .copied()
                            .unwrap_or([fq.zero(); 3])
                    };
                    (0..4).fold(fq.zero(), |total, pair| {
                        let weight = challenges.tau[1..].iter().enumerate().fold(
                            fq.one(),
                            |w, (bit, &t)| {
                                fq.mul(
                                    w,
                                    if pair >> bit & 1 == 1 {
                                        t
                                    } else {
                                        fq.sub(fq.one(), t)
                                    },
                                )
                            },
                        );
                        (0..2).fold(total, |sum, equation| {
                            let low = at(2 * pair, equation);
                            let high = at(2 * pair + 1, equation);
                            let [a, b, c] = std::array::from_fn(|k| {
                                fq.add(fq.mul(fq.sub(fq.one(), x), low[k]), fq.mul(x, high[k]))
                            });
                            fq.add(
                                sum,
                                fq.mul(
                                    weight,
                                    fq.mul(challenges.eta[equation], fq.sub(fq.mul(a, b), c)),
                                ),
                            )
                        })
                    })
                };
                let claim = fq.add(
                    fq.mul(fq.sub(fq.one(), tau), defining_sum(fq.zero())),
                    fq.mul(tau, defining_sum(fq.one())),
                );
                let [c0, c1, c2] = prover.coefficients(0, claim).unwrap();
                for x in [fq.zero(), fq.one(), fq.from_u64(17)] {
                    assert_eq!(
                        fq.add(c0, fq.mul(x, fq.add(c1, fq.mul(x, c2)))),
                        defining_sum(x)
                    );
                }
                let bad_claim = fq.add(claim, fq.one());
                let bad = prover.coefficients(0, bad_claim).unwrap();
                assert_ne!(bad, [c0, c1, c2]);
            }
        })
        .unwrap();
}

#[test]
fn materialized_pairs_match_catalog_forms_across_tiles_and_dummy_boundary() {
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                for opcode in MOpcode::ALL {
                    let mut witness = Witness::default();
                    let records = &mut witness.records[opcode as usize];
                    *records = (0..513)
                        .map(|i| opcode.encode(u64::MAX.wrapping_sub(i << 32), i % 7))
                        .collect();
                    let layout = IntegerLayout::new(&witness.counts()).unwrap();
                    let logical = PackedLogical::new(&layout, &witness).unwrap();
                    let blocks = BlockWitness::all(&fq, &layout, &logical).unwrap();
                    let block = &blocks[0];
                    let class = opcode.class();
                    let records = &witness.records[opcode as usize];
                    let dummy = opcode.dummy();
                    let value = |record, equation, side| {
                        let views: Vec<_> = class
                            .views()
                            .iter()
                            .map(|view| {
                                let width = view.kind.width(class.width());
                                view.kind.value(class.width(), record)
                                    & (u64::MAX >> (u64::BITS - width))
                            })
                            .collect();
                        let form = slot_form(class, equation, side)
                            .unwrap()
                            .lower(&InField(&fq));
                        let mut sum = ResidueSum::default();
                        sum.add(form.constant);
                        for (coefficient, slice) in form.slices {
                            sum.fmadd_u64(coefficient, slice.read(views[slice.view]));
                        }
                        sum.reduce(&fq)
                    };
                    let pairs = 1 << (block.block().log_capacity - 1);
                    for r in [fq.zero(), fq.one(), fq.from_u64(7)] {
                        let tables = fq.run_lazy(Materialize::new(&fq, block, pairs, r)).unwrap();
                        for (e, columns) in tables.0.iter().enumerate() {
                            for pair in 0..pairs {
                                let even = records.get(2 * pair).unwrap_or(&dummy);
                                let odd = records.get(2 * pair + 1).unwrap_or(&dummy);
                                for (column, side) in
                                    columns.iter().zip([Side::Left, Side::Right, Side::Output])
                                {
                                    let a = value(even, e, side);
                                    let b = value(odd, e, side);
                                    let expected = fq.add(a, fq.mul(r, fq.sub(b, a)));
                                    assert_eq!(
                                        column.get(pair).unwrap(),
                                        expected,
                                        "{opcode:?} {e} {pair}"
                                    );
                                }
                            }
                        }
                    }
                }
            });
        })
        .unwrap();
}

#[test]
fn tables_construct_only_catalog_suffixes() {
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                for opcode in MOpcode::ALL {
                    let mut witness = Witness::default();
                    witness.records[opcode as usize] = vec![opcode.dummy(); 3];
                    let layout = IntegerLayout::new(&witness.counts()).unwrap();
                    let logical = PackedLogical::new(&layout, &witness).unwrap();
                    let blocks = BlockWitness::all(&fq, &layout, &logical).unwrap();
                    let block = &blocks[0];
                    // The caller can supply arbitrary computed entries, but has
                    // no argument through which to supply an arbitrary suffix.
                    let prefix = (0..block.equations())
                        .map(|_| [vec![], vec![], vec![]])
                        .collect();
                    let tables = Tables::new(&fq, block, prefix, 16).unwrap();
                    for [a, b, c] in &tables.0 {
                        assert_eq!(fq.mul(a.tail(), b.tail()), c.tail(), "{opcode:?}");
                    }
                    let weights = SplitEq::from_flat(&fq, vec![fq.one(); 8]);
                    for terms in [Terms::Nodes, Terms::Endpoint] {
                        let sums = fq.run_lazy(RoundSums {
                            fq,
                            weights: &weights,
                            tables: &tables,
                            terms,
                        });
                        for sum in sums.into_iter().flatten() {
                            assert_eq!(sum.reduce(&fq), fq.zero(), "{opcode:?}");
                        }
                    }
                    assert!(matches!(
                        Tables::new(&fq, block, vec![], 16),
                        Err(ProverError::Shape)
                    ));
                    let mut prefix: Vec<_> = (0..block.equations())
                        .map(|_| [vec![], vec![], vec![]])
                        .collect();
                    prefix[0][2].push(fq.one());
                    assert!(matches!(
                        Tables::new(&fq, block, prefix, 16),
                        Err(ProverError::Shape)
                    ));
                }
            });
        })
        .unwrap();
}

// keep: (c) fused Zerocheck bind_and_coefficients with SplitEq matches unfused bind + coefficients across all rounds
#[test]
fn fused_zerocheck_bind_and_coefficients_matches_unfused() {
    let mut witness = Witness::default();
    for (opcode, count) in [
        (MOpcode::MUL, 513),
        (MOpcode::DIVU, 1),
        (MOpcode::REMW, 37),
        (MOpcode::DIV, 16),
    ] {
        witness.records[opcode as usize] = (0..count)
            .map(|i| {
                opcode.encode(
                    0x1234_5678_9abc_def0u64.wrapping_mul(i + 1) ^ (i << 31),
                    0x0fed_cba9u64.wrapping_add(i * 13),
                )
            })
            .collect();
    }
    let layout = IntegerLayout::new(&witness.counts()).unwrap();
    let logical = PackedLogical::new(&layout, &witness).unwrap();
    for q in [
        (18_014_398_509_481_932 << 64) | 1,
        (1 << 118) - 5,
        u128::MAX - 158,
    ] {
        Modulus::new(q)
            .unwrap()
            .with_lease(|fq| {
                fq.lease_pool(2).unwrap().install(|| {
                    let draw = |n: usize, salt: u64| {
                        (salt..salt + n as u64)
                            .map(|i| {
                                fq.reduce_u128(u128::from(i).wrapping_mul(0x9e37_79b9_7f4a_7c15))
                            })
                            .collect::<Vec<_>>()
                    };
                    let log_slots = layout.log_slots();
                    let eq_slots = layout.equation_slots();
                    let mut raw = draw(log_slots + eq_slots - 1, 1);
                    raw[1] = fq.zero();
                    if log_slots > 3 {
                        raw[3] = fq.zero();
                    }
                    let challenges = OuterChallenges::new(&fq, raw, log_slots);
                    let blocks = BlockWitness::all(&fq, &layout, &logical).unwrap();
                    let rho = draw(log_slots, 100);
                    let mut unfused = Zerocheck::new(fq, &blocks, &challenges);
                    let mut fused = Zerocheck::new(fq, &blocks, &challenges);
                    let mut claim = fq.zero();
                    let mut prev = None;
                    for (round, &r) in rho.iter().enumerate() {
                        let expected = unfused.coefficients(round, claim).unwrap();
                        unfused.bind(r).unwrap();
                        let actual = match prev {
                            Some(bind) => fused.bind_and_coefficients(bind, round, claim).unwrap(),
                            None => fused.coefficients(round, claim).unwrap(),
                        };
                        assert_eq!(actual, expected, "q={q:#x} round={round}");
                        let [c0, c1, c2] = expected;
                        claim = fq.add(c0, fq.mul(r, fq.add(c1, fq.mul(r, c2))));
                        prev = Some(r);
                    }
                    if let Some(last) = prev {
                        fused.bind(last).unwrap();
                    }
                    assert_eq!(fused.claims(), unfused.claims());
                });
            })
            .unwrap();
    }
}

// keep: (d) Deferring a constant product preserves every round and the terminal claims.
#[test]
fn constant_product_matches_materialized_rounds() {
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                for (op, fixed) in [(MOpcode::MUL, 1), (MOpcode::MULHU, 0), (MOpcode::MULW, 1)] {
                    let mut input = Witness::default();
                    input.records[op as usize] = (0..1537u64)
                        .map(|i| {
                            let mut args = [i.wrapping_mul(0x9e37_79b9_7f4a_7c15); 2];
                            args[fixed] = u64::MAX;
                            op.encode(args[0], args[1])
                        })
                        .collect();
                    let mut counts = input.counts();
                    counts[op as usize] = 2048;
                    let mut layout = IntegerLayout::new(&counts).unwrap();
                    layout
                        .bind_bigint_counts(&input.counts(), &Default::default())
                        .unwrap();
                    let logical = PackedLogical::new(&layout, &input).unwrap();
                    let blocks = BlockWitness::all(&fq, &layout, &logical).unwrap();
                    assert_eq!(blocks[0].constant_operand(), Some(fixed));
                    let challenges = OuterChallenges {
                        tau: vec![fq.from_u64(3); 11],
                        eta: vec![fq.one()],
                    };
                    let mut fast = Zerocheck::new(fq, &blocks, &challenges);
                    let mut dense = Zerocheck::new(fq, &[], &challenges);
                    dense.blocks.push(Block {
                        offset: 0,
                        paired_offset: None,
                        log_capacity: layout.log_slots(),
                        values: BlockValues::Integers(&blocks[0]),
                        weights: SplitEq::new(&fq, fq.one(), &challenges.tau[1..]),
                    });
                    for round in 0..layout.log_slots() {
                        assert_eq!(
                            fast.coefficients(round, fq.zero()).unwrap(),
                            dense.coefficients(round, fq.zero()).unwrap()
                        );
                        let r = fq.from_u64(round as u64 + 11);
                        fast.bind(r).unwrap();
                        dense.bind(r).unwrap();
                    }
                    assert_eq!(fast.claims(), dense.claims());
                    input.records[op as usize][27].advice ^= 1;
                    let invalid = PackedLogical::new(&layout, &input).unwrap();
                    let blocks = BlockWitness::all(&fq, &layout, &invalid).unwrap();
                    assert_eq!(blocks[0].constant_operand(), None);
                }
            });
        })
        .unwrap();
}

// keep: (c) Sharing matching products preserves every round and both block positions.
#[test]
fn paired_products_match_separate_folds() {
    Modulus::new((1 << 118) - 5)
        .unwrap()
        .with_lease(|fq| {
            fq.lease_pool(2).unwrap().install(|| {
                let mut input = Witness::default();
                for op in [MOpcode::MUL, MOpcode::MULHU] {
                    input.records[op as usize] = (1..=1024)
                        .map(|i| op.encode(u64::MAX - i, i * 37))
                        .collect();
                }
                let layout = IntegerLayout::new(&input.counts()).unwrap();
                let logical = PackedLogical::new(&layout, &input).unwrap();
                let blocks = BlockWitness::all(&fq, &layout, &logical).unwrap();
                let challenges = OuterChallenges {
                    tau: vec![fq.from_u64(7); layout.log_slots()],
                    eta: vec![fq.one()],
                };
                let mut paired = Zerocheck::new(fq, &blocks, &challenges);
                assert_eq!(paired.blocks.len(), 1);
                let mut separate = Zerocheck::new(fq, &blocks[..1], &challenges);
                separate
                    .blocks
                    .extend(Zerocheck::new(fq, &blocks[1..], &challenges).blocks);
                for round in 0..layout.log_slots() {
                    assert_eq!(
                        paired.coefficients(round, fq.zero()).unwrap(),
                        separate.coefficients(round, fq.zero()).unwrap()
                    );
                    let r = fq.from_u64(round as u64 + 11);
                    paired.bind(r).unwrap();
                    separate.bind(r).unwrap();
                }
                assert_eq!(paired.claims(), separate.claims());
                input.records[MOpcode::MULHU as usize][30].advice ^= 1;
                let invalid = PackedLogical::new(&layout, &input).unwrap();
                let blocks = BlockWitness::all(&fq, &layout, &invalid).unwrap();
                assert_eq!(Zerocheck::new(fq, &blocks, &challenges).blocks.len(), 2);
            });
        })
        .unwrap();
}
