#![expect(clippy::unwrap_used, reason = "the walk must accept honest fixtures")]

use super::{BytecodeLane, ChunkCycleWalk, MirrorLane, RamLane};
use crate::chunk_product::{BytecodeWeightPlan, ChunkWeightTerm, EqTerm, ZERO};
use crate::round::eq::eq_table;
use crate::source::{GroupPlan, PresentGroup};
use jolt_field::F128;
use rayon::ThreadPoolBuilder;

const BITS: usize = 2;
const MASK: usize = (1 << BITS) - 1;

struct Rng(u64);

impl Rng {
    fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn field(&mut self) -> F128 {
        F128::from_raw((u128::from(self.word()) << 64) | u128::from(self.word()))
    }

    fn point(&mut self, len: usize) -> Vec<F128> {
        (0..len).map(|_| self.field()).collect()
    }
}

/// A group of `columns` chunks and each chunk's digit per cycle.
fn group(rng: &mut Rng, columns: usize, cycles: usize) -> (PresentGroup, Vec<Vec<usize>>) {
    // Every digit is zero from here on, so the walk has a constant suffix.
    let prefix = cycles * 25 / 32;
    let digits: Vec<Vec<usize>> = (0..columns)
        .map(|_| {
            (0..cycles)
                .map(|cycle| {
                    if cycle < prefix {
                        rng.word() as usize & MASK
                    } else {
                        0
                    }
                })
                .collect()
        })
        .collect();
    let bytes = (0..cycles)
        .flat_map(|cycle| digits.iter().map(move |column| column[cycle] as u8))
        .collect();
    let plan = GroupPlan::new((0..columns).collect(), &vec![BITS; columns], cycles, BITS).unwrap();
    (PresentGroup::from_bytes(plan, bytes).unwrap(), digits)
}

/// `f(x)` on every pair of `values`, the low variable set to `x`.
fn at(values: &[F128], x: F128) -> Vec<F128> {
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&[lo, hi]| lo + x * (lo + hi))
        .collect()
}

/// The three lanes as dense tables over the unbound cycles.
struct Dense {
    weight: Vec<F128>,
    terms: Vec<Vec<F128>>,
    eq: Vec<F128>,
    chunks: Vec<Vec<F128>>,
    flips: Vec<Vec<F128>>,
    mu: Vec<F128>,
    d_bc: usize,
    d_ram: usize,
}

impl Dense {
    /// Each lane's sum over the cycles with the low variable at `x`.
    fn sums(&self, x: F128) -> [F128; 3] {
        let weight = at(&self.weight, x);
        let terms: Vec<_> = self.terms.iter().map(|term| at(term, x)).collect();
        let eq = at(&self.eq, x);
        let chunks: Vec<_> = self.chunks.iter().map(|chunk| at(chunk, x)).collect();
        let flips: Vec<_> = self.flips.iter().map(|flip| at(flip, x)).collect();
        let (bytecode, ram) = (
            &chunks[..self.d_bc],
            &chunks[self.d_bc..self.d_bc + self.d_ram],
        );
        let mut sums = [ZERO; 3];
        for row in 0..weight.len() {
            let product = |columns: &[Vec<F128>]| -> F128 {
                columns.iter().map(|column| column[row]).product()
            };
            sums[0] += weight[row] * product(bytecode);
            sums[1] += terms.iter().map(|term| term[row]).sum::<F128>() * product(ram);
            let mirror: F128 = (0..chunks.len())
                .map(|c| self.mu[c] * chunks[c][row] * flips[c][row])
                .sum();
            sums[2] += eq[row] * mirror;
        }
        sums
    }

    fn bind(&mut self, r: F128) {
        self.weight = at(&self.weight, r);
        self.eq = at(&self.eq, r);
        for table in self
            .terms
            .iter_mut()
            .chain(&mut self.chunks)
            .chain(&mut self.flips)
        {
            *table = at(table, r);
        }
    }
}

/// A walk's chunk counts and the challenges that reach its special cases.
struct Fixture {
    log_t: usize,
    d_bc: usize,
    d_ram: usize,
    /// A chunk whose mirror coefficient is zero.
    mu_zero: Option<usize>,
    /// Zero coordinates in both RAM terms' points and in the mirror's, so some
    /// rounds have an equality factor that vanishes at one.
    zero_challenges: bool,
}

const NARROW: Fixture = Fixture {
    log_t: 8,
    d_bc: 3,
    d_ram: 2,
    mu_zero: None,
    zero_challenges: false,
};

/// Runs the walk and the dense lanes side by side, comparing every round
/// message off the cube and every final value.
fn check(fixture: Fixture) {
    let mut rng = Rng(7);
    let Fixture {
        log_t,
        d_bc,
        d_ram,
        mu_zero,
        zero_challenges,
    } = fixture;
    let (pos, cycles) = (2, 1 << log_t);
    let (bc_group, bc_digits) = group(&mut rng, d_bc, cycles);
    let (ram_group, ram_digits) = group(&mut rng, d_ram, cycles);
    let (pos_group, pos_digits) = group(&mut rng, pos, cycles);
    let digits: Vec<_> = bc_digits
        .into_iter()
        .chain(ram_digits)
        .chain(pos_digits)
        .collect();
    let points: Vec<Vec<F128>> = (0..digits.len()).map(|_| rng.point(BITS)).collect();
    let mut mu = rng.point(digits.len());
    if let Some(chunk) = mu_zero {
        mu[chunk] = ZERO;
    }
    let tables: Vec<_> = points.iter().map(|point| eq_table(point, None)).collect();
    let chunks: Vec<Vec<F128>> = digits
        .iter()
        .zip(&tables)
        .map(|(digits, table)| digits.iter().map(|&digit| table[digit]).collect())
        .collect();
    let flips: Vec<Vec<F128>> = digits
        .iter()
        .zip(&tables)
        .map(|(digits, table)| digits.iter().map(|&digit| table[digit ^ MASK]).collect())
        .collect();

    let cycle = rng.point(log_t);
    let weight_points = [
        cycle.clone(),
        rng.point(log_t),
        rng.point(log_t),
        vec![ZERO; log_t],
    ];
    let weight_coefficients = rng.point(5);
    let mut weight = vec![ZERO; cycles];
    for (point, &coefficient) in weight_points.iter().zip(&weight_coefficients) {
        for (value, entry) in weight.iter_mut().zip(eq_table(point, Some(coefficient))) {
            *value += entry;
        }
    }
    for (value, entry) in weight[1..]
        .iter_mut()
        .zip(eq_table(&cycle, Some(weight_coefficients[4])))
    {
        *value += entry;
    }
    let mut terms = weight_points
        .iter()
        .zip(&weight_coefficients)
        .map(|(point, &coefficient)| ChunkWeightTerm::Eq {
            coefficient,
            point: point.clone(),
        });
    let weight_terms = [
        terms.next().unwrap(),
        terms.next().unwrap(),
        terms.next().unwrap(),
        terms.next().unwrap(),
        ChunkWeightTerm::Next {
            coefficient: weight_coefficients[4],
            point: cycle,
        },
    ];

    let mut ram_terms: Vec<(F128, Vec<F128>)> =
        (0..2).map(|_| (rng.field(), rng.point(log_t))).collect();
    let mut r_3 = rng.point(log_t);
    if zero_challenges {
        for (term, coordinate) in [(0, 0), (0, 5), (1, 0), (1, 2)] {
            ram_terms[term].1[coordinate] = ZERO;
        }
        r_3[3] = ZERO;
    }
    let mut dense = Dense {
        weight,
        terms: ram_terms
            .iter()
            .map(|(coefficient, point)| eq_table(point, Some(*coefficient)))
            .collect(),
        eq: eq_table(&r_3, None),
        chunks,
        flips,
        mu: mu.clone(),
        d_bc,
        d_ram,
    };
    let ram_claim = |term: &[F128]| -> F128 {
        (0..cycles)
            .map(|j| {
                term[j]
                    * dense.chunks[d_bc..d_bc + d_ram]
                        .iter()
                        .map(|chunk| chunk[j])
                        .product::<F128>()
            })
            .sum()
    };
    let ram = RamLane {
        group: ram_group,
        points: points[d_bc..d_bc + d_ram].to_vec(),
        terms: ram_terms
            .iter()
            .zip(&dense.terms)
            .map(|((coefficient, point), term)| EqTerm {
                coefficient: *coefficient,
                point: point.clone(),
                claim: ram_claim(term),
            })
            .collect(),
    };
    let mut walk = ChunkCycleWalk::new(
        BytecodeLane {
            group: bc_group,
            points: points[..d_bc].to_vec(),
            weight: BytecodeWeightPlan::new(log_t, weight_terms).unwrap(),
        },
        ram,
        MirrorLane {
            pos: pos_group,
            points: points[d_bc + d_ram..].to_vec(),
            mu,
            r_3,
        },
    )
    .unwrap();

    let nodes: Vec<F128> = (0..16).map(|k| F128::from_raw(k + 2)).collect();
    let mut claims = dense.sums(ZERO);
    let one = dense.sums(F128::from_raw(1));
    for (claim, one) in claims.iter_mut().zip(one) {
        *claim += one;
    }
    let mut bind = None;
    for round in 0..log_t {
        if let Some(r) = bind {
            dense.bind(r);
        }
        let messages = walk.prove_round(bind, round, claims[0], claims[2]).unwrap();
        for &x in &nodes {
            let expected = dense.sums(x);
            for (lane, message) in messages.iter().enumerate() {
                assert_eq!(
                    message.evaluate(x),
                    expected[lane],
                    "round {round} lane {lane}"
                );
            }
        }
        let r = rng.field();
        claims = dense.sums(r);
        bind = Some(r);
    }
    let values = walk.finish_rounds(bind.unwrap()).unwrap();
    dense.bind(bind.unwrap());
    let ends =
        |tables: &[Vec<F128>]| -> Vec<F128> { tables.iter().map(|table| table[0]).collect() };
    assert_eq!(
        values.bytecode,
        (dense.weight[0], ends(&dense.chunks[..d_bc]))
    );
    let ram_weight = dense.terms.iter().map(|term| term[0]).sum();
    assert_eq!(
        values.ram,
        (ram_weight, ends(&dense.chunks[d_bc..d_bc + d_ram]))
    );
    assert_eq!(
        values.mirror,
        (dense.eq[0], ends(&dense.chunks), ends(&dense.flips))
    );
}

// keep: (c) every lane's round messages and final values against the dense definition
#[test]
fn walk_matches_the_dense_lanes() {
    check(NARROW);
}

// keep: (c) a zero mirror coefficient leaves its flipped column unscaled and its chunk out of the mirror
#[test]
fn walk_matches_the_dense_lanes_with_a_zero_mirror_coefficient() {
    check(Fixture {
        mu_zero: Some(1),
        ..NARROW
    });
}

// keep: (c) products wider than eight chunks, up to the layout's twelve, against the dense definition
#[test]
fn walk_matches_the_dense_lanes_with_more_than_eight_chunks() {
    check(Fixture {
        d_bc: 12,
        d_ram: 11,
        ..NARROW
    });
}

// keep: (c) zero RAM and mirror challenges make equality factors vanish at one, against the dense definition
#[test]
fn walk_matches_the_dense_lanes_with_zero_challenges() {
    check(Fixture {
        zero_challenges: true,
        ..NARROW
    });
}

// keep: (b) the reduction over many tasks overflowed 2 MiB worker stacks in a log_T 26 proof
#[test]
fn walk_matches_the_dense_lanes_on_small_worker_stacks() {
    let pool = ThreadPoolBuilder::new()
        .num_threads(32)
        .stack_size(128 << 10)
        .build()
        .unwrap();
    pool.install(|| {
        check(Fixture {
            log_t: 17,
            ..NARROW
        });
    });
}

// keep: (c) mixed 3/4/5/6-bit chunk widths, zicclsm capture weight, and row-major materialization past round 4
#[test]
fn walk_matches_dense_with_mixed_widths_and_capture_weight() {
    let mut rng = Rng(42);
    let log_t = 10;
    let cycles = 1 << log_t;
    let prefix = 777;
    let make_group = |rng: &mut Rng, widths: &[usize]| -> (PresentGroup, Vec<Vec<usize>>) {
        let digits: Vec<Vec<usize>> = widths
            .iter()
            .map(|&w| {
                let mask = (1 << w) - 1;
                (0..cycles)
                    .map(|c| {
                        if c < prefix {
                            rng.word() as usize & mask
                        } else {
                            0
                        }
                    })
                    .collect()
            })
            .collect();
        let bytes = (0..cycles)
            .flat_map(|c| digits.iter().map(move |col| col[c] as u8))
            .collect();
        let max_bits = *widths.iter().max().unwrap();
        let plan = GroupPlan::new((0..widths.len()).collect(), widths, cycles, max_bits).unwrap();
        (PresentGroup::from_bytes(plan, bytes).unwrap(), digits)
    };
    let bc_widths = [3, 4, 5];
    let ram_widths = [4, 5, 3];
    let pos_widths = [6, 4];
    let (bc_group, bc_digits) = make_group(&mut rng, &bc_widths);
    let (ram_group, ram_digits) = make_group(&mut rng, &ram_widths);
    let (pos_group, pos_digits) = make_group(&mut rng, &pos_widths);
    let all_widths: Vec<usize> = bc_widths
        .into_iter()
        .chain(ram_widths)
        .chain(pos_widths)
        .collect();
    let digits: Vec<_> = bc_digits
        .into_iter()
        .chain(ram_digits)
        .chain(pos_digits)
        .collect();
    let points: Vec<Vec<F128>> = all_widths.iter().map(|&w| rng.point(w)).collect();
    let mu = rng.point(all_widths.len());
    let tables: Vec<_> = points.iter().map(|p| eq_table(p, None)).collect();
    let chunks: Vec<Vec<F128>> = digits
        .iter()
        .zip(&tables)
        .map(|(d, t)| d.iter().map(|&v| t[v]).collect())
        .collect();
    let flips: Vec<Vec<F128>> = digits
        .iter()
        .zip(&tables)
        .zip(&all_widths)
        .map(|((d, t), &w)| {
            let mask = (1 << w) - 1;
            d.iter().map(|&v| t[v ^ mask]).collect()
        })
        .collect();

    let cycle = rng.point(log_t);
    let weight_points = [
        cycle.clone(),
        rng.point(log_t),
        rng.point(log_t),
        vec![ZERO; log_t],
    ];
    let weight_coefficients = rng.point(6);
    let mut weight = vec![ZERO; cycles];
    for (p, &c) in weight_points.iter().zip(&weight_coefficients) {
        for (dst, val) in weight.iter_mut().zip(eq_table(p, Some(c))) {
            *dst += val;
        }
    }
    for (dst, val) in weight[1..]
        .iter_mut()
        .zip(eq_table(&cycle, Some(weight_coefficients[4])))
    {
        *dst += val;
    }
    let capture_eq = eq_table(&cycle, Some(weight_coefficients[5]));
    for (dst, &val) in weight[..cycles - 2].iter_mut().zip(&capture_eq[2..]) {
        *dst += val;
    }
    let mut terms_iter = weight_points
        .iter()
        .zip(&weight_coefficients)
        .map(|(p, &c)| ChunkWeightTerm::Eq {
            coefficient: c,
            point: p.clone(),
        });
    let weight_terms = [
        terms_iter.next().unwrap(),
        terms_iter.next().unwrap(),
        terms_iter.next().unwrap(),
        terms_iter.next().unwrap(),
        ChunkWeightTerm::Next {
            coefficient: weight_coefficients[4],
            point: cycle,
        },
    ];
    let ram_terms: Vec<(F128, Vec<F128>)> =
        (0..2).map(|_| (rng.field(), rng.point(log_t))).collect();
    let r_3 = rng.point(log_t);
    let mut dense = Dense {
        weight,
        terms: ram_terms
            .iter()
            .map(|(c, p)| eq_table(p, Some(*c)))
            .collect(),
        eq: eq_table(&r_3, None),
        chunks,
        flips,
        mu: mu.clone(),
        d_bc: bc_widths.len(),
        d_ram: ram_widths.len(),
    };
    let d_bc = bc_widths.len();
    let d_ram = ram_widths.len();
    let ram = RamLane {
        group: ram_group,
        points: points[d_bc..d_bc + d_ram].to_vec(),
        terms: ram_terms
            .iter()
            .zip(&dense.terms)
            .map(|((coefficient, point), term)| EqTerm {
                coefficient: *coefficient,
                point: point.clone(),
                claim: (0..cycles)
                    .map(|j| {
                        term[j]
                            * dense.chunks[d_bc..d_bc + d_ram]
                                .iter()
                                .map(|c| c[j])
                                .product::<F128>()
                    })
                    .sum(),
            })
            .collect(),
    };
    let mut walk = ChunkCycleWalk::new(
        BytecodeLane {
            group: bc_group,
            points: points[..d_bc].to_vec(),
            weight: BytecodeWeightPlan::with_capture(log_t, weight_terms, weight_coefficients[5])
                .unwrap(),
        },
        ram,
        MirrorLane {
            pos: pos_group,
            points: points[d_bc + d_ram..].to_vec(),
            mu,
            r_3,
        },
    )
    .unwrap();
    let mut claims = dense.sums(ZERO);
    for (claim, one) in claims.iter_mut().zip(dense.sums(F128::from_raw(1))) {
        *claim += one;
    }
    let mut bind = None;
    for round in 0..log_t {
        if let Some(r) = bind {
            dense.bind(r);
        }
        let messages = walk.prove_round(bind, round, claims[0], claims[2]).unwrap();
        for x in [
            ZERO,
            F128::from_raw(1),
            F128::from_raw(2),
            F128::from_raw(5),
        ] {
            let expected = dense.sums(x);
            for (lane, msg) in messages.iter().enumerate() {
                assert_eq!(msg.evaluate(x), expected[lane], "round {round} lane {lane}");
            }
        }
        let r = rng.field();
        claims = dense.sums(r);
        bind = Some(r);
    }
    let values = walk.finish_rounds(bind.unwrap()).unwrap();
    dense.bind(bind.unwrap());
    assert_eq!(values.bytecode.0, dense.weight[0]);
    assert_eq!(
        values.bytecode.1,
        dense.chunks[..d_bc]
            .iter()
            .map(|t| t[0])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        values.ram.1,
        dense.chunks[d_bc..d_bc + d_ram]
            .iter()
            .map(|t| t[0])
            .collect::<Vec<_>>()
    );
    assert_eq!(
        values.mirror,
        (
            dense.eq[0],
            dense.chunks.iter().map(|t| t[0]).collect::<Vec<_>>(),
            dense.flips.iter().map(|t| t[0]).collect::<Vec<_>>(),
        )
    );
}
