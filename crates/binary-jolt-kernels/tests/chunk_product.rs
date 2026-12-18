use crate::support::proof::Batch;
use crate::support::relation::{Relation, Run};
use crate::support::trace::{present_group, TableTrace};
use crate::support::{bound, equality, on_pool, point, rng, ONE, POOLS, ZERO};
use binary_jolt_arith::{Configuration, Layout, MAX_CHUNKS, MAX_LOG_K_RAM};
use binary_jolt_kernels::chunk_product::{
    bytecode_weight, combined_weight, AddressProductCore, BytecodeWeightPlan, ChunkProductCore,
    ChunkProductError, ChunkWeight, ChunkWeightTerm, EqTerm,
};
use binary_jolt_kernels::round::RoundError;
use binary_jolt_kernels::source::PresentGroup;
use jolt_field::{Field, F128};
use jolt_kernel_algorithms::lazy_ra::ChunkIndexSource;
use jolt_sumcheck::{ProveRounds, SequentialRounds};
use rand_chacha::rand_core::RngCore;
use rand_chacha::ChaCha20Rng;
use std::slice::from_ref;
use std::sync::Arc;

mod plan;

/// Columns of the given widths holding `digit(column, cycle)`, cut to the width.
fn digits(
    log_t: usize,
    widths: &[usize],
    mut digit: impl FnMut(usize, usize) -> usize,
) -> PresentGroup {
    let mut trace = TableTrace::new(1 << log_t);
    for (column, &bits) in widths.iter().enumerate() {
        trace = trace.with_column(bits, |cycle| Some(digit(column, cycle) & ((1 << bits) - 1)));
    }
    present_group(&Arc::new(trace), (0..widths.len()).collect())
}

fn uniform(log_t: usize, widths: &[usize], rng: &mut ChaCha20Rng) -> PresentGroup {
    digits(log_t, widths, |_, _| rng.next_u64() as usize)
}

/// `d` columns of four bits, except the last.
fn widths(d: usize, top_bits: usize) -> Vec<usize> {
    let mut widths = vec![4; d];
    widths[d - 1] = top_bits;
    widths
}

fn chunk_points(widths: &[usize], rng: &mut ChaCha20Rng) -> Vec<Vec<F128>> {
    widths.iter().map(|&width| point(width, rng)).collect()
}

/// The columns `eq(points[c], digit(c, j))`.
fn lookups(group: &PresentGroup, points: &[Vec<F128>]) -> Vec<Vec<F128>> {
    let column = |(column, point): (usize, &Vec<F128>)| {
        (0..group.cycles())
            .map(|cycle| equality(point, group.index(column, cycle).unwrap()))
            .collect()
    };
    points.iter().enumerate().map(column).collect()
}

/// The point `(0, 1, 0, 1, ...)`.
fn alternating(log_t: usize) -> Vec<F128> {
    (0..log_t)
        .map(|bit| F128::from_raw((bit & 1) as u128))
        .collect()
}

fn eq_term(coefficient: F128, point: Vec<F128>) -> ChunkWeightTerm {
    ChunkWeightTerm::Eq { coefficient, point }
}

fn next_term(coefficient: F128, point: Vec<F128>) -> ChunkWeightTerm {
    ChunkWeightTerm::Next { coefficient, point }
}

/// The bytecode weight's terms at the source, second and third points.
fn recipe(points: [Vec<F128>; 3], coefficients: [F128; 5]) -> [ChunkWeightTerm; 5] {
    let [source, second, third] = points;
    let [a, b, c, d, e] = coefficients;
    let entry = vec![ZERO; source.len()];
    [
        eq_term(a, source.clone()),
        eq_term(b, second),
        eq_term(c, third),
        eq_term(d, entry),
        next_term(e, source),
    ]
}

#[derive(Clone, Copy)]
pub enum Weight {
    Dense,
    EqTerms,
    /// The bytecode recipe, with a capture term at this coefficient if any.
    Bytecode(Option<F128>),
}

/// Random terms that `weight` admits. The first point is Boolean, and its zero
/// coordinates make the term's linear factor vanish at one; the last dense term
/// is a successor term. A bytecode recipe always has five terms.
fn terms(
    log_t: usize,
    weight: Weight,
    count: usize,
    rng: &mut ChaCha20Rng,
) -> Vec<ChunkWeightTerm> {
    if let Weight::Bytecode(_) = weight {
        let points = std::array::from_fn(|_| point(log_t, rng));
        return recipe(points, std::array::from_fn(|_| F128::random(rng))).to_vec();
    }
    (0..count)
        .map(|term| {
            let point = if term == 0 {
                alternating(log_t)
            } else {
                point(log_t, rng)
            };
            match weight {
                Weight::Dense if term + 1 == count => next_term(F128::random(rng), point),
                _ => eq_term(F128::random(rng), point),
            }
        })
        .collect()
}

/// `sum_i c_i eq(r_i, j)`, with `j - 1` for a successor term, plus
/// `capture * [j + 2 < T] eq(r_0, j + 2)`.
fn defining_weight(log_t: usize, terms: &[ChunkWeightTerm], capture: Option<F128>) -> Vec<F128> {
    let cycles = 1 << log_t;
    let term_at = |term: &ChunkWeightTerm, cycle: usize| match term {
        ChunkWeightTerm::Eq { coefficient, point } => *coefficient * equality(point, cycle),
        ChunkWeightTerm::Next { coefficient, point } => cycle
            .checked_sub(1)
            .map_or(ZERO, |previous| *coefficient * equality(point, previous)),
    };
    (0..cycles)
        .map(|cycle| {
            let captured = match (capture, terms.first()) {
                (Some(coefficient), Some(ChunkWeightTerm::Eq { point, .. }))
                    if cycle + 2 < cycles =>
                {
                    coefficient * equality(point, cycle + 2)
                }
                _ => ZERO,
            };
            captured + terms.iter().map(|term| term_at(term, cycle)).sum::<F128>()
        })
        .collect()
}

/// `W(j) * prod_c eq(a_c, digit(c, j))` over the leaves `[W, Ra_0, Ra_1, ...]`.
pub struct Case {
    group: PresentGroup,
    pub points: Vec<Vec<F128>>,
    pub terms: Vec<ChunkWeightTerm>,
    weight: ChunkWeight,
    pub relation: Relation,
}

impl Case {
    pub fn new(
        group: PresentGroup,
        points: Vec<Vec<F128>>,
        weight: Weight,
        terms: Vec<ChunkWeightTerm>,
    ) -> Self {
        let log_t = group.cycles().ilog2() as usize;
        let lookups = lookups(&group, &points);
        let (defined, weight) = match weight {
            Weight::Dense => {
                let defined = defining_weight(log_t, &terms, None);
                let built = combined_weight(log_t, &terms).unwrap();
                assert_eq!(built, defined);
                (defined, ChunkWeight::Dense(built))
            }
            Weight::EqTerms => {
                let eq_terms = terms
                    .iter()
                    .map(|term| {
                        let ChunkWeightTerm::Eq { coefficient, point } = term else {
                            panic!("equality terms only")
                        };
                        let mut leaves = vec![defining_weight(log_t, from_ref(term), None)];
                        leaves.extend(lookups.iter().cloned());
                        EqTerm {
                            coefficient: *coefficient,
                            point: point.clone(),
                            claim: Relation::product(leaves).claim(),
                        }
                    })
                    .collect();
                (
                    defining_weight(log_t, &terms, None),
                    ChunkWeight::EqTerms(eq_terms),
                )
            }
            Weight::Bytecode(capture) => {
                let recipe = terms.clone().try_into().unwrap();
                let plan = match capture {
                    Some(capture) => BytecodeWeightPlan::with_capture(log_t, recipe, capture),
                    None => BytecodeWeightPlan::new(log_t, recipe),
                };
                (
                    defining_weight(log_t, &terms, capture),
                    ChunkWeight::Bytecode(plan.unwrap()),
                )
            }
        };
        let leaves = std::iter::once(defined).chain(lookups).collect();
        Self {
            group,
            points,
            terms,
            weight,
            relation: Relation::product(leaves),
        }
    }

    fn random(
        group: PresentGroup,
        weight: Weight,
        terms: Vec<ChunkWeightTerm>,
        rng: &mut ChaCha20Rng,
    ) -> Self {
        let points = chunk_points(group.widths(), rng);
        Self::new(group, points, weight, terms)
    }

    /// The address core, which runs `ChunkProductCore` through eight columns.
    pub fn core(&self) -> AddressProductCore {
        AddressProductCore::new(self.group.clone(), self.points.clone(), self.weight.clone())
            .unwrap()
    }

    fn check(&self, rng: &mut ChaCha20Rng) {
        self.check_run(&self.relation.run(&point(self.relation.rounds(), rng)));
        let _ = Batch::derived(&self.relation).check(&mut [&mut self.core()]);
    }

    fn check_run(&self, run: &Run) {
        let mut core = self.core();
        run.check(&mut core);
        check_final_values(&core, &run.leaf_values);
    }

    /// [`Self::check`] for more than eight columns, whose degree exceeds what
    /// `round_polynomial` interpolates: each message is compared with the
    /// definition at one node per coefficient.
    fn check_wide(&self, rng: &mut ChaCha20Rng) {
        let degree = self.relation.degree();
        let mut core = self.core();
        let mut tables = self.relation.leaves.clone();
        let mut claim = self.relation.claim();
        let mut bind = None;
        for round in 0..core.num_rounds() {
            let message = core.prove_round(bind, round, claim).unwrap();
            assert!(message.coefficients().len() <= degree + 1);
            for node in (0..=degree).map(|raw| F128::from_raw(raw as u128)) {
                let at_node = tables.iter().map(|table| bound(table, node)).collect();
                assert_eq!(message.evaluate(node), Relation::product(at_node).claim());
            }
            let r = F128::random(rng);
            claim = message.evaluate(r);
            tables = tables.iter().map(|table| bound(table, r)).collect();
            bind = Some(r);
        }
        core.finish_rounds(bind.unwrap()).unwrap();
        check_final_values(&core, &tables.concat());

        let batch = Batch::derived(&self.relation);
        let recording = batch
            .prove(&mut [&mut self.core()], &mut [], &mut SequentialRounds)
            .unwrap();
        batch.check_proof(&recording);
    }
}

fn check_final_values(core: &AddressProductCore, leaf_values: &[F128]) {
    let (weight, chunks) = core.final_values().unwrap();
    assert_eq!((weight, &chunks[..]), (leaf_values[0], &leaf_values[1..]));
}

/// `ChunkProductError` has no equality; its debug form names the variant and every field.
fn assert_rejected<T>(result: Result<T, ChunkProductError>, expected: ChunkProductError) {
    assert_eq!(
        format!("{:?}", result.err()),
        format!("{:?}", Some(expected))
    );
}

// keep: (c) the weight tables are the defining sums, including no terms and one cycle
#[test]
fn weight_tables_match_the_definition() {
    let mut rng = rng(0xc8_0001);
    for log_t in 0..=8 {
        for weight in [Weight::Dense, Weight::EqTerms] {
            for count in [0, 1, 2, 5] {
                let terms = terms(log_t, weight, count, &mut rng);
                assert_eq!(
                    combined_weight(log_t, &terms).unwrap(),
                    defining_weight(log_t, &terms, None)
                );
            }
        }
    }
    for log_t in [0, 1, 3, 6] {
        for source in [
            vec![ZERO; log_t],
            vec![ONE; log_t],
            alternating(log_t),
            point(log_t, &mut rng),
        ] {
            let points = [source, point(log_t, &mut rng), vec![ONE; log_t]];
            let single = |term| std::array::from_fn(|index| if index == term { ONE } else { ZERO });
            let random = std::array::from_fn(|_| F128::random(&mut rng));
            for coefficients in (0..5).map(single).chain([[ZERO; 5], [ONE; 5], random]) {
                let terms = recipe(points.clone(), coefficients);
                let expected = defining_weight(log_t, &terms, None);
                assert_eq!(bytecode_weight(log_t, terms).unwrap(), expected);
            }
        }
    }
}

// keep: (c) a successor term at a Boolean point p selects f[p + 1] and does not wrap
#[test]
fn successor_term_selects_the_next_cycle() {
    let values = [11, 13, 17, 19, 23, 29, 31, 37].map(F128::from_raw);
    for (point, selected) in [
        ([ZERO, ZERO, ZERO], F128::from_raw(13)),
        ([ONE, ONE, ZERO], F128::from_raw(23)),
        ([ONE, ONE, ONE], ZERO),
    ] {
        let weight = combined_weight(3, &[next_term(ONE, point.to_vec())]).unwrap();
        let sum: F128 = weight.iter().zip(values).map(|(&w, f)| w * f).sum();
        assert_eq!(sum, selected);
        assert_eq!(weight[0], ZERO);
    }
}

// keep: (c) every column count, top width and specialized term count
#[test]
fn products_match_the_definition() {
    let mut rng = rng(0xc8_0002);
    for log_t in 3..=8 {
        for d in 1..=8 {
            for top_bits in 1..=4 {
                for (weight, count) in [
                    (Weight::Dense, 1),
                    (Weight::Dense, 2),
                    (Weight::Dense, 5),
                    (Weight::EqTerms, 1),
                    (Weight::EqTerms, 2),
                ] {
                    let group = uniform(log_t, &widths(d, top_bits), &mut rng);
                    let terms = terms(log_t, weight, count, &mut rng);
                    Case::random(group, weight, terms, &mut rng).check(&mut rng);
                }
            }
        }
    }
}

// keep: (c) one and two rounds with zero weights, and term counts that use the shared scratch
#[test]
fn small_domains_and_general_term_counts_match_the_definition() {
    let mut rng = rng(0xc8_0008);
    for log_t in [1, 2] {
        for d in [1, 2] {
            for weight in [Weight::Dense, Weight::EqTerms] {
                for zeros in 0..=2 {
                    let mut terms = terms(log_t, weight, 2, &mut rng);
                    for term in &mut terms[..zeros] {
                        let (ChunkWeightTerm::Eq { coefficient, .. }
                        | ChunkWeightTerm::Next { coefficient, .. }) = term;
                        *coefficient = ZERO;
                    }
                    let group = uniform(log_t, &widths(d, 1), &mut rng);
                    Case::random(group, weight, terms, &mut rng).check(&mut rng);
                }
            }
        }
    }
    for (log_t, d, count) in [
        (8, 1, 3),
        (8, 1, 4),
        (8, 1, 6),
        (8, 5, 3),
        (8, 5, 4),
        (8, 5, 6),
        (8, 8, 3),
        (3, 2, 2000),
    ] {
        let group = uniform(log_t, &widths(d, 2), &mut rng);
        let terms = terms(log_t, Weight::EqTerms, count, &mut rng);
        Case::random(group, Weight::EqTerms, terms, &mut rng).check(&mut rng);
    }
}

// keep: (c) columns of width zero select the linear and quadratic shortcuts of each pair
#[test]
fn constant_columns_match_the_definition() {
    let mut rng = rng(0xc8_0012);
    for d in 1..=8 {
        let one_constant = (0..d).map(|constant| {
            let mut widths = widths(d, 2);
            widths[constant] = 0;
            widths
        });
        let mut upper_constant = vec![0; d];
        upper_constant[0] = 4;
        for widths in one_constant.chain([upper_constant, vec![0; d]]) {
            for weight in [Weight::Dense, Weight::EqTerms] {
                for count in [1, 2, 5] {
                    let group = uniform(8, &widths, &mut rng);
                    let terms = terms(8, weight, count, &mut rng);
                    Case::random(group, weight, terms, &mut rng).check(&mut rng);
                }
            }
        }
    }
}

// keep: (c) zero rows, then runs of equal upper digits that start, change within a pair and end
#[test]
fn digit_runs_match_the_definition() {
    let mut rng = rng(0xc8_0013);
    let group = digits(7, &[4, 4, 2], |column, cycle| match (column, cycle) {
        (_, ..32) => 0,
        (0, _) => rng.next_u64() as usize,
        (1, _) => [3, cycle][(cycle >> 4) & 1],
        (_, ..64) => 1,
        (_, ..96) => cycle & 1,
        _ => 2,
    });
    // `eq(2, 0) = 3`, so the product of a run's lookups is not one.
    let points: Vec<_> = [4, 4, 2].map(|width| vec![F128::from_raw(2); width]).into();
    for weight in [Weight::Dense, Weight::EqTerms] {
        let terms = terms(7, weight, 2, &mut rng);
        Case::new(group.clone(), points.clone(), weight, terms).check(&mut rng);
    }
}

// keep: (c) an equality prefix that vanishes after the third bind, at a singular endpoint
#[test]
fn vanishing_prefix_matches_the_definition() {
    let mut rng = rng(0xc8_0009);
    let first = [F128::from_raw(2), ZERO, ONE, ZERO];
    let challenges = [4, 8, 0, 14].map(F128::from_raw);
    assert_eq!(ONE + first[2] + challenges[2], ZERO);
    for (widths, count) in [(vec![4, 2], 3), (vec![4, 0, 0], 2)] {
        let mut terms = terms(4, Weight::EqTerms, count, &mut rng);
        terms[0] = eq_term(ONE, first.to_vec());
        let group = uniform(4, &widths, &mut rng);
        let case = Case::random(group, Weight::EqTerms, terms, &mut rng);
        case.check_run(&case.relation.run(&challenges));
    }
}

// keep: (c) several cycle chunks and cache tiles, and a constant suffix that starts inside a chunk
#[test]
fn chunked_domains_match_the_definition_on_each_pool() {
    const PREFIX: usize = (1 << 12) + 35;
    let mut rng = rng(0xc8_0015);
    for (log_t, widths, weight, count, suffix) in [
        (17, widths(2, 2), Weight::EqTerms, 3, false),
        (14, widths(2, 1), Weight::Dense, 2, false),
        (14, widths(5, 4), Weight::Dense, 5, false),
        (14, widths(1, 2), Weight::EqTerms, 1, true),
        (14, widths(6, 2), Weight::EqTerms, 2, true),
        (14, widths(4, 2), Weight::EqTerms, 3, true),
        (14, widths(1, 2), Weight::Bytecode(None), 5, true),
        (14, widths(5, 2), Weight::Bytecode(None), 5, true),
    ] {
        let last = (widths.len() - 1, PREFIX - 1);
        let group = digits(log_t, &widths, |column, cycle| {
            if suffix && cycle >= PREFIX {
                1
            } else if suffix && (column, cycle) == last {
                0
            } else {
                rng.next_u64() as usize
            }
        });
        let terms = terms(log_t, weight, count, &mut rng);
        let case = Case::random(group, weight, terms, &mut rng);
        let run = case.relation.run(&point(log_t, &mut rng));
        for threads in POOLS {
            on_pool(threads, || case.check_run(&run));
        }
    }
}

// keep: (c) capture reads no cycle at T = 2 and one at T = 4
#[test]
fn bytecode_requests_match_the_definition() {
    let mut rng = rng(0xbc_0901);
    for (log_t, widths) in [
        (1, widths(1, 1)),
        (1, widths(2, 1)),
        (2, widths(2, 1)),
        (3, widths(2, 1)),
        (6, widths(2, 1)),
        (3, widths(3, 2)),
        (4, widths(5, 3)),
        (5, widths(5, 4)),
        (7, widths(2, 4)),
    ] {
        for source in [
            vec![ZERO; log_t],
            vec![ONE; log_t],
            alternating(log_t),
            point(log_t, &mut rng),
        ] {
            let random = std::array::from_fn(|_| F128::random(&mut rng));
            for coefficients in [[ZERO; 5], [ONE; 5], random] {
                for capture in [None, Some(ZERO), Some(ONE), Some(F128::random(&mut rng))] {
                    let points = [
                        source.clone(),
                        point(log_t, &mut rng),
                        point(log_t, &mut rng),
                    ];
                    let terms = recipe(points, coefficients).to_vec();
                    let group = uniform(log_t, &widths, &mut rng);
                    Case::random(group, Weight::Bytecode(capture), terms, &mut rng).check(&mut rng);
                }
            }
        }
    }
}

// keep: (c) nine columns through the layout's bound, at bytecode and canonical RAM widths
#[test]
fn wide_products_match_the_definition() {
    let mut rng = rng(0xbc_1200);
    let ram = (9..=MAX_CHUNKS)
        .map(|d| (26, d))
        .chain([(MAX_LOG_K_RAM, MAX_CHUNKS)])
        .map(|(log_k_ram, d)| {
            let max_log_bytecode = Configuration::RV64I.max_log_bytecode();
            let base = Layout::new(max_log_bytecode, log_k_ram, 0).unwrap();
            let bytecode_chunks = base.bytecode_ra().len();
            let layout = base.with_read_address_counts(bytecode_chunks, d).unwrap();
            let chunks = layout.ram_ra().iter();
            chunks.map(|chunk| usize::from(chunk.bits())).collect()
        });
    for widths in [9, 10, MAX_CHUNKS]
        .map(|d| vec![2; d])
        .into_iter()
        .chain(ram)
    {
        for log_t in [1, 5] {
            for weight in [
                Weight::Dense,
                Weight::EqTerms,
                Weight::Bytecode(None),
                Weight::Bytecode(Some(F128::from_raw(19))),
            ] {
                let group = uniform(log_t, &widths, &mut rng);
                let terms = terms(log_t, weight, 2, &mut rng);
                Case::random(group, weight, terms, &mut rng).check_wide(&mut rng);
            }
        }
    }
}

// keep: (c) one cycle has no rounds; its values are the weight and the lookups at digit zero
#[test]
fn one_cycle_has_literal_final_values() {
    let coefficients = [1, 2, 4, 8, 16].map(F128::from_raw);
    let bytecode = BytecodeWeightPlan::new(0, recipe([vec![], vec![], vec![]], coefficients));
    for (d, weight, value) in [
        (1, ChunkWeight::Dense(vec![F128::from_raw(7)]), 7),
        (MAX_CHUNKS, ChunkWeight::Dense(vec![F128::from_raw(29)]), 29),
        // The successor term does not reach cycle zero.
        (2, ChunkWeight::Bytecode(bytecode.unwrap()), 15),
    ] {
        let group = digits(0, &vec![2; d], |_, _| 0);
        let points = vec![vec![F128::from_raw(2), F128::from_raw(4)]; d];
        let core = AddressProductCore::new(group, points, weight).unwrap();
        assert_eq!(core.num_rounds(), 0);
        assert_eq!(
            core.final_values().unwrap(),
            (F128::from_raw(value), vec![F128::from_raw(15); d])
        );
    }
}

// keep: (e) the batch refuses a false term claim, at a round check or on its proof
#[test]
fn changed_term_claim_is_rejected() {
    let mut rng = rng(0xc8_0004);
    for d in 1..=8 {
        for count in [1, 2] {
            let terms = (0..count)
                .map(|_| eq_term(F128::random(&mut rng), point(8, &mut rng)))
                .collect();
            let group = uniform(8, &widths(d, 4), &mut rng);
            let mut case = Case::random(group, Weight::EqTerms, terms, &mut rng);
            let ChunkWeight::EqTerms(terms) = &mut case.weight else {
                panic!("equality terms")
            };
            terms[0].claim += ONE;
            Batch::check_claim_rejected(&case.relation, ONE, &mut case.core());
        }
    }
}

// keep: (e) each geometry fault names its column, term and sizes
#[test]
fn malformed_requests_are_rejected() {
    let dense = |cycles| ChunkWeight::Dense(vec![ONE; cycles]);
    let eq_terms = |coordinates| {
        ChunkWeight::EqTerms(vec![EqTerm {
            coefficient: ONE,
            point: vec![ONE; coordinates],
            claim: ZERO,
        }])
    };
    let bytecode = |log_t| {
        let recipe = recipe(std::array::from_fn(|_| vec![ONE; log_t]), [ONE; 5]);
        ChunkWeight::Bytecode(BytecodeWeightPlan::new(log_t, recipe).unwrap())
    };
    let group = |log_t, width, d| digits(log_t, &vec![width; d], |_, _| 0);
    let point_count = |expected, actual| ChunkProductError::PointCount { expected, actual };
    let point_length = |expected, actual| ChunkProductError::PointLength {
        column: 0,
        expected,
        actual,
    };
    let weight_length = |expected, actual| ChunkProductError::WeightLength { expected, actual };
    let bytecode_cycles = |expected, actual| ChunkProductError::BytecodeCycles { expected, actual };
    let term_point = || ChunkProductError::TermPoint {
        term: 0,
        expected: 3,
        actual: 4,
    };
    for (group, points, coordinates, weight, expected) in [
        (
            group(3, 4, 0),
            0,
            4,
            dense(8),
            ChunkProductError::Columns { columns: 0 },
        ),
        (group(3, 4, 2), 1, 4, dense(8), point_count(2, 1)),
        (group(3, 4, 1), 1, 3, dense(8), point_length(4, 3)),
        (group(3, 4, 1), 1, 4, dense(4), weight_length(8, 4)),
        (group(3, 4, 1), 1, 4, eq_terms(4), term_point()),
        (
            group(0, 4, 1),
            1,
            4,
            eq_terms(0),
            ChunkProductError::Round(RoundError::EmptyPoint),
        ),
        (group(3, 4, 1), 1, 4, bytecode(1), bytecode_cycles(8, 2)),
        // The chunk points are checked before the request's cycles.
        (group(3, 4, 1), 1, 3, bytecode(1), point_length(4, 3)),
        (
            group(2, 2, MAX_CHUNKS + 1),
            MAX_CHUNKS + 1,
            2,
            dense(4),
            ChunkProductError::AddressColumns {
                columns: MAX_CHUNKS + 1,
            },
        ),
        (group(2, 2, 10), 9, 2, dense(4), point_count(10, 9)),
        (group(2, 2, 10), 10, 1, dense(4), point_length(2, 1)),
        (group(2, 2, 10), 10, 2, dense(3), weight_length(4, 3)),
        (group(2, 2, 10), 10, 2, bytecode(1), bytecode_cycles(4, 2)),
    ] {
        let points = vec![vec![ONE; coordinates]; points];
        assert_rejected(AddressProductCore::new(group, points, weight), expected);
    }
    assert_rejected(
        ChunkProductCore::new(group(3, 4, 9), vec![vec![ONE; 4]; 9], dense(8)),
        ChunkProductError::Columns { columns: 9 },
    );
    assert_rejected(
        combined_weight(3, &[eq_term(ONE, vec![ONE; 4])]),
        term_point(),
    );
    for log_t in [usize::BITS as usize, usize::BITS as usize - 5] {
        assert_rejected(
            combined_weight(log_t, &[]),
            ChunkProductError::LogSize { log_t },
        );
    }
}

// keep: (e) the bytecode recipe's term kinds, entry point, successor point and dimensions
#[test]
fn malformed_bytecode_recipes_are_rejected() {
    let valid = recipe(
        [vec![ONE; 3], vec![F128::from_raw(7); 3], vec![ZERO; 3]],
        [ONE; 5],
    );
    let with = |index: usize, term| {
        let mut terms = valid.clone();
        terms[index] = term;
        terms
    };
    let kind = |term| ChunkProductError::BytecodeTermKind { term };
    let mut swapped = valid.clone();
    swapped.swap(0, 4);
    for (terms, expected) in (0..4)
        .map(|term| (with(term, next_term(ONE, vec![ONE; 3])), kind(term)))
        .chain([
            (with(4, eq_term(ONE, vec![ONE; 3])), kind(4)),
            (swapped, kind(0)),
            (
                with(3, eq_term(ZERO, vec![ONE; 3])),
                ChunkProductError::BytecodeEntryPoint,
            ),
            (
                with(4, next_term(ZERO, vec![ZERO; 3])),
                ChunkProductError::BytecodeNextPoint,
            ),
        ])
    {
        assert_rejected(bytecode_weight(3, terms), expected);
    }
    for term in 0..5 {
        let mut terms = valid.clone();
        let (ChunkWeightTerm::Eq { point, .. } | ChunkWeightTerm::Next { point, .. }) =
            &mut terms[term];
        point.truncate(2);
        let expected = ChunkProductError::TermPoint {
            term,
            expected: 3,
            actual: 2,
        };
        assert_rejected(bytecode_weight(3, terms), expected);
    }
    let log_t = usize::BITS as usize;
    assert_rejected(
        bytecode_weight(log_t, valid),
        ChunkProductError::LogSize { log_t },
    );
}

// keep: (a) rounds run in order and final values need the last bind
#[test]
fn rounds_out_of_order_are_rejected() {
    let mut rng = rng(0xc8_0017);
    for weight in [Weight::Dense, Weight::EqTerms] {
        let terms = terms(3, weight, 1, &mut rng);
        let group = uniform(3, &[4], &mut rng);
        let mut core = Case::random(group, weight, terms, &mut rng).core();
        assert_rejected(core.final_values(), ChunkProductError::Unfinished);
        assert!(core.prove_round(None, 1, ZERO).is_err());
        assert!(core.prove_round(Some(ONE), 0, ZERO).is_err());
        assert!(core.finish_rounds(ONE).is_err());
    }
}
