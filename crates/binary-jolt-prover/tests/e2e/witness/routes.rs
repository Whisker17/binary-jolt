//! The five routers over the one-lane domain: the routing
//! identity against `LaneWitness`, the column weights against `A`, `B′`, `C″`, and the
//! acceptance "Router claim" at `log T = 6`.
use crate::support::{self, narrow, PROGRAMS};
use binary_jolt_arith::column::CONTROL_RESIDUAL;
use binary_jolt_arith::decode::RdWriteSource;
use binary_jolt_arith::{
    routed_columns, BaseWords, BitsRow, BytecodeRow, Configuration, KindSelector, LaneWitness,
    Layout, Variant, LANE_ROWS,
};
use binary_jolt_kernels::router::short::RouterShortCore;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::optimized::routers::router_shapes;
use binary_jolt_prover::plane::{BinaryJoltWitness, CycleWords};
use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::points::{eq_index, equality_table};
use binary_jolt_verifier::public::routes::lane::LaneWeights;
use binary_jolt_verifier::public::routes::{RouteTensors, ROUTERS, SHORT_VARIABLES};
use binary_jolt_verifier::stages::router::slots::RouterShortLane;
use jolt_field::{Zero, F128};
use jolt_sumcheck::ProveRounds;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::sync::Arc;

pub(super) fn bit(bits: &BitsRow, column: usize) -> bool {
    (bits[column / 64] >> (column % 64)) & 1 != 0
}
pub(super) fn point(rng: &mut StdRng, size: usize) -> Vec<F128> {
    (0..size).map(|_| F128::from_raw(rng.gen())).collect()
}

/// Source bit `index` of `router` on one cycle, as the routers' source lists define it.
pub(super) fn source(
    router: Router,
    layout: &Layout,
    row: &BytecodeRow,
    bits: &BitsRow,
    words: &CycleWords,
    index: usize,
    captures: (u64, u64),
) -> bool {
    let word = match router {
        Router::Variant => {
            // `Bits` column `y` at `512 + y`, the constant at 768.
            if (576..768).contains(&index) {
                let y = index - 512;
                return layout.variant_columns().contains(&y) && bit(bits, y);
            }
            if index == 768 {
                return true;
            }
            if layout.configuration().zicclsm() && matches!(index, 832 | 896) {
                return false;
            }
            match index / 64 {
                0 => words.rs1_value,
                1 => words.rs2_value,
                2 => words.rd_pre_value,
                3 => row.imm,
                4 => row.fall_through_pc,
                5 => row.pc_plus_imm,
                6 => row.pc,
                7 => words.next_pc,
                8 => layout.inc(bits),
                13 => captures.0,
                14 => captures.1,
                _ => 0,
            }
        }
        Router::Shift => words.rs2_value,
        Router::Memory => match index / 64 {
            0 => words.ram_read_value,
            1 => words.rd_pre_value,
            2 => layout.inc(bits),
            3 => row.pc_plus_imm,
            _ => 0,
        },
        Router::Compare => match index / 64 {
            0 => words.rs1_value,
            1 => words.rs2_value,
            2 => row.imm,
            3 => 1,
            _ => 0,
        },
        Router::Branch => {
            if index < 64 {
                row.fall_through_pc
            } else {
                row.pc_plus_imm
            }
        }
    };
    (word >> (index % 64)) & 1 != 0
}

/// Selector `index` of `router` on one cycle.
pub(super) fn selector(
    router: Router,
    layout: &Layout,
    variant: Variant,
    bits: &BitsRow,
    index: usize,
) -> bool {
    let low = layout.pos_ra()[0].full(bits);
    let high = layout.pos_ra()[1].full(bits);
    match router {
        Router::Variant => layout.configuration().selector(variant) == Some(index),
        Router::Shift => {
            variant
                .shift()
                .is_some_and(|s| index >> 6 == s.kind.index())
                && (low >> (index & 7)) & 1 != 0
                && (high >> ((index >> 3) & 7)) & 1 != 0
        }
        Router::Memory => {
            layout
                .configuration()
                .kind_digit(variant, KindSelector::Access)
                .is_some_and(|kind| index >> 3 == kind)
                && (low >> (index & 7)) & 1 != 0
        }
        Router::Compare => {
            variant.key_kind().is_some_and(|k| index >> 6 == k.index())
                && (low >> (index & 7)) & 1 != 0
                && (high >> ((index >> 3) & 7)) & 1 != 0
        }
        Router::Branch => variant.branch().is_some() && bit(bits, layout.should_branch()),
    }
}

/// `Z[c, j] + [c = 1] = Σ_r Σ_{s,h} Route_r[c, s, h]·Source_r[s, j]·Select_r[h, j]` on
/// every routed lane column, for every variant of every configuration, at every `Pos`.
// keep: (c) the route tensors reproduce the lane witness bit for bit
#[test]
fn lane_routes_reproduce_the_lane_witness_on_random_cycles() {
    let mut rng = StdRng::seed_from_u64(0x6c61_6e65);
    for configuration in Configuration::ALL {
        for (b, a) in [(4, 5), (20, 20)] {
            let layout = Layout::new_with_configuration(b, a, 1 << 31, configuration).unwrap();
            let routes = RouteTensors::lane(&layout, configuration.zicclsm()).unwrap();
            // Each router's entries bucketed by selector, so a cycle visits only its
            // selected buckets.
            let buckets: Vec<Vec<Vec<_>>> = ROUTERS
                .into_iter()
                .map(|r| {
                    let entries = routes.entries(r).unwrap();
                    let selectors = entries.iter().map(|e| e.selector + 1).max().unwrap_or(1);
                    let mut buckets = vec![Vec::new(); selectors];
                    for entry in entries {
                        buckets[entry.selector].push(entry);
                    }
                    buckets
                })
                .collect();
            let mut routed = [false; 512];
            for c in routed_columns() {
                routed[c] = true;
            }
            let variants: Vec<_> = configuration.variants().collect();
            for j in 0..variants.len() * 64 + 500 {
                let variant = variants[j % variants.len()];
                let row = BytecodeRow {
                    variant: Some(variant),
                    exit: configuration.ap() && rng.gen(),
                    pc: rng.gen(),
                    imm: rng.gen(),
                    fall_through_pc: rng.gen(),
                    pc_plus_imm: rng.gen(),
                    ..BytecodeRow::default()
                };
                let mut bits = rng.gen::<BitsRow>();
                layout
                    .write_bytecode_index(&mut bits, rng.gen_range(0..1_u64 << b))
                    .unwrap();
                layout
                    .write_ram_index(&mut bits, rng.gen_range(0..1_u64 << a))
                    .unwrap();
                let pos = if j < variants.len() * 64 {
                    (j / variants.len()) as u8
                } else {
                    rng.gen_range(0..64)
                };
                layout.write_pos(&mut bits, pos).unwrap();
                let words = CycleWords {
                    rs1_value: rng.gen(),
                    rs2_value: rng.gen(),
                    rd_pre_value: rng.gen(),
                    ram_read_value: rng.gen(),
                    next_pc: rng.gen(),
                };
                let base = BaseWords {
                    prev_address: rng.gen(),
                    prev_ft2: rng.gen(),
                    ..words.base_words(variant.is_store(), layout.inc(&bits))
                };
                let expanded = variant.rd_write_sources().fold(0, |value, term| {
                    value
                        ^ match term {
                            RdWriteSource::RdPreValue => words.rd_pre_value,
                            RdWriteSource::Inc => layout.inc(&bits),
                        }
                });
                assert_eq!(expanded, base.rd_write_value);
                let expected = LaneWitness::compute(&layout, &row, &base, &bits);
                let mut actual = [false; 512];
                for (r, buckets) in ROUTERS.into_iter().zip(&buckets) {
                    for (h, entries) in buckets.iter().enumerate() {
                        let selected = selector(r, &layout, variant, &bits, h);
                        if selected ^ (r == Router::Branch && row.exit) {
                            for entry in entries {
                                actual[entry.column] ^= source(
                                    r,
                                    &layout,
                                    &row,
                                    &bits,
                                    &words,
                                    entry.source,
                                    (base.prev_address, base.prev_ft2),
                                );
                            }
                        }
                    }
                }
                for c in routed_columns() {
                    assert_eq!(
                        actual[c],
                        expected.bit(c).unwrap() ^ (c == CONTROL_RESIDUAL),
                        "{configuration} layout {b},{a}, {variant:?}, pos {pos}, column {c}"
                    );
                }
                assert!(
                    (0..512).all(|c| routed[c] || !actual[c]),
                    "{configuration} {variant:?}: a route writes an unrouted column"
                );
            }
        }
    }
}

pub(super) fn fetched(witness: &BinaryJoltWitness, cycle: usize) -> &BytecodeRow {
    &witness.bytecode().rows()[witness.layout().bytecode_index(&witness.bits()[cycle]) as usize]
}

/// The lane witness of every cycle of a fixture.
fn lane_witnesses(witness: &BinaryJoltWitness) -> Vec<LaneWitness> {
    (0..witness.bits().len())
        .map(|j| {
            let (row, bits) = (fetched(witness, j), &witness.bits()[j]);
            let base = witness
                .cycle_words(j)
                .unwrap()
                .base_words(row.variant.unwrap().is_store(), witness.layout().inc(bits));
            LaneWitness::compute(witness.layout(), row, &base, bits)
        })
        .collect()
}

/// `A(ρ_1, r_1)`, `B′(ρ_1, r_1)`, `C″(ρ_1, r_1)` by direct summation over rows and cycles.
pub(super) fn lane_claims(witness: &BinaryJoltWitness, rho_1: &[F128], r_1: &[F128]) -> [F128; 3] {
    let rows = equality_table(rho_1).unwrap();
    let mut claims = [F128::zero(); 3];
    for (z, cycle) in lane_witnesses(witness)
        .iter()
        .zip(equality_table(r_1).unwrap())
    {
        let values = z.lane_values();
        for (i, row) in rows.iter().enumerate() {
            for (claim, value) in claims.iter_mut().zip(values.row(i).unwrap()) {
                *claim += cycle * *row * value;
            }
        }
    }
    claims
}

/// `Σ_c w(c)·z[c]` against `Σ_i eq(ρ_1, i)·(c.LaneA·A_i + c.LaneB·B′_i + C″_i)`.
fn assert_weights_contract_the_lane(
    weights: &LaneWeights<F128>,
    [lane_a, lane_b]: [F128; 2],
    z: &LaneWitness,
    context: &str,
) {
    let columns = weights.columns().unwrap();
    let contracted: F128 = (0..LaneWitness::COLUMNS)
        .filter(|&c| z.bit(c).unwrap())
        .map(|c| columns[c])
        .sum();
    let rows = equality_table(weights.rho_1()).unwrap();
    let values = z.lane_values();
    let combined: F128 = (0..LANE_ROWS)
        .map(|i| {
            let [a, b, c] = values.row(i).unwrap();
            rows[i] * (lane_a * a + lane_b * b + c)
        })
        .sum();
    assert_eq!(contracted, combined, "{context}");
}

// keep: (c) the column weights contract any lane to the outer combination
#[test]
fn lane_weights_contract_honest_and_mutated_witnesses_to_the_outer_combination() {
    let mut rng = StdRng::seed_from_u64(0x7765_6967);
    for program in PROGRAMS {
        let (_, _, witness) = support::program_fixture(program, 6);
        let lanes = [F128::from_raw(rng.gen()), F128::from_raw(rng.gen())];
        let weights = LaneWeights::new(&point(&mut rng, 6), lanes[0], lanes[1]).unwrap();
        for (j, z) in lane_witnesses(&witness).into_iter().enumerate() {
            assert!(z.lane_values().holds(), "{} cycle {j}", program.name());
            assert_weights_contract_the_lane(&weights, lanes, &z, "honest");
            for _ in 0..4 {
                let mut mutated = z;
                let c = rng.gen_range(0..LaneWitness::COLUMNS);
                mutated.0[c / 64] ^= 1 << (c % 64);
                assert_weights_contract_the_lane(&weights, lanes, &mutated, "mutated");
            }
        }
        let random = LaneWitness(rng.gen());
        assert_weights_contract_the_lane(&weights, lanes, &random, "random");
    }
}

/// The acceptance "Router claim" at `log T = 6`: the input claim equals
/// `Σ_c w(c)·(Z(c, r_1) + [c = 1])` by direct summation, the short core's sum-check
/// over the lane weights starts from it, and its final claim is
/// `Σ_r RouteWeight(r)·fold_r` with the verifier's `RouteWeight`.
// keep: (c) the short core's claims match direct summation over the lane
#[test]
fn router_claim_holds_at_log_t_six_on_every_program() {
    let mut rng = StdRng::seed_from_u64(0x0063_6c61_696d);
    for program in PROGRAMS {
        let (_, _, witness) = support::program_fixture(program, 6);
        let layout = witness.layout();
        let z = lane_witnesses(&witness);
        assert_eq!(z.len(), 64);
        let rho_1 = point(&mut rng, 6);
        let r_1 = point(&mut rng, 6);
        let (lane_a, lane_b) = (F128::from_raw(rng.gen()), F128::from_raw(rng.gen()));
        let weights = LaneWeights::new(&rho_1, lane_a, lane_b).unwrap();
        let cycles = equality_table(&r_1).unwrap();
        let [az, bz, cz] = lane_claims(&witness, &rho_1, &r_1);
        let input = weights.input_claim(az, bz, cz).unwrap();
        assert_eq!(
            weights.control_one().unwrap(),
            binary_jolt_arith::theta_power(4) * eq_index(&rho_1, 1).unwrap()
        );
        let routed: F128 = routed_columns()
            .map(|c| {
                let column: F128 = z
                    .iter()
                    .zip(&cycles)
                    .filter(|(z, _)| z.bit(c).unwrap())
                    .map(|(_, eq)| *eq)
                    .sum();
                let one = if c == CONTROL_RESIDUAL {
                    F128::from_raw(1)
                } else {
                    F128::zero()
                };
                weights.column(c).unwrap() * (column + one)
            })
            .sum();
        assert_eq!(input, routed, "{} direct summation", program.name());

        // RouterShort over the lane weights, from the shared folds at r_1.
        let routes = Arc::new(RouteTensors::lane(layout, false).unwrap());
        let shapes = router_shapes(&TraceLayout::new(layout), layout, &routes).unwrap();
        let mut session = BinaryProofState::for_witness(narrow(&witness)).unwrap();
        session
            .share_fold(narrow(&witness).plane_view(), &r_1)
            .unwrap();
        let folds = session.take_fold(&r_1).unwrap().folds;
        let mut core =
            RouterShortCore::with_output_weights(&shapes, &weights.columns().unwrap(), folds)
                .unwrap();
        assert_eq!(core.input_claim(), input, "{} core input", program.name());

        let relation =
            RouterShortLane::new(rho_1.clone(), r_1.clone(), Arc::clone(&routes), layout).unwrap();
        let mut claim = input;
        let mut x = Vec::with_capacity(SHORT_VARIABLES);
        for round in 0..SHORT_VARIABLES {
            let bind = x.last().copied();
            let message = core.prove_round(bind, round, claim).unwrap();
            let challenge = F128::from_raw(rng.gen());
            claim = message.evaluate(challenge);
            x.push(challenge);
        }
        core.finish_rounds(x[SHORT_VARIABLES - 1]).unwrap();
        let finals = core.final_values().unwrap();
        let mut folded = F128::zero();
        for (router, (fold, weight)) in ROUTERS.into_iter().zip(finals) {
            let route_weight = relation.route_weight(lane_a, lane_b, router, &x).unwrap();
            assert_eq!(weight, route_weight, "{} {router:?}", program.name());
            folded += route_weight * fold;
        }
        assert_eq!(folded, claim, "{} final claim", program.name());
    }
}
