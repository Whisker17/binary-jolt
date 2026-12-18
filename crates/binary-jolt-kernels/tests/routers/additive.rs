use binary_jolt_kernels::round::coefficients_from_nodes;
use binary_jolt_kernels::router::cycle::{
    AdditiveColumn, RouterAdditive, RouterCycleRecipe, RouterRoundPlan,
};
use binary_jolt_kernels::router::shape::{synthetic_router_shapes, RouterError, RouterShape};
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_kernels::synth::SyntheticTrace;
use jolt_field::F128;

use super::fixtures::{
    all_slots, check_group, cycle_point, inputs, synthetic, weighted_message, zero_claims, Instance,
};
use crate::support::proof::trimmed;
use crate::support::relation::{Relation, Run};
use crate::support::{bound, equality, point, rng, ONE, ZERO};

/// Zero and one equality coordinates, in the order the first two rounds bind them.
const SINGULAR: &[F128] = &[ONE, ZERO];

fn column(flags: &[bool], scale: F128) -> Vec<F128> {
    let entry = |&flag: &bool| if flag { scale } else { ZERO };
    flags.iter().map(entry).collect()
}

/// `member` with `flags` added to its selector: `eq·source·(Π factors + flags)`.
fn with_flags(member: &Relation, flags: &[bool]) -> Relation {
    let degree = member.leaves.len();
    let mut leaves = member.leaves.clone();
    leaves.push(column(flags, ONE));
    Relation::new(leaves, degree, move |values| {
        let factors: F128 = values[2..degree].iter().copied().product();
        values[0] * values[1] * (factors + values[degree])
    })
}

/// `runs` with `run` at `slot`.
fn replacing<'a>(runs: &'a [Run], slot: usize, run: &'a Run) -> Vec<&'a Run> {
    let mut runs: Vec<_> = runs.iter().collect();
    runs[slot] = run;
    runs
}

/// The shape filling the branch role, the only one whose column folds.
fn branch_shape(shapes: &[RouterShape]) -> usize {
    let members = zero_claims(&all_slots(shapes.len()));
    let plan = RouterRoundPlan::new(shapes, &[ZERO; 17], &members).unwrap();
    assert_eq!(plan.check_branch_fold(), Ok(()));
    plan.roles().sources()[4]
}

// keep: (c) an additive selector on any shape equals its definition in both passes, across lazy materialization
#[test]
fn additive_selector_matches_its_definition() {
    let mut rng = rng(1431);
    let shapes = synthetic_router_shapes().unwrap();
    for log_t in [1, 2, 3, 4, 5, 6, 8, 10] {
        let source = synthetic(log_t, 1 << log_t.saturating_sub(2), 1431 + log_t as u64);
        let x = point(17, &mut rng);
        let challenges = point(log_t, &mut rng);
        for prefix in [&[][..], SINGULAR] {
            let r_cycle = cycle_point(log_t, prefix, &mut rng);
            let instance = Instance::new(&source, &shapes, &r_cycle, &x);
            let runs = instance.runs(&challenges);
            for additive in 0..5 {
                let all = all_slots(5);
                let mut zeroed = all.clone();
                zeroed[additive].1 = ZERO;
                let without = |dropped: usize| -> Vec<_> {
                    let kept = all.iter().copied();
                    kept.filter(|&(slot, _)| slot != dropped).collect()
                };
                let selections: [(Vec<_>, _); 4] = [
                    (all.clone(), RouterCycleRecipe::Weighted),
                    (zeroed, RouterCycleRecipe::Weighted),
                    (without((additive + 1) % 5), RouterCycleRecipe::General),
                    (without(additive), RouterCycleRecipe::General),
                ];
                let by_row = |cycle| source.bytecode_index(cycle) % 3 == 1;
                for flags in [
                    vec![false; 1 << log_t],
                    vec![true; 1 << log_t],
                    (0..1 << log_t).map(by_row).collect(),
                ] {
                    let flagged = with_flags(&instance.definition.cycle[additive], &flags);
                    let flagged = flagged.run(&challenges);
                    let runs = replacing(&runs, additive, &flagged);
                    for (selection, recipe) in &selections {
                        let core = instance.core().0;
                        let mut core = core.with_additive(additive, flags.clone()).unwrap();
                        check_group(&mut core, selection, &runs);
                        assert_eq!(core.configured_recipe(), Ok(*recipe));
                    }
                }
            }
        }
    }
}

/// Flag `c` at bit `c mod 128` of word `c / 128`.
fn packed(flags: &[bool]) -> Vec<u128> {
    let word = |flags: &[bool]| {
        let bits = flags.iter().enumerate();
        bits.fold(0, |word, (bit, &flag)| word | (u128::from(flag) << bit))
    };
    flags.chunks(128).map(word).collect()
}

/// Alternating runs of three, the word-edge cycles alone, every flag, and none.
fn flag_patterns(cycles: usize) -> [Vec<bool>; 4] {
    let edges = [63, 64, 127, 128];
    [
        (0..cycles).map(|cycle| (cycle / 3) % 2 == 1).collect(),
        (0..cycles).map(|cycle| edges.contains(&cycle)).collect(),
        vec![true; cycles],
        vec![false; cycles],
    ]
}

// keep: (c) gathering packed flags equals binding the scaled column, across word edges
#[test]
fn packed_gather_equals_the_bound_column() {
    let mut rng = rng(1432);
    let mut challenges = point(4, &mut rng);
    challenges[1] = ZERO;
    challenges[2] = ONE;
    for scale in [ZERO, ONE, point(1, &mut rng)[0]] {
        for flags in flag_patterns(256) {
            let bits = packed(&flags);
            let mut column = column(&flags, scale);
            let additive = RouterAdditive {
                shape: 0,
                column: AdditiveColumn::Flags(flags),
                scale,
                inverse: ONE,
                active: true,
            };
            for binds in 0..=4 {
                if binds > 0 {
                    column = bound(&column, challenges[binds - 1]);
                }
                let weights = additive.weights(&challenges[..binds]);
                for (entry, &expected) in column.iter().enumerate() {
                    let gathered = RouterAdditive::gathered(&bits, &weights, entry);
                    assert_eq!(gathered, expected, "{binds} binds, entry {entry}");
                }
            }
        }
    }
}

// keep: (a) only the branch shape's column folds into the branch term
#[test]
fn branch_fold_admits_only_the_branch_shape() {
    let shapes = synthetic_router_shapes().unwrap();
    let members = zero_claims(&all_slots(5));
    let branch = branch_shape(&shapes);
    for shape in 0..5 {
        let plan = RouterRoundPlan::new(&shapes, &[ZERO; 17], &members).unwrap();
        let column = AdditiveColumn::Flags(vec![true; 8]);
        let expected = if shape == branch {
            Ok(())
        } else {
            Err(RouterError::AdditiveFold { shape, branch })
        };
        let plan = plan.with_additive(shape, column).unwrap();
        assert_eq!(plan.check_branch_fold(), expected, "shape {shape}");
    }
}

// keep: (a) the plan carries host and resident columns, and only a host column has flags to read
#[test]
fn plan_columns() {
    let shapes = synthetic_router_shapes().unwrap();
    let flags = vec![true, false, false, true, true, false, true, false];
    let host = AdditiveColumn::Flags(flags.clone());
    let resident = AdditiveColumn::Resident { cycles: 8 };
    let scale = F128::from_raw(3);
    for (column, scale, active, expected) in [
        (host.clone(), scale, true, Ok(flags.as_slice())),
        (resident, scale, true, Err(RouterError::ResidentAdditive)),
        (host, ZERO, false, Ok(flags.as_slice())),
    ] {
        let mut selection = all_slots(5);
        selection[1].1 = scale;
        let plan = RouterRoundPlan::new(&shapes, &[ZERO; 17], &zero_claims(&selection)).unwrap();
        let plan = plan.with_additive(1, column.clone()).unwrap();
        let additive = plan.additive().unwrap();
        assert_eq!(additive.column, column);
        assert_eq!(additive.scale, if active { scale } else { ONE });
        assert_eq!(additive.scale * additive.inverse, ONE);
        assert_eq!(additive.active, active);
        assert_eq!(additive.flags(), expected);
    }
}

/// The factors of each weighted role, as positions in `WeightedRoles::columns`.
const ROLE_FACTORS: [&[usize]; 5] = [&[0], &[1, 2, 3], &[1, 2, 4], &[1, 5], &[6, 7]];

/// Evaluates every round from the plan's numbers as a device does. It gathers the
/// column from packed flags for four binds and binds it densely after them.
fn check_host_evaluator(
    plan: &RouterRoundPlan,
    instance: &Instance<SyntheticTrace>,
    selection: &[(usize, F128)],
    runs: &[&Run],
) {
    let (source, roles) = (instance.trace.source(), plan.roles());
    let additive = plan.additive().unwrap();
    let challenges = &runs[0].challenges;
    let bits = packed(additive.flags().unwrap());
    let gather = |binds: usize| -> Vec<F128> {
        let weights = additive.weights(&challenges[..binds]);
        (0..source.cycles() >> binds)
            .map(|entry| RouterAdditive::gathered(&bits, &weights, entry))
            .collect()
    };
    let members = instance.definition.cycle.iter();
    let mut sources: Vec<_> = members.map(|member| member.leaves[1].clone()).collect();
    let factors = plan.tables().iter().zip(plan.columns());
    let mut selectors: Vec<Vec<F128>> = factors
        .map(|(table, &column)| {
            (0..source.cycles())
                .map(|cycle| {
                    source
                        .digit(column, cycle)
                        .map_or(ZERO, |digit| table[digit])
                })
                .collect()
        })
        .collect();
    let mut column = gather(0);
    let mut scalar = ONE;
    for (round, &challenge) in challenges.iter().enumerate() {
        let mut nodes = [ZERO; 5];
        for pair in 0..column.len() / 2 {
            let (low, high) = (2 * pair, 2 * pair + 1);
            let lines: Vec<_> = sources
                .iter()
                .map(|table| [table[low], table[low] + table[high]])
                .collect();
            let pairs: Vec<_> = selectors
                .iter()
                .map(|table| (table[low], table[high]))
                .collect();
            let values = roles.folded_nodes(&lines, &pairs, (column[low], column[high]));
            let weight = equality(&instance.r_cycle[round + 1..], pair);
            for (sum, value) in nodes.iter_mut().zip(values) {
                *sum += weight * value;
            }
        }
        let [at_zero, leading, at_two, at_three, at_one] = nodes;
        let quotient =
            coefficients_from_nodes(4, at_zero, leading, at_one, &[at_two, at_three]).unwrap();
        // The message is `scalar·(1 + r + X)` times the interpolated quotient.
        let constant = ONE + instance.r_cycle[round];
        let mut message = vec![ZERO; quotient.len() + 1];
        for (power, &coefficient) in quotient.iter().enumerate() {
            message[power] += scalar * constant * coefficient;
            message[power + 1] += scalar * coefficient;
        }
        assert_eq!(
            trimmed(&message),
            weighted_message(selection, runs, round),
            "round {round}"
        );
        scalar *= constant + challenge;
        for table in sources.iter_mut().chain(&mut selectors) {
            *table = bound(table, challenge);
        }
        column = if round < 4 {
            gather(round + 1)
        } else {
            bound(&column, challenge)
        };
    }
    for (role, factors) in ROLE_FACTORS.into_iter().enumerate() {
        let shape = roles.sources()[role];
        let factors = factors.iter().map(|&factor| roles.columns()[factor]);
        let mut selector: F128 = factors
            .map(|factor| selectors[factor][0] * plan.inverses()[factor])
            .product();
        if shape == additive.shape {
            selector += column[0] * additive.inverse;
        }
        assert_eq!(sources[shape][0] * selector * scalar, runs[shape].value);
    }
}

// keep: (c) a host evaluation of the folded branch and the CPU group both equal the definition
#[test]
fn folded_branch_rounds() {
    let mut rng = rng(1434);
    let shapes = synthetic_router_shapes().unwrap();
    let branch = branch_shape(&shapes);
    for log_t in [1, 4, 5, 6, 8] {
        let source = synthetic(log_t, 1 << log_t.saturating_sub(2), 1434 + log_t as u64);
        let x = point(17, &mut rng);
        let mut challenges = point(log_t, &mut rng);
        challenges[log_t - 1] = ONE;
        if log_t > 4 {
            challenges[4] = ZERO;
        }
        for prefix in [&[][..], SINGULAR] {
            let r_cycle = cycle_point(log_t, prefix, &mut rng);
            let instance = Instance::new(&source, &shapes, &r_cycle, &x);
            let runs = instance.runs(&challenges);
            for coefficient in [ZERO, ONE, point(1, &mut rng)[0]] {
                let mut selection = all_slots(5);
                selection[branch].1 = coefficient;
                for flags in flag_patterns(1 << log_t) {
                    let flagged = with_flags(&instance.definition.cycle[branch], &flags);
                    let flagged = flagged.run(&challenges);
                    let runs = replacing(&runs, branch, &flagged);
                    let core = instance.core().0;
                    let mut core = core.with_additive(branch, flags.clone()).unwrap();
                    check_group(&mut core, &selection, &runs);

                    let members = inputs(&selection, &runs);
                    let plan = RouterRoundPlan::new(&shapes, &x, &members)
                        .unwrap()
                        .with_additive(branch, AdditiveColumn::Flags(flags))
                        .unwrap();
                    plan.check_branch_fold().unwrap();
                    check_host_evaluator(&plan, &instance, &selection, &runs);
                }
            }
        }
    }
}
