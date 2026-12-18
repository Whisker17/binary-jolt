//! Router folds from the optimized CPU proof state, evaluated at each router's
//! restriction of a seeded short point.
//!
//! A record names its program and `log_T` only: the committed rows it folds are those of the
//! program's run at that exponent in `runs/<program>.json`.

use binary_jolt_prover::state::BinaryProofState;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::public::routes::{ROUTERS, SHORT_VARIABLES};
use jolt_field::{Zero, F128};
use jolt_poly::Polynomial;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};

use crate::element;
use crate::runs::support::{self, PROGRAMS};

/// The trace exponent of every record.
const LOG_T: u8 = 6;

/// The seed of the points; record `i` uses `ROUTER_FOLD_SEED + i`.
const ROUTER_FOLD_SEED: u64 = 0x0072_666f_6c64;

/// `sum_k table[k] * eq(k, point)` with `k`'s bit `i` paired with `point[i]`, the
/// low-variable-first order of `equality_table` (`points.rs::equality_table`) and of the fold's
/// index.
fn evaluate_low_first(table: &[F128], point: &[F128]) -> F128 {
    let weights = equality_table(point).expect("a representable point");
    assert_eq!(weights.len(), table.len(), "the point fits the table");
    table
        .iter()
        .zip(weights)
        .fold(F128::zero(), |sum, (&v, w)| sum + v * w)
}

/// The fold's value at the router's restriction of `x`. Two cross-checks guard the variable
/// order: `jolt_poly`'s high-variable-first `evaluate` at the reversed restriction, and the
/// router-short opening at `x`, with the fold spread over all `SHORT_VARIABLES` slots.
fn fold_value(table: &[F128], occupied: &[usize], router: Router, x: &[F128]) -> F128 {
    let restriction: Vec<_> = occupied.iter().map(|&slot| x[slot]).collect();
    let value = evaluate_low_first(table, &restriction);
    let reversed: Vec<F128> = restriction.iter().rev().copied().collect();
    assert_eq!(
        Polynomial::new(table.to_vec()).evaluate(&reversed),
        value,
        "{router:?}: variable order"
    );
    let full: Vec<F128> = (0..1_usize << SHORT_VARIABLES)
        .map(|index| {
            let compact = occupied
                .iter()
                .rev()
                .fold(0, |bits, &slot| (bits << 1) | ((index >> slot) & 1));
            table[compact]
        })
        .collect();
    assert_eq!(evaluate_low_first(&full, x), value, "{router:?}: full fold");
    value
}

/// One record per program of `support::PROGRAMS`, in that order.
pub fn body() -> Value {
    let records: Vec<Value> = PROGRAMS
        .into_iter()
        .enumerate()
        .map(|(position, program)| {
            let (_, _, witness) = support::program_fixture_in(program, LOG_T, ProgramMode::Public);
            let mut rng = StdRng::seed_from_u64(ROUTER_FOLD_SEED + position as u64);
            let mut point =
                |len: usize| -> Vec<F128> { (0..len).map(|_| F128::from_raw(rng.gen())).collect() };
            let r_1 = point(usize::from(LOG_T));
            let x = point(SHORT_VARIABLES);
            let trace = support::narrow(&witness);
            let mut state = BinaryProofState::for_witness(trace).expect("fixture state");
            let folds = state
                .fold_with_readout(trace.plane_view(), &r_1, &[], |shapes, output| {
                    assert_eq!(shapes.len(), ROUTERS.len());
                    assert_eq!(output.folds.len(), ROUTERS.len());
                    Ok(ROUTERS
                        .into_iter()
                        .zip(shapes.iter().zip(&output.folds))
                        .map(|(router, (shape, table))| {
                            let occupied: Vec<_> =
                                shape.slot_map().iter().map(|&(slot, _)| slot).collect();
                            element(fold_value(table, &occupied, router, &x))
                        })
                        .collect::<Vec<_>>())
                })
                .expect("fixture fold");
            json!({
                "program": program.name(),
                "log_T": LOG_T,
                "r_1": r_1.into_iter().map(element).collect::<Vec<_>>(),
                "x": x.into_iter().map(element).collect::<Vec<_>>(),
                "folds": folds,
            })
        })
        .collect();
    let routers: Vec<String> = ROUTERS.iter().map(|r| format!("{r:?}")).collect();
    json!({ "source": SOURCE, "routers": routers, "records": records })
}

// This text is part of the published fixture and describes the original oracle.
pub const SOURCE: &str = "per record, the witness of support::program_fixture_in(program, 6, \
    ProgramMode::Public), the program's run at log_T 6 in runs/<program>.json; r_1 (log_T \
    coordinates) and then x (SHORT_VARIABLES = 17 coordinates) are F128::from_raw of \
    StdRng::seed_from_u64(ROUTER_FOLD_SEED + record index) draws, in that order; folds[i] is \
    routers::fold(support::narrow(witness).reader(), router, r_1), the fold of the prover's \
    dense test oracle (binary-jolt-prover's routers.rs), for the routers in the ROUTERS order \
    of public/routes.rs (Variant, Shift, Memory, Compare, Branch), a table in the router's \
    source variables then its selector variables, low variable first, evaluated at \
    restriction_for(router, x, Configuration::RV64I) as sum_k table[k] * \
    equality_table(restriction)[k]; the field elements are F128::to_raw in hexadecimal";
