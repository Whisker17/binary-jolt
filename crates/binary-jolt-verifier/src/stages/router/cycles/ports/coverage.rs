//! Advice coverage with port flag families and Xbigint classes.

use crate::bitz::bigint::BigintPlacement;
use crate::bitz::bridge::bigint::BigintCycleValues;
use crate::proof::RouterCycleValues;
use crate::stages::router::cycles::verify::check_advice_coverage;
use jolt_field::F128;
use jolt_verifier::VerifierError;

/// The bigint placement and the bridge's cycle values whose port-mode classes
/// join the advice coverage equation; `None` without a bigint bridge.
pub type PortClasses<'a> = Option<(&'a BigintPlacement, &'a BigintCycleValues)>;

/// `count_M + Σ_c count_c + count_Cl + count_Gf + Σ_P count_P = Advice(r_3)`,
/// failing with [`check_advice_coverage`]'s error, which adds each `count_P`
/// from `values.ports`. `Σ_c count_c` reads the bridge's coverage tail at its
/// port-mode classes; the bridge's record reductions authenticate each
/// `count_c`. Without classes it is [`check_advice_coverage`].
pub fn check_port_advice_coverage(
    values: &RouterCycleValues,
    count_m: F128,
    bigint: PortClasses<'_>,
) -> Result<(), VerifierError> {
    let classes = bigint.map_or_else(F128::default, |(placement, cycle)| {
        cycle.class_counts(placement)
    });
    check_advice_coverage(values, count_m + classes)
}
