//! Equality tables and Gruen rounds on points with the low index bit first.

use super::RoundError;
use jolt_field::F128;
use jolt_kernel_algorithms::split_lt::SplitLt;
use jolt_poly::{BindingOrder, EqPolynomial, GruenRound, GruenSplitEqPolynomial};

fn msb_first(point: &[F128]) -> Vec<F128> {
    point.iter().rev().copied().collect()
}

/// Entry `k` is `scale * eq(point, k)`, pairing coordinate `i` with bit `i`.
/// `None` means unit scale; an empty point gives the single entry `scale`.
pub fn eq_table(point: &[F128], scale: Option<F128>) -> Vec<F128> {
    EqPolynomial::evals(&msb_first(point), scale)
}

/// Round `i` consumes coordinate `i`; inner entries index low pair bits and
/// outer entries high pair bits. `None` means unit scale. Rejects empty points,
/// so a state from here has an active round until its last bind.
pub fn split_eq(
    point: &[F128],
    scale: Option<F128>,
) -> Result<GruenSplitEqPolynomial<F128>, RoundError> {
    if point.is_empty() {
        return Err(RoundError::EmptyPoint);
    }
    Ok(GruenSplitEqPolynomial::new_with_scaling(
        &msb_first(point),
        BindingOrder::LowToHigh,
        scale,
    ))
}

/// Less-than extension `sum_{k > j} eq(point,k)`; round `i` binds bit `i`.
/// Rejects an empty cycle point before constructing the shared split state.
pub(crate) fn split_lt(point: &[F128]) -> Result<SplitLt<F128>, RoundError> {
    if point.is_empty() {
        return Err(RoundError::EmptyPoint);
    }
    SplitLt::new(&msb_first(point)).map_err(RoundError::from)
}

/// The active round of `eq`.
///
/// # Errors
/// [`RoundError::EqFinished`] when every variable is bound. A state from
/// [`split_eq`] has at least one variable and each kernel binds it once per
/// round, so this is a sequencing bug.
pub fn eq_round(eq: &GruenSplitEqPolynomial<F128>) -> Result<GruenRound<'_, F128>, RoundError> {
    eq.round().ok_or(RoundError::EqFinished)
}

/// Binds the active variable of `eq` to `challenge`.
///
/// # Errors
/// [`RoundError::EqFinished`] when every variable is already bound, as for
/// [`eq_round`].
pub fn bind_eq(eq: &mut GruenSplitEqPolynomial<F128>, challenge: F128) -> Result<(), RoundError> {
    eq.round_mut()
        .ok_or(RoundError::EqFinished)?
        .bind(challenge);
    Ok(())
}
