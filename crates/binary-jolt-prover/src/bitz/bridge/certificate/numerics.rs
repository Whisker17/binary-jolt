/// The coefficient of X^k after multiplying by a linear factor. The caller
/// handles the two ends, where one of the two source coefficients is absent.
#[inline]
pub fn coefficient<F: Copy>(
    current: F,
    previous: F,
    [constant, slope]: [F; 2],
    add: impl Fn(F, F) -> F,
    mul: impl Fn(F, F) -> F,
) -> F {
    add(mul(current, constant), mul(previous, slope))
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LivePair {
    Inactive,
    Full,
    Mixed,
}

/// Classifies the affine live mask after binding, including the boundary
/// block when the previous challenge happens to make it constant.
pub const fn classify_live(zero: bool, one: bool, constant: bool) -> LivePair {
    match (constant, zero, one) {
        (true, true, _) => LivePair::Inactive,
        (true, false, true) => LivePair::Full,
        _ => LivePair::Mixed,
    }
}
