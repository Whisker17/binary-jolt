//! Arithmetic expressions shared by the runtime field and scalar code generation.

/// Evaluates the affine extension of the two endpoint values at `r`.
#[inline(always)]
pub fn affine<V: Copy>(
    low: V,
    high: V,
    r: V,
    add: impl FnOnce(V, V) -> V,
    sub: impl FnOnce(V, V) -> V,
    mul: impl FnOnce(V, V) -> V,
) -> V {
    add(low, mul(r, sub(high, low)))
}
