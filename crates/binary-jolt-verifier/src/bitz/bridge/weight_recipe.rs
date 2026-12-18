//! Finite expressions for the high-to-low equality prefix recurrence.

#[inline]
pub fn prefix_step<T: Copy>(
    [mass, scale]: [T; 2],
    coordinate: T,
    one: T,
    high: bool,
    add: impl FnOnce(T, T) -> T,
    sub: impl FnOnce(T, T) -> T,
    mul: impl Fn(T, T) -> T,
) -> [T; 2] {
    let low = complement(one, coordinate, sub);
    if high {
        [add(mass, mul(scale, low)), mul(scale, coordinate)]
    } else {
        [mass, mul(scale, low)]
    }
}

#[inline]
pub fn complement<T>(one: T, mass: T, sub: impl FnOnce(T, T) -> T) -> T {
    sub(one, mass)
}
