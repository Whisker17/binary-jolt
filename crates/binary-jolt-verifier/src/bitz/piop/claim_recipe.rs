//! Scalar operations for one catalogue slice's contribution to a bit rectangle.

pub fn weight<T>(coefficient: T, lambda: T, mul: impl FnOnce(T, T) -> T) -> T {
    mul(lambda, coefficient)
}

pub fn double<T: Copy>(coefficient: T, add: impl FnOnce(T, T) -> T) -> T {
    add(coefficient, coefficient)
}

pub fn residual<T>(
    sum: T,
    [a, b, c]: [T; 3],
    eta: Option<T>,
    mul: impl Fn(T, T) -> T,
    sub: impl FnOnce(T, T) -> T,
    add: impl FnOnce(T, T) -> T,
) -> T {
    let delta = sub(mul(a, b), c);
    add(
        sum,
        match eta {
            Some(e) => mul(e, delta),
            None => delta,
        },
    )
}

pub fn accumulate<T>(
    sum: T,
    lambda: T,
    claim: T,
    mul: impl FnOnce(T, T) -> T,
    add: impl FnOnce(T, T) -> T,
) -> T {
    add(sum, mul(lambda, claim))
}

pub fn correct<T>(
    sum: T,
    constant: T,
    mass: Option<T>,
    mul: impl FnOnce(T, T) -> T,
    sub: impl FnOnce(T, T) -> T,
) -> T {
    sub(
        sum,
        match mass {
            Some(m) => mul(constant, m),
            None => constant,
        },
    )
}
