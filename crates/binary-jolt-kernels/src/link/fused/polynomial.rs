use super::ZERO;
use jolt_field::F128;

#[inline]
pub(in crate::link) fn multiply(a: F128, b: F128) -> F128 {
    if a == ZERO || b == ZERO {
        ZERO
    } else if a == F128::from_raw(1) {
        b
    } else if b == F128::from_raw(1) {
        a
    } else {
        a * b
    }
}

/// The length of `out[..len]` without its trailing zero coefficients.
pub(super) fn trimmed(out: &[F128], mut len: usize) -> usize {
    while len > 1 && out[len - 1] == ZERO {
        len -= 1;
    }
    len
}

fn trim(mut a: Vec<F128>) -> Vec<F128> {
    let len = trimmed(&a, a.len());
    a.truncate(len);
    a
}

/// Writes `a · b` to the front of `out` and returns its length.
pub(super) fn product_into(a: &[F128], b: &[F128], out: &mut [F128]) -> usize {
    if a.is_empty() || b.is_empty() {
        out[0] = ZERO;
        return 1;
    }
    let len = if let [scalar] = a {
        for (target, &v) in out.iter_mut().zip(b) {
            *target = multiply(*scalar, v);
        }
        b.len()
    } else if let [scalar] = b {
        for (target, &v) in out.iter_mut().zip(a) {
            *target = multiply(v, *scalar);
        }
        a.len()
    } else if let Some((coefficients, len)) = low_product(a, b) {
        out[..len].copy_from_slice(&coefficients[..len]);
        len
    } else if a.len() + b.len() <= STACK_WIDTH + 1 {
        let mut coefficients = [ZERO; STACK_WIDTH];
        let len = small_product(a, b, &mut coefficients);
        out[..len].copy_from_slice(&coefficients[..len]);
        len
    } else {
        let coefficients = product(a, b);
        out[..coefficients.len()].copy_from_slice(&coefficients);
        coefficients.len()
    };
    trimmed(out, len)
}

/// Writes the product of `parts` to the front of `out` and returns its
/// length.
pub(super) fn product_many_into<'a>(
    parts: impl Iterator<Item = &'a [F128]> + Clone,
    out: &mut [F128],
) -> usize {
    let mut first = parts.clone();
    if let (Some(a), Some(b), None) = (first.next(), first.next(), first.next()) {
        return product_into(a, b, out);
    }
    let mut varying = [&[][..]; STACK_WIDTH];
    let mut count = 0;
    let mut width = 1;
    let mut scalar = F128::from_raw(1);
    for part in parts.clone() {
        if part.len() == 1 {
            scalar = multiply(scalar, part[0]);
        } else {
            width += part.len().saturating_sub(1);
            if count == STACK_WIDTH || width > STACK_WIDTH || part.is_empty() {
                let coefficients = product_many(&parts.collect::<Vec<_>>());
                out[..coefficients.len()].copy_from_slice(&coefficients);
                return coefficients.len();
            }
            varying[count] = part;
            count += 1;
        }
    }
    if count > 1 {
        let mut scaled = [ZERO; STACK_WIDTH];
        for (target, &value) in scaled.iter_mut().zip(varying[0]) {
            *target = multiply(scalar, value);
        }
        varying[0] = &scaled[..varying[0].len()];
        let mut coefficients = [ZERO; STACK_WIDTH];
        let len = small_tree(&varying[..count], &mut coefficients);
        out[..len].copy_from_slice(&coefficients[..len]);
        return len;
    }
    if scalar == ZERO {
        out[0] = ZERO;
        1
    } else if count == 1 {
        for (target, &v) in out.iter_mut().zip(varying[0]) {
            *target = multiply(scalar, v);
        }
        varying[0].len()
    } else {
        out[0] = scalar;
        1
    }
}

// Record relations have low degree. Larger generic relations retain the
// allocating Karatsuba fallback; these stack paths never allocate per pair.
const STACK_WIDTH: usize = 32;

fn small_tree(parts: &[&[F128]], out: &mut [F128; STACK_WIDTH]) -> usize {
    if parts.len() == 1 {
        out[..parts[0].len()].copy_from_slice(parts[0]);
        return parts[0].len();
    }
    let (a, b) = parts.split_at(parts.len() / 2);
    let mut left = [ZERO; STACK_WIDTH];
    let mut right = [ZERO; STACK_WIDTH];
    let al = small_tree(a, &mut left);
    let bl = small_tree(b, &mut right);
    small_product(&left[..al], &right[..bl], out)
}

#[inline]
fn low_product(a: &[F128], b: &[F128]) -> Option<([F128; 5], usize)> {
    match (a, b) {
        ([a0, a1], [b0, b1]) => {
            let lo = multiply(*a0, *b0);
            let hi = multiply(*a1, *b1);
            Some((
                [lo, multiply(*a0 + a1, *b0 + b1) + lo + hi, hi, ZERO, ZERO],
                3,
            ))
        }
        ([a0, a1, a2], [b0, b1]) | ([b0, b1], [a0, a1, a2]) => {
            let lo = multiply(*a0, *b0);
            let middle = multiply(*a1, *b1);
            let cross = multiply(*a0 + a1, *b0 + b1) + lo + middle;
            let shifted = multiply(*a0 + a2, *b0);
            let shifted_cross = multiply(*a0 + a1 + a2, *b0 + b1) + shifted + middle;
            Some((
                [
                    lo,
                    cross,
                    middle + shifted + lo,
                    shifted_cross + cross,
                    ZERO,
                ],
                4,
            ))
        }
        ([a0, a1, a2], [b0, b1, b2]) => {
            let lo = multiply(*a0, *b0);
            let middle = multiply(*a1, *b1);
            let cross = multiply(*a0 + a1, *b0 + b1) + lo + middle;
            let hi = multiply(*a2, *b2);
            let shifted = multiply(*a0 + a2, *b0 + b2);
            let shifted_cross = multiply(*a0 + a1 + a2, *b0 + b1 + b2) + shifted + middle;
            Some((
                [
                    lo,
                    cross,
                    middle + shifted + lo + hi,
                    shifted_cross + cross,
                    hi,
                ],
                5,
            ))
        }
        _ => None,
    }
}

fn small_product(a: &[F128], b: &[F128], out: &mut [F128; STACK_WIDTH]) -> usize {
    let width = a.len() + b.len() - 1;
    if let Some((coefficients, len)) = low_product(a, b) {
        out[..len].copy_from_slice(&coefficients[..len]);
        let mut len = len;
        while len > 1 && out[len - 1] == ZERO {
            len -= 1;
        }
        return len;
    }
    match (a, b) {
        ([scalar], values) | (values, [scalar]) => {
            for (target, &value) in out.iter_mut().zip(values) {
                *target = multiply(*scalar, value);
            }
        }
        _ => {
            let split = a.len().max(b.len()).div_ceil(2);
            let (al, ah) = a.split_at(split.min(a.len()));
            let (bl, bh) = b.split_at(split.min(b.len()));
            let mut low = [ZERO; STACK_WIDTH];
            let mut high = [ZERO; STACK_WIDTH];
            let mut mid = [ZERO; STACK_WIDTH];
            let ll = small_product(al, bl, &mut low);
            let hl = if ah.is_empty() || bh.is_empty() {
                1
            } else {
                small_product(ah, bh, &mut high)
            };
            let mut sa = [ZERO; STACK_WIDTH];
            let mut sb = [ZERO; STACK_WIDTH];
            for (target, &value) in sa.iter_mut().zip(al) {
                *target = value;
            }
            for (target, &value) in sa.iter_mut().zip(ah) {
                *target += value;
            }
            for (target, &value) in sb.iter_mut().zip(bl) {
                *target = value;
            }
            for (target, &value) in sb.iter_mut().zip(bh) {
                *target += value;
            }
            let ml = small_product(
                &sa[..al.len().max(ah.len())],
                &sb[..bl.len().max(bh.len())],
                &mut mid,
            );
            for (target, &value) in mid.iter_mut().zip(&low[..ll]) {
                *target += value;
            }
            for (target, &value) in mid.iter_mut().zip(&high[..hl]) {
                *target += value;
            }
            out[..width].fill(ZERO);
            for (shift, part) in [
                (0, &low[..ll]),
                (split, &mid[..ml.max(ll).max(hl)]),
                (2 * split, &high[..hl]),
            ] {
                for (target, &value) in out[..width].iter_mut().skip(shift).zip(part) {
                    *target += value;
                }
            }
        }
    }
    let mut len = width;
    while len > 1 && out[len - 1] == ZERO {
        len -= 1;
    }
    len
}

pub(super) fn product(a: &[F128], b: &[F128]) -> Vec<F128> {
    if a.is_empty() || b.is_empty() {
        return vec![ZERO];
    }
    if a.len() + b.len() <= STACK_WIDTH + 1 {
        let mut coefficients = [ZERO; STACK_WIDTH];
        let len = small_product(a, b, &mut coefficients);
        return coefficients[..len].to_vec();
    }
    if a.len() == 1 {
        return trim(b.iter().map(|&v| multiply(a[0], v)).collect());
    }
    if b.len() == 1 {
        return trim(a.iter().map(|&v| multiply(v, b[0])).collect());
    }
    let split = a.len().max(b.len()).div_ceil(2);
    let (al, ah) = a.split_at(split.min(a.len()));
    let (bl, bh) = b.split_at(split.min(b.len()));
    let lo = product(al, bl);
    let hi = product(ah, bh);
    let add = |l: &[F128], h: &[F128]| {
        (0..l.len().max(h.len()))
            .map(|i| l.get(i).copied().unwrap_or(ZERO) + h.get(i).copied().unwrap_or(ZERO))
            .collect::<Vec<_>>()
    };
    let mut mid = product(&add(al, ah), &add(bl, bh));
    mid.resize(mid.len().max(lo.len()).max(hi.len()), ZERO);
    for (m, &v) in mid.iter_mut().zip(&lo) {
        *m += v;
    }
    for (m, &v) in mid.iter_mut().zip(&hi) {
        *m += v;
    }
    let mut out = vec![ZERO; a.len() + b.len() - 1];
    for (shift, part) in [(0, lo), (split, mid), (2 * split, hi)] {
        for (sum, value) in out.iter_mut().skip(shift).zip(part) {
            *sum += value;
        }
    }
    trim(out)
}

pub(in crate::link) fn product_many(parts: &[&[F128]]) -> Vec<F128> {
    let mut scalar = F128::from_raw(1);
    let mut first = None;
    let mut rest = Vec::new();
    for &part in parts {
        if part.len() == 1 {
            scalar = multiply(scalar, part[0]);
        } else if first.is_none() {
            first = Some(part);
        } else {
            rest.push(part);
        }
    }
    if scalar == ZERO {
        return vec![ZERO];
    }
    let Some(first) = first else {
        return vec![scalar];
    };
    let first = first
        .iter()
        .map(|&v| multiply(scalar, v))
        .collect::<Vec<_>>();
    if rest.is_empty() {
        return first;
    }
    fn tree(parts: &[&[F128]]) -> Vec<F128> {
        match parts.len() {
            0 => vec![F128::from_raw(1)],
            1 => parts[0].to_vec(),
            n => {
                let (a, b) = parts.split_at(n / 2);
                product(&tree(a), &tree(b))
            }
        }
    }
    let mut parts = vec![first.as_slice()];
    parts.extend_from_slice(&rest);
    tree(&parts)
}
