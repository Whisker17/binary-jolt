use super::{field, radix8, PreparedFactor};
use jolt_field::F128;

fn values() -> impl FnMut() -> F128 {
    let mut seed = 0x287a_b4a9_a568_9998_2345_691c_0091_3a93_u128;
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        F128::from_raw(seed)
    }
}

// keep: (c) each supported product backend agrees with scalar field arithmetic on ragged slices
#[test]
fn field_backends_match_scalar() {
    let mut next = values();
    for n in (0..=33).chain(63..=65).chain(1023..=1025) {
        let t = next();
        let factor = PreparedFactor::new(t);
        let a: Vec<_> = (0..n).map(|_| next()).collect();
        let b: Vec<_> = (0..n).map(|_| next()).collect();
        let expected: Vec<_> = a.iter().zip(&b).map(|(&x, &y)| x + t * y).collect();
        let mut dst = a.clone();
        factor.mul_add_slice(&mut dst, &b);
        assert_eq!(dst, expected);
        macro_rules! check {
            ($backend:ident,$width:literal) => {{
                let mut dst = a.clone();
                // SAFETY: the caller checks all required features for each backend.
                let done = unsafe { field::$backend::scale(&mut dst, &b, factor) };
                assert_eq!(done, n / $width * $width);
                assert_eq!(dst[..done], expected[..done]);
                assert_eq!(dst[done..], a[done..]);
            }};
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("pclmulqdq") {
            check!(paired, 2);
        }
        if is_x86_feature_detected!("vpclmulqdq") {
            if is_x86_feature_detected!("avx2") {
                check!(vp, 2);
            }
            if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                check!(wide, 4);
                if is_x86_feature_detected!("gfni") {
                    check!(gfni, 4);
                }
            }
        }
    }
}

// keep: (c) origin fusion matches three unfused field layers including row tails
#[test]
fn radix8_matches_three_layers() {
    let mut next = values();
    let t = [next(), next(), next(), next()];
    let z = F128::from_raw(0);
    let tree = [z, z, z, t[0], z, t[1], t[2], t[3]];
    for n in (0..=33).chain(63..=65).chain(1023..=1025) {
        let mut block: Vec<_> = (0..8 * n).map(|_| next()).collect();
        let mut expected = block.clone();
        for groups in [1, 2, 4] {
            let half = 4 * n / groups;
            for group in 0..groups {
                for i in 0..half {
                    let a = 2 * group * half + i;
                    let b = a + half;
                    let top = expected[a] + tree[groups + group] * expected[b];
                    expected[a] = top;
                    expected[b] += top;
                }
            }
        }
        radix8(&mut block, n, t);
        assert_eq!(block, expected);
    }
}
