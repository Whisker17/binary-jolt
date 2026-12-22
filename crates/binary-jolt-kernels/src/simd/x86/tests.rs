use super::*;

macro_rules! check {
    ($backend:ident, $enabled:expr) => {
        if $enabled {
            for mut seed in [7_u128, 0x9219_e8c4_7c59_5348_edb2_2904_590b_ded3, u128::MAX] {
                let mut next = || {
                    seed ^= seed << 23;
                    seed ^= seed >> 17;
                    seed ^= seed << 26;
                    F128::from_raw(seed)
                };
                for len in 0..=33 {
                    let r = next();
                    let a: Row = std::array::from_fn(|_| next());
                    let b: Row = std::array::from_fn(|_| next());
                    let words = b.map(|v| v.to_raw() as u64);
                    let x: Vec<_> = (0..len).map(|_| next()).collect();
                    let y: Vec<_> = (0..len).map(|_| next()).collect();
                    // SAFETY: each invocation checks this backend's full feature set.
                    unsafe {
                        assert_eq!($backend::mul(a, b), std::array::from_fn(|i| a[i] * b[i]));
                        assert_eq!($backend::mul_x(a), a.map(F128::mul_x));
                        assert_eq!(
                            $backend::mul_word(a, words),
                            std::array::from_fn(|i| a[i] * F128::from_raw(words[i].into()))
                        );
                        assert_eq!(
                            $backend::bind(a, b, r),
                            std::array::from_fn(|i| a[i] + (a[i] + b[i]) * r)
                        );
                        let mut sums = Sums::default();
                        $backend::fmadd::<4>(&mut sums, a, b);
                        $backend::fmadd::<4>(&mut sums, b, [r; 4]);
                        assert_eq!(
                            $backend::finish(sums),
                            std::array::from_fn(|i| (a[i] + r) * b[i])
                        );
                        let mut folded = x.clone();
                        $backend::fold(&mut folded, r);
                        let mut expected = x.clone();
                        for (out, &[u, v]) in expected.iter_mut().zip(x.as_chunks::<2>().0) {
                            *out = u + r * (u + v);
                        }
                        assert_eq!(folded, expected);
                        let mut out = vec![ZERO; len / 2];
                        $backend::fold_to(&mut out, &x, r);
                        assert_eq!(out, expected[..len / 2]);
                        let (mut low, mut high) = (x.clone(), y.clone());
                        $backend::split(&mut low, &mut high, r);
                        for i in 0..len {
                            assert_eq!(high[i], y[i] + r * x[i]);
                            assert_eq!(low[i], x[i] + high[i]);
                        }
                        $backend::scale(&mut low, &x, r);
                        $backend::xor_assign(&mut low, &y);
                        assert_eq!(low, high);
                        assert_eq!(
                            $backend::dot(&x, &y),
                            x.iter().zip(&y).map(|(&u, &v)| u * v).sum::<F128>()
                        );
                        let pairs = x.as_chunks::<2>().0.iter().zip(y.as_chunks::<2>().0);
                        let mut expected = [ZERO; 3];
                        for (&[u, v], &[w, z]) in pairs {
                            expected[0] += u * w;
                            expected[1] += (u + v) * (w + z);
                            expected[2] += v * z;
                        }
                        assert_eq!($backend::pair_sums::<true>(&x, &y), expected);
                        $backend::combine(&mut low, [(&x, r), (&y, a[0])]);
                        for i in 0..len {
                            assert_eq!(low[i], x[i] * r + y[i] * a[0]);
                        }
                        let xs = x.as_chunks::<2>().0;
                        let ys = y.as_chunks::<2>().0;
                        let w = &x[..xs.len()];
                        let mut delta = ZERO;
                        let mut residual = [ZERO; 3];
                        for ((&[u, v], &[p, q]), &weight) in xs.iter().zip(ys).zip(w) {
                            delta += weight * (u + v);
                            residual[0] += weight * (u * p + u);
                            residual[1] += weight * ((u + v) * (p + q));
                            residual[2] += weight * (v * q + v);
                        }
                        assert_eq!($backend::delta_sums(&x, [w]), [delta]);
                        assert_eq!($backend::residuals::<true>(xs, ys, xs, w), residual);
                        if len == 16 {
                            assert_eq!(
                                $backend::marginals::<4>(&x),
                                std::array::from_fn(|bit| {
                                    x.iter()
                                        .enumerate()
                                        .filter(|(i, _)| i & (1 << bit) != 0)
                                        .map(|(_, &v)| v)
                                        .sum()
                                })
                            );
                        }
                    }
                }
            }
        }
    };
}

// keep: (c) Force each supported instruction set, even when dispatch prefers a wider one.
#[test]
fn fields_and_ragged_scans_match_scalar() {
    check!(avx2, narrow());
    check!(vp256, narrow() && is_x86_feature_detected!("vpclmulqdq"));
    check!(avx512, wide());
    check!(gfni, wide() && is_x86_feature_detected!("gfni"));
}
