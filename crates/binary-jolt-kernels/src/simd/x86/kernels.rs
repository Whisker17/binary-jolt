// Each scan has one feature boundary. All registers below contain independent
// 128-bit polynomials, including the byte shifts across their 64-bit limbs.
macro_rules! implement {
    ($features:literal, $reg:ty, $w:literal, $reduce:ident) => {
        type Block = [F128; $w];
        type V = $reg;

        #[inline]
        fn pack(a: Block) -> V {
            // SAFETY: F128 is transparent over u128, and V has exactly W lanes.
            unsafe { transmute::<Block, V>(a) }
        }

        #[inline]
        fn unpack(v: V) -> Block {
            // SAFETY: all bit patterns are valid F128 elements of the same size.
            unsafe { transmute::<V, Block>(v) }
        }

        #[inline]
        #[target_feature(enable = $features)]
        fn taps(a: V) -> V {
            xor3(add(a, shl::<1>(a)), shl::<2>(a), shl::<7>(a))
        }

        #[inline]
        #[target_feature(enable = $features)]
        fn reduce([lo, mid, hi]: [V; 3]) -> V {
            let low = add(lo, left::<8>(mid));
            let high = add(hi, right::<8>(mid));
            fold_high!($reduce, low, high)
        }

        #[inline]
        #[target_feature(enable = $features)]
        fn product(a: V, b: V) -> V {
            let lo = clmul::<0>(a, b);
            let hi = clmul::<0x11>(a, b);
            let x = add(a, shuffle::<0x4e>(a));
            let y = add(b, shuffle::<0x4e>(b));
            reduce([lo, xor3(clmul::<0>(x, y), lo, hi), hi])
        }

        #[inline]
        #[target_feature(enable = $features)]
        fn accumulate(sum: &mut [V; 3], a: V, b: V) {
            sum[0] = add(sum[0], clmul::<0>(a, b));
            sum[1] = xor3(sum[1], clmul::<1>(a, b), clmul::<0x10>(a, b));
            sum[2] = add(sum[2], clmul::<0x11>(a, b));
        }

        #[inline]
        #[target_feature(enable = $features)]
        fn horizontal(sum: [V; 3]) -> F128 {
            unpack(reduce(sum)).into_iter().sum()
        }

        #[inline]
        #[target_feature(enable = $features)]
        fn unzip(pairs: &[[F128; 2]; $w]) -> [V; 2] {
            [
                pack(std::array::from_fn(|i| pairs[i][0])),
                pack(std::array::from_fn(|i| pairs[i][1])),
            ]
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn mul(mut a: Row, b: Row) -> Row {
            for (x, y) in a
                .as_chunks_mut::<$w>()
                .0
                .iter_mut()
                .zip(b.as_chunks::<$w>().0)
            {
                *x = unpack(product(pack(*x), pack(*y)));
            }
            a
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn mul_word(mut a: Row, b: [u64; 4]) -> Row {
            for (x, y) in a
                .as_chunks_mut::<$w>()
                .0
                .iter_mut()
                .zip(b.as_chunks::<$w>().0)
            {
                let u = pack(*x);
                let v = pack(y.map(|w| F128::from_raw(w.into())));
                *x = unpack(reduce([
                    clmul::<0>(u, v),
                    clmul::<1>(u, v),
                    pack([ZERO; $w]),
                ]));
            }
            a
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn mul_x(mut a: Row) -> Row {
            for x in a.as_chunks_mut::<$w>().0 {
                let v = pack(*x);
                let carries = shr::<63>(v);
                *x = unpack(xor3(
                    shl::<1>(v),
                    left::<8>(carries),
                    taps(right::<8>(carries)),
                ));
            }
            a
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn fmadd<const N: usize>(s: &mut Sums, a: Row, b: Row) {
            let [lo, mid, hi] = s.0.each_mut().map(|v| v.as_chunks_mut::<$w>().0);
            for i in 0..N / $w {
                let mut acc = [pack(lo[i]), pack(mid[i]), pack(hi[i])];
                accumulate(
                    &mut acc,
                    pack(a.as_chunks::<$w>().0[i]),
                    pack(b.as_chunks::<$w>().0[i]),
                );
                [lo[i], mid[i], hi[i]] = acc.map(unpack);
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn finish(s: Sums) -> Row {
            let mut out = [ZERO; 4];
            for (i, dst) in out.as_chunks_mut::<$w>().0.iter_mut().enumerate() {
                *dst = unpack(reduce(s.0.map(|v| pack(v.as_chunks::<$w>().0[i]))));
            }
            out
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn xor<const N: usize>(mut a: [F128; N], b: [F128; N]) -> [F128; N] {
            xor_assign(&mut a, &b);
            a
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn xor_assign(a: &mut [F128], b: &[F128]) {
            let n = a.len().min(b.len());
            let (blocks, tail) = a[..n].as_chunks_mut::<$w>();
            let (ys, rest) = b[..n].as_chunks::<$w>();
            for (x, y) in blocks.iter_mut().zip(ys) {
                *x = unpack(add(pack(*x), pack(*y)));
            }
            for (x, &y) in tail.iter_mut().zip(rest) {
                *x += y;
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn bind<const N: usize>(mut a: [F128; N], b: [F128; N], r: F128) -> [F128; N] {
            let (blocks, tail) = a.as_chunks_mut::<$w>();
            let (ys, rest) = b.as_chunks::<$w>();
            for (x, y) in blocks.iter_mut().zip(ys) {
                let low = pack(*x);
                *x = unpack(add(low, product(add(low, pack(*y)), pack([r; $w]))));
            }
            for (x, &y) in tail.iter_mut().zip(rest) {
                *x += (*x + y) * r;
            }
            a
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn fold_to(out: &mut [F128], input: &[F128], r: F128) {
            let (blocks, tail) = out.as_chunks_mut::<$w>();
            let (src, rest) = input.as_chunks::<2>().0.as_chunks::<$w>();
            for (dst, pairs) in blocks.iter_mut().zip(src) {
                let [x, y] = unzip(pairs);
                *dst = unpack(add(x, product(add(x, y), pack([r; $w]))));
            }
            for (dst, &[x, y]) in tail.iter_mut().zip(rest) {
                *dst = x + r * (x + y);
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn fold(values: &mut [F128], r: F128) {
            let pairs = values.len() / 2;
            for i in 0..pairs / $w {
                let [x, y] = unzip(&values.as_chunks::<2>().0.as_chunks::<$w>().0[i]);
                values.as_chunks_mut::<$w>().0[i] =
                    unpack(add(x, product(add(x, y), pack([r; $w]))));
            }
            for i in pairs / $w * $w..pairs {
                let [x, y] = values.as_chunks::<2>().0[i];
                values[i] = x + r * (x + y);
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn split(low: &mut [F128], high: &mut [F128], r: F128) {
            let n = low.len().min(high.len());
            let (xs, tail) = low[..n].as_chunks_mut::<$w>();
            let (ys, rest) = high[..n].as_chunks_mut::<$w>();
            for (x, y) in xs.iter_mut().zip(ys) {
                let l = pack(*x);
                let h = add(pack(*y), product(l, pack([r; $w])));
                *x = unpack(add(l, h));
                *y = unpack(h);
            }
            for (x, y) in tail.iter_mut().zip(rest) {
                *y += *x * r;
                *x += *y;
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn scale(out: &mut [F128], input: &[F128], r: F128) {
            let n = out.len().min(input.len());
            let (xs, tail) = out[..n].as_chunks_mut::<$w>();
            let (ys, rest) = input[..n].as_chunks::<$w>();
            for (x, y) in xs.iter_mut().zip(ys) {
                *x = unpack(product(pack(*y), pack([r; $w])));
            }
            for (x, &y) in tail.iter_mut().zip(rest) {
                *x = y * r;
            }
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn combine<const N: usize>(out: &mut [F128], columns: [(&[F128], F128); N]) {
            let (dst, tail) = out.as_chunks_mut::<$w>();
            let multipliers = columns.map(|(_, c)| pack([c; $w]));
            for (i, block) in dst.iter_mut().enumerate() {
                let mut sum = [pack([ZERO; $w]); 3];
                for j in 0..N {
                    accumulate(
                        &mut sum,
                        pack(columns[j].0.as_chunks::<$w>().0[i]),
                        multipliers[j],
                    );
                }
                *block = unpack(reduce(sum));
            }
            for (i, v) in tail.iter_mut().enumerate() {
                *v = columns
                    .iter()
                    .map(|&(input, c)| input[dst.len() * $w + i] * c)
                    .sum();
            }
        }

        // Fold out the highest bit at each step. The upper half sums to its
        // marginal before the two halves are XORed for the remaining bits.
        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn marginals<const N: usize>(buckets: &[F128]) -> [F128; N] {
            const { assert!(N == 4 || N == 8) };
            let mut scratch = [ZERO; 128];
            let mut out = [ZERO; N];
            for bit in (0..N).rev() {
                let half = 1 << bit;
                if half < $w {
                    for i in 0..half {
                        out[bit] += scratch[half + i];
                        scratch[i] += scratch[half + i];
                    }
                    continue;
                }
                let mut total = pack([ZERO; $w]);
                for i in 0..half / $w {
                    let src = if bit == N - 1 { buckets } else { &scratch };
                    let blocks = src.as_chunks::<$w>().0;
                    let high = pack(blocks[half / $w + i]);
                    total = add(total, high);
                    scratch.as_chunks_mut::<$w>().0[i] = unpack(add(pack(blocks[i]), high));
                }
                out[bit] = unpack(total).into_iter().sum();
            }
            out
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn dot(a: &[F128], b: &[F128]) -> F128 {
            let n = a.len().min(b.len());
            let (xs, tail) = a[..n].as_chunks::<$w>();
            let (ys, rest) = b[..n].as_chunks::<$w>();
            let mut sum = [pack([ZERO; $w]); 3];
            for (x, y) in xs.iter().zip(ys) {
                accumulate(&mut sum, pack(*x), pack(*y));
            }
            tail.iter()
                .zip(rest)
                .fold(horizontal(sum), |s, (&x, &y)| s + x * y)
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn delta_sums<const N: usize>(
            values: &[F128],
            weights: [&[F128]; N],
        ) -> [F128; N] {
            let (blocks, tail) = values.as_chunks::<2>().0.as_chunks::<$w>();
            let mut sums = [[pack([ZERO; $w]); 3]; N];
            for (i, block) in blocks.iter().enumerate() {
                let [a, b] = unzip(block);
                for j in 0..N {
                    accumulate(
                        &mut sums[j],
                        add(a, b),
                        pack(weights[j].as_chunks::<$w>().0[i]),
                    );
                }
            }
            let mut result = sums.map(|s| horizontal(s));
            for (i, &[a, b]) in tail.iter().enumerate() {
                for j in 0..N {
                    result[j] += (a + b) * weights[j][blocks.len() * $w + i];
                }
            }
            result
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn pair_sums<const ONE: bool>(a: &[F128], b: &[F128]) -> [F128; 3] {
            let n = a.len().min(b.len());
            let (xs, tail) = a[..n].as_chunks::<2>().0.as_chunks::<$w>();
            let (ys, rest) = b[..n].as_chunks::<2>().0.as_chunks::<$w>();
            let mut sums = [[pack([ZERO; $w]); 3]; 3];
            for (x, y) in xs.iter().zip(ys) {
                let [a, b] = unzip(x);
                let [c, d] = unzip(y);
                accumulate(&mut sums[0], a, c);
                accumulate(&mut sums[1], add(a, b), add(c, d));
                if ONE {
                    accumulate(&mut sums[2], b, d);
                }
            }
            let mut out = sums.map(|s| horizontal(s));
            for (&[a, b], &[c, d]) in tail.iter().zip(rest) {
                out[0] += a * c;
                out[1] += (a + b) * (c + d);
                if ONE {
                    out[2] += b * d;
                }
            }
            out
        }

        #[inline]
        #[target_feature(enable = $features)]
        pub(super) fn residuals<const ONE: bool>(
            a: &[[F128; 2]],
            b: &[[F128; 2]],
            c: &[[F128; 2]],
            weights: &[F128],
        ) -> [F128; 3] {
            let mut sums = [[pack([ZERO; $w]); 3]; 3];
            let (ws, tail) = weights.as_chunks::<$w>();
            for (i, w) in ws.iter().enumerate() {
                let [a0, a1] = unzip(&a.as_chunks::<$w>().0[i]);
                let [b0, b1] = unzip(&b.as_chunks::<$w>().0[i]);
                let [c0, c1] = unzip(&c.as_chunks::<$w>().0[i]);
                accumulate(&mut sums[0], pack(*w), add(product(a0, b0), c0));
                accumulate(&mut sums[1], pack(*w), product(add(a0, a1), add(b0, b1)));
                if ONE {
                    accumulate(&mut sums[2], pack(*w), add(product(a1, b1), c1));
                }
            }
            let mut out = sums.map(|s| horizontal(s));
            for (i, &w) in tail.iter().enumerate() {
                let k = ws.len() * $w + i;
                let [[x, y], [u, v], [p, q]] = [a[k], b[k], c[k]];
                out[0] += w * (x * u + p);
                out[1] += w * ((x + y) * (u + v));
                if ONE {
                    out[2] += w * (y * v + q);
                }
            }
            out
        }
    };
}
pub(super) use implement;
