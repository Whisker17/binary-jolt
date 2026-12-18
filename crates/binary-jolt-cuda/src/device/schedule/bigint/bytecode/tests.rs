use super::super::tests::test_context;
use super::*;
use crate::device::ffi::Status;

extern "C" {
    fn bjc_bigint_sumcheck_round_host(args: *const BigintSumcheckRoundArgs) -> Status;
}

// keep: (c) multi-block, grid-stride, degree-specialized round matches host mirror and analytic X^3
#[test]
#[cfg_attr(feature = "cuda", ignore = "device suite: requires CUDA GPU")]
fn bigint_sumcheck_round_matches_host_mirror() {
    let f = |s: usize| F128::from_raw((s as u128 * 0x9e37_79b9_7f4a_7c15) ^ (1 << 64));
    let (p, m, w) = (520u32, MAX_SUMCHECK_DEGREE, 512 * 256 + 258u32);
    let mut shape = Shape::new(10, 1, Vec::new());
    let [b_id, t_id, c_id, o_id] = [2 * w as usize, 2 * PRODUCT_TERM_FIELDS, 1, m + 1]
        .map(|n| shape.table::<F128>(n, 0..=0).expect("tbl"));
    let (ctx, z, o) = (test_context(&shape), F128::zero(), F128::one());
    let up = |id, v: &[F128]| DeviceTable::from_host(&ctx, id, v).expect("up");
    let term = |c, v: &[usize]| encode_term(c, v).expect("term");
    let run = |bank: &[_], terms: &[_], c, (col_stride, pairs, deg, acc), init: &[_]| {
        let [b_d, t_d] = [up(b_id, bank), up(t_id, &pack_terms(terms))];
        let [c_d, o_d] = [up(c_id, &[c]), up(o_id, init)];
        let mut args = BigintSumcheckRoundArgs {
            bank: b_d.device(),
            terms: t_d.device().cast(),
            coefficient: c_d.device(),
            out: o_d.device_mut(),
            col_stride,
            pairs,
            num_terms: terms.len() as u32,
            degree: deg as u32,
            accumulate: (acc & 1) as u32,
            reserved: 0,
        };
        // SAFETY: all device tables belong to `ctx` and cover `args`'s bounds.
        let dev = |s| unsafe { launch_sumcheck_round(&args, s) };
        dispatch_kernel(&ctx, "r", [&b_d, &t_d, &c_d, &o_d].into_iter(), dev).expect("r");
        let (got, mut exp) = (o_d.to_host().expect("to_host"), init.to_vec());
        (args.bank, args.terms) = (bank.as_ptr().cast(), terms.as_ptr());
        (args.coefficient, args.out) = ((&raw const c).cast(), exp.as_mut_ptr().cast());
        // SAFETY: host slices and locals remain live and cover `args`'s bounds.
        let ok = unsafe { bjc_bigint_sumcheck_round_host(&raw const args) };
        assert_eq!((ok, &got), (SUCCESS, &exp));
        got
    };
    let wide: Vec<_> = (1..2 * w).map(|_| z).chain([o]).collect();
    let got = run(&wide, &[term(o, &[0; 3])], o, (2 * w, w, 3, 0), &[o; 4]);
    assert_eq!(got, [z, z, o, z]);
    let cell = |i| f((if i / (2 * p as usize) == m { i & !1 } else { i }) + 1);
    let bank: Vec<_> = (0..(m + 1) * 2 * p as usize).map(cell).collect();
    let cases = [(3, p), (6, p), (12, p), (m, p), (4, 0), (4, 0)];
    for (i, (d, n)) in cases.into_iter().enumerate() {
        let f0: Vec<_> = (0..d).chain((d < m).then_some(m)).collect();
        let t = [term(f(d + 11), &f0), term(f(d + 29), &[1, 2, m])];
        let _ = run(&bank, &t, f(77), (2 * p, n, d, i), &bank[..=d]);
    }
}
