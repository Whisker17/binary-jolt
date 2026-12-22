use super::PreparedTwiddle;
use jolt_field::{One, Zero, F128};

// keep: (c) hoisted SIMD forward and transpose butterflies match field definition
#[test]
fn prepared_twiddle_matches_field_definition_across_all_variants() {
    let mut seed = 0x51e2_8a13_c704_9bd5u64;
    let mut f128 = || {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        F128::from_raw(u128::from(next()) | (u128::from(next()) << 64))
    };
    let word_twiddle = F128::from_raw(u128::from(f128().to_raw() as u64));
    let twiddles = [
        F128::zero(),
        F128::one(),
        F128::from_raw(2),
        F128::from_raw(u128::from(u64::MAX)),
        word_twiddle,
        F128::from_raw(1u128 << 127),
        f128(),
    ];
    for len in (0..=33).chain(63..=65).chain(1023..=1025) {
        let init_top: Vec<_> = (0..len).map(|_| f128()).collect();
        let init_bot: Vec<_> = (0..len).map(|_| f128()).collect();
        for twiddle in twiddles {
            let prepared = PreparedTwiddle::new(twiddle);
            let mut top = init_top.clone();
            let mut bot = init_bot.clone();
            prepared.butterfly(&mut top, &mut bot);
            let mut exp_top = init_top.clone();
            let mut exp_bot = init_bot.clone();
            for (a, b) in exp_top.iter_mut().zip(&mut exp_bot) {
                let t = *a + twiddle * *b;
                *a = t;
                *b += t;
            }
            assert_eq!(top, exp_top, "forward top len={len} t={twiddle}");
            assert_eq!(bot, exp_bot, "forward bot len={len} t={twiddle}");

            let mut top = init_top.clone();
            let mut bot = init_bot.clone();
            prepared.transpose_butterfly(&mut top, &mut bot);
            let mut exp_top = init_top.clone();
            let mut exp_bot = init_bot.clone();
            for (a, b) in exp_top.iter_mut().zip(&mut exp_bot) {
                *a += *b;
                *b += twiddle * *a;
            }
            assert_eq!(top, exp_top, "transpose top len={len} t={twiddle}");
            assert_eq!(bot, exp_bot, "transpose bot len={len} t={twiddle}");
        }
    }
}
