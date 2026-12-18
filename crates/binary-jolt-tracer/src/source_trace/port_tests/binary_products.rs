use num_bigint::BigUint;

use super::{
    setup_program, Collected, Extension, NonZeroUsize, Profile, SourceTracerBackend,
    ThreadPoolBuilder, JOLT_SUCCESS_WORD,
};

fn polynomial_product(left: u128, right: u128) -> BigUint {
    let mut product = BigUint::ZERO;
    for i in (0..128).filter(|&i| left & (1 << i) != 0) {
        for j in (0..128).filter(|&j| right & (1 << j) != 0) {
            let degree = i + j;
            product.set_bit(degree, !product.bit(degree));
        }
    }
    product
}

fn field_product(left: u128, right: u128) -> u128 {
    let mut product = polynomial_product(left, right);
    let modulus = (BigUint::from(1u8) << 128usize) | BigUint::from(0x87u8);
    while product.bits() > 128 {
        product ^= &modulus << (product.bits() - 129);
    }
    u128::try_from(product).unwrap()
}

fn limbs(value: u128) -> [u64; 2] {
    [value as u64, (value >> 64) as u64]
}

// keep: (c) emitted binary records match polynomial products and the same products determine the register writes.
#[test]
fn binary_records_match_polynomial_products_and_register_writes() {
    let a = 0x809a_7654_3210_fedc_8000_0000_0000_0001_u128;
    let b = 0x0000_0123_4567_89ab_e000_0000_0000_0002_u128;
    let d = 0xcdef_89ab_4567_0123_ffff_0000_ffff_0000_u128;
    let [a0, a1] = limbs(a);
    let [b0, b1] = limbs(b);
    let [d0, d1] = limbs(d);
    let carryless = u128::try_from(polynomial_product(u128::from(a0), u128::from(b0))).unwrap();
    let [cl0, cl1] = limbs(carryless);
    let gf = field_product(a, b);
    let horner = field_product(d, a);
    let profile = Profile::RV64I.with(Extension::Zbc).with(Extension::Xgf128);
    let mut words = Vec::new();
    for (flavour, funct3) in [1, 3, 2].into_iter().enumerate() {
        let cl_rd = 12 + flavour as u32;
        let gf_rd = 6 + 2 * flavour as u32;
        let operands = (4 << 20) | (2 << 15);
        words.push((5 << 25) | operands | (funct3 << 12) | (cl_rd << 7) | 0x33);
        words.push((0x60 << 25) | operands | ((flavour as u32) << 12) | (gf_rd << 7) | 0x0b);
    }
    words.push(JOLT_SUCCESS_WORD);

    for (threads, incremental) in [(1, false), (3, false), (3, true)] {
        let mut backend = SourceTracerBackend::with_chunk_size(0, 2).with_profile(profile);
        if incremental {
            backend = backend.with_streaming_rows(NonZeroUsize::new(2).unwrap());
        }
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let trace = pool.install(|| {
            let (program, inputs) = setup_program(&words);
            let mut execution = backend.start_execution(&program, inputs).unwrap();
            execution.cpu.x[2..12]
                .copy_from_slice(&[a0, a1, b0, b1, d0, d1, d0, d1, d0, d1].map(|word| word as i64));
            backend
                .stream(execution, Collected::default(), false)
                .unwrap()
                .trace
        });

        assert_eq!(trace.records.carryless.len(), 3);
        assert_eq!(trace.records.gf.len(), 3);
        for (flavour, ((cl, gf_record), cl_result)) in trace
            .records
            .carryless
            .iter()
            .zip(&trace.records.gf)
            .zip([cl0, cl1, (carryless >> 63) as u64])
            .enumerate()
        {
            let low = 2 * flavour;
            assert_eq!(cl.cycle, low as u64);
            assert_eq!(cl.class(), Some(flavour));
            assert_eq!(cl.h(), [cl1, cl0, cl0 & (u64::MAX >> 1)][flavour]);
            assert_eq!(trace.rows[low].rd_post_value(), cl_result);
            let result = [gf, d ^ gf, b ^ horner][flavour];
            let row = &trace.rows[low + 1];
            let pair = trace.gf_pairs[flavour];
            assert_eq!(gf_record.cycle, (low + 1) as u64);
            assert_eq!(gf_record.class(), Some(flavour));
            assert_eq!(gf_record.high_increment(), d1 ^ limbs(result)[1]);
            assert_eq!(pair.cycle, gf_record.cycle);
            assert_eq!(
                [row.rs1_value(), row.rs2_value(), row.rd_pre_value()],
                [a0, b0, d0]
            );
            assert_eq!([pair.rs1_hi, pair.rs2_hi, pair.rd_hi_pre], [a1, b1, d1]);
            assert_eq!([row.rd_post_value(), pair.rd_hi_post], limbs(result));
        }
    }
}
