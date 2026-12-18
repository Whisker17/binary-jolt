// Run with rustc --edition 2021 --test algorithms_tests.rs -O -o device_trace-algorithms-tests.
#[path = "algorithms.rs"]
mod algorithms;

use algorithms::{keccak_chain, keccak_f1600, merge_sort, sha256_chain, sort, SORT_LEN};

#[test]
fn sha256_frozen_vectors() {
    // SHA256 of 32 zero bytes; output words encode the digest bytes little-endian.
    assert_eq!(
        sha256_chain(1, 0),
        [
            0x77bd_62f8_ad7a_6866,
            0x208e_9f8e_8bc1_8f6c,
            0xb333_e26e_8514_9708,
            0x2529_5f0d_1d59_2a90,
        ]
    );
    // Frozen independently with hashlib: two rounds check chaining and the seed's byte order.
    assert_eq!(
        sha256_chain(2, 0x0123_4567_89ab_cdef),
        [
            0x6111_55c5_c1d4_eb18,
            0x5c91_828c_8af8_e154,
            0xb4eb_b0b5_19d4_ad13,
            0x1cdd_a22f_0857_7bbc,
        ]
    );
}

#[test]
fn keccak_zero_state_frozen_vector() {
    let mut state = [0_u64; 25];
    keccak_f1600(&mut state);
    assert_eq!(
        keccak_chain(1, 0),
        [
            0xf125_8f79_40e1_dde7,
            0x84d5_ccf9_33c0_478a,
            0xd598_261e_a65a_a9ee,
            0xbd15_4730_6f80_494d,
        ]
    );
    assert_eq!(
        state,
        [
            0xf125_8f79_40e1_dde7,
            0x84d5_ccf9_33c0_478a,
            0xd598_261e_a65a_a9ee,
            0xbd15_4730_6f80_494d,
            0x8b28_4e05_6253_d057,
            0xff97_a42d_7f8e_6fd4,
            0x90fe_e5a0_a446_47c4,
            0x8c5b_da0c_d619_2e76,
            0xad30_a6f7_1b19_059c,
            0x3093_5ab7_d08f_fc64,
            0xeb5a_a93f_2317_d635,
            0xa9a6_e626_0d71_2103,
            0x81a5_7c16_dbcf_555f,
            0x43b8_31cd_0347_c826,
            0x01f2_2f1a_11a5_569f,
            0x05e5_635a_21d9_ae61,
            0x64be_fef2_8cc9_70f2,
            0x6136_7095_7bc4_6611,
            0xb87c_5a55_4fd0_0ecb,
            0x8c3e_e88a_1ccf_32c8,
            0x940c_7922_ae3a_2614,
            0x1841_f924_a2c5_09e4,
            0x16f5_3526_e704_65c2,
            0x75f6_44e9_7f30_a13b,
            0xeaf1_ff7b_5cec_a249,
        ]
    );
}

#[test]
fn merge_sort_matches_independent_standard_sort() {
    let mut values = [0_u64; 4];
    let mut scratch = [0_u64; 4];
    // Frozen from a separate Python key generator, standard sort, and ordered checksum.
    assert_eq!(
        merge_sort(1, 7, &mut values, &mut scratch),
        [
            0x711d_5937_1aa0_a6dc,
            0x3a5d_1937_ea0e_4266,
            0xf455_090f_d309_d5dc,
            0xc8ea_5e04_ee12_a1d8,
        ]
    );
    for length in [0, 1, 2, 3, 7, 16, 257, SORT_LEN] {
        let mut values: Vec<u64> = (0..length)
            .map(|index| ((index as u64).wrapping_mul(97) ^ 0x1234).rotate_left(17))
            .rev()
            .collect();
        let mut expected = values.clone();
        expected.sort_unstable();
        let mut scratch = vec![0_u64; length];
        let in_scratch = sort(&mut values, &mut scratch);
        let actual = if in_scratch { &scratch } else { &values };
        assert_eq!(actual, &expected);
    }
}
