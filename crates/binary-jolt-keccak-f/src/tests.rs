use super::{permute, scalar, VECTOR_LEN};

// KeccakF-1600-IntermediateValues.txt in binary-jolt-keccak/tests/vectors.
const XKCP_ZERO_OUTPUT: [u64; 25] = [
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
];

fn assert_backend_matches_scalar(run: impl Fn(&mut [[u64; VECTOR_LEN]; 25])) {
    let mut seed = 0xcafe_0123_4567_89abu64;
    for pattern in 0..=128 {
        let state: [[u64; VECTOR_LEN]; 25] = core::array::from_fn(|word| {
            core::array::from_fn(|lane| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                match pattern {
                    0 => 0,
                    1 => u64::MAX,
                    2..=65 => 1u64 << ((pattern - 2 + word + lane) % 64),
                    _ => seed,
                }
            })
        });
        let mut selected = state;
        run(&mut selected);
        if pattern == 0 {
            assert_eq!(selected, XKCP_ZERO_OUTPUT.map(|word| [word; VECTOR_LEN]));
        }
        let mut reference = state;
        scalar::permute_many(&mut reference);
        assert_eq!(selected, reference, "pattern {pattern}");
    }
}

// keep: (c) runtime-dispatched and architecture backends match scalar Keccak-f[1600]
#[test]
fn scalar_and_selected_backend_match_for_identical_states() {
    assert_backend_matches_scalar(permute);
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    {
        assert_backend_matches_scalar(super::arm::permute);
        #[cfg(feature = "std")]
        if std::arch::is_aarch64_feature_detected!("sha3") {
            assert_backend_matches_scalar(|state| {
                // SAFETY: runtime CPUID confirmed ARMv8.2-SHA3 support.
                unsafe { super::arm_sha3::permute(state) };
            });
        }
    }
    #[cfg(all(target_arch = "x86_64", target_endian = "little", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            assert_backend_matches_scalar(|state| {
                // SAFETY: runtime CPUID confirmed AVX2 support.
                unsafe { super::x86::permute_x8(state) };
            });
        }
        if std::arch::is_x86_feature_detected!("avx512f") {
            assert_backend_matches_scalar(|state| {
                // SAFETY: runtime CPUID confirmed AVX-512F support.
                unsafe { super::x86_avx512::permute(state) };
            });
        }
    }
}
