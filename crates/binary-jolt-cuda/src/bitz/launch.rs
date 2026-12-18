#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
use crate::prime_word::PrimeConstants;

/// Logical P1 compact records or a bounded range of packed raw words. A compact
/// view reads wide bigint classes from `p[3]`, or from `p[0]` when `p[3]` is zero.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct BitzBitViewArgs {
    pub p: [u64; 4],
    pub rectangles: u64,
    pub bit_offset: u64,
    pub compact: u64,
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct TensorSubsetArgs {
    pub constants: PrimeConstants,
    pub factors: u64,
    pub tables: u64,
    pub rows: u64,
    pub row_log: u32,
    pub width: u32,
    pub blocks: u32,
    pub reserved: u32,
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct ResidentColumnArgs {
    pub view: BitzBitViewArgs,
    pub tables: u64,
    pub output: u64,
    pub output_word: u64,
    pub rows: u64,
    pub columns: u64,
    pub width: u32,
    pub blocks: u32,
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct ZeroRowsArgs {
    pub output: u64,
    pub offset: u64,
    pub words: u64,
    pub blocks: u32,
    pub reserved: u32,
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
const _: () = {
    assert!(size_of::<TensorSubsetArgs>() == 96);
    assert!(size_of::<ResidentColumnArgs>() == 104);
    assert!(size_of::<ZeroRowsArgs>() == 32);
};

#[cfg(feature = "cuda")]
#[expect(unsafe_code, reason = "CUDA ABI for the checked partial passes")]
unsafe extern "C" {
    pub(crate) fn binary_jolt_launch_bitz_partial_tensor_subsets(
        stream: *mut std::ffi::c_void,
        args: *const TensorSubsetArgs,
    ) -> i32;
    pub(crate) fn binary_jolt_launch_bitz_partial_resident_columns(
        stream: *mut std::ffi::c_void,
        args: *const ResidentColumnArgs,
    ) -> i32;
    pub(crate) fn binary_jolt_launch_bitz_partial_zero_rows(
        stream: *mut std::ffi::c_void,
        args: *const ZeroRowsArgs,
    ) -> i32;
}
