#![cfg(feature = "cuda")]

use binary_jolt_cuda as _;
use std::ffi::c_int;
use std::hint::black_box;

unsafe extern "C" {
    fn binary_jolt_preload_kernels() -> c_int;
}

#[test]
fn all_generated_preloads_link() {
    // Resolving the generated entry point pulls in every preload it calls.
    // Keep the function pointer live without invoking the CUDA runtime.
    let preload: unsafe extern "C" fn() -> c_int = binary_jolt_preload_kernels;
    let _ = black_box(preload);
}
