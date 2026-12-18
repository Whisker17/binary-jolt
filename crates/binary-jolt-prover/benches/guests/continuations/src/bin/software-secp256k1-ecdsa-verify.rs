#![cfg_attr(
    all(target_arch = "riscv64", target_os = "none"),
    no_std,
    no_main,
    feature(alloc_error_handler)
)]

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[path = "../../runtime.rs"]
mod runtime;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use continuation_guests::software_secp256k1_ecdsa_verify as workload;

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
fn main() {}
