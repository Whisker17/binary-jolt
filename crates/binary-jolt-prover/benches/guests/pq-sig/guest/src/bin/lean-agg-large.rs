//! Aggregates raw leanXMSS and leanSPHINCS signatures (`pq_sig_guest::aggregate`) and writes the 32-byte claim
//! digest, with the 64 MiB I/O region that batches filling a 2^26-cycle proof need.
#![cfg_attr(all(target_arch = "riscv64", target_os = "none"), no_std, no_main)]

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[path = "../runtime.rs"]
mod runtime;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
#[unsafe(no_mangle)]
extern "C" fn guest_main() -> ! {
    runtime::run::<{ 64 << 20 }>(pq_sig_guest::aggregate)
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
fn main() {}
