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
#[path = "../../straddle_mix.rs"]
mod straddle_mix;

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
use straddle_mix::straddle_mix as workload;

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
fn main() {}
