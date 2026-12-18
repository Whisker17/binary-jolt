#![no_main]

#[expect(
    dead_code,
    reason = "the reused std runtime includes optional entropy initialization"
)]
#[path = "../../../../../../crates/binary-jolt-keccak/rv-census/entropy.rs"]
mod entropy;
#[expect(
    dead_code,
    reason = "the shared runtime also serves larger input and allocation workloads"
)]
#[path = "../../../../../../crates/binary-jolt-keccak/rv-census/guest/src/runtime.rs"]
mod runtime;
#[cfg(feature = "runtime-contract")]
#[path = "../../runtime_workload.rs"]
mod runtime_workload;
#[path = "../../workload.rs"]
mod workload;

use envelope::INPUT_ADDRESS;
use workload::Workload;

// The shared runtime needs only these transport constants and the entropy bound.
mod envelope {
    use super::workload::INPUT_BYTES;
    pub use super::workload::OUTPUT_BYTES;

    pub const INPUT_LIMIT: usize = INPUT_BYTES;
    pub const INPUT_ADDRESS: usize =
        0x8000_0000 - (INPUT_LIMIT + OUTPUT_BYTES + 8).next_power_of_two();
    pub const OUTPUT_ADDRESS: usize = INPUT_ADDRESS + INPUT_LIMIT;
}
mod outer {
    pub const ENTROPY_LIMIT: usize = 1;
}

fn write_field(index: usize, value: u128) {
    runtime::output(2 * index, value as u64);
    runtime::output(2 * index + 1, (value >> 64) as u64);
}

#[no_mangle]
pub extern "C" fn guest_main() -> ! {
    // SAFETY: the host supplies two field elements and a mode in the fixed input region.
    let input: [u64; 5] = std::array::from_fn(|index| unsafe {
        std::ptr::read_volatile((INPUT_ADDRESS + index * 8) as *const u64)
    });
    let a = u128::from(input[0]) | (u128::from(input[1]) << 64);
    let b = u128::from(input[2]) | (u128::from(input[3]) << 64);
    let Some(workload) = Workload::from_mode(input[4]) else {
        runtime::finish(true)
    };
    match workload {
        Workload::Library => {
            for (index, value) in workload::evaluate(a, b).into_iter().enumerate() {
                write_field(index, value);
            }
        }
        Workload::DirectAbi => {
            #[cfg(feature = "accelerated")]
            direct_abi(a, b);
            #[cfg(not(feature = "accelerated"))]
            runtime::finish(true);
        }
        Workload::Operation(operation) => {
            write_field(0, workload::evaluate_operation(operation, a, b));
        }
        Workload::Gkr => {
            for (index, value) in workload::evaluate_gkr(a, b).into_iter().enumerate() {
                write_field(index, value);
            }
        }
        Workload::Lease => match workload::evaluate_lease() {
            Some(value) => write_field(0, value),
            None => runtime::finish(true),
        },
        #[cfg(feature = "prover")]
        Workload::GkrAccumulator => {
            for (index, value) in workload::evaluate_gkr_accumulator(a, b)
                .into_iter()
                .enumerate()
            {
                write_field(index, value);
            }
        }
        Workload::Services => {
            #[cfg(feature = "runtime-contract")]
            match runtime_workload::evaluate() {
                Some(values) => {
                    for (index, value) in values.into_iter().enumerate() {
                        write_field(index, value);
                    }
                    write_field(6, u128::from(runtime::entropy_consumed()));
                }
                None => runtime::finish(true),
            }
            #[cfg(not(feature = "runtime-contract"))]
            runtime::finish(true);
        }
    }
    runtime::finish(false)
}

#[cfg(feature = "accelerated")]
#[inline(never)]
fn direct_abi(a: u128, b: u128) {
    use jolt_platform::gf128::{self, Gf128};
    let a = Gf128::from_raw(a);
    let b = Gf128::from_raw(b);
    for (offset, result) in [
        gf128::mul(a, b),
        gf128::mul_add(a, a, b),
        gf128::horner(a, b, Gf128::from_raw(1)),
    ]
    .into_iter()
    .enumerate()
    {
        write_field(offset, result.to_raw());
    }
    for (offset, result) in aliases(a.to_raw(), b.to_raw()).into_iter().enumerate() {
        write_field(3 + offset, result);
    }
    let (a, b) = (a.to_raw(), b.to_raw());
    let left = [a, b, a ^ b, 1, b];
    let right = [b, 1, a, 1, a, 1];
    write_field(7, gf128::dot(&left[..4], &right).to_raw());
    write_field(8, gf128::dot(&left, &right).to_raw());
}

#[cfg(feature = "accelerated")]
fn aliases(a: u128, b: u128) -> [u128; 4] {
    macro_rules! run {
        ($flavour:literal, $dest:literal, $rs1:literal, $rs2:literal) => {{
            let low: u64;
            let high: u64;
            // SAFETY: all pair bases are admitted even, nonzero registers. Each
            // output aliases an input intentionally to check pre-instruction reads.
            unsafe {
                std::arch::asm!(
                    concat!(".insn r 0x0b, ", $flavour, ", 0x60, ", $dest, ", ", $rs1, ", ", $rs2),
                    inlateout("a0") a as u64 => low,
                    inlateout("a1") (a >> 64) as u64 => high,
                    inlateout("a2") b as u64 => _,
                    inlateout("a3") (b >> 64) as u64 => _,
                    options(nostack, nomem),
                );
            }
            u128::from(low) | (u128::from(high) << 64)
        }};
    }
    [
        run!("0", "a0", "a0", "a0"),
        run!("1", "a0", "a0", "a2"),
        run!("2", "a0", "a2", "a0"),
        run!("2", "a0", "a0", "a2"),
    ]
}
