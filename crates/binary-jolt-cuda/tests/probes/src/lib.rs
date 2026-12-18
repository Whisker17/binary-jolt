//! CUDA probes used by the hardware conformance and benchmark tests.

#![cfg(feature = "cuda-probe")]

use std::ffi::{c_float, c_int, c_void};
use std::io::{Error, Result};
use std::num::NonZeroU32;
use std::time::Duration;

extern "C" {
    fn bjg_test_fold(src: *const c_void, dst: *mut c_void, n: usize) -> c_int;
    fn bjg_test_mul_chain(
        src: *const c_void,
        n: usize,
        factor_lo: u64,
        factor_hi: u64,
        rounds: u32,
        warmup: u32,
        repeats: u32,
        elapsed_ms: *mut c_float,
    ) -> c_int;
}

fn status(code: c_int) -> Result<()> {
    if code == 0 {
        Ok(())
    } else {
        Err(Error::other(format!("CUDA probe returned status {code}")))
    }
}

/// Runs the constant-fold regression using the production field header.
pub fn fold(input: &[u128]) -> Result<Vec<u128>> {
    let mut output = vec![0; input.len()];
    if input.is_empty() {
        return Ok(output);
    }
    // SAFETY: the host slices are disjoint and each spans input.len() u128s.
    // The probe completes both copies synchronously before returning.
    let code = unsafe {
        bjg_test_fold(
            input.as_ptr().cast(),
            output.as_mut_ptr().cast(),
            input.len(),
        )
    };
    status(code)?;
    Ok(output)
}

/// Times dependent F128 multiplications between two device events.
pub fn mul_chain(
    input: &[u128],
    factor: u128,
    rounds: u32,
    warmup: u32,
    repeats: NonZeroU32,
) -> Result<Duration> {
    let mut elapsed_ms = 0.0;
    // SAFETY: input spans input.len() u128s and elapsed_ms is writable for
    // the duration of the probe. The input copy completes before launch.
    let code = unsafe {
        bjg_test_mul_chain(
            input.as_ptr().cast(),
            input.len(),
            factor as u64,
            (factor >> 64) as u64,
            rounds,
            warmup,
            repeats.get(),
            &raw mut elapsed_ms,
        )
    };
    status(code)?;
    Duration::try_from_secs_f64(f64::from(elapsed_ms) * 1e-3).map_err(Error::other)
}
