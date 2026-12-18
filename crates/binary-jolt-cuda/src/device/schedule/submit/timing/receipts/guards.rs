//! Shared timing guard formulas, unrounded.
//!
//! Each helper returns the current unrounded forecast alongside any independent
//! historical or displayed guards that must be evaluated on the same exclusive
//! interval without double-charging wall time.

use super::Guard;
use crate::device::budget::{
    gf_read_slots, gf_value_slots, GF_READ_HISTORICAL_SLOTS, GF_VALUE_HISTORICAL_SLOTS,
};

const MIB: f64 = (1u64 << 20) as f64;
const BANDWIDTH_B_PER_MS: f64 = 1.79e9;
const PRODUCTS_PER_MS: f64 = 136.3e6;

/// Historical 32 MiB checkpoint validation forecast (`w(32 MiB) = 0.064930063... ms`).
pub const C_VALIDATE_HISTORICAL_BYTES: u64 = 32 << 20;
/// Historical RAM25 Middle foreground base before replacing `w(32 MiB)` with actual validation.
pub const RAM25_MIDDLE_FOREGROUND_BASE_MS: f64 = 13.183_697;

fn c_validate_ms(bytes: u64) -> f64 {
    // 4 kernel slots (0.004) + 1 compute submit (0.010) + 0.020 integer allowance = 0.034 ms.
    1.65 * (bytes as f64) / BANDWIDTH_B_PER_MS + 0.034
}

/// Computes `cuda.c.validate` logical bytes (`592*t + summary_write + summary_read + other`),
/// its unrounded forecast, and the independent historical 32 MiB guard.
pub fn c_validate_guards(
    checkpoints: u64,
    summary_write_bytes: u64,
    summary_read_bytes: u64,
    other_bytes: u64,
) -> Option<(u64, f64, [Guard; 1])> {
    let base = 592u64.checked_mul(checkpoints)?;
    let bytes = base
        .checked_add(summary_write_bytes)?
        .checked_add(summary_read_bytes)?
        .checked_add(other_bytes)?;
    let current = c_validate_ms(bytes);
    let historical = Guard::from_forecast(
        "c.validate.historical_32mib",
        c_validate_ms(C_VALIDATE_HISTORICAL_BYTES),
    );
    Some((bytes, current, [historical]))
}

/// Replaces the historical validation forecast inside RAM25 Middle foreground
/// while retaining the historical foreground guard on the same interval.
pub fn ram25_middle_foreground_guards(validate_predicted_ms: f64) -> (f64, [Guard; 1]) {
    let old = c_validate_ms(C_VALIDATE_HISTORICAL_BYTES);
    let current = RAM25_MIDDLE_FOREGROUND_BASE_MS - old + validate_predicted_ms;
    let historical = Guard::from_forecast(
        "c.ram25_middle_foreground.historical",
        RAM25_MIDDLE_FOREGROUND_BASE_MS,
    );
    (current, [historical])
}

/// GF25 Read work model (`70 + a - 1` slots from `joint.rs`) plus the fixed
/// 67-slot historical baseline and displayed `75.785` ms guards.
pub fn gf25_read_guards(t: u64, g: u64, slices: u16) -> Option<(f64, [Guard; 2])> {
    let slots = gf_read_slots(slices)?;
    let compute = 1.6 * (78.0 * t as f64 + 36.0 * g as f64 + 2.0 * MIB) / PRODUCTS_PER_MS;
    let current = compute + 0.002 * f64::from(slots);
    let guards = [
        Guard::from_forecast(
            "gf25.read.historical_67_slots",
            compute + 0.002 * f64::from(GF_READ_HISTORICAL_SLOTS),
        ),
        Guard::from_forecast("gf25.read.historical_displayed", 75.785),
    ];
    Some((current, guards))
}

/// GF25 Value work model (`53 + b - 1` slots from `joint.rs`) plus the fixed
/// 53-slot historical baseline and displayed `30.054` ms guards.
pub fn gf25_value_guards(t: u64, g: u64, slices: u16) -> Option<(f64, [Guard; 2])> {
    let slots = gf_value_slots(slices)?;
    let compute = 1.6 * (36.0 * t as f64 + 4.0 * g as f64 + MIB) / PRODUCTS_PER_MS;
    let current = compute + 0.002 * f64::from(slots);
    let guards = [
        Guard::from_forecast(
            "gf25.value.historical_53_slots",
            compute + 0.002 * f64::from(GF_VALUE_HISTORICAL_SLOTS),
        ),
        Guard::from_forecast("gf25.value.historical_displayed", 30.054),
    ];
    Some((current, guards))
}
