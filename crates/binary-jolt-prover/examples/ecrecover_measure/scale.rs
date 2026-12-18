#![expect(non_snake_case, reason = "uses the protocol's dimension names")]
use super::{call_counts, run_trace, Arm, CallCounts};
use crate::{memory_config, Result};
use binary_jolt_isa::DecodeMode;
use binary_jolt_trace::preprocess_with_configuration;
use ecrecover_guest::{batch, CAPACITY};
use serde_json::json;

const MIN_LOG_T: u8 = 16;

/// Traces each recovery alone, then for each `log_T` from [`MIN_LOG_T`] finds
/// the longest prefix of recoveries whose batch fits `2^log_T` rows. Each
/// single-record trace also runs the loop's entry once, so prefix sums of the
/// single-record cycles only estimate a batch; batch traces settle the count.
#[expect(clippy::print_stdout, reason = "one JSON record per trace size")]
pub(crate) fn scale(arm: Arm, elf: &[u8], max_log_T: u8) -> Result<()> {
    let program = preprocess_with_configuration(
        elf,
        memory_config(),
        DecodeMode::Strict,
        arm.configuration(),
    )?;
    let empty = run_trace(elf, &program, &batch::input(&[]))?;
    if empty.device.panic || empty.device.outputs != batch::digest([]) {
        return Err("the empty batch's digest differs from the host's".into());
    }
    let base = empty.dimensions.trace_length;
    let base_m = call_counts(&program.bytecode, &empty)?.m;
    drop(empty);
    let limit = 1_usize
        .checked_shl(u32::from(max_log_T))
        .ok_or("trace exponent exceeds the host word size")?;
    let mut recoveries = Vec::new();
    let mut costs: Vec<(usize, CallCounts)> = Vec::new();
    let mut total = base;
    while total <= limit && recoveries.len() < CAPACITY {
        let recovery = batch::recovery(recoveries.len() as u64).ok_or("k256 signing failed")?;
        let output = run_trace(elf, &program, &batch::input(&[recovery.signature]))?;
        if output.device.panic || output.device.outputs != batch::digest([recovery.key]) {
            return Err("guest recovery differs from k256".into());
        }
        let cycles = output.dimensions.trace_length - base;
        let mut counts = call_counts(&program.bytecode, &output)?;
        counts.m -= base_m;
        total += cycles;
        recoveries.push(recovery);
        costs.push((cycles, counts));
    }
    let range = |values: Vec<usize>| {
        let mean = values.iter().sum::<usize>() as f64 / values.len().max(1) as f64;
        json!({
            "min": values.iter().min(),
            "max": values.iter().max(),
            "mean": mean,
        })
    };
    let calls = |counts: &CallCounts| {
        (counts.mulmod.iter().sum::<u64>() + counts.invmod.iter().sum::<u64>()) as usize
    };
    println!(
        "{}",
        json!({
            "arm": arm.name(),
            "empty_batch_cycles": base,
            "recoveries_traced": costs.len(),
            "cycles_per_recovery": range(costs.iter().map(|(cycles, _)| *cycles).collect()),
            "xbigint_calls_per_recovery": range(costs.iter().map(|(_, c)| calls(c)).collect()),
            "invmod_per_recovery": range(
                costs.iter().map(|(_, c)| c.invmod.iter().sum::<u64>() as usize).collect()
            ),
            "m_records_per_recovery": range(costs.iter().map(|(_, c)| c.m).collect()),
        })
    );
    let fitting = |count: usize, bound: usize| -> Result<Option<(usize, CallCounts)>> {
        let prefix = recoveries.get(..count).ok_or("too few recoveries traced")?;
        let signatures: Vec<_> = prefix.iter().map(|recovery| recovery.signature).collect();
        let output = run_trace(elf, &program, &batch::input(&signatures))?;
        let keys = prefix.iter().map(|recovery| recovery.key);
        if output.device.panic || output.device.outputs != batch::digest(keys) {
            return Err(format!("the batch of {count} differs from k256").into());
        }
        let cycles = output.dimensions.trace_length;
        if cycles > bound {
            return Ok(None);
        }
        Ok(Some((cycles, call_counts(&program.bytecode, &output)?)))
    };
    for log_T in MIN_LOG_T..=max_log_T {
        let bound = 1_usize << log_T;
        let mut predicted = base;
        let mut count = costs
            .iter()
            .take_while(|(cycles, _)| {
                predicted += cycles;
                predicted <= bound
            })
            .count();
        let mut fit = None;
        while count > 0 && fit.is_none() {
            fit = fitting(count, bound)?;
            if fit.is_none() {
                count -= 1;
            }
        }
        while fit.is_some() && count < recoveries.len() {
            let Some(next) = fitting(count + 1, bound)? else {
                break;
            };
            count += 1;
            fit = Some(next);
        }
        if fit.is_some() && count == recoveries.len() && count < CAPACITY {
            return Err(
                format!("2^{log_T} rows fit more than the {count} recoveries traced").into(),
            );
        }
        let Some((cycles, counts)) = fit else {
            println!("{}", json!({ "log_T": log_T, "count": 0 }));
            continue;
        };
        println!(
            "{}",
            json!({
                "log_T": log_T,
                "count": count,
                "cycles": cycles,
                "fill": cycles as f64 / bound as f64,
                "mulmod": counts.mulmod,
                "invmod": counts.invmod,
                "m_records": counts.m,
            })
        );
    }
    Ok(())
}
