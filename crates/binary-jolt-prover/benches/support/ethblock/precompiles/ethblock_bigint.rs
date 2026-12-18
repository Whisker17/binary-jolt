//! Xbigint call tallies for the block precompile census.
//!
//! The census matches each bigint port event to its source row and counts
//! calls per class, per innermost attribution target, and per nominal window
//! of `2^t` source rows. The continuation planner can cut at different rows.

use super::{BenchError, Scope, ShadowStack, TARGETS};
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_verifier::{
    admission::descriptor::{rows::scoped_eth_block, RecordKey, INTEGER_SLOT},
    bitz::plan::IntegerClass,
};
use serde_json::{json, Value};
use std::{cmp::Reverse, collections::BTreeMap, io::Error as IoError};

/// Nominal window exponents of the block continuation sweep.
const WINDOW_LOG_T: [u32; 4] = [23, 24, 25, 26];

type Classes = [u64; BigintFlavour::COUNT];

#[derive(Default)]
pub(super) struct BigintCensus {
    calls: Classes,
    /// Innermost attribution target of each call; `None` outside every target.
    targets: BTreeMap<Option<usize>, Classes>,
    windows: [Vec<Classes>; WINDOW_LOG_T.len()],
}

impl BigintCensus {
    /// Counts one call whose instruction row is the expanded row `cycle`.
    pub(super) fn record(
        &mut self,
        flavour: BigintFlavour,
        cycle: usize,
        target: Option<usize>,
    ) -> Result<(), IoError> {
        let class = usize::from(flavour.index());
        if class >= BigintFlavour::COUNT {
            return Err(IoError::other("bigint flavour index outside the encoding"));
        }
        self.calls[class] += 1;
        self.targets
            .entry(target)
            .or_insert([0; BigintFlavour::COUNT])[class] += 1;
        for (windows, log_t) in self.windows.iter_mut().zip(WINDOW_LOG_T) {
            let window = cycle >> log_t;
            if windows.len() <= window {
                windows.resize(window + 1, [0; BigintFlavour::COUNT]);
            }
            windows[window][class] += 1;
        }
        Ok(())
    }

    pub(super) fn calls(&self) -> u64 {
        self.calls.iter().sum()
    }

    pub(super) fn report(&self, expanded: usize, record_domains: &Classes) -> Value {
        let classes = |counts: &Classes| -> BTreeMap<String, u64> {
            BigintFlavour::all()
                .map(|flavour| (name(flavour), counts[usize::from(flavour.index())]))
                .collect()
        };
        let class_rows: BTreeMap<_, _> = BigintFlavour::all()
            .map(|flavour| {
                let calls = self.calls[usize::from(flavour.index())];
                (
                    name(flavour),
                    json!({"prime_slot":flavour.prime_slot(), "inverse":flavour.is_inverse(),
                        "word":format!("{:#010x}", flavour.word()), "calls":calls,
                        "expanded_rows":calls}),
                )
            })
            .collect();
        let targets: BTreeMap<_, _> = self
            .targets
            .iter()
            .map(|(target, counts)| {
                let name = target.map_or("outside_targets", |index| TARGETS[index].0);
                (name, classes(counts))
            })
            .collect();
        let windows: Vec<_> = self
            .windows
            .iter()
            .zip(WINDOW_LOG_T)
            .map(|(windows, log_t)| window_report(windows, log_t, expanded, record_domains))
            .collect();
        json!({"calls":self.calls(), "record_domain_max":classes(record_domains),
            "classes":class_rows,
            "innermost_targets":targets, "windows":windows})
    }
}

impl ShadowStack {
    pub(super) fn innermost_target(&self) -> Option<usize> {
        self.spans.iter().rev().find_map(|span| match span.scope {
            Scope::Target(index) => Some(index),
            Scope::Field(_) | Scope::Phase(_) => None,
        })
    }
}

fn name(flavour: BigintFlavour) -> String {
    let operation = if flavour.is_inverse() {
        "invmod"
    } else {
        "mulmod"
    };
    format!("slot{}_{operation}", flavour.prime_slot())
}

fn window_report(
    windows: &[Classes],
    log_t: u32,
    expanded: usize,
    record_domains: &Classes,
) -> Value {
    let window_count = expanded.div_ceil(1 << log_t);
    let mut totals: Vec<u64> = windows.iter().map(|counts| counts.iter().sum()).collect();
    totals.resize(totals.len().max(window_count), 0);
    let (max_window, max_records) = totals
        .iter()
        .copied()
        .enumerate()
        .max_by_key(|&(window, records)| (records, Reverse(window)))
        .unwrap_or_default();
    let class_max: BTreeMap<_, _> = BigintFlavour::all()
        .map(|flavour| {
            let class = usize::from(flavour.index());
            let max = windows.iter().map(|counts| counts[class]).max();
            (name(flavour), max.unwrap_or(0))
        })
        .collect();
    // A window overflows when one class exceeds its own record domain.
    let over_domain = windows
        .iter()
        .filter(|counts| {
            counts
                .iter()
                .zip(record_domains)
                .any(|(count, max)| count > max)
        })
        .count();
    json!({"log_t":log_t, "windows":window_count,
        "windows_with_calls":totals.iter().filter(|&&records| records != 0).count(),
        "max_records":max_records, "max_window":max_window,
        "windows_over_record_domain":over_domain,
        "class_max_records":class_max, "records_per_window":totals})
}

/// The all-feature production record ceiling of each Xbigint class, for comparison
/// with measured chunk populations.
pub(super) fn record_domains() -> Result<Classes, BenchError> {
    let row = scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
    let mut domains = [0; BigintFlavour::COUNT];
    for (ordinal, domain) in domains.iter_mut().enumerate() {
        let class = IntegerClass::bigint_arithmetic(ordinal).ok_or("unassigned bigint class")?;
        let key = RecordKey {
            component_slot: INTEGER_SLOT,
            class_id: class.class_id() as u16,
        };
        *domain = row
            .fields()
            .record_domains
            .iter()
            .find(|domain| domain.key == key)
            .map(|domain| domain.max_real_records)
            .ok_or("no production bigint record domain for the census configuration")?;
    }
    Ok(domains)
}

#[cfg(test)]
mod tests;
