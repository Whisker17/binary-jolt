use std::{
    collections::{btree_map::Entry, BTreeMap},
    error::Error,
};

use binary_jolt_arith::{Configuration, Layout, MAX_CHUNKS};
use binary_jolt_verifier::test_utils::grind_audit::hosted_cycle_phases;
use serde_json::{json, Value};

use super::{whir::exponents, Envelope};

#[derive(Default)]
pub(super) struct CycleRecords(BTreeMap<(u16, usize), [Envelope; 2]>);

impl CycleRecords {
    pub(super) fn records(
        &mut self,
        configuration: Configuration,
        mask: u64,
    ) -> Result<[Vec<Value>; 2], Box<dyn Error>> {
        let mut router = Vec::new();
        let mut reduction = Vec::new();
        if configuration == Configuration::RV64I {
            return Ok([router, reduction]);
        }
        for trace in exponents(mask) {
            let [cycles, terminal] = match self.0.entry((configuration.mask(), trace)) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let layout = Layout::new_with_configuration(
                        1,
                        configuration.min_log_ram(),
                        0,
                        configuration,
                    )?;
                    let mut bounds = hosted_cycle_phases(trace, &layout, false)?
                        .each_ref()
                        .map(|phases| Envelope::of(phases));
                    // The two address products have the same degree law. Their
                    // maximum depends only on the larger chunk count.
                    for count in 1..=MAX_CHUNKS {
                        let layout = Layout::new_with_configuration(
                            count,
                            configuration.min_log_ram(),
                            0,
                            configuration,
                        )?
                        .with_read_address_counts(count, layout.ram_ra().len())?;
                        for live in [false, true] {
                            let runs = hosted_cycle_phases(trace, &layout, live)?;
                            for (bound, phases) in bounds.iter_mut().zip(&runs) {
                                bound.enclose(&Envelope::of(phases));
                            }
                        }
                    }
                    entry.insert(bounds)
                }
            };
            let key = json!({"log_trace": trace});
            if configuration.zicclsm() {
                let mut record = cycles.clone().record(
                    "router.cycles",
                    &["Rounds"],
                    key.clone(),
                    json!({"kind": "bound", "argument": "native_or_occupied_straddle_member"}),
                );
                record["axes"] = json!({"straddle_live": [false, true]});
                router.push(record);
            }
            let mut record = terminal.clone().record(
                "reduce.cycles",
                &["Rounds"],
                key,
                json!({"kind": "bound", "argument": "native_or_single_hosted_family_member"}),
            );
            record["axes"] =
                json!({"live_family": [false, true], "max_address_chunks": MAX_CHUNKS});
            reduction.push(record);
        }
        Ok([router, reduction])
    }
}
