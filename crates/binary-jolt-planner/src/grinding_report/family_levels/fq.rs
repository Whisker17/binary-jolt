use std::{
    collections::{btree_map::Entry, BTreeMap, BTreeSet},
    error::Error,
};

use binary_jolt_verifier::{
    admission::descriptor::{RegistrationDescriptor, INTEGER_SLOT},
    bitz::plan::{BitzConfiguration, FqSites, IntegerClass, PrimeSource, MAX_PRIME_PHASE_BLOCKS},
    test_utils::grind_audit::fq_duplex_bound,
};
use num::{BigInt, BigRational};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::{projection_error, upper_dyadic, whir::exponents, Envelope};
use crate::compose::Bound;

#[derive(Default, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Axes {
    defects: BTreeSet<u32>,
    log_records_max: u8,
    log_bits_max: u8,
    log_prime_rows_max: u8,
    equation_slots_max: usize,
    absent: bool,
}

impl Axes {
    pub(super) fn extend(&mut self, row: &RegistrationDescriptor) -> Result<(), Box<dyn Error>> {
        let fields = row.fields();
        let (mut padded, mut equations) = (0u64, 0);
        let mut absent = true;
        let version = if fields.configuration.xbigint() {
            BitzConfiguration::Xbigint
        } else {
            BitzConfiguration::Default
        }
        .parameters();
        let trace = exponents(fields.sizes.trace_bits)
            .last()
            .ok_or("missing trace mask")?;
        for domain in &fields.record_domains {
            if domain.key.component_slot != INTEGER_SLOT || domain.present_log_rows == 0 {
                continue;
            }
            let class = IntegerClass::ALL
                .get(usize::from(domain.key.class_id))
                .ok_or("missing integer record class")?
                .descriptor();
            let max = 1u64
                << (domain.present_log_rows.ilog2() as usize)
                    .min(trace)
                    .min(usize::from(domain.key_log_rows_max));
            let live = max.min(domain.max_real_records);
            if live != 0 {
                padded += live.next_power_of_two();
                equations += class.fq_rows as usize;
                absent &= domain.allow_absent;
                let _ = self.defects.insert(class.defect_bits);
            }
        }
        if padded != 0 {
            let log_records = padded.next_power_of_two().ilog2() as u8;
            self.log_records_max = self.log_records_max.max(log_records.min(version.log_n_max));
            self.log_bits_max = self.log_bits_max.max(version.log_n_max);
            self.log_prime_rows_max = self.log_prime_rows_max.max(version.r_log_cap);
            self.equation_slots_max = self.equation_slots_max.max(equations);
            self.absent |= absent;
        }
        Ok(())
    }

    pub(super) fn records(
        self,
        cache: &mut BTreeMap<Self, [Value; 2]>,
    ) -> Result<Vec<Value>, Box<dyn Error>> {
        if self.defects.is_empty() {
            return Ok(Vec::new());
        }
        let records = match cache.entry(self) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let records = entry.key().project()?;
                entry.insert(records)
            }
        };
        Ok(records.to_vec())
    }

    fn project(&self) -> Result<[Value; 2], Box<dyn Error>> {
        let (mut prime, mut fq) = (None, None);
        if self.absent {
            enclose(&mut fq, Envelope::of(&[]));
        }
        let rows = (0..=self.log_records_max)
            .into_par_iter()
            .map(|m| self.row(m).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        for [projection, prices] in rows {
            if let Some(next) = projection {
                enclose(&mut prime, next);
            }
            if let Some(next) = prices {
                enclose(&mut fq, next);
            }
        }
        if self.absent {
            enclose(&mut prime, Envelope::of(&[]));
        }
        let axes = json!({
            "log_records_max": self.log_records_max,
            "log_logical_bits_max": self.log_bits_max,
            "log_prime_rows_max": self.log_prime_rows_max,
            "defect_bits": self.defects,
            "equation_slots_max": self.equation_slots_max,
            "allow_absent": self.absent,
        });
        let mut projection = prime.ok_or("missing P3 candidates")?.record(
            "spartan.integer-prime",
            &["PrimeProjection"],
            json!({}),
            json!({"kind": "bound", "argument": "P3_choice_over_P5_row_caps",
                "inputs": {"maximum_phase_blocks": MAX_PRIME_PHASE_BLOCKS}}),
        );
        let mut rows = fq.ok_or("missing P4 candidates")?.record(
            "spartan.integer-piop",
            &[
                "IntegerOuter",
                "IntegerOuterRound",
                "IntegerInner",
                "IntegerInnerRound",
            ],
            json!({}),
            json!({"kind": "bound", "argument": "first_odd_q_per_constant_live_grind_interval"}),
        );
        projection["axes"] = axes.clone();
        rows["axes"] = axes;
        Ok([projection, rows])
    }

    fn row(&self, m: u8) -> Result<[Option<Envelope>; 2], Box<dyn Error>> {
        let (mut prime, mut fq) = (None, None);
        for n in m.max(1)..=self.log_bits_max {
            for guards in [false, true] {
                let sites = FqSites::for_geometry(m, n, guards);
                let [absorbed, squeezed, longest] =
                    fq_duplex_bound(sites, self.equation_slots_max)?;
                for r in 1..=n.min(self.log_prime_rows_max) {
                    for &defect in &self.defects {
                        let Some(source) = PrimeSource::domain_candidate(defect, r, sites)? else {
                            continue;
                        };
                        enclose(&mut prime, prime_bound(source, defect)?);
                        for q in source.price_interval_starts(sites)? {
                            let mut bound = Bound::of(&[]);
                            for (loss, count, bits) in sites.priced(source.fq_grind(sites, q)?) {
                                let error =
                                    BigRational::new_raw(BigInt::from(loss), BigInt::from(q));
                                bound = bound.then(&Bound::repeated(
                                    u32::from(bits),
                                    upper_dyadic(&error)?,
                                    count as usize,
                                ));
                            }
                            enclose(
                                &mut fq,
                                Envelope {
                                    bound,
                                    absorbed,
                                    squeezed,
                                    longest,
                                },
                            );
                        }
                    }
                }
            }
        }
        Ok([prime, fq])
    }
}

fn enclose(current: &mut Option<Envelope>, next: Envelope) {
    if let Some(current) = current {
        current.enclose(&next);
    } else {
        *current = Some(next);
    }
}

fn prime_bound(source: PrimeSource, defect: u32) -> Result<Envelope, Box<dyn Error>> {
    let mut bound = Envelope::of(&[]);
    if let PrimeSource::Sampled {
        projection_grind, ..
    } = source
    {
        let (error, _, _) = projection_error(source, defect)?;
        bound.bound = Bound::of(&[(u32::from(projection_grind), upper_dyadic(&error)?)]);
        bound.absorbed += usize::from(projection_grind != 0);
        bound.squeezed = MAX_PRIME_PHASE_BLOCKS as usize;
        bound.longest = bound.squeezed;
    }
    Ok(bound)
}
