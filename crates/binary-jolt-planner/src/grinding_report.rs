//! The actual verifier schedules and calibrated grinding cost of public shapes.

#[cfg(feature = "test-utils")]
pub mod family_levels;

use crate::bitz_inventory::{Inventory, Site};
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::chains::Chains;
use binary_jolt_verifier::commitment::{BitsGeometry, StaticGeometry};
use binary_jolt_verifier::error::ProofDecodeError;
use binary_jolt_verifier::grinding::policy::GrindingClass;
use binary_jolt_verifier::grinding::{GrindBits, PhaseTable, MAX_GRINDING_BITS};
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::whir::error::{WhirError, WhirPhase};
use binary_jolt_verifier::whir::join::JoinContext;
use binary_jolt_verifier::whir::join_schedule::Selection;
use binary_jolt_verifier::whir::params::{OpeningSite, ParameterSet, Schedule};
use num::ToPrimitive;
use serde_json::{json, Value};
use thiserror::Error;

use crate::cost::Seconds;

#[derive(Debug, Error)]
pub enum CensusError {
    #[error(transparent)]
    Shape(#[from] ProofDecodeError),
    #[error(transparent)]
    Opening(#[from] WhirError),
    #[error("site {site} requires {bits} bits, above its maximum {maximum}")]
    Maximum {
        site: String,
        bits: u32,
        maximum: u32,
    },
    #[error("grinding report arithmetic overflow")]
    Overflow,
}

#[derive(Default)]
struct Census {
    sites: Vec<Value>,
    histogram: [u64; MAX_GRINDING_BITS as usize + 1],
}

impl Census {
    fn push(
        &mut self,
        site: String,
        bits: u32,
        count: usize,
        class: Option<GrindingClass>,
    ) -> Result<(), CensusError> {
        let maximum = class.map_or(MAX_GRINDING_BITS, GrindingClass::maximum);
        if bits > maximum {
            return Err(CensusError::Maximum {
                site,
                bits,
                maximum,
            });
        }
        let bucket = self
            .histogram
            .get_mut(bits as usize)
            .ok_or(CensusError::Overflow)?;
        *bucket = bucket
            .checked_add(count as u64)
            .ok_or(CensusError::Overflow)?;
        let class = class.map(|class| match class {
            GrindingClass::Default => "default",
            GrindingClass::BitzPrime => "bitz_prime",
        });
        self.sites
            .push(json!({"site":site,"bits":bits,"count":count,"class":class}));
        Ok(())
    }

    fn bit(&mut self, site: String, bits: Option<GrindBits>) -> Result<(), CensusError> {
        self.push(
            site,
            bits.map_or(0, |bits| u32::from(bits.get())),
            1,
            Some(GrindingClass::Default),
        )
    }

    fn schedule(
        &mut self,
        prefix: &str,
        schedule: &Schedule,
        bridge: bool,
        entrance: Option<usize>,
    ) -> Result<(), CensusError> {
        if let Some(level) = entrance {
            if schedule.levels().get(level).is_none() {
                return Err(CensusError::Opening(WhirError::InvalidSchedule { level }));
            }
        }
        for site in schedule.grind_sites(bridge, entrance) {
            let (name, bits) = match site {
                OpeningSite::CommitSamples(_) => (format!("{prefix}.commit_ood"), None),
                OpeningSite::Samples { level, .. } => (format!("{prefix}.level{level}.ood"), None),
                OpeningSite::Grind {
                    phase,
                    level,
                    round,
                    bits,
                } => {
                    let name = match phase {
                        WhirPhase::Bridge => format!("{prefix}.bridge"),
                        WhirPhase::Fold => format!("{prefix}.level{level}.fold{round}"),
                        WhirPhase::Positions => format!("{prefix}.level{level}.query"),
                        WhirPhase::Batch => format!("{prefix}.level{}.batch", level - 1),
                        WhirPhase::Closing => format!("{prefix}.closing{round}"),
                    };
                    (name, bits)
                }
            };
            self.bit(name, bits)?;
        }
        Ok(())
    }

    fn summary(&self) -> Result<Value, CensusError> {
        let hashes = self.histogram.iter().enumerate().skip(1).try_fold(
            0u128,
            |total, (bits, &count)| {
                total
                    .checked_add(u128::from(count) << bits)
                    .ok_or(CensusError::Overflow)
            },
        )?;
        let seconds = self.histogram.iter().enumerate().try_fold(
            Seconds::ZERO,
            |total, (bits, &count)| {
                let count = u32::try_from(count).map_err(|_| CensusError::Overflow)?;
                Ok::<_, CensusError>(total + Seconds::grinding(bits as u32) * count)
            },
        )?;
        let cpu_ms = seconds
            .to_rational()
            .to_f64()
            .ok_or(CensusError::Overflow)?
            * 1000.0;
        Ok(json!({"expected_hashes":hashes,"cpu_ms":cpu_ms,"histogram":self.histogram.to_vec()}))
    }
}

/// Report every grinding site from the verifier's selected schedules. Fq sites use
/// the interval's lower endpoint, bounding expected work before the prime is drawn.
/// Totals are observations. Only a per-site maximum can fail this report.
pub fn grinding_census(
    descriptor: &FamilyDescriptor,
    statics: Option<StaticGeometry>,
    parameters: ParameterSet,
) -> Result<Value, CensusError> {
    let mut forced = Census::default();
    let mut whir = Census::default();
    let mut prime = Census::default();
    let hosting = Hosting::for_staged_descriptor(descriptor)?;
    let shared_ticks = if descriptor.keccak_ports().is_empty() {
        false
    } else {
        let prepared = PreparedInteger::for_record_census(descriptor)?;
        let levels = descriptor
            .record_arithmetic(prepared.as_ref())
            .map(|arithmetic| &arithmetic.plan().schedule.levels);
        Chains::of_families(levels, descriptor)?.has_shared_ticks()
    };
    let front = PhaseTable::hosted(
        descriptor.log_T(),
        descriptor.layout(),
        statics.map(|s| s.log_image_words()),
        &hosting,
    )?
    .with_shared_ticks(shared_ticks);
    for (site, bits) in front.nonce_sites() {
        forced.push(format!("front.{site:?}"), u32::from(bits.get()), 1, None)?;
    }
    let mut auxiliary = false;
    if let Some(inventory) = Inventory::for_descriptor(descriptor)? {
        for event in inventory.events() {
            auxiliary |= event.site == Site::AuxiliaryBridge;
            if matches!(event.site, Site::Membership | Site::PointerCertificate) {
                continue;
            }
            let class = event.site.grinding_class();
            let census = match class {
                Some(GrindingClass::BitzPrime) => &mut prime,
                Some(GrindingClass::Default) => &mut whir,
                None => &mut forced,
            };
            let name = match event.site {
                Site::Keccak(phase) => format!("keccak.{phase:?}"),
                site => format!("integer.{site:?}"),
            };
            census.push(name, event.bits, event.count, class)?;
        }
    }
    let geometry = BitsGeometry {
        log_rows: descriptor.placement().log_rows(),
    };
    let format = if let Some(static_geometry) = statics {
        let (selection, trace) = Selection::committed(JoinContext {
            geometry,
            static_geometry,
            parameters,
        })?;
        let static_schedule = Schedule::static_opening(static_geometry)?;
        match selection {
            Selection::TwoRecursions => {
                whir.schedule("trace", &trace, true, None)?;
                whir.schedule("static", &static_schedule, false, None)?;
                "two recursions"
            }
            Selection::Join(join) => {
                if trace.commit_samples() != 0 {
                    whir.bit("trace.commit_ood".into(), None)?;
                }
                whir.bit("joint.bridge".into(), join.bridge)?;
                whir.schedule(
                    "trace",
                    &trace,
                    false,
                    Some(
                        join.trace_count
                            .checked_sub(1)
                            .ok_or(WhirError::InvalidSchedule { level: 0 })?,
                    ),
                )?;
                whir.schedule(
                    "static",
                    &static_schedule,
                    false,
                    Some(
                        join.static_count
                            .checked_sub(1)
                            .ok_or(WhirError::InvalidSchedule { level: 0 })?,
                    ),
                )?;
                whir.bit("joint.query".into(), join.gq)?;
                whir.bit("joint.batch".into(), join.gb)?;
                if join.tail.commit_samples() != 0 {
                    whir.bit("joint.ood".into(), None)?;
                }
                whir.schedule("tail", &join.tail, false, None)?;
                "slice join"
            }
        }
    } else {
        let trace = if auxiliary {
            Schedule::nonterminal_trace(geometry, parameters)?
        } else {
            Schedule::public_trace(geometry, parameters)?
        };
        whir.schedule("trace", &trace, true, None)?;
        "public"
    };
    let mut total = Census::default();
    for census in [&forced, &whir, &prime] {
        for (total, count) in total.histogram.iter_mut().zip(census.histogram) {
            *total = total.checked_add(count).ok_or(CensusError::Overflow)?;
        }
    }
    Ok(json!({
        "log_T":descriptor.log_T(),"trace_rows":geometry.log_rows,"format":format,
        "prime_pricing":"interval lower endpoint", "forced":forced.summary()?,
        "default":whir.summary()?,"bitz_prime":prime.summary()?,"total":total.summary()?,
        "sites":forced.sites.into_iter().chain(whir.sites).chain(prime.sites).collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use super::*;

    #[test]
    fn class_maxima_reject_only_the_sites_that_exceed_them() {
        let mut census = Census::default();
        for (class, maximum) in [
            (
                Some(GrindingClass::Default),
                GrindingClass::Default.maximum(),
            ),
            (
                Some(GrindingClass::BitzPrime),
                GrindingClass::BitzPrime.maximum(),
            ),
            (None, MAX_GRINDING_BITS),
        ] {
            assert!(census.push("boundary".into(), maximum, 1, class).is_ok());
            assert!(matches!(
                census.push("over".into(), maximum + 1, 1, class),
                Err(CensusError::Maximum { .. })
            ));
        }
    }

    #[test]
    fn large_totals_remain_reportable() {
        let mut census = Census::default();
        census
            .push("forced".into(), MAX_GRINDING_BITS, 1_000_000, None)
            .unwrap();
        assert_eq!(
            census.summary().unwrap()["expected_hashes"],
            1_000_000u64 << MAX_GRINDING_BITS
        );
    }
}
