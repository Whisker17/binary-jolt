//! Actual opening nonce values paired with their canonical schedule difficulties.

use binary_jolt_verifier::{
    commitment::{BitsGeometry, StaticGeometry},
    grinding::{GrindBits, PhasePrice, PhaseTable, RowSite},
    proof::stream::{ProofReads, ReadSection},
    whir::{
        error::WhirPhase,
        join::JoinContext,
        join_schedule::Selection,
        params::{OpeningSite, ParameterSet, Schedule},
    },
};
use serde_json::{json, Value};
use std::{collections::BTreeMap, error::Error, result::Result as StdResult};

type Result<T> = StdResult<T, Box<dyn Error>>;

#[derive(Default)]
struct Sites(Vec<(String, GrindBits)>);

impl Sites {
    fn push(&mut self, phase: String, bits: Option<GrindBits>) {
        if let Some(bits) = bits {
            self.0.push((phase, bits));
        }
    }

    fn opening(&mut self, name: &str, schedule: &Schedule, entrance: Option<usize>) {
        for site in schedule.grind_sites(false, entrance) {
            let OpeningSite::Grind {
                phase,
                level,
                round,
                bits,
            } = site
            else {
                continue;
            };
            let label = if Some(level) == entrance {
                format!("{name}.entrance")
            } else {
                format!("{name}.level{level}")
            };
            let phase = match phase {
                WhirPhase::Bridge => format!("{name}.bridge"),
                WhirPhase::Batch => format!("{label}.batch"),
                WhirPhase::Fold => format!("{label}.fold{round}"),
                WhirPhase::Positions => format!("{label}.positions"),
                WhirPhase::Closing => format!("{name}.closing.fold{round}"),
            };
            self.push(phase, bits);
        }
    }

    fn main(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        parameters: ParameterSet,
    ) -> Result<Self> {
        let mut sites = Self::default();
        let Some(static_geometry) = statics else {
            let trace = Schedule::public_trace(geometry, parameters)?;
            sites.push(
                "opening.bridge".into(),
                trace.parameters().bridge_grind_bits,
            );
            sites.opening("opening.trace", &trace, None);
            return Ok(sites);
        };
        let (selection, trace) = Selection::committed(JoinContext {
            geometry,
            static_geometry,
            parameters,
        })?;
        let statics = Schedule::static_opening(static_geometry)?;
        match selection {
            Selection::TwoRecursions => {
                sites.push(
                    "opening.bridge".into(),
                    trace.parameters().bridge_grind_bits,
                );
                sites.opening("opening.trace", &trace, None);
                sites.opening("opening.static", &statics, None);
            }
            Selection::Join(join) => {
                sites.push("opening.bridge".into(), join.bridge);
                sites.opening(
                    "opening.trace",
                    &trace,
                    Some(
                        join.trace_count
                            .checked_sub(1)
                            .ok_or("empty trace entrance")?,
                    ),
                );
                sites.opening(
                    "opening.static",
                    &statics,
                    Some(
                        join.static_count
                            .checked_sub(1)
                            .ok_or("empty static entrance")?,
                    ),
                );
                sites.push("opening.join.positions".into(), join.gq);
                sites.push("opening.join.batch".into(), join.gb);
                sites.opening("opening.join_tail", &join.tail, None);
            }
        }
        Ok(sites)
    }
}

pub struct Inventory {
    pub frontend: Vec<Value>,
    pub native: Vec<Value>,
    pub opening: Value,
}

pub fn actual(
    proof: &[u8],
    reads: &ProofReads,
    front: &PhaseTable,
    geometry: BitsGeometry,
    statics: Option<StaticGeometry>,
    parameter_set: u8,
) -> Result<Inventory> {
    let mut main = Sites::main(geometry, statics, ParameterSet::trace(parameter_set)?)?
        .0
        .into_iter();
    let mut keccak = front
        .priced_rows()
        .iter()
        .filter_map(|row| match (row.site, row.price) {
            (RowSite::Keccak(phase), PhasePrice::Field { applied_bits, .. })
                if applied_bits != 0 =>
            {
                Some((phase, applied_bits))
            }
            _ => None,
        });
    let mut histogram = BTreeMap::<u8, usize>::new();
    let mut frontend = Vec::new();
    let mut native = Vec::new();
    let mut openings = Vec::new();
    for (section, at, bits) in reads.nonce_sites() {
        let word = proof
            .get(at..)
            .and_then(|bytes| bytes.first_chunk::<8>())
            .ok_or("truncated nonce")?;
        let mut site = json!({"offset":at,"difficulty":bits.get(),"nonce":u64::from_le_bytes(*word),"encoded_bytes":word.len()});
        match section {
            ReadSection::Keccak => {
                let (phase, expected) = keccak.next().ok_or("extra Keccak grind")?;
                if expected != u32::from(bits.get()) {
                    return Err("Keccak nonce difficulty differs from the schedule".into());
                }
                site["phase"] = json!(format!("{phase:?}"));
                native.push(site);
            }
            ReadSection::Body => {
                site["site"] = json!(format!("body@{at}"));
                frontend.push(site);
            }
            ReadSection::MainOpening
            | ReadSection::AdviceOpening
            | ReadSection::AuxiliaryOpening => {
                let phase = if section == ReadSection::MainOpening {
                    let (phase, expected) = main.next().ok_or("extra opening grind")?;
                    if bits != expected {
                        return Err("opening nonce difficulty differs from the schedule".into());
                    }
                    phase
                } else {
                    format!("{section:?}@{at}")
                };
                *histogram.entry(bits.get()).or_default() += 1;
                site["phase"] = json!(phase);
                openings.push(site);
            }
        }
    }
    if main.next().is_some() || keccak.next().is_some() {
        return Err("verified grind count differs from the schedule".into());
    }
    if front.nonce_bits().eq(reads
        .nonce_sites()
        .filter_map(|(section, _, bits)| (section == ReadSection::Body).then_some(bits)))
    {
        for (site, (phase, _)) in frontend.iter_mut().zip(front.nonce_sites()) {
            site["site"] = json!(format!("{phase:?}"));
        }
    }
    Ok(Inventory {
        frontend,
        native,
        opening: json!({"nonce_count":openings.len(),"nonce_bytes":8 * openings.len(),
            "difficulty_histogram":histogram,"sites":openings}),
    })
}
