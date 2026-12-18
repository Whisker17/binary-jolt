use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

use binary_jolt_arith::{Configuration, LOG_ROW_WORDS};
use binary_jolt_verifier::{
    admission::{
        descriptor::RegistrationDescriptor,
        wire_bound::{BackendWireBound, OpeningWireBound},
    },
    commitment::{BitsGeometry, StaticGeometry},
    test_utils::grind_audit::{
        committed_windows, whir_duplex_squeezes, whir_single_duplex_squeezes, WhirSqueezes,
    },
    whir::{
        join::JoinContext,
        params::{ParameterSet, Schedule},
    },
};
use serde_json::{json, Value};

use super::{WhirPhase, WhirSite, BOUND_PRECISION};
use crate::{
    certificate::Certified,
    compose::Bound,
    exact::Dyadic,
    join::{self, Choice},
    row::{Row, RowId},
};

pub(super) fn exponents(mask: u64) -> impl Iterator<Item = usize> {
    (0..u64::BITS as usize).filter(move |&n| mask & (1 << n) != 0)
}

pub(super) fn single_prices(
    certificate: &Certified,
    geometry: BitsGeometry,
    parameters: ParameterSet,
) -> Result<[Vec<WhirPhase>; 2], Box<dyn Error>> {
    let id = RowId::Trace {
        t: geometry.log_rows.try_into()?,
        set: parameters,
    };
    let row = certificate
        .traces()
        .iter()
        .chain(certificate.auxiliary())
        .find(|row| row.id == id)
        .ok_or_else(|| format!("missing certified WHIR row {id}"))?;
    Ok([row.commit_phases(), row.opening_phases(false)])
}

pub(super) struct WhirRecords<'a> {
    certificate: &'a Certified,
    records: BTreeMap<String, Value>,
    ids: BTreeMap<(u8, usize, Option<usize>), String>,
}

impl<'a> WhirRecords<'a> {
    pub(super) fn new(certificate: &'a Certified) -> Self {
        Self {
            certificate,
            records: BTreeMap::new(),
            ids: BTreeMap::new(),
        }
    }

    pub(super) fn finish(self) -> BTreeMap<String, Value> {
        self.records
    }

    pub(super) fn for_descriptor(
        &mut self,
        row: &RegistrationDescriptor,
    ) -> Result<BTreeSet<String>, Box<dyn Error>> {
        let fields = row.fields();
        let parameters = fields.parameter_set.try_into()?;
        let mut ids = BTreeSet::new();
        for trace in exponents(fields.sizes.committed_row_bits) {
            if fields.program_modes == 1 {
                let _ = ids.insert(self.record(parameters, trace, None)?);
            } else {
                for statics in exponents(fields.sizes.static_row_bits) {
                    let _ = ids.insert(self.record(parameters, trace, Some(statics))?);
                }
            }
        }
        Ok(ids)
    }

    pub(super) fn single_record(
        &mut self,
        geometry: BitsGeometry,
        parameters: ParameterSet,
        prefix: &str,
    ) -> Result<String, Box<dyn Error>> {
        let name = format!(
            "{prefix}/{}/{}/terminal",
            parameters.id(),
            geometry.log_rows
        );
        if self.records.contains_key(&name) {
            return Ok(name);
        }
        let schedule = Schedule::public_trace(geometry, parameters)?;
        let [commit, open] = single_prices(self.certificate, geometry, parameters)?;
        let counts = whir_single_duplex_squeezes(&schedule)?;
        let opening = OpeningWireBound::for_schedule(&schedule)?;
        let record = json!({
            "axes": {"log_auxiliary_rows": geometry.log_rows},
            "selection": {"kind": "terminal"},
            "parameter_set": parameters.id(),
            "rule": "selected_certified_schedule",
            "commit": {
                "price": phase_bound(commit),
                "absorbed_blocks": 32,
                "squeezed_blocks": counts.commitment,
                "max_phase_blocks": counts.commitment,
                "other_queries": 0,
            },
            "opening": opening_record(open, opening, &counts)?,
        });
        let _ = self.records.insert(name.clone(), record);
        Ok(name)
    }

    fn record(
        &mut self,
        set: u8,
        trace_rows: usize,
        static_rows: Option<usize>,
    ) -> Result<String, Box<dyn Error>> {
        let key = (set, trace_rows, static_rows);
        if let Some(id) = self.ids.get(&key) {
            return Ok(id.clone());
        }
        let parameters = ParameterSet::trace(set)?;
        let geometry = BitsGeometry {
            log_rows: trace_rows,
        };
        let statics = static_rows
            .map(|rows| StaticGeometry::new(rows - 1, LOG_ROW_WORDS))
            .transpose()?;
        let (id, selected, source, commit, open, backend) = if let Some(static_geometry) = statics {
            let context = JoinContext {
                geometry,
                static_geometry,
                parameters,
            };
            let (choice, source, commit, open) = join::selected_phases(self.certificate, context)?;
            // Omitting the image deletes alpha_I and
            // lambda_S from the bridge only. No nonce or phase moves.
            let one = committed_windows(context, false)?;
            let two = committed_windows(context, true)?;
            let mut expected = commit.iter().map(|p| p.bits).chain(
                physical_phases(open.clone())
                    .into_iter()
                    .map(|(bits, _)| bits),
            );
            let mut one = one.enumerate();
            for (index, (bits, fields)) in two.enumerate() {
                let removed = if index == commit.len() { 2 } else { 0 };
                if expected.next() != Some(bits)
                    || fields <= removed
                    || one.next() != Some((index, (bits, fields - removed)))
                {
                    return Err(
                        format!("joint window mismatch at {context:?}, phase {index}").into(),
                    );
                }
            }
            if one.next().is_some() || expected.next().is_some() {
                return Err("incomplete committed schedule".into());
            }
            let prefix = format!(
                "c/{set}/{trace_rows}/{}/{}",
                static_geometry.log_rows(),
                source.set.id()
            );
            let (id, selected) = match choice {
                Choice::TwoRecursions { .. } => {
                    (format!("{prefix}/two"), json!({"kind": "two_recursions"}))
                }
                Choice::SliceJoin(join) => (
                    format!(
                        "{prefix}/join/{}/{}/{}/{}",
                        join.it,
                        join.js,
                        join.tail.id(),
                        join.m
                    ),
                    json!({"kind": "slice_join", "trace_levels": join.it, "static_levels": join.js,
                        "tail_parameter_set": join.tail.id(), "tail_log_rows": join.m}),
                ),
            };
            let backend = BackendWireBound::committed(context, Configuration::RV64I)?;
            (id, selected, source.set, commit, open, backend)
        } else {
            let id = RowId::Trace {
                t: trace_rows.try_into()?,
                set: parameters,
            };
            let row = self
                .certificate
                .traces()
                .iter()
                .find(|row| row.id == id)
                .ok_or_else(|| format!("missing certified WHIR row {id}"))?;
            (
                format!("p/{set}/{trace_rows}"),
                json!({"kind": "public"}),
                parameters,
                row.commit_phases(),
                row.opening_phases(false),
                BackendWireBound::public(geometry, parameters)?,
            )
        };
        let counts = whir_duplex_squeezes(geometry, parameters, statics)?;
        let mut skeleton_key = json!({"log_committed_rows": trace_rows});
        if let Some(rows) = static_rows {
            skeleton_key["log_static_rows"] = json!(rows);
        }
        let before_auxiliary = statics.is_none().then(|| {
            let mut prefix = open.clone();
            Row::remove_terminal(&mut prefix);
            phase_bound(prefix)
        });
        let mut record = json!({
            "skeleton_key": skeleton_key,
            "selection": selected,
            "trace_parameter_set": source.id(),
            "rule": "selected_certified_schedule",
            "commit": {
                "price": phase_bound(commit),
                "absorbed_blocks": backend.framed_commitment_bytes,
                "squeezed_blocks": counts.commitment,
                "max_phase_blocks": counts.commitment,
                "other_queries": 0,
            },
            "opening": opening_record(open, backend.opening, &counts)?,
        });
        if let Some(price) = before_auxiliary {
            record["before_auxiliary"] = price;
        }
        let _ = self.records.insert(id.clone(), record);
        let _ = self.ids.insert(key, id.clone());
        Ok(id)
    }
}

fn opening_record(
    phases: Vec<WhirPhase>,
    opening: OpeningWireBound,
    counts: &WhirSqueezes,
) -> Result<Value, Box<dyn Error>> {
    let absorbed = opening.transcript_bytes(counts.opening_grinds)?;
    Ok(json!({
        "price": phase_bound(phases),
        "absorbed_blocks": absorbed,
        "squeezed_blocks": counts.opening,
        "max_phase_blocks": counts.longest_opening,
        "other_queries": opening.merkle_permutations,
    }))
}

fn physical_phases(phases: Vec<WhirPhase>) -> Vec<(u32, Dyadic)> {
    let mut priced: Vec<(u32, Dyadic)> = Vec::new();
    let mut positions = false;
    for phase in phases {
        let batch = matches!(
            phase.site,
            WhirSite::Batching(_)
                | WhirSite::BatchingSampled(_)
                | WhirSite::JoinBatching
                | WhirSite::JoinBatchingSampled
        );
        if let Some((_, error)) = priced
            .last_mut()
            .filter(|_| positions && batch && phase.bits == 0)
        {
            *error = &*error + &phase.error;
        } else {
            priced.push((phase.bits, phase.error));
        }
        positions = matches!(
            phase.site,
            WhirSite::Positions(_) | WhirSite::CommonEntrancePositions
        );
    }
    priced
}

pub(super) fn physical_bound(phases: Vec<WhirPhase>) -> Bound {
    Bound::of(&physical_phases(phases))
}

fn phase_bound(phases: Vec<WhirPhase>) -> Value {
    let bound = physical_bound(phases);
    json!({
        "bits_min": bound.bits,
        "eta_max": bound.eta.ceil_scaled(BOUND_PRECISION).to_string(),
        "fv_max": bound.fv.ceil_scaled(BOUND_PRECISION).to_string(),
    })
}
