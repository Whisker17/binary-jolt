mod advice;
mod binary;
mod bitz;
mod bootstrap;
mod fq;
mod joint;
mod keccak;
mod memory;
mod native;
mod ports;
mod reader;
mod render;
mod rounds;
#[cfg(test)]
mod tests;
mod whir;

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt::Arguments;
use std::sync::LazyLock;
use std::time::Instant;

use binary_jolt_arith::family::planner::PLACEMENT_RULE_VERSION;
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::admission::descriptor::RegistrationDescriptor;
use binary_jolt_verifier::admission::wire_bound::BackendWireBound;
use binary_jolt_verifier::bitz::plan::{
    PrimeSource, BUDGETED_PRIME_RAW_DRAWS, MAX_PRIME_CANDIDATES, MAX_PRIME_PHASE_BLOCKS,
};
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::format::FORMAT_EPOCH;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::test_utils::grind_audit::{
    Audit, BinaryPhase, Phase, PhaseLoss, MAX_PRODUCT_DRAWS,
};
use binary_jolt_verifier::test_utils::snapshot_inventory::{
    snapshot_inventories, snapshot_inventory, SnapshotDuplex,
};
use binary_jolt_verifier::test_utils::transcript_inventory::DuplexEventInventory;
use binary_jolt_verifier::whir::join::JoinContext;
use binary_jolt_verifier::whir::params::{ParameterSet, TraceOpening};
use binary_jolt_verifier::whir::WhirBits;
use num::{BigInt, BigRational, Integer, One, Zero};
use serde_json::{json, Value};

use crate::bitz_inventory::{Inventory, Site};
use crate::certificate::{check, Certified};
use crate::compose::Bound;
use crate::emit::parse_manifest;
use crate::exact::{bits_for, Dyadic, FIELD_BITS};
use crate::phases::{Phase as WhirPhase, Site as WhirSite};
use crate::row::{Row, RowId};
use crate::search::parameter_sets;
pub use bootstrap::bootstrap;
pub use reader::{continuation_file, render_certificate};
#[cfg(test)]
use render::validate_segment_coverage;
use render::{canonical, input_manifest_digest};
pub use render::{check_bytes, publish, render, shortfalls};
use whir::exponents;

const WHIR_MANIFEST: &str = include_str!("../../../../scripts/binary_jolt_johnson_schedules.json");

fn certified_schedules() -> Result<Certified, Box<dyn Error>> {
    Ok(check(&parse_manifest(WHIR_MANIFEST, &parameter_sets())?)?)
}

fn roles(row: &RegistrationDescriptor) -> Vec<Role> {
    let mut roles = vec![Role::Single];
    if row.permits_chunk_roles() {
        roles.extend([Role::First, Role::Middle, Role::Last]);
    }
    roles
}

fn cell_key(row: &RegistrationDescriptor) -> Value {
    let fields = row.fields();
    json!({
        "commitment_backend": fields.commitment_backend,
        "configuration": fields.configuration.mask(),
        "continuation_scope": format!("{:?}", fields.continuation_scope),
        "hash_suite": fields.hash_suite,
        "parameter_set": fields.parameter_set,
        "placement_rule_version": PLACEMENT_RULE_VERSION,
        "program_mode": fields.program_modes,
        "route": row.route().map(|route| format!("{route:?}")),
    })
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;

    let mut encoded = String::new();
    for byte in bytes {
        let _ = write!(encoded, "{byte:02x}");
    }
    encoded
}

fn domain(name: &str, row: &RegistrationDescriptor) -> Value {
    let fields = row.fields();
    let sizes = fields.sizes;
    let caps = fields.statement_caps;
    let policy = fields.native_policy;
    let records: Vec<_> = fields
        .record_domains
        .iter()
        .map(|record| {
            json!({
                "allow_absent": record.allow_absent,
                "class_id": record.key.class_id,
                "component_slot": record.key.component_slot,
                "key_log_rows_max": record.key_log_rows_max,
                "max_real_records": record.max_real_records,
                "present_log_rows_mask": record.present_log_rows,
            })
        })
        .collect();
    json!({
        "name": name,
        "descriptor_digest": hex(&row.digest().0),
        "supports_single_advice": row.supports_single_advice(),
        "permitted_roles": roles(row).iter().map(|role| format!("{role:?}")).collect::<Vec<_>>(),
        "size_masks": {
            "bytecode": sizes.bytecode_bits,
            "committed_rows": sizes.committed_row_bits,
            "image": sizes.image_bits,
            "ram": sizes.ram_bits,
            "static_rows": sizes.static_row_bits,
            "trace": sizes.trace_bits,
        },
        "native_policy": {
            "digit_count_max": policy.digit_count_max,
            "digit_width_max": policy.digit_width_max,
            "native_sheets_max": policy.native_sheets_max,
        },
        "statement_caps": {
            "advice_bytes_max": caps.advice_bytes_max,
            "chunk_count_max": caps.chunk_count_max,
            "public_io_words_max": caps.public_io_words_max,
            "snapshot_bits_max": caps.snapshot_bits_max,
        },
        "resource_caps": {
            "expanded_coefficients": fields.caps.expanded_coefficients.to_string(),
            "pointer_read_entries": fields.caps.pointer_read_entries.to_string(),
            "tiles": fields.caps.tiles.to_string(),
        },
        "record_domains": records,
    })
}

fn inventory(row: &DuplexEventInventory) -> Value {
    json!({
        "absorb_blocks": row.absorb_blocks,
        "absorb_bytes": row.absorb_bytes,
        "absorb_calls": row.absorb_calls,
        "max_phase_blocks": row.max_phase_blocks,
        "max_phase_bytes": row.max_phase_bytes,
        "phases": row.phases.len(),
        "raw_squeeze_bytes": row.raw_squeeze_bytes,
        "raw_squeeze_calls": row.raw_squeeze_calls,
        "squeeze_bytes": row.squeeze_bytes,
        "squeeze_blocks": row.squeeze_blocks,
        "squeeze_calls": row.squeeze_calls,
    })
}

fn rational(value: &BigRational) -> Value {
    json!({"numerator": value.numer().to_string(), "denominator": value.denom().to_string()})
}

fn read_rational(value: &Value) -> Result<BigRational, Box<dyn Error>> {
    let numerator: BigInt = value["numerator"]
        .as_str()
        .ok_or("missing rational numerator")?
        .parse()?;
    let denominator: BigInt = value["denominator"]
        .as_str()
        .ok_or("missing rational denominator")?
        .parse()?;
    if numerator < BigInt::zero() || denominator <= BigInt::zero() {
        return Err("invalid pre-grind error".into());
    }
    Ok(BigRational::new(numerator, denominator))
}

const BOUND_PRECISION: u64 = 256;

fn upper_dyadic(value: &BigRational) -> Result<Dyadic, Box<dyn Error>> {
    let ceiling = (value.numer() << BOUND_PRECISION).div_ceil(value.denom());
    let numerator = ceiling.to_biguint().ok_or("negative error")?;
    Ok(Dyadic::new(numerator, BOUND_PRECISION))
}

#[derive(Clone)]
struct Envelope {
    bound: Bound,
    absorbed: usize,
    squeezed: usize,
    longest: usize,
}

impl Envelope {
    fn of(phases: &[BinaryPhase]) -> Self {
        let priced = phases
            .iter()
            .filter(|phase| phase.loss != 0 || phase.bits != 0)
            .map(|phase| (phase.bits, Dyadic::units(phase.loss)));
        let mut envelope = Self {
            bound: Bound::of_iter(priced),
            absorbed: 0,
            squeezed: 0,
            longest: 0,
        };
        envelope.include_inventory(phases);
        envelope
    }

    fn include_inventory(&mut self, phases: &[BinaryPhase]) {
        let mut absorbed = 0;
        let mut squeezed = 0;
        for phase in phases {
            absorbed += phase.absorbed_blocks;
            squeezed += phase.squeezed_blocks;
            self.longest = self.longest.max(phase.squeezed_blocks);
        }
        self.absorbed = self.absorbed.max(absorbed);
        self.squeezed = self.squeezed.max(squeezed);
    }

    fn enclose(&mut self, next: &Self) {
        self.bound.enclose(&next.bound);
        self.absorbed = self.absorbed.max(next.absorbed);
        self.squeezed = self.squeezed.max(next.squeezed);
        self.longest = self.longest.max(next.longest);
    }

    fn then(&self, next: &Self) -> Self {
        Self {
            bound: self.bound.then(&next.bound),
            absorbed: self.absorbed + next.absorbed,
            squeezed: self.squeezed + next.squeezed,
            longest: self.longest.max(next.longest),
        }
    }

    fn record(self, boundary: &str, entries: &[&str], key: Value, rule: Value) -> Value {
        let mut record = self.bound_record();
        record["boundary"] = json!(boundary);
        record["entries"] = json!(entries);
        record["skeleton_key"] = key;
        record["rule"] = rule;
        record
    }

    fn bound_record(&self) -> Value {
        json!({
            "absorbed_blocks": self.absorbed,
            "squeezed_blocks": self.squeezed,
            "max_phase_blocks": self.longest,
            "other_queries": 0,
            "bits_min": self.bound.bits,
            "shortfall_max": if self.bound.eta.is_zero() { 0 } else { bits_for(&self.bound.eta) },
            "eta_max": self.bound.eta.ceil_scaled(BOUND_PRECISION).to_string(),
            "fv_max": self.bound.fv.ceil_scaled(BOUND_PRECISION).to_string(),
        })
    }
}

fn replay_phases(phases: &[Value]) -> Result<Vec<WhirPhase>, Box<dyn Error>> {
    phases
        .iter()
        .enumerate()
        .map(|(position, phase)| {
            let applied = phase["applied_bits"]
                .as_u64()
                .ok_or("missing grind bits")?
                .try_into()?;
            let error = read_rational(&phase["pre_grind_error"])?;
            Ok(WhirPhase::new(
                WhirSite::Exported(position),
                applied,
                upper_dyadic(&error)?,
            ))
        })
        .collect()
}

fn bound(phases: &[Value]) -> Result<Value, Box<dyn Error>> {
    let prices = replay_phases(phases)?;
    let bound = Bound::of_phases(&prices);
    Ok(json!({
        "phase_error_rounding": "ceil",
        "phase_error_fraction_bits": BOUND_PRECISION,
        "eta_upper_bound": rational(&bound.eta.to_rational()),
        "suffix_error_upper_bound": rational(&bound.fv.to_rational()),
        "phase_executions": bound.k,
        "positive_grinds": bound.g,
        "expected_prover_nonce_trials": prices.iter().filter(|phase| phase.bits > 0)
            .map(|phase| 1u64 << phase.bits).sum::<u64>(),
    }))
}

fn whir_site(phase: &WhirPhase, prefix: &str) -> Result<String, Box<dyn Error>> {
    let site = match phase.site {
        WhirSite::CommitSamples => format!("{prefix} commit samples"),
        WhirSite::Bridge | WhirSite::BridgeSampled => format!("{prefix} bridge"),
        WhirSite::JointBridges => "joint bridge".into(),
        WhirSite::Ood(level) => format!("{prefix} L{} OOD samples", level - 1),
        WhirSite::Batching(level) | WhirSite::BatchingSampled(level) => {
            format!("{prefix} L{level} batch")
        }
        WhirSite::Fold(level, round) => format!("{prefix} L{level} fold r{round}"),
        WhirSite::Positions(level) => format!("{prefix} L{level} positions"),
        WhirSite::Closing(round) => format!("{prefix} closing r{round}"),
        other => return Err(format!("unexpected main WHIR site {other:?}").into()),
    };
    Ok(site)
}

fn main_whir(
    certificate: &Certified,
    parameters: ParameterSet,
    log_rows: usize,
    opening: TraceOpening,
) -> Result<BTreeMap<String, WhirPhase>, Box<dyn Error>> {
    let trace_id = RowId::Trace {
        t: log_rows.try_into()?,
        set: parameters,
    };
    let trace = certificate
        .traces()
        .iter()
        .find(|row| row.id == trace_id)
        .ok_or_else(|| format!("missing certificate for {trace_id}"))?;
    let mut phases = BTreeMap::new();
    let mut open = trace.opening_phases(matches!(opening, TraceOpening::Committed { .. }));
    if opening == TraceOpening::BeforeAuxiliary {
        Row::remove_terminal(&mut open);
    }
    for phase in trace.commit_phases().into_iter().chain(open) {
        let _ = phases.insert(whir_site(&phase, "trace")?, phase);
    }
    if let TraceOpening::Committed { statics } = opening {
        let id = RowId::Static {
            b_s: statics.log_rows().try_into()?,
        };
        let row = certificate
            .statics()
            .iter()
            .find(|row| row.id == id)
            .ok_or_else(|| format!("missing certificate for {id}"))?;
        for phase in row.static_body_phases() {
            let _ = phases.insert(whir_site(&phase, "static")?, phase);
        }
    }
    Ok(phases)
}

fn h2_target() -> BigRational {
    BigRational::new(BigInt::one(), BigInt::one() << FIELD_BITS)
}

fn required_bits(error: &BigRational) -> u32 {
    let target = h2_target();
    let mut required = 0;
    let mut protected = error.clone();
    while protected > target {
        protected /= BigInt::from(2);
        required += 1;
    }
    required
}

fn algebraic_challenge_set(
    name: &str,
    modulus: Option<u128>,
) -> Result<(BigInt, &'static str), Box<dyn Error>> {
    let field = BigInt::one() << FIELD_BITS;
    let (challenge_set, source) = match name {
        "KeccakProduct" => (field - (BigInt::one() << 64), "product_redraw"),
        "IntegerOuter" | "IntegerOuterRound" | "IntegerInner" | "IntegerInnerRound" => (
            BigInt::from(modulus.ok_or("missing live prime")?),
            "live_fq",
        ),
        _ => (field, "binary_field"),
    };
    Ok((challenge_set, source))
}

fn price(
    phase: &Phase,
    modulus: Option<u128>,
    whir: &mut BTreeMap<String, WhirPhase>,
) -> Result<(BigRational, u32, Value), Box<dyn Error>> {
    Ok(match &phase.loss {
        PhaseLoss::Algebraic { price } => {
            let (denominator, source) = algebraic_challenge_set(phase.name, modulus)?;
            let error = BigRational::new(BigInt::from(price.loss), denominator.clone());
            let mut source = json!({
                "kind": source,
                "loss": price.loss,
                "challenge_set_size": denominator.to_string(),
            });
            if phase.name == "KeccakProduct" {
                source["maximum_redraws"] = json!(MAX_PRODUCT_DRAWS - 1);
                source["realization"] = json!("first product point outside the proper subfield");
            }
            (error, price.required_bits, source)
        }
        PhaseLoss::Whir { site } => {
            let mut error = BigRational::zero();
            let mut sites = site.split(" + ");
            let first = sites.next().ok_or("empty WHIR site")?;
            for part in std::iter::once(first).chain(sites) {
                let certified = whir
                    .remove(part)
                    .ok_or_else(|| format!("uncertified WHIR site {part}"))?;
                if certified.bits != if part == first { phase.bits } else { 0 } {
                    return Err(format!("WHIR certificate grind disagrees at {part}").into());
                }
                // Each certified subphase is valid conditional on the preceding draws.
                error += certified.error.to_rational();
            }
            let required = required_bits(&error);
            (
                error,
                required,
                json!({"kind": "whir_certificate", "site": site}),
            )
        }
        PhaseLoss::IntegerPrime {
            source,
            defect_bits,
        } => {
            let (error, bad, primes) = projection_error(*source, *defect_bits)?;
            let required = required_bits(&error);
            (
                error,
                required,
                json!({
                    "kind": "prime_projection",
                    "bad_prime_count": bad,
                    "prime_count_floor": primes.to_string(),
                    "source": prime_rule(*source),
                }),
            )
        }
    })
}

fn projection_error(
    source: PrimeSource,
    defect_bits: u32,
) -> Result<(BigRational, u32, u128), Box<dyn Error>> {
    let (bad, primes) = source
        .projection_error_counts(defect_bits)?
        .ok_or("fixed prime has no projection")?;
    let error = BigRational::new(BigInt::from(bad), BigInt::from(primes)) + h2_target();
    Ok((error, bad, primes))
}

fn prime_rule(source: PrimeSource) -> Value {
    match source {
        PrimeSource::Fixed { q0, r_max, witness } => {
            json!({"fixed": {"q": q0.to_string(), "r_max": r_max, "witness": witness}})
        }
        PrimeSource::Sampled {
            low,
            high,
            r_max,
            eighths,
            projection_grind,
        } => json!({
            "sampled": {
                "low_inclusive": low.to_string(),
                "high_exclusive": high.to_string(),
                "r_max": r_max,
                "eighths": eighths,
                "projection_grind": projection_grind,
                "maximum_candidates": MAX_PRIME_CANDIDATES,
                "budgeted_raw_draws": BUDGETED_PRIME_RAW_DRAWS,
                "maximum_phase_blocks": MAX_PRIME_PHASE_BLOCKS,
            }
        }),
    }
}

fn present_case(
    route: &str,
    role: Role,
    audit: &Audit,
    whir: &mut BTreeMap<String, WhirPhase>,
) -> Result<Value, Box<dyn Error>> {
    let mut ordinals = BTreeMap::new();
    let phases = audit.phases.iter().map(|phase| {
        let (error, required, price) = price(phase, audit.modulus, whir)?;
        let occurrence = ordinals.entry(phase.name).or_insert(0);
        *occurrence += 1;
        let groups: Vec<_> = phase.groups.iter().map(|g| {
            json!({"kind": format!("{:?}", g.kind), "coordinates": g.elements, "component": g.component})
        }).collect();
        Ok(json!({
            "applied_bits": phase.bits,
            "executions": 1,
            "groups": groups,
            "occurrence": *occurrence,
            "phase": phase.name,
            "positive_grinds": usize::from(phase.bits > 0),
            "pre_grind_error": rational(&error),
            "price": price,
            "required_bits": required,
            "shortfall": required.saturating_sub(phase.bits),
            "squeeze_bytes": phase.squeeze.bytes,
            "squeezed_coordinates": phase.squeeze.coordinates,
            "grind_check_bytes": phase.squeeze.grind_check_bytes,
        }))
    }).collect::<Result<Vec<_>, Box<dyn Error>>>()?;
    if !whir.is_empty() {
        return Err(format!("unreplayed WHIR sites: {:?}", whir.keys()).into());
    }
    let squeezed: usize = audit
        .phases
        .iter()
        .map(|phase| phase.squeeze.bytes + phase.squeeze.grind_check_bytes)
        .sum();
    if squeezed != audit.native.squeeze_bytes + audit.fq.squeeze_bytes {
        return Err(format!(
            "{route}: {squeezed} phased bytes, {} recorded",
            audit.native.squeeze_bytes + audit.fq.squeeze_bytes,
        )
        .into());
    }
    let composition = bound(&phases)?;
    Ok(json!({
        "route": route,
        "composition": composition,
        "role": format!("{role:?}"),
        "segments": [{"boundary": "proof_verifier", "phases": phases}],
        "recorder_inventory": {
            "binary": inventory(&audit.native),
            "fq": inventory(&audit.fq),
            "initialization_bytes": audit.initialization_bytes,
            "absorb_blocks_rule": "sum of per-call ceilings",
            "squeeze_blocks_rule": "sum of per-run ceilings",
        },
    }))
}

fn integer_sites(
    checked: &CheckedInputs<'_, WhirBits>,
    modulus: Option<u128>,
) -> Result<Vec<Value>, Box<dyn Error>> {
    let inventory = Inventory::for_replay(checked, modulus)
        .map_err(|error| format!("admitted BitZ inventory: {error}"))?;
    Ok(inventory.events().iter().map(|event| {
        let live_price = matches!(
            event.site,
            Site::FqJoint | Site::FqOuter | Site::FqLambda | Site::FqInner
        );
        json!({
            "site": format!("{:?}", event.site),
            "count": event.count,
            "applied_bits": if live_price && modulus.is_none() { None } else { Some(event.bits) },
            "realization": if live_price { "PrimeSource::fq_grind(actual_q)" } else { "fixed" },
        })
    }).collect())
}

fn snapshot_duplex(inventory: &SnapshotDuplex) -> Value {
    json!({
        "roots": inventory.roots,
        "absorb_bytes": inventory.absorb_bytes,
        "squeeze_bytes": inventory.squeeze_bytes,
        "squeeze_blocks": inventory.squeeze_blocks,
        "squeeze_phases": inventory.squeeze_phases,
        "max_phase_blocks": inventory.max_phase_blocks,
    })
}

fn snapshot_work(checked: &CheckedInputs<'_, WhirBits>) -> Result<Value, Box<dyn Error>> {
    let Some(continuation) = checked.continuation() else {
        return Ok(Value::Null);
    };
    let input = continuation
        .snapshot_in()
        .map(|snapshot| snapshot.geometry())
        .transpose()?;
    let output = continuation
        .snapshot_out()
        .map(|snapshot| snapshot.geometry())
        .transpose()?;
    let mut work = json!({
        "input_log_rows": input.map(|geometry| geometry.log_rows),
        "output_log_rows": output.map(|geometry| geometry.log_rows),
    });
    if let Some(geometry) = input {
        let inventory = snapshot_inventory(Role::Last, geometry.log_rows)?;
        work["incoming_commit"] = snapshot_duplex(&inventory.commit);
        work["incoming_certificate"] = snapshot_duplex(&inventory.certificate);
        work["incoming_merkle_permutations"] = json!(inventory.merkle_permutations);
    }
    Ok(work)
}

fn snapshot_domain(
    role: Role,
    snapshot_bits_max: u8,
    chunk_count_max: u32,
) -> Result<Value, Box<dyn Error>> {
    let mut absorb = 0;
    let mut squeeze = 0;
    let mut longest = 0;
    let mut merkle = 0;
    for inventory in snapshot_inventories(role, snapshot_bits_max) {
        let row = inventory?;
        absorb = absorb.max(
            row.commit.absorbed_blocks_upper_bound()
                + row.certificate.absorbed_blocks_upper_bound(),
        );
        squeeze = squeeze.max(row.commit.squeeze_blocks + row.certificate.squeeze_blocks);
        longest = longest.max(
            row.commit
                .max_phase_blocks
                .max(row.certificate.max_phase_blocks),
        );
        merkle = merkle.max(row.merkle_permutations);
    }
    let n = u64::from(chunk_count_max);
    // An incoming cut requires at most one commit replay and one certificate.
    // Each hashes a fixed session identifier preimage that fits in one SHAKE block.
    Ok(json!({
        "boundary": "snapshot_sessions",
        "entries": ["snapshot_commit", "snapshot_certificate"],
        "rule": "per_cut_schedule_maxima_at_chunk_cap",
        "inputs": {"chunk_count_max": chunk_count_max, "snapshot_bits_max": snapshot_bits_max},
        "absorbed_blocks": n * absorb as u64,
        "squeezed_blocks": n * squeeze as u64,
        "max_phase_blocks": longest,
        "other_queries": n * (merkle as u64 + 2),
    }))
}

/// Produce an auditable exact-realization record from the verified shape and the gate replay.
pub fn replay_record(
    route: &str,
    checked: &CheckedInputs<'_, WhirBits>,
    audit: &Audit,
    table_phases_compared: usize,
) -> Result<Option<Value>, Box<dyn Error>> {
    let Some(row) = checked.preprocessing().registration()? else {
        return Ok(None);
    };
    let fields = row.fields();
    if fields.configuration == Configuration::RV64I {
        return Ok(None);
    }
    let (geometry, parameters) = audit.whir.ok_or("missing main WHIR geometry")?;
    let statics = checked.static_geometry();
    let backend = if let Some(static_geometry) = statics {
        BackendWireBound::committed(
            JoinContext {
                geometry,
                static_geometry,
                parameters,
            },
            fields.configuration,
        )?
    } else {
        BackendWireBound::public(geometry, parameters)?
    };
    let certificate = certified_schedules()?;
    let mut whir = main_whir(
        &certificate,
        parameters,
        geometry.log_rows,
        checked.trace_opening(),
    )?;
    if let Some(source) = checked.bigint_auxiliary().or_else(|| {
        checked
            .prepared_integer()
            .ok()
            .and_then(|integer| integer.auxiliary())
    }) {
        let [commit, open] =
            whir::single_prices(&certificate, source.geometry(), source.parameters())?;
        for phase in commit.into_iter().chain(open) {
            let _ = whir.insert(whir_site(&phase, "auxiliary")?, phase);
        }
    }
    let mut case = present_case(route, checked.role(), audit, &mut whir)?;
    let plan = match checked.bigint_plan() {
        Some(plan) => Some(plan),
        None if checked.layout().configuration().m() => checked.prepared_integer()?.plan(),
        None => None,
    };
    case["cell_key"] = cell_key(row);
    case["descriptor_digest"] = json!(hex(&row.digest().0));
    case["axes"] = json!({
        "family_exponents": checked.families().exponents(),
        "log_bytecode": checked.log_K_bytecode(),
        "log_image_words": statics.map(|g| g.log_image_words()),
        "log_ram": checked.log_K_ram(),
        "log_trace": checked.log_T(),
        "log_committed_rows": geometry.log_rows,
        "memory_image_present": statics.is_some() && !checked.role().has_input(),
        "prime": plan.map(|p| prime_rule(p.schedule.prime)),
        "live_modulus": audit.modulus.map(|q| q.to_string()),
    });
    case["bitz_sites"] = json!(integer_sites(checked, audit.modulus)?);
    case["front_end_phases_compared"] = json!(table_phases_compared);
    case["outside_recorder"] = json!({
        "main_whir_merkle_permutations_upper_bound": backend.opening.merkle_permutations,
        "snapshot_at_cut": snapshot_work(checked)?,
        "continuation_chunk_count_cap": fields.statement_caps.chunk_count_max,
    });
    Ok(Some(case))
}

#[expect(
    clippy::print_stderr,
    reason = "opt-in exporter profiles share the timing log"
)]
fn profile(message: Arguments<'_>) {
    if std::env::var_os("BINARY_JOLT_FAMILY_PROFILE").is_some() {
        static START: LazyLock<Instant> = LazyLock::new(Instant::now);
        eprintln!("[{:.3}s] {message}", START.elapsed().as_secs_f64());
    }
}
