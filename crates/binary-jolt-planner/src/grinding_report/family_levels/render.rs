use super::advice::Advice;
use super::binary::{Axes as BinaryAxes, RecordAxis, Records as BinaryRecords};
use super::bitz::{Forests, SparseAxes, SparseCache};
use super::fq::Axes as FqAxes;
use super::joint::JointCache;
use super::keccak::{Axes as KeccakAxes, Bounds as KeccakBounds};
use super::memory::Records as MemoryRecords;
use super::ports::{Axes as PortAxes, Records as PortRecords};
use super::reader::{INVENTORY_VERSION, SCHEDULE_VERSION, SCHEMA_VERSION};
use super::rounds::CycleRecords;
use super::whir::WhirRecords;
use super::{
    advice, binary, bitz, cell_key, certified_schedules, domain, hex, joint, native, profile,
    read_rational, reader, render_certificate, required_bits, roles, snapshot_domain,
    BOUND_PRECISION, FORMAT_EPOCH, PLACEMENT_RULE_VERSION, WHIR_MANIFEST,
};
use crate::catalogue::{write_changed, Mode};
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::{
    admission::descriptor::{rows, ContinuationScope, RegistrationDescriptor},
    continuation::Role,
    hash_suite::HashSuite,
    test_utils::snapshot_inventory::chunk_seal_inventory,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fs,
    path::Path,
};

fn cell<'a>(
    cells: &'a mut BTreeMap<String, Value>,
    key: &Value,
) -> Result<&'a mut Value, Box<dyn Error>> {
    let serialized = serde_json::to_string(key)?;
    Ok(cells.entry(serialized).or_insert_with(|| {
        json!({
            "cell_key": key,
            "descriptor_domains": [],
            "replay_realizations": [],
            "segments": {},
        })
    }))
}

fn append(object: &mut Value, field: &str, value: Value) -> Result<(), Box<dyn Error>> {
    object[field]
        .as_array_mut()
        .ok_or("malformed cell output")?
        .push(value);
    Ok(())
}

#[derive(Default)]
struct CellSchedules {
    whir_refs: BTreeSet<String>,
    column_refs: BTreeSet<String>,
    snapshot_caps: BTreeMap<String, (Role, u8, u32)>,
    binary_axes: BTreeMap<String, BinaryAxes>,
    keccak_axes: BTreeMap<String, KeccakAxes>,
    port_axes: BTreeMap<String, PortAxes>,
    trace_masks: BTreeMap<String, u64>,
    bytecode_masks: BTreeMap<String, u64>,
    ram_masks: BTreeMap<String, u64>,
    fq_axes: FqAxes,
    sparse_axes: BTreeMap<String, SparseAxes>,
    rows: Vec<RegistrationDescriptor>,
}

pub fn render(replay_dir: &Path) -> Result<Vec<u8>, Box<dyn Error>> {
    canonical_mut(&mut project(Some(replay_dir))?)
}

pub(super) fn project(replay_dir: Option<&Path>) -> Result<Value, Box<dyn Error>> {
    profile(format_args!("indexing catalogue"));
    let mut cells = BTreeMap::new();
    let mut schedules: BTreeMap<_, CellSchedules> = BTreeMap::new();
    let certificate = certified_schedules()?;
    let mut whir = WhirRecords::new(&certificate);
    let advice = Advice::new(&mut whir)?;
    let mut column_records = BTreeMap::new();
    let mut binary_bounds = BinaryRecords::default();
    let mut memory_bounds = MemoryRecords::default();
    let mut keccak_bounds = KeccakBounds::default();
    let mut port_bounds = PortRecords::default();
    let mut cycle_rounds = CycleRecords::default();
    let mut fq_bounds = BTreeMap::new();
    let mut forests = Forests::default();
    let mut sparse_bounds = SparseCache::default();
    let mut joint = JointCache::default();
    let mut seen = BTreeSet::new();
    for suite in HashSuite::ALL {
        for (name, row) in rows::catalogue_for_suite(suite.id())? {
            if !seen.insert(row.digest().0) {
                continue;
            }
            let fields = row.fields();
            if fields.configuration == Configuration::RV64I
                && fields.continuation_scope != ContinuationScope::SingleOnly
            {
                continue;
            }
            let key = cell_key(&row);
            let ids = whir.for_descriptor(&row)?;
            let schedules = schedules.entry(serde_json::to_string(&key)?).or_default();
            schedules.whir_refs.extend(ids);
            schedules.fq_axes.extend(&row)?;
            if fields.configuration != Configuration::RV64I {
                schedules
                    .column_refs
                    .extend(binary::column_records(&row, &mut column_records)?);
            }
            for role in roles(&row) {
                let name = format!("{role:?}");
                schedules
                    .binary_axes
                    .entry(name.clone())
                    .or_default()
                    .extend(&row);
                schedules
                    .keccak_axes
                    .entry(name.clone())
                    .or_default()
                    .extend(&row);
                schedules
                    .port_axes
                    .entry(name.clone())
                    .or_default()
                    .extend(&row);
                schedules
                    .sparse_axes
                    .entry(name.clone())
                    .or_default()
                    .extend(&row);
                let caps = fields.statement_caps;
                let (_, bits, chunks) = schedules
                    .snapshot_caps
                    .entry(name.clone())
                    .or_insert((role, 0, 0));
                *bits = (*bits).max(caps.snapshot_bits_max);
                *chunks = (*chunks).max(caps.chunk_count_max);
                *schedules.trace_masks.entry(name.clone()).or_default() |= fields.sizes.trace_bits;
                *schedules.bytecode_masks.entry(name.clone()).or_default() |=
                    fields.sizes.bytecode_bits;
                *schedules.ram_masks.entry(name).or_default() |= fields.sizes.ram_bits;
            }
            append(
                cell(&mut cells, &key)?,
                "descriptor_domains",
                domain(name, &row),
            )?;
            schedules.rows.push(row);
        }
    }
    profile(format_args!("indexed {} catalogue cells", cells.len()));
    let coverage = if let Some(dir) = replay_dir {
        let mut paths = fs::read_dir(dir)?
            .map(|entry| entry.map(|entry| entry.path()))
            .collect::<Result<Vec<_>, _>>()?;
        paths.sort();
        if paths.is_empty() {
            return Err("family-level export requires gate replay observations".into());
        }
        for path in paths {
            let case: Value = serde_json::from_slice(&fs::read(path)?)?;
            let key = case.get("cell_key").ok_or("missing replay cell key")?;
            let route = cell(&mut cells, key)?;
            append(route, "replay_realizations", case)?;
        }
        "catalogue_domains_and_gate_realizations"
    } else {
        "catalogue_domains"
    };
    let mut interned = BTreeMap::new();
    let mut segment_records = Vec::new();
    for (id, cell) in &mut cells {
        profile(format_args!("projecting {id}"));
        let CellSchedules {
            whir_refs,
            column_refs,
            snapshot_caps,
            mut binary_axes,
            mut keccak_axes,
            mut port_axes,
            trace_masks,
            bytecode_masks,
            ram_masks,
            fq_axes,
            mut sparse_axes,
            rows,
        } = schedules
            .remove(id)
            .ok_or("replay without a catalogue cell")?;
        let fq_records = fq_axes.records(&mut fq_bounds)?;
        let configuration = Configuration::from_mask(
            cell["cell_key"]["configuration"]
                .as_u64()
                .ok_or("missing cell configuration")?
                .try_into()?,
        )
        .ok_or("invalid cell configuration")?;
        let registration_rows = if configuration.xbigint() {
            rows.as_slice()
        } else {
            &[]
        };
        let native_inventory = native::inventory(&rows)?;
        let committed = cell["cell_key"]["program_mode"] == 2;
        let forest = if fq_records.is_empty() {
            None
        } else {
            Some(forests.records(configuration.xbigint(), &mut whir)?)
        };
        for (name, (role, bits, chunks)) in snapshot_caps {
            let whir = |boundary| {
                let mut record = json!({"boundary": boundary, "whir_refs": whir_refs});
                if configuration == Configuration::RV64I {
                    record["inventory_only"] = json!(true);
                }
                record
            };
            let advised = rows.iter().any(|row| match role {
                Role::Single => row.supports_single_advice(),
                Role::First | Role::Middle | Role::Last => row.uses_joint_continuation_budget(),
            });
            let genesis = advised && !role.has_input();
            let optional = rows.iter().any(|row| !row.requires_advice_envelope());
            let mut records = vec![native_inventory.clone()];
            if advised {
                records.push(advice.bind(&rows));
            }
            if genesis {
                records.push(advice.commitment());
            }
            records.push(whir("whir_commit"));
            records.extend(fq_records.iter().cloned());
            if let Some(forest) = &forest {
                let [commit, _] = &forest.records;
                records.push(commit.clone());
            }
            let trace_mask = *trace_masks.get(&name).ok_or("missing role trace mask")?;
            let [exponent, native_keccak] = keccak_axes.remove(&name).unwrap_or_default().records(
                trace_mask,
                forest.as_ref().map(|_| configuration.xbigint()),
                &forests,
                &mut keccak_bounds,
            )?;
            records.extend(exponent);
            let axes = binary_axes.remove(&name).unwrap_or_default();
            let mut bigint_tail = None;
            if let Some(record) = joint::joint_records(registration_rows, role, &mut joint)? {
                let [gather, close] = bitz::bigint_bridge(&axes)?;
                records.extend([record, gather]);
                bigint_tail = Some(close);
            }
            records.extend(native_keccak);
            let mut m_tail = None;
            let mut m_costs = BTreeMap::new();
            let port_axes = port_axes.remove(&name).unwrap_or_default();
            if let Some(axes) = sparse_axes.remove(&name) {
                let auxiliary = forest
                    .as_ref()
                    .map_or(&[][..], |forest| forest.auxiliary.as_slice());
                let sparse = axes.records(auxiliary, &mut sparse_bounds)?;
                records.extend(sparse.outer);
                records.extend(sparse.slots);
                m_tail = sparse.tail;
                m_costs = sparse.ranks;
            }
            let [binary_slots, binary_columns] = axes.products()?;
            records.extend(binary_slots);
            let [value_checks, straddle_weights] = axes.straddle_checks()?;
            records.extend(value_checks);
            let m_ranks = m_costs
                .iter()
                .map(|(&trace, ranks)| (trace, RecordAxis::from_values(ranks.keys().copied())))
                .collect::<BTreeMap<_, _>>();
            let [router, reduction] = cycle_rounds.records(configuration, trace_mask)?;
            let descriptor_refs = reader::role_descriptor_refs(cell, &name)?;
            let bytecode_mask = *bytecode_masks
                .get(&name)
                .ok_or("missing role bytecode mask")?;
            let memory = if configuration.xbigint()
                || configuration.xkeccak()
                || configuration.xgf128()
                || configuration.zbc()
            {
                Some(memory_bounds.segments(
                    &mut joint,
                    (role, committed),
                    configuration,
                    (
                        bytecode_mask,
                        *ram_masks.get(&name).ok_or("missing role RAM mask")?,
                    ),
                    &descriptor_refs,
                    (&axes, &m_ranks, registration_rows),
                )?)
            } else {
                None
            };
            records.extend(axes.records(&mut binary_bounds)?);
            records.extend(router);
            records.extend(straddle_weights);
            records.extend(bigint_tail);
            records.extend(binary_columns);
            records.extend(m_tail);
            let bytecode = if let Some([read, bytecode]) = memory {
                records.push(read);
                Some(bytecode)
            } else {
                let (reads, ports) = port_axes.records(
                    (role, committed),
                    configuration,
                    &m_ranks,
                    &descriptor_refs,
                    &mut port_bounds,
                    &mut joint,
                )?;
                records.extend(reads);
                if ports.is_none() && configuration.m() {
                    Some(port_bounds.bytecode.plain_segment(
                        &mut joint,
                        (role, committed),
                        configuration,
                        bytecode_mask,
                        &m_ranks,
                        &descriptor_refs,
                    )?)
                } else {
                    ports
                }
            };
            if genesis {
                records.extend(advice.reduction(optional));
            }
            records.extend(advice::requests(role, bits)?);
            records.extend(bytecode);
            records.extend(reduction);
            if !column_refs.is_empty() {
                records.push(json!({"boundary": "open.columns", "column_refs": column_refs}));
            }
            records.push(whir("whir_opening"));
            if let Some(forest) = &forest {
                let [_, open] = &forest.records;
                records.push(open.clone());
            }
            if genesis {
                records.push(advice.opening(optional));
            }
            if role != Role::Single {
                let seal = chunk_seal_inventory();
                records.push(json!({
                    "boundary": "chunk.seal",
                    "entries": ["ChunkSeal"],
                    "inventory_only": true,
                    "absorbed_blocks": seal.absorbed_blocks_upper_bound(),
                    "squeezed_blocks": seal.squeeze_blocks,
                    "max_phase_blocks": seal.max_phase_blocks,
                    "other_queries": 0,
                }));
            }
            if role.has_input() {
                records.push(snapshot_domain(role, bits, chunks)?);
            }
            let mut refs = Vec::with_capacity(records.len());
            for record in records {
                let key = serde_json::to_vec(&record)?;
                let index = *interned.entry(key).or_insert_with(|| {
                    let index = segment_records.len();
                    segment_records.push(record);
                    index
                });
                refs.push(index);
            }
            cell["segments"][name] = json!(refs);
        }
    }
    let cells: Vec<_> = cells.into_values().collect();
    let input_manifest_sha256 = input_manifest_digest(&cells)?;
    let (joint_bounds, joint_domains, joint_nodes) = joint.finish();
    let document = json!({
        "format_epoch": FORMAT_EPOCH,
        "inventory_version": INVENTORY_VERSION,
        "schedule_version": SCHEDULE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "segment_records": segment_records,
        "bound_fraction_bits": BOUND_PRECISION,
        "input_manifest_sha256": input_manifest_sha256,
        "coverage": coverage,
        "routes": cells,
        "whir_records": whir.finish(),
        "column_records": column_records,
        "port_records": joint_nodes,
        "joint_bounds": joint_bounds,
        "joint_domains": joint_domains,
    });
    profile(format_args!("validating segment coverage"));
    validate_segment_coverage(&document)?;
    Ok(document)
}

pub(super) fn input_manifest_digest(cells: &[Value]) -> Result<String, Box<dyn Error>> {
    let manifest = json!({
        "catalogue": cells.iter().map(|cell| (&cell["cell_key"], &cell["descriptor_domains"])).collect::<Vec<_>>(),
        "placement_rule_version": PLACEMENT_RULE_VERSION,
        "whir_manifest_sha256": hex(&Sha256::digest(WHIR_MANIFEST.as_bytes())),
        "format_epoch": FORMAT_EPOCH,
        "schedule_version": SCHEDULE_VERSION,
        "inventory_version": INVENTORY_VERSION,
    });
    Ok(hex(&Sha256::digest(canonical(&manifest)?)))
}

pub(super) fn canonical(value: &Value) -> Result<Vec<u8>, Box<dyn Error>> {
    canonical_mut(&mut value.clone())
}

pub(super) fn canonical_mut(value: &mut Value) -> Result<Vec<u8>, Box<dyn Error>> {
    value.sort_all_objects();
    let mut bytes = serde_json::to_vec(value)?;
    bytes.push(b'\n');
    Ok(bytes)
}

pub fn publish(
    mode: Mode,
    replays: &Path,
    output: &Path,
    certificate: Option<&Path>,
) -> Result<(), Box<dyn Error>> {
    let bytes = render(replays)?;
    if mode == Mode::Write {
        if let Some(parent) = output
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)?;
        }
        let _ = write_changed(output, &bytes)?;
    }
    if let Some(path) = certificate {
        let generated = render_certificate(&bytes, output)?;
        if mode == Mode::Write {
            let _ = write_changed(path, generated)?;
        } else if fs::read_to_string(path)? != generated {
            return Err(format!("stale certificate: {}", path.display()).into());
        }
    } else {
        check_bytes(&bytes, output)?;
    }
    Ok(())
}

pub fn check_bytes(bytes: &[u8], path: &Path) -> Result<(), Box<dyn Error>> {
    compare(bytes, &fs::read(path)?, path)
}

pub(super) fn validate_segment_coverage(document: &Value) -> Result<(), Box<dyn Error>> {
    if let Some(failure) = all_shortfalls(document)?.first() {
        return Err(format!("family-level H2 shortfall: {failure}").into());
    }
    Ok(())
}

pub(super) fn compare(bytes: &[u8], stored: &[u8], path: &Path) -> Result<(), Box<dyn Error>> {
    validate_segment_coverage(&serde_json::from_slice(stored)?)?;
    if stored != bytes {
        return Err(format!("stale family level inputs: {}", path.display()).into());
    }
    Ok(())
}

pub fn shortfalls(path: &Path) -> Result<Vec<Value>, Box<dyn Error>> {
    let document: Value = serde_json::from_slice(&fs::read(path)?)?;
    all_shortfalls(&document)
}

fn all_shortfalls(document: &Value) -> Result<Vec<Value>, Box<dyn Error>> {
    let routes = document["routes"]
        .as_array()
        .ok_or("missing family routes")?;
    let mut shortfalls = reader::domain_shortfalls(document)?;
    for cell in routes {
        let cases = cell["replay_realizations"]
            .as_array()
            .ok_or("missing realizations")?;
        for case in cases {
            let segments = case["segments"].as_array().ok_or("missing segments")?;
            for segment in segments {
                let phases = segment["phases"].as_array().ok_or("missing phases")?;
                for phase in phases {
                    let error = read_rational(&phase["pre_grind_error"])?;
                    let applied: u32 = phase["applied_bits"]
                        .as_u64()
                        .ok_or("missing applied bits")?
                        .try_into()?;
                    let required = required_bits(&error);
                    let shortfall = required.saturating_sub(applied);
                    if phase["shortfall"] != json!(shortfall)
                        || phase["required_bits"] != json!(required)
                    {
                        return Err(format!(
                            "{}: inconsistent H2 record for {}",
                            case["route"], phase["phase"]
                        )
                        .into());
                    }
                    if shortfall > 0 {
                        shortfalls.push(json!({
                            "route": case["route"], "role": case["role"],
                            "phase": phase["phase"], "occurrence": phase["occurrence"],
                            "loss": phase["price"].get("loss").unwrap_or(&phase["pre_grind_error"]),
                            "applied_bits": applied,
                            "required_bits": phase["required_bits"],
                        }));
                    }
                }
            }
        }
    }
    Ok(shortfalls)
}
