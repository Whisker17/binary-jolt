mod certificate;
pub(super) use certificate::certify_projection;
pub use certificate::{continuation_file, render_certificate};

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

use binary_jolt_arith::Configuration;
use num::{BigUint, One};
use serde_json::{json, Value};

use super::joint::BYTECODE_INVENTORY_MULTIPLE;
use super::{
    input_manifest_digest, BOUND_PRECISION, FIELD_BITS, FORMAT_EPOCH, PLACEMENT_RULE_VERSION,
};

pub(super) const SCHEMA_VERSION: u64 = 1;
pub(super) const SCHEDULE_VERSION: u64 = 1;
pub(super) const INVENTORY_VERSION: u64 = 1;
pub(super) const RULE: &str = "joint_projection_v1";
pub(super) const DOMAIN_RULE: &str = "verifier_joint_domain_v1";
pub(super) const REGISTRATION_SPAN: &str = "bitz.bigint.registration";

const AXES: [(&str, &str); 6] = [
    ("log_trace", "trace"),
    ("log_bytecode", "bytecode"),
    ("log_ram", "ram"),
    ("log_image_words", "image"),
    ("log_committed_rows", "committed_rows"),
    ("log_static_rows", "static_rows"),
];

const SPANS: [(&str, &[&str]); 6] = [
    (REGISTRATION_SPAN, &["BigintRegistration"]),
    ("router.cycles", &["Link", "Rounds"]),
    (
        "router.cycles.after",
        &[
            "BigintRecord",
            "PointerCertificate",
            "ColumnReadCoefficients",
        ],
    ),
    ("memory.read", &["Output", "RegisterRead", "RamProtect"]),
    (
        "memory.bytecode",
        &[
            "NativeCoefficients",
            "KeccakRecords",
            "BinaryRecords",
            "Ports",
            "BatchMixing",
            "Rounds",
            "Endpoints",
        ],
    ),
    ("reduce.cycles", &["BatchMixing", "Rounds"]),
];

pub(super) fn span_entries(boundary: &str) -> Option<&'static [&'static str]> {
    SPANS
        .iter()
        .find_map(|&(span, entries)| (span == boundary).then_some(entries))
}

pub(super) fn role_descriptor_refs(
    cell: &Value,
    role: &str,
) -> Result<Vec<String>, Box<dyn Error>> {
    array(cell, "descriptor_domains")?
        .iter()
        .filter_map(|descriptor| match array(descriptor, "permitted_roles") {
            Ok(roles) if roles.iter().any(|entry| entry == role) => {
                Some(string(&descriptor["descriptor_digest"]).map(str::to_owned))
            }
            Ok(_) => None,
            Err(error) => Some(Err(error)),
        })
        .collect()
}

fn array<'a>(value: &'a Value, field: &str) -> Result<&'a [Value], Box<dyn Error>> {
    value[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("missing array {field}").into())
}

fn string(value: &Value) -> Result<&str, Box<dyn Error>> {
    value.as_str().ok_or_else(|| "expected a string".into())
}

fn number(value: &Value) -> Result<u64, Box<dyn Error>> {
    value
        .as_u64()
        .ok_or_else(|| "expected a nonnegative integer".into())
}

fn id(value: &Value) -> Result<usize, Box<dyn Error>> {
    Ok(u32::try_from(number(value)?)? as usize)
}

fn numerator(value: &Value) -> Result<BigUint, Box<dyn Error>> {
    let string = string(value)?;
    let n: BigUint = string.parse()?;
    if n.to_string() != string {
        return Err("noncanonical bound numerator".into());
    }
    Ok(n)
}

fn shortfall(record: &Value) -> Result<u64, Box<dyn Error>> {
    let Some(eta) = record.get("eta_max") else {
        return Ok(0);
    };
    let limit = BigUint::one() << (BOUND_PRECISION - u64::from(FIELD_BITS));
    let eta = numerator(eta)?;
    let required = if eta > limit {
        let scaled = (eta + &limit - 1u32) / limit;
        (scaled - 1u32).bits()
    } else {
        0
    };
    let recorded = record
        .get("shortfall_max")
        .map(number)
        .transpose()?
        .unwrap_or(0);
    Ok(required.max(recorded))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Leaf<'a> {
    Joint(usize),
    Legacy(&'a str, &'a str),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Selector<'a> {
    root: &'a str,
    masks: Option<[u64; AXES.len()]>,
    next_axis: usize,
}

struct Reader<'a> {
    document: &'a Value,
    resolved: BTreeMap<Selector<'a>, BTreeSet<Leaf<'a>>>,
}

impl<'a> Reader<'a> {
    fn new(document: &'a Value) -> Self {
        Self {
            document,
            resolved: BTreeMap::new(),
        }
    }

    fn selector(&mut self, selector: Selector<'a>) -> Result<BTreeSet<Leaf<'a>>, Box<dyn Error>> {
        let Selector {
            root,
            masks,
            next_axis,
        } = selector;
        if let Some(leaves) = self.resolved.get(&selector) {
            return Ok(leaves.clone());
        }
        if !root.starts_with("j/") {
            return Err(format!("invalid joint selector {root}").into());
        }
        let node = self.document["port_records"]
            .get(root)
            .ok_or("unresolved selector")?;
        let leaves = match string(&node["kind"])? {
            "bound" => {
                let bound = id(&node["bound_ref"])?;
                let value = self.document["joint_bounds"]
                    .get(bound)
                    .ok_or("unresolved joint bound")?;
                for field in [
                    "bits_min",
                    "shortfall_max",
                    "absorbed_blocks",
                    "squeezed_blocks",
                    "max_phase_blocks",
                    "other_queries",
                ] {
                    let _ = number(&value[field])?;
                }
                let _ = numerator(&value["eta_max"])?;
                let _ = numerator(&value["fv_max"])?;
                if masks.is_some() {
                    BTreeSet::from([Leaf::Joint(bound)])
                } else {
                    BTreeSet::new()
                }
            }
            "select" => {
                let name = string(&node["axis"])?;
                let axis = AXES
                    .iter()
                    .position(|&(axis, _)| axis == name)
                    .ok_or("unknown selector axis")?;
                if axis < next_axis {
                    return Err("cyclic or out-of-order selector axis".into());
                }
                let mask = masks.map(|masks| masks[axis]);
                if mask == Some(0) {
                    return Err("selector axis unavailable for this domain".into());
                }
                let mut leaves = BTreeSet::new();
                let mut last = None;
                let mut covered = 0;
                let runs = array(node, "runs")?;
                if runs.is_empty() {
                    return Err("empty selector".into());
                }
                for run in runs {
                    let Some([lo, hi, child]) = run.as_array().map(Vec::as_slice) else {
                        return Err("invalid selector run".into());
                    };
                    let (lo, hi) = (number(lo)?, number(hi)?);
                    if lo > hi || hi >= u64::BITS as u64 || last.is_some_and(|last| lo <= last) {
                        return Err("unsorted or overlapping selector runs".into());
                    }
                    last = Some(hi);
                    let run_mask = (u64::MAX << lo) & (u64::MAX >> (63 - hi));
                    covered |= run_mask;
                    leaves.extend(self.selector(Selector {
                        root: string(child)?,
                        masks: masks.filter(|masks| masks[axis] & run_mask != 0),
                        next_axis: axis + 1,
                    })?);
                }
                if mask.is_some_and(|mask| covered & mask != mask) {
                    return Err(format!("hole in joint selector {root} on {name}").into());
                }
                leaves
            }
            _ => return Err("invalid joint selector node kind".into()),
        };
        let _ = self.resolved.insert(selector, leaves.clone());
        Ok(leaves)
    }

    fn joint(
        &mut self,
        record: &'a Value,
        descriptors: &[&'a Value],
    ) -> Result<(usize, BTreeSet<Leaf<'a>>), Box<dyn Error>> {
        let boundary = string(&record["boundary"])?;
        let span = SPANS
            .iter()
            .position(|&(name, entries)| name == boundary && record["entries"] == json!(entries))
            .ok_or("unknown or incomplete joint span")?;
        let domain = self.document["joint_domains"]
            .get(string(&record["axes_ref"])?)
            .ok_or("unresolved joint domain")?;
        if domain["placement_rule_version"] != json!(PLACEMENT_RULE_VERSION)
            || domain["rule"] != DOMAIN_RULE
            || domain["coverage"] != "cell_product"
        {
            return Err("stale joint domain".into());
        }
        let inventory_multiple = domain.get("inventory_block_multiple");
        if boundary == "memory.bytecode" {
            if inventory_multiple.and_then(Value::as_u64)
                != Some(BYTECODE_INVENTORY_MULTIPLE as u64)
            {
                return Err("stale Bytecode inventory granularity".into());
            }
        } else if inventory_multiple.is_some() {
            return Err("unexpected inventory granularity".into());
        }
        let mut expected: Vec<_> = descriptors
            .iter()
            .map(|domain| string(&domain["descriptor_digest"]))
            .collect::<Result<_, _>>()?;
        expected.sort_unstable();
        let refs = array(domain, "descriptor_refs")?
            .iter()
            .map(string)
            .collect::<Result<Vec<_>, _>>()?;
        if refs != expected || refs.windows(2).any(|pair| pair.first() == pair.last()) {
            return Err("joint domain does not cover the role's descriptor product".into());
        }
        let axes = array(domain, "axes")?;
        let mut last_axis = None;
        let mut used = [false; AXES.len()];
        for name in axes {
            let axis = AXES
                .iter()
                .position(|&(axis, _)| name == axis)
                .ok_or("unknown joint domain axis")?;
            if last_axis.is_some_and(|last| axis <= last) {
                return Err("joint domain axes out of order".into());
            }
            last_axis = Some(axis);
            used[axis] = true;
        }
        let [root] = array(record, "port_refs")? else {
            return Err("joint span must resolve one selector".into());
        };
        let root = string(root)?;
        let mut leaves = BTreeSet::new();
        for descriptor in descriptors {
            let mut masks = [0; AXES.len()];
            for ((mask, use_axis), (_, name)) in masks.iter_mut().zip(used).zip(AXES) {
                if use_axis {
                    *mask = number(&descriptor["size_masks"][name])?;
                    if *mask == 0 {
                        return Err("joint domain axis has no values".into());
                    }
                }
            }
            leaves.extend(self.selector(Selector {
                root,
                masks: Some(masks),
                next_axis: 0,
            })?);
        }
        if boundary == "memory.bytecode" {
            for leaf in &leaves {
                let Leaf::Joint(index) = leaf else {
                    return Err("invalid Bytecode bound".into());
                };
                let bound = &self.document["joint_bounds"][index];
                for field in ["absorbed_blocks", "squeezed_blocks", "max_phase_blocks"] {
                    if !number(&bound[field])?.is_multiple_of(BYTECODE_INVENTORY_MULTIPLE as u64) {
                        return Err("invalid Bytecode inventory granularity".into());
                    }
                }
            }
        }
        Ok((span, leaves))
    }

    fn references(
        &self,
        record: &'a Value,
        leaves: &mut BTreeSet<Leaf<'a>>,
    ) -> Result<(), Box<dyn Error>> {
        for (references, table) in [
            ("whir_refs", "whir_records"),
            ("column_refs", "column_records"),
            ("port_refs", "port_records"),
        ] {
            if record.get(references).is_none() {
                continue;
            }
            let ids = array(record, references)?;
            if ids.is_empty() {
                return Err(format!("missing {references}").into());
            }
            for id in ids {
                let id = string(id)?;
                if self.document[table].get(id).is_none() || id.starts_with("j/") {
                    return Err(format!("unresolved {table} record {id}").into());
                }
                let _ = leaves.insert(Leaf::Legacy(table, id));
            }
        }
        Ok(())
    }

    fn check_role(
        &mut self,
        cell: &'a Value,
        role: &str,
        descriptors: &[&'a Value],
        failures: &mut Vec<Value>,
    ) -> Result<(), Box<dyn Error>> {
        let records = cell["segments"]
            .get(role)
            .and_then(Value::as_array)
            .filter(|records| !records.is_empty())
            .ok_or_else(|| format!("cell {} lacks segments for {role}", cell["cell_key"]))?;
        let mut leaves = BTreeSet::new();
        let mut owners = BTreeSet::new();
        let mut legacy = BTreeSet::new();
        let mut last = None;
        for reference in records {
            let index = id(reference)?;
            let record = self.document["segment_records"]
                .get(index)
                .ok_or("missing segment record")?;
            if record["rule"] == RULE {
                let (span, bounds) = self.joint(record, descriptors)?;
                if !owners.insert(string(&record["boundary"])?)
                    || last.is_some_and(|last| last >= span)
                {
                    return Err("duplicate or out-of-order joint span".into());
                }
                last = Some(span);
                leaves.extend(bounds);
            } else {
                if let Some(name) = record["boundary"].as_str() {
                    let _ = legacy.insert(name);
                }
                self.references(record, &mut leaves)?;
                Self::report(
                    cell,
                    role,
                    record.get("boundary").unwrap_or(reference),
                    record,
                    failures,
                )?;
            }
        }
        if owners.iter().any(|owner| legacy.contains(owner)) {
            return Err("duplicate owner of a joint span".into());
        }
        let configuration =
            Configuration::from_mask(number(&cell["cell_key"]["configuration"])?.try_into()?)
                .ok_or("invalid configuration")?;
        if configuration.xbigint() && !owners.contains(REGISTRATION_SPAN) {
            return Err(format!(
                "cell {} lacks {REGISTRATION_SPAN} for {role}",
                cell["cell_key"]
            )
            .into());
        }
        if owners.contains("memory.bytecode") != (configuration != Configuration::RV64I)
            || legacy.contains("reduce.binary")
            || legacy.contains("reduce.ports")
            || legacy.contains("memory.bytecode")
        {
            return Err(
                format!("invalid Bytecode coverage for {} {role}", cell["cell_key"]).into(),
            );
        }
        for leaf in leaves {
            match leaf {
                Leaf::Joint(index) => {
                    Self::report(
                        cell,
                        role,
                        &json!(index),
                        &self.document["joint_bounds"][index],
                        failures,
                    )?;
                }
                Leaf::Legacy(table, id) => {
                    let record = &self.document[table][id];
                    for value in [
                        record,
                        &record["commit"]["price"],
                        &record["opening"]["price"],
                        &record["before_auxiliary"],
                    ] {
                        Self::report(cell, role, &json!(id), value, failures)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn report(
        cell: &Value,
        role: &str,
        phase: &Value,
        record: &Value,
        failures: &mut Vec<Value>,
    ) -> Result<(), Box<dyn Error>> {
        let shortfall = shortfall(record)?;
        if shortfall != 0 {
            failures.push(json!({
                "cell_key": cell["cell_key"], "role": role, "phase": phase,
                "shortfall": shortfall, "eta_max": record["eta_max"],
            }));
        }
        Ok(())
    }
}

fn role_domains(cell: &Value) -> Result<BTreeMap<&str, Vec<&Value>>, Box<dyn Error>> {
    let mut by_role = BTreeMap::<&str, Vec<&Value>>::new();
    let descriptors = array(cell, "descriptor_domains")?;
    if descriptors.is_empty() {
        return Err("missing descriptor domains".into());
    }
    for descriptor in descriptors {
        let roles = array(descriptor, "permitted_roles")?;
        if roles.is_empty() {
            return Err("missing permitted roles".into());
        }
        let mut seen = BTreeSet::new();
        for role in roles {
            let role = string(role)?;
            if !matches!(role, "Single" | "First" | "Middle" | "Last") || !seen.insert(role) {
                return Err("invalid or duplicate permitted role".into());
            }
            by_role.entry(role).or_default().push(descriptor);
        }
    }
    Ok(by_role)
}

pub(super) fn domain_shortfalls(document: &Value) -> Result<Vec<Value>, Box<dyn Error>> {
    if document["schema_version"] != SCHEMA_VERSION {
        return Err("unsupported family-level schema".into());
    }
    if document["inventory_version"] != INVENTORY_VERSION
        || document["schedule_version"] != SCHEDULE_VERSION
        || document["bound_fraction_bits"] != BOUND_PRECISION
    {
        return Err("stale family-level schedule or inventory version".into());
    }
    let mut failures = Vec::new();
    let mut reader = Reader::new(document);
    let cells = array(document, "routes")?;
    if document["format_epoch"] != FORMAT_EPOCH
        || string(&document["input_manifest_sha256"])? != input_manifest_digest(cells)?
    {
        return Err("stale family-level input manifest".into());
    }
    if cells.is_empty() {
        return Err("missing family cells".into());
    }
    for cell in cells {
        let by_role = role_domains(cell)?;
        if cell["segments"].as_object().is_some_and(|roles| {
            roles
                .keys()
                .any(|role| !by_role.contains_key(role.as_str()))
        }) {
            return Err("segments for an unpermitted role".into());
        }
        for (role, descriptors) in by_role {
            reader.check_role(cell, role, &descriptors, &mut failures)?;
        }
    }
    Ok(failures)
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (e) domain selectors must cover every admitted exponent exactly once with H2 valid
    #[test]
    fn joint_reader_rejects_bad_domain_paths() -> Result<(), Box<dyn Error>> {
        let mut base = json!({
            "format_epoch": FORMAT_EPOCH, "schema_version": SCHEMA_VERSION, "schedule_version": SCHEDULE_VERSION,
            "inventory_version": INVENTORY_VERSION, "bound_fraction_bits": BOUND_PRECISION,
            "routes": [{"cell_key": {"route": "AdvisedChunks", "configuration": 63}, "descriptor_domains": [{
                "descriptor_digest": "d", "permitted_roles": ["First"],
                "size_masks": {"trace": 14}
            }], "segments": {"First": [0, 1]}, "replay_realizations": []}],
            "segment_records": [{
                "boundary": "bitz.bigint.registration", "entries": ["BigintRegistration"],
                "rule": RULE, "axes_ref": "jd/0", "port_refs": ["j/0"]
            }],
            "joint_domains": {"jd/0": {
                "axes": ["log_trace"], "descriptor_refs": ["d"], "coverage": "cell_product",
                "placement_rule_version": PLACEMENT_RULE_VERSION, "rule": DOMAIN_RULE,
            }},
            "port_records": {
                "j/0": {"kind": "select", "axis": "log_trace", "runs": [[1, 3, "j/1"]]},
                "j/1": {"kind": "bound", "bound_ref": 0}
            },
            "joint_bounds": [{
                "eta_max": "0", "fv_max": "0", "bits_min": 0, "shortfall_max": 0,
                "absorbed_blocks": 0, "squeezed_blocks": 0, "max_phase_blocks": 0, "other_queries": 0,
            }]
        });
        base["joint_domains"]["jd/1"] = base["joint_domains"]["jd/0"].clone();
        base["joint_domains"]["jd/1"]["inventory_block_multiple"] =
            json!(BYTECODE_INVENTORY_MULTIPLE);
        base["segment_records"]
            .as_array_mut()
            .ok_or("missing records")?
            .push(json!({
                "boundary": "memory.bytecode", "entries": span_entries("memory.bytecode"),
                "rule": RULE, "axes_ref": "jd/1", "port_refs": ["j/0"],
            }));
        base["input_manifest_sha256"] = json!(input_manifest_digest(array(&base, "routes")?)?);
        assert_eq!(domain_shortfalls(&base)?, [Value::Null; 0]);
        for runs in [
            json!([[1, 2, "j/1"]]),
            json!([[1, 2, "j/1"], [2, 3, "j/1"]]),
            json!([[1, 3, "missing"]]),
            json!([[1, 3, "j/0"]]),
            json!([[0, 0, "j/0"], [1, 3, "j/1"]]),
        ] {
            let mut bad = base.clone();
            bad["port_records"]["j/0"]["runs"] = runs;
            assert!(domain_shortfalls(&bad).is_err());
        }
        let mut duplicate = base.clone();
        duplicate["routes"][0]["segments"]["First"] = json!([0, 0, 1]);
        assert!(domain_shortfalls(&duplicate).is_err());
        let mut missing = base.clone();
        missing["routes"][0]["segments"]["First"] = json!([0]);
        assert!(domain_shortfalls(&missing).is_err());
        let mut missing = base.clone();
        missing["segment_records"][0] = json!({"boundary": "whir_opening"});
        assert!(domain_shortfalls(&missing).is_err());
        let mut stale = base.clone();
        stale["routes"][0]["cell_key"]["route"] = json!("Single");
        assert!(domain_shortfalls(&stale).is_err());
        let mut failure = base;
        failure["joint_bounds"][0]["eta_max"] = json!((BigUint::one() << 129u32).to_string());
        assert_eq!(domain_shortfalls(&failure)?.len(), 1);
        assert!(super::super::validate_segment_coverage(&failure).is_err());
        Ok(())
    }
}
