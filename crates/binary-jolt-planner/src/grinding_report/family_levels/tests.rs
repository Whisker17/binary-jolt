use super::{
    canonical, input_manifest_digest,
    reader::{INVENTORY_VERSION, SCHEDULE_VERSION, SCHEMA_VERSION},
    render::compare,
    BOUND_PRECISION, FORMAT_EPOCH, PLACEMENT_RULE_VERSION,
};
use serde_json::{json, Value};
use std::{error::Error, path::Path, slice};

/// Adds the current schema, versions and input digest to a document with one route.
fn current(mut document: Value) -> Result<Value, Box<dyn Error>> {
    let digest = input_manifest_digest(slice::from_ref(&document["routes"][0]))?;
    document["schema_version"] = json!(SCHEMA_VERSION);
    document["format_epoch"] = json!(FORMAT_EPOCH);
    document["schedule_version"] = json!(SCHEDULE_VERSION);
    document["inventory_version"] = json!(INVENTORY_VERSION);
    document["bound_fraction_bits"] = json!(BOUND_PRECISION);
    document["input_manifest_sha256"] = json!(digest);
    Ok(document)
}

// keep: (e) a replay cannot satisfy an absent permitted role's domain coverage
#[test]
fn family_level_check_rejects_missing_role_segments() -> Result<(), Box<dyn Error>> {
    let missing = current(json!({"routes": [{
        "cell_key": {"configuration": 0},
        "descriptor_domains": [{"permitted_roles": ["First", "Middle"]}],
        "segments": {"First": [0]},
        "replay_realizations": [{"role": "Middle", "segments": [{"phases": []}]}],
    }], "segment_records": [{"entries": ["F2"]}], "whir_records": {}}))?;
    let bytes = canonical(&missing)?;
    let error = compare(&bytes, &bytes, Path::new("family-level-inputs.json"))
        .err()
        .ok_or("expected rejection")?;
    assert!(error.to_string().contains("lacks segments for Middle"));
    Ok(())
}

// keep: (c) a stale ordered phase or admission input is rejected at equal headlines
#[test]
fn family_level_check_detects_stale_order_inventory_and_placement() -> Result<(), Box<dyn Error>> {
    let path = Path::new("family-level-inputs.json");
    let base = current(json!({
        "routes": [{
            "cell_key": {"configuration": 0},
            "replay_realizations": [],
            "descriptor_domains": [{"permitted_roles": ["Single"]}],
            "segments": {"Single": [0]},
        }],
        "segment_records": [{"entries": ["F2"]}],
        "whir_records": {},
        "placement_rule_version": PLACEMENT_RULE_VERSION,
        "phases": [{"phase":"first","shortfall":0},{"phase":"second","shortfall":0}],
        "query_inventory": {"queries": 41},
        "kappa_q": "128.000",
    }))?;
    let expected = canonical(&base)?;
    compare(&expected, &expected, path)?;
    let mut reordered = base.clone();
    reordered["phases"] = json!([base["phases"][1], base["phases"][0]]);
    let mut inventory = base.clone();
    inventory["query_inventory"]["queries"] = json!(42);
    let mut placement = base.clone();
    placement["placement_rule_version"] = json!(PLACEMENT_RULE_VERSION + 1);
    let mut unversioned = base.clone();
    unversioned["schema_version"] = Value::Null;
    for stale in [reordered, inventory, placement, unversioned] {
        assert_eq!(stale["kappa_q"], base["kappa_q"]);
        assert!(compare(&expected, &canonical(&stale)?, path).is_err());
    }
    Ok(())
}
