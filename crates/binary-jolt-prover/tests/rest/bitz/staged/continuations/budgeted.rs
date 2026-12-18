#![expect(
    clippy::expect_used,
    reason = "fixture generation and loading report missing prerequisites"
)]

use std::path::PathBuf;

use binary_jolt_planner::catalogue::write_changed;
use binary_jolt_verifier::{continuation::Role, program::ProgramMode};
use serde_json::{json, Value};
use sha3::{Digest, Sha3_256};

use crate::bitz::support::{
    chunks::{one_record_per_chunk, Fixture},
    RV64IM,
};

fn vector_path() -> PathBuf {
    PathBuf::from("tests/vectors/continuation-absence-bitz-budgeted-sha3.json")
}

fn pinned(bytes: &[u8]) -> Value {
    json!({"bytes": bytes.len(), "sha3_256": hex::encode(Sha3_256::digest(bytes))})
}

fn vectors() -> Value {
    let fixture = Fixture::new(&one_record_per_chunk(), RV64IM, ProgramMode::Committed, 5);
    assert_eq!(fixture.statement.device.outputs, 15_u64.to_le_bytes());
    let run = fixture.prove();
    let roles: Vec<_> = run
        .chunks
        .iter()
        .map(|chunk| chunk.statement.continuation.as_ref().unwrap().role())
        .collect();
    assert_eq!(roles, [Role::First, Role::Middle, Role::Last]);
    let proofs: Vec<_> = run
        .chunks
        .iter()
        .map(|chunk| {
            assert!(fixture.header(chunk).advice().is_none());
            assert_eq!(fixture.counts(chunk).iter().sum::<u64>(), 1);
            pinned(&chunk.proof)
        })
        .collect();
    let seals: Vec<_> = run
        .receipts
        .iter()
        .map(|receipt| pinned(&receipt.seal().unwrap()))
        .collect();
    let certificates: Vec<_> = run
        .certificates
        .iter()
        .zip(&run.chunks[1..])
        .map(|(certificate, chunk)| {
            let seam = chunk.statement.continuation.as_ref().unwrap().snapshot_in();
            pinned(&certificate.to_bytes(seam.unwrap().n()).unwrap())
        })
        .collect();
    json!({
        "configuration": "rv64im",
        "program_mode": "committed",
        "log_T": 5,
        "advice": "absent",
        "roles": ["First", "Middle", "Last"],
        "proofs": proofs,
        "seals": seals,
        "certificates": certificates,
    })
}

#[test]
fn budgeted_integer_continuation_wires_and_seams_are_frozen() {
    let expected = std::fs::read(vector_path()).expect(
        "generate the versioned continuation absence fixture at its pinned production revision",
    );
    let mut expected: Value = serde_json::from_slice(&expected).unwrap();
    let revision = expected
        .as_object_mut()
        .unwrap()
        .remove("baseline_revision")
        .unwrap();
    let revision = revision.as_str().unwrap();
    assert_eq!(revision.len(), 40);
    assert!(revision.bytes().all(|byte| byte.is_ascii_hexdigit()));
    let version = expected
        .as_object_mut()
        .unwrap()
        .remove("terminal_protocol");
    assert_eq!(version, Some(json!("bytecode-halt/v2")));
    assert_eq!(vectors(), expected);
}

#[test]
#[ignore = "fixture writer invoked by python3 -B scripts/binary_jolt_regen.py --write cpu"]
pub(crate) fn generate_budgeted_integer_continuation_vectors() {
    let baseline = std::env::var("CAPTURE_BASE_REV").expect("pin the original capture's full SHA");
    assert_eq!(baseline.len(), 40);
    assert!(baseline.bytes().all(|byte| byte.is_ascii_hexdigit()));
    let mut captured = vectors();
    captured["baseline_revision"] = json!(baseline);
    captured["terminal_protocol"] = json!("bytecode-halt/v2");
    let mut encoded = serde_json::to_vec_pretty(&captured).unwrap();
    encoded.push(b'\n');
    let _ = write_changed(vector_path(), encoded).unwrap();
}
