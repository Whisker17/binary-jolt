//! Direct WHIR cases. Each producer calls Rust before serializing the result.
mod arithmetic;
mod chain;
mod rejection;
mod stream;
mod tree;
mod wire_vectors;
pub(super) use rejection::coverage;

use crate::{element, hex, Fixture};
use binary_jolt_verifier::{format::FORMAT_EPOCH, whir::error::WhirError};
use jolt_field::F128;
use serde::Serialize;
use serde_json::{json, Value};

const TRACE_SET: u8 = 1;
const SEED: u64 = 0x57484952;

fn fields(xs: &[F128]) -> Vec<String> {
    xs.iter().copied().map(element).collect()
}

fn ok(value: impl Serialize) -> Value {
    json!({"value": value})
}

fn outcome<T: Serialize>(result: Result<T, WhirError>) -> Value {
    match result {
        Ok(v) => ok(v),
        Err(WhirError::Shape {
            part,
            expected,
            actual,
        }) => {
            json!({"error":"Shape","part":format!("{part:?}"),"expected":expected,"actual":actual})
        }
        Err(WhirError::CountMismatch {
            level,
            part,
            expected,
            actual,
        }) => {
            json!({"error":"CountMismatch","level":level,"part":format!("{part:?}"),"expected":expected,"actual":actual})
        }
        Err(WhirError::MerkleAuthentication { level }) => {
            json!({"error":"MerkleAuthentication","level":level})
        }
        Err(WhirError::NonceShape {
            phase,
            level,
            round,
        }) => {
            json!({"error":"NonceShape","phase":format!("{phase:?}"),"level":level,"round":round})
        }
        Err(WhirError::FinalCodeMismatch { position }) => {
            json!({"error":"FinalCodeMismatch","position":position})
        }
        Err(WhirError::UnsupportedParameterSet { id }) => {
            json!({"error":"UnsupportedParameterSet","id":id})
        }
        Err(error) => panic!("unexpected WHIR error {error:?}"),
    }
}

fn case(op: &str, id: impl AsRef<str>, input: Value, rust: Value) -> Value {
    json!({"op":op,"id":id.as_ref(),"input":input,"rust":rust})
}

fn splice(
    base: &str,
    bytes: &[u8],
    at: usize,
    remove: usize,
    insert: &[u8],
    zeros: usize,
) -> (Value, Vec<u8>) {
    let mut changed = bytes.to_vec();
    changed.splice(
        at..at + remove,
        insert.iter().copied().chain(std::iter::repeat_n(0, zeros)),
    );
    let input = json!({"base":base,"at":at,"remove":remove,"insert":hex(insert),"zeros":zeros});
    (input, changed)
}

pub fn files() -> Result<Vec<Fixture>, String> {
    let (preamble, frame, streams) = chain::vectors();
    let mut wire = wire_vectors::vectors();
    wire.extend(frame);
    let mut groups = vec![
        ("arithmetic", arithmetic::vectors()),
        ("tree", tree::vectors()),
        ("wire", wire),
        ("preamble", preamble),
        ("stream", streams),
    ];
    groups.extend(rejection::vectors());
    groups
        .into_iter()
        .map(|(name, cases)| {
            let body = json!({
                "schema": 1, "epoch": FORMAT_EPOCH, "seed": SEED,
                "cases": cases,
            });
            Fixture::new(
                format!("whir/{name}.json"),
                true,
                format!("WHIR {name}"),
                body,
            )
        })
        .collect()
}

// keep: (d) Every saved input and Rust outcome must reproduce in the checked-in encoding.
#[test]
fn whir_vectors_reproduce() {
    use crate::{publish, ROOT};
    use std::{collections::BTreeSet, path::Path};
    for file in files().unwrap() {
        let path = publish::fixture_path(Path::new(ROOT), &file.name, false).unwrap();
        let saved: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        let mut keys = BTreeSet::new();
        for (i, actual) in file.body["cases"].as_array().unwrap().iter().enumerate() {
            let key = (
                actual["op"].as_str().unwrap(),
                actual["id"].as_str().unwrap(),
            );
            assert!(keys.insert(key), "duplicate {key:?}");
            let recorded = &saved["fixtures"]["cases"][i];
            assert_eq!(recorded["input"], actual["input"], "{key:?}");
            assert_eq!(recorded["rust"], actual["rust"], "{key:?}");
        }
        file.check_bytes(&path).unwrap();
    }
}
