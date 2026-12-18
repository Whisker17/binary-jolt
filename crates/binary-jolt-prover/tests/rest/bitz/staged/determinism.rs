//! Frozen proofs over every schedule shape with a late comparison or decoder.
use std::path::PathBuf;

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_planner::catalogue::write_changed;
use sha3::{Digest, Sha3_256};

use super::super::support::{guest::sum, roundtrip, MODES};

const POPULATIONS: [&[(MOpcode, usize)]; 11] = [
    &[],
    &[(MOpcode::DIV, 1)],
    &[(MOpcode::DIVU, 1)],
    &[(MOpcode::REMU, 1)],
    &[(MOpcode::DIVW, 1)],
    &[(MOpcode::DIVUW, 1)],
    &[(MOpcode::REMUW, 1)],
    &[(MOpcode::REM, 1)],
    &[(MOpcode::REMW, 1)],
    &[
        (MOpcode::DIV, 3),
        (MOpcode::DIVU, 1),
        (MOpcode::REMU, 3),
        (MOpcode::DIVW, 1),
        (MOpcode::DIVUW, 3),
        (MOpcode::REMUW, 1),
        (MOpcode::REM, 3),
        (MOpcode::REMW, 1),
    ],
    &[
        (MOpcode::DIV, 259),
        (MOpcode::REM, 261),
        (MOpcode::DIVW, 3),
        (MOpcode::REMW, 1),
    ],
];

/// Per mode and population: the bytes outside and inside the integer sections, and the digest.
fn late_integer_sha3_vectors() -> Vec<Vec<(usize, usize, String)>> {
    let vector = |mode, population| {
        let prepared = sum(population, (-22i64) as u64, (-3i64) as u64, mode);
        let (native, log) = roundtrip(&prepared);
        let integer = log
            .iter()
            .filter(|item| item.label.starts_with("integer.") || item.label.starts_with("bitz."))
            .map(|item| item.range.len())
            .sum::<usize>();
        let digest = hex::encode(Sha3_256::digest(&native));
        (native.len() - integer, integer, digest)
    };
    MODES
        .map(|mode| {
            POPULATIONS
                .map(|population| vector(mode, population))
                .to_vec()
        })
        .to_vec()
}

fn budgeted_prime_vectors_path() -> PathBuf {
    PathBuf::from("tests/vectors/late-integer-budgeted-prime-sha3.json")
}

#[test]
fn late_integer_sha3_proof_bytes_are_frozen() {
    let budgeted = std::fs::read_to_string(budgeted_prime_vectors_path()).unwrap();
    let expected: Vec<Vec<(usize, usize, String)>> = serde_json::from_str(&budgeted).unwrap();
    assert_eq!(late_integer_sha3_vectors(), expected);
}

#[test]
#[ignore = "fixture writer invoked by python3 -B scripts/binary_jolt_regen.py --write cpu"]
pub(crate) fn generate_late_integer_sha3_proof_vectors() {
    let mut json = serde_json::to_string_pretty(&late_integer_sha3_vectors()).unwrap();
    json.push('\n');
    let _ = write_changed(budgeted_prime_vectors_path(), json).unwrap();
}
