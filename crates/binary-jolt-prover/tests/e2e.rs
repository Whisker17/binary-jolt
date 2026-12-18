//! Table-driven end-to-end matrix harness across configurations, routes, roles,
//! thread counts, and negative controls.
#![cfg(feature = "test-utils")]
#![expect(
    non_snake_case,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "fixtures use protocol dimension names and fail the enclosing test"
)]

use std::collections::HashSet;

use binary_fixture as fixture;
use binary_jolt_prover::test_programs::asm;
use matrix::{Family, NegativeGroup, MATRIX};

#[path = "support/advised_trace.rs"]
mod advised_trace;

#[path = "support/segment_replay.rs"]
mod segment_replay;

#[path = "support/binary_multiply.rs"]
mod binary_fixture;

#[path = "support/bigint_fixture.rs"]
mod bigint_fixture;

#[path = "support/keccak.rs"]
mod keccak_fixture;

#[path = "support/keccak/chunks.rs"]
mod keccak_chunks;

#[path = "support/forged.rs"]
mod forged;

#[path = "support/port_expansion.rs"]
mod port_expansion;

#[path = "support/certify.rs"]
mod certify;

#[path = "support/segment_columns.rs"]
mod segment_columns;

#[path = "support/stream_checks.rs"]
mod stream_checks;

#[expect(dead_code, reason = "shared helpers also serve other protocol suites")]
mod support;

#[path = "configured/wire.rs"]
mod wire;

#[path = "support/mixed_records.rs"]
mod mixed_records;
#[path = "support/record_block.rs"]
mod record_block;

#[path = "port_batch/columns.rs"]
mod columns;
#[expect(
    dead_code,
    reason = "the port batch key also builds replays and proofs"
)]
#[path = "port_batch/key.rs"]
mod key;
#[path = "port_batch/records.rs"]
mod records;
#[expect(
    dead_code,
    reason = "the port batch stage also builds single-flavour and wire fixtures"
)]
#[path = "port_batch/stage.rs"]
mod stage;

#[path = "e2e/advice/mod.rs"]
mod advice;
#[path = "e2e/bigint_slice/mod.rs"]
mod bigint_slice;
#[path = "e2e/binary_multiply/mod.rs"]
mod binary_multiply;
#[path = "e2e/bitz/mod.rs"]
mod bitz;
#[path = "e2e/bytecode/mod.rs"]
mod bytecode;
#[path = "e2e/commitment.rs"]
mod commitment;
#[path = "e2e/continuations/mod.rs"]
mod continuations;
#[path = "e2e/count_header.rs"]
mod count_header;
#[path = "e2e/execute.rs"]
mod execute;
#[path = "e2e/grind_audit/mod.rs"]
mod grind_audit;
#[path = "e2e/integer_proof/mod.rs"]
mod integer_proof;
#[path = "e2e/keccak/mod.rs"]
mod keccak;
#[path = "e2e/known_answers.rs"]
mod known_answers;
#[path = "e2e/matrix.rs"]
mod matrix;
#[path = "e2e/memory.rs"]
mod memory;
#[path = "e2e/negative.rs"]
mod negative;
#[path = "e2e/optimized/mod.rs"]
mod optimized;
#[path = "e2e/outer_schedule.rs"]
mod outer_schedule;
#[path = "e2e/prepare.rs"]
mod prepare;
#[path = "e2e/schedule.rs"]
mod schedule;
#[path = "e2e/segments/mod.rs"]
mod segments;
#[path = "e2e/stream/mod.rs"]
mod stream;
#[path = "e2e/transcript_counts.rs"]
mod transcript_counts;
#[path = "e2e/witness.rs"]
mod witness;
#[path = "e2e/zicclsm/mod.rs"]
mod zicclsm;

// keep: (a) validates matrix catalog completeness so no family, route, or cell is orphaned
#[test]
fn matrix_catalog_invariants() {
    let mut ids = HashSet::new();
    let mut families = HashSet::new();
    let mut positive_count = 0usize;
    let mut negative_count = 0usize;
    let mut determinism_count = 0usize;

    for cell in MATRIX {
        assert!(
            ids.insert(cell.id),
            "duplicate e2e matrix cell id: {}",
            cell.id
        );
        let _ = families.insert(cell.family);
        if cell.is_positive() {
            positive_count += 1;
        } else {
            negative_count += 1;
            let matches = NegativeGroup::ALL
                .into_iter()
                .filter(|group| group.matches(cell))
                .count();
            assert_eq!(
                matches, 1,
                "negative cell {} must match exactly one negative runner",
                cell.id
            );
            assert_eq!(
                NegativeGroup::Stream.matches(cell),
                stream::CELLS.contains(&cell.id),
                "stream cell {} needs its own test",
                cell.id
            );
        }
        if cell.checks_thread_determinism() {
            determinism_count += 1;
        }
    }

    for family in Family::ALL {
        assert!(
            families.contains(&family),
            "family {family:?} has no matrix rows"
        );
        assert!(
            MATRIX
                .iter()
                .any(|cell| cell.family == family && cell.is_positive()),
            "family {family:?} has no positive control row"
        );
    }
    assert!(positive_count >= Family::ALL.len());
    assert!(negative_count >= 8);
    assert!(determinism_count >= 8);
}

// keep: (a) end-to-end RV64I matrix cells across public/committed modes and 1v4 thread determinism
#[test]
fn positive_rv64i() {
    matrix::run_family_positive(Family::Rv64i);
}

// keep: (a) end-to-end RV64IM matrix cells across public/committed modes and 1v4 thread determinism
#[test]
fn positive_integer_m() {
    matrix::run_family_positive(Family::IntegerM);
}

// keep: (a) end-to-end RV64I+Zicclsm matrix cells with 1v4 thread determinism
#[test]
fn positive_zicclsm() {
    matrix::run_family_positive(Family::Zicclsm);
}

// keep: (a) end-to-end RV64I+Zbc matrix cells across public/committed modes and 1v4 determinism
#[test]
fn positive_zbc() {
    matrix::run_family_positive(Family::Zbc);
}

// keep: (a) end-to-end RV64I+Xgf128 matrix cells across public/committed modes and 1v4 determinism
#[test]
fn positive_xgf128() {
    matrix::run_family_positive(Family::Xgf128);
}

// keep: (a) end-to-end RV64I+Xkeccak matrix cells across public/committed modes and 1v4 determinism
#[test]
fn positive_xkeccak() {
    matrix::run_family_positive(Family::Xkeccak);
}

// keep: (a) end-to-end RV64I+Xbigint matrix cells with 1v4 thread determinism
#[test]
fn positive_xbigint() {
    matrix::run_family_positive(Family::Xbigint);
}

// keep: (a) end-to-end RV64IM+all combined configuration cells with 1v4 thread determinism
#[test]
fn positive_all_on() {
    matrix::run_family_positive(Family::AllOn);
}

// keep: (a) end-to-end advised single execution cells with 1v4 thread determinism
#[test]
fn positive_advised() {
    matrix::run_family_positive(Family::Advised);
}

// keep: (a) end-to-end multi-chunk unadvised and advised continuation cells (First/Middle/Last)
#[test]
fn positive_continuation() {
    matrix::run_family_positive(Family::Continuation);
}

// keep: (e) negative controls for public and committed single-execution routes
#[test]
fn negative_single_routes() {
    matrix::run_negative_group(NegativeGroup::Single);
}

// keep: (e) negative controls for advised single and advised chunk routes
#[test]
fn negative_advised_routes() {
    matrix::run_negative_group(NegativeGroup::Advised);
}

// keep: (e) negative controls for multi-chunk continuation routes and snapshot seams
#[test]
fn negative_continuation_routes() {
    matrix::run_negative_group(NegativeGroup::Continuation);
}
