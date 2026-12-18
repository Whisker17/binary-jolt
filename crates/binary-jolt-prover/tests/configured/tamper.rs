//! Rejection of single changed wire and static values of honest `rv64i_zicclsm`
//! and `rv64im` proofs.
#[path = "../rest/p1_count_header/wire.rs"]
pub(super) mod class_wire;

use super::zicclsm;
use crate::halt_columns::halt_column_weights;
use crate::support::{self, Program};
use crate::tamper_support::{batch_error, batch_rejection, Proof};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::{prove_with_transcript, ProverPreprocessing};
use binary_jolt_verifier::admission::descriptor::envelope::REGISTERED_PREFIX_BYTES;
use binary_jolt_verifier::error::BinaryJoltVerifierError;

use crate::wire;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::{inspect, inspect_checked};
use binary_jolt_verifier::statement::Statement;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use binary_jolt_verifier::verifier::read_router;
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Zero, F128};

/// The separating program at `t = 8`, committed, under `rv64i_zicclsm`.
fn fixture() -> (
    Statement,
    ProverPreprocessing<TransparentBits>,
    Proof,
    Vec<Item>,
) {
    let (statement, preprocessing, witness) =
        support::program_fixture_under(Program::Separating, 8, ProgramMode::Committed, zicclsm());
    let ((proof, _), items) = wire::capture(|| {
        prove_with_transcript::<TransparentBits, BinaryJoltTranscript>(
            &preprocessing,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let _ = wire::check(&proof, preprocessing.verifier(), &statement);
    let (_, rv64i, _) = support::program_fixture_under(
        Program::Separating,
        8,
        ProgramMode::Committed,
        Configuration::RV64I,
    );
    assert!(verify(VerifyRequest::bytes(
        rv64i.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default()
    ))
    .is_err());
    (statement, preprocessing, proof, items)
}

/// Adding 1 to each of the 294 wire values, to `ram_initial_image`, and to each of the
/// 256 static values of each face makes `verify` reject in the batch that first reads
/// the changed value.
#[test]
fn every_configured_wire_and_static_value_is_bound() {
    let (statement, preprocessing, proof, items) = fixture();
    let header = inspect(&proof, preprocessing.verifier(), &statement).unwrap();
    let checked = inspect_checked(&proof, preprocessing.verifier(), &statement).unwrap();
    let router = read_router::<_, BinaryJoltTranscript>(&checked, &header, None, &[])
        .unwrap()
        .read_cycles(&checked)
        .unwrap()
        .values;
    assert!(router.exit.is_none());
    assert_eq!(router.straddle, None);
    assert_eq!(router.inc, None);
    let used_columns = checked.layout().used_columns();
    let mut cells = Vec::new();
    for (label, count) in [
        ("spartan.outer", 3),
        ("router.slots", 5),
        ("router.cycles", 18),
        ("memory.read", 7),
        ("memory.value", 4),
        ("memory.bytecode", 1),
        ("reduce.cycles", 256),
    ] {
        let ranges = wire::ranges(&items, label, "output")
            .take(count)
            .collect::<Vec<_>>();
        assert_eq!(ranges.len(), count);
        cells.extend(ranges);
    }
    assert_eq!(cells.len(), 294);
    for (changed, cell) in cells.into_iter().enumerate() {
        let mut altered = proof.clone();
        altered[cell.start] ^= 1;
        let expected = match changed {
            0..3 => "spartan.outer",
            3..8 => "router.slots",
            8..26 => "router.cycles",
            26..33 => "memory.read",
            33..37 => "memory.value",
            37 => "memory.bytecode",
            _ => "reduce.cycles",
        };
        let error = batch_rejection(preprocessing.verifier(), &statement, &altered);
        if changed < 38 || changed - 38 < used_columns {
            batch_error(error, expected);
        } else {
            // Padding has zero batch coefficients and is bound by the commitment opening.
            assert!(matches!(error, BinaryJoltVerifierError::Opening(_)));
        }
    }
    let mut altered = proof.clone();
    altered[wire::ranges(&items, "memory.image", "input")
        .next()
        .unwrap()
        .start] ^= 1;
    batch_error(
        batch_rejection(preprocessing.verifier(), &statement, &altered),
        "memory.image",
    );
    let halt_weights = halt_column_weights(zicclsm(), statement.device.panic);
    for (face, label, skip) in [(0, "memory.bytecode", 1), (1, "memory.image", 0)] {
        let columns = wire::ranges(&items, label, "output")
            .skip(skip)
            .collect::<Vec<_>>();
        assert_eq!(columns.len(), 256);
        for (y, &halt_weight) in halt_weights.iter().enumerate() {
            let mut altered = proof.clone();
            altered[columns[y].start] ^= 1;
            // The halt predicate binds its columns in the address batch.
            // The cycle batch binds the remaining columns through the transcript.
            let batch = if face == 1 {
                "memory.image"
            } else if halt_weight != F128::zero() {
                "memory.bytecode"
            } else {
                "reduce.cycles"
            };
            batch_error(
                batch_rejection(preprocessing.verifier(), &statement, &altered),
                batch,
            );
        }
        for len in [255, 257] {
            let mut altered = proof.clone();
            let last = &columns[255];
            if len == 255 {
                drop(altered.drain(last.clone()));
            } else {
                drop(altered.splice(last.end..last.end, [0; 16]));
            }
            assert!(verify(VerifyRequest::bytes(
                preprocessing.verifier(),
                &statement,
                &altered,
                ByteAdmission::Execution,
                Single::default()
            ))
            .is_err());
        }
    }
}

/// Empty M carries its coverage section and rejects a nonzero opcode declaration.
#[test]
fn empty_integer_execution_keeps_coverage_and_binds_opcode_populations() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let (statement, preprocessing, witness) =
        support::program_scheme::program_fixture_under_with_scheme::<WhirBits>(
            Program::CountingLoop,
            8,
            ProgramMode::Committed,
            configuration,
        );
    let (proof, _) = prove_with_transcript::<_, BinaryJoltTranscript>(
        &preprocessing,
        &statement,
        &witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    verify(VerifyRequest::bytes(
        preprocessing.verifier(),
        &statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let key = preprocessing.verifier();
    let header = inspect(&proof, key, &statement).unwrap();
    let checked = inspect_checked(&proof, key, &statement).unwrap();
    let values = read_router::<_, BinaryJoltTranscript>(&checked, &header, None, &[])
        .unwrap()
        .read_cycles(&checked)
        .unwrap()
        .values;
    assert!(values.exit.is_none());
    assert_eq!(header.records().iter().len(), 0);
    assert_eq!(checked.records().unwrap(), header.records());
    assert!(checked.prepared_integer().unwrap().plan().is_none());
    assert_eq!(
        header.counts().unwrap().integer_counts,
        [0; MOpcode::ALL.len()]
    );
    let _ = wire::check(&proof, key, &statement);
    for opcode in MOpcode::ALL {
        let mut changed = proof.clone();
        let start = class_wire::class_count_start(REGISTERED_PREFIX_BYTES, 0);
        assert_eq!(changed[start], 0);
        drop(changed.splice(start..=start, [1, 6 + opcode as u8, 1, 0, 0, 0, 1, 0, 0, 0]));
        let reject = |bytes: &[u8]| {
            assert!(
                verify(VerifyRequest::bytes(
                    key,
                    &statement,
                    bytes,
                    ByteAdmission::Execution,
                    Single::default()
                ))
                .is_err(),
                "opcode {opcode:?} verifies"
            );
        };
        reject(&changed);
        // Preserve the same body after the new class list, final PC and canonical padding.
        let end = start + 10 + size_of::<u64>();
        drop(changed.splice(
            end..header.body_offset() + 9,
            vec![0; end.next_multiple_of(8) - end],
        ));
        assert_eq!(
            inspect(&changed, key, &statement)
                .unwrap()
                .counts()
                .unwrap()
                .integer_counts[opcode as usize],
            1
        );
        reject(&changed);
    }
}
