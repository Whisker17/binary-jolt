#![cfg(feature = "test-utils")]
#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixture decoding and exact instruction observations must succeed"
)]

#[expect(dead_code, reason = "shared assembler covers the full instruction set")]
#[path = "../../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[expect(
    dead_code,
    reason = "shared fixture supports other binary multiply tests"
)]
#[path = "../../support/binary_multiply.rs"]
mod fixture;
#[path = "../../fixtures/planner/source.rs"]
mod source;
use crate::p1_count_header::wire::{class_count_start, keyed_exponents};
use binary_jolt_arith::{
    family::capacity::ladder_k,
    integer::{
        placement::{PlacementError, RecordPlacement},
        MOpcode,
    },
    Addon, Configuration, Layout,
};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::{transparent::TransparentBits, BitsCommitmentProver},
    family::{self, TraceCalls},
    plane::{BinaryJoltWitness, WitnessTraceRef},
    prover::{prove, wire_log},
};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::proof::{inspect, inspect_checked, stream::ProofReads};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::Single;
use binary_jolt_verifier::{
    admission::{
        descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows},
        wire_bound::FrontEndNonceInventory,
        Admission,
    },
    format::ProofKind,
    grinding::PhaseTable,
    hosting::Hosting,
    key::FamilyEntry,
    program::ProgramMode,
    statement::CheckedInputs,
    verifier::{verify, VerifyRequest},
    whir::WhirBits,
};
use binary_jolt_verifier::{preprocessing::VerifierPreprocessing, statement::Statement};
use fixture::Prepared;
use source::Implementation;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

fn configuration() -> Configuration {
    native_configuration().with(Addon::M)
}

fn native_configuration() -> Configuration {
    Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128)
}

fn fixture_admission(configuration: Configuration, mode: ProgramMode) -> Admission {
    let mode = match mode {
        ProgramMode::Public => 1,
        ProgramMode::Committed => 2,
    };
    let row = rows::fixture(configuration, mode).unwrap();
    Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap()
}

fn prepare<S: BitsCommitmentProver>(
    implementation: Implementation,
    iterations: u64,
    filler: usize,
    scheme: S::ProverSetup,
    admission: &Admission,
) -> Prepared<S>
where
    S::VerifierSetup: Clone,
{
    let configuration = match implementation {
        Implementation::Families => configuration(),
        Implementation::Software => Configuration::RV64I,
    };
    fixture::prepare_elf_with_scheme::<S>(
        &build_elf64(
            &source::words(implementation, filler),
            &[],
            StrtabOrder::GnuLd,
        ),
        configuration,
        ProgramMode::Committed,
        &iterations.to_le_bytes(),
        scheme,
        admission,
    )
}

fn scan(witness: &BinaryJoltWitness) -> TraceCalls {
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => family::scan(&trace.reader()).unwrap(),
        WitnessTraceRef::Wide(trace) => family::scan(&trace.reader()).unwrap(),
    }
}

pub(super) fn check_stream<S: BitsCommitmentProver>(
    preprocessing: &VerifierPreprocessing<S>,
    statement: &Statement,
    prove: impl FnOnce() -> Vec<u8>,
) -> (Vec<u8>, Vec<Item>) {
    let (proof, logs) = wire_log::capture(prove);
    let [items] = logs.try_into().unwrap();
    let reads = ProofReads::capture(|| {
        verify(VerifyRequest::bytes(
            preprocessing,
            statement,
            &proof,
            ByteAdmission::Execution,
            Single::default(),
        ))
    })
    .unwrap();
    reads
        .replay(&proof, || {
            Ok(inspect(&proof, preprocessing, statement)?.body_offset())
        })
        .unwrap();
    let mut cursor = 0;
    for item in &items {
        assert_eq!(item.range.start, cursor);
        cursor = item.range.end;
    }
    assert_eq!(cursor, proof.len());
    (proof, items)
}

fn roundtrip<S: BitsCommitmentProver>(prepared: &Prepared<S>) -> (Vec<u8>, Vec<Item>) {
    check_stream(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        || {
            prove(
                &prepared.preprocessing,
                &prepared.statement,
                &prepared.witness,
                &BinaryJoltBackend::optimized(),
            )
            .unwrap()
        },
    )
}

fn checked<'a, S: BitsCommitmentProver>(
    prepared: &'a Prepared<S>,
    proof: &[u8],
) -> CheckedInputs<'a, S> {
    inspect_checked(
        proof,
        prepared.preprocessing.verifier(),
        &prepared.statement,
    )
    .unwrap()
}

#[test]
fn mixed_guest_and_rv64i_twin_execute_the_same_computation() {
    for iterations in [0, 1, 3] {
        let mixed = prepare::<WhirBits>(
            Implementation::Families,
            iterations,
            4,
            (),
            &fixture_admission(configuration(), ProgramMode::Committed),
        );
        let twin = prepare::<TransparentBits>(
            Implementation::Software,
            iterations,
            4,
            (),
            &Admission::fixture::<TransparentBits>(Configuration::RV64I, ProgramMode::Committed),
        );
        let expected = (266_u64 * iterations).to_le_bytes();
        assert_eq!(mixed.statement.device.outputs, expected);
        assert_eq!(twin.statement.device.outputs, expected);
        let calls = scan(&mixed.witness);
        let exponents = family::exponents(&calls, &FamilyEntry::of(configuration()));
        for (entry, exponent) in FamilyEntry::of(configuration()).iter().zip(exponents) {
            let count = match entry.kind {
                1 | 4 => iterations,
                _ => 0,
            };
            // GF and CL encode positive counts as ceil(log2(count)) + 1. M uses class counts.
            let expected = match count {
                0 => 0,
                1 => 1,
                3 => 3,
                _ => unreachable!(),
            };
            assert_eq!(exponent, expected);
        }
        let counts = mixed.witness.integer_records().unwrap().counts();
        for opcode in MOpcode::ALL {
            assert_eq!(
                counts[opcode as usize],
                match opcode {
                    MOpcode::MUL | MOpcode::MULH | MOpcode::DIV | MOpcode::REM =>
                        iterations as usize,
                    _ => 0,
                }
            );
        }
        let twin_calls = scan(&twin.witness);
        assert_eq!(
            family::exponents(&twin_calls, &FamilyEntry::of(Configuration::RV64I)),
            [] as [u8; 0]
        );
    }
}

#[test]
fn log_twenty_and_twenty_two_workload_declarations_have_independent_integer_classes() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(8, 16, 0, configuration).unwrap();
    for trace_bits in [20_u32, 22] {
        let iterations = 1_u64 << (trace_bits - 6);
        let counts = MOpcode::ALL.map(|opcode| match opcode {
            MOpcode::MUL | MOpcode::MULH | MOpcode::DIV | MOpcode::REM => iterations,
            _ => 0,
        });
        let placement = RecordPlacement::new(&layout, trace_bits, &counts, &[]).unwrap();
        assert_eq!(placement.tiles().len(), 4);
        assert_eq!(placement.log_records(), Some(trace_bits - 4));
        assert_ne!(
            counts[MOpcode::MUL as usize],
            counts[MOpcode::MULH as usize]
                + counts[MOpcode::DIV as usize]
                + counts[MOpcode::REM as usize]
        );
        for tile in placement.tiles() {
            assert_eq!(1_u64 << tile.log_size, counts[tile.class_id as usize]);
            assert_eq!(tile.local_start, 0);
        }
        let mut boundary = [0; MOpcode::ALL.len()];
        boundary[MOpcode::MUL as usize] = 1_u64 << trace_bits;
        let full = RecordPlacement::new(&layout, trace_bits, &boundary, &[]).unwrap();
        assert_eq!(full.tiles()[0].class_id, MOpcode::MUL);
        assert_eq!(full.tiles()[0].log_size, trace_bits);
        assert_eq!(full.log_records(), Some(trace_bits));
        boundary[MOpcode::MUL as usize] += 1;
        assert_eq!(
            RecordPlacement::new(&layout, trace_bits, &boundary, &[]),
            Err(PlacementError::Counts)
        );
    }
}

#[test]
fn small_mixed_guest_and_twin_prove_under_the_default_protocols() {
    let admission = fixture_admission(configuration(), ProgramMode::Committed);
    let prepared = prepare::<WhirBits>(Implementation::Families, 1, 0, (), &admission);
    drop(roundtrip(&prepared));
    let prepared = prepare::<TransparentBits>(
        Implementation::Software,
        1,
        0,
        (),
        &Admission::fixture::<TransparentBits>(Configuration::RV64I, ProgramMode::Committed),
    );
    let (proof, items) = roundtrip(&prepared);
    let checked = checked(&prepared, &proof);
    let hosting = Hosting::of_descriptor(checked.families()).unwrap();
    let plan = PhaseTable::hosted(
        checked.log_T(),
        checked.layout(),
        checked.program_shape().log_image_words(),
        &hosting,
    )
    .unwrap();
    let nonces = FrontEndNonceInventory::from_plan(&plan).unwrap();
    let nonce_bytes = items
        .iter()
        .filter(|item| item.kind == "nonce")
        .map(|item| item.range.len())
        .sum::<usize>();
    assert_eq!(nonce_bytes, nonces.wire_bytes);
}

#[test]
fn mixed_guest_default_proves_and_decodes_with_independent_populations() {
    let admission = fixture_admission(configuration(), ProgramMode::Committed);
    let prepared = prepare::<WhirBits>(Implementation::Families, 3, 4, (), &admission);
    let (proof, items) = roundtrip(&prepared);
    let counts = inspect(
        &proof,
        prepared.preprocessing.verifier(),
        &prepared.statement,
    )
    .unwrap()
    .counts()
    .unwrap()
    .integer_counts;
    for opcode in [MOpcode::MUL, MOpcode::MULH, MOpcode::DIV, MOpcode::REM] {
        assert_eq!(counts[opcode as usize], 3);
    }
    assert!(items.iter().any(|item| item.label == "integer.piop.claims"));
    assert!(ProofKind::Integer.read(&proof).is_ok());
}

#[test]
fn enabled_empty_m_keeps_coverage_without_an_arithmetic_section() {
    let configuration = Configuration::RV64I.with(Addon::M);
    let elf = build_elf64(
        &fixture::guest_words(Configuration::RV64I),
        &[],
        StrtabOrder::GnuLd,
    );
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let admission = fixture_admission(configuration, mode);
        let prepared = fixture::prepare_elf_with_scheme::<WhirBits>(
            &elf,
            configuration,
            mode,
            &[],
            (),
            &admission,
        );
        let (mut wire, items) = roundtrip(&prepared);
        let header = inspect(
            &wire,
            prepared.preprocessing.verifier(),
            &prepared.statement,
        )
        .unwrap();
        assert_eq!(
            header.counts().unwrap().integer_counts,
            [0; MOpcode::ALL.len()]
        );
        assert!(checked(&prepared, &wire)
            .prepared_integer()
            .unwrap()
            .plan()
            .is_none());
        assert!(!items
            .iter()
            .any(|item| item.label.starts_with("integer.piop")));
        assert!(ProofKind::Integer.read(&wire).is_ok());
        let start = class_count_start(
            REGISTERED_PREFIX_BYTES,
            keyed_exponents(prepared.witness.layout().configuration()).count(),
        );
        assert_eq!(wire[start], 0);
        drop(wire.splice(start..=start, [1, MOpcode::MUL as u8, 1, 0, 0, 0]));
        assert!(verify(VerifyRequest::bytes(
            prepared.preprocessing.verifier(),
            &prepared.statement,
            &wire,
            ByteAdmission::Execution,
            Single::default()
        ))
        .is_err());
    }
}

#[test]
fn independent_integer_classes_prove_alone_and_with_skewed_populations() {
    let configuration = Configuration::RV64I.with(Addon::M);
    for (direct, general) in [(3, 0), (0, 3), (1, 5), (5, 1)] {
        let mut words = fixture::guest_words(Configuration::RV64I);
        let ending = words.split_off(words.len() - 1);
        words.extend(std::iter::repeat_n(
            fixture::binary_word(0x33, 1, 0, 10, 2, 4),
            direct,
        ));
        words.extend(std::iter::repeat_n(
            fixture::binary_word(0x33, 1, 4, 11, 4, 2),
            general,
        ));
        words.extend(ending);
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        for mode in [ProgramMode::Public, ProgramMode::Committed] {
            let admission = fixture_admission(configuration, mode);
            let prepared = fixture::prepare_elf_with_scheme::<WhirBits>(
                &elf,
                configuration,
                mode,
                &[],
                (),
                &admission,
            );
            let (proof, _) = roundtrip(&prepared);
            let counts = inspect(
                &proof,
                prepared.preprocessing.verifier(),
                &prepared.statement,
            )
            .unwrap()
            .counts()
            .unwrap()
            .integer_counts;
            assert_eq!(counts[MOpcode::MUL as usize], direct as u64);
            assert_eq!(counts[MOpcode::DIV as usize], general as u64);
            let checked = checked(&prepared, &proof);
            let placement = checked.families().integer_placement().unwrap();
            let mut reserved = 0u64;
            for (opcode, count) in [(MOpcode::MUL, direct), (MOpcode::DIV, general)] {
                let capacity = u64::from(ladder_k(2, count as u32).unwrap());
                assert_eq!(placement.capacities()[opcode as usize], capacity);
                reserved += capacity;
                let live = placement
                    .tiles()
                    .iter()
                    .filter(|tile| tile.class_id == opcode)
                    .map(|tile| 1usize << tile.log_size)
                    .sum::<usize>();
                assert_eq!(live, count);
            }
            assert_eq!(
                placement.log_records(),
                Some(reserved.next_power_of_two().ilog2())
            );
            assert!(ProofKind::Integer.read(&proof).is_ok());
        }
    }
}
