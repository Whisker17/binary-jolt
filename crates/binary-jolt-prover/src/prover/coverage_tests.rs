//! Native G2 acceptance with P7 records in the original commitment.

#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "fixtures and proof mutations assert admitted native shapes"
)]

#[expect(
    dead_code,
    reason = "the shared assembler fixture also serves other execution suites"
)]
mod fixture {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/binary_multiply.rs"
    ));
}

use crate::backend::BinaryJoltBackend;
use crate::witness_fixtures::asm;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::admission::{descriptor::rows, Admission};
use binary_jolt_verifier::advice::AdvicePolicy;
use binary_jolt_verifier::bitz::piop::RecordCounts;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::{admit_integer, write_header};
use binary_jolt_verifier::verifier::{verify, ByteAdmission, Single, VerifyRequest};
use binary_jolt_verifier::whir::WhirBits;
use fixture::Prepared;

use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// Independent ISA encodings, with three MUL, DIV and REM records to exercise
/// padding of both groups. Operands stay in source registers x2 and x4.
fn all_class_instructions() -> Vec<(u32, u32)> {
    vec![
        (0x33, 0),
        (0x33, 1),
        (0x33, 2),
        (0x33, 3),
        (0x33, 4),
        (0x33, 5),
        (0x33, 6),
        (0x33, 7),
        (0x3b, 0),
        (0x3b, 4),
        (0x3b, 5),
        (0x3b, 6),
        (0x3b, 7),
        (0x33, 0),
        (0x33, 0),
        (0x33, 4),
        (0x33, 4),
        (0x33, 6),
        (0x33, 6),
    ]
}

fn prepare(instructions: &[(u32, u32)], mode: ProgramMode) -> Prepared<WhirBits> {
    let mut words = vec![
        asm::auipc(20, 0),
        asm::addi(20, 20, -8),
        asm::addi(2, 0, -21),
        asm::addi(4, 0, 3),
    ];
    words.extend(
        instructions
            .iter()
            .map(|&(opcode, funct3)| fixture::binary_word(opcode, 1, funct3, 10, 2, 4)),
    );
    words.push(asm::jolt_success());
    let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
    let configuration = Configuration::RV64I.with(Addon::M);
    let row = rows::fixture(
        configuration,
        match mode {
            ProgramMode::Public => 1,
            ProgramMode::Committed => 2,
        },
    )
    .unwrap();
    fixture::prepare_elf_with_scheme::<WhirBits>(
        &elf,
        configuration,
        mode,
        &[],
        (),
        &Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap(),
    )
}

struct Coverage {
    counts: RecordCounts,
    outputs: Vec<usize>,
    group_sums: Vec<usize>,
    after_address: usize,
}

fn prove(prepared: &Prepared<WhirBits>) -> (Vec<u8>, Coverage) {
    let (proof, mut logs) = super::wire_log::capture(|| {
        super::prove(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap()
    });
    let log = logs.pop().unwrap();
    let counts = admit_integer(
        &proof,
        prepared.preprocessing.verifier(),
        &prepared.statement,
        AdvicePolicy::Forbid,
        None,
    )
    .unwrap()
    .header()
    .counts()
    .unwrap()
    .integer_counts;
    // On this public M-only row, the address is followed by the hosted pointer claims.
    let mut outputs = log
        .iter()
        .filter(|i| i.label == "memory.bytecode" && i.kind == "output");
    let after_address = outputs.next().unwrap().range.end;
    let coverage = log
        .iter()
        .filter(|i| i.label == "integer.coverage")
        .flat_map(|i| i.range.clone().step_by(16))
        .collect();
    (
        proof,
        Coverage {
            counts,
            outputs: outputs.map(|i| i.range.start).collect(),
            group_sums: coverage,
            after_address,
        },
    )
}

fn accepts(prepared: &Prepared<WhirBits>, proof: &[u8]) -> bool {
    verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        proof,
        ByteAdmission::Integer,
        Single::default(),
    ))
    .is_ok()
}

fn change_counts(prepared: &Prepared<WhirBits>, proof: &[u8], counts: RecordCounts) -> Vec<u8> {
    let admitted = admit_integer(
        proof,
        prepared.preprocessing.verifier(),
        &prepared.statement,
        AdvicePolicy::Forbid,
        None,
    )
    .unwrap();
    let mut header = *admitted.header().counts().unwrap();
    header.integer_counts = counts;
    let mut out = Vec::new();
    write_header(admitted.checked(), None, &header, |_, _, bytes| {
        out.extend_from_slice(bytes);
    })
    .unwrap();
    out.extend_from_slice(&proof[admitted.header().body_offset()..]);
    out
}

#[test]
fn coverage_all_thirteen_classes_accept_and_record_suppression_rejects() {
    let prepared = prepare(&all_class_instructions(), ProgramMode::Public);
    let (proof, coverage) = prove(&prepared);
    assert!(coverage.counts.into_iter().all(|count| count > 0));
    assert_eq!(coverage.counts[MOpcode::MUL as usize], 3);
    assert_eq!(coverage.counts[MOpcode::DIV as usize], 3);
    assert_eq!(coverage.counts[MOpcode::REM as usize], 3);
    assert!(accepts(&prepared, &proof));

    let mut suppressed = coverage.counts;
    suppressed[MOpcode::DIV as usize] -= 1;
    assert!(!accepts(
        &prepared,
        &change_counts(&prepared, &proof, suppressed)
    ));
}

#[test]
fn coverage_class_relabel_rejects_an_otherwise_honest_proof() {
    let prepared = prepare(&all_class_instructions(), ProgramMode::Public);
    let (proof, coverage) = prove(&prepared);
    assert!(accepts(&prepared, &proof));

    let mut relabelled = coverage.counts;
    relabelled[MOpcode::DIV as usize] -= 1;
    relabelled[MOpcode::DIVU as usize] += 1;
    assert_eq!(
        relabelled.iter().sum::<u64>(),
        coverage.counts.iter().sum::<u64>()
    );
    assert!(!accepts(
        &prepared,
        &change_counts(&prepared, &proof, relabelled)
    ));
}

#[test]
fn coverage_one_empty_group_beside_a_nonempty_group_accepts() {
    for instructions in [vec![(0x33, 0); 3], vec![(0x33, 4); 3]] {
        let prepared = prepare(&instructions, ProgramMode::Public);
        let (proof, coverage) = prove(&prepared);
        assert_eq!(
            coverage.counts.iter().filter(|&&count| count != 0).count(),
            1
        );
        assert_eq!(coverage.counts.iter().sum::<u64>(), 3);
        assert!(accepts(&prepared, &proof));
    }
}

#[test]
fn coverage_empty_declaration_on_an_active_advice_lane_rejects() {
    let prepared = prepare(&[(0x33, 0); 3], ProgramMode::Public);
    let (proof, coverage) = prove(&prepared);
    assert_eq!(coverage.counts[MOpcode::MUL as usize], 3);
    assert!(accepts(&prepared, &proof));

    // The descriptor preamble already binds these counts. This mutation
    // checks that an honest active-lane proof cannot be relabelled as empty.
    // It does not isolate the bytecode relation's zero-lane equation.
    let mut empty = coverage.counts;
    empty.fill(0);
    assert!(!accepts(
        &prepared,
        &change_counts(&prepared, &proof, empty)
    ));
}

#[test]
fn coverage_pointer_digit_mirror_and_padding_claims_authenticate_the_original_root() {
    let prepared = prepare(&[(0x33, 0); 3], ProgramMode::Public);
    let (proof, coverage) = prove(&prepared);
    assert!(accepts(&prepared, &proof));
    // These edits test authentication of the endpoint claims against an
    // honest original root. They alter claims rather than committed cells.
    // Each class sends d direct digits, d mirrored digits and padding G.
    let reads = coverage.outputs.len();
    assert!(reads >= 3 && reads % 2 == 1);
    let digits = (reads - 1) / 2;
    for read in [0, digits, reads - 1] {
        let mut altered = proof.clone();
        altered[coverage.outputs[read]] ^= 1;
        assert!(!accepts(&prepared, &altered), "pointer endpoint {read}");
    }
}

#[test]
fn coverage_group_sums_reject_tampering() {
    let prepared = prepare(&all_class_instructions(), ProgramMode::Public);
    let (proof, coverage) = prove(&prepared);
    assert!(accepts(&prepared, &proof));

    assert_ne!(coverage.group_sums.len(), 0);
    for index in coverage.group_sums {
        let mut altered = proof.clone();
        altered[index] ^= 1;
        assert!(!accepts(&prepared, &altered));
    }
}

#[test]
fn coverage_empty_enabled_groups_accept_without_record_payload() {
    let prepared = prepare(&[], ProgramMode::Public);
    let (proof, coverage) = prove(&prepared);
    assert!(coverage.counts.into_iter().all(|count| count == 0));
    assert_eq!(coverage.outputs.len(), 0);
    assert_eq!(coverage.group_sums.len(), 0);
    assert!(accepts(&prepared, &proof));
}

// keep: (d) empty integer coverage cannot carry a record output
#[test]
fn empty_coverage_rejects_an_unexpected_record_output() {
    let prepared = prepare(&[], ProgramMode::Public);
    let (mut proof, coverage) = prove(&prepared);
    let _ = proof.splice(
        coverage.after_address..coverage.after_address,
        1_u128.to_le_bytes(),
    );
    assert!(!accepts(&prepared, &proof));
}
