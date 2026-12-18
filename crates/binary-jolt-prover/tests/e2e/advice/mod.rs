//! Advice proofs with independently interpreted output and control words.
mod committed;
mod fixture;
mod physical;
mod ranges;
mod scoped;

use crate::{asm, support};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{word_mask::WordMask, Addon, Configuration, TraceExponent};
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::prover::wire_log;
use binary_jolt_prover::prover::{prove, prove_with_parameters};
use binary_jolt_prover::stages::memory::advice;
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::advice::execution::CheckedAdvisedExecution;
use binary_jolt_verifier::advice::reduction::{self, AdviceReductionProof, DEGREE};
use binary_jolt_verifier::advice::{AdviceError, AdvicePolicy, AdviceRegion};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::format::{ProofKind, PREFIX_BYTES};
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::proof::inspect_checked;
use binary_jolt_verifier::proof::{
    inspect,
    stream::{ProofReads, ReadSection},
};
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PayloadError, RecordedTranscript};
use binary_jolt_verifier::verifier::ByteAdmission;
use binary_jolt_verifier::verifier::{replay_bytes, verify, Single, VerifyRequest};
use binary_jolt_verifier::whir::params::ParameterSet;
pub(crate) use committed::address;
use committed::{committed_m_advice_fixture, Fixture};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use common::protected_words::ProtectedWords;
use jolt_field::{One, Zero, F128};
use jolt_transcript::TranscriptEvent;

const ADVICE_IDENTITY_START: usize = PREFIX_BYTES + 4 + 32;

fn check_advice_phases(
    transcript: &RecordedTranscript,
    region: AdviceRegion,
    digest: &[u8; 32],
    reads: &ProofReads,
    input: bool,
    output: bool,
) {
    let events = transcript.events();
    let mut last = events
        .iter()
        .position(|e| e == &TranscriptEvent::Absorb(digest.to_vec()))
        .unwrap();
    assert!(matches!(&events[last + 1], TranscriptEvent::Absorb(body) if body.len() > 32));
    let mut points = transcript
        .draws()
        .iter()
        .filter(|draw| draw.caller.file().ends_with("advice/reduction.rs"));
    if !input {
        let point = points.next().unwrap();
        assert_eq!(point.fields, 8);
        let columns = point.event - 256;
        let start = columns - 4 * usize::from(region.log_words()) - 1;
        assert!(last < start);
        assert!(matches!(&events[start], TranscriptEvent::Absorb(bytes) if bytes.len() == 16));
        for round in events[start + 1..columns].as_chunks::<4>().0 {
            assert!(
                matches!(round, [TranscriptEvent::Absorb(coefficients), TranscriptEvent::Absorb(nonce), TranscriptEvent::Squeeze(8), TranscriptEvent::Challenges(draw)]
                if coefficients.len() == 16 * DEGREE && nonce.len() == 8 && draw.len() == 1)
            );
        }
        assert!(events[columns..point.event]
            .iter()
            .all(|e| matches!(e, TranscriptEvent::Absorb(bytes) if bytes.len() == 16)));
        let bits: Vec<_> = transcript
            .grinds()
            .iter()
            .filter(|g| (start..columns).contains(&g.event))
            .map(|g| g.bits)
            .collect();
        assert_eq!(bits, vec![1; usize::from(region.log_words())]);
        last = point.event;
    }
    assert!(points.next().is_none());
    let mut snapshots = transcript
        .draws()
        .iter()
        .filter(|draw| draw.caller.file().ends_with("/src/continuation.rs"));
    for _ in 0..usize::from(input) + usize::from(output) {
        let draw = snapshots.next().unwrap();
        assert!(last < draw.event - 1);
        assert!(
            matches!(&events[draw.event - 1], TranscriptEvent::Absorb(c) if c.len() == 256 * 16)
        );
        assert_eq!(draw.fields, 8);
        last = draw.event;
    }
    let opening = reads.section_start(ReadSection::AdviceOpening);
    assert_eq!(opening.is_some(), !input);
    if let Some(opening) = opening {
        assert!(opening > reads.section_start(ReadSection::MainOpening).unwrap());
        let count = reads
            .nonce_sites()
            .filter(|(s, _, _)| *s == ReadSection::AdviceOpening)
            .count();
        let bridge = transcript
            .grinds()
            .iter()
            .rev()
            .filter(|g| g.bits > 0)
            .nth(count - 1)
            .unwrap();
        assert!(last < bridge.event);
    }
    if input || output {
        let seal = snapshots.next().unwrap();
        assert_eq!((seal.fields, seal.event + 1), (2, events.len()));
    }
    assert!(snapshots.next().is_none());
}

// keep: (c) the verifier replays the advice rounds and opening in transcript order
#[test]
fn reference_backend_proves_advice_with_shared_ram_read_state() {
    let bytes = [0x41; 8];
    let fixture = Fixture::new(&bytes, 8, 7, None, true);
    let proof = fixture.proof(&bytes);
    fixture
        .verify(&proof, Single(AdvicePolicy::Require))
        .unwrap();
    let mut transcript = None;
    let reads = ProofReads::capture(|| {
        transcript = Some(replay_bytes::<RecordedTranscript, _>(
            VerifyRequest::bytes(
                fixture.preprocessing.verifier(),
                &fixture.statement,
                &proof,
                ByteAdmission::Execution,
                Single(AdvicePolicy::Require),
            ),
        )?);
        Ok(())
    })
    .unwrap();
    let header = inspect(&proof, &fixture.preprocessing, &fixture.statement).unwrap();
    let advice = header.advice().unwrap();
    check_advice_phases(
        &transcript.unwrap(),
        advice.identity.region(),
        advice.digest,
        &reads,
        false,
        false,
    );
}

// keep: (e) the verifier enforces each advice policy on complete and malformed proofs
#[test]
fn typed_and_wire_single_apply_forbid_require_permit() {
    for (capacity, bytes) in [
        (8, vec![0x41; 8]),
        (16, vec![0x52; 9]),
        (64, vec![0x63; 32]),
    ] {
        let fixture = Fixture::new(&bytes, capacity, 7, None, true);
        let wire = fixture.proof(&bytes);
        let preprocessing = fixture.preprocessing.verifier();
        let header = inspect(&wire, preprocessing, &fixture.statement).unwrap();
        let present = header.advice().unwrap();
        let checked = inspect_checked(&wire, preprocessing, &fixture.statement).unwrap();
        let context = CheckedAdvisedExecution::single(
            &checked,
            1,
            header.parameter_set(),
            present.identity.clone(),
        )
        .unwrap();
        assert_eq!(present.n_max, 1);
        assert_eq!(present.digest, context.digest());
        let payload = ProofKind::Advised.read(&wire).unwrap();
        assert_eq!(&payload[..4], &present.n_max.to_le_bytes());
        assert_eq!(&payload[4..36], present.digest);
        let end = ADVICE_IDENTITY_START + 8 + 34 + 16 * present.identity.commitment().samples.len();
        let native = end.next_multiple_of(8);
        assert!(wire[end..native].iter().all(|&x| x == 0));
        assert_eq!(header.body_offset() % 8, 0);
        let check = |proof: &[u8], role| fixture.verify(proof, role);
        assert!(check(&wire, Single::default()).is_err());
        assert!(check(&wire, Single(AdvicePolicy::Forbid)).is_err());
        for policy in [AdvicePolicy::Require, AdvicePolicy::Permit] {
            check(&wire, Single(policy)).unwrap();
        }
        for (offset, value) in [(0, 0), (3, u8::MAX), (4, payload[4] ^ 1)] {
            let mut malformed = wire.clone();
            malformed[PREFIX_BYTES + offset] = value;
            assert!(check(&malformed, Single(AdvicePolicy::Require)).is_err());
        }
        for offset in end..native {
            let mut malformed = wire.clone();
            malformed[offset] = 1;
            assert!(check(&malformed, Single(AdvicePolicy::Permit)).is_err());
        }
        let mut retired = wire.clone();
        retired[0] = 7;
        let mut trailing = wire.clone();
        trailing.push(0);
        for malformed in [&retired, &trailing] {
            for policy in [
                AdvicePolicy::Forbid,
                AdvicePolicy::Require,
                AdvicePolicy::Permit,
            ] {
                assert!(check(malformed, Single(policy)).is_err());
            }
        }
        for length in [1, 30, native - 1, header.body_offset() - 1, wire.len() - 1] {
            assert!(check(&wire[..length], Single(AdvicePolicy::Permit)).is_err());
        }
        let mut omitted = Vec::new();
        ProofKind::RegisteredNative.write(&mut omitted);
        omitted.extend_from_slice(&wire[native..]);
        assert!(check(&omitted, Single(AdvicePolicy::Require)).is_err());
    }
    let fixture = Fixture::new(&[], 64, 7, None, true);
    let proof = prove(
        &fixture.preprocessing,
        &fixture.statement,
        &fixture.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap();
    for policy in [
        AdvicePolicy::Forbid,
        AdvicePolicy::Permit,
        AdvicePolicy::Require,
    ] {
        let result = fixture.verify(&proof, Single(policy));
        assert_eq!(result.is_ok(), policy != AdvicePolicy::Require);
    }
}

fn ram_offsets(log: &[Item]) -> [usize; 4] {
    let outputs = |label| {
        log.iter()
            .filter(|item| item.label == label && item.kind == "output")
            .map(|item| item.range.start)
            .collect::<Vec<_>>()
    };
    let read = outputs("memory.read");
    let value = outputs("memory.value");
    // Pair reads add four reflected register claims before RAM.
    let ram = if read.len() >= 10 { 8 } else { 4 };
    [read[ram + 1], read[ram], value[1], value[2]]
}

// keep: (e) the proof binds RAM endpoints, the advice digest and the nonce
#[test]
fn protected_single_rejects_binding_ram_endpoint_and_nonce_tampering() {
    let bytes = [0x37; 9];
    let fixture = Fixture::new(&bytes, 64, 7, Some(31), true);
    let (mut proof, logs) = wire_log::capture(|| fixture.proof(&bytes));
    let log = logs.first().unwrap();
    let rejected = |proof: &[u8]| {
        assert!(fixture
            .verify(proof, Single(AdvicePolicy::Require))
            .is_err());
    };
    for cap in [0, 2, u32::MAX] {
        proof[PREFIX_BYTES..PREFIX_BYTES + 4].copy_from_slice(&cap.to_le_bytes());
        rejected(&proof);
    }
    proof[PREFIX_BYTES..PREFIX_BYTES + 4].copy_from_slice(&1u32.to_le_bytes());
    for at in std::iter::once(PREFIX_BYTES + 4).chain(ram_offsets(log)) {
        proof[at] ^= 1;
        rejected(&proof);
        proof[at] ^= 1;
    }
    let at = log
        .iter()
        .find(|item| item.kind == "nonce")
        .unwrap()
        .range
        .start;
    let mut changed = proof.clone();
    changed[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    rejected(&changed);
    changed = proof.clone();
    drop(changed.splice(at..at, [0; 8]));
    rejected(&changed);
    fixture
        .verify(&proof, Single(AdvicePolicy::Require))
        .unwrap();
}

// keep: (e) the registered row fixes the trace parameters
#[test]
fn typed_advice_rejects_otherwise_supported_non_row_trace_set() {
    let fixture = Fixture::new(&[], 64, 7, None, true);
    let parameters = ParameterSet::trace(2).unwrap();
    assert!(matches!(
        prove_with_parameters(
            &fixture.preprocessing,
            &fixture.statement,
            &fixture.witness,
            &BinaryJoltBackend::optimized(),
            &parameters,
        ),
        Err(BinaryJoltProverError::Verifier(
            BinaryJoltVerifierError::Transcript(PayloadError::ParameterSet(2))
        ))
    ));
    let fixture = Fixture::new(&[0], 64, 7, None, true);
    let proof = fixture.proof(&[0]);
    let header = inspect(&proof, &fixture.preprocessing, &fixture.statement).unwrap();
    assert_eq!(header.parameter_set(), ParameterSet::default().id());
    assert_ne!(header.parameter_set(), parameters.id());
}

// keep: (e) advice bytes, identity and opening must come from the same execution
#[test]
fn identity_tampering_and_replayed_stream_mismatch_reject() {
    let bytes = vec![0x37; 9];
    let fixture = Fixture::new(&bytes, 64, 7, None, true);
    let mut other = bytes.clone();
    other[0] ^= 1;
    assert!(matches!(
        fixture.try_proof(&other),
        Err(BinaryJoltProverError::Advice(AdviceError::Replay))
    ));
    let other_fixture = Fixture::new(&other, 64, 7, None, true);
    let opening = |fixture: &Fixture, proof: &[u8]| {
        ProofReads::capture(|| fixture.verify(proof, Single(AdvicePolicy::Permit)))
            .unwrap()
            .section_start(ReadSection::AdviceOpening)
            .unwrap()
    };
    let foreign = other_fixture.proof(&other);
    let mut swapped = fixture.proof(&bytes);
    let start = opening(&fixture, &swapped);
    swapped.truncate(start);
    swapped.extend_from_slice(&foreign[opening(&other_fixture, &foreign)..]);
    assert!(matches!(
        fixture.verify(&swapped, Single(AdvicePolicy::Permit)),
        Err(BinaryJoltVerifierError::Advice(AdviceError::Opening(_)))
    ));
    for change_root in [true, false] {
        let mut tampered = fixture.proof(&bytes);
        if change_root {
            tampered[ADVICE_IDENTITY_START + 8 + 2] ^= 1;
        } else {
            tampered[ADVICE_IDENTITY_START..ADVICE_IDENTITY_START + 8]
                .copy_from_slice(&10u64.to_le_bytes());
        }
        assert!(fixture
            .verify(&tampered, Single(AdvicePolicy::Require))
            .is_err());
    }
    // Set 3 draws two commit samples at log W = 10.
    let bytes = vec![1; 4097];
    let fixture = Fixture::new(&bytes, 8192, 7, None, true);
    let mut proof = fixture.proof(&bytes);
    fixture
        .verify(&proof, Single(AdvicePolicy::Require))
        .unwrap();
    let header = inspect(&proof, &fixture.preprocessing, &fixture.statement).unwrap();
    assert_eq!(
        header.advice().unwrap().identity.commitment().samples.len(),
        2
    );
    proof[ADVICE_IDENTITY_START + 8 + 34] ^= 1;
    assert!(fixture
        .verify(&proof, Single(AdvicePolicy::Permit))
        .is_err());
}

// keep: (e) block acceptance binds the output hash and rejects a verified panic
#[test]
fn block_policy_requires_hash_and_successful_termination() {
    let expected: [u8; 32] = std::array::from_fn(|i| 3 * i as u8 + 1);
    let fixture = Fixture::new(&expected, 64, 7, None, true);
    let proof = fixture.proof(&expected);
    assert!(fixture.block_accepts(&proof, &expected));
    let mut wrong_hash = expected;
    wrong_hash[31] ^= 1;
    assert!(!fixture.block_accepts(&proof, &wrong_hash));
    let panic = Fixture::with_panic(&expected, 64, 7, None, false, true);
    let panic_proof = panic.proof(&expected);
    assert_eq!(
        panic.statement.device.outputs.get(32..64),
        Some(expected.as_slice())
    );
    panic
        .verify(&panic_proof, Single(AdvicePolicy::Require))
        .unwrap();
    assert!(!panic.block_accepts(&panic_proof, &expected));
}

// keep: (e) an unfinished guest cannot prove a single execution
#[test]
fn prover_refuses_unterminated_advice_execution() {
    let expected = [0x23; 32];
    let unterminated = Fixture::new(&expected, 64, 7, None, false);
    assert!(unterminated.try_proof(&expected).is_err());
}

// keep: (a) the committed MUL guest uses a live integer plan
#[test]
fn committed_advice_roundtrips_with_live_bitz_records() {
    let fixture = committed_m_advice_fixture(TraceExponent::literal::<7>());
    let bytes = 23_u64.to_le_bytes();
    let proof = fixture.proof(&bytes);
    assert!(
        inspect_checked(&proof, &fixture.preprocessing, &fixture.statement)
            .unwrap()
            .prepared_integer()
            .unwrap()
            .plan()
            .is_some()
    );
    fixture
        .verify(&proof, Single(AdvicePolicy::Require))
        .unwrap();
}

// keep: (b) the generated one-MUL schedule agrees with the committed advice proof.
#[test]
fn generated_schedule_verifies_committed_advice_with_live_mul() {
    use binary_jolt_verifier::bitz::{plan::PlanError, prepared::PinnedArithmetic};

    #[expect(
        clippy::unreadable_literal,
        reason = "the schedule emitter writes plain integer literals"
    )]
    const ENTRY: Option<fn() -> Result<PinnedArithmetic, PlanError>> =
        include!("../../rest/advice/generated_mul_schedule.rs");

    let descriptor = rows::advice_fixture(Configuration::RV64I.with(Addon::M)).unwrap();
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    let trace_exponent = TraceExponent::literal::<12>();
    let source =
        PinnedArithmetic::integer_image_source(&descriptor, trace_exponent.get(), &counts).unwrap();
    let fixture_source = include_str!("../../rest/advice/generated_mul_schedule.rs");
    assert_eq!(
        fixture_source.split_once('\n').unwrap().1.trim_end(),
        source
    );

    let fixture = committed_m_advice_fixture(trace_exponent);
    let bytes = 23_u64.to_le_bytes();
    let wire = fixture.proof(&bytes);
    let verifier = fixture.preprocessing.verifier();
    let schedule = ENTRY.unwrap()().unwrap();
    let header = inspect(&wire, verifier, &fixture.statement).unwrap();
    assert_eq!(header.counts().unwrap().integer_counts, counts);
    let checked = inspect_checked(&wire, verifier, &fixture.statement).unwrap();
    let prepared = checked.prepared_integer().unwrap();
    let plan = prepared.plan().unwrap();
    let placement = checked.families().integer_placement().unwrap();
    assert_eq!(plan.committed_bits, placement.committed_bits());
    assert_eq!(plan.pointer_chunks, Some(3));
    assert_eq!(
        schedule,
        PinnedArithmetic::from_layout(prepared.layout().unwrap().clone(), plan.clone()).unwrap()
    );
    let length = verify(VerifyRequest::required_bytes(
        verifier,
        &fixture.statement,
        &wire,
    ))
    .unwrap();
    assert_eq!(length, bytes.len() as u64);
}
