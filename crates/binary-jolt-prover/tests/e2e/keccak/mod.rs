//! Keccak port calls from the guest through the native GKR: geometry, streams and rejections.
use binary_jolt_arith::{
    keccak::{KeccakNative, KeccakPartition},
    Addon, Configuration, KeccakCall, TraceExponent,
};
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_transcript::{schedule::Item, RegrindingTranscript};
use binary_jolt_verifier::{
    admission::Admission,
    commitment::BitsCommitmentScheme,
    error::BinaryJoltVerifierError,
    grinding::RoundBatch,
    hosting::Hosting,
    preprocessing::VerifierPreprocessing,
    program::ProgramMode,
    proof::{inspect, inspect_checked, stream::ProofReads},
    statement::{CheckedInputs, Statement},
    verifier::{replay_bytes, verify, ByteAdmission, Single, VerifyRequest},
    whir::WhirBits,
};
use jolt_field::F128;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

use crate::{
    asm,
    keccak_fixture::{self as fixture, Prepared, COMPILED_GUEST},
    wire,
};

mod backend;
mod hash;
mod mixed;
mod mutations;
mod scale;
mod splices;
mod streaming;
mod vectors;

use mixed::fixture_admission;
pub(super) use mixed::{mixed_keccak_fixture, mixed_keccak_gate_fixture};

const XKECCAK: Configuration = Configuration::RV64I.with(Addon::Xkeccak);

fn check<S: BitsCommitmentProver>(
    prepared: &Prepared<S>,
    proof: &[u8],
) -> Result<(), BinaryJoltVerifierError> {
    verify(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .map(drop)
}

/// Verifies with fresh nonces, so an altered message fails at its algebraic relation.
fn regrind<S: BitsCommitmentProver>(
    prepared: &Prepared<S>,
    proof: &[u8],
) -> Result<(), BinaryJoltVerifierError> {
    replay_bytes::<RegrindingTranscript, _>(VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .map(drop)
}

fn compiled(mode: ProgramMode) -> Prepared {
    fixture::prepare(COMPILED_GUEST, XKECCAK, mode, &7u64.to_le_bytes(), None)
}

fn native_batch(slots: &[u8]) -> KeccakNative {
    KeccakNative::from_slots(slots.try_into().unwrap()).unwrap()
}

fn messages(items: &[Item]) -> impl Iterator<Item = usize> + '_ {
    items
        .iter()
        .skip_while(|i| i.label != "keccak.output_flags")
        .take_while(|i| i.label != "keccak.split")
        .filter(|i| matches!(i.label, "computed" | "round"))
        .flat_map(|i| i.range.clone().step_by(16))
}

fn first_record<S: BitsCommitmentScheme>(
    proof: &[u8],
    items: &[Item],
    key: &VerifierPreprocessing<S>,
    statement: &Statement,
) -> Vec<usize> {
    let checked = inspect_checked(proof, key, statement).unwrap();
    let count = checked.families().keccak_ports()[0]
        .shape
        .link_outputs()
        .len();
    let columns = usize::from(checked.static_geometry().is_some()) * 256;
    let offsets = wire::ranges(items, "memory.bytecode", "output")
        .skip(1 + columns)
        .take(count)
        .map(|r| r.start)
        .collect::<Vec<_>>();
    assert_eq!(offsets.len(), count);
    offsets
}

fn stream_roundtrip<S: BitsCommitmentScheme>(
    bytes: &[u8],
    key: &VerifierPreprocessing<S>,
    statement: &Statement,
) -> ProofReads {
    let reads = wire::check(bytes, key, statement);
    let mut unaligned = vec![0];
    unaligned.extend(bytes);
    let _ = wire::check(&unaligned[1..], key, statement);
    reads
}

fn check_roundtrip<S: BitsCommitmentProver>(prepared: &Prepared<S>) {
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let key = prepared.preprocessing.verifier();
    let reads = stream_roundtrip(&proof, key, &prepared.statement);
    let checked = inspect_checked(&proof, key, &prepared.statement).unwrap();
    assert!(checked.ports_present());
    assert!(reads.keccak_fields() > 0);
    assert_eq!(reads.keccak_fields(), messages(&items).count());
    assert_eq!(
        inspect(&proof, key, &prepared.statement)
            .unwrap()
            .exponents(),
        prepared.exponents
    );
}

// keep: (a) one guest calls all four flavours and opens both WHIR commitments in both modes
#[test]
fn k5_compiled_all_flavour_guest_has_both_complete_whir_openings() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let prepared = fixture::prepare_with_scheme::<WhirBits>(
            COMPILED_GUEST,
            XKECCAK,
            mode,
            &7u64.to_le_bytes(),
            None,
            (),
            &Admission::fixture::<WhirBits>(XKECCAK, mode),
        );
        assert_eq!(prepared.flavours, KeccakCall::ALL);
        assert_eq!(
            prepared.statement.device.outputs,
            0x7b17_e827_d294_fa3eu64.to_le_bytes()
        );
        // Both modes prove at the guest's own length, the public one at an admitted tier.
        assert_eq!(
            prepared.witness.trace_exponent().unwrap(),
            TraceExponent::try_from(u64::from(prepared.unpadded_log_t)).unwrap()
        );
        check_roundtrip(&prepared);
    }
}

// keep: (d) the short corner binds its zero extension before drawing the top coordinate
#[test]
fn imbalanced_keccak_sends_the_extended_short_lanes() {
    use binary_jolt_arith::records::KeccakRecord;
    use binary_jolt_verifier::points::eq_index;
    use binary_jolt_verifier::test_utils::grind_audit::{check_phase_table, record, PhaseLoss};
    use binary_jolt_verifier::transcript::RecordedTranscript;
    use jolt_transcript::TranscriptEvent;

    let elf = fixture::literal_guest_with_prelude(
        XKECCAK,
        KeccakCall::Sha3_256_64,
        &[
            asm::addi(5, 0, 513),
            KeccakCall::KeccakF.word(),
            asm::addi(5, 5, -1),
            asm::bne(5, 0, -8),
        ],
    );
    let prepared = fixture::prepare(&elf, XKECCAK, ProgramMode::Committed, &[], None);
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let verifier = prepared.preprocessing.verifier();
    let header = inspect(&proof, verifier, &prepared.statement).unwrap();
    assert_eq!(header.exponents(), prepared.exponents);
    let native = native_batch(header.exponents());
    assert_eq!((native.m(), native.n(), native.low()), (1, 11, 10));
    let phases = record(verifier, &prepared.statement, &proof).unwrap();
    assert!(check_phase_table(verifier, &prepared.statement, &proof, &phases).unwrap() > 0);
    let early = phases.iter().filter_map(|phase| {
        let PhaseLoss::Algebraic { price } = &phase.loss else {
            return None;
        };
        matches!(phase.name, "KeccakLow" | "KeccakTop" | "KeccakInitial").then_some((
            phase.name,
            price.loss,
            price.required_bits,
            phase.bits,
        ))
    });
    assert!(early.eq([
        ("KeccakLow", 20, 5, 5),
        ("KeccakTop", 2, 1, 1),
        ("KeccakInitial", 16, 4, 4),
    ]));
    let recorded: RecordedTranscript = replay_bytes(VerifyRequest::bytes(
        verifier,
        &prepared.statement,
        &proof,
        ByteAdmission::Execution,
        Single::default(),
    ))
    .unwrap();
    let low = recorded
        .draws()
        .iter()
        .find(|draw| draw.caller.file().ends_with("stages/link/keccak.rs") && draw.fields == 10)
        .unwrap();
    let TranscriptEvent::Challenges(point) = &recorded.events()[low.event] else {
        unreachable!("the recorder identifies a point draw");
    };
    let short = prepared.port_records().pop().unwrap();
    let output = KeccakRecord::complete(short.s12);
    let first = |label| {
        wire::values(
            &proof,
            wire::ranges(&items, label, "fields").next().unwrap(),
        )
    };
    let flags = first("keccak.output_flags");
    assert_eq!(flags.len(), 2);
    let live = flags.into_iter().sum::<F128>();
    let short_bits = usize::from(native.local_log(KeccakPartition::Short).unwrap());
    let extension = eq_index(&point[short_bits..], 0).unwrap();
    let local: [F128; 25] = std::array::from_fn(|lane| {
        let pad = F128::from_raw(u128::from(KeccakRecord::DEAD_OUTPUT[lane]));
        pad + live * (F128::from_raw(u128::from(output[lane])) + pad)
    });
    let extended: [F128; 25] = std::array::from_fn(|lane| {
        let pad = F128::from_raw(u128::from(KeccakRecord::DEAD_OUTPUT[lane]));
        pad + extension * (local[lane] + pad)
    });
    assert_ne!(local, extended);
    assert_eq!(first("keccak.output_lanes"), extended);
}

// keep: (e) the native Keccak header rejects family, cycle, record and trace limit violations
#[test]
fn k1_native_keccak_header_bounds() {
    use binary_jolt_verifier::admission::descriptor::DomainError;

    let fixture = fixture::literal_guest(XKECCAK, KeccakCall::Sha3_256_64);
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        let admission = fixture_admission(XKECCAK, mode);
        let prepared = fixture::prepare_with_scheme::<WhirBits>(
            &fixture,
            XKECCAK,
            mode,
            &[],
            None,
            (),
            &admission,
        );
        let header = |log_t, slots: [u8; 2]| {
            CheckedInputs::of_header(
                prepared.preprocessing.verifier(),
                &prepared.statement,
                TraceExponent::try_from(log_t).unwrap(),
                prepared.witness.layout().log_K_ram() as u8,
                &slots,
                prepared.witness.final_pc(),
            )
            .map(drop)
        };
        assert!(matches!(
            header(9, [34, 0]),
            Err(BinaryJoltVerifierError::FamilyExponent {
                family: 0,
                exponent: 34
            })
        ));
        for (log_t, byte, resource) in [(9, 11, "live cycles"), (28, 30, "Keccak records")] {
            assert!(matches!(header(log_t, [byte, 0]),
                Err(BinaryJoltVerifierError::InvalidHeader(DomainError::Resource(actual))) if actual == resource
            ));
        }
        assert!(header(30, [0, 31]).is_err());
    }
}

// keep: (a) registered one-call chunks below the Keccak padding floor prove and verify
#[test]
fn k1_keccak_padding_floor_on_a_short_standard_trace() {
    let mode = ProgramMode::Public;
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        &fixture::literal_guest(XKECCAK, KeccakCall::Sha3_256_64),
        XKECCAK,
        mode,
        &[],
        None,
        (),
        &fixture_admission(XKECCAK, mode),
    );
    assert!(prepared.witness.trace_exponent().unwrap().get() < 9);
    assert_eq!(prepared.flavours.len(), 1);
    let batch = native_batch(&prepared.exponents);
    assert_eq!((batch.m(), batch.n(), batch.low()), (0, 9, 9));
    assert_eq!(batch.local_log(KeccakPartition::Sponge), None);
    check_roundtrip(&prepared);
}

fn empty_guest() -> Vec<u8> {
    build_elf64(
        &[
            asm::auipc(20, 0),
            asm::addi(20, 20, -8),
            asm::addi(0, 0, 0),
            asm::jolt_success(),
        ],
        &[],
        StrtabOrder::GnuLd,
    )
}

// keep: (a) a live Xkeccak key with no call sends no family phase in either program mode
#[test]
fn xkeccak_empty_execution_has_no_family_phases() {
    for mode in [ProgramMode::Public, ProgramMode::Committed] {
        check_empty(mode);
    }
}

fn check_empty(mode: ProgramMode) {
    let prepared = fixture::prepare_with_scheme::<WhirBits>(
        &empty_guest(),
        XKECCAK,
        mode,
        &[],
        None,
        (),
        &Admission::fixture::<WhirBits>(XKECCAK, mode),
    );
    assert_eq!(prepared.flavours, [] as [KeccakCall; 0]);
    assert_eq!(prepared.exponents, [0, 0]);
    let checked = CheckedInputs::of_header(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        prepared.witness.trace_exponent().unwrap(),
        prepared.witness.layout().log_K_ram() as u8,
        &prepared.exponents,
        prepared.witness.final_pc(),
    )
    .unwrap();
    assert_eq!(checked.families().keccak_ports(), []);
    assert!(!checked.ports_present());
    assert_eq!(checked.families().placement().rects(), []);
    let hosting = Hosting::of_descriptor(checked.families()).unwrap();
    assert!(hosting.members(RoundBatch::Bytecode).next().is_none());
    assert_eq!(hosting.link_groups(), Vec::new());
    let (proof, items) = wire::capture(|| prepared.prove().unwrap());
    let key = prepared.preprocessing.verifier();
    let header = inspect(&proof, key, &prepared.statement).unwrap();
    assert_eq!(header.exponents(), [0, 0]);
    assert!(header.counts().is_none());
    assert!(
        checked.families().binary().is_empty(),
        "unexpected binary table"
    );
    let reads = stream_roundtrip(&proof, key, &prepared.statement);
    assert_eq!(reads.keccak_fields(), 0);
    assert!(!items
        .iter()
        .any(|i| i.label.starts_with("keccak.") || i.label == "memory.bytecode.ports"));
}
