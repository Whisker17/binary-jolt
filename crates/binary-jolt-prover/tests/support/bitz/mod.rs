//! Staged integer proofs of admitted WHIR rows: guests, checked round trips and chunk runs.
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    prover::{prove as prove_native, prove_with_transcript, wire_log},
};
use binary_jolt_transcript::schedule::Item;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    bitz::{piop::RecordCounts, plan::BitzPlan},
    error::BinaryJoltVerifierError,
    program::ProgramMode,
    proof::{inspect, inspect_checked, Header},
    statement::CheckedInputs,
    transcript::{RecordedTranscript, SessionTranscript},
    verifier::{replay_bytes, verify, ByteAdmission, Bytes, Single, VerifyRequest},
    whir::WhirBits,
};

use super::{
    certify,
    fixture::{self, Prepared as PreparedWith},
};

mod accounting;
pub mod chunks;
pub mod guest;
pub mod population;

pub type Prepared = PreparedWith<WhirBits>;

pub const MODES: [ProgramMode; 2] = [ProgramMode::Public, ProgramMode::Committed];

pub const RV64IM: Configuration = Configuration::RV64I.with(Addon::M);

pub fn mode_tag(mode: ProgramMode) -> u8 {
    match mode {
        ProgramMode::Public => 1,
        ProgramMode::Committed => 2,
    }
}

pub fn fixture_admission(configuration: Configuration, mode: ProgramMode) -> Admission {
    let row = rows::fixture(configuration, mode_tag(mode)).unwrap();
    Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap()
}

pub fn request<'a, S: BitsCommitmentProver>(
    prepared: &'a PreparedWith<S>,
    bytes: &'a [u8],
    admission: ByteAdmission,
) -> VerifyRequest<S, Bytes<'a, S>, Single> {
    VerifyRequest::bytes(
        prepared.preprocessing.verifier(),
        &prepared.statement,
        bytes,
        admission,
        Single::default(),
    )
}

/// Verification on the integer byte route.
pub fn integer(prepared: &Prepared, bytes: &[u8]) -> Result<(), BinaryJoltVerifierError> {
    verify(request(prepared, bytes, ByteAdmission::Integer)).map(drop)
}

/// Verification on the route that accepts every execution proof kind.
pub fn execution<S: BitsCommitmentProver>(
    prepared: &PreparedWith<S>,
    bytes: &[u8],
) -> Result<(), BinaryJoltVerifierError> {
    verify(request(prepared, bytes, ByteAdmission::Execution)).map(drop)
}

pub fn replay<T: SessionTranscript>(
    prepared: &Prepared,
    bytes: &[u8],
) -> Result<T, BinaryJoltVerifierError> {
    replay_bytes(request(prepared, bytes, ByteAdmission::Integer))
}

pub fn header<'a, S: BitsCommitmentProver>(
    prepared: &'a PreparedWith<S>,
    proof: &'a [u8],
) -> Header<'a> {
    let verifier = prepared.preprocessing.verifier();
    inspect(proof, verifier, &prepared.statement).unwrap()
}

pub fn checked<'a, S: BitsCommitmentProver>(
    prepared: &'a PreparedWith<S>,
    proof: &[u8],
) -> CheckedInputs<'a, S> {
    let verifier = prepared.preprocessing.verifier();
    inspect_checked(proof, verifier, &prepared.statement).unwrap()
}

pub fn counts(prepared: &Prepared, proof: &[u8]) -> RecordCounts {
    header(prepared, proof).counts().unwrap().integer_counts
}

pub fn selected(prepared: &Prepared, proof: &[u8]) -> Option<BitzPlan> {
    let checked = checked(prepared, proof);
    checked.prepared_integer().unwrap().plan().cloned()
}

pub fn prove<S: BitsCommitmentProver>(prepared: &PreparedWith<S>) -> Vec<u8> {
    prove_native(
        &prepared.preprocessing,
        &prepared.statement,
        &prepared.witness,
        &BinaryJoltBackend::optimized(),
    )
    .unwrap()
}

/// A proof with its wire log and the prover's recorded transcript.
pub fn recorded(prepared: &Prepared) -> (Vec<u8>, Vec<Item>, RecordedTranscript) {
    let ((native, transcript), mut logs) = wire_log::capture(|| {
        prove_with_transcript::<_, RecordedTranscript>(
            &prepared.preprocessing,
            &prepared.statement,
            &prepared.witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap_or_else(|error| {
            panic!(
                "configuration {}, program {:?}: {error:?}",
                prepared.witness.layout().configuration(),
                prepared.preprocessing.verifier().program().shape()
            )
        })
    });
    (native, logs.pop().unwrap(), transcript)
}

pub fn roundtrip(prepared: &Prepared) -> (Vec<u8>, Vec<Item>) {
    let (proof, log, _) = roundtrip_with_transcript(prepared);
    (proof, log)
}

/// Proves, reconciles the transcript with the planned census, and verifies on both routes.
pub fn roundtrip_with_transcript(prepared: &Prepared) -> (Vec<u8>, Vec<Item>, RecordedTranscript) {
    let layout = prepared.witness.layout();
    let live = prepared.witness.cycle_count();
    for (cycle, row) in prepared.witness.bits().iter().take(live).enumerate() {
        for chunk in layout.pos_ra() {
            assert!(
                chunk.checked_digit(row).is_ok(),
                "configuration {}, cycle {cycle}, position chunk {}: non-canonical indicators {:#x}",
                layout.configuration(),
                chunk.start(),
                chunk.stored(row),
            );
        }
    }
    let (native, log, transcript) = recorded(prepared);
    accounting::check(prepared, &native, &log, &transcript);
    execution(prepared, &native).unwrap();
    (native, log, transcript)
}

/// Where the first item with `label` starts.
pub fn site(log: &[Item], label: &str) -> usize {
    log.iter()
        .find(|item| item.label == label)
        .unwrap()
        .range
        .start
}

/// Where each output with `label` starts.
pub fn outputs<'a>(log: &'a [Item], label: &'a str) -> impl DoubleEndedIterator<Item = usize> + 'a {
    log.iter()
        .filter(move |item| item.label == label && item.kind == "output")
        .map(|item| item.range.start)
}
