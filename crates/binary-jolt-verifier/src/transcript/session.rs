//! Binary-owned identity, closed payloads and native-state initialization.

use crate::bitz::piop::{self, IntegerLayout, LogicalBitQuery, PiopError, PiopProof};
use crate::commitment::BitsCommitmentScheme;
use crate::error::BinaryJoltVerifierError;
use crate::format::{FormatError, FORMAT_EPOCH};
use crate::hash_suite::HashSuite;
use crate::preprocessing::VerifierPreprocessing;
use crate::proof::stream::Stream;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use crate::test_utils::dump::mutation::{self, Change};
use binary_jolt_arith::Configuration;
use binary_jolt_integer::ProofPrime;
#[cfg(feature = "prover")]
use binary_jolt_integer::Residue;
#[cfg(feature = "test-utils")]
use binary_jolt_keccak::{Adapter, Error as KeccakError, VerificationClaim};
#[cfg(any(test, feature = "test-utils"))]
use binary_jolt_transcript::RegrindingTranscript;
#[cfg(feature = "prover")]
use binary_jolt_transcript::{prepare_public_grind, PreparedPow};
use binary_jolt_transcript::{LaneKeccak, LaneTranscript};
use jolt_field::F128;
#[cfg(feature = "test-utils")]
use jolt_transcript::IdentityHasher as Shake128;
#[cfg(all(feature = "prover", feature = "test-utils"))]
use jolt_transcript::KeepChallenges;
use jolt_transcript::ProverState;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use jolt_transcript::RecordedGrind;
use jolt_transcript::{
    protocol_tag, word_padding, Encoding, FieldTranscript, Transcript, VerifierState,
};
#[cfg(feature = "prover")]
use jolt_transcript::{ProverTranscript, PublicTrialTranscript, VerificationError};
#[cfg(any(test, feature = "test-utils"))]
use jolt_transcript::{Script, ScriptedTranscript};
use sealed::{Native, Payload as PayloadSeal};
use shake::digest::{ExtendableOutput, Update, XofReader};
#[cfg(not(feature = "test-utils"))]
use shake::Shake128;
use spongefish::SessionId;
#[cfg(any(test, feature = "test-utils"))]
use std::borrow::BorrowMut;
#[cfg(any(test, feature = "test-utils"))]
use std::cell::Cell;
#[cfg(any(test, feature = "test-utils"))]
use std::sync::{Arc, OnceLock};
#[cfg(feature = "test-utils")]
use std::thread::LocalKey;
use thiserror::Error;

/// Whether the verifier holds decoded program rows or a committed program key.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProgramMode {
    #[default]
    Public = 0,
    Committed = 1,
}

/// A malformed binary payload; rejected before its transcript effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum PayloadError {
    #[error("integer is outside its admitted range")]
    WordRange,
    #[error("payload has the wrong schedule-bound length")]
    Length,
    #[error("unsupported trace parameter set {0}")]
    ParameterSet(u8),
    #[error("family protocol identity is inconsistent with the configuration or registration")]
    FamilyProtocol,
    #[error(transparent)]
    Format(#[from] FormatError),
}

/// Separators inside the statement and the advised execution digest preimage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolTag {
    Continuation,
    AdvisedExecution,
}
impl ProtocolTag {
    pub const ALL: [Self; 2] = [Self::Continuation, Self::AdvisedExecution];
    pub const fn bytes(self) -> [u8; 32] {
        protocol_tag(match self {
            Self::Continuation => b"binary-jolt/continuation/v1".as_slice(),
            Self::AdvisedExecution => b"binary-jolt/advised-exec/v1".as_slice(),
        })
    }

    #[expect(clippy::indexing_slicing, reason = "checked protocol tag ordinals")]
    fn aligned_bytes(self) -> &'static [u8; 32] {
        &TAGS.0[self as usize]
    }
}

#[repr(align(8))]
struct AlignedTags([[u8; 32]; ProtocolTag::ALL.len()]);

#[expect(
    clippy::indexing_slicing,
    reason = "constant evaluation checks the tag table"
)]
static TAGS: AlignedTags = {
    let mut tags = [[0; 32]; ProtocolTag::ALL.len()];
    let mut i = 0;
    while i < tags.len() {
        let tag = ProtocolTag::ALL[i];
        assert!(tag as usize == i);
        tags[i] = tag.bytes();
        i += 1;
    }
    AlignedTags(tags)
};

#[expect(
    clippy::indexing_slicing,
    reason = "constant evaluation checks the literal tag table"
)]
const _: () = {
    let count = ProtocolTag::ALL.len();
    let mut i = 0;
    while i < count {
        let a = ProtocolTag::ALL[i].bytes();
        let mut j = i + 1;
        while j < count {
            let b = ProtocolTag::ALL[j].bytes();
            let mut k = 0;
            let mut same = true;
            while k < 32 {
                same = same && a[k] == b[k];
                k += 1;
            }
            assert!(!same, "duplicate binary transcript tag");
            j += 1;
        }
        i += 1;
    }
};

mod sealed {
    use jolt_transcript::Encoding;

    pub trait Payload: Encoding {
        fn write_into(&self, buffer: &mut Vec<u8>) {
            buffer.extend_from_slice(self.encode().as_ref());
        }
    }
    pub trait Native {}
}
/// Closed set of validated, word-aligned binary payload encodings.
pub trait Payload: PayloadSeal {}

/// A range-checked little-endian integer word.
pub struct Word(u64);
impl Word {
    pub fn new(value: u64, maximum: u64) -> Result<Self, PayloadError> {
        if value > maximum {
            return Err(PayloadError::WordRange);
        }
        Ok(Self(value))
    }
}
impl Encoding for Word {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0.to_le_bytes()
    }
}
impl PayloadSeal for Word {}
impl Payload for Word {}
impl Encoding for ProtocolTag {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.aligned_bytes()
    }
}
impl PayloadSeal for ProtocolTag {}
impl Payload for ProtocolTag {}

/// A fixed digest, absorbed raw without a byte-string length word.
pub struct Digest256(pub [u8; 32]);
impl Encoding for Digest256 {
    fn encode(&self) -> impl AsRef<[u8]> {
        &self.0
    }
}
impl PayloadSeal for Digest256 {}
impl Payload for Digest256 {}

/// A field array whose exact length was fixed by the admitted schedule.
pub struct Fields128<'a>(&'a [F128]);
impl<'a> Fields128<'a> {
    pub fn new(values: &'a [F128], expected: usize) -> Result<Self, PayloadError> {
        if values.len() != expected || expected.checked_mul(16).is_none() {
            return Err(PayloadError::Length);
        }
        Ok(Self(values))
    }
}
impl Encoding for Fields128<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice::<u128, u8>(F128::as_raw_slice(self.0))
        }
        #[cfg(not(target_endian = "little"))]
        {
            self.0
                .iter()
                .flat_map(|value| value.to_raw().to_le_bytes())
                .collect::<Vec<_>>()
        }
    }
}
impl PayloadSeal for Fields128<'_> {}
impl Payload for Fields128<'_> {}

/// Integers below `2^128` as 16-byte LE words, with a schedule-bound length.
/// The schedule determines whether a position holds integers or field elements.
pub struct Integers128<'a>(&'a [u128]);
impl<'a> Integers128<'a> {
    pub fn new(values: &'a [u128], expected: usize) -> Result<Self, PayloadError> {
        if values.len() != expected || expected.checked_mul(16).is_none() {
            return Err(PayloadError::Length);
        }
        Ok(Self(values))
    }
}
impl Encoding for Integers128<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        #[cfg(target_endian = "little")]
        {
            bytemuck::cast_slice::<u128, u8>(self.0)
        }
        #[cfg(not(target_endian = "little"))]
        {
            self.0
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<_>>()
        }
    }
}
impl PayloadSeal for Integers128<'_> {}
impl Payload for Integers128<'_> {}

/// A bounded byte body, prefixed by its LE length and padded once to a word.
pub struct PaddedBytes<'a>(&'a [u8]);
impl<'a> PaddedBytes<'a> {
    pub fn new(body: &'a [u8], maximum: u64) -> Result<Self, PayloadError> {
        let len = u64::try_from(body.len()).map_err(|_| PayloadError::Length)?;
        if len > maximum
            || body
                .len()
                .checked_add(8 + word_padding(body.len()))
                .is_none()
        {
            return Err(PayloadError::Length);
        }
        Ok(Self(body))
    }
}
impl Encoding for PaddedBytes<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        let mut bytes = Vec::new();
        self.write_into(&mut bytes);
        bytes
    }
}
impl PayloadSeal for PaddedBytes<'_> {
    fn write_into(&self, buffer: &mut Vec<u8>) {
        let padding = word_padding(self.0.len());
        buffer.reserve(8 + self.0.len() + padding);
        buffer.extend_from_slice(&(self.0.len() as u64).to_le_bytes());
        buffer.extend_from_slice(self.0);
        buffer.resize(buffer.len() + padding, 0);
    }
}
impl Payload for PaddedBytes<'_> {}

/// Absorbs exactly one checked payload; an empty fixed array has no effect.
pub fn absorb<T: Transcript>(transcript: &mut T, payload: &impl Payload) {
    transcript.append(payload);
}

/// An instance assembled only from closed payloads.
#[derive(Default)]
pub struct PayloadBuffer(Vec<u8>);
impl PayloadBuffer {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn push(&mut self, payload: &impl Payload) {
        payload.write_into(&mut self.0);
    }

    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}
impl Encoding for PayloadBuffer {
    fn encode(&self) -> impl AsRef<[u8]> {
        &self.0
    }
}

const PROOF_DOMAIN: &[u8] = b"binary-jolt/transcript/v1";
const STATIC_DOMAIN: &[u8] = b"binary-jolt/static-key/v1";
const CERTIFICATE_DOMAIN: &[u8] = b"binary-jolt/snapshot-cert/v1";
const SNAPSHOT_DOMAIN: &[u8] = b"binary-jolt/snapshot/v1";
const ADVICE_DOMAIN: &[u8] = b"binary-jolt/advice-commit/v1";

/// Identity of an admitted configuration/mode/parameter set and digest hash.
/// Admission remains with the configuration and schedule owners.
#[derive(Clone, Copy)]
pub struct Identity {
    configuration: Configuration,
    mode: ProgramMode,
    parameter_set: u8,
    suite: HashSuite,
}
impl Identity {
    /// An identity under SHA3-256; [`Self::with_hash_suite`] selects another suite.
    pub fn new(configuration: Configuration, mode: ProgramMode, parameter_set: u8) -> Self {
        Self {
            configuration,
            mode,
            parameter_set,
            suite: HashSuite::Sha3_256,
        }
    }

    /// This identity under `suite`.
    pub fn with_hash_suite(self, suite: HashSuite) -> Self {
        Self { suite, ..self }
    }

    /// The identity of every proof under `preprocessing`: its program's
    /// configuration and mode, `parameter_set`, and the preprocessing's hash
    /// suite. Continuation provers and verifiers derive certificate sessions
    /// from this, so both sides use the suite the trusted preprocessing selects.
    pub fn from_preprocessing<S: BitsCommitmentScheme>(
        preprocessing: &VerifierPreprocessing<S>,
        parameter_set: u8,
    ) -> Self {
        let program = preprocessing.program();
        Self::new(
            program.metadata().profile.configuration(),
            program.mode(),
            parameter_set,
        )
        .with_hash_suite(preprocessing.hash_suite())
    }
    pub fn session_id(self, static_key: bool) -> [u8; 32] {
        self.id_for_domain(if static_key {
            STATIC_DOMAIN
        } else {
            PROOF_DOMAIN
        })
    }
    /// The certificate session of one execution: its literal domain with this
    /// identity's words.
    pub fn snapshot_certificate_session_id(self) -> [u8; 32] {
        self.id_for_domain(CERTIFICATE_DOMAIN)
    }
    /// The canonical snapshot commit session (`docs/book/src/06-continuations.md`,
    /// "Snapshots"): the literal domain with the fixed words of `(RV64I, committed, set 1)`
    /// under SHA3-256, so it depends on no proof's identity or suite.
    pub fn snapshot_commit_session_id() -> [u8; 32] {
        Self::snapshot_commit_identity().id_for_domain(SNAPSHOT_DOMAIN)
    }
    fn snapshot_commit_identity() -> Self {
        Self::new(Configuration::RV64I, ProgramMode::Committed, 1)
    }
    fn id_for_domain(self, domain: &[u8]) -> [u8; 32] {
        let mut shake = Shake128::default();
        self.write_preimage(domain, |bytes| shake.update(bytes));
        let mut result = [0; 32];
        shake.finalize_xof().read(&mut result);
        result
    }

    fn write_preimage(self, domain: &[u8], mut write: impl FnMut(&[u8])) {
        write(domain);
        write(&FORMAT_EPOCH.to_le_bytes());
        for word in [
            self.suite.session_word(),
            self.configuration.profile_word(),
            self.mode as u64,
            u64::from(self.parameter_set),
        ] {
            write(&word.to_le_bytes());
        }
    }

    #[cfg(test)]
    pub(super) fn session_vectors(self) -> [(Vec<u8>, [u8; 32]); 4] {
        let instance = PayloadBuffer::new;
        [
            (PROOF_DOMAIN, Session::new(self, false, instance())),
            (STATIC_DOMAIN, Session::new(self, true, instance())),
            (ADVICE_DOMAIN, Session::advice_commit(self, instance())),
            (
                CERTIFICATE_DOMAIN,
                Session::snapshot_certificate(self, instance()),
            ),
        ]
        .map(|(domain, session)| self.session_vector(domain, session))
    }

    #[cfg(test)]
    pub(super) fn snapshot_vector() -> (Vec<u8>, [u8; 32]) {
        let session = Session::snapshot_commit(PayloadBuffer::new());
        Self::snapshot_commit_identity().session_vector(SNAPSHOT_DOMAIN, session)
    }

    #[cfg(test)]
    pub(super) fn advice_commit_session_id(self) -> [u8; 32] {
        self.id_for_domain(ADVICE_DOMAIN)
    }

    #[cfg(test)]
    fn session_vector(self, domain: &[u8], session: Session) -> (Vec<u8>, [u8; 32]) {
        let mut bytes = Vec::new();
        self.write_preimage(domain, |part| bytes.extend_from_slice(part));
        (bytes, *session.id.as_bytes())
    }

    #[cfg(test)]
    pub(super) const DOMAINS: [&'static [u8]; 5] = [
        PROOF_DOMAIN,
        STATIC_DOMAIN,
        ADVICE_DOMAIN,
        CERTIFICATE_DOMAIN,
        SNAPSHOT_DOMAIN,
    ];
}

/// Checked binary instance. Only the binary preamble/static initializer constructs it.
pub struct Session {
    id: SessionId,
    instance: PayloadBuffer,
    #[cfg(any(test, feature = "test-utils"))]
    public_program: bool,
}
impl Session {
    /// The certificate session of one execution under `identity`.
    pub fn snapshot_certificate(identity: Identity, instance: PayloadBuffer) -> Self {
        Self {
            id: SessionId::from_bytes(identity.snapshot_certificate_session_id()),
            instance,
            #[cfg(any(test, feature = "test-utils"))]
            public_program: identity.mode == ProgramMode::Public,
        }
    }

    /// The canonical snapshot commit session, which no proof identity enters.
    pub fn snapshot_commit(instance: PayloadBuffer) -> Self {
        Self {
            id: SessionId::from_bytes(Identity::snapshot_commit_session_id()),
            instance,
            #[cfg(any(test, feature = "test-utils"))]
            public_program: false,
        }
    }

    pub(crate) fn advice_commit(identity: Identity, instance: PayloadBuffer) -> Self {
        Self {
            id: SessionId::from_bytes(identity.id_for_domain(ADVICE_DOMAIN)),
            instance,
            #[cfg(any(test, feature = "test-utils"))]
            public_program: false,
        }
    }

    #[cfg(test)]
    pub(super) fn verifier_with_narg<'a>(
        &self,
        narg: &'a [u8],
    ) -> BinaryJoltVerifierTranscript<'a> {
        VerifierState::new(&self.id, &self.instance, narg)
    }

    pub(super) fn new(identity: Identity, static_key: bool, instance: PayloadBuffer) -> Self {
        Self {
            id: SessionId::from_bytes(identity.session_id(static_key)),
            instance,
            #[cfg(any(test, feature = "test-utils"))]
            public_program: identity.mode == ProgramMode::Public,
        }
    }
}
/// Native prover state using the lane-held Keccak overwrite duplex.
pub type BinaryJoltTranscript = ProverState<LaneKeccak>;
/// Native verifier state; binary structured proofs carry no NARG messages.
pub type BinaryJoltVerifierTranscript<'a> = VerifierState<'a, LaneKeccak>;

/// Native states constructible from an already checked binary session, without
/// upstream's caller-tag/BytesMsg instance wrapper. This trait stays closed.
pub trait SessionTranscript: FieldTranscript<F128> + LaneTranscript + Native {
    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    fn recorded_grinds(&self) -> &[RecordedGrind] {
        &[]
    }
    fn from_session(session: &Session) -> Self;
    #[cfg(feature = "test-utils")]
    fn trial_keccak_middle(_adapter: &mut Adapter<'_, Self>, _claim: &VerificationClaim<'_>)
    where
        Self: Sized,
    {
    }
    /// Mark the transition to Fq in test recordings, without changing the duplex.
    fn record_prime(&self, _q: u128) {}
    /// Runs the Fq prelude on this session's native state. Recorded sessions
    /// retain its state changes, but the F128 log and absorb-override hooks
    /// omit these operations.
    fn integer_query<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        proof: &PiopProof,
    ) -> Result<LogicalBitQuery<'q>, PiopError>;
    fn integer_query_stream<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        stream: &mut Stream<'_>,
    ) -> Result<LogicalBitQuery<'q>, BinaryJoltVerifierError>;
}
#[cfg(any(test, feature = "prover"))]
impl Native for BinaryJoltTranscript {}
#[cfg(any(test, feature = "prover"))]
impl SessionTranscript for BinaryJoltTranscript {
    fn from_session(session: &Session) -> Self {
        Self::new(&session.id, &session.instance)
    }
    fn integer_query<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        proof: &PiopProof,
    ) -> Result<LogicalBitQuery<'q>, PiopError> {
        piop::verify(fq, layout, proof, self)
    }
    fn integer_query_stream<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        stream: &mut Stream<'_>,
    ) -> Result<LogicalBitQuery<'q>, BinaryJoltVerifierError> {
        piop::verify_stream(fq, layout, stream, self)
    }
}
impl Native for BinaryJoltVerifierTranscript<'static> {}
impl SessionTranscript for BinaryJoltVerifierTranscript<'static> {
    fn from_session(session: &Session) -> Self {
        Self::new(&session.id, &session.instance, &[])
    }
    fn integer_query<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        proof: &PiopProof,
    ) -> Result<LogicalBitQuery<'q>, PiopError> {
        piop::verify(fq, layout, proof, self)
    }
    fn integer_query_stream<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        stream: &mut Stream<'_>,
    ) -> Result<LogicalBitQuery<'q>, BinaryJoltVerifierError> {
        piop::verify_stream(fq, layout, stream, self)
    }
}

/// Closed native prover states that admit a private, read-only PoW snapshot.
#[cfg(feature = "prover")]
pub trait PreparedTranscript: SessionTranscript + PublicTrialTranscript {
    fn prepare_pow(&self) -> Result<PreparedPow, VerificationError>;
    /// Uses the same native state for the Fq prover prelude.
    fn integer_prover_transcript(&mut self) -> &mut BinaryJoltTranscript;

    type IntegerProver<'q>: FieldTranscript<Residue<'q>> + ProverTranscript + Send;

    /// Runs the Fq prover on the current state and retains its transcript effects.
    fn with_integer_prover<'q, R>(
        &mut self,
        prove: impl FnOnce(&mut Self::IntegerProver<'q>) -> R,
    ) -> R;
    /// Public word-aligned state for an accelerator that starts by absorbing
    /// messages and later replays all effects through this transcript.
    /// Instrumented transcripts may decline to preserve their message hooks.
    fn device_duplex(&self) -> Result<Option<PreparedPow>, VerificationError> {
        Ok(None)
    }
}
#[cfg(feature = "prover")]
impl PreparedTranscript for BinaryJoltTranscript {
    fn integer_prover_transcript(&mut self) -> &mut BinaryJoltTranscript {
        self
    }

    type IntegerProver<'q> = BinaryJoltTranscript;

    fn with_integer_prover<'q, R>(
        &mut self,
        prove: impl FnOnce(&mut Self::IntegerProver<'q>) -> R,
    ) -> R {
        prove(self)
    }
    fn prepare_pow(&self) -> Result<PreparedPow, VerificationError> {
        prepare_public_grind(self)
    }
    fn device_duplex(&self) -> Result<Option<PreparedPow>, VerificationError> {
        self.prepare_pow().map(Some)
    }
}
#[cfg(all(feature = "prover", feature = "test-utils"))]
impl PreparedTranscript for RecordedTranscript {
    fn integer_prover_transcript(&mut self) -> &mut BinaryJoltTranscript {
        BorrowMut::borrow_mut(self)
    }

    type IntegerProver<'q> = ScriptedTranscript<BinaryJoltTranscript, Residue<'q>, KeepChallenges>;

    fn with_integer_prover<'q, R>(
        &mut self,
        prove: impl FnOnce(&mut Self::IntegerProver<'q>) -> R,
    ) -> R {
        let placeholder = self.inner_at(0);
        let native = std::mem::replace(self.integer_prover_transcript(), placeholder);
        let mut tape = ScriptedTranscript::scripted_by(native, KeepChallenges);
        let result = prove(&mut tape);
        let grinds = tape
            .grinds()
            .iter()
            .map(|grind| grind.bits)
            .filter(|&bits| bits != 0)
            .collect();
        assert!(self.script().integer_grinds.set(grinds).is_ok());
        *self.integer_prover_transcript() = tape.into_inner();
        result
    }
    fn prepare_pow(&self) -> Result<PreparedPow, VerificationError> {
        prepare_public_grind(self.inner())
    }
}

/// Native lane transcript with an upstream-owned priced effect log for tests.
#[cfg(any(test, feature = "test-utils"))]
pub type RecordedTranscript = ScriptedTranscript<BinaryJoltTranscript, F128, RecordedChallenges>;
#[cfg(any(test, feature = "test-utils"))]
impl Native for RecordedTranscript {}
#[cfg(any(test, feature = "test-utils"))]
impl SessionTranscript for RecordedTranscript {
    fn record_prime(&self, q: u128) {
        assert!(self
            .script()
            .integer_query
            .set((self.events().len(), q))
            .is_ok());
    }
    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    fn recorded_grinds(&self) -> &[RecordedGrind] {
        self.grinds()
    }
    #[cfg(feature = "test-utils")]
    fn trial_keccak_middle(adapter: &mut Adapter<'_, Self>, claim: &VerificationClaim<'_>) {
        KECCAK_MIDDLE_TRIAL.with(|slot| {
            if let Some(observe) = slot.get() {
                observe(adapter.trial_middle_opening(claim));
            }
        });
    }

    fn from_session(session: &Session) -> Self {
        INIT_OBSERVER.with(|value| {
            if let Some(observer) = value.get() {
                observer();
            }
        });
        let instance = &session.instance;
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        let change = mutation::current();
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        let instance = match &change {
            Some(Change::Instance(buffer)) => buffer.as_ref(),
            Some(Change::Message { .. }) | None => instance,
        };
        record!(session(session.id.as_bytes(), &instance.0));
        Self::from_native_session(
            &session.id,
            instance,
            RecordedChallenges {
                public_program: session.public_program,
                integer_query: Arc::default(),
                #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
                change: change.clone(),
                absorb_override: ABSORB_OVERRIDE.with(|value| value.get()),
                #[cfg(all(feature = "prover", feature = "test-utils"))]
                integer_grinds: Arc::default(),
                #[cfg(any(test, all(feature = "test-utils", not(target_os = "zkvm"))))]
                session_id: *session.id.as_bytes(),
                #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
                instance: instance.0.clone(),
            },
        )
    }
    fn integer_query<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        proof: &PiopProof,
    ) -> Result<LogicalBitQuery<'q>, PiopError> {
        self.record_prime(fq.modulus().value());
        let native: &mut BinaryJoltTranscript = BorrowMut::borrow_mut(self);
        piop::verify(fq, layout, proof, native)
    }
    fn integer_query_stream<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        stream: &mut Stream<'_>,
    ) -> Result<LogicalBitQuery<'q>, BinaryJoltVerifierError> {
        self.record_prime(fq.modulus().value());
        let native: &mut BinaryJoltTranscript = BorrowMut::borrow_mut(self);
        piop::verify_stream(fq, layout, stream, native)
    }
}

/// Native test fixture session, distinct from any admitted proof initializer.
#[cfg(any(test, feature = "test-utils"))]
pub fn recorded_fixture(label: &[u8]) -> RecordedTranscript {
    RecordedTranscript::from_native_session(
        &jolt_transcript::session_id(),
        &protocol_tag(label),
        RecordedChallenges {
            public_program: false,
            integer_query: Arc::default(),
            #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
            change: mutation::current(),
            absorb_override: ABSORB_OVERRIDE.with(|value| value.get()),
            #[cfg(all(feature = "prover", feature = "test-utils"))]
            integer_grinds: Arc::default(),
            #[cfg(any(test, all(feature = "test-utils", not(target_os = "zkvm"))))]
            session_id: *jolt_transcript::session_id().as_bytes(),
            #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
            instance: Vec::new(),
        },
    )
}

/// Priced native test script; it retains every sampled challenge unchanged.
#[cfg(any(test, feature = "test-utils"))]
#[derive(Clone)]
pub struct RecordedChallenges {
    pub public_program: bool,
    /// Native event count and modulus at entry to the unrecorded Fq query.
    pub integer_query: Arc<OnceLock<(usize, u128)>>,
    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    change: Option<Change>,
    absorb_override: Option<fn(&mut Vec<u8>)>,
    #[cfg(all(feature = "prover", feature = "test-utils"))]
    pub(crate) integer_grinds: Arc<OnceLock<Vec<u32>>>,
    #[cfg(any(test, all(feature = "test-utils", not(target_os = "zkvm"))))]
    pub(crate) session_id: [u8; 32],
    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    pub(crate) instance: Vec<u8>,
}
#[cfg(any(test, feature = "test-utils"))]
impl Script<F128> for RecordedChallenges {
    const UNPRICED: bool = false;
    fn draw(&mut self, _challenges: &mut [F128]) {
        record!(draw(_challenges));
    }
    #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
    fn check_bytes(&mut self, bytes: &mut [u8]) {
        record!(squeeze(bytes));
    }
    fn absorb_bytes(&mut self, bytes: &mut Vec<u8>) {
        if let Some(override_message) = self.absorb_override {
            override_message(bytes);
        }
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        mutation::apply(&mut self.change, bytes);
        record!(absorb(bytes));
    }
}

#[cfg(any(test, feature = "test-utils"))]
type AbsorbOverride = fn(&mut Vec<u8>);

#[cfg(any(test, feature = "test-utils"))]
std::thread_local! {
    static ABSORB_OVERRIDE: Cell<Option<AbsorbOverride>> = const { Cell::new(None) };
    static INIT_OBSERVER: Cell<Option<fn()>> = const { Cell::new(None) };
}

#[cfg(feature = "test-utils")]
type MiddleTrialObserver = fn(Result<(), KeccakError>);

#[cfg(feature = "test-utils")]
std::thread_local! {
    static KECCAK_MIDDLE_TRIAL: Cell<Option<MiddleTrialObserver>> = const { Cell::new(None) };
}

/// Observes a changed saved scalar on a copy of the mixed proof's middle-opening state.
#[cfg(feature = "test-utils")]
pub fn with_keccak_middle_trial<R>(observe: MiddleTrialObserver, run: impl FnOnce() -> R) -> R {
    with_callback(&KECCAK_MIDDLE_TRIAL, observe, run)
}

/// Runs a test with a public-message substitution captured by newly initialized
/// recording states. The scoped registration is restored even if the test panics.
#[cfg(feature = "test-utils")]
pub fn with_recorded_absorb_override<R>(callback: fn(&mut Vec<u8>), run: impl FnOnce() -> R) -> R {
    with_callback(&ABSORB_OVERRIDE, callback, run)
}

/// Observes initialization of newly checked recording states during one test.
/// Production native states never invoke this observer.
#[cfg(feature = "test-utils")]
pub fn with_recorded_init_observer<R>(observer: fn(), run: impl FnOnce() -> R) -> R {
    with_callback(&INIT_OBSERVER, observer, run)
}

#[cfg(feature = "test-utils")]
fn with_callback<C: Copy + 'static, R>(
    slot: &'static LocalKey<Cell<Option<C>>>,
    callback: C,
    run: impl FnOnce() -> R,
) -> R {
    struct Restore<C: Copy + 'static> {
        slot: &'static LocalKey<Cell<Option<C>>>,
        previous: Option<C>,
    }
    impl<C: Copy + 'static> Drop for Restore<C> {
        fn drop(&mut self) {
            self.slot.with(|value| value.set(self.previous));
        }
    }
    let restore = Restore {
        slot,
        previous: slot.with(|value| value.replace(Some(callback))),
    };
    let result = run();
    drop(restore);
    result
}

#[cfg(any(test, feature = "test-utils"))]
impl Native for RegrindingTranscript {}
#[cfg(any(test, feature = "test-utils"))]
impl SessionTranscript for RegrindingTranscript {
    fn from_session(session: &Session) -> Self {
        Self::new(ProverState::new(&session.id, &session.instance))
    }
    fn integer_query<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        proof: &PiopProof,
    ) -> Result<LogicalBitQuery<'q>, PiopError> {
        piop::verify(fq, layout, proof, self)
    }
    fn integer_query_stream<'q>(
        &mut self,
        fq: &ProofPrime<'q>,
        layout: &IntegerLayout,
        stream: &mut Stream<'_>,
    ) -> Result<LogicalBitQuery<'q>, BinaryJoltVerifierError> {
        piop::verify_stream(fq, layout, stream, self)
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use std::collections::BTreeSet;

    // keep: (e) native proofs, static keys, snapshots and the fixture use distinct domains
    #[test]
    fn session_domains_remain_distinct() {
        let mut identifiers = BTreeSet::new();
        for suite in HashSuite::ALL {
            for configuration in Configuration::ALL {
                for mode in [ProgramMode::Public, ProgramMode::Committed] {
                    for parameter in 1..=6 {
                        let identity =
                            Identity::new(configuration, mode, parameter).with_hash_suite(suite);
                        for identifier in [
                            identity.session_id(false),
                            identity.session_id(true),
                            identity.snapshot_certificate_session_id(),
                        ] {
                            assert!(identifiers.insert(identifier), "session identity collision");
                        }
                    }
                }
            }
        }
        assert!(
            identifiers.insert(Identity::snapshot_commit_session_id()),
            "session identity collision"
        );
        assert!(
            identifiers.insert(*jolt_transcript::session_id().as_bytes()),
            "fixture identity collides with an admitted session"
        );
    }
}
