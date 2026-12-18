//! Canonical committed-program keys and their independent static transcript.
//! The program digest identifies absolute contents; the key digest also binds
//! layout metadata, the family list and the scheme's static key. Neither digest
//! authenticates a cache supplied by an untrusted party.

pub(crate) mod staged;
pub use staged::{registered_key_prefix, static_transcript_descriptor};

use crate::admission::descriptor::{DescriptorDigest, RegistrationDescriptor, ENVELOPE_VERSION};
pub use crate::error::KeyError;
use crate::format::{KeyKind, FORMAT_EPOCH};
use crate::hash_suite::{HashSuite, SuiteHasher};
use crate::program::ProgramMode;
use crate::{
    commitment::{BitsCommitmentScheme, ByteSink, StaticGeometry, StaticWire},
    continuation::Continuation,
    transcript::BinaryJoltVerifierTranscript,
};
use binary_jolt_arith::{
    bytecode::ApertureError,
    family::capacity::{RecordEntries, RecordEntry},
    Bytecode, Configuration, FamilyKind, FamilySpec, Grid,
};

/// The serialized configuration: one value per configuration, written as the
/// profile word `1 + mask(A)`. `rv64i` is profile 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StaticProfile(Configuration);

impl StaticProfile {
    /// Dense RV64I with the committed-program codec.
    pub const RV64I: Self = Self(Configuration::RV64I);

    pub const fn new(configuration: Configuration) -> Self {
        Self(configuration)
    }
    /// ISA dimensions selected by this serialized profile.
    pub const fn configuration(self) -> Configuration {
        self.0
    }
    /// The profile word `1 + mask(A)`.
    pub const fn word(self) -> u64 {
        self.0.profile_word()
    }
}

/// The largest family size exponent a key admits.
pub const MAX_FAMILY_EXPONENT: u8 = 32;

/// A key bounds the local domain log of each record type in the family.
/// The two Keccak partitions share this limit, independent of the GKR batch floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyEntry {
    pub kind: u16,
    pub n_max: u8,
}

#[cfg(test)]
mod trace_bound_tests {
    use super::*;

    // keep: (e) the Keccak trace bound includes the minimum record domain
    #[test]
    fn keccak_trace_bound_in_header_bytes() {
        let entry = FamilyEntry {
            kind: FamilyKind::Keccak.code(),
            n_max: MAX_FAMILY_EXPONENT,
        };
        for log_t in 1..=31 {
            let bound = log_t.max(9) + 1;
            assert!(entry.within_trace_exponent(bound, log_t));
            assert!(!entry.within_trace_exponent(bound + 1, log_t));
        }
    }
}

impl FamilyEntry {
    pub fn admits_record(self, entry: RecordEntry) -> bool {
        self.kind == entry.ty().family().code()
            && (entry.capacity() - 1).bit_width() <= u32::from(self.n_max)
    }

    pub(crate) fn admit_records(keys: &[Self], records: &RecordEntries) -> bool {
        records
            .iter()
            .all(|&entry| keys.iter().any(|key| key.admits_record(entry)))
            && keys.iter().all(|key| {
                let Some(kind) = FamilyKind::from_code(key.kind) else {
                    return false;
                };
                if !matches!(
                    kind,
                    FamilyKind::GfMultiply
                        | FamilyKind::CarrylessMultiply
                        | FamilyKind::StraddleLoad
                        | FamilyKind::StraddleStore
                ) {
                    return true;
                }
                records.family_capacity(kind).saturating_sub(1).bit_width() <= u32::from(key.n_max)
            })
    }

    /// Key entries in proof exponent order. Keccak declares two slots using one key entry.
    pub fn exponent_entries(entries: &[Self]) -> impl Iterator<Item = Self> + Clone + '_ {
        Self::exponent_slots(entries).map(|(entry, _)| entry)
    }

    /// Each wire slot in order, with its ordinal within the family kind.
    pub fn exponent_slots(entries: &[Self]) -> impl Iterator<Item = (Self, usize)> + Clone + '_ {
        entries.iter().copied().flat_map(|entry| {
            (0..FamilyKind::exponent_slots(entry.kind)).map(move |slot| (entry, slot))
        })
    }

    /// The short and sponge wire bytes, in order.
    pub fn keccak_exponents(entries: &[Self], exponents: &[u8]) -> Option<[u8; 2]> {
        let short = Self::exponent_slots(entries)
            .position(|(entry, _)| entry.kind == FamilyKind::Keccak.code())?;
        exponents.get(short..short + 2)?.try_into().ok()
    }

    /// The family list of a configuration, each family at the largest size exponent.
    pub fn of(configuration: Configuration) -> Vec<Self> {
        configuration
            .families()
            .map(|kind| Self {
                kind,
                n_max: MAX_FAMILY_EXPONENT,
            })
            .collect()
    }
    /// The least size exponent `n_min` of the entry's kind.
    pub const fn n_min(self) -> u8 {
        match self.spec() {
            Some(spec) => spec.records.n_min(),
            None => 0,
        }
    }

    pub(crate) const fn spec(self) -> Option<&'static FamilySpec> {
        FamilySpec::from_code(self.kind)
    }

    /// Whether a per-proof size byte is valid for this entry:
    /// `0` (empty) or `1 + n` with `n_min ≤ n ≤ n_max` for exponent declarations.
    pub fn admits(self, exponent: u8) -> bool {
        let Some(n) = exponent.checked_sub(1) else {
            return true;
        };
        n <= self.n_max
            && self
                .spec()
                .is_none_or(|spec| spec.records.admits_exponent() && n >= spec.records.n_min())
    }

    #[expect(non_snake_case, reason = "trace exponent follows protocol notation")]
    pub(crate) fn within_trace_exponent(self, exponent: u8, log_T: u8) -> bool {
        let log_rows = exponent.saturating_sub(1);
        if log_rows <= log_T {
            return true;
        }
        self.spec().is_none_or(|spec| {
            if spec.kind == FamilyKind::Keccak {
                log_rows <= spec.records.n_min()
            } else {
                !spec.straddle
            }
        })
    }

    /// Checks that the kinds equal the configured catalogue rows in order and
    /// that every exponent is within the key bound.
    fn check(
        entries: impl Iterator<Item = Self> + Clone,
        configuration: Configuration,
    ) -> Result<(), KeyError> {
        let bounded = entries
            .clone()
            .all(|entry| entry.n_max <= MAX_FAMILY_EXPONENT);
        let exact = entries.map(|entry| entry.kind).eq(configuration.families());
        if bounded && exact {
            Ok(())
        } else {
            Err(KeyError::Families)
        }
    }
}

/// Eight validated metadata words in serialization order, then the families outside `rv64i`.
/// The first word identifies the exact profile within the program digest domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramMetadata {
    pub profile: StaticProfile,
    pub pc_base: u64,
    pub entry_pc: u64,
    pub geometry: StaticGeometry,
    pub extent: u64,
    pub lowest_address: u64,
    pub image_start: u64,
    pub families: Vec<FamilyEntry>,
    /// Present only for a continuation-enabled key, at the end of the text.
    pub pad_index: Option<u64>,
}
const CONTINUATION_TAG: &[u8; 32] = b"binary-jolt/key-continuation/v1\0";

impl ProgramMetadata {
    /// The PC grid of the key's bytecode table.
    pub fn grid(&self) -> Grid {
        Grid::for_configuration(self.pc_base, self.extent, self.profile.configuration())
            .with_pad_index(self.pad_index)
    }
    pub fn pad_pc(&self) -> Option<u64> {
        self.grid().pad_pc()
    }
    pub(crate) fn write_continuation(&self, out: &mut impl ByteSink) {
        if let Some(index) = self.pad_index {
            out.append(CONTINUATION_TAG);
            out.append(&index.to_le_bytes());
        }
    }
    pub(crate) fn validate(&self) -> Result<(), KeyError> {
        self.validate_words()?;
        FamilyEntry::check(self.families.iter().copied(), self.profile.configuration())
    }
    /// Checks the eight words and the PC range.
    fn validate_words(&self) -> Result<(), KeyError> {
        let configuration = self.profile.configuration();
        #[cfg(not(target_os = "zkvm"))]
        if Configuration::from_mask(configuration.mask()).is_none() {
            return Err(KeyError::Profile);
        }
        if let Some(index) = self.pad_index {
            if !configuration.ap()
                || !Continuation::supports_configuration(configuration)
                || index != self.extent
                || index
                    .checked_add(1)
                    .is_none_or(|end| end > (1_u64 << self.geometry.log_K_bytecode()))
                || self.pad_pc().is_none()
            {
                return Err(KeyError::PadPredecessor);
            }
        }
        if !self.grid().is_text_pc(self.entry_pc) {
            return Err(KeyError::PcAlignment);
        }
        Bytecode::check_aperture(
            self.pc_base,
            self.extent,
            self.geometry.log_K_bytecode(),
            configuration,
        )
        .map_err(|error| match error {
            ApertureError::Dimension { .. } => KeyError::BytecodeDimension,
            ApertureError::PcAlignment { .. } => KeyError::PcAlignment,
            ApertureError::Extent { .. } => KeyError::Extent,
            ApertureError::BaseOverflow { .. } => KeyError::BaseOverflow,
        })
    }
    pub(crate) fn words(&self) -> [u64; 8] {
        [
            self.profile.word(),
            self.pc_base,
            self.geometry.log_K_bytecode() as u64,
            self.extent,
            self.lowest_address,
            self.image_start,
            self.geometry.log_image_words() as u64,
            self.entry_pc,
        ]
    }
    /// The count byte and three bytes per entry; `rv64i` writes nothing.
    pub(crate) fn write_families(&self, out: &mut impl ByteSink) {
        if self.profile == StaticProfile::RV64I {
            return;
        }
        // `validate` bounds the list by the eight known kinds.
        out.append(&[self.families.len() as u8]);
        for entry in &self.families {
            out.append(&entry.kind.to_le_bytes());
            out.append(&[entry.n_max]);
        }
    }
}

struct HashSink<'a>(&'a mut SuiteHasher);
impl ByteSink for HashSink<'_> {
    fn append(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
}

fn write_key<K: StaticWire>(
    program_digest: &[u8; 32],
    metadata: &ProgramMetadata,
    key: &K,
    out: &mut impl ByteSink,
) {
    out.append(program_digest);
    for word in metadata.words() {
        out.append(&word.to_le_bytes());
    }
    metadata.write_families(out);
    key.write(out);
    metadata.write_continuation(out);
}

/// Reads the family list after the metadata words, checking its length and
/// its borrowed entries against the configuration before allocating the list.
fn read_families(
    bytes: &[u8],
    configuration: Configuration,
) -> Result<(Vec<FamilyEntry>, &[u8]), KeyError> {
    if configuration == Configuration::RV64I {
        return Ok((Vec::new(), bytes));
    }
    let (&[count], rest) = bytes
        .split_first_chunk::<1>()
        .ok_or(KeyError::HeaderLength)?;
    let length = 3 * usize::from(count);
    if rest.len() < length {
        return Err(KeyError::HeaderLength);
    }
    let (list, payload) = rest.split_at(length);
    if usize::from(count) > configuration.families().count() {
        return Err(KeyError::Families);
    }
    let entries = list
        .as_chunks::<3>()
        .0
        .iter()
        .copied()
        .map(|[low, high, n_max]| FamilyEntry {
            kind: u16::from_le_bytes([low, high]),
            n_max,
        });
    FamilyEntry::check(entries.clone(), configuration)?;
    Ok((entries.collect(), payload))
}

/// Immutable cached key. Its static transcript binds metadata and program digest
/// before the scheme's root and sample. `VerifierPreprocessing` consumes
/// this key; a host cache indexes it by key digest and checks expected metadata.
pub struct ProgramKey<S: BitsCommitmentScheme> {
    program_digest: [u8; 32],
    metadata: ProgramMetadata,
    static_key: S::StaticKey,
    state: S::StaticState,
    digest: [u8; 32],
    descriptor: DescriptorDigest,
    suite: HashSuite,
}
impl<S: BitsCommitmentScheme> ProgramKey<S> {
    fn new_under(
        setup: &S::VerifierSetup,
        program_digest: [u8; 32],
        metadata: ProgramMetadata,
        static_key: S::StaticKey,
        row: &RegistrationDescriptor,
    ) -> Result<Self, KeyError<S::Error>> {
        metadata.validate().map_err(KeyError::with_scheme)?;
        row.validate_metadata::<S>(&metadata, ProgramMode::Committed)?;
        let suite = row.hash_suite();
        let mut transcript: BinaryJoltVerifierTranscript<'static> =
            staged::static_transcript_admitted(row, &program_digest, &metadata)
                .map_err(KeyError::with_scheme)?;
        let state = S::verify_static_commit(
            setup,
            suite,
            metadata.geometry,
            &static_key,
            &mut transcript,
        )
        .map_err(KeyError::StaticCommit)?;
        #[cfg(feature = "test-utils")]
        jolt_transcript::record_static_transcript(
            binary_jolt_transcript::inspect_verifier_lane_work(&transcript),
        );
        let mut hash = SuiteHasher::new(suite);
        hash.update(b"binary-jolt/static-key-digest/registration-descriptor/v1");
        hash.update(FORMAT_EPOCH.to_le_bytes());
        hash.update([ENVELOPE_VERSION]);
        hash.update(row.digest().0);
        write_key(
            &program_digest,
            &metadata,
            &static_key,
            &mut HashSink(&mut hash),
        );
        let digest = hash.finalize();
        Ok(Self {
            program_digest,
            metadata,
            static_key,
            state,
            digest,
            descriptor: row.digest(),
            suite,
        })
    }
    pub fn program_digest(&self) -> &[u8; 32] {
        &self.program_digest
    }
    pub fn metadata(&self) -> &ProgramMetadata {
        &self.metadata
    }
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }
    /// The digest hash of this key: its registration's suite.
    pub fn hash_suite(&self) -> HashSuite {
        self.suite
    }
    /// The static commitment carried by this key.
    pub fn static_key(&self) -> &S::StaticKey {
        &self.static_key
    }
    /// Recomputed static state, borrowed by the static opening verifier.
    pub fn static_state(&self) -> &S::StaticState {
        &self.state
    }
    /// Frames the canonical key payload with its epoch, protocol kind and registration.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        KeyKind::Registered.write(&mut bytes);
        bytes.extend_from_slice(&self.descriptor.0);
        write_key(
            &self.program_digest,
            &self.metadata,
            &self.static_key,
            &mut bytes,
        );
        bytes
    }
    fn read_under(
        setup: &S::VerifierSetup,
        configuration: Configuration,
        bytes: &[u8],
        row: &RegistrationDescriptor,
    ) -> Result<Self, KeyError<S::Error>> {
        let (program_digest, rest) = bytes
            .split_first_chunk::<32>()
            .ok_or(KeyError::HeaderLength)?;
        let (word_bytes, rest) = rest
            .split_first_chunk::<64>()
            .ok_or(KeyError::HeaderLength)?;
        let mut words = [[0u8; 8]; 8];
        for (word, bytes) in words.iter_mut().zip(word_bytes.as_chunks::<8>().0) {
            word.copy_from_slice(bytes);
        }
        let [profile, pc_base, b, extent, lowest_address, image_start, m, entry_pc] =
            words.map(u64::from_le_bytes);
        if profile != configuration.profile_word() {
            return Err(KeyError::Profile);
        }
        let geometry = StaticGeometry::configured(
            configuration,
            usize::try_from(b).map_err(|_| KeyError::BytecodeDimension)?,
            usize::try_from(m).map_err(|_| KeyError::ImageDimension)?,
        )
        .map_err(KeyError::with_scheme)?;
        let mut metadata = ProgramMetadata {
            pad_index: None,
            profile: StaticProfile::new(configuration),
            pc_base,
            entry_pc,
            geometry,
            extent,
            lowest_address,
            image_start,
            families: Vec::new(),
        };
        metadata.validate_words().map_err(KeyError::with_scheme)?;
        let (families, payload) =
            read_families(rest, configuration).map_err(KeyError::with_scheme)?;
        metadata.families = families;
        let payload = if let Some((prefix, extension)) =
            payload.len().checked_sub(40).map(|n| payload.split_at(n))
        {
            if extension.starts_with(CONTINUATION_TAG) {
                let index = extension
                    .get(32..)
                    .and_then(|b| <[u8; 8]>::try_from(b).ok())
                    .ok_or(KeyError::HeaderLength)?;
                metadata.pad_index = Some(u64::from_le_bytes(index));
                prefix
            } else {
                payload
            }
        } else {
            payload
        };
        metadata.validate().map_err(KeyError::with_scheme)?;
        row.validate_metadata::<S>(&metadata, ProgramMode::Committed)?;
        let static_key = S::StaticKey::read(payload, geometry).ok_or(KeyError::StaticKeyLength)?;
        Self::new_under(setup, *program_digest, metadata, static_key, row)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests mutate fixed wire offsets and inspect literal fixtures"
)]
mod tests;

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    reason = "tests construct validated fixture descriptors"
)]
mod staged_tests;
