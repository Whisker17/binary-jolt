//! Host build manifests: what a located ELF was built from and which program and key it gets.
//!
//! A manifest is deterministic build provenance. No verifier, transcript or key reads it,
//! and it authenticates nothing a verifier checks: statements, child keys and memory
//! policy keep their existing admission.

use binary_jolt_prover::{commitment::BitsCommitmentProver, key::ProgramKeyError};
use binary_jolt_verifier::{
    admission::descriptor::DomainError,
    key::{ProgramKey, ProgramMetadata},
    preprocessing::VerifierPreprocessing,
    program::{Program, ProgramShape},
};
use common::jolt_device::MemoryConfig;
use serde::{Deserialize, Serialize};
use serde_json::Error as JsonError;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    convert::Infallible,
    fs,
    io::{Error as IoError, ErrorKind},
    path::{Path, PathBuf},
};
use thiserror::Error;

/// Suffix of the record a producer writes beside the ELF it built. The guest producer
/// `crates/binary-jolt-keccak/rv-census/record-build.py` writes the same suffix.
pub const BUILD_RECORD_SUFFIX: &str = ".build.json";

/// A located ELF lacks a usable build record from its producer.
#[derive(Debug, Error)]
pub enum BuildRecordError {
    #[error("no build record from the ELF's producer at {}", record.display())]
    Missing { record: PathBuf },
    #[error("build record names ELF {recorded}, but the located ELF is {actual}")]
    Stale { recorded: String, actual: String },
    #[error("malformed build record: {0}")]
    Malformed(#[from] JsonError),
    #[error(transparent)]
    Io(#[from] IoError),
}

/// Keygen or admission failed; no manifest exists for the program.
#[derive(Debug, Error)]
pub enum ManifestError<E = Infallible> {
    /// Includes `KeyError::Descriptor(DomainError::NotAdmitted)` for a pending
    /// production registration.
    #[error(transparent)]
    Keygen(#[from] ProgramKeyError<E>),
    #[error("the preprocessing descriptor does not resolve: {0}")]
    Admission(DomainError),
}

/// The record the ELF's actual producer wrote: its build target and every build input,
/// including Cargo and rustc variables, Cargo config files, untracked source files and the
/// legacy proof and request inputs read through `BINARY_JOLT_*` variables.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BuildRecord {
    producer: String,
    elf_sha256: String,
    manifest: String,
    manifest_sha256: String,
    bin: String,
    features: Vec<String>,
    profile: String,
    /// The caller's Cargo arguments. The producer refuses `--config` overrides before
    /// building, so no Cargo configuration value is copied here.
    cargo_args: Vec<String>,
    target_spec_sha256: String,
    lockfile_sha256: String,
    /// Every `CARGO_*`, `RUSTC*`, `RUSTUP_TOOLCHAIN` and `RUSTFLAGS` variable except
    /// network, registry and terminal settings.
    environment: BTreeMap<String, String>,
    /// SHA-256 of each Cargo config file present where Cargo looks for one, and of each
    /// file those configs include.
    cargo_config: BTreeMap<String, String>,
    toolchain: Toolchain,
    source: Source,
    inputs: BTreeMap<String, BuildInput>,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Toolchain {
    rustc: String,
    cargo: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Source {
    revision: String,
    state: SourceState,
}

/// Changes against the revision: the tracked diff and each untracked, non-ignored file.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum SourceState {
    Clean,
    Dirty {
        diff_sha256: String,
        untracked: BTreeMap<String, String>,
    },
}

/// One `BINARY_JOLT_*` variable: SHA-256 of each listed file in list order, or its value.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum BuildInput {
    Files(Vec<String>),
    Value(String),
}

/// An ELF bound to the build record its producer wrote beside it.
pub struct LocatedElf {
    bytes: Vec<u8>,
    sha256: String,
    record: BuildRecord,
}

impl LocatedElf {
    /// Reads `path` and its [`BUILD_RECORD_SUFFIX`] sidecar and requires the record to name
    /// this ELF's SHA-256. Provenance is never inferred from the current checkout or toolchain.
    pub fn read(path: &Path) -> Result<Self, BuildRecordError> {
        let bytes = fs::read(path)?;
        let mut record = path.as_os_str().to_owned();
        record.push(BUILD_RECORD_SUFFIX);
        let record = PathBuf::from(record);
        match fs::read(&record) {
            Ok(contents) => Self::bind(bytes, &contents),
            Err(error) if error.kind() == ErrorKind::NotFound => {
                Err(BuildRecordError::Missing { record })
            }
            Err(error) => Err(error.into()),
        }
    }

    fn bind(bytes: Vec<u8>, record: &[u8]) -> Result<Self, BuildRecordError> {
        let record: BuildRecord = serde_json::from_slice(record)?;
        let sha256 = hex::encode(Sha256::digest(&bytes));
        if record.elf_sha256 != sha256 {
            return Err(BuildRecordError::Stale {
                recorded: record.elf_sha256,
                actual: sha256,
            });
        }
        Ok(Self {
            bytes,
            sha256,
            record,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Build provenance, canonical program view and key of one located ELF.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct ProgramManifest {
    elf_sha256: String,
    build: BuildRecord,
    memory: MemoryPolicy,
    program: ProgramEntry,
    admission: AdmissionEntry,
    key: Option<KeyEntry>,
}

/// `MemoryConfig`, which has no `Serialize`, field for field.
#[derive(Debug, PartialEq, Eq, Serialize)]
#[expect(
    clippy::struct_field_names,
    reason = "the names are MemoryConfig's field names"
)]
struct MemoryPolicy {
    max_input_size: u64,
    max_trusted_advice_size: u64,
    max_untrusted_advice_size: u64,
    max_output_size: u64,
    stack_size: u64,
    heap_size: u64,
    program_size: Option<u64>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
struct ProgramEntry {
    mode: Mode,
    configuration: String,
    program_digest: String,
    metadata: MetadataEntry,
    shape: ShapeEntry,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Mode {
    Public,
    Committed,
}

/// `ProgramMetadata`'s eight words in serialization order, its families and pad index.
#[derive(Debug, PartialEq, Eq, Serialize)]
struct MetadataEntry {
    profile: u64,
    pc_base: u64,
    log_K_bytecode: usize,
    extent: u64,
    lowest_address: u64,
    image_start: u64,
    log_image_words: usize,
    entry_pc: u64,
    families: Vec<FamilyEntry>,
    pad_index: Option<u64>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
struct FamilyEntry {
    kind: u16,
    n_max: u8,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ShapeEntry {
    Public {
        log_K_bytecode: usize,
    },
    Committed {
        log_K_bytecode: usize,
        log_image_words: usize,
    },
}

#[derive(Debug, PartialEq, Eq, Serialize)]
struct AdmissionEntry {
    descriptor: String,
    continuation_scope: String,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
struct KeyEntry {
    digest: String,
    sha256: String,
    bytes: usize,
}

impl ProgramManifest {
    /// Record the program and key already built from the located ELF.
    pub fn generate<S: BitsCommitmentProver>(
        elf: &LocatedElf,
        memory: &MemoryConfig,
        verifier: &VerifierPreprocessing<S>,
    ) -> Result<Self, ManifestError<S::Error>> {
        let row = verifier
            .registration()
            .map_err(ManifestError::Admission)?
            .ok_or(ManifestError::Admission(DomainError::NotAdmitted))?;
        let admission = AdmissionEntry {
            descriptor: hex::encode(row.digest().0),
            continuation_scope: format!("{:?}", row.fields().continuation_scope),
        };
        let program = verifier.program();
        let (mode, program_digest) = match program {
            Program::Public(public) => (Mode::Public, public.program_digest()),
            Program::Committed(key) => (Mode::Committed, key.program_digest()),
        };
        Ok(Self {
            elf_sha256: elf.sha256.clone(),
            build: elf.record.clone(),
            memory: MemoryPolicy {
                max_input_size: memory.max_input_size,
                max_trusted_advice_size: memory.max_trusted_advice_size,
                max_untrusted_advice_size: memory.max_untrusted_advice_size,
                max_output_size: memory.max_output_size,
                stack_size: memory.stack_size,
                heap_size: memory.heap_size,
                program_size: memory.program_size,
            },
            program: ProgramEntry {
                mode,
                configuration: program.metadata().profile.configuration().to_string(),
                program_digest: hex::encode(program_digest),
                metadata: MetadataEntry::of(program.metadata()),
                shape: ShapeEntry::of(program.shape()),
            },
            admission,
            key: program.key().map(|key| KeyEntry::of(key)),
        })
    }

    /// Canonical single-line JSON with a trailing newline; equal manifests encode to equal bytes.
    pub fn to_json(&self) -> Result<Vec<u8>, JsonError> {
        let mut bytes = serde_json::to_vec(self)?;
        bytes.push(b'\n');
        Ok(bytes)
    }
}

impl MetadataEntry {
    fn of(metadata: &ProgramMetadata) -> Self {
        Self {
            profile: metadata.profile.word(),
            pc_base: metadata.pc_base,
            log_K_bytecode: metadata.geometry.log_K_bytecode(),
            extent: metadata.extent,
            lowest_address: metadata.lowest_address,
            image_start: metadata.image_start,
            log_image_words: metadata.geometry.log_image_words(),
            entry_pc: metadata.entry_pc,
            families: metadata
                .families
                .iter()
                .map(|family| FamilyEntry {
                    kind: family.kind,
                    n_max: family.n_max,
                })
                .collect(),
            pad_index: metadata.pad_index,
        }
    }
}

impl ShapeEntry {
    fn of(shape: ProgramShape) -> Self {
        match shape {
            ProgramShape::Public { log_K_bytecode } => Self::Public { log_K_bytecode },
            ProgramShape::Committed(geometry) => Self::Committed {
                log_K_bytecode: geometry.log_K_bytecode(),
                log_image_words: geometry.log_image_words(),
            },
        }
    }
}

impl KeyEntry {
    fn of<S: BitsCommitmentProver>(key: &ProgramKey<S>) -> Self {
        let bytes = key.to_bytes();
        Self {
            digest: hex::encode(key.digest()),
            sha256: hex::encode(Sha256::digest(&bytes)),
            bytes: bytes.len(),
        }
    }
}

#[cfg(test)]
#[path = "manifest/tests.rs"]
mod tests;
