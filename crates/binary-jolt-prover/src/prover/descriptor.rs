//! Explicit fixture identity selection for staged proving.

use super::ProverPreprocessing;
use crate::commitment::BitsCommitmentProver;
use crate::key::{
    check_raw_source, derive_from_bytecode_descriptor, AdviceKeyError, ProgramKeyError,
    ProverStatic, StaticBytecode,
};
use binary_jolt_arith::bytecode::ImageBytecodeError;
use binary_jolt_arith::{Bytecode, BytecodeError, Configuration, WORD_BYTES};
use binary_jolt_isa::{AdmittedAdviceElf, DecodeMode, ImageWords};
use binary_jolt_verifier::{
    admission::descriptor::{admission::Admission, DescriptorDigest, DomainError},
    commitment::StaticGeometry,
    key::{FamilyEntry, KeyError, ProgramKey, ProgramMetadata, StaticProfile},
    preprocessing::VerifierPreprocessing,
    program::{MachineConfig, ProgramError, ProgramMode, PublicProgram},
    whir::{
        error::WhirError,
        params::{ParameterSet, Schedule},
        wire::WhirCommitment,
        WhirBits,
    },
};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
};
use jolt_field::F128;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice};
use std::sync::Arc;

type AdviceProgram = (Arc<Bytecode>, Vec<(u64, u64)>, AdmittedAdviceElf);

/// Decoded advised program awaiting its program digest, host bytecode view,
/// and static WHIR commitment.
pub struct PendingAdviceCommit {
    bytecode: Arc<Bytecode>,
    image: Arc<Vec<(u64, u64)>>,
    entry_pc: u64,
    digest: DescriptorDigest,
}

impl PendingAdviceCommit {
    /// Completes the committed static WHIR key and preprocessing from the
    /// already-decoded bytecode and image words.
    pub fn finish(
        self,
        admission: &Admission,
    ) -> Result<ProverPreprocessing<WhirBits>, ProgramKeyError<WhirError>> {
        let _span = tracing::info_span!("continuation.block.pre.preprocessing").entered();
        let (key, statics) = derive_from_bytecode_descriptor::<WhirBits>(
            &(),
            self.bytecode,
            self.image,
            self.digest,
            admission,
            self.entry_pc,
        )?;
        let verifier = VerifierPreprocessing::committed(key, (), admission);
        let _row = verifier.registration().map_err(KeyError::Descriptor)?;
        Ok(ProverPreprocessing {
            verifier,
            scheme: (),
            statics,
            #[cfg(feature = "test-utils")]
            verifier_generation: 0,
        })
    }
}

fn validate_image_chunk(
    lowest: u64,
    prior: Option<u64>,
    chunk: &[(u64, u64)],
) -> Result<(), ProgramError> {
    let mut previous = prior;
    for &(index, value) in chunk {
        if previous.is_some_and(|prior| index <= prior) {
            return Err(ProgramError::ImageOrder);
        }
        if value == 0 {
            return Err(ProgramError::ImageZero);
        }
        let address = u128::from(lowest) + u128::from(WORD_BYTES) * u128::from(index);
        if address >= 1_u128 << 64 {
            return Err(ProgramError::ImageAddressOverflow);
        }
        previous = Some(index);
    }
    Ok(())
}

fn validate_image_words(lowest: u64, image: &[(u64, u64)]) -> Result<(), ProgramError> {
    const PAR_MIN_WORDS: usize = 65_536;
    if image.len() < PAR_MIN_WORDS {
        return validate_image_chunk(lowest, None, image);
    }
    let results: Vec<Result<(), ProgramError>> = image
        .par_chunks(PAR_MIN_WORDS)
        .enumerate()
        .map(|(chunk_idx, chunk)| {
            let prior = (chunk_idx > 0).then(|| image[chunk_idx * PAR_MIN_WORDS - 1].0);
            validate_image_chunk(lowest, prior, chunk)
        })
        .collect();
    for result in results {
        result?;
    }
    Ok(())
}

fn scout_metadata(
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    entry_pc: u64,
) -> Result<ProgramMetadata, ProgramError> {
    let lowest = bytecode.lowest_address();
    let (image_ok, pad_ok) = rayon::join(
        || validate_image_words(lowest, image),
        || bytecode.check_pad_predecessors(),
    );
    image_ok?;
    let (image_start, image_words) = match (image.first(), image.last()) {
        (Some(&(first, _)), Some(&(last, _))) => (first, u128::from(last) - u128::from(first) + 1),
        _ => (
            RAM_START_ADDRESS
                .checked_sub(lowest)
                .ok_or(ProgramError::ImageStart)?
                / WORD_BYTES,
            0,
        ),
    };
    let configuration = bytecode.configuration();
    let metadata = ProgramMetadata {
        pad_index: bytecode.pad_index().map(|i| i as u64),
        profile: StaticProfile::new(configuration),
        pc_base: bytecode.pc_base(),
        entry_pc,
        geometry: StaticGeometry::for_image_words(configuration, bytecode.log_K(), image_words)?,
        extent: bytecode.extent(),
        lowest_address: lowest,
        image_start,
        families: FamilyEntry::of(configuration),
    };
    if !pad_ok {
        return Err(KeyError::PadPredecessor.into());
    }
    Ok(metadata)
}

impl<S: BitsCommitmentProver> ProverPreprocessing<S> {
    /// Canonical nonzero program image shared with the trace adapter.
    pub fn image(&self) -> Vec<(u64, u64)> {
        self.image_words().collect()
    }

    pub(crate) fn image_slice(&self) -> &[(u64, u64)] {
        &self.statics.image
    }

    /// Prepares a test fixture on the selected scheme's backend.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn new(
        bytecode: impl Into<Arc<Bytecode>>,
        image: Vec<(u64, u64)>,
        config: MachineConfig,
        scheme: S::ProverSetup,
        entry_pc: u64,
    ) -> Result<Self, ProgramKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
    {
        let bytecode = bytecode.into();
        let admission = if bytecode.grid().pad_index().is_some() {
            Admission::chunk_fixture::<S>(bytecode.configuration(), config.program)
        } else {
            Admission::fixture::<S>(bytecode.configuration(), config.program)
        };
        Self::admitted(bytecode, image, config, scheme, &admission, entry_pc)
    }

    /// Prepares the program under the descriptor carried by the admission.
    pub fn admitted(
        bytecode: impl Into<Arc<Bytecode>>,
        image: Vec<(u64, u64)>,
        config: MachineConfig,
        scheme: S::ProverSetup,
        admission: &Admission,
        entry_pc: u64,
    ) -> Result<Self, ProgramKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
    {
        Self::new_descriptor(
            bytecode,
            image,
            config,
            scheme,
            admission.selected_row().digest(),
            admission,
            entry_pc,
        )
    }

    /// Builds the staged protocol under one explicitly configured fixture descriptor.
    pub fn new_descriptor(
        bytecode: impl Into<Arc<Bytecode>>,
        image: Vec<(u64, u64)>,
        config: MachineConfig,
        scheme: S::ProverSetup,
        digest: DescriptorDigest,
        admission: &Admission,
        entry_pc: u64,
    ) -> Result<Self, ProgramKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
    {
        let descriptor = admission
            .resolve_row(&digest)
            .map_err(KeyError::Descriptor)?;
        check_raw_source(descriptor)?;
        let bytecode = bytecode.into();
        if descriptor.fields().configuration != bytecode.configuration() {
            return Err(KeyError::Descriptor(DomainError::Context("configuration")).into());
        }
        Self::new_descriptor_under(bytecode, image, config, scheme, digest, admission, entry_pc)
    }

    /// Rebuilds the static proving oracle and checks it against a descriptor key
    /// decoded under the caller's expected registration and this scheme's verifier setup.
    /// Advised rows require ELF admission through the advised constructor.
    pub fn from_descriptor_key(
        bytecode: impl Into<Arc<Bytecode>>,
        image: Vec<(u64, u64)>,
        scheme: S::ProverSetup,
        key: ProgramKey<S>,
        admission: &Admission,
        entry_pc: u64,
    ) -> Result<Self, ProgramKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
        S::StaticKey: PartialEq,
    {
        let digest = key.descriptor_digest();
        let descriptor = admission
            .resolve_row(&digest)
            .map_err(KeyError::Descriptor)?;
        check_raw_source(descriptor)?;
        Self::restore_key(bytecode.into(), image, scheme, key, admission, entry_pc)
    }

    fn restore_key(
        bytecode: Arc<Bytecode>,
        image: Vec<(u64, u64)>,
        scheme: S::ProverSetup,
        key: ProgramKey<S>,
        admission: &Admission,
        entry_pc: u64,
    ) -> Result<Self, ProgramKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
        S::StaticKey: PartialEq,
    {
        let digest = key.descriptor_digest();
        let key = Arc::new(key);
        let verifier = VerifierPreprocessing::committed(
            Arc::clone(&key),
            S::verifier_setup(&scheme).clone(),
            admission,
        );
        let _row = verifier.registration().map_err(KeyError::Descriptor)?;
        let statics = ProverStatic::from_descriptor_key(
            &scheme, bytecode, image, &key, digest, admission, entry_pc,
        )?;
        Ok(Self {
            verifier,
            scheme,
            statics,
            #[cfg(feature = "test-utils")]
            verifier_generation: 0,
        })
    }

    /// Decodes and admits the ELF under the instruction profile of the advised row that
    /// `admission` admits for `configuration`. Returns the key and its admitted image so
    /// the tracer can use the same protected words.
    pub fn new_advice_descriptor(
        elf: &[u8],
        memory_config: MemoryConfig,
        mode: DecodeMode,
        scheme: S::ProverSetup,
        continuations: bool,
        configuration: Configuration,
        admission: &Admission,
    ) -> Result<(Self, AdmittedAdviceElf), AdviceKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
    {
        let program = tracing::info_span!("continuation.block.pre.advice_program").entered();
        let (bytecode, image, admitted) = Self::advice_program(
            elf,
            memory_config,
            mode,
            continuations,
            configuration,
            admission,
        )?;
        drop(program);
        let _span = tracing::info_span!("continuation.block.pre.preprocessing").entered();
        let preprocessing = Self::new_descriptor_under(
            bytecode,
            image,
            MachineConfig {
                program: ProgramMode::Committed,
                ..MachineConfig::default()
            },
            scheme,
            admission.selected_row().digest(),
            admission,
            admitted.image().entry_address,
        )?;
        Ok((preprocessing, admitted))
    }

    /// Rebuilds a cached key's static oracle from the same checked ELF as a fresh key.
    pub fn from_advice_key(
        elf: &[u8],
        memory_config: MemoryConfig,
        mode: DecodeMode,
        scheme: S::ProverSetup,
        key: ProgramKey<S>,
        admission: &Admission,
    ) -> Result<(Self, AdmittedAdviceElf), AdviceKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
        S::StaticKey: PartialEq,
    {
        let row = admission
            .resolve_row(&key.descriptor_digest())
            .map_err(KeyError::Descriptor)
            .map_err(ProgramKeyError::Key)?;
        let (bytecode, image, admitted) = Self::advice_program(
            elf,
            memory_config,
            mode,
            key.metadata().pad_index.is_some(),
            row.fields().configuration,
            admission,
        )?;
        Ok((
            Self::restore_key(
                bytecode,
                image,
                scheme,
                key,
                admission,
                admitted.image().entry_address,
            )?,
            admitted,
        ))
    }

    fn advice_program(
        elf: &[u8],
        memory_config: MemoryConfig,
        mode: DecodeMode,
        continuations: bool,
        configuration: Configuration,
        admission: &Admission,
    ) -> Result<AdviceProgram, AdviceKeyError<S::Error>> {
        let row = admission
            .advice_row(configuration, continuations)
            .ok_or(KeyError::Descriptor(DomainError::NotAdmitted))
            .map_err(ProgramKeyError::Key)?;
        let configuration = row.fields().configuration;
        let admitted = tracing::info_span!("continuation.block.pre.elf_decode").in_scope(|| {
            AdmittedAdviceElf::decode(elf, memory_config, &configuration.source_profile(), mode)
        })?;
        let memory = MemoryLayout::try_new(&admitted.memory_config()).map_err(|_| {
            ProgramKeyError::Key(KeyError::Descriptor(DomainError::Context(
                "advised ELF memory layout",
            )))
        })?;
        enum AdviceBytecodeError {
            Image(ImageBytecodeError),
            Bytecode(BytecodeError),
        }
        let lowest = memory.get_lowest_address();
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let (bytecode, image) = rayon::join(
            || -> Result<Bytecode, AdviceBytecodeError> {
                let _span = tracing::info_span!("continuation.block.pre.bytecode").entered();
                let mut bytecode = Bytecode::preprocess_image(
                    &admitted.image().instructions,
                    lowest,
                    configuration,
                )
                .map_err(AdviceBytecodeError::Image)?;
                if continuations {
                    bytecode = bytecode
                        .with_continuations()
                        .map_err(AdviceBytecodeError::Bytecode)?;
                }
                Ok(bytecode)
            },
            || {
                tracing::dispatcher::with_default(&dispatch, || {
                    tracing::info_span!("continuation.block.pre.image_words")
                        .in_scope(|| ImageWords::image_words(admitted.image(), lowest))
                })
            },
        );
        let bytecode = bytecode.map_err(|error| match error {
            AdviceBytecodeError::Image(err) => ProgramKeyError::ImageBytecode(err),
            AdviceBytecodeError::Bytecode(err) => ProgramKeyError::from(err),
        })?;
        let image = image?;
        Ok((Arc::new(bytecode), image, admitted))
    }

    fn new_descriptor_under(
        bytecode: Arc<Bytecode>,
        image: Vec<(u64, u64)>,
        config: MachineConfig,
        scheme: S::ProverSetup,
        digest: DescriptorDigest,
        admission: &Admission,
        entry_pc: u64,
    ) -> Result<Self, ProgramKeyError<S::Error>>
    where
        S::VerifierSetup: Clone,
    {
        let setup = S::verifier_setup(&scheme).clone();
        let (verifier, statics) = match config.program {
            ProgramMode::Public => {
                let program = PublicProgram::new(&bytecode, image, entry_pc)?;
                let program = Arc::new(program);
                let verifier =
                    VerifierPreprocessing::public(Arc::clone(&program), setup, admission)
                        .with_descriptor(digest)
                        .map_err(KeyError::Descriptor)?;
                let statics = ProverStatic::public(&program, bytecode)?;
                (verifier, statics)
            }
            ProgramMode::Committed => {
                let (key, statics) = derive_from_bytecode_descriptor::<S>(
                    &scheme, bytecode, image, digest, admission, entry_pc,
                )?;
                let verifier = VerifierPreprocessing::committed(key, setup, admission);
                let _row = verifier.registration().map_err(KeyError::Descriptor)?;
                (verifier, statics)
            }
        };
        Ok(Self {
            verifier,
            scheme,
            statics,
            #[cfg(feature = "test-utils")]
            verifier_generation: 0,
        })
    }
}

impl ProverPreprocessing<WhirBits> {
    /// Decodes and validates an advised ELF into a scout-only preprocessing
    /// handle plus the pending static WHIR commitment inputs so scouting can
    /// start before static commitment runs. The scout handle has no static rows
    /// or opening state and must never be used to seal proofs.
    pub fn prepare_advice_scout(
        elf: &[u8],
        memory_config: MemoryConfig,
        mode: DecodeMode,
        continuations: bool,
        configuration: Configuration,
        admission: &Admission,
    ) -> Result<(Self, PendingAdviceCommit, AdmittedAdviceElf), AdviceKeyError<WhirError>> {
        let program = tracing::info_span!("continuation.block.pre.advice_program").entered();
        let row = admission
            .advice_row(configuration, continuations)
            .ok_or(KeyError::Descriptor(DomainError::NotAdmitted))
            .map_err(ProgramKeyError::Key)?;
        let configuration = row.fields().configuration;
        let (admitted, image) =
            tracing::info_span!("continuation.block.pre.elf_decode").in_scope(|| {
                AdmittedAdviceElf::decode_with_words(
                    elf,
                    memory_config,
                    &configuration.source_profile(),
                    mode,
                )
            })?;
        let memory = MemoryLayout::try_new(&admitted.memory_config()).map_err(|_| {
            ProgramKeyError::Key(KeyError::Descriptor(DomainError::Context(
                "advised ELF memory layout",
            )))
        })?;
        let lowest = memory.get_lowest_address();
        let bytecode = tracing::info_span!("continuation.block.pre.bytecode").in_scope(|| {
            let mut bytecode =
                Bytecode::preprocess_image(&admitted.image().instructions, lowest, configuration)
                    .map_err(ProgramKeyError::ImageBytecode)?;
            if continuations {
                bytecode = bytecode
                    .with_continuations()
                    .map_err(ProgramKeyError::from)?;
            }
            Ok::<_, AdviceKeyError<WhirError>>(Arc::new(bytecode))
        })?;
        drop(program);
        let digest = admission.selected_row().digest();
        let entry_pc = admitted.image().entry_address;
        let (scout, pending) =
            Self::build_advice_scout(bytecode, image, digest, admission, entry_pc)?;
        Ok((scout, pending, admitted))
    }

    fn build_advice_scout(
        bytecode: Arc<Bytecode>,
        image: Vec<(u64, u64)>,
        digest: DescriptorDigest,
        admission: &Admission,
        entry_pc: u64,
    ) -> Result<(Self, PendingAdviceCommit), ProgramKeyError<WhirError>> {
        let metadata = scout_metadata(&bytecode, &image, entry_pc)?;
        ProgramKey::<WhirBits>::check_descriptor_context(digest, &metadata, admission)?;
        let schedule =
            Schedule::static_table(metadata.geometry).map_err(ProgramKeyError::Commitment)?;
        let placeholder = WhirCommitment {
            parameters: ParameterSet::default(),
            root: [0; 32],
            samples: vec![F128::default(); schedule.commit_samples()],
        };
        let key = ProgramKey::<WhirBits>::new_descriptor(
            &(),
            digest,
            [0; 32],
            metadata,
            placeholder,
            admission,
        )?;
        let verifier = VerifierPreprocessing::committed(Arc::new(key), (), admission);
        let _row = verifier.registration().map_err(KeyError::Descriptor)?;
        let image = Arc::new(image);
        let scout = Self {
            verifier,
            scheme: (),
            statics: ProverStatic::scout_only(
                StaticBytecode::scout_only(Arc::clone(&bytecode)),
                Arc::clone(&image),
            ),
            #[cfg(feature = "test-utils")]
            verifier_generation: 0,
        };
        let pending = PendingAdviceCommit {
            bytecode,
            image,
            entry_pc,
            digest,
        };
        Ok((scout, pending))
    }
}
