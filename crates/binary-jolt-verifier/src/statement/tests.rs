use std::collections::BTreeSet;
use std::io::Error as IoError;
use std::marker::PhantomData;

use binary_jolt_arith::{Addon, Bytecode, Configuration, Layout};
use common::constants::RAM_START_ADDRESS;
#[cfg(feature = "test-utils")]
use jolt_field::Zero;
use jolt_field::F128;
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;
use jolt_transcript::FieldTranscript;

use super::*;
use crate::admission::{descriptor::rows, Admission, DescriptorPolicy};
use crate::commitment::{
    BitsGeometry, BitsOpening, BitsWire, ByteSink, CommittedInput, StaticGeometry, StaticOpening,
    StaticOpeningWire, StaticWire,
};
use crate::error::ProofDecodeError;
use crate::format::ProofKind;
use crate::key::{FamilyEntry, ProgramKey, ProgramMetadata, StaticProfile};
use crate::program::{ProgramMode, PublicProgram};
use crate::whir::{params::TraceOpening, wire::WhirCommitment, WhirBits};
use crate::{admission::wire_bound::BackendWireBound, proof::stream::Stream};

pub(crate) struct EmptyWire;

impl BitsWire for EmptyWire {
    fn write(&self, _out: &mut Vec<u8>) {}

    fn read(bytes: &[u8], _geometry: BitsGeometry) -> Option<Self> {
        bytes.is_empty().then_some(Self)
    }
}

impl StaticWire for EmptyWire {
    fn write(&self, _out: &mut impl ByteSink) {}
    fn read(bytes: &[u8], _geometry: StaticGeometry) -> Option<Self> {
        bytes.is_empty().then_some(Self)
    }
}

impl StaticOpeningWire for EmptyWire {
    fn write(&self, _out: &mut Vec<u8>) {}
    fn read(bytes: &[u8], _geometry: StaticGeometry) -> Option<Self> {
        bytes.is_empty().then_some(Self)
    }
}

pub(crate) struct FixtureScheme<const REGISTERED: bool = true, C = EmptyWire>(PhantomData<C>);

impl From<WhirCommitment> for EmptyWire {
    fn from(_: WhirCommitment) -> Self {
        Self
    }
}

impl<const REGISTERED: bool, C: BitsWire + From<WhirCommitment>> BitsCommitmentScheme
    for FixtureScheme<REGISTERED, C>
{
    const BACKEND_ID: Option<u16> = if REGISTERED { Some(1) } else { None };

    fn trace_backend_bound(
        geometry: BitsGeometry,
        statics: Option<StaticGeometry>,
        configuration: Configuration,
        parameter_set: u8,
    ) -> Result<Option<BackendWireBound>, ProofDecodeError> {
        WhirBits::trace_backend_bound(geometry, statics, configuration, parameter_set)
    }

    fn read_stream_commitment(
        stream: &mut Stream<'_>,
        geometry: BitsGeometry,
        opening: TraceOpening,
        parameter_set: u8,
    ) -> Result<Self::Commitment, BinaryJoltVerifierError> {
        WhirBits::read_stream_commitment(stream, geometry, opening, parameter_set).map(C::from)
    }

    fn read_commitment(
        bytes: &[u8],
        geometry: BitsGeometry,
        opening: TraceOpening,
    ) -> Option<Self::Commitment> {
        if REGISTERED && !bytes.is_empty() {
            WhirCommitment::read_for(bytes, geometry, opening).map(C::from)
        } else {
            C::read(bytes, geometry)
        }
    }

    type CommittedOpeningProof = EmptyWire;
    fn write_committed_opening(
        _proof: &EmptyWire,
        _out: &mut Vec<u8>,
        _geometry: BitsGeometry,
        _static_geometry: StaticGeometry,
        _configuration: Configuration,
        _commitment: &C,
    ) -> Result<(), IoError> {
        Ok(())
    }
    fn read_committed_opening(
        bytes: &[u8],
        _geometry: BitsGeometry,
        _static_geometry: StaticGeometry,
        _configuration: Configuration,
        _commitment: &C,
    ) -> Option<EmptyWire> {
        bytes.is_empty().then_some(EmptyWire)
    }
    fn verify_committed_opening<T: FieldTranscript<F128>>(
        _setup: &(),
        _state: (),
        _static_state: &(),
        _opening: &BitsOpening<'_>,
        _statics: &StaticOpening<'_>,
        proof: CommittedInput<'_, Self>,
        _transcript: &mut T,
    ) -> Option<Result<(), IoError>> {
        matches!(proof, CommittedInput::Owned(_)).then_some(Ok(()))
    }
    fn read_opening(
        bytes: &[u8],
        geometry: BitsGeometry,
        _opening: TraceOpening,
        _commitment: &Self::Commitment,
    ) -> Option<Self::OpeningProof> {
        <EmptyWire as BitsWire>::read(bytes, geometry)
    }

    type StaticKey = EmptyWire;
    type StaticState = ();
    type StaticOpeningProof = EmptyWire;
    fn verify_static_commit<T: FieldTranscript<F128>>(
        _setup: &(),
        _suite: HashSuite,
        _geometry: StaticGeometry,
        _key: &EmptyWire,
        _transcript: &mut T,
    ) -> Result<(), IoError> {
        Ok(())
    }

    type VerifierSetup = ();
    type Commitment = C;
    type VerifierState = ();
    type OpeningProof = EmptyWire;
    type Error = IoError;

    fn verify_commit<T: FieldTranscript<F128>>(
        _setup: &(),
        _suite: HashSuite,
        _geometry: BitsGeometry,
        _opening: TraceOpening,
        _commitment: &C,
        _transcript: &mut T,
    ) -> Result<(), IoError> {
        Ok(())
    }

    fn verify_opening<T: FieldTranscript<F128>>(
        _setup: &(),
        _state: (),
        _opening: &BitsOpening<'_>,
        _proof: &EmptyWire,
        _transcript: &mut T,
    ) -> Result<(), IoError> {
        Ok(())
    }
}

fn statement(config: MemoryConfig) -> Statement {
    Statement {
        continuation: None,
        device: JoltDevice::new(&config),
    }
}

fn small_statement() -> Statement {
    statement(MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 16,
        stack_size: 8,
        heap_size: 8,
        program_size: Some(8),
    })
}

pub(crate) fn bytecode(lowest_address: u64) -> Bytecode {
    let layout = Layout::new(1, 5, lowest_address).unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    Bytecode::preprocess(&[source], &layout).unwrap()
}

fn preprocess_at(lowest: u64, image: &[(u64, u64)]) -> VerifierPreprocessing<FixtureScheme> {
    let row = rows::fixture(Configuration::RV64I, 2).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    preprocess_under(lowest, image, &admission)
}

fn preprocess_under(
    lowest: u64,
    image: &[(u64, u64)],
    admission: &Admission,
) -> VerifierPreprocessing<FixtureScheme> {
    let bytecode = bytecode(lowest);
    let start = image.first().map_or(4, |&(index, _)| index);
    let words = image
        .last()
        .map_or(0, |&(index, _)| u128::from(index - start + 1));
    let geometry = StaticGeometry::for_image_words(Configuration::RV64I, 1, words).unwrap();
    let metadata = ProgramMetadata {
        pad_index: None,
        profile: StaticProfile::RV64I,
        pc_base: bytecode.pc_base(),
        entry_pc: bytecode.pc_base(),
        geometry,
        extent: bytecode.extent(),
        lowest_address: lowest,
        image_start: start,
        families: Vec::new(),
    };
    committed_under(metadata, admission)
}

fn committed_under(
    metadata: ProgramMetadata,
    admission: &Admission,
) -> VerifierPreprocessing<FixtureScheme> {
    let key = ProgramKey::new_descriptor(
        &(),
        admission.selected_row().digest(),
        [0; 32],
        metadata,
        EmptyWire,
        admission,
    )
    .unwrap();
    VerifierPreprocessing::committed(key, (), admission)
}

pub(crate) fn committed_fixture(metadata: ProgramMetadata) -> VerifierPreprocessing<FixtureScheme> {
    let admission = Admission::fixture::<FixtureScheme>(
        metadata.profile.configuration(),
        ProgramMode::Committed,
    );
    committed_under(metadata, &admission)
}

fn preprocess(
    statement: &Statement,
    image: Vec<(u64, u64)>,
) -> VerifierPreprocessing<FixtureScheme> {
    preprocess_at(statement.device.memory_layout.get_lowest_address(), &image)
}

/// An aligned native header for a one-bit trace and five-bit RAM.
pub(crate) fn fixture_bytes(shape: ProgramShape) -> Vec<u8> {
    let mode = if shape.log_image_words().is_some() {
        2
    } else {
        1
    };
    let row = rows::fixture(Configuration::RV64I, mode).unwrap();
    let mut bytes = Vec::new();
    ProofKind::RegisteredNative.write(&mut bytes);
    bytes.extend(row.digest().0);
    bytes.extend([1, 5, 0]);
    bytes.extend(RAM_START_ADDRESS.to_le_bytes());
    bytes.resize(bytes.len().next_multiple_of(8), 0);
    bytes
}

pub(crate) fn committed_shape() -> ProgramShape {
    ProgramShape::Committed(StaticGeometry::new(1, 2).unwrap())
}

pub(crate) fn fixture_context(
    shape: ProgramShape,
    configuration: Configuration,
) -> (Statement, VerifierPreprocessing<FixtureScheme>) {
    let statement = small_statement();
    let memory = &statement.device.memory_layout;
    let lowest = memory.get_lowest_address();
    let start = memory.remapped_word_address(RAM_START_ADDRESS).unwrap();
    let layout =
        Layout::new_with_configuration(shape.log_K_bytecode(), 5, lowest, configuration).unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let code = Bytecode::preprocess(&[source], &layout).unwrap();
    let program = PublicProgram::new(&code, vec![(start, 0x6f)], code.pc_base()).unwrap();
    let preprocessing = match shape {
        ProgramShape::Public { .. } => {
            let admission = Admission::fixture::<FixtureScheme>(configuration, ProgramMode::Public);
            VerifierPreprocessing::public(program, (), &admission)
                .with_descriptor(admission.selected_row().digest())
                .unwrap()
        }
        ProgramShape::Committed(_) => committed_fixture(program.metadata().clone()),
    };
    (statement, preprocessing)
}

pub(crate) struct FixtureHeader {
    pub log_T: TraceExponent,
    pub log_K_ram: u8,
    pub final_pc: u64,
}

pub(crate) fn fixture_header() -> FixtureHeader {
    FixtureHeader {
        log_T: TraceExponent::literal::<1>(),
        log_K_ram: 5,
        final_pc: RAM_START_ADDRESS,
    }
}

impl FixtureHeader {
    pub(crate) fn checked<'a, S: BitsCommitmentScheme>(
        &self,
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
    ) -> Result<CheckedInputs<'a, S>, BinaryJoltVerifierError> {
        CheckedInputs::of_header(
            preprocessing,
            statement,
            self.log_T,
            self.log_K_ram,
            &[],
            self.final_pc,
        )
    }
}

fn check(
    preprocessing: &VerifierPreprocessing<FixtureScheme>,
    statement: &Statement,
    header: &FixtureHeader,
) -> Result<(), BinaryJoltVerifierError> {
    header.checked(preprocessing, statement).map(drop)
}

fn rv64im() -> Configuration {
    Configuration::RV64I.with(Addon::M)
}

/// A statement whose heap admits `K_ram = 64`, as in the image region test.
fn heap_statement() -> Statement {
    statement(MemoryConfig {
        max_input_size: 0,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: 0,
        max_output_size: 16,
        stack_size: 8,
        heap_size: 512,
        program_size: Some(8),
    })
}

fn keyed(
    configuration: Configuration,
    families: Vec<FamilyEntry>,
    statement: &Statement,
) -> VerifierPreprocessing<FixtureScheme> {
    let lowest = statement.device.memory_layout.get_lowest_address();
    let layout =
        Layout::new_with_configuration(4, configuration.min_log_ram(), lowest, configuration)
            .unwrap();
    let source = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let metadata = ProgramMetadata {
        profile: StaticProfile::new(configuration),
        pc_base: bytecode.pc_base(),
        entry_pc: bytecode.pc_base(),
        geometry: StaticGeometry::configured(configuration, 4, 2).unwrap(),
        extent: bytecode.extent(),
        lowest_address: lowest,
        image_start: 4,
        families,
        pad_index: None,
    };
    committed_fixture(metadata)
}

fn m_entries(n_max: u8) -> Vec<FamilyEntry> {
    vec![FamilyEntry { kind: 3, n_max }]
}

mod admission;
mod families;

#[cfg(feature = "test-utils")]
pub(crate) mod registration;
