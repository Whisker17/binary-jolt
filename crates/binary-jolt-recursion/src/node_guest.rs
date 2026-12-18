//! Load the census ELF and check its linked memory layout.

#[cfg(feature = "test-utils")]
use crate::recursion_union::{node_descriptor, node_row};
use crate::{
    envelope::{input_address_with_output, INPUT_LIMIT, LENGTH_WORD_BYTES, OUTPUT_BYTES},
    memory::{
        CONFIGURATION, GROUP_ADVICE_BYTES, HEAP_BYTES, NODE_ADVICE_BYTES, UNION_ADVICE_BYTES,
        UNION_PUBLIC_BYTES,
    },
    provenance::guest_provenance,
};
use binary_jolt_arith::Configuration;
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode, Profile};
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_trace::{preprocess_with_configuration, Program};
use binary_jolt_tracer::SourceTracerBackend;
use binary_jolt_verifier::join::union::{GroupInput, NODE_OUTPUT_BYTES};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    join::group::NodeKind,
    key::ProgramKey,
    whir::WhirBits,
};
use common::{
    jolt_device::{MemoryConfig, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_program::image::Rv64ProgramImage;
use object::{File as ObjectFile, Object, ObjectSymbol};
use std::error::Error;

type GuestResult<T> = Result<T, Box<dyn Error>>;

pub const PROFILE: Profile = CONFIGURATION.source_profile();

pub struct Guest<P = Program> {
    pub image: Rv64ProgramImage,
    pub preprocessed: P,
    pub layout: MemoryLayout,
    pub backend: SourceTracerBackend,
    pub holes: Vec<u64>,
    pub input_binding: InputBinding,
    pub node_release: Option<NodeRelease>,
}

#[derive(Clone, Copy)]
pub enum NodeRelease {
    Counted,
    Node,
}

impl NodeRelease {
    pub fn require_node(release: Option<Self>) -> GuestResult<()> {
        match release {
            Some(Self::Node) => Ok(()),
            _ => Err("ELF is missing its recursion node marker".into()),
        }
    }

    #[cfg(feature = "test-utils")]
    pub fn row(self, kind: NodeKind) -> GuestResult<RegistrationDescriptor> {
        match (self, kind) {
            (Self::Counted, kind) => Ok(node_row(kind)?),
            (Self::Node, NodeKind::Upper) => Ok(node_descriptor()?),
            (Self::Node, NodeKind::Group) => Err("expected a node receipt kind".into()),
        }
    }
}

#[derive(Clone, Copy)]
pub enum InputBinding {
    Legacy,
    SuppliedLength,
}

impl InputBinding {
    pub fn prefix_len(self) -> usize {
        match self {
            Self::Legacy => 0,
            Self::SuppliedLength => LENGTH_WORD_BYTES,
        }
    }

    /// Derives the statement's exact public bytes from the external request.
    pub fn encode(self, request: &[u8]) -> Vec<u8> {
        let mut input = Vec::with_capacity(self.prefix_len() + request.len());
        if matches!(self, Self::SuppliedLength) {
            input.extend_from_slice(&(request.len() as u64).to_le_bytes());
        }
        input.extend_from_slice(request);
        input
    }

    pub fn encode_checked(self, request: &[u8], limit: u64) -> Result<Vec<u8>, &'static str> {
        if request
            .len()
            .checked_add(self.prefix_len())
            .is_none_or(|len| len as u64 > limit)
        {
            return Err("request exceeds the ELF's linked public input region");
        }
        Ok(self.encode(request))
    }
}

impl Guest {
    pub fn load(elf: &[u8], trap_manifest: &str) -> GuestResult<Self> {
        let linked = LinkedGuest::parse(elf)?;
        let configuration = linked.configuration;
        let decode = DecodeMode::DataHoles;
        let image = decode_elf_with_mode(elf, &configuration.source_profile(), decode)?;
        let holes = check_provenance(elf, &image, trap_manifest)?;
        let preprocessed =
            preprocess_with_configuration(elf, linked.memory, decode, configuration)?;
        let layout = linked.layout(&preprocessed.memory_config)?;
        let backend = SourceTracerBackend::for_bytecode(&preprocessed.bytecode, decode);
        Ok(Self {
            image,
            preprocessed,
            layout,
            backend,
            holes,
            input_binding: linked.input_binding,
            node_release: linked.node_release,
        })
    }
}

impl Guest<ProverPreprocessing<WhirBits>> {
    /// Load a Node from its admitted ELF, checking any cached key against that image.
    pub fn load_node(
        elf: &[u8],
        trap_manifest: &str,
        kind: NodeKind,
        row: &RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> GuestResult<(Self, MemoryConfig)> {
        let (guest, memory, _) =
            Self::load_node_with_protected(elf, trap_manifest, kind, row, key)?;
        Ok((guest, memory))
    }

    pub(crate) fn load_node_with_protected(
        elf: &[u8],
        trap_manifest: &str,
        kind: NodeKind,
        row: &RegistrationDescriptor,
        key: Option<&[u8]>,
    ) -> GuestResult<(Self, MemoryConfig, ProtectedWords)> {
        let configuration = row.fields().configuration;
        let guest = LinkedGuest::parse(elf)?;
        if guest.configuration != configuration {
            return Err("node ELF configuration disagrees with its registration".into());
        }
        if guest.memory.max_untrusted_advice_size == 0 {
            return Err("node ELF has no untrusted advice region".into());
        }
        let is_node_guest = matches!(guest.node_release, Some(NodeRelease::Node));
        let matches_registration = if is_node_guest {
            kind == NodeKind::Upper
        } else {
            cfg!(any(test, feature = "test-utils")) && !row.is_advised_single()
        };
        if !matches_registration {
            return Err("node ELF disagrees with its registration".into());
        }
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
        let mode = DecodeMode::DataHoles;
        let (preprocessing, admitted) = match key {
            Some(key) => {
                let key = ProgramKey::from_bytes_descriptor(&(), row.digest(), key, &admission)?;
                ProverPreprocessing::from_advice_key(elf, guest.memory, mode, (), key, &admission)?
            }
            None => ProverPreprocessing::new_advice_descriptor(
                elf,
                guest.memory,
                mode,
                (),
                false,
                configuration,
                &admission,
            )?,
        };
        let (decoded, memory, protected) = admitted.into_parts();
        let holes = check_provenance(elf, &decoded, trap_manifest)?;
        let layout = guest.layout(&memory)?;
        let backend = SourceTracerBackend::for_bytecode(preprocessing.bytecode(), mode)
            .with_protected_words(protected.clone());
        Ok((
            Self {
                image: decoded,
                preprocessed: preprocessing,
                layout,
                backend,
                holes,
                input_binding: guest.input_binding,
                node_release: guest.node_release,
            },
            memory,
            protected,
        ))
    }
}

fn check_provenance(
    elf: &[u8],
    image: &Rv64ProgramImage,
    trap_manifest: &str,
) -> GuestResult<Vec<u64>> {
    let pcs: Vec<_> = image
        .instructions
        .iter()
        .map(|row| row.row().address as u64)
        .collect();
    guest_provenance(elf, &pcs, DecodeMode::DataHoles, trap_manifest)
}

struct LinkedGuest {
    configuration: Configuration,
    memory: MemoryConfig,
    input_binding: InputBinding,
    node_release: Option<NodeRelease>,
    linked_mmio: [u64; 3],
}

impl LinkedGuest {
    fn parse(elf: &[u8]) -> GuestResult<Self> {
        let object = ObjectFile::parse(elf)?;
        let symbol_address = |name| {
            object
                .symbols()
                .find(|symbol| symbol.name().is_ok_and(|value| value == name))
                .map(|symbol| symbol.address())
        };
        let node_release = match symbol_address("__census_node") {
            Some(1) => Some(NodeRelease::Node),
            Some(_) => return Err("invalid recursion node marker".into()),
            None => None,
        };
        let configuration = if node_release.is_some() {
            rows::node()?.fields().configuration
        } else {
            CONFIGURATION
        };
        let input_binding = match symbol_address("__census_supplied_length_bytes") {
            None => InputBinding::Legacy,
            Some(bytes) if bytes == LENGTH_WORD_BYTES as u64 => InputBinding::SuppliedLength,
            Some(_) => return Err("unsupported ELF public input length prefix".into()),
        };
        let request_limit = symbol_address("__census_input_bytes").unwrap_or(INPUT_LIMIT as u64);
        if !(LENGTH_WORD_BYTES as u64..=INPUT_LIMIT as u64).contains(&request_limit) {
            return Err("ELF public input region exceeds the census policy".into());
        }
        let input_limit = request_limit + input_binding.prefix_len() as u64;
        let output_limit = match symbol_address("__census_output_bytes") {
            None => OUTPUT_BYTES,
            Some(bytes) if bytes == NODE_OUTPUT_BYTES as u64 => NODE_OUTPUT_BYTES,
            Some(_) => return Err("unsupported ELF public output region".into()),
        };
        let advised_io =
            output_limit == NODE_OUTPUT_BYTES && matches!(input_binding, InputBinding::Legacy);
        let advice_limit = match (node_release, symbol_address("__census_advice_bytes")) {
            (Some(NodeRelease::Node), Some(bytes))
                if advised_io
                    && input_limit == UNION_PUBLIC_BYTES as u64
                    && bytes == NODE_ADVICE_BYTES as u64 =>
            {
                bytes
            }
            (Some(NodeRelease::Node), _) => {
                return Err("unsupported node ELF private advice region".into());
            }
            (_, None) => 0,
            (_, Some(bytes))
                if advised_io
                    && ((bytes, input_limit)
                        == (UNION_ADVICE_BYTES as u64, UNION_PUBLIC_BYTES as u64)
                        || (input_limit == GroupInput::BYTES as u64
                            && (size_of::<u64>() as u64..=GROUP_ADVICE_BYTES as u64)
                                .contains(&bytes)
                            && bytes.is_power_of_two())) =>
            {
                bytes
            }
            (_, Some(_)) => return Err("unsupported ELF private advice region".into()),
        };
        let stack_top = symbol_address("__stack_top").ok_or("ELF has no __stack_top")?;
        let program_end = symbol_address("__program_end").ok_or("ELF has no __program_end")?;
        let stack_size = stack_top
            .checked_sub(program_end)
            .and_then(|reserved| reserved.checked_add(8192))
            .ok_or("invalid linked stack reservation")?;
        let memory = MemoryConfig {
            max_input_size: input_limit,
            max_output_size: output_limit as u64,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: advice_limit,
            stack_size,
            heap_size: HEAP_BYTES + 8192,
            program_size: None,
        };
        let linked_mmio = if advice_limit == 0 {
            let input = input_address_with_output(input_limit as usize, output_limit) as u64;
            [input, input, input + input_limit]
        } else {
            let address = |name| symbol_address(name).ok_or("ELF has incomplete MMIO symbols");
            [
                address("__census_input_address")?,
                address("__census_advice_address")?,
                address("__census_output_address")?,
            ]
        };
        Ok(Self {
            configuration,
            memory,
            input_binding,
            node_release,
            linked_mmio,
        })
    }

    fn layout(&self, memory: &MemoryConfig) -> GuestResult<MemoryLayout> {
        let layout = MemoryLayout::try_new(memory)?;
        if [
            layout.input_start,
            layout.untrusted_advice_start,
            layout.output_start,
        ] != self.linked_mmio
        {
            return Err("recursion runtime MMIO disagrees with canonical memory layout".into());
        }
        Ok(layout)
    }
}
