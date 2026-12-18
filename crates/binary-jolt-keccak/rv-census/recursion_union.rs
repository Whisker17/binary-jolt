//! Node proof framing and registered-key admission.

use crate::envelope::{DeviceRef, FrameError, Reader};
#[cfg(any(test, feature = "host-test-utils"))]
use crate::memory::CONFIGURATION;
use binary_jolt_arith::{Configuration, TraceExponent};
#[cfg(any(test, not(target_os = "zkvm"), feature = "host-test-utils"))]
use binary_jolt_verifier::join::union::MAX_NODE_CHILDREN;
#[cfg(any(test, feature = "host-test-utils"))]
use binary_jolt_verifier::{
    admission::descriptor::rows::RV64IM_ALL_XBIGINT,
    join::{
        group::{AuthenticatedNode, VerifiedInterval},
        union::{NodeContext, NodePublicInput},
    },
    proof::stream::list::List,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::{rows, DescriptorDigest, DomainError, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    advice::AdvicePolicy,
    continuation::Role,
    join::{
        group::{IntervalReceipt, NodeKind},
        union::{
            decode_output_for_verification, CheckedNodeReceipt, NodeJoin, NodeProof,
            MAX_NODE_PUBLIC_INPUT_BYTES,
        },
        JoinError,
    },
    key::{registered_key_prefix, ProgramKey},
    preprocessing::VerifierPreprocessing,
    proof::{check_registered_execution_prefix_for, check_trace_exponent},
    statement::Statement,
    whir::WhirBits,
};
#[cfg(any(test, not(target_os = "zkvm")))]
use binary_jolt_verifier::{join::union::decode_output, proof::stream::list};
use common::jolt_device::{MemoryConfig, MemoryLayout};

#[cfg(test)]
use common::jolt_device::JoltDevice;

#[derive(Clone, Copy)]
#[repr(u64)]
pub enum Status {
    Output = 85,
    Frame = 90,
    Admission = 91,
    Verification = 92,
    BlobPadding = 93,
    Context = 95,
}

pub const FRAME: u64 = Status::Frame as u64;
pub const ADMISSION: u64 = Status::Admission as u64;
const VERIFY: u64 = Status::Verification as u64;
const PADDING: u64 = Status::BlobPadding as u64;
pub(crate) const BLOB_ALIGNMENT: usize = 8;

#[cfg(any(test, not(target_os = "zkvm"), feature = "host-test-utils"))]
pub use crate::memory::UNION_ADVICE_BYTES as ADVICE_CAPACITY;
pub use crate::memory::UNION_PUBLIC_BYTES as PUBLIC_CAPACITY;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Phase {
    Setup,
    Prepare(u32),
    Decode(u32),
    Verify(u32),
    Between(u32),
    Export,
    Admission(u32),
}

impl Phase {
    pub fn marker(self) -> u64 {
        let (tag, index) = match self {
            Self::Setup => (1, 0),
            Self::Prepare(index) => (2, index),
            Self::Decode(index) => (3, index),
            Self::Verify(index) => (4, index),
            Self::Between(index) => (5, index),
            Self::Export => (6, 0),
            Self::Admission(index) => (7, index),
        };
        (u64::from(index) << 8) | tag
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn from_marker(marker: u64) -> Option<Self> {
        let index = u32::try_from(marker >> 8).ok()?;
        Some(match marker & 255 {
            1 if index == 0 => Self::Setup,
            2 => Self::Prepare(index),
            3 => Self::Decode(index),
            4 => Self::Verify(index),
            5 => Self::Between(index),
            6 if index == 0 => Self::Export,
            7 => Self::Admission(index),
            _ => return None,
        })
    }
}

/// A separate control image uses this entry point; the aggregator guest calls `aggregator::verify`.
#[cfg(any(test, feature = "host-test-utils"))]
pub fn verify_child(
    public: &[u8],
    advice: &[u8],
    mut observe: impl FnMut(Phase),
) -> Result<VerifiedInterval<AuthenticatedNode>, u64> {
    observe(Phase::Setup);
    let (context, count, mut stream) = input(public, advice)?;
    if count != 1 {
        return Err(FRAME);
    }
    observe(Phase::Prepare(0));
    let child =
        Child::parse_for_verification(stream.item().map_err(|_| PADDING)?.1, RV64IM_ALL_XBIGINT)
            .map_err(FrameError::status)?;
    let row = node_descriptor().map_err(|_| ADMISSION)?;
    let admission =
        Admission::admit(DescriptorPolicy::release(), &row.encode()).map_err(|_| ADMISSION)?;
    let child = child.with_node_using(
        &admission,
        |pp| pp,
        |node| {
            observe(Phase::Decode(0));
            context
                .verify_child(node, || observe(Phase::Verify(0)))
                .map_err(|_| VERIFY)
        },
    )?;
    stream.finish().map_err(|_| FRAME)?;
    observe(Phase::Export);
    Ok(child)
}

#[cfg(any(test, feature = "host-test-utils"))]
fn input<'a>(public: &'a [u8], advice: &'a [u8]) -> Result<(NodeContext<'a>, u32, List<'a>), u64> {
    let input = NodePublicInput::parse(public).map_err(|_| FRAME)?;
    if public.len() > PUBLIC_CAPACITY
        || advice.len() > ADVICE_CAPACITY
        || input.advice_bytes != advice.len() as u64
    {
        return Err(FRAME);
    }
    let context = NodeContext::from_bytes(input.context).map_err(|_| FRAME)?;
    let stream = List::read(advice, 0, MAX_NODE_CHILDREN, ADVICE_CAPACITY).map_err(|_| FRAME)?;
    let count = u32::try_from(stream.remaining()).map_err(|_| FRAME)?;
    if count == 0 {
        return Err(FRAME);
    }
    Ok((context, count, stream))
}

/// The registration row of a node key.
#[cfg(any(test, feature = "host-test-utils"))]
pub fn node_row(kind: NodeKind) -> Result<RegistrationDescriptor, DomainError> {
    match kind {
        NodeKind::Group => rows::group_benchmark(CONFIGURATION),
        NodeKind::Upper => rows::union_benchmark(),
    }
}

pub fn node_descriptor() -> Result<RegistrationDescriptor, DomainError> {
    rows::node()
}

pub struct Child<'a> {
    kind: NodeKind,
    key: &'a [u8],
    device: DeviceRef<'a>,
    proof: &'a [u8],
}

impl<'a> Child<'a> {
    #[cfg(any(test, not(target_os = "zkvm")))]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, u64> {
        Self::parse_with_receipt(bytes)
            .map(|(child, _)| child)
            .map_err(FrameError::status)
    }

    #[cfg(any(test, not(target_os = "zkvm")))]
    pub fn parse_with_receipt(bytes: &'a [u8]) -> Result<(Self, IntervalReceipt), FrameError> {
        let child = Self::read_frame(bytes)?;
        let receipt = child.check_receipt(decode_output)?;
        Ok((child, receipt))
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn proof(&self) -> &'a [u8] {
        self.proof
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn public_receipt(bytes: &'a [u8]) -> Result<IntervalReceipt, u64> {
        Self::parse_with_receipt(bytes)
            .map(|(_, receipt)| receipt)
            .map_err(FrameError::status)
    }

    pub fn parse_for_verification(
        bytes: &'a [u8],
        configuration: Configuration,
    ) -> Result<Self, FrameError> {
        let child = Self::read_frame(bytes)?;
        let _ = child.check_proof_prefix(configuration)?;
        let _ = child.check_receipt(decode_output_for_verification)?;
        Ok(child)
    }

    fn read_frame(bytes: &'a [u8]) -> Result<Self, u64> {
        let mut reader = Reader::new(bytes);
        let kind = match reader.word()? {
            1 => NodeKind::Group,
            2 => NodeKind::Upper,
            _ => return Err(FRAME),
        };
        let key = padded_blob(&mut reader)?;
        let memory = MemoryConfig {
            max_input_size: reader.word()?,
            max_output_size: reader.word()?,
            max_trusted_advice_size: reader.word()?,
            max_untrusted_advice_size: reader.word()?,
            stack_size: reader.word()?,
            heap_size: reader.word()?,
            program_size: Some(reader.word()?),
        };
        let layout = MemoryLayout::try_new(&memory).map_err(|_| FRAME)?;
        let inputs = bounded_padded_blob(&mut reader, MAX_NODE_PUBLIC_INPUT_BYTES)?;
        let outputs = padded_blob(&mut reader)?;
        if inputs.len() as u64 > memory.max_input_size
            || outputs.len() as u64 > memory.max_output_size
        {
            return Err(FRAME);
        }
        let proof = padded_blob(&mut reader)?;
        if !reader.empty() {
            return Err(FRAME);
        }
        Ok(Self {
            kind,
            key,
            device: DeviceRef {
                inputs,
                outputs,
                panic: false,
                layout,
            },
            proof,
        })
    }

    fn check_receipt(
        &self,
        decode: fn(&[u8]) -> Result<IntervalReceipt, JoinError>,
    ) -> Result<IntervalReceipt, FrameError> {
        let receipt = decode(self.device.outputs).map_err(|error| match error {
            JoinError::Format(error) => FrameError::Format {
                status: FRAME,
                error,
            },
            _ => FrameError::Wire(FRAME),
        })?;
        if receipt.kind != self.kind {
            return Err(FRAME.into());
        }
        Ok(receipt)
    }

    /// Admits the child's legacy row.
    #[cfg(any(test, feature = "host-test-utils"))]
    pub fn with_node<T>(
        &self,
        run: impl FnOnce(NodeProof<'_, WhirBits>) -> Result<T, u64>,
    ) -> Result<T, u64> {
        let row = node_row(self.kind).map_err(|_| ADMISSION)?;
        let admission =
            Admission::admit(DescriptorPolicy::release(), &row.encode()).map_err(|_| ADMISSION)?;
        self.with_node_using(&admission, |pp| pp, run)
    }

    pub fn with_node_using<T>(
        &self,
        admission: &Admission,
        admit: impl FnOnce(VerifierPreprocessing<WhirBits>) -> VerifierPreprocessing<WhirBits>,
        run: impl FnOnce(NodeProof<'_, WhirBits>) -> Result<T, u64>,
    ) -> Result<T, u64> {
        if admission.policy() != &DescriptorPolicy::release() {
            return Err(ADMISSION);
        }
        let row = admission.selected_row();
        let digest = self.check_node_prefix(row)?;
        let preprocessing = admit(self.load_node(digest, admission)?);
        self.with_preprocessing(&preprocessing, run)
    }

    fn check_node_prefix(&self, row: &RegistrationDescriptor) -> Result<DescriptorDigest, u64> {
        let (digest, trace) = self
            .check_proof_prefix(row.fields().configuration)
            .map_err(FrameError::status)?;
        if digest != row.digest() {
            return Err(ADMISSION);
        }
        check_trace_exponent(trace, Some(row)).map_err(|_| ADMISSION)?;
        Ok(digest)
    }

    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn with_cached_node<T>(
        &self,
        cache: &mut RecursiveChildren<'a, '_>,
        run: impl FnOnce(NodeProof<'_, WhirBits>) -> T,
    ) -> Result<T, u64> {
        let digest = self.check_node_prefix(cache.row)?;
        let preprocessing = cache.preprocessing(self, digest, || {})?;
        Ok(self.with_preprocessing(preprocessing, run))
    }

    fn load_node(
        &self,
        digest: DescriptorDigest,
        admission: &Admission,
    ) -> Result<VerifierPreprocessing<WhirBits>, u64> {
        let key = ProgramKey::from_bytes_descriptor(&(), digest, self.key, admission)
            .map_err(|_| ADMISSION)?;
        Ok(VerifierPreprocessing::committed(key, (), admission))
    }

    fn with_preprocessing<T>(
        &self,
        preprocessing: &VerifierPreprocessing<WhirBits>,
        run: impl FnOnce(NodeProof<'_, WhirBits>) -> T,
    ) -> T {
        run(NodeProof {
            preprocessing,
            statement: &self.statement(),
            proof: self.proof,
        })
    }

    fn statement(&self) -> Statement {
        Statement {
            continuation: None,
            device: self.device.to_device(),
        }
    }

    fn check_proof_prefix(
        &self,
        configuration: Configuration,
    ) -> Result<(DescriptorDigest, TraceExponent), FrameError> {
        let (descriptor, _) =
            registered_key_prefix(self.key).map_err(|error| FrameError::Format {
                status: ADMISSION,
                error,
            })?;
        let trace = check_registered_execution_prefix_for(
            self.proof,
            (Role::Single, 0),
            &self.device.layout,
            configuration,
            descriptor,
            AdvicePolicy::Require,
        )
        .map_err(|error| FrameError::proof(FRAME, error))?;
        Ok((descriptor, trace))
    }
}

struct CachedChild<'a> {
    key: &'a [u8],
    preprocessing: VerifierPreprocessing<WhirBits>,
}

pub struct RecursiveChildren<'a, 'r> {
    last: Option<CachedChild<'a>>,
    admission: &'r Admission,
    row: &'r RegistrationDescriptor,
}

impl<'a, 'r> RecursiveChildren<'a, 'r> {
    pub fn new(admission: &'r Admission) -> Self {
        Self {
            last: None,
            admission,
            row: admission.selected_row(),
        }
    }

    fn preprocessing(
        &mut self,
        child: &Child<'a>,
        digest: DescriptorDigest,
        on_load: impl FnOnce(),
    ) -> Result<&VerifierPreprocessing<WhirBits>, u64> {
        // Only identical key bytes may skip static key verification.
        if self
            .last
            .as_ref()
            .is_none_or(|cached| cached.key != child.key)
        {
            on_load();
            let preprocessing = child.load_node(digest, self.admission)?;
            self.last = Some(CachedChild {
                key: child.key,
                preprocessing,
            });
        }
        self.last
            .as_ref()
            .map(|cached| &cached.preprocessing)
            .ok_or(ADMISSION)
    }

    // Keep recursive child scratch frames out of the guest's dispatch loop.
    #[cfg_attr(target_os = "zkvm", inline(never))]
    pub fn push(
        &mut self,
        node: &mut NodeJoin<'_>,
        bytes: &'a [u8],
        index: u32,
        mut observe: impl FnMut(Phase),
    ) -> Result<(), u64> {
        let child = Child::read_frame(bytes)?;
        let digest = child.check_node_prefix(self.row)?;
        let statement = child.statement();
        let receipt = CheckedNodeReceipt::for_frame(&statement, child.kind).map_err(|_| FRAME)?;
        let preprocessing = self.preprocessing(&child, digest, || {
            observe(Phase::Admission(index));
        })?;
        observe(Phase::Decode(index));
        node.push_checked_recursive(receipt, preprocessing, child.proof, || {
            observe(Phase::Verify(index));
        })
        .map_err(|_| VERIFY)
    }
}

#[cfg(any(test, not(target_os = "zkvm")))]
pub fn encode_child(key: &[u8], statement: &Statement, proof: &[u8]) -> Result<Vec<u8>, u64> {
    let receipt = decode_output(&statement.device.outputs).map_err(|_| FRAME)?;
    if statement.continuation.is_some()
        || statement.device.panic
        || !statement.device.trusted_advice.is_empty()
        || !statement.device.untrusted_advice.is_empty()
    {
        return Err(FRAME);
    }
    let layout = &statement.device.memory_layout;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(receipt.kind as u64).to_le_bytes());
    blob(&mut bytes, key);
    for word in [
        layout.max_input_size,
        layout.max_output_size,
        layout.max_trusted_advice_size,
        layout.max_untrusted_advice_size,
        layout.stack_size,
        layout.heap_size,
        layout.program_size,
    ] {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    blob(&mut bytes, &statement.device.inputs);
    blob(&mut bytes, &statement.device.outputs);
    blob(&mut bytes, proof);
    Ok(bytes)
}

#[cfg(any(test, not(target_os = "zkvm")))]
pub fn encode_stream(children: &[&[u8]]) -> Result<Vec<u8>, u64> {
    if children.is_empty() {
        return Err(FRAME);
    }
    list::encode(children, MAX_NODE_CHILDREN, ADVICE_CAPACITY).map_err(|_| FRAME)
}

#[cfg(any(test, not(target_os = "zkvm")))]
pub fn blob(bytes: &mut Vec<u8>, value: &[u8]) {
    bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
    bytes.extend_from_slice(value);
    bytes.resize(bytes.len().next_multiple_of(BLOB_ALIGNMENT), 0);
}

/// Reads a length-prefixed blob and the zero bytes that pad it to a whole
/// word. In the word-aligned advice aperture every blob then starts word
/// aligned, like the guest allocator's buffers, so the guest's `memcpy` copies
/// `inputs` and `outputs` by words.
pub fn padded_blob<'a>(reader: &mut Reader<'a>) -> Result<&'a [u8], u64> {
    bounded_padded_blob(reader, usize::MAX)
}

pub fn bounded_padded_blob<'a>(reader: &mut Reader<'a>, max: usize) -> Result<&'a [u8], u64> {
    let len = usize::try_from(reader.word()?).map_err(|_| 23_u64)?;
    if len > max {
        return Err(FRAME);
    }
    let blob = reader.take(len)?;
    let padding = reader.take(blob.len().wrapping_neg() & (BLOB_ALIGNMENT - 1))?;
    if padding.iter().any(|&byte| byte != 0) {
        return Err(PADDING);
    }
    Ok(blob)
}

#[cfg(test)]
#[path = "recursion_union_tests.rs"]
mod tests;
