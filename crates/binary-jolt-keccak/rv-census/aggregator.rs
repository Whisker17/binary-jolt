//! Advice transport for the block-independent recursion node.

use std::borrow::Borrow;
#[cfg(not(target_os = "zkvm"))]
use std::{
    borrow::Cow,
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
};

#[cfg(not(target_os = "zkvm"))]
use crate::recursion_union::{node_descriptor, Child, BLOB_ALIGNMENT};
use crate::{
    continuation::group::{self as continuation_group, Phase as GroupPhase},
    continuation::{KeyRoute, Request, RequestKey},
    envelope::Reader,
    memory::NODE_ADVICE_BYTES,
    recursion_union::{
        bounded_padded_blob, padded_blob, Phase, RecursiveChildren, Status, ADMISSION, FRAME,
        PUBLIC_CAPACITY,
    },
};
#[cfg(all(not(target_os = "zkvm"), any(test, feature = "host-test-utils")))]
use binary_jolt_verifier::admission::descriptor::rows;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor, certified_advice::record_verifier_advice,
    proof::Header, snapshot::SnapshotCertificateBytes, verifier::check_packed_child_with_header,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::MAX_DESCRIPTOR_BYTES, Admission, AdmissionError, ContinuationPolicy,
        DescriptorPolicy,
    },
    certified_advice::{with_certified_advice, MAX_CHILD_ADVICE_BYTES},
    join::{
        group::{
            AuthenticatedNode, ContextKeys, IntervalReceipt, NativeAdmission, VerifiedInterval,
        },
        union::{
            ChildKind, NodeChild, NodeChildren, NodeContext, NodePublicInput, MAX_CHUNK_CHILDREN,
            MAX_NODE_CHILDREN,
        },
    },
    proof::stream::list::List,
    whir::WhirBits,
};

#[cfg(not(target_os = "zkvm"))]
pub struct NodeScopes<'a> {
    pub base: &'a Admission,
    node: Admission,
}

#[cfg(not(target_os = "zkvm"))]
impl<'a> NodeScopes<'a> {
    pub fn new(base: &'a Admission, row: &RegistrationDescriptor) -> Result<Self, u64> {
        let node =
            Admission::admit(DescriptorPolicy::release(), &row.encode()).map_err(|_| ADMISSION)?;
        Ok(Self { base, node })
    }
}

/// The rows a node admits its children under. The entry point picks the route.
#[cfg(not(target_os = "zkvm"))]
#[derive(Clone, Copy)]
pub enum NodeRoute<'a> {
    /// The base admission and the canonical Node row.
    Admitted(&'a NodeScopes<'a>),
    /// Base keys under the advised benchmark row and the policy; recursive keys under
    /// the Node row.
    Benchmark(DescriptorPolicy),
}

#[cfg(not(target_os = "zkvm"))]
impl<'a> NodeRoute<'a> {
    fn admit_node(self) -> Result<Cow<'a, Admission>, u64> {
        match self {
            Self::Admitted(scopes) => Ok(Cow::Borrowed(&scopes.node)),
            Self::Benchmark(_) => {
                let bytes = node_descriptor().map_err(|_| ADMISSION)?.encode();
                Admission::admit(DescriptorPolicy::release(), &bytes)
                    .map(Cow::Owned)
                    .map_err(|_| ADMISSION)
            }
        }
    }

    fn admit_base(self, request: &Request<'_>) -> Result<(Vec<u8>, Cow<'a, Admission>), u64> {
        match self {
            Self::Admitted(scopes) => {
                check_chunk_child_policy(*scopes.base.policy()).map_err(|_| ADMISSION)?;
                let row = scopes
                    .base
                    .continuation_advice_row(request.configuration())
                    .ok_or(ADMISSION)?;
                Ok((row.encode(), Cow::Borrowed(scopes.base)))
            }
            #[cfg(any(test, feature = "host-test-utils"))]
            Self::Benchmark(policy) => {
                let row = rows::continuation_advice_benchmark(request.configuration())
                    .map_err(|_| ADMISSION)?;
                let bytes = row.encode();
                let admission = admit_chunk_child(policy, &bytes).map_err(|_| ADMISSION)?;
                Ok((bytes, Cow::Owned(admission)))
            }
            #[cfg(not(any(test, feature = "host-test-utils")))]
            Self::Benchmark(_) => {
                let _ = request;
                Err(ADMISSION)
            }
        }
    }
}

const BASE: u64 = 1;
const RECURSIVE: u64 = 2;
const ITEM_HEADER_BYTES: usize = 3 * size_of::<u64>();
/// One directory slot, the tag and the request and verifier advice lengths.
pub const CHILD_HEADER_BYTES: usize = size_of::<u64>() + ITEM_HEADER_BYTES;
const CONTEXT: u64 = Status::Context as u64;
const VERIFY: u64 = Status::Verification as u64;

pub enum AdviceChild<T> {
    Base(T),
    Recursive(T),
}

impl<'a> AdviceChild<&'a [u8]> {
    fn read(kind: ChildKind, stream: &mut Reader<'a>) -> Result<Self, u64> {
        let bytes = padded_blob(stream)?;
        Ok(match kind {
            ChildKind::Base => Self::Base(bytes),
            ChildKind::Recursive => Self::Recursive(bytes),
        })
    }
}

#[cfg(not(target_os = "zkvm"))]
impl<T> AdviceChild<T> {
    fn kind(&self) -> ChildKind {
        match self {
            Self::Base(_) => ChildKind::Base,
            Self::Recursive(_) => ChildKind::Recursive,
        }
    }
}

fn child_kind(tag: u64) -> Result<ChildKind, u64> {
    match tag {
        BASE => Ok(ChildKind::Base),
        RECURSIVE => Ok(ChildKind::Recursive),
        _ => Err(FRAME),
    }
}

fn read_children(advice: &[u8]) -> Result<(NodeChildren, Reader<'_>, List<'_>), u64> {
    let mut header = Reader::new(advice);
    let count = usize::try_from(header.word()?).map_err(|_| FRAME)?;
    if advice.len() > NODE_ADVICE_BYTES || count > header.remaining() / CHILD_HEADER_BYTES {
        return Err(FRAME);
    }
    let cap = MAX_CHUNK_CHILDREN.max(MAX_NODE_CHILDREN);
    if count > cap {
        return Err(CONTEXT);
    }
    let mut items = List::read(advice, 0, cap, NODE_ADVICE_BYTES).map_err(|_| FRAME)?;
    let mut stream = Reader::new(items.item().map_err(|_| FRAME)?.1);
    let children = NodeChildren::new(child_kind(stream.word()?)?, count).map_err(|_| CONTEXT)?;
    Ok((children, stream, items))
}

#[cfg(not(target_os = "zkvm"))]
pub fn node_children(advice: &[u8]) -> Result<NodeChildren, u64> {
    read_children(advice).map(|(children, _, _)| children)
}

pub struct VerifiedNode {
    interval: VerifiedInterval<AuthenticatedNode>,
    pub children: NodeChildren,
}

impl VerifiedNode {
    pub fn receipt(&self) -> &IntervalReceipt {
        self.interval.receipt()
    }
}

/// Verifies an unscoped benchmark node. Base children are admitted under `policy`.
#[cfg(not(target_os = "zkvm"))]
pub fn verify(
    public: &[u8],
    advice: &[u8],
    policy: DescriptorPolicy,
    observe: impl FnMut(Phase),
) -> Result<VerifiedNode, u64> {
    verify_using(public, advice, NodeRoute::Benchmark(policy), observe)
}

#[cfg(not(target_os = "zkvm"))]
pub fn verify_using(
    public: &[u8],
    advice: &[u8],
    route: NodeRoute<'_>,
    observe: impl FnMut(Phase),
) -> Result<VerifiedNode, u64> {
    let policy = match route {
        NodeRoute::Admitted(scopes) => *scopes.base.policy(),
        NodeRoute::Benchmark(policy) => policy,
    };
    verify_framed(public, advice, policy, || route.admit_node(), observe)
}

/// Flat continuation certification does not authorize recursive chunk children.
fn check_chunk_child_policy(policy: DescriptorPolicy) -> Result<(), AdmissionError> {
    if policy.continuation == ContinuationPolicy::RequireCertified {
        return Err(AdmissionError::ContinuationNotCertified);
    }
    Ok(())
}

pub fn admit_chunk_child(
    policy: DescriptorPolicy,
    descriptor: &[u8],
) -> Result<Admission, AdmissionError> {
    check_chunk_child_policy(policy)?;
    Admission::admit(policy, descriptor)
}

pub fn verify_framed<A: Borrow<Admission>>(
    public: &[u8],
    advice: &[u8],
    policy: DescriptorPolicy,
    admit_node: impl FnOnce() -> Result<A, u64>,
    mut observe: impl FnMut(Phase),
) -> Result<VerifiedNode, u64> {
    observe(Phase::Setup);
    let input = NodePublicInput::parse(public).map_err(|_| FRAME)?;
    if public.len() > PUBLIC_CAPACITY
        || advice.len() > NODE_ADVICE_BYTES
        || input.advice_bytes != advice.len() as u64
    {
        return Err(FRAME);
    }
    let (children, mut stream, mut items) = read_children(advice)?;
    let first = children.kind();
    let mut node = NodeContext::from_bytes(input.context)
        .map_err(|_| CONTEXT)?
        .join(children);
    let node_admission;
    let (admission, mut recursive_children) = match first {
        ChildKind::Base => {
            let descriptor = bounded_padded_blob(&mut stream, MAX_DESCRIPTOR_BYTES)?;
            let admission = admit_chunk_child(policy, descriptor).map_err(|_| ADMISSION)?;
            (Some(admission), None)
        }
        ChildKind::Recursive => {
            node_admission = admit_node()?;
            (None, Some(RecursiveChildren::new(node_admission.borrow())))
        }
    };
    let mut base_key = None;
    for index in 0..children.get() {
        let index = u32::try_from(index).map_err(|_| FRAME)?;
        observe(Phase::Prepare(index));
        if index != 0 {
            stream = Reader::new(items.item().map_err(|_| FRAME)?.1);
            if child_kind(stream.word()?)? != first {
                return Err(FRAME);
            }
        }
        let child = AdviceChild::read(first, &mut stream)?;
        let verifier_advice = bounded_padded_blob(&mut stream, MAX_CHILD_ADVICE_BYTES)?;
        if !stream.empty() {
            return Err(FRAME);
        }
        with_certified_advice(first, verifier_advice, VERIFY, || {
            match child {
                AdviceChild::Base(bytes) => {
                    let child = verify_base_child(
                        bytes,
                        node.keys().node,
                        &mut base_key,
                        KeyRoute::Framed(admission.as_ref().ok_or(ADMISSION)?),
                        |phase| match phase {
                            GroupPhase::DecodeChunk(_) => observe(Phase::Decode(index)),
                            GroupPhase::AdmitChunk(_) => observe(Phase::Admission(index)),
                            GroupPhase::VerifyChunk(_) => observe(Phase::Verify(index)),
                            GroupPhase::Between(_) | GroupPhase::Export => {
                                observe(Phase::Between(index));
                            }
                            GroupPhase::Prepare
                            | GroupPhase::DecodeCertificate(_)
                            | GroupPhase::VerifyCertificate(_) => {}
                        },
                    )?;
                    node.push(NodeChild::<_, fn()>::Base(child))
                        .map_err(|_| CONTEXT)?;
                }
                AdviceChild::Recursive(bytes) => {
                    recursive_children.as_mut().ok_or(ADMISSION)?.push(
                        &mut node,
                        bytes,
                        index,
                        &mut observe,
                    )?;
                }
            }
            Ok(())
        })?;
        observe(Phase::Between(index));
    }
    items.finish().map_err(|_| FRAME)?;
    let interval = node.finish().map_err(|_| VERIFY)?;
    observe(Phase::Export);
    Ok(VerifiedNode { interval, children })
}

#[cfg_attr(target_os = "zkvm", inline(never))]
fn verify_base_child<'a>(
    bytes: &'a [u8],
    node_key: [u8; 32],
    cache: &mut Option<RequestKey<'a>>,
    route: KeyRoute<'_>,
    observe: impl FnMut(GroupPhase),
) -> Result<VerifiedInterval<NativeAdmission<WhirBits>>, u64> {
    let request = Request::parse_embedded(bytes, |_| Ok(()))?;
    #[cfg(not(target_os = "zkvm"))]
    if let Some(port) = &request.incoming {
        const CERTIFICATE: u64 = 83;
        if port.certificate.is_empty() || !port.certificate.len().is_multiple_of(8) {
            return Err(CERTIFICATE);
        }
        let _ = SnapshotCertificateBytes::from_bytes(port.request.snapshot.n(), port.certificate)
            .map_err(|_| CERTIFICATE)?;
    }
    continuation_group::verify_requests_cached(
        &request,
        &[],
        ContextKeys::Node(&node_key),
        cache,
        route,
        observe,
    )
}

#[cfg(not(target_os = "zkvm"))]
pub fn verify_base(
    bytes: &[u8],
    node_key: [u8; 32],
    policy: DescriptorPolicy,
    observe: impl FnMut(GroupPhase),
) -> Result<VerifiedInterval<NativeAdmission<WhirBits>>, u64> {
    verify_base_child(
        bytes,
        node_key,
        &mut None,
        KeyRoute::Benchmark(policy),
        observe,
    )
}

#[cfg(not(target_os = "zkvm"))]
pub fn encode_advice(
    children: &[AdviceChild<impl AsRef<[u8]>>],
    policy: DescriptorPolicy,
) -> Result<Vec<u8>, u64> {
    encode(children, true, NodeRoute::Benchmark(policy))
}

/// Frames canonical children issued by this prover. The guest verifies each child.
#[cfg(not(target_os = "zkvm"))]
pub fn encode_produced_advice(
    children: &[AdviceChild<impl AsRef<[u8]>>],
    policy: DescriptorPolicy,
) -> Result<Vec<u8>, u64> {
    encode(children, false, NodeRoute::Benchmark(policy))
}

/// The network and producer framings of `children` for the shared refusal tests.
#[cfg(all(not(target_os = "zkvm"), any(test, feature = "host-test-utils")))]
pub fn encode_both(
    children: &[AdviceChild<&[u8]>],
    policy: DescriptorPolicy,
) -> [Result<Vec<u8>, u64>; 2] {
    [
        encode_advice(children, policy),
        encode_produced_advice(children, policy),
    ]
}

#[cfg(not(target_os = "zkvm"))]
pub fn encode(
    children: &[AdviceChild<impl AsRef<[u8]>>],
    verify: bool,
    route: NodeRoute<'_>,
) -> Result<Vec<u8>, u64> {
    // Untrusted callers can reject oversized bodies before any child admission.
    if children.len() > MAX_GROUP_SIZE {
        return Err(FRAME);
    }
    let mut remaining = NODE_ADVICE_BYTES - size_of::<u64>() - CHILD_HEADER_BYTES * children.len();
    for child in children {
        let bytes = match child {
            AdviceChild::Base(bytes) | AdviceChild::Recursive(bytes) => bytes.as_ref(),
        };
        remaining = remaining.checked_sub(padded_len(bytes)?).ok_or(FRAME)?;
    }
    encode_checked(children, verify, route, |_, _| {}).map_err(|error| error.status())
}

#[cfg(not(target_os = "zkvm"))]
fn padded_len(bytes: &[u8]) -> Result<usize, u64> {
    bytes
        .len()
        .checked_next_multiple_of(BLOB_ALIGNMENT)
        .ok_or(FRAME)
}

#[cfg(not(target_os = "zkvm"))]
pub const MAX_GROUP_SIZE: usize = if MAX_CHUNK_CHILDREN > MAX_NODE_CHILDREN {
    MAX_CHUNK_CHILDREN
} else {
    MAX_NODE_CHILDREN
};

/// Host-only distinction. The guest still reports a single framing status.
#[cfg(not(target_os = "zkvm"))]
#[derive(Debug, PartialEq, Eq)]
pub enum PackError {
    Invalid(u64),
    AboveCap { bytes: usize },
}

#[cfg(not(target_os = "zkvm"))]
impl PackError {
    fn status(&self) -> u64 {
        match self {
            Self::Invalid(code) => *code,
            Self::AboveCap { .. } => FRAME,
        }
    }
}

#[cfg(not(target_os = "zkvm"))]
impl From<u64> for PackError {
    fn from(code: u64) -> Self {
        Self::Invalid(code)
    }
}

#[cfg(not(target_os = "zkvm"))]
impl Display for PackError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Invalid(code) => write!(f, "invalid node child ({code})"),
            Self::AboveCap { bytes } => write!(
                f,
                "node advice of {bytes} bytes exceeds {NODE_ADVICE_BYTES}"
            ),
        }
    }
}

#[cfg(not(target_os = "zkvm"))]
impl Error for PackError {}

#[cfg(not(target_os = "zkvm"))]
pub fn encode_checked(
    children: &[AdviceChild<impl AsRef<[u8]>>],
    verify: bool,
    route: NodeRoute<'_>,
    mut observe: impl FnMut(&Header<'_>, &RegistrationDescriptor),
) -> Result<Vec<u8>, PackError> {
    let kind = children.first().ok_or(FRAME)?.kind();
    let _ = NodeChildren::new(kind, children.len()).map_err(|_| FRAME)?;
    if children.iter().any(|child| child.kind() != kind) {
        return Err(FRAME.into());
    }
    let directory = (children.len() + 1) * size_of::<u64>();
    let node_admission = (kind == ChildKind::Recursive)
        .then(|| route.admit_node())
        .transpose()?;
    let mut packer = AdvicePacker {
        base_admission: None,
        base_key: None,
        recursive: node_admission.as_deref().map(RecursiveChildren::new),
        route,
        verify,
    };
    // Retain only borrowed bodies and small certificates until the exact
    // framed length is known. A malformed child takes precedence over retry.
    let mut packed = [const { None }; MAX_GROUP_SIZE];
    let mut bytes = directory;
    for (slot, child) in packed.iter_mut().zip(children) {
        let item = child.pack(&mut packer, &mut observe)?;
        bytes = bytes.checked_add(item.len).ok_or(FRAME)?;
        *slot = Some(item);
    }
    frame_children(&packed[..children.len()], bytes)
}

#[cfg(not(target_os = "zkvm"))]
fn frame_children(packed: &[Option<PackedChild<'_>>], bytes: usize) -> Result<Vec<u8>, PackError> {
    if bytes > NODE_ADVICE_BYTES {
        return Err(PackError::AboveCap { bytes });
    }
    let mut frame = Vec::new();
    frame.try_reserve_exact(bytes).map_err(|_| FRAME)?;
    frame.extend_from_slice(&(packed.len() as u64).to_le_bytes());
    for child in packed.iter().flatten() {
        frame.extend_from_slice(&(child.len as u64).to_le_bytes());
    }
    for child in packed.iter().flatten() {
        child.append(&mut frame);
    }
    Ok(frame)
}

#[cfg(not(target_os = "zkvm"))]
struct AdvicePacker<'a, 'r> {
    base_admission: Option<Cow<'r, Admission>>,
    base_key: Option<RequestKey<'a>>,
    recursive: Option<RecursiveChildren<'a, 'r>>,
    route: NodeRoute<'r>,
    verify: bool,
}

#[cfg(not(target_os = "zkvm"))]
impl<T: AsRef<[u8]>> AdviceChild<T> {
    fn pack<'a>(
        &'a self,
        packer: &mut AdvicePacker<'a, '_>,
        observe: &mut impl FnMut(&Header<'_>, &RegistrationDescriptor),
    ) -> Result<PackedChild<'a>, u64> {
        match self {
            AdviceChild::Base(bytes) => {
                let bytes = bytes.as_ref();
                let request = Request::parse_embedded(bytes, |_| Ok(()))?;
                let mut descriptor = None;
                if packer.base_admission.is_none() {
                    let (encoding, admission) = packer.route.admit_base(&request)?;
                    packer.base_admission = Some(admission);
                    descriptor = Some(encoding);
                }
                let admission = packer.base_admission.as_ref().ok_or(ADMISSION)?;
                let ((), verifier_advice) = record_verifier_advice(self.kind(), FRAME, || {
                    request.with_cached_parameters(
                        &mut packer.base_key,
                        KeyRoute::Framed(admission),
                        |preprocessing, common| {
                            check_packed_child_with_header(
                                request.proof,
                                preprocessing,
                                &request.statement,
                                Some(common),
                                packer.verify,
                                observe,
                            )
                            .map_err(|_| FRAME)
                        },
                    )?
                })?;
                if let Some(port) = request.incoming.as_ref().filter(|_| packer.verify) {
                    let n = port.request.snapshot.n();
                    let _ = SnapshotCertificateBytes::from_bytes(n, port.certificate)
                        .map_err(|_| FRAME)?;
                }
                PackedChild::new(BASE, descriptor, bytes, verifier_advice)
            }
            AdviceChild::Recursive(bytes) => {
                let bytes = bytes.as_ref();
                let child = Child::parse(bytes)?;
                let ((), verifier_advice) = record_verifier_advice(self.kind(), FRAME, || {
                    child.with_cached_node(packer.recursive.as_mut().ok_or(ADMISSION)?, |node| {
                        check_packed_child_with_header(
                            node.proof,
                            node.preprocessing,
                            node.statement,
                            None,
                            packer.verify,
                            observe,
                        )
                        .map_err(|_| FRAME)
                    })?
                })?;
                PackedChild::new(RECURSIVE, None, bytes, verifier_advice)
            }
        }
    }
}

#[cfg(not(target_os = "zkvm"))]
struct PackedChild<'a> {
    tag: u64,
    descriptor: Option<Vec<u8>>,
    body: &'a [u8],
    verifier_advice: Vec<u8>,
    len: usize,
}

#[cfg(not(target_os = "zkvm"))]
impl<'a> PackedChild<'a> {
    fn new(
        tag: u64,
        descriptor: Option<Vec<u8>>,
        body: &'a [u8],
        verifier_advice: Vec<u8>,
    ) -> Result<Self, u64> {
        let descriptor_bytes = match &descriptor {
            Some(bytes) if bytes.len() <= MAX_DESCRIPTOR_BYTES => {
                8 + bytes.len().next_multiple_of(BLOB_ALIGNMENT)
            }
            Some(_) => return Err(FRAME),
            None => 0,
        };
        let mut len = ITEM_HEADER_BYTES + descriptor_bytes;
        for payload in [body, &verifier_advice] {
            len = len.checked_add(padded_len(payload)?).ok_or(FRAME)?;
        }
        Ok(Self {
            tag,
            descriptor,
            body,
            verifier_advice,
            len,
        })
    }

    fn append(&self, frame: &mut Vec<u8>) {
        use crate::recursion_union::blob;
        frame.extend_from_slice(&self.tag.to_le_bytes());
        if let Some(descriptor) = &self.descriptor {
            blob(frame, descriptor);
        }
        blob(frame, self.body);
        blob(frame, &self.verifier_advice);
    }
}

#[cfg(all(test, not(target_os = "zkvm")))]
#[expect(
    clippy::unwrap_used,
    reason = "test fixture has a valid public envelope"
)]
mod tests {
    use super::*;
    use binary_jolt_verifier::proof::stream::list;

    const POLICY: DescriptorPolicy = DescriptorPolicy::experimental();

    // keep: (e) the encoder and guest enforce the same word-aligned advice aperture
    #[test]
    fn node_advice_enforces_the_linked_aperture() {
        let descriptor = vec![0; MAX_DESCRIPTOR_BYTES];
        let overhead = 2 * size_of::<u64>() + CHILD_HEADER_BYTES + descriptor.len();
        let body = vec![0; (1 << 22) + 8 - overhead];
        let malformed = [
            AdviceChild::Base(body.as_slice()),
            AdviceChild::Base(body.as_slice()),
        ];
        assert!(matches!(
            encode_checked(&malformed, true, NodeRoute::Benchmark(POLICY), |_, _| {}),
            Err(PackError::Invalid(_))
        ));
        let frame = |bytes: &[u8]| {
            let item = PackedChild::new(BASE, Some(descriptor.clone()), bytes, Vec::new())?;
            let len = 16 + item.len;
            frame_children(&[Some(item)], len)
        };
        let error = frame(&body).unwrap_err();
        assert_eq!(
            error,
            PackError::AboveCap {
                bytes: NODE_ADVICE_BYTES + 8
            }
        );
        assert_eq!(error.status(), FRAME);
        let mut advice = frame(&body[..body.len() - 8]).unwrap();
        assert_eq!(advice.len(), 1 << 22);
        for (extra, status) in [(0, CONTEXT), (8, FRAME)] {
            advice.resize(NODE_ADVICE_BYTES + extra, 0);
            let public = NodePublicInput {
                context: &[1],
                advice_bytes: advice.len() as u64,
            }
            .to_bytes()
            .unwrap();
            assert_eq!(verify(&public, &advice, POLICY, |_| {}).err(), Some(status));
        }
    }

    // keep: (e) truncated frames and unrepresentable child counts fail before child admission
    #[test]
    fn node_advice_rejects_extreme_and_truncated_child_counts() {
        for (count, remaining_words) in [(u64::MAX, 4), (3, 11), (1, 3)] {
            let mut advice = count.to_le_bytes().to_vec();
            advice.extend_from_slice(&BASE.to_le_bytes());
            advice.resize((1 + remaining_words) * size_of::<u64>(), 0);
            let public = NodePublicInput {
                context: &[1],
                advice_bytes: advice.len() as u64,
            }
            .to_bytes()
            .unwrap();
            let mut phases = Vec::new();
            assert_eq!(
                verify(&public, &advice, POLICY, |phase| phases.push(phase)).err(),
                Some(FRAME),
            );
            assert_eq!(phases, [Phase::Setup]);
        }
    }

    // keep: (e) enough bytes for each declared child do not bypass the count limits
    #[test]
    fn node_advice_rejects_out_of_range_counts_before_reading_children() {
        for (tag, count) in [
            (BASE, MAX_CHUNK_CHILDREN + 1),
            (RECURSIVE, 1),
            (RECURSIVE, MAX_NODE_CHILDREN + 1),
        ] {
            let mut item = tag.to_le_bytes().to_vec();
            item.resize(ITEM_HEADER_BYTES, 0);
            let advice =
                list::encode(&vec![item.as_slice(); count], count, NODE_ADVICE_BYTES).unwrap();
            assert_eq!(node_children(&advice).err(), Some(CONTEXT));
            let public = NodePublicInput {
                context: &[1],
                advice_bytes: advice.len() as u64,
            }
            .to_bytes()
            .unwrap();
            let mut phases = Vec::new();
            assert_eq!(
                verify(&public, &advice, POLICY, |phase| phases.push(phase)).err(),
                Some(CONTEXT),
            );
            assert_eq!(phases, [Phase::Setup]);
        }
    }

    // keep: (e) the entire directory must fit before the verifier admits the first child
    #[test]
    fn malformed_later_length_fails_before_child_admission() {
        let mut item = RECURSIVE.to_le_bytes().to_vec();
        item.resize(ITEM_HEADER_BYTES, 0);
        for len in [0, ITEM_HEADER_BYTES as u64 + 8, u64::MAX] {
            let mut advice = list::encode(&[&item, &item], 2, NODE_ADVICE_BYTES).unwrap();
            advice[16..24].copy_from_slice(&len.to_le_bytes());
            assert_eq!(node_children(&advice).err(), Some(FRAME));
        }
    }
}
