//! Layer-one intervals with incoming-certificate ownership. Native receipt joins
//! consume authenticated results, never decoded receipt bytes on their own.

pub(super) mod context;
mod receipt;
pub use receipt::{InteriorPort, IntervalReceipt, NodeKind, Port, PredecessorPort};

use super::{
    bytes::chunk_header,
    census::{
        advised_execution, check_boundary, check_halt, chunk_error, package_row, preconditions,
        ChunkHeader, DirectoryCensus,
    },
    policy::CutKey,
    sealed::{GroupEvent, Observer, Sealed},
    ChunkProof, CompositionRequest, ExecutionStatement, JoinError,
};
use crate::{
    admission::descriptor::{
        admission::check_row_digest, DescriptorDigest, DomainError, RegistrationDescriptor,
    },
    advice::{AdviceError, AdvicePolicy, CheckedAdvisedExecution},
    commitment::BitsCommitmentScheme,
    error::BinaryJoltVerifierError,
    preprocessing::VerifierPreprocessing,
    proof::{admit, admit_request, Header, StreamAdmission},
    snapshot::{SnapshotCertificate, SnapshotCertificateBytes},
    statement::{CheckedInputs, PinnedIntegerRecipe, Statement, TraceExponent},
    transcript::BinaryJoltVerifierTranscript,
    verifier::{verify_stream, VerifiedChunk},
    whir::merkle::MerkleScratch,
};
use std::marker::PhantomData;

/// Trusted execution and recursive-key policy. `chunk_count` is the actual L,
/// while `execution.n_max` remains the admitted whole-execution bound.
pub struct GroupContext<'a, S: BitsCommitmentScheme> {
    pub preprocessing: &'a VerifierPreprocessing<S>,
    pub execution: &'a ExecutionStatement,
    pub chunk_count: u32,
    pub genesis_log_T: TraceExponent,
    pub genesis_log_ram: u8,
    pub keys: ContextKeys<'a>,
    pub policy: AdvicePolicy,
    pub expected_halt_pc: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ContextKeys<'a> {
    Legacy(&'a [[u8; 32]]),
    Node(&'a [u8; 32]),
}

pub struct Incoming<'a, C = &'a SnapshotCertificate> {
    pub port: &'a InteriorPort,
    pub certificate: C,
}

pub struct Group<'a> {
    pub start: u32,
    pub chunks: &'a [ChunkProof],
    pub certificates: &'a [SnapshotCertificate],
    pub incoming: Option<Incoming<'a>>,
}

/// The same group relation with each child admitted under a trusted image recipe.
pub struct PinnedGroup<'a, 'wire, S: BitsCommitmentScheme> {
    pub start: u32,
    pub chunks: &'a [AdmittedChunk<'a, 'wire, S>],
    pub certificates: &'a [SnapshotCertificate],
    pub incoming: Option<Incoming<'a>>,
}

/// Only successful native group verification or authenticated interval joins can
/// construct this type. A decoded `IntervalReceipt` is not evidence of verification.
/// `E` records what the constructor verified: `NativeAdmission<S>` for a native
/// group under leaf scheme `S`, `AuthenticatedNode` for a recursive node proof.
/// The default keeps the bare name in the held CUDA pipeline
/// (`binary-jolt-recursion/src/tree/unified.rs`) on the recursive evidence.
#[derive(Clone)]
pub struct VerifiedInterval<E = AuthenticatedNode> {
    receipt: IntervalReceipt,
    evidence: E,
}

/// The admission a native group actually used under leaf scheme `S`.
pub struct NativeAdmission<S: BitsCommitmentScheme> {
    route: CheckedRoute,
    package: CheckedPackage,
    scheme: PhantomData<fn() -> S>,
}

// Derives would bound `S: Clone` and `S: PartialEq`, which schemes need not implement.
impl<S: BitsCommitmentScheme> Clone for NativeAdmission<S> {
    fn clone(&self) -> Self {
        Self {
            route: self.route.clone(),
            package: self.package,
            scheme: PhantomData,
        }
    }
}

impl<S: BitsCommitmentScheme> PartialEq for NativeAdmission<S> {
    fn eq(&self, other: &Self) -> bool {
        self.route == other.route && self.package == other.package
    }
}

/// A node proof verified under the trusted recursive keys. It attests no leaf
/// admission or leaf scheme, so it never satisfies a native root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthenticatedNode;

/// The component route `CheckedInputs::of_proof_with_registration` admitted.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CheckedRoute {
    Native,
    Integer,
    Bigint,
}

/// The package row the group selected: the key's row for an unadvised package,
/// the scoped advice row for an advised one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckedPackage {
    Unadvised(Option<DescriptorDigest>),
    Advised(DescriptorDigest),
}

impl CheckedRoute {
    fn of<S: BitsCommitmentScheme>(checked: &CheckedInputs<'_, S>) -> Self {
        let configuration = checked
            .preprocessing()
            .program()
            .metadata()
            .profile
            .configuration();
        if configuration.xbigint() {
            Self::Bigint
        } else if configuration.m() {
            Self::Integer
        } else {
            Self::Native
        }
    }
}

impl<S: BitsCommitmentScheme> NativeAdmission<S> {
    /// Checks the carried admission against the root application's own admission
    /// and installed profiles. A bare route places no requirement on a caller row.
    fn check_root(&self, context: &GroupContext<'_, S>) -> Result<(), JoinError> {
        let (advised, carried) = match self.package {
            CheckedPackage::Unadvised(row) => (false, row),
            CheckedPackage::Advised(row) => (true, Some(row)),
        };
        let row = context.admit_root_package(advised)?;
        if carried != row.as_ref().map(RegistrationDescriptor::digest) {
            return Err(chunk_error(0, AdviceError::Admission));
        }
        Ok(())
    }
}

impl<E> VerifiedInterval<E> {
    pub fn receipt(&self) -> &IntervalReceipt {
        &self.receipt
    }

    pub(super) fn into_upper(mut self) -> Self {
        self.receipt.kind = NodeKind::Upper;
        self
    }
}

impl VerifiedInterval<AuthenticatedNode> {
    pub(super) fn authenticated(receipt: IntervalReceipt) -> Self {
        Self {
            receipt,
            evidence: AuthenticatedNode,
        }
    }
}

impl<S: BitsCommitmentScheme> VerifiedInterval<NativeAdmission<S>> {
    /// Enters a recursive union, which attests no leaf admission.
    pub(super) fn into_node(self) -> VerifiedInterval<AuthenticatedNode> {
        VerifiedInterval::authenticated(self.receipt)
    }
}

#[cfg(test)]
impl<S: BitsCommitmentScheme> VerifiedInterval<NativeAdmission<S>> {
    pub(super) fn bare_for_test(receipt: IntervalReceipt) -> Self {
        Self {
            receipt,
            evidence: NativeAdmission {
                route: CheckedRoute::Native,
                package: CheckedPackage::Unadvised(None),
                scheme: PhantomData,
            },
        }
    }
}

impl<E: PartialEq> VerifiedInterval<E> {
    pub(super) fn append(&mut self, child: &Self) -> Result<(), JoinError> {
        if self.evidence != child.evidence {
            return Err(JoinError::Shape);
        }
        let result = &mut self.receipt;
        let next = &child.receipt;
        if result.context != next.context
            || result.end != next.start
            || result.start >= result.end
            || next.start >= next.end
        {
            return Err(JoinError::Shape);
        }
        match (&result.right, &next.left) {
            (Port::Interior(left), Port::Interior(right)) if left == right => {}
            (Port::Genesis { .. } | Port::Completion { .. } | Port::Interior(_), _) => {
                return Err(JoinError::Seam {
                    cut: next.start as usize,
                });
            }
        }
        result.end = next.end;
        result.right = next.right.clone();
        result.kind = NodeKind::Upper;
        Ok(())
    }
}

/// A group and the trusted context under which its children and cuts are checked.
/// The incoming predecessor remains a witness until a receipt join matches its full port.
pub struct GroupRequest<'a, S: BitsCommitmentScheme, G> {
    pub context: &'a GroupContext<'a, S>,
    pub group: G,
}

/// One pinned successor whose incoming certificate is borrowed from the packet.
pub struct PinnedSuccessor<'a, 'wire, S: BitsCommitmentScheme> {
    pub start: u32,
    pub chunk: &'a AdmittedChunk<'a, 'wire, S>,
    pub incoming: Incoming<'a, SnapshotCertificateBytes<'a>>,
}

/// Observation points for native/guest row census.
#[derive(Clone, Copy)]
pub enum GroupPhase {
    Prepare,
    Chunk { index: u32 },
    Certificate { cut: u32 },
    Between { index: u32 },
    Export,
}

impl<S: BitsCommitmentScheme, G> CompositionRequest for GroupRequest<'_, S, G>
where
    Self: Sealed,
{
    type Verified = VerifiedInterval<NativeAdmission<S>>;
    type Event<'a> = GroupPhase;
}

impl<S: BitsCommitmentScheme> Sealed for GroupRequest<'_, S, Group<'_>> {
    type Events = GroupEvent;

    #[inline]
    fn run(
        self,
        observe: impl Observer<Self::Events>,
    ) -> Result<<Self as CompositionRequest>::Verified, JoinError> {
        let group = self.group;
        let _ = self.context.check_group(
            group.start,
            group.chunks.len(),
            group.certificates.len(),
            group.incoming.is_some(),
        )?;
        let chunks = group
            .chunks
            .iter()
            .enumerate()
            .map(|(offset, chunk)| {
                let (header, checked) = admit(
                    &chunk.proof,
                    self.context.preprocessing,
                    &chunk.statement,
                    self.context.policy,
                    None,
                )
                .map_err(|e| chunk_error(group.start as usize + offset, e))?;
                Ok(AdmittedChunk { header, checked })
            })
            .collect::<Result<Vec<_>, JoinError>>()?;
        verify_components(
            self.context,
            group.start,
            &chunks,
            group.certificates,
            group.incoming.map(Incoming::into_opening),
            observe,
        )
    }
}

impl<S: BitsCommitmentScheme> Sealed for GroupRequest<'_, S, PinnedGroup<'_, '_, S>> {
    type Events = GroupEvent;

    #[inline]
    fn run(
        self,
        observe: impl Observer<Self::Events>,
    ) -> Result<<Self as CompositionRequest>::Verified, JoinError> {
        let group = self.group;
        verify_components(
            self.context,
            group.start,
            group.chunks,
            group.certificates,
            group.incoming.map(Incoming::into_opening),
            observe,
        )
    }
}

impl<S: BitsCommitmentScheme> Sealed for GroupRequest<'_, S, PinnedSuccessor<'_, '_, S>> {
    type Events = GroupEvent;

    #[inline]
    fn run(
        self,
        observe: impl Observer<Self::Events>,
    ) -> Result<<Self as CompositionRequest>::Verified, JoinError> {
        let group = self.group;
        verify_components(
            self.context,
            group.start,
            std::slice::from_ref(group.chunk),
            &[],
            Some(Incoming {
                port: group.incoming.port,
                certificate: group.incoming.certificate,
            }),
            observe,
        )
    }
}

/// An immutable body paired with the inputs that admitted its header.
pub struct AdmittedChunk<'a, 'wire, S: BitsCommitmentScheme> {
    header: Header<'wire>,
    checked: CheckedInputs<'a, S>,
}

impl<'a, 'wire, S: BitsCommitmentScheme> AdmittedChunk<'a, 'wire, S> {
    pub fn pinned(
        bytes: &'wire [u8],
        preprocessing: &'a VerifierPreprocessing<S>,
        statement: &'a Statement,
        common: &CheckedAdvisedExecution,
        recipe: Option<PinnedIntegerRecipe>,
    ) -> Result<Self, BinaryJoltVerifierError> {
        let (header, checked) = admit_request(
            bytes,
            preprocessing,
            statement,
            AdvicePolicy::Require,
            Some(common),
            StreamAdmission::Chunk(recipe),
        )?;
        Ok(Self { header, checked })
    }

    pub fn header(&self) -> &Header<'wire> {
        &self.header
    }

    pub fn checked(&self) -> &CheckedInputs<'a, S> {
        &self.checked
    }

    #[cfg(feature = "test-utils")]
    pub fn pinned_recipe(&self) -> Result<PinnedIntegerRecipe, BinaryJoltVerifierError> {
        let row = self
            .checked
            .admitted_registration()
            .ok_or(DomainError::NotAdmitted)?;
        PinnedIntegerRecipe::from_admitted(&self.checked, &self.header, row)
    }

    pub fn has_arithmetic(&self) -> bool {
        self.header.counts().is_some()
    }

    fn metadata(&self) -> ChunkHeader<'_, '_> {
        chunk_header(self.checked.statement(), &self.header)
    }
}

fn verify_components<S: BitsCommitmentScheme>(
    context: &GroupContext<'_, S>,
    start: u32,
    chunks: &[AdmittedChunk<'_, '_, S>],
    certificates: &[SnapshotCertificate],
    incoming: Option<Incoming<'_, SnapshotCertificateBytes<'_>>>,
    mut observe: impl Observer<GroupEvent>,
) -> Result<VerifiedInterval<NativeAdmission<S>>, JoinError> {
    observe.observe(GroupPhase::Prepare);
    let end = context.check_group(start, chunks.len(), certificates.len(), incoming.is_some())?;
    let first = chunks.first().ok_or(JoinError::Shape)?;
    let first_header = first.metadata();
    if first_header.log_T != context.genesis_log_T
        || (start == 0 && first_header.log_K_ram != context.genesis_log_ram)
    {
        return Err(JoinError::Genesis);
    }
    let mut census = DirectoryCensus::for_interval(
        context.preprocessing,
        context.execution,
        context.chunk_count as usize,
        start as usize,
        context.genesis_log_ram,
        first_header,
        context.policy,
    );
    let row = package_row(
        context.preprocessing,
        first.checked.statement(),
        first.header.advice().is_some(),
        Some(first_header.log_T),
        context.execution.n_max,
        start as usize,
    )?;
    let row = row.as_ref();
    for (offset, chunk) in chunks.iter().enumerate() {
        let index = start as usize + offset;
        if !std::ptr::eq(chunk.checked.preprocessing(), context.preprocessing) {
            return Err(JoinError::SharedStatement { chunk: index });
        }
        let retained = chunk
            .checked
            .admitted_registration()
            .ok_or_else(|| chunk_error(index, DomainError::NotAdmitted))?;
        check_row_digest(row, retained.digest(), "statement registration")
            .map_err(|error| chunk_error(index, error))?;
        census.scan(context.preprocessing, index, chunk.metadata(), row);
    }
    census.finish()?;
    let parameter_set = first.header.parameter_set();
    let common = advised_execution(
        context.preprocessing,
        context.execution,
        context.chunk_count == 1,
        (context.genesis_log_T, context.genesis_log_ram),
        parameter_set,
        first
            .header
            .advice()
            .map(|binding| (binding.identity.clone(), binding.digest)),
        row,
    )?;
    let package = match (common.is_some(), row) {
        (false, row) => CheckedPackage::Unadvised(row.map(RegistrationDescriptor::digest)),
        (true, Some(row)) => CheckedPackage::Advised(row.digest()),
        (true, None) => return Err(chunk_error(start as usize, DomainError::NotAdmitted)),
    };
    let key = CutKey::new(context.preprocessing, parameter_set);
    let mut previous = None;
    let mut route = None;
    let mut scratch = MerkleScratch::default();
    for (offset, chunk) in chunks.iter().enumerate() {
        let index = start as usize + offset;
        let index_word = u32::try_from(index).map_err(|_| JoinError::Shape)?;
        observe.observe(GroupPhase::Chunk { index: index_word });
        let (_, verified) = verify_stream::<S, BinaryJoltVerifierTranscript<'static>>(
            &chunk.checked,
            &chunk.header,
            common.as_ref(),
            &mut scratch,
        )
        .map_err(|error| chunk_error(index, error))?;
        let chunk_route = CheckedRoute::of(&chunk.checked);
        if offset == 0 {
            // A supplied plan is Single-only, so later chunks share the first route.
            route = Some(chunk_route);
            if let Some(incoming) = &incoming {
                observe.observe(GroupPhase::Certificate { cut: start });
                incoming.verify(
                    context,
                    first_header,
                    &verified,
                    &key,
                    start,
                    (row, &mut scratch),
                )?;
            }
        } else if let Some(left) = previous.as_ref() {
            let certificate = certificates.get(offset - 1).ok_or(JoinError::Shape)?;
            observe.observe(GroupPhase::Certificate { cut: index_word });
            key.verify(
                index,
                left,
                &verified,
                SnapshotCertificateBytes::new(&certificate.opening),
            )?;
        }
        observe.observe(GroupPhase::Between { index: index_word });
        previous = Some(verified);
    }
    observe.observe(GroupPhase::Export);
    let last = chunks.last().ok_or(JoinError::Shape)?;
    let right = context.output_port(
        last.metadata(),
        last.header.final_pc(),
        previous.as_ref().ok_or(JoinError::Shape)?,
        end,
    )?;
    let receipt = IntervalReceipt {
        context: context.canonical_context(parameter_set, common.as_ref())?,
        start,
        end,
        kind: NodeKind::Group,
        left: match incoming {
            Some(incoming) => Port::Interior(Box::new(incoming.port.clone())),
            None => Port::Genesis {
                entry_pc: context.preprocessing.program().metadata().entry_pc,
            },
        },
        right,
    };
    // The same canonical validator protects native exports and the wire decoder.
    IntervalReceipt::validate_ports(receipt.start, receipt.end, &receipt.left, &receipt.right)?;
    Ok(VerifiedInterval {
        receipt,
        evidence: NativeAdmission {
            route: route.ok_or(JoinError::Shape)?,
            package,
            scheme: PhantomData,
        },
    })
}

impl<S: BitsCommitmentScheme> GroupContext<'_, S> {
    /// The flat join's execution preconditions, including a genesis statement
    /// without a continuation block.
    fn check_execution(&self) -> Result<(), JoinError> {
        let count = usize::try_from(self.chunk_count).map_err(|_| JoinError::Shape)?;
        preconditions(
            self.execution,
            count,
            count.checked_sub(1).ok_or(JoinError::Shape)?,
        )
    }

    fn check_group(
        &self,
        start: u32,
        length: usize,
        certificates: usize,
        has_incoming: bool,
    ) -> Result<u32, JoinError> {
        self.check_execution()?;
        let length_word = u32::try_from(length).map_err(|_| JoinError::Shape)?;
        let end = start.checked_add(length_word).ok_or(JoinError::Shape)?;
        if length == 0
            || end > self.chunk_count
            || certificates != length - 1
            || has_incoming != (start != 0)
        {
            return Err(JoinError::Shape);
        }
        Ok(end)
    }

    /// The complete known-L execution with no unresolved exterior link, under this
    /// application's base context. Returns the context tail after the base frame.
    pub(super) fn check_root_receipt<'r>(
        &self,
        receipt: &'r IntervalReceipt,
    ) -> Result<&'r [u8], JoinError> {
        self.check_execution()?;
        if receipt.start != 0
            || receipt.end != self.chunk_count
            || receipt.left
                != (Port::Genesis {
                    entry_pc: self.preprocessing.program().metadata().entry_pc,
                })
        {
            return Err(JoinError::Shape);
        }
        let tail = self.check_root_base(&receipt.context)?;
        match receipt.right {
            Port::Completion { final_pc } => check_halt(self.expected_halt_pc, final_pc)?,
            Port::Genesis { .. } | Port::Interior(_) => return Err(JoinError::Shape),
        }
        Ok(tail)
    }

    fn output_port(
        &self,
        header: ChunkHeader<'_, '_>,
        final_pc: u64,
        verified: &VerifiedChunk,
        end: u32,
    ) -> Result<Port, JoinError> {
        if end == self.chunk_count {
            check_halt(self.expected_halt_pc, final_pc)?;
            return Ok(Port::Completion { final_pc });
        }
        let block = header
            .statement
            .continuation
            .as_ref()
            .ok_or(JoinError::Shape)?;
        let port = InteriorPort {
            pc: block.pc_out().ok_or(JoinError::Shape)?,
            registers: block.r_out().ok_or(JoinError::Shape)?.to_vec(),
            predecessor: PredecessorPort {
                index: block.index(),
                role: block.role(),
                log_ram: header.log_K_ram,
                request: verified.request_out().ok_or(JoinError::Shape)?.clone(),
                seal: verified.seal().ok_or(JoinError::Shape)?,
            },
        };
        port.validate(end)?;
        Ok(Port::Interior(Box::new(port)))
    }
}

impl<'a> Incoming<'a> {
    fn into_opening(self) -> Incoming<'a, SnapshotCertificateBytes<'a>> {
        Incoming {
            port: self.port,
            certificate: SnapshotCertificateBytes::new(&self.certificate.opening),
        }
    }
}

impl Incoming<'_, SnapshotCertificateBytes<'_>> {
    fn verify<S: BitsCommitmentScheme>(
        &self,
        context: &GroupContext<'_, S>,
        first: ChunkHeader<'_, '_>,
        verified: &VerifiedChunk,
        key: &CutKey,
        start: u32,
        (row, scratch): (Option<&RegistrationDescriptor>, &mut MerkleScratch),
    ) -> Result<(), JoinError> {
        self.port.validate(start)?;
        let predecessor = &self.port.predecessor;
        let configuration = context
            .preprocessing
            .program()
            .metadata()
            .profile
            .configuration();
        if self.port.registers.len() != configuration.register_count() {
            return Err(JoinError::Shape);
        }
        context
            .preprocessing
            .admit_continuation_with_registration(
                first.log_T.get(),
                predecessor.log_ram,
                context.execution.n_max,
                row,
            )
            .map_err(|_| JoinError::UncertifiedProfile)?;
        check_boundary(
            start as usize,
            self.port.pc,
            &self.port.registers,
            &predecessor.request.snapshot,
            predecessor.log_ram,
            first.statement,
            first.log_K_ram,
        )?;
        key.verify_requests(
            start as usize,
            &predecessor.request,
            verified.request_in().ok_or(JoinError::Shape)?,
            &[predecessor.seal, verified.seal().ok_or(JoinError::Shape)?],
            self.certificate,
            scratch,
        )
    }
}

/// Native U relation. Full canonical ports authenticate the predecessor request
/// used by the successor's incoming certificate without another certificate check.
pub fn join_receipts<S: BitsCommitmentScheme>(
    children: &[VerifiedInterval<NativeAdmission<S>>],
) -> Result<VerifiedInterval<NativeAdmission<S>>, JoinError> {
    let first = children.first().ok_or(JoinError::Shape)?;
    let mut result = first.clone();
    for child in children.iter().skip(1) {
        result.append(child)?;
    }
    Ok(result)
}

/// Requires the complete known-L execution and no unresolved exterior link, then
/// checks the group's carried admission under this application.
pub fn check_root<S: BitsCommitmentScheme>(
    context: &GroupContext<'_, S>,
    root: &VerifiedInterval<NativeAdmission<S>>,
) -> Result<(), JoinError> {
    // The carried package replaces the advice tail that a recursive root parses.
    context.check_root_receipt(root.receipt()).map(drop)?;
    root.evidence.check_root(context)
}
