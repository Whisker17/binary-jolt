//! Verifies recursive Single proofs and joins their authenticated intervals.

mod input;
mod output;
#[cfg(test)]
mod tests;

pub use input::{GroupInput, NodePublicInput, MAX_NODE_PUBLIC_INPUT_BYTES};
pub use output::{
    decode_output, decode_output_for_verification, encode_output, NODE_FINISHED, NODE_OUTPUT_BYTES,
    NODE_PHASE_WORD, NODE_RECEIPT_LENGTH_WORD, NODE_RECEIPT_WORD, NODE_SUCCESS,
};

use super::{
    census::chunk_error,
    group::{
        context::{node_keys, recursive_keys},
        AuthenticatedNode, ContextKeys, GroupContext, IntervalReceipt, NativeAdmission, NodeKind,
        VerifiedInterval,
    },
    sealed::{NoEvent, Observer, Sealed},
    CompositionRequest, JoinError,
};
use crate::{
    commitment::BitsCommitmentScheme,
    preprocessing::VerifierPreprocessing,
    statement::Statement,
    verifier::{verify as verify_execution, VerifyRequest},
};

/// Program keys in the order recorded in the execution context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecursiveKeys {
    pub group: [u8; 32],
    pub upper: [u8; 32],
}

impl RecursiveKeys {
    pub fn as_array(self) -> [[u8; 32]; 2] {
        [self.group, self.upper]
    }
}

/// A child statement and proof. The receipt is the statement's public output.
pub struct NodeProof<'a, S: BitsCommitmentScheme> {
    pub preprocessing: &'a VerifierPreprocessing<S>,
    pub statement: &'a Statement,
    pub proof: &'a [u8],
}

/// A framed receipt and the statement whose proof must authenticate it.
pub struct CheckedNodeReceipt<'a> {
    statement: &'a Statement,
    receipt: IntervalReceipt,
}

impl<'a> CheckedNodeReceipt<'a> {
    pub fn for_frame(statement: &'a Statement, kind: NodeKind) -> Result<Self, JoinError> {
        let receipt = decode_output_for_verification(&statement.device.outputs)?;
        if receipt.kind != kind {
            return Err(JoinError::NodeOutput);
        }
        Ok(Self { statement, receipt })
    }
}

pub const NODE_TRACE_MAX_LOG: u8 = 26;
const NODE_ROWS: usize = 1 << NODE_TRACE_MAX_LOG;

// The corpus uses up to 4.71M rows for a chunk child and 1.7M outside child
// phases. A scoped ETH recursive child used 13.5M rows to verify and 4.8M to
// decode, and a sibling of an admitted shape decodes in about 0.4M rows. Round
// up each cost and reserve 2^22 rows for setup, padding and the first child's
// decode. Measure both caps on the final guest.
const STARTUP_ROWS: usize = 1 << 22;
const CHUNK_CHILD_ROWS: usize = 5_000_000;
const NODE_CHILD_ROWS: usize = 15_000_000;
pub const MAX_CHUNK_CHILDREN: usize = (NODE_ROWS - STARTUP_ROWS) / CHUNK_CHILD_ROWS;
pub const MAX_NODE_CHILDREN: usize = (NODE_ROWS - STARTUP_ROWS) / NODE_CHILD_ROWS;
pub(crate) const MAX_CHILDREN: usize = if MAX_CHUNK_CHILDREN > MAX_NODE_CHILDREN {
    MAX_CHUNK_CHILDREN
} else {
    MAX_NODE_CHILDREN
};

pub const NODE_ADVICE_BYTES: usize = 1 << 23;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChildKind {
    Base,
    Recursive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeChildren {
    kind: ChildKind,
    count: usize,
}

impl NodeChildren {
    pub fn new(kind: ChildKind, count: usize) -> Result<Self, JoinError> {
        let bounds = match kind {
            ChildKind::Base => 1..=MAX_CHUNK_CHILDREN,
            ChildKind::Recursive => 2..=MAX_NODE_CHILDREN,
        };
        if !bounds.contains(&count) {
            return Err(JoinError::Shape);
        }
        Ok(Self { kind, count })
    }

    pub const fn get(self) -> usize {
        self.count
    }

    pub const fn kind(self) -> ChildKind {
        self.kind
    }
}

/// Program identities bound by the application at root verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeKeys {
    pub base: [u8; 32],
    pub node: [u8; 32],
}

#[derive(Clone, Copy)]
pub struct NodeContext<'a> {
    bytes: &'a [u8],
    keys: NodeKeys,
}

impl<'a> NodeContext<'a> {
    pub fn from_bytes(bytes: &'a [u8]) -> Result<Self, JoinError> {
        if bytes.len() > NODE_OUTPUT_BYTES {
            return Err(JoinError::NodeContext);
        }
        let [base, node] = node_keys(bytes)?;
        Ok(Self {
            bytes,
            keys: NodeKeys { base, node },
        })
    }

    pub fn keys(&self) -> NodeKeys {
        self.keys
    }

    /// Starts a join with the previously admitted child count.
    pub fn join(self, children: NodeChildren) -> NodeJoin<'a> {
        NodeJoin {
            context: self,
            intervals: Intervals::default(),
            children,
        }
    }

    /// Verifies a node child using the context's recursive program key.
    pub fn verify_child<S: BitsCommitmentScheme>(
        &self,
        node: NodeProof<'_, S>,
        on_decoded: impl FnOnce(),
    ) -> Result<VerifiedInterval<AuthenticatedNode>, JoinError> {
        self.verify_indexed_child(node, 0, None, on_decoded)
    }

    fn verify_indexed_child<S: BitsCommitmentScheme>(
        &self,
        node: NodeProof<'_, S>,
        index: usize,
        receipt: Option<IntervalReceipt>,
        on_decoded: impl FnOnce(),
    ) -> Result<VerifiedInterval<AuthenticatedNode>, JoinError> {
        verify_indexed_child(
            self.bytes,
            node,
            index,
            receipt,
            on_decoded,
            |preprocessing, statement, kind| {
                if kind != NodeKind::Upper {
                    return Err(JoinError::NodeStatement);
                }
                if preprocessing.key().map(|key| key.digest()) != Some(&self.keys.node) {
                    return Err(JoinError::NodeKey);
                }
                read_node_input(statement, self.bytes)
            },
        )
    }
}

fn read_node_input(statement: &Statement, context: &[u8]) -> Result<u64, JoinError> {
    let input = NodePublicInput::parse(&statement.device.inputs)?;
    if input.context != context {
        return Err(JoinError::NodeContext);
    }
    Ok(input.advice_bytes)
}

fn verify_indexed_child<S: BitsCommitmentScheme>(
    context: &[u8],
    node: NodeProof<'_, S>,
    index: usize,
    receipt: Option<IntervalReceipt>,
    on_decoded: impl FnOnce(),
    admit: impl FnOnce(&VerifierPreprocessing<S>, &Statement, NodeKind) -> Result<u64, JoinError>,
) -> Result<VerifiedInterval<AuthenticatedNode>, JoinError> {
    let NodeProof {
        preprocessing,
        statement,
        proof,
    } = node;
    if statement.continuation.is_some()
        || statement.device.panic
        || !statement.device.trusted_advice.is_empty()
        || !statement.device.untrusted_advice.is_empty()
    {
        return Err(JoinError::NodeStatement);
    }
    let receipt = match receipt {
        Some(receipt) => receipt,
        None => decode_output_for_verification(&statement.device.outputs)?,
    };
    if receipt.context != context {
        return Err(JoinError::NodeContext);
    }
    let advice_bytes = admit(preprocessing, statement, receipt.kind)?;
    let verified_advice_bytes = verify_execution(
        VerifyRequest::required_bytes(preprocessing, statement, proof).on_decoded(on_decoded),
    )
    .map_err(|error| chunk_error(index, error))?;
    if verified_advice_bytes != advice_bytes {
        return Err(JoinError::NodeStatement);
    }
    Ok(VerifiedInterval::authenticated(receipt))
}

#[derive(Default)]
struct Intervals {
    interval: Option<VerifiedInterval<AuthenticatedNode>>,
    count: usize,
}

impl Intervals {
    fn push(&mut self, child: VerifiedInterval<AuthenticatedNode>) -> Result<(), JoinError> {
        let count = self.count.checked_add(1).ok_or(JoinError::Shape)?;
        if let Some(interval) = &mut self.interval {
            interval.append(&child)?;
        } else {
            self.interval = Some(child);
        }
        self.count = count;
        Ok(())
    }
}

pub struct NodeJoin<'a> {
    context: NodeContext<'a>,
    intervals: Intervals,
    children: NodeChildren,
}

/// One admitted base interval or a recursive child to authenticate.
pub enum NodeChild<'a, S: BitsCommitmentScheme, O = fn()> {
    Base(VerifiedInterval<NativeAdmission<S>>),
    Recursive {
        proof: NodeProof<'a, S>,
        on_decoded: O,
    },
}

impl NodeJoin<'_> {
    pub fn keys(&self) -> NodeKeys {
        self.context.keys
    }

    #[inline(always)]
    pub fn push<S: BitsCommitmentScheme>(
        &mut self,
        child: NodeChild<'_, S, impl FnOnce()>,
    ) -> Result<(), JoinError> {
        match child {
            NodeChild::Base(child) => self.push_base_interval(child),
            NodeChild::Recursive { proof, on_decoded } => {
                self.push_recursive_evidence(proof, None, on_decoded)
            }
        }
    }

    /// Authenticate a child using the receipt checked before loading its program key.
    pub fn push_checked_recursive<S: BitsCommitmentScheme>(
        &mut self,
        receipt: CheckedNodeReceipt<'_>,
        preprocessing: &VerifierPreprocessing<S>,
        proof: &[u8],
        on_decoded: impl FnOnce(),
    ) -> Result<(), JoinError> {
        self.push_recursive_evidence(
            NodeProof {
                preprocessing,
                statement: receipt.statement,
                proof,
            },
            Some(receipt.receipt),
            on_decoded,
        )
    }

    fn push_base_interval<S: BitsCommitmentScheme>(
        &mut self,
        child: VerifiedInterval<NativeAdmission<S>>,
    ) -> Result<(), JoinError> {
        self.check_child_slot(ChildKind::Base)?;
        if child.receipt().kind != NodeKind::Group || child.receipt().context != self.context.bytes
        {
            return Err(JoinError::NodeContext);
        }
        self.intervals.push(child.into_node())
    }

    fn push_recursive_evidence<S: BitsCommitmentScheme>(
        &mut self,
        node: NodeProof<'_, S>,
        receipt: Option<IntervalReceipt>,
        on_decoded: impl FnOnce(),
    ) -> Result<(), JoinError> {
        self.check_child_slot(ChildKind::Recursive)?;
        let child =
            self.context
                .verify_indexed_child(node, self.intervals.count, receipt, on_decoded)?;
        self.intervals.push(child)
    }

    fn check_child_slot(&self, kind: ChildKind) -> Result<(), JoinError> {
        if self.children.kind() != kind {
            return Err(JoinError::NodeStatement);
        }
        if self.intervals.count >= self.children.get() {
            return Err(JoinError::Shape);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<VerifiedInterval<AuthenticatedNode>, JoinError> {
        if self.intervals.count != self.children.get() {
            return Err(JoinError::Shape);
        }
        self.intervals
            .interval
            .map(VerifiedInterval::into_upper)
            .ok_or(JoinError::Shape)
    }
}

/// A complete recursive execution under independently trusted context and keys.
/// Use `RecursiveKeys` for a legacy root or the node program digest for a node root.
pub struct RootRequest<'a, S: BitsCommitmentScheme, K> {
    pub context: &'a GroupContext<'a, S>,
    pub expected_gamma: &'a [u8],
    pub keys: K,
    pub proof: NodeProof<'a, S>,
}

impl<S: BitsCommitmentScheme, K> CompositionRequest for RootRequest<'_, S, K>
where
    Self: Sealed,
{
    type Verified = VerifiedInterval<AuthenticatedNode>;
    type Event<'a> = ();
}

impl<S: BitsCommitmentScheme> Sealed for RootRequest<'_, S, RecursiveKeys> {
    type Events = NoEvent;

    fn run(
        self,
        _: impl Observer<Self::Events>,
    ) -> Result<<Self as CompositionRequest>::Verified, JoinError> {
        let Self {
            context,
            expected_gamma,
            keys,
            proof,
        } = self;
        if expected_gamma.len() > NODE_OUTPUT_BYTES {
            return Err(JoinError::NodeContext);
        }
        let [group, upper] = recursive_keys(expected_gamma)?;
        if [group, upper] != keys.as_array()
            || context.keys != ContextKeys::Legacy(&keys.as_array())
        {
            return Err(JoinError::NodeContext);
        }
        if proof.preprocessing.key().map(|key| key.digest()) != Some(&keys.upper) {
            return Err(JoinError::NodeKey);
        }
        let root = verify_indexed_child(
            expected_gamma,
            proof,
            0,
            None,
            || {},
            |_preprocessing, statement, kind| {
                if kind != NodeKind::Upper {
                    return Err(JoinError::NodeStatement);
                }
                read_node_input(statement, expected_gamma)
            },
        )?;
        check_root_context(context, root)
    }
}

impl<S: BitsCommitmentScheme> Sealed for RootRequest<'_, S, [u8; 32]> {
    type Events = NoEvent;

    fn run(
        self,
        _: impl Observer<Self::Events>,
    ) -> Result<<Self as CompositionRequest>::Verified, JoinError> {
        let Self {
            context,
            expected_gamma,
            keys,
            proof,
        } = self;
        let node = NodeContext::from_bytes(expected_gamma)?;
        if node.keys.node != keys || context.keys != ContextKeys::Node(&keys) {
            return Err(JoinError::NodeContext);
        }
        let root = node.verify_child(proof, || {})?;
        check_root_context(context, root)
    }
}

fn check_root_context<S: BitsCommitmentScheme>(
    context: &GroupContext<'_, S>,
    root: VerifiedInterval<AuthenticatedNode>,
) -> Result<VerifiedInterval<AuthenticatedNode>, JoinError> {
    let tail = context.check_root_receipt(root.receipt())?;
    context.check_node_context(tail)?;
    Ok(root)
}
