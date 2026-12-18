//! Composition of verified execution proofs and continuation intervals.

use crate::format::FormatError;
use binary_jolt_arith::TraceExponentError;
use sealed::{Observer, Sealed};
use thiserror::Error;

mod bytes;
mod census;
pub mod group;
mod policy;
#[cfg(test)]
mod tests;
pub mod union;
pub use bytes::{ChunkBytes, FlatBytes, VerifiedJoinEvent};
pub use policy::FlatDecoded;

pub(crate) const MAX_EXECUTION_CHUNKS: u32 = 1 << 20;

/// Checks that a chunk index and its declared limit fit the execution horizon.
pub fn chunk_index_in_horizon(index: u32, n_max: u32) -> bool {
    index < n_max && n_max <= MAX_EXECUTION_CHUNKS
}

use crate::{
    admission::descriptor::DomainError, error::BinaryJoltVerifierError, snapshot::SnapshotError,
    statement::Statement,
};

/// Genesis statement and the deployment's maximum number of chunk proofs.
#[derive(Clone)]
pub struct ExecutionStatement {
    pub statement: Statement,
    pub n_max: u32,
}

/// A statement accompanies its proof because chunk endpoints are public inputs.
pub struct ChunkProof {
    pub statement: Statement,
    pub proof: Vec<u8>,
}

#[derive(Debug, Error)]
pub enum JoinError {
    #[error(transparent)]
    Format(#[from] FormatError),
    #[error("terminal PC {actual:#x} differs from the caller's trusted halt PC {expected:#x}")]
    HaltPc { expected: u64, actual: u64 },
    #[error("execution shape or chunk count is invalid")]
    Shape,
    #[error("no certified continuation profile admits this execution")]
    UncertifiedProfile,
    #[error("chunk {chunk} differs from the execution statement")]
    SharedStatement { chunk: usize },
    #[error("the first chunk does not begin at the execution entry PC")]
    Genesis,
    #[error("chunk {chunk} has the wrong role or index")]
    Index { chunk: usize },
    #[error("state differs across cut {cut}: PC, registers or snapshot n, root or samples")]
    Seam { cut: usize },
    #[error("snapshot geometry is invalid at cut {cut}")]
    SnapshotSize { cut: usize },
    #[error("chunk {chunk} failed verification: {source}")]
    Chunk {
        chunk: usize,
        #[source]
        source: Box<BinaryJoltVerifierError>,
    },
    #[error("certificate at cut {cut} failed verification: {source}")]
    Certificate {
        cut: usize,
        #[source]
        source: SnapshotError,
    },
    #[error("recursive node is not a successful Single execution")]
    NodeStatement,
    #[error("recursive node output is not a canonical successful receipt")]
    NodeOutput,
    #[error("recursive node key differs from the required program key")]
    NodeKey,
    #[error("recursive node context differs from the required execution context")]
    NodeContext,
    #[error("the application registration is not admitted: {0}")]
    Registration(#[source] DomainError),
    #[error(transparent)]
    TraceExponentTooLarge(#[from] TraceExponentError),
}

/// A verifier-defined composition request and the result it authenticates.
pub trait CompositionRequest: Sealed {
    type Verified;
    type Event<'a>;
}

/// Observes no events and skips measurement work.
pub struct NoObserver;

/// Verifies a flat execution, group or root using its request's admission checks.
#[inline]
pub fn compose<R: CompositionRequest>(
    request: R,
    observer: impl Observer<R::Events>,
) -> Result<R::Verified, JoinError> {
    request.run(observer)
}

mod sealed {
    use super::{group::GroupPhase, CompositionRequest, JoinError, NoObserver, VerifiedJoinEvent};

    pub trait EventTarget {
        type Event<'a>;
    }

    pub struct NoEvent;
    impl EventTarget for NoEvent {
        type Event<'a> = ();
    }

    pub struct GroupEvent;
    impl EventTarget for GroupEvent {
        type Event<'a> = GroupPhase;
    }

    pub struct BytesEvent;
    impl EventTarget for BytesEvent {
        type Event<'a> = VerifiedJoinEvent<'a>;
    }

    pub trait Sealed: Sized {
        type Events: EventTarget;

        fn run(self, observer: impl Observer<Self::Events>) -> Result<Self::Verified, JoinError>
        where
            Self: CompositionRequest;
    }

    pub trait Observer<E: EventTarget> {
        fn enabled(&self) -> bool {
            true
        }
        fn observe(&mut self, event: E::Event<'_>);
    }

    impl<E: EventTarget> Observer<E> for NoObserver {
        fn enabled(&self) -> bool {
            false
        }

        fn observe(&mut self, _: E::Event<'_>) {}
    }

    impl<E: EventTarget, F: for<'a> FnMut(E::Event<'a>)> Observer<E> for F {
        fn observe(&mut self, event: E::Event<'_>) {
            self(event);
        }
    }
}
