//! Structural graph declarations for a cut. A proof generation belongs to
//! the invocation header, never to the captured allocation binding.

use std::collections::{HashMap, HashSet};

use binary_jolt_verifier::{continuation::Role, hash_suite::HashSuite};
use thiserror::Error;

pub(crate) mod joint;
pub(crate) mod windows;
use joint::Joint;
use windows::Windows;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Id {
    pub op: &'static str,
    pub occurrence: u16,
}

impl Id {
    pub const WEIGHTS_CLEAR: Self = Self::new("bytecode.weights_clear", 0);

    pub const fn new(op: &'static str, occurrence: u16) -> Self {
        Self { op, occurrence }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Error)]
pub(crate) enum Error {
    #[error("unsupported grid parameters")]
    Shape,
    #[error("missing, repeated or out-of-order graph operation {0:?}")]
    Operation(Id),
    #[error("capture binding or physical launch tree changed")]
    Mismatch,
    #[error("cut has {0} CUDA submissions")]
    Enqueues(usize),
    #[error("cut exceeds the reserved grid count")]
    Kernels,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct CaptureKey {
    pub device: u32,
    pub context: usize,
    pub program: [u8; 32],
    pub key: [u8; 32],
    pub suite: HashSuite,
    pub route: u32,
    pub parameters: [u8; 32],
    pub version: u32,
    pub launch_abi: u32,
    pub layout_generation: u64,
    pub schedule: [u8; 32],
    /// Stable addresses and byte capacities in lease order.
    pub bindings: Vec<(u64, u64)>,
    pub slots: Vec<u8>,
    /// Level and corner bounds in schedule order.
    pub levels: Vec<(u32, u32)>,
    pub presence: u64,
    pub slices: Vec<u64>,
    pub ticks: Vec<u64>,
    pub degrees: Vec<u32>,
    pub windows: Option<Windows>,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Kind {
    Kernel,
    JointKernel,
    Interpret,
    Copy,
    Memset,
    Event,
    Diagnostic,
    Child(Vec<Node>),
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Node {
    pub id: Id,
    pub owner: &'static str,
    pub after: Vec<Id>,
    pub kind: Kind,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum Launch {
    Captured,
    Uncaptured,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Submission {
    pub stream: u64,
    pub kind: Launch,
    pub nodes: Vec<Node>,
}

/// The topology and operation order are part of cache identity. Child graphs
/// are embedded at their call sites, including repeated invocations.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Manifest {
    pub key: CaptureKey,
    pub submissions: Vec<Submission>,
}

#[derive(Default, Debug, Eq, PartialEq)]
pub(crate) struct Totals {
    pub api_calls: usize,
    pub joint: Vec<Id>,
    pub submissions: usize,
    pub kernels: usize,
    pub interpreters: usize,
    pub copies: usize,
    pub memsets: usize,
    pub events: usize,
    pub diagnostics: usize,
    pub children: usize,
}

#[derive(Default)]
struct Dependencies(HashMap<Id, Vec<Id>>);

impl Dependencies {
    fn require(&self, before: Id, after: Id) -> Result<(), Error> {
        let mut todo = vec![after];
        let mut visited = HashSet::new();
        while let Some(id) = todo.pop() {
            if id == before {
                return Ok(());
            }
            if visited.insert(id) {
                todo.extend(self.0.get(&id).ok_or(Error::Operation(id))?);
            }
        }
        Err(Error::Operation(after))
    }
}

impl Totals {
    fn visit(
        &mut self,
        nodes: &[Node],
        deps: &mut Dependencies,
        incoming: &[Id],
    ) -> Result<(), Error> {
        if nodes.is_empty() {
            return Err(Error::Shape);
        }
        for node in nodes {
            node.id.check_kind(&node.kind)?;
            let mut edges = HashSet::new();
            if node.owner.is_empty()
                || node.id.op.is_empty()
                || node
                    .after
                    .iter()
                    .any(|id| !deps.0.contains_key(id) || !edges.insert(id))
            {
                return Err(Error::Operation(node.id));
            }
            // Only explicit edges order siblings. The previous stream launch
            // and dependencies of a child call precede every entry in that graph.
            let mut parents = node.after.clone();
            parents.extend_from_slice(incoming);
            match &node.kind {
                Kind::Kernel => self.kernels += 1,
                Kind::JointKernel => {
                    self.joint.push(node.id);
                    self.kernels += 1;
                }
                Kind::Interpret => {
                    self.interpreters += 1;
                    self.kernels += 1;
                }
                Kind::Copy => self.copies += 1,
                Kind::Memset => self.memsets += 1,
                Kind::Event => self.events += 1,
                Kind::Diagnostic => self.diagnostics += 1,
                Kind::Child(children) => {
                    self.children += 1;
                    self.visit(children, deps, &parents)?;
                    parents = children.iter().map(|n| n.id).collect();
                }
            }
            if deps.0.insert(node.id, parents).is_some() {
                return Err(Error::Operation(node.id));
            }
        }
        Ok(())
    }
}

impl Manifest {
    /// Receipts include every enqueue, even uncaptured producer and worker
    /// calls. A predicated grid still contributes one physical kernel.
    pub fn verify(
        &self,
        actual: &Self,
        budget: Budget,
        api_calls: usize,
        joint: Option<(Joint, &[u16])>,
    ) -> Result<Totals, Error> {
        let submissions = actual.submissions.len();
        if submissions >= 100 || submissions > budget.submissions {
            return Err(Error::Enqueues(submissions));
        }
        if self != actual {
            return Err(Error::Mismatch);
        }
        if submissions == 0
            || api_calls < submissions
            || self.key.bindings.is_empty()
            || self
                .key
                .bindings
                .iter()
                .any(|&(base, bytes)| base == 0 || bytes == 0 || base.checked_add(bytes).is_none())
        {
            return Err(Error::Shape);
        }
        let mut totals = Totals {
            api_calls,
            submissions,
            ..Totals::default()
        };
        let mut deps = Dependencies::default();
        let mut streams = HashMap::<u64, Vec<Id>>::new();
        for launch in &self.submissions {
            if launch.kind == Launch::Uncaptured
                && (launch.nodes.len() != 1 || matches!(launch.nodes[0].kind, Kind::Child(_)))
            {
                return Err(Error::Shape);
            }
            let prior = streams.entry(launch.stream).or_default();
            totals.visit(&launch.nodes, &mut deps, prior)?;
            *prior = launch.nodes.iter().map(|n| n.id).collect();
        }
        if let Some((joint, hosted)) = joint {
            if self.key.windows.as_ref() != Some(&joint.windows(hosted)?) {
                return Err(Error::Mismatch);
            }
            joint.verify(&totals.joint)?;
            joint.check_edges(&totals.joint, &deps)?;
        } else if !totals.joint.is_empty()
            || deps.0.contains_key(&Id::WEIGHTS_CLEAR)
            || self.key.windows.is_some()
        {
            return Err(Error::Shape);
        }
        if totals.kernels > budget.kernels {
            return Err(Error::Kernels);
        }
        Ok(totals)
    }
}

impl Error {
    pub fn launch_flags(&self) -> (bool, bool) {
        (
            matches!(self, Self::Enqueues(n) if *n > 200),
            matches!(self, Self::Enqueues(n) if *n > 1000),
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    pub kernels: usize,
    pub submissions: usize,
}

const COMMON: usize = 4 + 40 + 110 + 128 + 268 + 45 + 528 + 32;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Front {
    Shared { layers: u8, lone: u8 },
    Keccak,
    Arithmetic,
}

impl Front {
    fn common(self) -> Result<usize, Error> {
        let slots = match self {
            Self::Shared { layers, lone } if layers <= 6 => {
                1664 + usize::from(layers) + 180 * usize::from(lone)
            }
            Self::Shared { .. } => return Err(Error::Shape),
            Self::Keccak => 140,
            Self::Arithmetic => 2604,
        };
        Ok(COMMON + slots)
    }
}

impl Budget {
    pub fn advised(role: Role, front: Front) -> Result<Self, Error> {
        let advice = usize::from(!role.has_input());
        let outgoing = usize::from(role.has_output());
        let worker = usize::from(role.has_input());
        let seal = usize::from(role != Role::Single);
        let compute = 1 + 3 * advice + 2 * outgoing + worker;
        let transfers = 1 + usize::from(advice + outgoing > 0) + 2 * worker;
        Ok(Self {
            kernels: front.common()? + 4 + 370 * advice + 26 * outgoing + 260 * worker + seal,
            submissions: 30 + compute + transfers,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Control {
    Eth,
    Sha2,
    DenseM,
    MixedM,
    Counting,
}

impl Control {
    pub const ALL: [Self; 5] = [
        Self::Eth,
        Self::Sha2,
        Self::DenseM,
        Self::MixedM,
        Self::Counting,
    ];

    pub fn retained(self) -> Budget {
        let front: usize = match self {
            Self::Eth => 2409,
            Self::DenseM => 2477,
            Self::MixedM => 2461,
            Self::Sha2 | Self::Counting => 0,
        };
        // Six M launches are already in placement. Retained controls skip
        // all regeneration and use their actual fused reduction lengths.
        Budget {
            kernels: COMMON + front.saturating_sub(6) - 8 - 128 + if front == 0 { 61 } else { 127 },
            submissions: 31,
        }
    }
}
