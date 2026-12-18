//! The merge tree over a block's chunks, and the queue that proves each node as soon as its
//! inputs exist. Nothing here depends on the node programs.

use std::{
    collections::VecDeque,
    error::Error,
    fmt::{Display, Formatter, Result as FmtResult},
    ops::Range,
};

use binary_jolt_verifier::join::union::{MAX_CHUNK_CHILDREN, MAX_NODE_CHILDREN};

use crate::{block_stream::CHUNK_CAP, PipelineResult};

/// A merge tree over chunk indices.
pub enum Tree {
    Chunk(usize),
    Merge(Vec<Tree>),
}

impl Tree {
    pub fn merge(left: Self, right: Self) -> Self {
        Self::Merge(vec![left, right])
    }

    /// Groups the nodes of each level into runs of `arity` adjacent nodes, level by level. A
    /// trailing run of one node moves up unchanged; a shorter trailing run becomes a smaller merge.
    #[cfg(test)]
    pub(crate) fn balanced(chunks: usize, arity: usize) -> Result<Self, PlanError> {
        check_chunks(chunks)?;
        if arity < 2 {
            return Err(PlanError::Arity(arity));
        }
        Self::balanced_leaves(chunks, arity)
    }

    fn balanced_leaves(leaves: usize, arity: usize) -> Result<Self, PlanError> {
        let mut level: Vec<_> = (0..leaves).map(Self::Chunk).collect();
        while level.len() > 1 {
            let next_len = level.len().div_ceil(arity);
            let mut nodes = level.into_iter().peekable();
            level = Vec::with_capacity(next_len);
            while nodes.peek().is_some() {
                let run: Vec<_> = nodes.by_ref().take(arity).collect();
                level.push(match <[Self; 1]>::try_from(run) {
                    Ok([node]) => node,
                    Err(run) => Self::Merge(run),
                });
            }
        }
        level.pop().ok_or(PlanError::Shape)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PlanError {
    Chunks(usize),
    #[cfg(test)]
    Arity(usize),
    /// A merge with fewer than two children, children over non-adjacent intervals, or a root
    /// that does not cover every chunk in order.
    Shape,
    /// A leaf queued twice or outside the plan, or a root asked for before it was proved.
    Order,
}

impl Display for PlanError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Chunks(count) => {
                write!(f, "recursion requires 2..={CHUNK_CAP} chunks, got {count}")
            }
            #[cfg(test)]
            Self::Arity(arity) => write!(f, "merge arity must be at least 2, got {arity}"),
            Self::Shape => write!(f, "tree must merge adjacent intervals covering every chunk"),
            Self::Order => write!(f, "tree nodes were queued or finished out of order"),
        }
    }
}

impl Error for PlanError {}

pub(crate) fn check_chunks(chunks: usize) -> Result<(), PlanError> {
    if (2..=CHUNK_CAP as usize).contains(&chunks) {
        Ok(())
    } else {
        Err(PlanError::Chunks(chunks))
    }
}

struct PlanNode {
    interval: Range<usize>,
    children: Vec<usize>,
    parent: Option<usize>,
}

/// Per-chunk advice and row estimates used to size initial leaf groups without overflows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkBudget {
    pub(crate) advice_bytes: usize,
    pub(crate) estimated_rows: usize,
}

/// Advice and row limits for a single base leaf node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GroupBudget {
    pub(crate) advice_cap: usize,
    pub(crate) row_cap: usize,
    pub(crate) fixed_advice: usize,
    pub(crate) per_child_advice: usize,
    pub(crate) fixed_rows: usize,
}

/// Try the requested leaf width before estimating rows. Even if every leaf splits
/// into singletons, all their proofs must fit the recursive child count limit.
pub(super) struct WidePlan {
    chunks: usize,
    width: usize,
}

impl WidePlan {
    pub(super) fn new(chunks: usize, flag: Option<&str>) -> Option<Self> {
        if !(2..=MAX_NODE_CHILDREN).contains(&chunks) {
            return None;
        }
        let width = flag?.parse::<usize>().ok()?;
        (2..=MAX_CHUNK_CHILDREN)
            .contains(&width)
            .then_some(Self { chunks, width })
    }

    pub(super) fn intervals(self) -> impl ExactSizeIterator<Item = Range<usize>> {
        (0..self.chunks)
            .step_by(self.width)
            .map(move |start| start..self.chunks.min(start + self.width))
    }
}

/// A checked tree flattened into leaf intervals followed by merges in postorder.
pub(crate) struct Plan {
    leaves: usize,
    nodes: Vec<PlanNode>,
}

impl Plan {
    #[cfg(test)]
    pub(crate) fn new(tree: &Tree, chunks: usize) -> Result<Self, PlanError> {
        check_chunks(chunks)?;
        Self::with_leaves(tree, chunks, (0..chunks).map(|index| index..index + 1))
    }

    pub(crate) fn grouped(chunks: &[ChunkBudget], budget: GroupBudget) -> Result<Self, PlanError> {
        let count = chunks.len();
        check_chunks(count)?;
        let mut intervals = Vec::new();
        let mut start = 0;
        while start < count {
            let mut end = start + 1;
            let mut advice = budget
                .fixed_advice
                .saturating_add(budget.per_child_advice)
                .saturating_add(chunks[start].advice_bytes);
            let mut rows = budget
                .fixed_rows
                .saturating_add(chunks[start].estimated_rows);
            while end < count && end - start < MAX_CHUNK_CHILDREN {
                let next_advice = advice
                    .saturating_add(budget.per_child_advice)
                    .saturating_add(chunks[end].advice_bytes);
                let next_rows = rows.saturating_add(chunks[end].estimated_rows);
                if next_advice > budget.advice_cap || next_rows > budget.row_cap {
                    break;
                }
                advice = next_advice;
                rows = next_rows;
                end += 1;
            }
            intervals.push(start..end);
            start = end;
        }
        let tree = Tree::balanced_leaves(intervals.len(), MAX_NODE_CHILDREN)?;
        Self::with_leaves(&tree, count, intervals.into_iter())
    }

    pub(crate) fn leaf_count(&self) -> usize {
        self.leaves
    }

    fn with_leaves(
        tree: &Tree,
        chunks: usize,
        intervals: impl Iterator<Item = Range<usize>>,
    ) -> Result<Self, PlanError> {
        let nodes: Vec<_> = intervals
            .map(|interval| PlanNode {
                interval,
                children: Vec::new(),
                parent: None,
            })
            .collect();
        let mut plan = Self {
            leaves: nodes.len(),
            nodes,
        };
        let root = plan.add(tree)?;
        if plan.nodes.get(root).map(|node| &node.interval) != Some(&(0..chunks)) {
            return Err(PlanError::Shape);
        }
        Ok(plan)
    }

    fn add(&mut self, tree: &Tree) -> Result<usize, PlanError> {
        let children = match tree {
            Tree::Chunk(index) if *index < self.leaves => return Ok(*index),
            Tree::Chunk(_) => return Err(PlanError::Shape),
            Tree::Merge(children) if children.len() >= 2 => children
                .iter()
                .map(|child| self.add(child))
                .collect::<Result<Vec<_>, _>>()?,
            Tree::Merge(_) => return Err(PlanError::Shape),
        };
        if children
            .windows(2)
            .any(|pair| self.nodes[pair[0]].interval.end != self.nodes[pair[1]].interval.start)
        {
            return Err(PlanError::Shape);
        }
        let start = self.nodes[children[0]].interval.start;
        let end = self.nodes[children[children.len() - 1]].interval.end;
        let node = self.nodes.len();
        for &child in &children {
            self.nodes[child].parent = Some(node);
        }
        self.nodes.push(PlanNode {
            interval: start..end,
            children,
            parent: None,
        });
        Ok(node)
    }
}

/// Proves a leaf from its input, or a merge from its children's outputs in interval order.
pub(crate) trait NodeDispatch<L, N> {
    fn set_next_leaf(&mut self, _interval: Option<Range<usize>>) {}
    fn leaf(&mut self, interval: Range<usize>, input: L) -> PipelineResult<N>;
    fn merge(&mut self, interval: Range<usize>, children: Vec<N>) -> PipelineResult<N>;
}

/// Proves each planned node once its inputs exist, one at a time. A merge holds exactly its
/// children's outputs; each output is released when its parent is proved.
pub(crate) struct Schedule<L, N> {
    plan: Plan,
    queued: Vec<bool>,
    leaves: VecDeque<(usize, L)>,
    waiting: Vec<usize>,
    ready: Vec<usize>,
    outputs: Vec<Option<N>>,
    root: Option<N>,
}

impl<L, N> Schedule<L, N> {
    pub(crate) fn new(plan: Plan) -> Self {
        let waiting = plan.nodes.iter().map(|node| node.children.len()).collect();
        Self {
            queued: vec![false; plan.leaves],
            outputs: plan.nodes.iter().map(|_| None).collect(),
            plan,
            leaves: VecDeque::new(),
            waiting,
            ready: Vec::new(),
            root: None,
        }
    }

    /// Queues the input of leaf `index`.
    pub(crate) fn queue(&mut self, index: usize, input: L) -> Result<(), PlanError> {
        match self.queued.get_mut(index) {
            Some(queued) if !*queued => *queued = true,
            _ => return Err(PlanError::Order),
        }
        self.leaves.push_back((index, input));
        Ok(())
    }

    /// Proves every node that is ready. A ready merge goes before a queued leaf, so that
    /// finished children are released early.
    pub(crate) fn run(&mut self, dispatch: &mut impl NodeDispatch<L, N>) -> PipelineResult<()> {
        loop {
            let (node, output) = if let Some(node) = self.ready.pop() {
                let children = self.plan.nodes[node]
                    .children
                    .iter()
                    .map(|&child| self.outputs[child].take().ok_or(PlanError::Order))
                    .collect::<Result<Vec<_>, _>>()?;
                let interval = self.plan.nodes[node].interval.clone();
                (node, dispatch.merge(interval, children)?)
            } else if let Some((index, input)) = self.leaves.pop_front() {
                let leaf = &self.plan.nodes[index];
                let next = self.leaves.front().and_then(|&(next, _)| {
                    let sibling = &self.plan.nodes[next];
                    (leaf.parent == sibling.parent).then(|| sibling.interval.clone())
                });
                dispatch.set_next_leaf(next);
                (index, dispatch.leaf(leaf.interval.clone(), input)?)
            } else {
                return Ok(());
            };
            match self.plan.nodes[node].parent {
                None => self.root = Some(output),
                Some(parent) => {
                    self.outputs[node] = Some(output);
                    self.waiting[parent] -= 1;
                    if self.waiting[parent] == 0 {
                        self.ready.push(parent);
                    }
                }
            }
        }
    }

    pub(crate) fn root(self) -> Result<N, PlanError> {
        self.root.ok_or(PlanError::Order)
    }
}

#[cfg(test)]
mod tests;
