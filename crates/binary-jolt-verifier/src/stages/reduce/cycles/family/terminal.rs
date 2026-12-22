use super::{TensorClaim, TensorRead, Window};
use std::ops::Range;
use std::sync::Arc;

mod evaluate;
mod kernels;
mod plan;

#[cfg(test)]
pub(super) use kernels::column_block_count;
pub(in crate::stages::reduce) use evaluate::TerminalOutput;
pub(in crate::stages::reduce) use kernels::{bind_equality, project_set, CycleTables};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadId {
    claim: usize,
    read: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WindowId {
    read: ReadId,
    window: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Restriction {
    columns: usize,
    cycle: Range<usize>,
    sheet: Range<usize>,
}

impl Restriction {
    fn new(columns: usize, shift: usize, variables: usize, log_t: usize) -> Self {
        let columns_in_window = columns.saturating_sub(shift).min(variables);
        let row = (shift + columns_in_window).saturating_sub(columns);
        let end = row + variables - columns_in_window;
        Self {
            columns: columns_in_window,
            cycle: row.min(log_t)..end.min(log_t),
            sheet: row.saturating_sub(log_t)..end.saturating_sub(log_t),
        }
    }

    fn sheet_vertex(&self, sheet: usize) -> usize {
        (sheet >> self.sheet.start) & ((1 << self.sheet.len()) - 1)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Equality {
    source: WindowId,
    restriction: Restriction,
    offset: usize,
    span: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Factor {
    Equality(usize),
    Affine(WindowId, Restriction),
    Table(WindowId, Restriction),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Placement {
    column: Range<usize>,
    sheets: Range<usize>,
    selector: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Read {
    source: ReadId,
    placement: Placement,
    factors: Range<usize>,
    scale: Option<(WindowId, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct GroupSpan {
    placement: Placement,
    prefix: Restriction,
    equality: usize,
    scale: Option<(WindowId, usize)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Group {
    prefix_bits: usize,
    spans: Range<usize>,
    terms: Range<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TermKind {
    Unit,
    Table,
    Scaled,
    Factored,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Term {
    read: ReadId,
    offset: usize,
    kind: TermKind,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct TerminalPlan {
    parts: Vec<(Range<usize>, Arc<TerminalPlan>)>,
    reads: Vec<Read>,
    factors: Vec<Factor>,
    equalities: Vec<Equality>,
    equality_entries: usize,
    selectors: Vec<(usize, u64)>,
    spans: Vec<GroupSpan>,
    groups: Vec<Group>,
    terms: Vec<Term>,
}

impl TerminalPlan {
    #[cfg(test)]
    pub(super) fn group_count(&self) -> usize {
        self.groups.len()
    }

    pub(super) fn partitioned(parts: Vec<(Range<usize>, Arc<Self>)>) -> Self {
        Self {
            parts,
            ..Self::default()
        }
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "read IDs are compiled from these immutable claims"
)]
impl ReadId {
    fn get(self, claims: &[TensorClaim]) -> &TensorRead {
        &claims[self.claim].reads[self.read]
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "window IDs are compiled from these immutable reads"
)]
impl WindowId {
    fn get(self, claims: &[TensorClaim]) -> &Window {
        &self.read.get(claims).windows[self.window]
    }
}
