use binary_jolt_arith::BitsRow;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

/// Provenance of the native rows and any family columns sharing their allocation.
#[derive(Clone, Debug)]
pub(crate) enum CommittedBits {
    Canonical(Arc<[BitsRow]>),
    FamilyFromCanonical(Arc<[BitsRow]>),
    Supplied(Arc<[BitsRow]>),
}

impl CommittedBits {
    /// Family placement preserves the native increment and the replayed words.
    pub(crate) fn has_replayed_words(&self) -> bool {
        matches!(self, Self::Canonical(_) | Self::FamilyFromCanonical(_))
    }

    pub(crate) fn has_family_columns(&self) -> bool {
        matches!(self, Self::FamilyFromCanonical(_))
    }

    pub(crate) fn replace_with_family(&mut self, rows: Arc<[BitsRow]>) {
        *self = if self.has_replayed_words() {
            Self::FamilyFromCanonical(rows)
        } else {
            Self::Supplied(rows)
        };
    }

    /// Takes the backing rows out of `self` without allocating, returning
    /// `(rows, has_replayed_words, has_family_columns)` so an owned admission
    /// can mutate a unique buffer in place and restore it afterwards.
    pub(crate) fn take_backing(&mut self) -> (Arc<[BitsRow]>, bool, bool) {
        let replayed = self.has_replayed_words();
        let family = self.has_family_columns();
        let rows = match std::mem::replace(self, Self::Supplied(Arc::from([]))) {
            Self::Canonical(rows) | Self::FamilyFromCanonical(rows) | Self::Supplied(rows) => rows,
        };
        (rows, replayed, family)
    }

    pub(crate) fn restore(
        &mut self,
        rows: Arc<[BitsRow]>,
        has_replayed_words: bool,
        has_family_columns: bool,
    ) {
        *self = match (has_replayed_words, has_family_columns) {
            (true, true) => Self::FamilyFromCanonical(rows),
            (true, false) => Self::Canonical(rows),
            (false, _) => Self::Supplied(rows),
        };
    }
}

impl From<Arc<[BitsRow]>> for CommittedBits {
    fn from(rows: Arc<[BitsRow]>) -> Self {
        Self::Supplied(rows)
    }
}

impl From<Vec<BitsRow>> for CommittedBits {
    fn from(rows: Vec<BitsRow>) -> Self {
        Self::Supplied(rows.into())
    }
}

impl Deref for CommittedBits {
    type Target = Arc<[BitsRow]>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Canonical(rows) | Self::FamilyFromCanonical(rows) | Self::Supplied(rows) => rows,
        }
    }
}

impl DerefMut for CommittedBits {
    fn deref_mut(&mut self) -> &mut Self::Target {
        if let Self::Canonical(rows) | Self::FamilyFromCanonical(rows) = self {
            *self = Self::Supplied(Arc::clone(rows));
        }
        match self {
            Self::Canonical(rows) | Self::FamilyFromCanonical(rows) | Self::Supplied(rows) => rows,
        }
    }
}
