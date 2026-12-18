mod advice;
mod snapshot;

pub(super) use snapshot::SnapshotRegistry;
#[cfg(all(test, not(feature = "cuda")))]
pub(crate) use snapshot::{SnapshotSide, SnapshotSlotKey};

#[cfg(test)]
mod tests;
