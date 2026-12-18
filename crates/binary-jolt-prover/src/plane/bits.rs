//! Native row bounds and storage identity for proof views.

use binary_jolt_arith::BitsRow;
use jolt_field::F128;
use jolt_kernels::KernelError;
use std::sync::Arc;

#[derive(Clone, Copy)]
pub(crate) struct NativePrefix<'a> {
    pub(super) backing: &'a Arc<[BitsRow]>,
    pub(super) rows: &'a [BitsRow],
}

impl<'a> NativePrefix<'a> {
    pub(crate) fn backing(self) -> &'a Arc<[BitsRow]> {
        self.backing
    }
}

#[derive(Clone, Copy)]
pub(crate) enum WitnessBits<'a> {
    Host(&'a Arc<[BitsRow]>),
    NativePrefix(NativePrefix<'a>),
}
impl<'a> WitnessBits<'a> {
    /// Retains storage ownership; native readers use `host_rows`.
    pub(crate) fn host(self) -> Result<&'a Arc<[BitsRow]>, KernelError<F128>> {
        match self {
            Self::Host(rows) => Ok(rows),
            Self::NativePrefix(prefix) => Ok(prefix.backing),
        }
    }
    pub(super) fn host_rows(self) -> Result<&'a [BitsRow], KernelError<F128>> {
        match self {
            Self::Host(rows) => Ok(rows),
            Self::NativePrefix(prefix) => Ok(prefix.rows),
        }
    }
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Host(rows) => rows.len(),
            Self::NativePrefix(prefix) => prefix.rows.len(),
        }
    }
    pub(crate) fn get(self, index: usize) -> Option<&'a BitsRow> {
        match self {
            Self::Host(rows) => rows.get(index),
            Self::NativePrefix(prefix) => prefix.rows.get(index),
        }
    }
}

#[derive(Clone)]
pub(crate) enum OwnedWitnessBits {
    Host {
        backing: Arc<[BitsRow]>,
        rows: usize,
    },
}
impl OwnedWitnessBits {
    pub(crate) fn of(bits: WitnessBits<'_>) -> Self {
        match bits {
            WitnessBits::Host(rows) => Self::Host {
                backing: Arc::clone(rows),
                rows: rows.len(),
            },
            WitnessBits::NativePrefix(prefix) => Self::Host {
                backing: Arc::clone(prefix.backing()),
                rows: bits.len(),
            },
        }
    }
    pub(crate) fn matches(&self, bits: WitnessBits<'_>) -> bool {
        match (self, bits) {
            (Self::Host { backing, rows }, WitnessBits::Host(b)) => {
                *rows == b.len() && Arc::ptr_eq(backing, b)
            }
            (Self::Host { backing, rows }, WitnessBits::NativePrefix(prefix)) => {
                *rows == bits.len() && Arc::ptr_eq(backing, prefix.backing())
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    reason = "literal prefixes test the bound on one fixed backing allocation"
)]
mod tests {
    use super::*;

    #[test]
    fn owner_identity_includes_the_native_row_bound() {
        let backing: Arc<[BitsRow]> = vec![[0; 4]; 8].into();
        let prefix = |rows| {
            WitnessBits::NativePrefix(NativePrefix {
                backing: &backing,
                rows: &backing[..rows],
            })
        };
        let identity = OwnedWitnessBits::of(prefix(4));
        assert!(identity.matches(prefix(4)));
        assert!(!identity.matches(prefix(8)));
        assert!(!identity.matches(WitnessBits::Host(&backing)));
        assert!(OwnedWitnessBits::of(WitnessBits::Host(&backing)).matches(prefix(8)));
    }
}
