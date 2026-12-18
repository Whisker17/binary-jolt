use std::sync::Arc;

use binary_jolt_transcript::LaneKeccak;
use jolt_field::F128;
use jolt_transcript::ProverState;

use crate::residency::CpuResidency;
use crate::round::RoundBackend;

/// An element that can be stored in a shared backend table.
pub trait Element: Copy + Send + Sync + 'static {}

impl Element for F128 {}
impl Element for u64 {}
impl Element for u32 {}
impl Element for u16 {}
impl Element for u8 {}

/// Shared table and transcript state for prover batches.
///
/// The device backend counts calls to [`Backend::host`] and [`Backend::adopt`].
/// A device-only proof makes zero calls to either method.
pub trait Backend: RoundBackend {
    /// An immutable shared table. Cloning copies only the handle.
    type Table<T: Element>: Clone + Send + Sync + 'static;
    /// The transcript sponge state.
    type Sponge: Send + 'static;

    /// The number of elements in the table.
    fn table_len<T: Element>(table: &Self::Table<T>) -> usize;

    /// Makes a backend table available on the host for mixed execution.
    fn host<T: Element>(
        cx: &Self::Context,
        table: &Self::Table<T>,
    ) -> Result<Arc<Vec<T>>, Self::Error>;

    /// Makes a host table available to the backend for mixed execution.
    fn adopt<T: Element>(
        cx: &Self::Context,
        values: Arc<Vec<T>>,
    ) -> Result<Self::Table<T>, Self::Error>;

    /// Waits for pending work and returns the first error since the last fence, if any.
    fn fence(cx: &Self::Context) -> Result<(), Self::Error>;
}

impl Backend for CpuResidency {
    type Table<T: Element> = Arc<Vec<T>>;
    type Sponge = ProverState<LaneKeccak>;

    fn table_len<T: Element>(table: &Self::Table<T>) -> usize {
        table.len()
    }

    fn host<T: Element>(_cx: &(), table: &Self::Table<T>) -> Result<Arc<Vec<T>>, Self::Error> {
        Ok(Arc::clone(table))
    }

    fn adopt<T: Element>(_cx: &(), values: Arc<Vec<T>>) -> Result<Self::Table<T>, Self::Error> {
        Ok(values)
    }

    fn fence(_cx: &()) -> Result<(), Self::Error> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Arc, Backend, CpuResidency};

    // keep: (a) CPU tables preserve their allocation through the generic backend API
    #[test]
    fn cpu_table_round_trip() {
        fn round_trip<B: Backend>(cx: &B::Context, values: &Arc<Vec<u16>>) -> Result<(), B::Error> {
            let table = B::adopt(cx, Arc::clone(values))?;
            assert_eq!(B::table_len(&table), values.len());
            let shared = table.clone();
            let host = B::host(cx, &shared)?;
            assert!(Arc::ptr_eq(values, &host));
            B::fence(cx)
        }

        let values = Arc::new(vec![3, 5, 7]);
        let Ok(()) = round_trip::<CpuResidency>(&(), &values);
    }
}
