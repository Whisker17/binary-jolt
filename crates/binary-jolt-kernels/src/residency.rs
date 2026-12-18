//! Where a backend's buffers live, and the host-to-backend transfer.

use std::convert::Infallible;
use std::error::Error;

/// Where a backend's buffers live. Standalone because `BinaryJoltBackend` is a struct
/// of per-batch registries (`binary-jolt-prover`'s `src/backend.rs`), not a trait to carry
/// associated types.
///
/// `Context` is the per-proof handle: on a device, that proof's stream plus a shared
/// device-context `Arc`. A `Buffer` may be dropped on any thread; a device `Buffer`'s
/// `Drop` queues its free on the stream it was allocated on, and memory accounting
/// releases it only after an ordered synchronisation on that stream.
///
/// A device admits only the element types it can encode explicitly and reports any
/// other `T` as an error before allocating; it never copies an arbitrary `T` bytewise.
pub trait Residency {
    type Context: Send + Sync + 'static;
    type Error: Error + Send + Sync + 'static;
    type Buffer<T: Send + Sync + 'static>: Send + Sync + 'static;

    fn from_host<T: Send + Sync + 'static>(
        context: &Self::Context,
        values: Vec<T>,
    ) -> Result<Self::Buffer<T>, Self::Error>;

    /// Moves a buffer back to host memory. A device first checks that `buffer` belongs
    /// to `context`, then waits for its pending writes and retires its allocation.
    fn into_host<T: Send + Sync + 'static>(
        context: &Self::Context,
        buffer: Self::Buffer<T>,
    ) -> Result<Vec<T>, Self::Error>;

    /// The buffer's element count.
    fn len<T: Send + Sync + 'static>(buffer: &Self::Buffer<T>) -> usize;
}

/// Host memory: a buffer is the host vector itself, and transfer moves its
/// allocation unchanged.
pub struct CpuResidency;

impl Residency for CpuResidency {
    type Context = ();
    type Error = Infallible;
    type Buffer<T: Send + Sync + 'static> = Vec<T>;

    fn from_host<T: Send + Sync + 'static>(
        _context: &(),
        values: Vec<T>,
    ) -> Result<Vec<T>, Infallible> {
        Ok(values)
    }

    fn into_host<T: Send + Sync + 'static>(
        _context: &(),
        buffer: Vec<T>,
    ) -> Result<Vec<T>, Infallible> {
        Ok(buffer)
    }

    fn len<T: Send + Sync + 'static>(buffer: &Vec<T>) -> usize {
        buffer.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{CpuResidency, Residency};

    #[test]
    fn cpu_transfer_keeps_the_allocation() {
        let mut values = Vec::with_capacity(13);
        values.extend([3_u64, 5, 7]);
        let (pointer, length, capacity) = (values.as_ptr(), values.len(), values.capacity());
        let Ok(buffer) = CpuResidency::from_host(&(), values);
        assert_eq!(
            (buffer.as_ptr(), buffer.len(), buffer.capacity()),
            (pointer, length, capacity)
        );
        assert_eq!(buffer, [3, 5, 7]);
        assert_eq!(CpuResidency::len(&buffer), 3);
        let Ok(host) = CpuResidency::into_host(&(), buffer);
        assert_eq!(
            (host.as_ptr(), host.len(), host.capacity()),
            (pointer, length, capacity)
        );
    }
}
