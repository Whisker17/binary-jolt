//! Immutable typed views of arena regions.

use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;
use std::sync::Arc;

use jolt_field::F128;

use crate::device::context::{ProofContext, RegionLease};
use crate::device::error::{GpuError, OpError};
use crate::device::plan::TableId;

/// An element type a device table may hold.
///
/// # Safety
/// Every bit pattern of `size_of::<Self>()` bytes must be valid and the type
/// must have no padding. Its device representation must match the host's.
pub unsafe trait DeviceCopy: Copy + Default + Send + Sync + 'static {}

// SAFETY: F128 is transparent over u128, whose bits are field coefficients.
unsafe impl DeviceCopy for F128 {}
// SAFETY: unsigned integers and arrays of unsigned integers have no padding
// and admit every bit pattern, with the same representation on CUDA hosts.
unsafe impl DeviceCopy for u64 {}
// SAFETY: every bit pattern is valid and there is no padding.
unsafe impl DeviceCopy for u32 {}
// SAFETY: every bit pattern is valid and there is no padding.
unsafe impl DeviceCopy for u16 {}
// SAFETY: every bit pattern is valid and there is no padding.
unsafe impl DeviceCopy for u8 {}
// SAFETY: four bytes with no padding and the same byte order on both sides.
unsafe impl DeviceCopy for [u8; 4] {}
// SAFETY: four u64 words with no padding.
unsafe impl DeviceCopy for [u64; 4] {}
// SAFETY: three u64 words with no padding.
unsafe impl DeviceCopy for [u64; 3] {}

/// A shared view of an initialized prefix of a planned region. The final
/// clone releases the lease. Consumers order their work through its context.
#[derive(Clone, Debug)]
pub struct DeviceTable<T> {
    pub(crate) lease: RegionLease,
    pub(crate) ctx: ProofContext,
    len: usize,
    read_only: bool,
    element: PhantomData<T>,
}

pub(crate) fn byte_len<T>(len: usize) -> Result<usize, OpError> {
    len.checked_mul(size_of::<T>()).ok_or(OpError::Bytes {
        len,
        element: size_of::<T>(),
    })
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
impl DeviceTable<u8> {
    pub(crate) fn host_address(&self) -> Option<*mut c_void> {
        let device = self.ctx.device();
        if device.host_arena.is_empty() {
            return None;
        }
        let offset = self.device().addr().checked_sub(device.arena.addr())?;
        self.ctx.arena_address(offset as u64, self.len()).ok()
    }
}

impl<T> DeviceTable<T> {
    pub(crate) fn new(ctx: ProofContext, lease: RegionLease, len: usize) -> Self {
        Self {
            lease,
            ctx,
            len,
            read_only: false,
            element: PhantomData,
        }
    }

    /// Marks this handle and its later clones as an input: nothing may write
    /// through them.
    pub(crate) fn into_read_only(mut self) -> Self {
        self.read_only = true;
        self
    }

    /// Whether host copies and folded producers refuse to write this table.
    pub fn is_read_only(&self) -> bool {
        self.read_only
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(crate) fn device(&self) -> *const c_void {
        ptr::without_provenance(self.lease.address())
    }

    pub(crate) fn device_mut(&self) -> *mut c_void {
        self.device().cast_mut()
    }

    /// Lends this lease to a launch that tracks field-table uses. The
    /// launcher still reads the original table's element type and length.
    pub(crate) fn ordered_fields(&self) -> DeviceTable<F128> {
        DeviceTable::new(
            self.ctx.clone(),
            self.lease.clone(),
            self.len * size_of::<T>() / size_of::<F128>(),
        )
        .into_read_only()
    }
}

/// The bytes of `values` in memory order: the bytes a host-to-device copy of
/// them sends.
pub(crate) fn bytes_of<S: DeviceCopy>(values: &[S]) -> &[u8] {
    // SAFETY: a `DeviceCopy` type has no padding, so its bytes are initialized,
    // and the view borrows `values`.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

impl<T: DeviceCopy> DeviceTable<T> {
    /// Copies the host values into a planned region and publishes its handle.
    pub fn from_host(ctx: &ProofContext, id: TableId<T>, values: &[T]) -> Result<Self, GpuError> {
        let table = ctx.reserve(id, values.len())?;
        ctx.write_host(&table, values)?;
        Ok(table)
    }
}

impl<T: Copy> DeviceTable<T> {
    /// Copies the initialized prefix after compute and this table's pending upload.
    pub fn to_host(&self) -> Result<Vec<T>, GpuError> {
        self.to_host_prefix(self.len)
    }

    /// Copies the first `count` elements after compute and this table's pending upload.
    pub(crate) fn to_host_prefix(&self, count: usize) -> Result<Vec<T>, GpuError> {
        if count > self.len {
            return Err(OpError::Capacity {
                needed: count,
                capacity: self.len,
            }
            .into());
        }
        let mut values = Vec::with_capacity(count);
        self.ctx
            .read_host(self, &mut values.spare_capacity_mut()[..count])?;
        // SAFETY: the copy completed into the first count entries. Both typed
        // declarations and adoption require a region declared for DeviceCopy.
        unsafe { values.set_len(count) };
        Ok(values)
    }
}

impl ProofContext {
    /// Adopts a mixed-mode host table into a compatible region declared in the
    /// shape. The smallest available region that fits the input is used.
    pub fn adopt<T: Copy + Send + Sync + 'static>(
        &self,
        values: Arc<Vec<T>>,
    ) -> Result<DeviceTable<T>, GpuError> {
        let table = self.reserve_adoption(values.len())?;
        self.write_host(&table, &values)?;
        Ok(table)
    }
}

#[cfg(test)]
mod tests {
    use super::{byte_len, DeviceTable, OpError, ProofContext};

    use jolt_field::F128;
    use proptest::prelude::*;

    // keep: (a) the backend seam can share table handles and contexts across threads
    #[test]
    fn handles_satisfy_backend_bounds() {
        fn shared<T: Clone + Send + Sync + 'static>() {}
        fn seam_element<T: Copy + Send + Sync + 'static>() {
            shared::<DeviceTable<T>>();
            let _ = ProofContext::adopt::<T>;
            let _ = DeviceTable::<T>::to_host;
        }
        shared::<ProofContext>();
        seam_element::<F128>();
        seam_element::<u64>();
        seam_element::<u32>();
        seam_element::<u16>();
        seam_element::<u8>();
    }

    proptest! {
        // keep: (e) public transfer lengths cannot wrap during conversion to bytes
        #[test]
        fn arbitrary_table_length_is_typed(len in any::<usize>()) {
            let expected = len as u128 * 16;
            match byte_len::<F128>(len) {
                Ok(bytes) => prop_assert_eq!(bytes as u128, expected),
                Err(OpError::Bytes { len: reported, .. }) => {
                    prop_assert_eq!(reported, len);
                    prop_assert!(expected > usize::MAX as u128);
                },
                Err(other) => prop_assert!(false, "unexpected error {other}"),
            }
        }
    }
}
