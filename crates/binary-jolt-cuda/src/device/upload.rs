//! Double-buffered uploads using the device's pinned staging slots.

use std::marker::PhantomData;
use std::mem::{align_of, size_of, MaybeUninit};
use std::ptr;
use std::slice;
use std::sync::{MutexGuard, TryLockError};

use rayon::prelude::*;

use crate::device::context::{ProofContext, STAGE_CHUNK_BYTES};
use crate::device::error::{GpuError, OpError};
use crate::device::plan::TableId;
use crate::device::table::{byte_len, DeviceCopy, DeviceTable};

/// A typed view of the device's upload slots.
pub struct PinnedUpload<T: DeviceCopy> {
    ctx: ProofContext,
    capacity: usize,
    element: PhantomData<T>,
}

enum StagedPayload<T: DeviceCopy> {
    Slot { len: usize },
    Chunked(Vec<T>),
}

/// Holds a filled pinned slot until it is submitted or discarded.
pub struct StagedUpload<'a, T: DeviceCopy> {
    ctx: &'a ProofContext,
    slot: MutexGuard<'a, usize>,
    payload: StagedPayload<T>,
}

impl<T: DeviceCopy> PinnedUpload<T> {
    pub fn new(ctx: &ProofContext, capacity: usize) -> Result<Self, GpuError> {
        let bytes = byte_len::<T>(capacity)?;
        let device = ctx.device();
        if bytes > device.plan.upload_bytes().min(isize::MAX as usize) {
            return Err(OpError::Capacity {
                needed: capacity,
                capacity: device
                    .plan
                    .upload_bytes()
                    .checked_div(size_of::<T>())
                    .unwrap_or(usize::MAX),
            }
            .into());
        }
        if device
            .uploads
            .iter()
            .any(|slot| !slot.host.addr().is_multiple_of(align_of::<T>()))
        {
            return Err(OpError::Address.into());
        }
        Ok(Self {
            ctx: ctx.clone(),
            capacity,
            element: PhantomData,
        })
    }

    /// Enqueues a DMA and publishes the table. Its consumers wait in stream.
    pub fn upload(&self, id: TableId<T>, values: &[T]) -> Result<DeviceTable<T>, GpuError> {
        if values.len() > self.capacity {
            return Err(OpError::Capacity {
                needed: values.len(),
                capacity: self.capacity,
            }
            .into());
        }
        let bytes = byte_len::<T>(values.len())?;
        let device = self.ctx.device();
        if bytes > STAGE_CHUNK_BYTES.min(device.upload_slot_bytes())
            && !device.uploads[0].host.is_null()
            && !device.uploads[1].host.is_null()
        {
            let table = self.ctx.reserve(id, values.len())?;
            self.ctx.stage_table(&table, values)?;
            return Ok(table);
        }
        self.stage(values)?.submit(id)
    }

    /// Fills the next slot after its previous transfer, independently of compute
    /// submissions on other threads.
    pub fn stage(&self, values: &[T]) -> Result<StagedUpload<'_, T>, GpuError> {
        if values.len() > self.capacity {
            return Err(OpError::Capacity {
                needed: values.len(),
                capacity: self.capacity,
            }
            .into());
        }
        let bytes = byte_len::<T>(values.len())?;
        let device = self.ctx.device();
        let slot = match device.upload_next.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(OpError::UploadBusy.into()),
        };
        if bytes > device.upload_slot_bytes() {
            return Ok(StagedUpload {
                ctx: &self.ctx,
                slot,
                payload: StagedPayload::Chunked(values.to_vec()),
            });
        }
        self.ctx.wait_for_slot(*slot)?;
        let dst = device.uploads[*slot].host.cast::<T>();
        let chunk = ((1 << 20) / size_of::<T>().max(1)).max(1);
        if values.len() >= 4 * chunk {
            // SAFETY: the guard excludes other writers, the DMA is complete,
            // and the aligned slot spans the input. The slot need not be initialized.
            let staged =
                unsafe { slice::from_raw_parts_mut(dst.cast::<MaybeUninit<T>>(), values.len()) };
            staged
                .par_chunks_mut(chunk)
                .zip(values.par_chunks(chunk))
                .for_each(|(target, source)| {
                    let _ = target.write_copy_of_slice(source);
                });
        } else {
            // SAFETY: the guard excludes writers and DMA, and the aligned slot
            // spans the input without overlapping its source.
            unsafe { ptr::copy_nonoverlapping(values.as_ptr(), dst, values.len()) };
        }
        Ok(StagedUpload {
            ctx: &self.ctx,
            slot,
            payload: StagedPayload::Slot { len: values.len() },
        })
    }
}

impl<T: DeviceCopy> StagedUpload<'_, T> {
    pub fn submit(mut self, id: TableId<T>) -> Result<DeviceTable<T>, GpuError> {
        match self.payload {
            StagedPayload::Slot { len } => {
                let table = self.ctx.reserve(id, len)?;
                self.ctx.send_slot(*self.slot, &table)?;
                *self.slot ^= 1;
                Ok(table)
            }
            StagedPayload::Chunked(values) => {
                let table = self.ctx.reserve(id, values.len())?;
                drop(self.slot);
                self.ctx.stage_table(&table, &values)?;
                Ok(table)
            }
        }
    }
}
