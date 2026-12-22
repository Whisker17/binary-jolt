//! Double-buffered uploads using the device's pinned staging slots.

use std::marker::PhantomData;
use std::mem::{align_of, size_of, MaybeUninit};
use std::ops::{Deref, DerefMut};
use std::ptr;
use std::slice;
#[cfg(all(test, not(feature = "cuda")))]
use std::sync::mpsc::Sender;
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::thread::{self, ThreadId};

use rayon::prelude::*;

use crate::device::context::{lock, ProofContext, STAGE_CHUNK_BYTES};
use crate::device::error::{GpuError, OpError};
use crate::device::plan::TableId;
use crate::device::table::{byte_len, DeviceCopy, DeviceTable};

#[derive(Debug, Default)]
pub(super) struct UploadLock {
    next: Mutex<usize>,
    owner: Mutex<Option<ThreadId>>,
    #[cfg(all(test, not(feature = "cuda")))]
    pub(super) contention: Mutex<Option<Sender<()>>>,
}

pub(super) struct UploadGuard<'a> {
    next: MutexGuard<'a, usize>,
    owner: &'a Mutex<Option<ThreadId>>,
}

impl UploadLock {
    pub(super) fn lock(&self) -> Result<UploadGuard<'_>, GpuError> {
        self.acquire(true)
    }

    fn acquire(&self, wait: bool) -> Result<UploadGuard<'_>, GpuError> {
        let current = thread::current().id();
        let next = match self.next.try_lock() {
            Ok(next) => next,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => {
                // Never hold the owner mutex while waiting for the slot.
                if !wait || *lock(&self.owner) == Some(current) {
                    return Err(OpError::UploadBusy.into());
                }
                #[cfg(all(test, not(feature = "cuda")))]
                if let Some(signal) = lock(&self.contention).take() {
                    let _ = signal.send(());
                }
                lock(&self.next)
            }
        };
        *lock(&self.owner) = Some(current);
        Ok(UploadGuard {
            next,
            owner: &self.owner,
        })
    }
}

impl Deref for UploadGuard<'_> {
    type Target = usize;

    fn deref(&self) -> &Self::Target {
        &self.next
    }
}

impl DerefMut for UploadGuard<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.next
    }
}

impl Drop for UploadGuard<'_> {
    fn drop(&mut self) {
        // Clear ownership before the slot mutex can pass to another thread.
        *lock(self.owner) = None;
    }
}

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
    slot: UploadGuard<'a>,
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
        self.stage_inner(values, true)?.submit(id)
    }

    /// Fills the next slot after its previous transfer, independently of compute
    /// submissions on other threads.
    pub fn stage(&self, values: &[T]) -> Result<StagedUpload<'_, T>, GpuError> {
        self.stage_inner(values, false)
    }

    fn stage_inner(&self, values: &[T], wait: bool) -> Result<StagedUpload<'_, T>, GpuError> {
        if values.len() > self.capacity {
            return Err(OpError::Capacity {
                needed: values.len(),
                capacity: self.capacity,
            }
            .into());
        }
        let bytes = byte_len::<T>(values.len())?;
        let device = self.ctx.device();
        let slot = device.upload_next.acquire(wait)?;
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
