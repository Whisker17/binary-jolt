//! Compute-stream transfers for WHIR, including the schedule's leased tables.

use super::*;

impl Submission {
    /// Copies `bytes` raw bytes from `source` into the pinned compute-stream
    /// staging slab and enqueues an async H2D copy to `dest`.
    ///
    /// # Safety
    /// `source` must be valid for reading `bytes` bytes, and `dest` must be a
    /// writable arena range of at least `bytes` bytes.
    pub(super) unsafe fn upload_raw(
        &mut self,
        device: &DeviceInner,
        dest: Handle,
        source: *const c_void,
        bytes: usize,
    ) -> Result<(), GpuError> {
        let staging = self.whir_staging(device, bytes)?;
        // SAFETY: the caller checked the source and arena range. The submission
        // lock protects the pinned slice until the next compute fence.
        let status = unsafe {
            ptr::copy_nonoverlapping(source.cast::<u8>(), staging.cast::<u8>(), bytes);
            cuda_memcpy_async(dest, staging, bytes, MEMCPY_HOST_TO_DEVICE, device.compute)
        };
        self.check("cudaMemcpyAsync", status)
    }

    fn upload(&mut self, device: &DeviceInner, dest: Handle, bytes: &[u8]) -> Result<(), GpuError> {
        // SAFETY: `bytes` is a valid readable slice and callers validated `dest`.
        unsafe { self.upload_raw(device, dest, bytes.as_ptr().cast(), bytes.len()) }
    }
}

impl ProofContext {
    pub(in crate::device) fn whir_upload(
        &self,
        offset: u64,
        words: &[u64],
    ) -> Result<(), GpuError> {
        let bytes = size_of_val(words);
        let dest = self.arena_address(offset, bytes)?;
        if bytes == 0 {
            return lock(&self.inner.state).healthy();
        }
        if bytes > self.device().whir_transfer_bytes {
            return self.stage_region(offset, words);
        }
        self.selected(|device, state| {
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            state.upload(device, dest, bytes_of(words))?;
            state.compute_tail = serial;
            Ok(())
        })
    }

    pub(in crate::device) fn whir_table<T: DeviceCopy>(
        &self,
        id: TableId<T>,
        values: &[T],
    ) -> Result<DeviceTable<T>, GpuError> {
        let bytes = bytes_of(values);
        if bytes.is_empty() || bytes.len() > self.device().whir_transfer_bytes {
            return DeviceTable::from_host(self, id, values);
        }
        let table = self.reserve(id, values.len())?;
        let index = writable_index(&table)?;
        self.selected(|device, state| {
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            self.wait_for_copy(state, std::iter::once(index))?;
            state.upload(device, table.device_mut(), bytes)?;
            state.compute_tail = serial;
            state.uses[index].compute = serial;
            Ok(())
        })?;
        Ok(table)
    }

    pub(in crate::device) fn whir_download<T: DeviceCopy>(
        &self,
        reads: &mut [(u64, &mut [T])],
    ) -> Result<(), GpuError> {
        let total = reads.iter().try_fold(0_usize, |total, (offset, words)| {
            let bytes = size_of_val(*words);
            let _ = self.arena_address(*offset, bytes)?;
            total
                .checked_add(bytes)
                .ok_or_else(|| GpuError::from(OpError::Address))
        })?;
        if total == 0 {
            return lock(&self.inner.state).healthy();
        }
        self.selected(|device, state| {
            if total > device.whir_transfer_bytes {
                state.sync_compute(device)?;
                for (offset, words) in reads.iter_mut().filter(|(_, words)| !words.is_empty()) {
                    let bytes = size_of_val(*words);
                    let source = self.arena_address(*offset, bytes)?;
                    // SAFETY: the compute stream has drained and a blocking D2H
                    // copy completes before the caller can use the slice.
                    let status = unsafe {
                        cuda_memcpy(
                            words.as_mut_ptr().cast(),
                            source,
                            bytes,
                            MEMCPY_DEVICE_TO_HOST,
                        )
                    };
                    state.check("cudaMemcpy", status)?;
                }
                return Ok(());
            }
            let staging = state.whir_staging(device, total)?;
            let mut at = 0;
            for (offset, words) in reads.iter().filter(|(_, words)| !words.is_empty()) {
                let bytes = size_of_val(*words);
                let source = self.arena_address(*offset, bytes)?;
                // SAFETY: this download owns `total` bytes in the pinned slab.
                let status = unsafe {
                    cuda_memcpy_async(
                        staging.wrapping_byte_add(at),
                        source,
                        bytes,
                        MEMCPY_DEVICE_TO_HOST,
                        device.compute,
                    )
                };
                state.check("cudaMemcpyAsync", status)?;
                at += bytes;
            }
            state.sync_compute(device)?;
            let mut at = 0;
            for (_, words) in reads.iter_mut().filter(|(_, words)| !words.is_empty()) {
                let bytes = size_of_val(*words);
                // SAFETY: after the fence the completed downloads cover each
                // source, and the submission lock excludes a new allocation.
                unsafe {
                    ptr::copy_nonoverlapping(
                        staging.wrapping_byte_add(at).cast::<u8>(),
                        words.as_mut_ptr().cast::<u8>(),
                        bytes,
                    );
                }
                at += bytes;
            }
            Ok(())
        })
    }
}
