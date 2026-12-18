//! Pipelined copy-and-compute staging for on-card trace ingress.

use std::sync::TryLockError;

use rayon::prelude::*;

use super::*;

/// Double-buffered copy-and-compute pipeline that reuses two scratch slots
/// carved out of the committed-rows region itself (zero extra VRAM).
pub(crate) struct CompactIngressPipe<'a> {
    ctx: &'a ProofContext,
    slot: MutexGuard<'a, usize>,
    base_addr: u64,
    dev_slots: [Handle; 2],
    slot_bytes: usize,
    slot_compute: [u64; 2],
}

impl ProofContext {
    /// Opens a pipelined compact ingress into `[offset .. offset + total_bytes)`
    /// using two `slot_bytes` scratch buffers inside
    /// `[scratch_offset .. scratch_offset + 2 * slot_bytes)`.
    pub(crate) fn begin_compact_ingress(
        &self,
        offset: u64,
        total_bytes: usize,
        scratch_offset: u64,
        slot_bytes: usize,
    ) -> Result<CompactIngressPipe<'_>, GpuError> {
        let device = self.device();
        let scratch_bytes = slot_bytes
            .checked_mul(2)
            .ok_or_else(|| GpuError::from(OpError::Address))?;
        let end = offset
            .checked_add(total_bytes as u64)
            .ok_or_else(|| GpuError::from(OpError::Address))?;
        let scratch_end = scratch_offset
            .checked_add(scratch_bytes as u64)
            .ok_or_else(|| GpuError::from(OpError::Address))?;
        if slot_bytes == 0
            || slot_bytes > device.upload_slot_bytes()
            || end > device.plan.bytes()
            || scratch_offset < offset
            || scratch_end > end
        {
            return Err(OpError::Address.into());
        }
        let slot = match device.upload_next.try_lock() {
            Ok(slot) => slot,
            Err(TryLockError::Poisoned(error)) => error.into_inner(),
            Err(TryLockError::WouldBlock) => return Err(OpError::UploadBusy.into()),
        };
        self.selected(|device, state| state.order_copy_after_compute(device, state.compute_tail))?;
        let base_start = usize::try_from(offset).map_err(|_| OpError::Address)?;
        let scratch_start = usize::try_from(scratch_offset).map_err(|_| OpError::Address)?;
        let dev_slot_0 = device.arena.wrapping_byte_add(scratch_start);
        let dev_slot_1 = device.arena.wrapping_byte_add(scratch_start + slot_bytes);
        let base_addr = device.arena.wrapping_byte_add(base_start).addr() as u64;
        Ok(CompactIngressPipe {
            ctx: self,
            slot,
            base_addr,
            dev_slots: [dev_slot_0, dev_slot_1],
            slot_bytes,
            slot_compute: [0, 0],
        })
    }

    /// Orders `device.compute` after `device.staging.done`, runs `launch` on
    /// `device.compute` under the submission lock, records `after_expand`, and
    /// advances `compute_tail`. Orders `device.copy` after `device.compute`
    /// only when `order_copy` is true (i.e. when the staged slice lies below
    /// `device.plan.bytes()` and a later copy-stream upload could overlap it).
    pub(crate) fn expand_staged_ingress(
        &self,
        order_copy: bool,
        launch: impl FnOnce(
            Handle,
            &mut dyn FnMut(&'static str, Status) -> Result<(), GpuError>,
        ) -> Result<(), GpuError>,
    ) -> Result<(), GpuError> {
        self.selected(|device, state| {
            if !device.staging.done.is_null() {
                // SAFETY: `staging.done` was recorded on `device.staging.stream` for this device.
                let status =
                    unsafe { cuda_stream_wait_event(device.compute, device.staging.done, 0) };
                state.check("cudaStreamWaitEvent", status)?;
            }
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            let mut check = |op: &'static str, status: Status| state.check(op, status);
            launch(device.compute, &mut check)?;
            if !device.staging.after_expand.is_null() {
                // SAFETY: `after_expand` and `compute` belong to the selected device.
                let status =
                    unsafe { cuda_event_record(device.staging.after_expand, device.compute) };
                state.check("cudaEventRecord", status)?;
            }
            state.compute_tail = serial;
            if order_copy {
                state.order_copy_after_compute(device, serial)?;
            }
            Ok(())
        })
    }

    /// Drains `device.staging.stream` when a pre-staged payload is discarded
    /// on fallback, ensuring no background H2D overlaps later arena writes.
    pub(crate) fn drain_staged_ingress(&self) -> Result<(), GpuError> {
        self.selected(|device, state| {
            if device.staging.stream.is_null() {
                return Ok(());
            }
            // SAFETY: `staging.stream` belongs to the selected device.
            let status = unsafe { cuda_stream_synchronize(device.staging.stream) };
            state.check("cudaStreamSynchronize", status)
        })
    }
}

impl CompactIngressPipe<'_> {
    /// Device address of row `row` relative to the committed-rows base.
    pub(crate) fn row_addr(&self, row: usize) -> Result<u64, GpuError> {
        let byte = (row as u64).checked_mul(32).ok_or(OpError::Address)?;
        self.base_addr
            .checked_add(byte)
            .ok_or_else(|| OpError::Address.into())
    }

    /// Launches a compute-stream kernel ordered after prior compute launches.
    pub(crate) fn launch_compute(
        &mut self,
        op: &'static str,
        launch: impl FnOnce(Handle) -> Status,
    ) -> Result<(), GpuError> {
        self.ctx.selected(|device, state| {
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            let status = launch(device.compute);
            state.check(op, status)?;
            state.compute_tail = serial;
            Ok(())
        })
    }

    /// Fills the next pinned upload slot with `bytes`, and if `fill` returns
    /// `Ok(true)`, DMAs it into the corresponding device scratch slot on
    /// `device.copy` and runs `launch(dev_slot_addr, compute_stream)` after
    /// the DMA completes. Returning `Ok(false)` skips both DMA and kernel.
    pub(crate) fn send_and_compute(
        &mut self,
        bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<bool, GpuError>,
        op: &'static str,
        launch: impl FnOnce(u64, Handle) -> Status,
    ) -> Result<(), GpuError> {
        if bytes == 0 || bytes > self.slot_bytes {
            return Err(OpError::Address.into());
        }
        let s = *self.slot;
        self.ctx.wait_for_slot(s)?;
        let device = self.ctx.device();
        let buffer = &device.uploads[s];
        // SAFETY: `self.slot` excludes concurrent slot writers, `wait_for_slot`
        // confirmed the previous DMA finished, and `bytes <= slot_bytes <= upload_slot_bytes`.
        let host = unsafe { std::slice::from_raw_parts_mut(buffer.host.cast::<u8>(), bytes) };
        let proceed = match fill(host) {
            Ok(proceed) => proceed,
            Err(error) => {
                let _ = self.ctx.sync();
                return Err(error);
            }
        };
        if !proceed {
            return Ok(());
        }
        let dev_slot = self.dev_slots[s];
        let dev_addr = dev_slot.addr() as u64;
        let prior_compute = self.slot_compute[s];
        let new_serial = self.ctx.selected(|device, state| {
            state.order_copy_after_compute(device, prior_compute)?;
            // SAFETY: `dev_slot` spans `slot_bytes >= bytes` inside the arena,
            // `self.slot` is held, and `order_copy_after_compute` ensures the
            // prior compute kernel reading `dev_slot` finishes before overwrite.
            let transfer = unsafe { state.enqueue_copy_slot(device, s, dev_slot, bytes)? };
            // SAFETY: `self.slot` is held so `done` names `transfer` on `device.copy`.
            let status = unsafe {
                cuda_stream_wait_event(device.compute, device.uploads[transfer.slot].done, 0)
            };
            state.check("cudaStreamWaitEvent", status)?;
            state.compute_waited_copy = state.compute_waited_copy.max(transfer.serial);
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            let status = launch(dev_addr, device.compute);
            state.check(op, status)?;
            state.compute_tail = serial;
            Ok(serial)
        })?;
        self.slot_compute[s] = new_serial;
        *self.slot ^= 1;
        Ok(())
    }

    /// Fills the next pinned upload slot up to `slot_bytes` via `fill`, and if
    /// `fill` returns `Ok(Some((bytes, meta)))` with `bytes > 0`, DMAs `bytes`
    /// into the corresponding device scratch slot on `device.copy` and runs
    /// `launch(dev_slot_addr, meta, compute_stream)` after the DMA completes.
    pub(crate) fn send_packed_and_compute<M>(
        &mut self,
        fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, GpuError>,
        op: &'static str,
        launch: impl FnOnce(u64, M, Handle) -> Status,
    ) -> Result<(), GpuError> {
        let s = *self.slot;
        self.ctx.wait_for_slot(s)?;
        let device = self.ctx.device();
        let buffer = &device.uploads[s];
        // SAFETY: `self.slot` excludes concurrent slot writers, `wait_for_slot`
        // confirmed the previous DMA finished, and `slot_bytes <= upload_slot_bytes`.
        let host =
            unsafe { std::slice::from_raw_parts_mut(buffer.host.cast::<u8>(), self.slot_bytes) };
        let Some((bytes, meta)) = (match fill(host) {
            Ok(res) => res,
            Err(error) => {
                let _ = self.ctx.sync();
                return Err(error);
            }
        }) else {
            return Ok(());
        };
        if bytes == 0 {
            return Ok(());
        }
        if bytes > self.slot_bytes {
            return Err(OpError::Address.into());
        }
        let dev_slot = self.dev_slots[s];
        let dev_addr = dev_slot.addr() as u64;
        let prior_compute = self.slot_compute[s];
        let new_serial = self.ctx.selected(|device, state| {
            state.order_copy_after_compute(device, prior_compute)?;
            // SAFETY: `dev_slot` spans `slot_bytes >= bytes` inside the arena,
            // `self.slot` is held, and `order_copy_after_compute` ensures the
            // prior compute kernel reading `dev_slot` finishes before overwrite.
            let transfer = unsafe { state.enqueue_copy_slot(device, s, dev_slot, bytes)? };
            // SAFETY: `self.slot` is held so `done` names `transfer` on `device.copy`.
            let status = unsafe {
                cuda_stream_wait_event(device.compute, device.uploads[transfer.slot].done, 0)
            };
            state.check("cudaStreamWaitEvent", status)?;
            state.compute_waited_copy = state.compute_waited_copy.max(transfer.serial);
            let serial = state.compute_tail.checked_add(1).ok_or(OpError::Sequence)?;
            let status = launch(dev_addr, meta, device.compute);
            state.check(op, status)?;
            state.compute_tail = serial;
            Ok(serial)
        })?;
        self.slot_compute[s] = new_serial;
        *self.slot ^= 1;
        Ok(())
    }

    /// Waits for all prior compute work on the scratch slots, then streams
    /// `bytes` verbatim into `[dst_offset .. dst_offset + bytes.len())` on
    /// `device.copy` and orders subsequent compute after the final DMA.
    pub(crate) fn stream_verbatim(
        &mut self,
        dst_offset: u64,
        bytes: &[u8],
    ) -> Result<(), GpuError> {
        const FILL: usize = 1 << 20;
        let device = self.ctx.device();
        if dst_offset
            .checked_add(bytes.len() as u64)
            .is_none_or(|end| end > device.plan.bytes())
        {
            return Err(OpError::Address.into());
        }
        if bytes.is_empty() {
            return Ok(());
        }
        self.ctx
            .selected(|device, state| state.order_copy_after_compute(device, state.compute_tail))?;
        let start = usize::try_from(dst_offset).map_err(|_| OpError::Address)?;
        let mut at = 0;
        let mut last = None;
        while at < bytes.len() {
            let len = self.slot_bytes.min(bytes.len() - at);
            let s = *self.slot;
            self.ctx.wait_for_slot(s)?;
            let buffer = &device.uploads[s];
            // SAFETY: `self.slot` is held and `wait_for_slot` confirmed prior DMA completion.
            let host = unsafe { std::slice::from_raw_parts_mut(buffer.host.cast::<u8>(), len) };
            let src = &bytes[at..at + len];
            host.par_chunks_mut(FILL)
                .zip(src.par_chunks(FILL))
                .for_each(|(dst, src)| dst.copy_from_slice(src));
            let transfer = self.ctx.selected(|device, state| {
                // SAFETY: `[start + at .. start + at + len)` was bounds-checked above.
                unsafe {
                    state.enqueue_copy_slot(
                        device,
                        s,
                        device.arena.wrapping_byte_add(start + at),
                        len,
                    )
                }
            })?;
            last = Some(transfer);
            *self.slot ^= 1;
            at += len;
        }
        if let Some(last) = last {
            self.ctx.selected(|device, state| {
                // SAFETY: `self.slot` is still held, so `done` names `last`.
                let status = unsafe {
                    cuda_stream_wait_event(device.compute, device.uploads[last.slot].done, 0)
                };
                state.check("cudaStreamWaitEvent", status)?;
                state.compute_waited_copy = state.compute_waited_copy.max(last.serial);
                Ok(())
            })?;
        }
        Ok(())
    }
}
