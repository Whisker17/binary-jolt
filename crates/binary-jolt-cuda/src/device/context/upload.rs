use rayon::prelude::*;

use super::*;

/// Minimum tail length before `stage_region` switches from host H2D to device fill.
const MIN_CONSTANT_TAIL_BYTES: usize = 16 << 20;
/// Maximum bytes per double-buffered H2D slice so host fills overlap copy-stream DMA.
pub(in crate::device) const STAGE_CHUNK_BYTES: usize = 8 << 20;
/// Bytes one host thread copies into a pinned slot at a time (16 tasks per 8 MiB slice).
const STAGE_FILL_BYTES: usize = 512 << 10;
#[cfg(feature = "cuda")]
const CONSTANT_TAIL_SEED_BYTES: usize = 1 << 20;
/// Retain a small H2D prefix on all-zero regions so ingress telemetry records H2D work.
const MIN_ZERO_PREFIX_BYTES: usize = 4096;

impl ProofContext {
    /// Copies `words` to arena byte `offset` through the pinned upload slots,
    /// one slot at a time, ordering the copy and compute streams with CUDA
    /// events. Large constant-row tails (including zero padding sheets) are
    /// filled on the copy stream after verifying every tail row.
    pub(crate) fn stage_region(&self, offset: u64, words: &[u64]) -> Result<(), GpuError> {
        let bytes = bytes_of(words);
        #[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
        if !self.device().host_arena.is_empty() {
            let state = lock(&self.inner.state);
            state.healthy()?;
            let arena = self.arena_address(offset, bytes.len())?;
            // SAFETY: `arena_address` validated `offset..offset + bytes.len()` within `host_arena`.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr(), arena.cast::<u8>(), bytes.len());
            }
            crate::device::telemetry::copied(MEMCPY_HOST_TO_DEVICE, bytes.len());
            return Ok(());
        }
        if let Some((tail_start_rows, tail_row)) = detect_constant_row_tail(words) {
            return self.stage_region_with_constant_tail(offset, bytes, tail_start_rows, tail_row);
        }
        self.stage_bytes(None, offset, bytes.len(), bytes.len(), 1, copy_from(bytes))
    }

    fn stage_region_with_constant_tail(
        &self,
        offset: u64,
        bytes: &[u8],
        tail_start_rows: usize,
        tail_row: [u64; 4],
    ) -> Result<(), GpuError> {
        let total = bytes.len();
        let device = self.device();
        if offset
            .checked_add(total as u64)
            .is_none_or(|end| end > device.plan.bytes())
        {
            return Err(OpError::Address.into());
        }
        let start = usize::try_from(offset).map_err(|_| OpError::Address)?;
        let tail_start_bytes = tail_start_rows * size_of::<[u64; 4]>();
        if tail_row == [0; 4] {
            let prefix_bytes = tail_start_bytes.max(MIN_ZERO_PREFIX_BYTES.min(total));
            let zero_bytes = total - prefix_bytes;
            self.stage_bytes(
                None,
                offset,
                prefix_bytes,
                prefix_bytes,
                1,
                copy_from(&bytes[..prefix_bytes]),
            )?;
            if zero_bytes == 0 {
                return Ok(());
            }
            let slot = device.upload_next.lock()?;
            return self.selected(|device, state| {
                // SAFETY: `offset..offset + total` was validated against the arena,
                // `prefix_bytes` is already ordered on `device.copy`, and `slot`
                // excludes concurrent copy-stream slot recorders.
                let transfer = unsafe {
                    state.enqueue_copy_zero(
                        device,
                        device.arena.wrapping_byte_add(start + prefix_bytes),
                        zero_bytes,
                        *slot,
                    )?
                };
                // SAFETY: `upload_next` is held, so `done` names `transfer` on `device.copy`.
                let status = unsafe {
                    cuda_stream_wait_event(device.compute, device.uploads[transfer.slot].done, 0)
                };
                state.check("cudaStreamWaitEvent", status)?;
                state.compute_waited_copy = state.compute_waited_copy.max(transfer.serial);
                Ok(())
            });
        }
        #[cfg(feature = "cuda")]
        {
            let tail_total = total - tail_start_bytes;
            let seed_bytes = CONSTANT_TAIL_SEED_BYTES.min(tail_total);
            let prefix_and_seed = tail_start_bytes + seed_bytes;
            self.stage_bytes(
                None,
                offset,
                prefix_and_seed,
                prefix_and_seed,
                1,
                copy_from(&bytes[..prefix_and_seed]),
            )?;
            if seed_bytes == tail_total {
                return Ok(());
            }
            let slot = device.upload_next.lock()?;
            self.selected(|device, state| {
                // SAFETY: `tail_start_bytes..total` lies inside the validated arena,
                // its first `seed_bytes` are already queued on `device.copy`, and
                // `slot` excludes concurrent copy-stream slot recorders.
                let transfer = unsafe {
                    state.enqueue_copy_d2d_repeat(
                        device,
                        device.arena.wrapping_byte_add(start + tail_start_bytes),
                        seed_bytes,
                        tail_total,
                        *slot,
                    )?
                };
                // SAFETY: `upload_next` is held, so `done` names `transfer` on `device.copy`.
                let status = unsafe {
                    cuda_stream_wait_event(device.compute, device.uploads[transfer.slot].done, 0)
                };
                state.check("cudaStreamWaitEvent", status)?;
                state.compute_waited_copy = state.compute_waited_copy.max(transfer.serial);
                Ok(())
            })
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = (start, tail_start_bytes);
            self.stage_bytes(None, offset, bytes.len(), bytes.len(), 1, copy_from(bytes))
        }
    }

    /// Copies the bytes of `source` into the start of `table` through the
    /// pinned upload slots and zeroes the rest of its last element, ordering
    /// compute consumers after the copy via CUDA events. Host threads fill one
    /// slot in parallel while the copy engine sends the other, so a large input
    /// needs neither a pageable copy nor a host repack into the table's element
    /// type. `source` must cover every element but the last one in full.
    pub(crate) fn stage_table<T: DeviceCopy, S: DeviceCopy>(
        &self,
        table: &DeviceTable<T>,
        source: &[S],
    ) -> Result<(), GpuError> {
        let bytes = bytes_of(source);
        let (index, offset, total) = self.staged_extent(table, bytes.len())?;
        self.stage_bytes(Some(index), offset, bytes.len(), total, 1, copy_from(bytes))
    }

    /// Copies `bytes` raw bytes from `source` into arena byte `offset` of table
    /// `index` through the double-buffered pinned upload slots on `device.copy`.
    ///
    /// # Safety
    /// `source` must stay readable for `bytes` bytes until this call returns,
    /// and table `index` must exclusively own `offset..offset + bytes`.
    pub(super) unsafe fn stage_raw_table_at(
        &self,
        index: usize,
        offset: u64,
        source: *const u8,
        bytes: usize,
    ) -> Result<(), GpuError> {
        let src = RawSource(source);
        self.stage_bytes(Some(index), offset, bytes, bytes, 1, move |at, slot| {
            if slot.len() <= STAGE_FILL_BYTES {
                // SAFETY: `at + slot.len() <= bytes` and `slot` does not overlap `source`.
                unsafe {
                    ptr::copy_nonoverlapping(src.ptr().add(at), slot.as_mut_ptr(), slot.len());
                }
            } else {
                slot.par_chunks_mut(STAGE_FILL_BYTES)
                    .enumerate()
                    .for_each(|(chunk_idx, dst)| {
                        let off = at + chunk_idx * STAGE_FILL_BYTES;
                        // SAFETY: disjoint slices of `slot` within `at..at + slot.len() <= bytes`.
                        unsafe {
                            let from = src.ptr().add(off);
                            ptr::copy_nonoverlapping(from, dst.as_mut_ptr(), dst.len());
                        }
                    });
            }
            Ok::<_, GpuError>(())
        })
    }

    /// Fills the start of `table` with `count` values of `S` that `fill`
    /// writes straight into the pinned upload slots, and zeroes the rest of its
    /// last element, ordering compute consumers after the copy via CUDA events.
    /// `fill(first, values)` writes values `first..first + values.len()`; the
    /// calls come in order, one slot at a time, while the copy engine sends the
    /// slot before. `values` arrive initialized (see [`Device::new`](crate::device::Device::new))
    /// but hold stale data, so a successful call writes all of them. A failing
    /// call stops the staging: its error returns after both streams drain, and
    /// the table holds a prefix of the values.
    pub(crate) fn stage_with<T: DeviceCopy, S: DeviceCopy, E: From<GpuError>>(
        &self,
        table: &DeviceTable<T>,
        count: usize,
        mut fill: impl FnMut(usize, &mut [S]) -> Result<(), E>,
    ) -> Result<(), E> {
        let size = size_of::<S>().max(1);
        let filled = count
            .checked_mul(size)
            .ok_or(GpuError::from(OpError::Address))?;
        let (index, offset, total) = self.staged_extent(table, filled)?;
        self.stage_bytes(Some(index), offset, filled, total, size, |at, bytes| {
            if !bytes.len().is_multiple_of(size) || !bytes.as_ptr().cast::<S>().is_aligned() {
                return Err(GpuError::from(OpError::Address).into());
            }
            // SAFETY: the slot bytes are initialized, aligned for `S` and hold
            // whole values, and every bit pattern is a valid `DeviceCopy` value;
            // the view borrows `bytes` exclusively.
            let values = unsafe {
                std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<S>(), bytes.len() / size)
            };
            fill(at / size, values)
        })
    }

    /// The table index, arena offset and byte length of `table` when it takes
    /// `bytes` of staged input: every element but the last in full.
    fn staged_extent<T: DeviceCopy>(
        &self,
        table: &DeviceTable<T>,
        bytes: usize,
    ) -> Result<(usize, u64, usize), GpuError> {
        if !self.same_context(&table.ctx) {
            return Err(OpError::ForeignTable.into());
        }
        let index = writable_index(table)?;
        let total = byte_len::<T>(table.len())?;
        if bytes > total || total - bytes >= size_of::<T>().max(1) {
            return Err(OpError::Capacity {
                needed: bytes,
                capacity: total,
            }
            .into());
        }
        let offset = table
            .device()
            .addr()
            .checked_sub(self.device().arena.addr())
            .ok_or(OpError::Address)?;
        Ok((index, offset as u64, total))
    }

    /// Sends `total` bytes to arena byte `offset` through the pinned upload
    /// slots, ordering copy after prior compute and subsequent compute after
    /// the final copy with CUDA events. Bytes `at..` of a slot that lie below
    /// `filled` come from `fill(at, bytes)`, and the rest of the slot is zero.
    /// A slot holds a multiple of `unit` bytes, so `fill` never splits a value.
    /// The bytes `fill` receives are initialized from allocation on (see
    /// [`Device::new`](crate::device::Device::new)), so slicing a slot needs no zeroing
    /// per proof.
    /// A failing `fill` returns its error after both streams drain.
    fn stage_bytes<E: From<GpuError>>(
        &self,
        table: Option<usize>,
        offset: u64,
        filled: usize,
        total: usize,
        unit: usize,
        mut fill: impl FnMut(usize, &mut [u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        let device = self.device();
        let unit = unit.max(1);
        if filled > total
            || offset
                .checked_add(total as u64)
                .is_none_or(|end| end > device.plan.bytes())
        {
            return Err(GpuError::from(OpError::Address).into());
        }
        if total == 0 {
            return Ok(lock(&self.inner.state).healthy()?);
        }
        #[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
        if !device.host_arena.is_empty() {
            lock(&self.inner.state).healthy()?;
            let arena = self.arena_address(offset, total)?;
            // SAFETY: `arena_address` validated `offset..offset + total` within `host_arena`.
            let bytes = unsafe { std::slice::from_raw_parts_mut(arena.cast::<u8>(), total) };
            let (values, zero) = bytes.split_at_mut(filled);
            fill(0, values)?;
            zero.fill(0);
            crate::device::telemetry::copied(MEMCPY_HOST_TO_DEVICE, total);
            return Ok(());
        }
        let limit = device.upload_slot_bytes().min(STAGE_CHUNK_BYTES.max(unit));
        let chunk = limit / unit * unit;
        if chunk == 0 {
            return Err(GpuError::from(OpError::Address).into());
        }
        let mut slot = device.upload_next.lock()?;
        self.selected(|device, state| {
            let prior_compute = match table {
                Some(index) => state
                    .prior_uses(index, &device.plan.tables[index])
                    .map(|access| access.compute)
                    .max()
                    .unwrap_or(0),
                None => state.compute_tail,
            };
            state.order_copy_after_compute(device, prior_compute)
        })?;
        let start = usize::try_from(offset).map_err(|_| GpuError::from(OpError::Address))?;
        let mut at = 0;
        let mut last = None;
        while at < total {
            let len = chunk.min(total - at);
            self.wait_for_slot(*slot)?;
            let buffer = &device.uploads[*slot];
            // SAFETY: the staging guard excludes other users of the slots, the
            // slot's previous DMA is complete, and the slot holds `chunk >= len`
            // bytes, which `Device::new` initialized and which have since been
            // written only with padding-free `DeviceCopy` values.
            let host = unsafe { std::slice::from_raw_parts_mut(buffer.host.cast::<u8>(), len) };
            let (values, zero) = host.split_at_mut(filled.saturating_sub(at).min(len));
            if let Err(error) = fill(at, values) {
                let _ = self.sync();
                return Err(error);
            }
            zero.fill(0);
            let transfer = self.selected(|device, state| {
                // SAFETY: the plan holds the destination range checked above and
                // `upload_next` excludes other slot writers after `wait_for_slot`.
                unsafe {
                    state.enqueue_copy_slot(
                        device,
                        *slot,
                        device.arena.wrapping_byte_add(start + at),
                        len,
                    )
                }
            })?;
            last = Some(transfer);
            *slot ^= 1;
            at += len;
        }
        if let Some(last) = last {
            self.selected(|device, state| {
                // SAFETY: `upload_next` is still held, so `done` names `last`'s
                // recording on `device.copy`. `cudaStreamWaitEvent` snapshots it
                // so compute launches and D2H syncs observe the DMA without
                // blocking the host.
                let status = unsafe {
                    cuda_stream_wait_event(device.compute, device.uploads[last.slot].done, 0)
                };
                state.check("cudaStreamWaitEvent", status)?;
                state.compute_waited_copy = state.compute_waited_copy.max(last.serial);
                if let Some(index) = table {
                    state.uses[index].copy = Some(last);
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}

/// Detects a verified constant 32-byte (`[u64; 4]`) tail of at least
/// `MIN_CONSTANT_TAIL_BYTES` by scanning backwards from the end in disjoint
/// doubling windows and stopping at the first differing row. On a dense table
/// the end check rejects in two loads without entering Rayon.
fn detect_constant_row_tail(words: &[u64]) -> Option<(usize, [u64; 4])> {
    const BLOCK_ROWS: usize = (1 << 20) / size_of::<[u64; 4]>();
    let total_bytes = size_of_val(words);
    if total_bytes < MIN_CONSTANT_TAIL_BYTES || !words.len().is_multiple_of(4) {
        return None;
    }
    let rows = words.as_chunks::<4>().0;
    let n = rows.len();
    let min_tail_rows = MIN_CONSTANT_TAIL_BYTES / size_of::<[u64; 4]>();
    let tail = rows[n - 1];
    if rows[n - 2] != tail || rows[n - min_tail_rows] != tail {
        return None;
    }
    let mut end = n;
    let mut window = min_tail_rows;
    let mut tail_start = 0;
    while end > 0 {
        let start = end.saturating_sub(window);
        let slice = &rows[start..end];
        let last_diff_block = slice
            .par_chunks(BLOCK_ROWS)
            .enumerate()
            .filter_map(|(block_idx, block)| {
                block.iter().any(|&row| row != tail).then_some(block_idx)
            })
            .max();
        if let Some(block_idx) = last_diff_block {
            let base = start + block_idx * BLOCK_ROWS;
            let limit = (base + BLOCK_ROWS).min(end);
            let offset = rows[base..limit]
                .iter()
                .rposition(|&row| row != tail)
                .map_or(0, |pos| pos + 1);
            tail_start = base + offset;
            break;
        }
        end = start;
        window = window.saturating_mul(2);
    }
    (n - tail_start >= min_tail_rows).then_some((tail_start, tail))
}

#[derive(Clone, Copy)]
struct RawSource(*const u8);

// SAFETY: `stage_raw_table_at` completes every read before returning and its
// caller guarantees `source..source + bytes` stays valid for shared reads.
unsafe impl Send for RawSource {}
// SAFETY: `stage_raw_table_at` performs only shared reads of `source..source + bytes`.
unsafe impl Sync for RawSource {}

impl RawSource {
    fn ptr(self) -> *const u8 {
        self.0
    }
}

/// A staging fill that copies `source[at..]` into each slot in parallel chunks.
fn copy_from(source: &[u8]) -> impl FnMut(usize, &mut [u8]) -> Result<(), GpuError> + '_ {
    move |at, slot| {
        let source = source.get(at..at + slot.len()).ok_or(OpError::Address)?;
        if slot.len() <= STAGE_FILL_BYTES {
            slot.copy_from_slice(source);
        } else {
            slot.par_chunks_mut(STAGE_FILL_BYTES)
                .zip(source.par_chunks(STAGE_FILL_BYTES))
                .for_each(|(slot, source)| slot.copy_from_slice(source));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[cfg(not(feature = "cuda"))]
    use std::{error::Error, sync::mpsc, time::Duration};

    use super::*;

    // keep: (c) constant-tail detection verifies every row in the tail and rejects single-row perturbations
    #[test]
    fn constant_row_tail_detection_is_exact() {
        let rows = (MIN_CONSTANT_TAIL_BYTES / 32) + 40_000;
        let tail = [11_u64, 22, 33, 44];
        let mut words = vec![0_u64; rows * 4];
        words.as_chunks_mut::<4>().0.fill(tail);
        assert_eq!(detect_constant_row_tail(&words), Some((0, tail)));

        // Mutate a row in the prefix outside the 16 MiB tail.
        words[35_000 * 4] = 99;
        assert_eq!(detect_constant_row_tail(&words), Some((35_001, tail)));

        // Mutate a single row inside the 16 MiB tail (not at a probe point): must reject.
        let inner = (rows - 10_000) * 4;
        words[inner] ^= 1;
        assert_eq!(detect_constant_row_tail(&words), None);
    }

    // keep: (c) zero-tail stage_region retains an H2D prefix and fences compute after copy-stream memset
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn zero_tail_stage_region_orders_copy_and_compute() -> Result<(), Box<dyn Error>> {
        use crate::device::{Device, Shape};

        let shape = Shape::new(22, 1, Vec::new());
        let device = Device::emulated(&shape)?;
        let ctx = device.begin()?;
        let zero_words = vec![0_u64; (MIN_CONSTANT_TAIL_BYTES + 4096) / 8];
        ctx.stage_region(0, &zero_words)?;
        {
            let state = lock(&ctx.inner.state);
            // Prefix H2D (1) + copy-stream memset (1).
            assert_eq!(state.copy_tail, 2);
            assert_eq!(state.compute_waited_copy, 2);
        }
        drop(ctx);
        assert!(device.begin().is_ok());
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    type UploadResult = Result<(), Box<dyn Error + Send + Sync>>;

    #[cfg(not(feature = "cuda"))]
    fn bounded(run: fn() -> UploadResult) -> UploadResult {
        let (done, result) = mpsc::channel();
        drop(std::thread::spawn(move || {
            let _ = done.send(run());
        }));
        result.recv_timeout(Duration::from_secs(30))?
    }

    // keep: (b) a staged upload must reject re-entry only on its own device
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn staged_upload_reentry_is_device_local() -> UploadResult {
        use crate::device::{Device, PinnedUpload, Shape, UPLOAD_SLOT_CAP_BYTES};

        bounded(|| {
            let len = UPLOAD_SLOT_CAP_BYTES / size_of::<u64>() + 1;
            let mut shape = Shape::new(23, 1, Vec::new());
            let id = shape.table::<u64>(len, 0..=0)?;
            let ctx = Device::emulated(&shape)?.begin()?;
            let upload = PinnedUpload::new(&ctx, len)?;
            let other = PinnedUpload::new(&Device::emulated(&shape)?.begin()?, len)?;
            let words = vec![1_u64; len];
            let small = &words[..16];
            let busy = Some(GpuError::Op(OpError::UploadBusy));
            for values in [small, words.as_slice()] {
                let held = upload.stage(values)?;
                drop(other.upload(id, small)?);
                let second = other.stage(small)?;
                assert_eq!(upload.upload(id, small).err(), busy);
                assert_eq!(upload.upload(id, &words).err(), busy);
                assert_eq!(DeviceTable::from_host(&ctx, id, &words).err(), busy);
                drop(held);
                drop(upload.upload(id, small)?);
                drop(upload.upload(id, &words)?);
                drop(DeviceTable::from_host(&ctx, id, &words)?);
                drop(second);
            }
            Ok(())
        })
    }

    // keep: (c) uploads larger than the 16 MiB slab pipeline in 8 MiB chunks across copy slots
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn large_uploads_pipeline_across_copy_stream_slots() -> UploadResult {
        bounded(check_upload_pipeline)
    }

    #[cfg(not(feature = "cuda"))]
    fn check_upload_pipeline() -> UploadResult {
        use crate::device::{emulation, Device, PinnedUpload, Shape, UPLOAD_SLOT_CAP_BYTES};

        let words_len = UPLOAD_SLOT_CAP_BYTES / size_of::<u64>() + 1024;
        let mut shape = Shape::new(23, 1, Vec::new());
        let first = shape.table::<u64>(words_len, 0..=0)?;
        let second = shape.table::<u64>(words_len, 0..=0)?;
        let device = Device::emulated(&shape)?;
        let ctx = device.begin()?;
        assert_eq!(ctx.device().upload_slot_bytes(), UPLOAD_SLOT_CAP_BYTES);
        assert!(ctx.device().plan.upload_bytes() > UPLOAD_SLOT_CAP_BYTES);
        let table = ctx.reserve(first, words_len)?;
        let words = vec![0x5a_u64; words_len];

        ctx.stage_table(&table, &words)?;
        assert_eq!(lock(&ctx.inner.state).copy_tail, 3);
        assert_eq!(lock(&ctx.inner.state).compute_waited_copy, 3);

        ctx.write_host(&table, &words)?;
        assert_eq!(lock(&ctx.inner.state).copy_tail, 6);
        assert_eq!(lock(&ctx.inner.state).compute_waited_copy, 6);

        let upload = PinnedUpload::<u64>::new(&ctx, words_len)?;
        let uploaded = upload.upload(second, &words)?;
        assert_eq!(lock(&ctx.inner.state).copy_tail, 9);
        assert_eq!(lock(&ctx.inner.state).compute_waited_copy, 9);
        drop(uploaded);

        let staged = upload.stage(&words)?.submit(second)?;
        assert_eq!(lock(&ctx.inner.state).copy_tail, 12);
        assert_eq!(lock(&ctx.inner.state).compute_waited_copy, 12);

        let held = upload.stage(&words[..16])?;
        assert!(matches!(
            upload.stage(&words[..16]),
            Err(GpuError::Op(OpError::UploadBusy))
        ));
        let (signal, contended) = mpsc::channel();
        *lock(&ctx.device().upload_next.contention) = Some(signal);
        std::thread::scope(|scope| -> UploadResult {
            let worker = scope.spawn(|| {
                emulation::enable();
                ctx.write_host(&table, &words)
            });
            contended.recv_timeout(Duration::from_secs(10))?;
            drop(held);
            worker.join().map_err(|_| "upload worker panicked")??;
            Ok(())
        })?;
        assert_eq!(lock(&ctx.inner.state).copy_tail, 15);
        assert_eq!(lock(&ctx.inner.state).compute_waited_copy, 15);
        drop((staged, upload, table, ctx));
        assert!(device.begin().is_ok());
        Ok(())
    }

    // keep: (b) write_host falls back to host_copy when upload slots are smaller than one staging chunk
    #[cfg(not(feature = "cuda"))]
    #[test]
    fn write_host_skips_tiny_upload_slots() -> Result<(), Box<dyn Error>> {
        use crate::device::{Device, Shape};

        let mut shape = Shape::new(6, 1, Vec::new());
        let id = shape.table::<u64>(4096, 0..=0)?;
        let device = Device::emulated(&shape)?;
        let ctx = device.begin()?;
        assert!(ctx.device().upload_slot_bytes() < STAGE_CHUNK_BYTES);
        let table = ctx.reserve(id, 4096)?;
        let words = vec![0x5a_u64; 4096];

        ctx.write_host(&table, &words)?;
        assert_eq!(lock(&ctx.inner.state).copy_tail, 0);

        drop((table, ctx));
        assert!(device.begin().is_ok());
        Ok(())
    }
}
