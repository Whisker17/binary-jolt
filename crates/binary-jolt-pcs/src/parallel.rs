use binary_jolt_verifier::whir::{
    error::{try_vec, WhirError, WhirPart},
    merkle::Digest,
};
use rayon::prelude::*;
use std::mem::{size_of, size_of_val, ManuallyDrop, MaybeUninit};
use std::sync::Arc;

mod tree;
pub(crate) use tree::{par_init_coset_tiles_reuse, TreeSubtrees, MAX_SUBTREE_LOG};

pub(crate) const MIN_TASK: usize = 4096;

const COLLECT_PAR_CHUNK: usize = 1024;
const LARGE_ALLOCATION_BYTES: usize = 64 * 1024 * 1024;
const LARGE_CHUNK_BYTES: usize = 2 * 1024 * 1024;

/// Requests transparent huge pages for the interior of a large buffer on Linux x86-64.
pub fn advise_large_buffer<T>(buffer: &mut [T]) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if size_of_val(buffer) >= 2 * LARGE_CHUNK_BYTES {
        crate::prefault::advise_large_allocation(buffer);
    }
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = buffer;
}

/// Releases physical pages of large exclusively owned zero-valid `u64` and `[u64; 4]`
/// slabs in parallel under Linux shared `mmap_lock` before dropping them.
pub fn release_large_slabs(u64_slabs: &mut [&mut [u64]], row_slabs: &mut [&mut [[u64; 4]]]) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    crate::prefault::release_large_slabs(u64_slabs, row_slabs);
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let _ = (u64_slabs, row_slabs);
}

/// Concatenates `parts` into `out` in parallel, reusing `out`'s existing capacity
/// when large enough so repeated chunks avoid fresh page faults.
#[expect(
    unsafe_code,
    reason = "each worker initializes its disjoint slice of `out`'s spare capacity"
)]
pub fn par_concat_into<T: Copy + Send + Sync>(parts: &[Vec<T>], out: &mut Vec<T>) {
    out.clear();
    let total: usize = parts.iter().map(Vec::len).sum();
    if total == 0 {
        return;
    }
    if out.capacity() < total {
        out.reserve_exact(total);
    }
    let mut dst = &mut out.spare_capacity_mut()[..total];
    let mut tasks = Vec::with_capacity(parts.len());
    for part in parts {
        let (head, tail) = std::mem::take(&mut dst).split_at_mut(part.len());
        dst = tail;
        if !part.is_empty() {
            tasks.push((head, part.as_slice()));
        }
    }
    tasks.into_par_iter().for_each(|(head, src)| {
        let _ = head.write_copy_of_slice(src);
    });
    // SAFETY: the disjoint slices partition `0..total`, and the joined parallel
    // traversal wrote every element of each non-empty slice before `set_len`.
    unsafe { out.set_len(total) };
}

pub(crate) fn enabled(len: usize) -> bool {
    len >= 2 * MIN_TASK && rayon::current_num_threads() > 1
}

#[expect(
    clippy::unwrap_used,
    reason = "the fresh allocation has no other strong or weak references"
)]
fn fresh_arc_slots<V>(
    out: &mut Arc<[MaybeUninit<V>]>,
    chunk: usize,
) -> (&mut [MaybeUninit<V>], usize) {
    let slots = Arc::get_mut(out).unwrap();
    if size_of_val(slots) < LARGE_ALLOCATION_BYTES {
        return (slots, chunk);
    }
    advise_large_buffer(slots);
    (slots, chunk.max(LARGE_CHUNK_BYTES / size_of::<V>()))
}

/// Collects `value(index)` for `0..count` into an `Arc<[V]>` in index order.
///
/// Workers write directly into the shared allocation without an intermediate
/// vector or a serial copy. On success, `value` is invoked once per index in
/// `0..count`, including for zero-sized elements; an initializer panic may
/// unwind before remaining indices are visited.
#[expect(
    unsafe_code,
    reason = "initializes a fresh Arc<[MaybeUninit<V>]> slice in parallel"
)]
pub fn par_collect_arc<V: Copy + Send>(
    count: usize,
    value: impl Fn(usize) -> V + Send + Sync,
) -> Arc<[V]> {
    let mut out = Arc::<[V]>::new_uninit_slice(count);
    let (slots, chunk) = fresh_arc_slots(&mut out, COLLECT_PAR_CHUNK);
    slots
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(chunk_index, destination)| {
            let base = chunk_index * chunk;
            for (offset, slot) in destination.iter_mut().enumerate() {
                let _ = slot.write(value(base + offset));
            }
        });
    // SAFETY: the disjoint chunks cover all `count` slots, and the joined
    // parallel traversal wrote every slot. A panic unwinds before this cast;
    // `Copy` elements have no drops to run in the uninitialized allocation.
    unsafe { out.assume_init() }
}

/// Copies the available prefix into `count` elements, padding with `pad`.
#[expect(
    unsafe_code,
    reason = "each worker initializes its disjoint slice of a fresh Arc"
)]
pub fn par_copy_arc<V: Copy + Send + Sync>(source: &[V], count: usize, pad: V) -> Arc<[V]> {
    const COPY_CHUNK: usize = 8192;
    let mut out = Arc::<[V]>::new_uninit_slice(count);
    let (slots, chunk) = fresh_arc_slots(&mut out, COPY_CHUNK);
    slots
        .par_chunks_mut(chunk)
        .enumerate()
        .for_each(|(chunk_index, destination)| {
            let start = (chunk_index * chunk).min(source.len());
            let len = destination.len().min(source.len() - start);
            let (copy, tail) = destination.split_at_mut(len);
            let _ = copy.write_copy_of_slice(&source[start..start + len]);
            for slot in tail {
                let _ = slot.write(pad);
            }
        });
    // SAFETY: after the parallel join the copied prefixes and padded tails
    // cover every element of the allocation.
    unsafe { out.assume_init() }
}

/// Destination-bound write-only cursor over uninitialized `T` slots.
/// Progress is tracked locally on the writer and verified against the original
/// slice pointer and length before any caller exposes initialized memory.
pub(crate) struct SliceWriter<'a, T: Copy> {
    buf: &'a mut [MaybeUninit<T>],
    written: usize,
}

#[inline]
fn run_writer<T: Copy, R>(
    buf: &mut [MaybeUninit<T>],
    part: WhirPart,
    f: impl FnOnce(&mut SliceWriter<'_, T>) -> Result<R, WhirError>,
) -> Result<R, WhirError> {
    let expected_ptr = buf.as_ptr();
    let expected_len = buf.len();
    let mut writer = SliceWriter::new(buf);
    let result = f(&mut writer)?;
    if !writer.is_complete_for(expected_ptr, expected_len) {
        let actual = if std::ptr::eq(writer.buf.as_ptr(), expected_ptr) {
            writer.written
        } else {
            0
        };
        return Err(WhirError::Shape {
            part,
            expected: expected_len,
            actual,
        });
    }
    Ok(result)
}

/// Initializes `buf[..len]` through a verified [`SliceWriter`] and returns the
/// initialized prefix as `&[T]`.
#[expect(
    unsafe_code,
    reason = "run_writer verifies every slot in buf[..len] was written"
)]
#[inline]
pub(crate) fn fill_stack_slice<T: Copy>(
    buf: &mut [MaybeUninit<T>],
    len: usize,
    part: WhirPart,
    f: impl FnOnce(&mut SliceWriter<'_, T>) -> Result<(), WhirError>,
) -> Result<&[T], WhirError> {
    let cap = buf.len();
    let slot = buf.get_mut(..len).ok_or(WhirError::Shape {
        part,
        expected: cap,
        actual: len,
    })?;
    run_writer(slot, part, f)?;
    // SAFETY: `run_writer` verified all `len` slots of `slot` were written.
    Ok(unsafe { std::slice::from_raw_parts(slot.as_ptr().cast::<T>(), len) })
}

impl<'a, T: Copy> SliceWriter<'a, T> {
    #[inline]
    fn new(buf: &'a mut [MaybeUninit<T>]) -> Self {
        Self { buf, written: 0 }
    }

    #[inline]
    fn is_complete_for(&self, expected_ptr: *const MaybeUninit<T>, expected_len: usize) -> bool {
        self.buf.len() == expected_len
            && self.written == expected_len
            && (expected_len == 0 || std::ptr::eq(self.buf.as_ptr(), expected_ptr))
    }

    #[inline]
    fn require_empty(&self, part: WhirPart) -> Result<(), WhirError> {
        if self.written != 0 {
            return Err(WhirError::Shape {
                part,
                expected: 0,
                actual: self.written,
            });
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }

    #[expect(
        unsafe_code,
        reason = "elements in `0..self.written` were initialized through SliceWriter"
    )]
    #[inline]
    pub(crate) fn initialized(&self) -> &[T] {
        // SAFETY: `self.written` only advances after writing initialized `T`
        // values into `self.buf[..self.written]`.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), self.written) }
    }

    #[inline]
    pub(crate) fn extend_from_slice(&mut self, src: &[T]) -> Result<(), WhirError> {
        let end = self
            .written
            .checked_add(src.len())
            .filter(|&end| end <= self.buf.len())
            .ok_or(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.buf.len().saturating_sub(self.written),
                actual: src.len(),
            })?;
        let _ = self.buf[self.written..end].write_copy_of_slice(src);
        self.written = end;
        Ok(())
    }

    #[inline]
    pub(crate) fn copy_from_slice(&mut self, src: &[T]) -> Result<(), WhirError> {
        self.require_empty(WhirPart::Leaves)?;
        if src.len() != self.buf.len() {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.buf.len(),
                actual: src.len(),
            });
        }
        let _ = self.buf.write_copy_of_slice(src);
        self.written = self.buf.len();
        Ok(())
    }

    #[inline]
    pub(crate) fn fill_iter<I: ExactSizeIterator<Item = T>>(
        &mut self,
        iter: I,
    ) -> Result<(), WhirError> {
        self.require_empty(WhirPart::Leaves)?;
        if iter.len() != self.buf.len() {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.buf.len(),
                actual: iter.len(),
            });
        }
        let mut count = 0usize;
        for (slot, value) in self.buf.iter_mut().zip(iter) {
            let _ = slot.write(value);
            count += 1;
        }
        if count != self.buf.len() {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: self.buf.len(),
                actual: count,
            });
        }
        self.written = count;
        Ok(())
    }

    #[inline]
    pub(crate) fn fill_chunks(
        &mut self,
        chunk_size: usize,
        mut f: impl FnMut(usize, &mut SliceWriter<'_, T>) -> Result<(), WhirError>,
    ) -> Result<(), WhirError> {
        self.require_empty(WhirPart::Leaves)?;
        if chunk_size == 0 || !self.buf.len().is_multiple_of(chunk_size) {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: chunk_size,
                actual: self.buf.len(),
            });
        }
        for (idx, chunk) in self.buf.chunks_exact_mut(chunk_size).enumerate() {
            run_writer(chunk, WhirPart::Leaves, |writer| f(idx, writer))?;
        }
        self.written = self.buf.len();
        Ok(())
    }

    #[inline]
    pub(crate) fn fill_pairs<U>(
        &mut self,
        src: &[U],
        mut f: impl FnMut(&U) -> [T; 2],
    ) -> Result<(), WhirError> {
        self.require_empty(WhirPart::Leaves)?;
        if self.buf.len() != src.len() * 2 {
            return Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: src.len() * 2,
                actual: self.buf.len(),
            });
        }
        let (pairs, _) = self.buf.as_chunks_mut::<2>();
        for (dst, item) in pairs.iter_mut().zip(src) {
            let [a, b] = f(item);
            let _ = dst[0].write(a);
            let _ = dst[1].write(b);
        }
        self.written = self.buf.len();
        Ok(())
    }

    #[cfg(any(feature = "arch", test))]
    #[inline]
    pub(crate) fn write_one(&mut self, value: T) {
        let _ = self.buf[self.written].write(value);
        self.written += 1;
    }

    #[cfg(feature = "arch")]
    #[inline]
    pub(crate) fn write_chunk<const N: usize>(&mut self, values: [T; N]) {
        let dst = &mut self.buf[self.written..self.written + N];
        for (slot, value) in dst.iter_mut().zip(values) {
            let _ = slot.write(value);
        }
        self.written += N;
    }

    /// Writes every remaining slot using `f(index)`.
    #[cfg(not(all(
        feature = "arch",
        any(
            all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ),
            all(target_arch = "x86_64", target_endian = "little"),
        )
    )))]
    pub(crate) fn write_all_with(&mut self, mut f: impl FnMut(usize) -> T) {
        let start = self.written;
        for (offset, slot) in self.buf[start..].iter_mut().enumerate() {
            let _ = slot.write(f(start + offset));
        }
        self.written = self.buf.len();
    }

    /// Writes every slot in parallel using `f(index)`.
    pub(crate) fn par_write_all(&mut self, f: impl Fn(usize) -> T + Sync) -> Result<(), WhirError>
    where
        T: Send,
    {
        self.require_empty(WhirPart::Digests)?;
        self.buf.par_iter_mut().enumerate().for_each(|(i, slot)| {
            let _ = slot.write(f(i));
        });
        self.written = self.buf.len();
        Ok(())
    }

    /// Splits into sequential chunks of at most `chunk_size`, requiring every
    /// chunk to initialize all of its own slots.
    pub(crate) fn chunks(
        &mut self,
        chunk_size: usize,
        mut f: impl FnMut(usize, &mut SliceWriter<'_, T>) -> Result<(), WhirError>,
    ) -> Result<(), WhirError> {
        self.require_empty(WhirPart::Digests)?;
        if chunk_size == 0 {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 1,
                actual: 0,
            });
        }
        for (index, chunk) in self.buf.chunks_mut(chunk_size).enumerate() {
            run_writer(chunk, WhirPart::Digests, |writer| f(index, writer))?;
        }
        self.written = self.buf.len();
        Ok(())
    }

    /// Zips `data` chunks with `self` chunks sequentially, requiring every
    /// chunk to initialize all of its own slots and covering all of `self`.
    pub(crate) fn zip_chunks<U>(
        &mut self,
        data: &mut [U],
        data_chunk: usize,
        out_chunk: usize,
        mut f: impl FnMut(usize, &mut [U], &mut SliceWriter<'_, T>) -> Result<(), WhirError>,
    ) -> Result<(), WhirError> {
        self.require_empty(WhirPart::Digests)?;
        if data_chunk == 0 || out_chunk == 0 {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 1,
                actual: 0,
            });
        }
        let expected_total = self.buf.len();
        let mut total = 0usize;
        for (index, (data, chunk)) in data
            .chunks_mut(data_chunk)
            .zip(self.buf.chunks_mut(out_chunk))
            .enumerate()
        {
            let chunk_len = chunk.len();
            run_writer(chunk, WhirPart::Digests, |writer| f(index, data, writer))?;
            total += chunk_len;
        }
        if total != expected_total {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: expected_total,
                actual: total,
            });
        }
        self.written = expected_total;
        Ok(())
    }

    /// Splits into parallel chunks of at most `chunk_size`, requiring every
    /// chunk to initialize all of its own slots.
    #[cfg(feature = "arch")]
    pub(crate) fn par_chunks(
        &mut self,
        chunk_size: usize,
        f: impl Fn(usize, &mut SliceWriter<'_, T>) -> Result<(), WhirError> + Sync,
    ) -> Result<(), WhirError>
    where
        T: Send,
    {
        self.require_empty(WhirPart::Digests)?;
        if chunk_size == 0 {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 1,
                actual: 0,
            });
        }
        self.buf
            .par_chunks_mut(chunk_size)
            .enumerate()
            .try_for_each(|(index, chunk)| {
                run_writer(chunk, WhirPart::Digests, |writer| f(index, writer))
            })?;
        self.written = self.buf.len();
        Ok(())
    }

    /// Zips `data` chunks with `self` chunks in parallel, requiring every chunk
    /// to initialize all of its own slots and covering all of `self`.
    pub(crate) fn par_zip_chunks<U: Send>(
        &mut self,
        data: &mut [U],
        data_chunk: usize,
        out_chunk: usize,
        f: impl Fn(usize, &mut [U], &mut SliceWriter<'_, T>) -> Result<(), WhirError> + Sync,
    ) -> Result<(), WhirError>
    where
        T: Send,
    {
        self.require_empty(WhirPart::Digests)?;
        if data_chunk == 0 || out_chunk == 0 {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 1,
                actual: 0,
            });
        }
        let expected_total = self.buf.len();
        let total = data
            .par_chunks_mut(data_chunk)
            .zip(self.buf.par_chunks_mut(out_chunk))
            .enumerate()
            .try_fold(
                || 0usize,
                |acc, (index, (data, chunk))| {
                    let chunk_len = chunk.len();
                    run_writer(chunk, WhirPart::Digests, |writer| f(index, data, writer))?;
                    Ok::<usize, WhirError>(acc + chunk_len)
                },
            )
            .try_reduce(|| 0usize, |a, b| Ok(a + b))?;
        if total != expected_total {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: expected_total,
                actual: total,
            });
        }
        self.written = expected_total;
        Ok(())
    }
}

/// Uninitialized contiguous buffer for Merkle tree nodes.
/// Tracks the initialized prefix `0..initialized` so error paths never read
/// uninitialized memory and no `&[Digest]` slice is ever formed over uninitialized slots.
pub(crate) struct UninitTreeBuf {
    nodes: Vec<MaybeUninit<Digest>>,
    initialized: usize,
}

impl UninitTreeBuf {
    #[expect(
        unsafe_code,
        reason = "MaybeUninit<Digest> requires no initialization; capacity >= len"
    )]
    pub(crate) fn new(len: usize) -> Result<Self, WhirError> {
        let mut nodes = try_vec::<MaybeUninit<Digest>>(WhirPart::Digests, len)?;
        // SAFETY: `try_vec` reserved capacity >= `len` and `MaybeUninit<Digest>`
        // is valid for any uninitialized bytes.
        unsafe {
            nodes.set_len(len);
        }
        Ok(Self {
            nodes,
            initialized: 0,
        })
    }

    /// Exposes the initialized prefix `0..initialized` as `&[Digest]` and lends
    /// a destination-bound `SliceWriter` over the next `width` uninitialized
    /// slots. Advances `initialized` only if `f` succeeds and initializes all
    /// `width` destination slots.
    #[expect(
        unsafe_code,
        reason = "prefix 0..initialized was verified written to these exact destination slots"
    )]
    pub(crate) fn fill_next<R>(
        &mut self,
        width: usize,
        f: impl FnOnce(&[Digest], &mut SliceWriter<'_, Digest>) -> Result<R, WhirError>,
    ) -> Result<R, WhirError> {
        let end = self
            .initialized
            .checked_add(width)
            .filter(|&end| end <= self.nodes.len())
            .ok_or(WhirError::Shape {
                part: WhirPart::Digests,
                expected: self.nodes.len().saturating_sub(self.initialized),
                actual: width,
            })?;
        let (init, rest) = self.nodes.split_at_mut(self.initialized);
        // SAFETY: every element in `0..self.initialized` was written through a
        // verified destination-bound `SliceWriter`; `MaybeUninit<Digest>` has
        // the same layout as `Digest`.
        let read =
            unsafe { std::slice::from_raw_parts(init.as_ptr().cast::<Digest>(), init.len()) };
        let result = run_writer(&mut rest[..width], WhirPart::Digests, |writer| {
            f(read, writer)
        })?;
        self.initialized = end;
        Ok(result)
    }

    /// Borrows layers `0..=subtree_log` split into disjoint per-subtree slices.
    pub(crate) fn begin_subtrees(
        &mut self,
        num_leaves: usize,
        subtree_log: usize,
    ) -> Result<TreeSubtrees<'_>, WhirError> {
        TreeSubtrees::new(
            &mut self.nodes,
            &mut self.initialized,
            num_leaves,
            subtree_log,
        )
    }

    /// Converts the buffer into `Vec<Digest>` once every slot is initialized.
    #[expect(
        unsafe_code,
        reason = "all nodes.len() slots are verified initialized before transmuting Vec"
    )]
    pub(crate) fn into_vec(self) -> Result<Vec<Digest>, WhirError> {
        if self.initialized != self.nodes.len() {
            return Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: self.nodes.len(),
                actual: self.initialized,
            });
        }
        let mut nodes = ManuallyDrop::new(self.nodes);
        let ptr = nodes.as_mut_ptr().cast::<Digest>();
        let len = nodes.len();
        let cap = nodes.capacity();
        // SAFETY: `self.initialized == len`, every element in `0..len` was initialized,
        // and `MaybeUninit<Digest>` has identical size and alignment to `Digest`.
        Ok(unsafe { Vec::from_raw_parts(ptr, len, cap) })
    }
}

/// Allocates or reuses a `Vec<T>` of `len` elements (a multiple of `chunk_size`)
/// without eager zero-filling, initializing each exact chunk in parallel.
#[expect(
    unsafe_code,
    reason = "verifies every disjoint destination chunk initializes all chunk_size slots before set_len"
)]
pub(crate) fn par_init_chunks_exact_reuse<T: Copy + Send>(
    part: WhirPart,
    len: usize,
    reuse: Option<Vec<T>>,
    chunk_size: usize,
    min_chunks: usize,
    fill_chunk: impl Fn(usize, &mut SliceWriter<'_, T>) -> Result<(), WhirError> + Sync,
) -> Result<Vec<T>, WhirError> {
    if chunk_size == 0 || !len.is_multiple_of(chunk_size) {
        return Err(WhirError::Shape {
            part,
            expected: chunk_size,
            actual: len,
        });
    }
    #[cfg(all(feature = "arch", target_os = "linux", target_arch = "x86_64"))]
    let fresh = reuse.is_none();
    let mut out = match reuse {
        Some(mut buf) if buf.capacity() >= len => {
            buf.clear();
            buf
        }
        _ => try_vec::<T>(part, len)?,
    };
    #[cfg(all(feature = "arch", target_os = "linux", target_arch = "x86_64"))]
    if fresh {
        crate::arch::prefault_capacity(&mut out);
    }
    let spare = &mut out.spare_capacity_mut()[..len];
    spare
        .par_chunks_exact_mut(chunk_size)
        .enumerate()
        .with_min_len(min_chunks)
        .try_for_each(|(chunk_idx, chunk)| {
            run_writer(chunk, part, |writer| fill_chunk(chunk_idx, writer))
        })?;
    // SAFETY: `par_chunks_exact_mut` covers `0..len` with disjoint chunks, and
    // `run_writer` verified every destination chunk initialized all `chunk_size` slots.
    unsafe {
        out.set_len(len);
    }
    Ok(out)
}

/// Allocates a `Vec<T>` of `len` elements (a multiple of `chunk_size`) without
/// eager zero-filling, initializing each exact chunk in parallel with per-thread
/// `init_state`.
#[expect(
    unsafe_code,
    reason = "verifies every disjoint destination chunk initializes all chunk_size slots before set_len"
)]
pub(crate) fn par_init_chunks_exact_with_init<T: Copy + Send, S>(
    part: WhirPart,
    len: usize,
    chunk_size: usize,
    min_chunks: usize,
    init_state: impl Fn() -> S + Sync + Send,
    fill_chunk: impl Fn(&mut S, usize, &mut SliceWriter<'_, T>) -> Result<(), WhirError> + Sync,
) -> Result<Vec<T>, WhirError> {
    if chunk_size == 0 || !len.is_multiple_of(chunk_size) {
        return Err(WhirError::Shape {
            part,
            expected: chunk_size,
            actual: len,
        });
    }
    let mut out = try_vec::<T>(part, len)?;
    let spare = &mut out.spare_capacity_mut()[..len];
    spare
        .par_chunks_exact_mut(chunk_size)
        .enumerate()
        .with_min_len(min_chunks)
        .try_for_each_init(init_state, |state, (chunk_idx, chunk)| {
            run_writer(chunk, part, |writer| fill_chunk(state, chunk_idx, writer))
        })?;
    // SAFETY: `par_chunks_exact_mut` covers `0..len` with disjoint chunks, and
    // `run_writer` verified every destination chunk initialized all `chunk_size` slots.
    unsafe {
        out.set_len(len);
    }
    Ok(out)
}

/// Allocates a `Vec<T>` of `len` elements without eager zero-filling, fills
/// each `chunk_size` chunk in parallel alongside a disjoint `partner` chunk,
/// and reduces per-chunk results.
#[expect(
    unsafe_code,
    clippy::too_many_arguments,
    reason = "verifies every disjoint destination chunk initializes all chunk_size slots before set_len"
)]
pub(crate) fn par_init_zip_chunks_exact<T: Copy + Send, U: Send, R: Send>(
    part: WhirPart,
    len: usize,
    chunk_size: usize,
    partner: &mut [U],
    partner_chunk_size: usize,
    fill_chunk: impl Fn(usize, &mut SliceWriter<'_, T>, &mut [U]) -> Result<R, WhirError> + Sync,
    identity: impl Fn() -> R + Sync + Send,
    reduce: impl Fn(R, R) -> R + Sync + Send,
) -> Result<(Vec<T>, R), WhirError> {
    if chunk_size == 0
        || partner_chunk_size == 0
        || !len.is_multiple_of(chunk_size)
        || !partner.len().is_multiple_of(partner_chunk_size)
        || len / chunk_size != partner.len() / partner_chunk_size
    {
        return Err(WhirError::Shape {
            part,
            expected: chunk_size,
            actual: len,
        });
    }
    let mut out = try_vec::<T>(part, len)?;
    let spare = &mut out.spare_capacity_mut()[..len];
    let reduced = spare
        .par_chunks_exact_mut(chunk_size)
        .zip(partner.par_chunks_exact_mut(partner_chunk_size))
        .enumerate()
        .map(|(chunk_idx, (chunk, partner_chunk))| {
            run_writer(chunk, part, |writer| {
                fill_chunk(chunk_idx, writer, partner_chunk)
            })
        })
        .try_reduce(identity, |a, b| Ok(reduce(a, b)))?;
    // SAFETY: `par_chunks_exact_mut` covers `0..len` with disjoint chunks, and
    // `run_writer` verified every destination chunk initialized all `chunk_size` slots.
    unsafe {
        out.set_len(len);
    }
    Ok((out, reduced))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests assert valid buffer shapes")]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn par_collect_arc_preserves_sequence_zst_and_empty() {
        let count = COLLECT_PAR_CHUNK * 2 + 17;
        let sequence = par_collect_arc(count, |index| index * 3 + 1);
        let expected: Vec<_> = (0..count).map(|index| index * 3 + 1).collect();
        assert_eq!(sequence.as_ref(), expected.as_slice());

        let copied = par_copy_arc(&expected, 8193, 42);
        assert_eq!(&copied[..expected.len()], expected);
        assert!(copied[expected.len()..].iter().all(|&value| value == 42));

        let calls = AtomicUsize::new(0);
        let zst = par_collect_arc(count, |_| {
            let _ = calls.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(zst.len(), count);
        assert_eq!(calls.load(Ordering::Relaxed), count);
        let empty = par_collect_arc(0, |_| {
            let _ = calls.fetch_add(1, Ordering::Relaxed);
        });
        assert!(empty.is_empty());
        assert_eq!(calls.load(Ordering::Relaxed), count);
    }

    // keep: (e) destination-bound writers reject ignored destinations, swaps, partial writes, errors, and panics
    #[test]
    #[expect(clippy::panic, reason = "unwind safety test intentionally panics")]
    fn destination_bound_writers_reject_unwritten_partial_error_and_unwind() {
        let mut target = UninitTreeBuf::new(4).unwrap();
        // Callback ignores its destination and fills a separate buffer of equal size.
        let ignored = target.fill_next(4, |read, _dst| {
            assert_eq!(read, &[] as &[Digest]);
            let mut decoy = UninitTreeBuf::new(4)?;
            decoy.fill_next(4, |_, other| other.copy_from_slice(&[[7u8; 32]; 4]))?;
            Ok(())
        });
        assert!(matches!(
            ignored,
            Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 4,
                actual: 0,
            })
        ));
        assert_eq!(target.initialized, 0);

        // Swapping with an already-filled equal-length writer on a different buffer is rejected.
        let mut target_slots = [MaybeUninit::<Digest>::uninit(); 4];
        let mut decoy_slots = [MaybeUninit::<Digest>::uninit(); 4];
        let target_ptr = target_slots.as_ptr();
        let mut target_writer = SliceWriter::new(&mut target_slots);
        let mut decoy_writer = SliceWriter::new(&mut decoy_slots);
        decoy_writer.copy_from_slice(&[[9u8; 32]; 4]).unwrap();
        std::mem::swap(&mut target_writer, &mut decoy_writer);
        assert!(!target_writer.is_complete_for(target_ptr, 4));

        // Partial writes fail without advancing initialized.
        let partial = target.fill_next(4, |_, dst| {
            dst.write_one([1u8; 32]);
            dst.write_one([2u8; 32]);
            Ok(())
        });
        assert!(matches!(
            partial,
            Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 4,
                actual: 2,
            })
        ));
        assert_eq!(target.initialized, 0);

        // Explicit callback errors leave initialized unchanged and fail into_vec.
        let err = target.fill_next(4, |_, dst| {
            dst.write_one([3u8; 32]);
            Err::<(), _>(WhirError::JoinFormatMismatch)
        });
        assert!(matches!(err, Err(WhirError::JoinFormatMismatch)));
        assert_eq!(target.initialized, 0);

        // Unwinding mid-write leaves initialized unchanged and drops cleanly.
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            let _ = target.fill_next(4, |_, dst| -> Result<(), WhirError> {
                dst.write_one([4u8; 32]);
                panic!("simulated failure");
            });
        }));
        assert!(panicked.is_err());
        assert_eq!(target.initialized, 0);
        assert!(matches!(
            target.into_vec(),
            Err(WhirError::Shape {
                part: WhirPart::Digests,
                expected: 4,
                actual: 0,
            })
        ));

        // Parallel chunk initializers reject ignored, partial, erroring, and unwinding chunks.
        let par_ignored =
            par_init_chunks_exact_reuse::<u64>(WhirPart::Leaves, 8, None, 4, 1, |_, _dst| {
                let mut decoy = [MaybeUninit::uninit(); 4];
                SliceWriter::new(&mut decoy).copy_from_slice(&[1, 2, 3, 4])
            });
        assert!(matches!(
            par_ignored,
            Err(WhirError::Shape {
                part: WhirPart::Leaves,
                expected: 4,
                actual: 0,
            })
        ));
        let par_partial = par_init_chunks_exact_with_init::<u64, ()>(
            WhirPart::Rows,
            8,
            4,
            1,
            || (),
            |(), idx, dst| {
                if idx == 0 {
                    dst.copy_from_slice(&[1, 2, 3, 4])
                } else {
                    dst.write_one(9);
                    Ok(())
                }
            },
        );
        assert!(matches!(
            par_partial,
            Err(WhirError::Shape {
                part: WhirPart::Rows,
                expected: 4,
                actual: 1,
            })
        ));
        let par_panic = catch_unwind(AssertUnwindSafe(|| {
            let _ =
                par_init_chunks_exact_reuse::<u64>(WhirPart::Leaves, 8, None, 4, 1, |idx, dst| {
                    if idx == 0 {
                        dst.copy_from_slice(&[1, 2, 3, 4])
                    } else {
                        dst.write_one(idx as u64);
                        panic!("simulated parallel unwind");
                    }
                });
        }));
        assert!(par_panic.is_err());
    }
}
