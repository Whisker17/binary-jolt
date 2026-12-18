#[cfg(feature = "arch")]
use rayon::prelude::*;
use std::ffi::{c_int, c_void};
use std::mem::{size_of, size_of_val};
use std::thread;

const PAGE_BYTES: usize = 4096;
const HUGE_PAGE_BYTES: usize = 2 * 1024 * 1024;
const MIN_RELEASE_BYTES: usize = 4 * 1024 * 1024;
const MAX_RELEASE_SLICE_BYTES: usize = 16 * 1024 * 1024;
const MAX_RELEASE_WORKERS: usize = 4;
const MADV_DONTNEED: c_int = 4;
const MADV_HUGEPAGE: c_int = 14;
#[cfg(feature = "arch")]
const MADV_POPULATE_WRITE: c_int = 23;

unsafe extern "C" {
    fn madvise(address: *mut c_void, length: usize, advice: c_int) -> c_int;
}

enum ReleaseSlice<'a> {
    U64(&'a mut [u64]),
    Row(&'a mut [[u64; 4]]),
}

impl ReleaseSlice<'_> {
    fn release(&mut self) {
        match self {
            Self::U64(slice) => release_zero_valid(slice),
            Self::Row(slice) => release_zero_valid(slice),
        }
    }
}

pub(crate) fn advise_large_allocation<T>(buffer: &mut [T]) {
    advise(buffer, HUGE_PAGE_BYTES, MADV_HUGEPAGE);
}

/// Releases physical pages of large exclusively owned zero-valid integer/row slabs
/// off the global Rayon pool using bounded threads and small shared-lock
/// `MADV_DONTNEED` slices so concurrent Rayon work and `munmap` are not blocked.
pub(crate) fn release_large_slabs(u64_slabs: &mut [&mut [u64]], row_slabs: &mut [&mut [[u64; 4]]]) {
    let u64_stride = MAX_RELEASE_SLICE_BYTES / size_of::<u64>();
    let row_stride = MAX_RELEASE_SLICE_BYTES / size_of::<[u64; 4]>();
    let mut parts: Vec<ReleaseSlice<'_>> = Vec::new();
    for slab in u64_slabs {
        if size_of_val(&**slab) >= MIN_RELEASE_BYTES {
            parts.extend(slab.chunks_mut(u64_stride).map(ReleaseSlice::U64));
        }
    }
    for slab in row_slabs {
        if size_of_val(&**slab) >= MIN_RELEASE_BYTES {
            parts.extend(slab.chunks_mut(row_stride).map(ReleaseSlice::Row));
        }
    }
    let available = thread::available_parallelism().map_or(1, usize::from);
    let workers = parts.len().min(available).min(MAX_RELEASE_WORKERS);
    if workers <= 1 {
        for part in &mut parts {
            part.release();
        }
        return;
    }
    let chunk_len = parts.len().div_ceil(workers);
    let mut chunks = parts.chunks_mut(chunk_len);
    let first = chunks.next();
    thread::scope(|scope| {
        for chunk in chunks {
            let _ = scope.spawn(move || {
                for part in chunk {
                    part.release();
                }
            });
        }
        if let Some(chunk) = first {
            for part in chunk {
                part.release();
            }
        }
    });
}

#[cfg(feature = "arch")]
pub(crate) fn prefault_capacity<T: Send>(buffer: &mut Vec<T>) {
    let size = size_of::<T>();
    if size == 0 {
        return;
    }
    buffer
        .spare_capacity_mut()
        .par_chunks_mut((8 * 1024 * 1024 / size).max(1))
        .for_each(|chunk| advise(chunk, PAGE_BYTES, MADV_POPULATE_WRITE));
}

fn release_zero_valid<T>(buffer: &mut [T]) {
    let bytes = size_of_val(buffer);
    let address = buffer.as_mut_ptr().cast::<u8>();
    let offset = address.align_offset(PAGE_BYTES);
    let length = bytes.saturating_sub(offset) / PAGE_BYTES * PAGE_BYTES;
    if length != 0 {
        // SAFETY: the inward-rounded range covers only complete 4 KiB pages within
        // the exclusive mutable slice of a zero-valid integer/row type. On Linux
        // anonymous private mappings, MADV_DONTNEED replaces those pages with zero
        // pages without invalidating the VMA or violating the element type's invariant.
        let _ = unsafe { madvise(address.add(offset).cast(), length, MADV_DONTNEED) };
    }
}

fn advise<T>(buffer: &mut [T], page_bytes: usize, advice: c_int) {
    let bytes = size_of_val(buffer);
    let address = buffer.as_mut_ptr().cast::<u8>();
    let offset = address.align_offset(page_bytes);
    let length = bytes.saturating_sub(offset) / page_bytes * page_bytes;
    if length != 0 {
        // SAFETY: the inward-rounded range covers only complete pages within
        // the exclusive slice. Both advice modes preserve bytes and length.
        let _ = unsafe { madvise(address.add(offset).cast(), length, advice) };
    }
}
