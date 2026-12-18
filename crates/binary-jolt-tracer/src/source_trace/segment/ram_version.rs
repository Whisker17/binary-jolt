#[cfg(any(test, feature = "test-utils"))]
use std::cell::Cell;
use std::collections::HashSet;
use std::mem::size_of;
use std::sync::Arc;

use binary_jolt_isa::{PortCall, PortWords, SourceTraceError};
use common::constants::RAM_START_ADDRESS;
use jolt_riscv::{RamAccess, RamWrite};
use rayon::prelude::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator, ParallelIterator,
    ParallelSliceMut,
};

use super::step::StepMemory;
use super::{super::ram::SourceMemory, SegmentError};

#[cfg(feature = "test-utils")]
pub use allocations::{watch_allocations, CountingAllocator};

#[cfg(feature = "test-utils")]
mod allocations {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        cell::Cell,
    };

    pub struct CountingAllocator;

    thread_local! {
        static COUNT: Cell<Option<usize>> = const { Cell::new(None) };
    }

    fn record() {
        let _ = COUNT.try_with(|count| {
            if let Some(n) = count.get() {
                count.set(Some(n.saturating_add(1)));
            }
        });
    }

    pub fn watch_allocations<T>(run: impl FnOnce() -> T) -> (T, usize) {
        struct Reset(Option<usize>);

        impl Drop for Reset {
            fn drop(&mut self) {
                COUNT.set(self.0);
            }
        }

        let _reset = Reset(COUNT.replace(Some(0)));
        let result = run();
        (result, COUNT.get().unwrap_or_default())
    }

    // SAFETY: Calls pass the original layouts and pointers to System. Counting
    // uses allocation-free thread-local storage and never accesses the payload.
    unsafe impl GlobalAlloc for CountingAllocator {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record();
            // SAFETY: The caller guarantees a valid allocation layout.
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            // SAFETY: The caller passes the live pointer and original layout.
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
            record();
            // SAFETY: The pointer, original layout and size satisfy GlobalAlloc.
            unsafe { System.realloc(ptr, layout, size) }
        }
    }
}

#[cfg(any(test, feature = "test-utils"))]
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VersionCounts {
    pub versions: usize,
    pub trackers: usize,
    pub initial: usize,
    pub marks: usize,
    pub undo: usize,
    pub copies: usize,
    pub refreshes: usize,
    pub publications: usize,
    pub final_scans: usize,
    pub snapshots: usize,
}

#[cfg(any(test, feature = "test-utils"))]
thread_local! {
    static COUNTS: Cell<VersionCounts> = Cell::default();
}

#[cfg(any(test, feature = "test-utils"))]
impl VersionCounts {
    pub fn take() -> Self {
        COUNTS.take()
    }

    pub fn snapshot() {
        Self::record(|c| c.snapshots += 1);
    }

    pub(super) fn record(f: impl FnOnce(&mut Self)) {
        COUNTS.with(|cell| {
            let mut counts = cell.get();
            f(&mut counts);
            cell.set(counts);
        });
    }
}

pub(crate) const PAGE_WORDS: u64 = (32 * 1024) / 8;
const TILE_PAGES: usize = 512;

type Page = Arc<Vec<u64>>;

const _: () = assert!(size_of::<Option<Page>>() == 8);

#[derive(Clone)]
struct Tile {
    pages: [Option<Page>; TILE_PAGES],
    occupied: usize,
}

impl Tile {
    const EMPTY: Self = Self {
        pages: [const { None }; TILE_PAGES],
        occupied: 0,
    };
}

pub(crate) struct DirtyPages {
    pub(crate) bits: Vec<u64>,
    pub(crate) pages: Vec<u64>,
}

pub(in crate::source_trace) struct ScheduleMemory<'a>(pub &'a mut DirtyPages);

impl ScheduleMemory<'_> {
    fn mark(&mut self, address: u64) {
        if let Some(offset) = address.checked_sub(RAM_START_ADDRESS) {
            self.0.mark(offset / 8);
        }
    }
}

impl StepMemory for ScheduleMemory<'_> {
    type Error = SourceTraceError;

    fn row(&mut self, _index: u32, access: RamAccess, second: Option<(RamWrite, usize)>) {
        if let RamAccess::Write(first) = access {
            self.mark(first.address);
            if let Some((second, _)) = second {
                self.mark(second.address);
            }
        }
    }

    fn port(
        &mut self,
        _cycle: u64,
        _call: PortCall,
        ports: &[PortWords],
        writer: usize,
        post: &[u64],
    ) {
        if let Some(port) = ports.get(writer) {
            for lane in 0..post.len() {
                self.mark(port.first_address + lane as u64 * 8);
            }
        }
    }
}

impl DirtyPages {
    pub(in crate::source_trace) fn new(bitmap_len: usize) -> Self {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.trackers += 1);
        Self {
            bits: vec![0; bitmap_len],
            pages: Vec::new(),
        }
    }

    #[inline(always)]
    pub(in crate::source_trace) fn mark(&mut self, word: u64) {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.marks += 1);
        let page = word / PAGE_WORDS;
        let (word, bit) = Self::bit(page);
        let slot = &mut self.bits[word];
        if *slot & bit == 0 {
            *slot |= bit;
            self.pages.push(page);
        }
    }

    fn bit(page: u64) -> (usize, u64) {
        (
            (page / u64::BITS as u64) as usize,
            1 << (page % u64::BITS as u64),
        )
    }

    pub(in crate::source_trace) fn clear(&mut self) {
        for page in self.pages.drain(..) {
            let (word, bit) = Self::bit(page);
            self.bits[word] &= !bit;
        }
    }

    pub(super) fn take(&mut self) -> Vec<u64> {
        let pages = std::mem::take(&mut self.pages);
        for &page in &pages {
            let (word, bit) = Self::bit(page);
            self.bits[word] &= !bit;
        }
        pages
    }
}

/// Immutable guest memory at a cut. Word indices are relative to the
/// execution's lowest address, and untouched pages share their backing.
#[derive(Clone)]
#[cfg_attr(not(any(test, feature = "test-utils")), derive(Default))]
pub struct RamVersion {
    directory: Arc<Vec<Option<Arc<Tile>>>>,
}

#[cfg(any(test, feature = "test-utils"))]
impl Default for RamVersion {
    fn default() -> Self {
        VersionCounts::record(|c| c.versions += 1);
        Self {
            directory: Arc::default(),
        }
    }
}

impl RamVersion {
    /// Heap bytes owned by this RAM version, counting each unique `Arc`
    /// directory, tile, and page once across calls sharing `seen`.
    /// Returns `None` if `seen` cannot reserve room for newly visited pointers.
    pub(super) fn retained_bytes(&self, seen: &mut HashSet<usize>) -> Option<usize> {
        let dir_ptr = Arc::as_ptr(&self.directory) as usize;
        if seen.contains(&dir_ptr) {
            return Some(0);
        }
        seen.try_reserve(1).ok()?;
        let _ = seen.insert(dir_ptr);
        let dir_slots = self
            .directory
            .capacity()
            .saturating_mul(size_of::<Option<Arc<Tile>>>());
        let mut bytes = size_of::<Vec<Option<Arc<Tile>>>>().saturating_add(dir_slots);
        for tile in self.directory.iter().flatten() {
            let tile_ptr = Arc::as_ptr(tile) as usize;
            if seen.contains(&tile_ptr) {
                continue;
            }
            seen.try_reserve(1).ok()?;
            let _ = seen.insert(tile_ptr);
            bytes = bytes.saturating_add(size_of::<Tile>());
            for page in tile.pages.iter().flatten() {
                let page_ptr = Arc::as_ptr(page) as usize;
                if seen.contains(&page_ptr) {
                    continue;
                }
                seen.try_reserve(1).ok()?;
                let _ = seen.insert(page_ptr);
                bytes = bytes
                    .saturating_add(size_of::<Vec<u64>>())
                    .saturating_add(page.capacity().saturating_mul(size_of::<u64>()));
            }
        }
        Some(bytes)
    }

    pub fn nonzero_words(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.directory
            .iter()
            .enumerate()
            .flat_map(|(tile_index, tile)| Self::tile_pages(tile_index, tile.as_deref()))
            .flat_map(Self::page_nonzero_words)
    }

    /// Iterates over backed pages in word order for parallel collection.
    pub fn par_nonzero_words(&self) -> impl ParallelIterator<Item = (u64, u64)> + '_ {
        self.directory
            .par_iter()
            .enumerate()
            .filter_map(|(index, tile)| Some((index, tile.as_deref()?)))
            .flat_map(|(tile_index, tile)| {
                tile.pages
                    .par_iter()
                    .enumerate()
                    .filter_map(move |(page, words)| {
                        Some((tile_index * TILE_PAGES + page, words.as_ref()?.as_slice()))
                    })
            })
            .flat_map_iter(Self::page_nonzero_words)
    }

    fn tile_pages(tile_index: usize, tile: Option<&Tile>) -> impl Iterator<Item = (usize, &[u64])> {
        tile.into_iter().flat_map(move |tile| {
            tile.pages
                .iter()
                .enumerate()
                .filter_map(move |(page, words)| {
                    Some((tile_index * TILE_PAGES + page, words.as_ref()?.as_slice()))
                })
        })
    }

    fn page_nonzero_words((page, words): (usize, &[u64])) -> impl Iterator<Item = (u64, u64)> + '_ {
        words
            .iter()
            .enumerate()
            .filter(|&(_, &word)| word != 0)
            .map(move |(offset, &word)| (page as u64 * PAGE_WORDS + offset as u64, word))
    }

    pub fn nonzero_extent(&self) -> u64 {
        let Some(Some(tile)) = self.directory.last() else {
            return 0;
        };
        let first_page = (self.directory.len() - 1) * TILE_PAGES;
        tile.pages
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, words)| {
                let page = (first_page + index) as u64;
                words
                    .as_ref()
                    .map(|words| page * PAGE_WORDS + words.len() as u64)
            })
            .unwrap_or(0)
    }

    /// Returns the remaining words in the page containing the requested word.
    /// Absent pages and offsets past the stored part of a page return no words.
    pub fn words_from(&self, word: usize) -> &[u64] {
        let page = word / PAGE_WORDS as usize;
        self.directory
            .get(page / TILE_PAGES)
            .and_then(Option::as_ref)
            .and_then(|tile| tile.pages.get(page % TILE_PAGES))
            .and_then(Option::as_ref)
            .and_then(|page| page.get(word % PAGE_WORDS as usize..))
            .unwrap_or_default()
    }

    /// Writes this version into a freshly zeroed dense RAM domain covering its
    /// extent and returns its nonzero `(word, value)` pairs in ascending order
    /// in a single pass, leaving untouched zero pages unfaulted.
    pub fn copy_into_zeroed_and_sparse(
        &self,
        ram: &mut [u64],
    ) -> Result<Vec<(u64, u64)>, SegmentError> {
        let mut sparse = Vec::new();
        self.copy_into_zeroed_and_sparse_reusing(ram, &mut sparse)?;
        Ok(sparse)
    }

    /// Like [`Self::copy_into_zeroed_and_sparse`], writing the sparse pairs into
    /// `sparse` so repeated chunks reuse its backing allocation.
    pub fn copy_into_zeroed_and_sparse_reusing(
        &self,
        ram: &mut [u64],
        sparse: &mut Vec<(u64, u64)>,
    ) -> Result<(), SegmentError> {
        const STRIPE_PAGES: usize = 64;
        const _: () = assert!(TILE_PAGES.is_multiple_of(STRIPE_PAGES));
        sparse.clear();
        let end = usize::try_from(self.nonzero_extent()).map_err(|_| SegmentError::Geometry)?;
        if end > ram.len() {
            return Err(SegmentError::Geometry);
        }
        if end == 0 {
            return Ok(());
        }
        let page_words = PAGE_WORDS as usize;
        let stripe_words = STRIPE_PAGES * page_words;
        let parts: Vec<Vec<(u64, u64)>> = ram[..end]
            .par_chunks_mut(stripe_words)
            .enumerate()
            .map(|(stripe, dst)| {
                let first_page = stripe * STRIPE_PAGES;
                let tile = self
                    .directory
                    .get(first_page / TILE_PAGES)
                    .and_then(Option::as_ref);
                let Some(tile) = tile else {
                    return Vec::new();
                };
                let tile_offset = first_page % TILE_PAGES;
                let mut sparse = Vec::new();
                for (offset_page, target) in dst.chunks_mut(page_words).enumerate() {
                    let Some(words) = tile.pages[tile_offset + offset_page].as_deref() else {
                        continue;
                    };
                    let len = words.len().min(target.len());
                    target[..len].copy_from_slice(&words[..len]);
                    let base = (first_page + offset_page) as u64 * PAGE_WORDS;
                    for (offset, &word) in words[..len].iter().enumerate() {
                        if word != 0 {
                            sparse.push((base + offset as u64, word));
                        }
                    }
                }
                sparse
            })
            .collect();
        let total: usize = parts.iter().map(Vec::len).sum();
        if total == 0 {
            return Ok(());
        }
        if sparse.capacity() < total {
            sparse.reserve_exact(total);
        }
        if total < (1 << 16) || parts.len() <= 1 {
            for part in parts {
                sparse.extend_from_slice(&part);
            }
            return Ok(());
        }
        let mut dst = &mut sparse.spare_capacity_mut()[..total];
        let mut slices = Vec::with_capacity(parts.len());
        for part in parts {
            let (head, tail) = std::mem::take(&mut dst).split_at_mut(part.len());
            dst = tail;
            if !part.is_empty() {
                slices.push((head, part));
            }
        }
        slices.into_par_iter().for_each(|(head, part)| {
            let _ = head.write_copy_of_slice(&part);
            drop(part);
        });
        // SAFETY: Every disjoint slice was filled with initialized pairs up to `total`.
        unsafe { sparse.set_len(total) };
        Ok(())
    }

    /// Writes this version into a dense RAM domain that covers its extent.
    pub fn copy_into(&self, ram: &mut [u64]) -> Result<(), SegmentError> {
        if self.nonzero_extent() > ram.len() as u64 {
            return Err(SegmentError::Geometry);
        }
        ram.par_chunks_mut(PAGE_WORDS as usize)
            .enumerate()
            .try_for_each(|(page, target)| {
                let words = self.words_from(page * PAGE_WORDS as usize);
                let (prefix, tail) = target
                    .split_at_mut_checked(words.len())
                    .ok_or(SegmentError::Geometry)?;
                prefix.copy_from_slice(words);
                tail.fill(0);
                Ok(())
            })
    }

    pub(super) fn from_memory(memory: &SourceMemory, lowest: u64, dirty: &[u64]) -> Self {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.initial += 1);
        let device = &memory.jolt_device;
        let layout = &device.memory_layout;
        let (_, touched) = memory.data.flat_parts();
        let mut pages = dirty.to_vec();
        for (start, bytes) in [
            (
                layout.trusted_advice_start,
                device.trusted_advice.len() as u64,
            ),
            (
                layout.untrusted_advice_start,
                device.untrusted_advice.len() as u64,
            ),
            (layout.input_start, device.inputs.len() as u64),
            (layout.output_start, device.outputs.len() as u64),
            (RAM_START_ADDRESS, touched as u64 * 8),
        ] {
            if bytes != 0 {
                let first = (start - lowest) / (8 * PAGE_WORDS);
                let last = (start - lowest + bytes - 1) / (8 * PAGE_WORDS);
                pages.extend(first..=last);
            }
        }
        pages.sort_unstable();
        pages.dedup();
        Self::default().refresh(memory, lowest, &pages)
    }

    pub(super) fn refresh(&self, memory: &SourceMemory, lowest: u64, pages: &[u64]) -> Self {
        self.refresh_at(memory, lowest, pages, std::iter::empty())
    }

    /// Copies the dirty pages at the live boundary, then rewinds those copies
    /// to the cut. Every supplied store belongs to a dirty page and the
    /// iterator visits stores in reverse execution order.
    pub(super) fn refresh_at(
        &self,
        memory: &SourceMemory,
        lowest: u64,
        pages: &[u64],
        reverse_stores: impl IntoIterator<Item = (u64, u64), IntoIter: Send>,
    ) -> Self {
        let (backing, touched) = memory.data.flat_parts();
        let ram = &backing[..touched];
        self.update_serial(
            pages,
            |index| {
                let address = lowest + index * (8 * PAGE_WORDS);
                if address >= RAM_START_ADDRESS {
                    return flat_page(ram, (address - RAM_START_ADDRESS) / 8);
                }
                (0..PAGE_WORDS)
                    .map(|offset| {
                        let address = address + 8 * offset;
                        if address >= RAM_START_ADDRESS {
                            ram.get(((address - RAM_START_ADDRESS) / 8) as usize)
                                .copied()
                                .unwrap_or(0)
                        } else if memory.is_observable(address, false) {
                            memory.peek_doubleword_raw(address)
                        } else {
                            0
                        }
                    })
                    .collect()
            },
            reverse_stores,
        )
    }

    pub(in crate::source_trace) fn from_flat(ram: &[u64]) -> Self {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.initial += 1);
        let pages: Vec<_> = (0..(ram.len() as u64).div_ceil(PAGE_WORDS)).collect();
        Self::default().refresh_flat(ram, &pages)
    }

    pub(in crate::source_trace) fn refresh_flat(&self, ram: &[u64], dirty: &[u64]) -> Self {
        self.update(
            dirty,
            |index| flat_page(ram, index * PAGE_WORDS),
            std::iter::empty(),
        )
    }

    fn finalize_page(&self, index: u64, mut words: Vec<u64>) -> Option<(usize, Option<Page>)> {
        let index = index as usize;
        let trimmed_len = words
            .iter()
            .rposition(|&word| word != 0)
            .map_or(0, |end| end + 1);
        let existing = self.words_from(index * PAGE_WORDS as usize);
        if existing == &words[..trimmed_len] {
            return None;
        }
        let contents = if trimmed_len == 0 {
            None
        } else {
            words.truncate(trimmed_len);
            if words.len().saturating_mul(2) < words.capacity() {
                words.shrink_to_fit();
            }
            Some(Arc::new(words))
        };
        Some((index, contents))
    }

    fn apply_updates(&self, updates: Vec<(usize, Option<Page>)>) -> Option<Vec<Option<Arc<Tile>>>> {
        if updates.is_empty() {
            return None;
        }
        let len = updates
            .iter()
            .filter_map(|(index, contents)| contents.as_ref().map(|_| index / TILE_PAGES + 1))
            .max()
            .unwrap_or_default()
            .max(self.directory.len());
        let mut directory = Vec::with_capacity(len);
        directory.extend_from_slice(&self.directory);
        directory.resize_with(len, || None);
        for (index, contents) in updates {
            if let Some(entry) = directory.get_mut(index / TILE_PAGES) {
                if entry.is_none() && contents.is_none() {
                    continue;
                }
                let tile = Arc::make_mut(entry.get_or_insert_with(|| Arc::new(Tile::EMPTY)));
                let page = &mut tile.pages[index % TILE_PAGES];
                tile.occupied =
                    tile.occupied - usize::from(page.is_some()) + usize::from(contents.is_some());
                *page = contents;
                if tile.occupied == 0 {
                    *entry = None;
                }
            }
        }
        let len = directory
            .iter()
            .rposition(Option::is_some)
            .map_or(0, |i| i + 1);
        directory.truncate(len);
        Some(directory)
    }

    fn update_serial(
        &self,
        dirty: &[u64],
        copy: impl Fn(u64) -> Vec<u64>,
        reverse_stores: impl IntoIterator<Item = (u64, u64)>,
    ) -> Self {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| {
            c.refreshes += 1;
            c.copies += dirty.len();
        });
        if dirty.is_empty() {
            return self.clone();
        }
        let mut reverse_stores = reverse_stores.into_iter().peekable();
        let has_rewinds = reverse_stores.peek().is_some();
        let updates: Vec<_> = if has_rewinds {
            let mut copies: Vec<_> = dirty.iter().map(|&index| (index, copy(index))).collect();
            copies.sort_unstable_by_key(|(index, _)| *index);
            let mut cached: Option<(u64, usize)> = None;
            for (word, value) in reverse_stores {
                let page = word / PAGE_WORDS;
                let offset = (word % PAGE_WORDS) as usize;
                let pos = match cached {
                    Some((last_page, idx)) if last_page == page => Some(idx),
                    _ => copies
                        .binary_search_by_key(&page, |(index, _)| *index)
                        .ok()
                        .inspect(|&idx| cached = Some((page, idx))),
                };
                if let Some(contents) = pos
                    .and_then(|idx| copies.get_mut(idx))
                    .and_then(|(_, words)| words.get_mut(offset))
                {
                    *contents = value;
                }
            }
            copies
                .into_iter()
                .filter_map(|(index, words)| self.finalize_page(index, words))
                .collect()
        } else {
            dirty
                .iter()
                .filter_map(|&index| self.finalize_page(index, copy(index)))
                .collect()
        };
        let Some(directory) = self.apply_updates(updates) else {
            return self.clone();
        };
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.versions += 1);
        Self {
            directory: Arc::new(directory),
        }
    }

    fn update(
        &self,
        dirty: &[u64],
        copy: impl Fn(u64) -> Vec<u64> + Sync,
        reverse_stores: impl IntoIterator<Item = (u64, u64), IntoIter: Send>,
    ) -> Self {
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| {
            c.refreshes += 1;
            c.copies += dirty.len();
        });
        if dirty.is_empty() {
            return self.clone();
        }
        let mut reverse_stores = reverse_stores.into_iter().peekable();
        let has_rewinds = reverse_stores.peek().is_some();
        let directory = rayon::scope(|_| {
            let updates: Vec<_> = if has_rewinds {
                let mut copies: Vec<_> = dirty
                    .par_iter()
                    .map(|&index| (index, copy(index)))
                    .collect();
                copies.sort_unstable_by_key(|(index, _)| *index);
                let mut cached: Option<(u64, usize)> = None;
                for (word, value) in reverse_stores {
                    let page = word / PAGE_WORDS;
                    let offset = (word % PAGE_WORDS) as usize;
                    let pos = match cached {
                        Some((last_page, idx)) if last_page == page => Some(idx),
                        _ => copies
                            .binary_search_by_key(&page, |(index, _)| *index)
                            .ok()
                            .inspect(|&idx| cached = Some((page, idx))),
                    };
                    if let Some(contents) = pos
                        .and_then(|idx| copies.get_mut(idx))
                        .and_then(|(_, words)| words.get_mut(offset))
                    {
                        *contents = value;
                    }
                }
                copies
                    .into_par_iter()
                    .filter_map(|(index, words)| self.finalize_page(index, words))
                    .collect()
            } else {
                dirty
                    .par_iter()
                    .filter_map(|&index| self.finalize_page(index, copy(index)))
                    .collect()
            };
            self.apply_updates(updates)
        });
        let Some(directory) = directory else {
            return self.clone();
        };
        #[cfg(any(test, feature = "test-utils"))]
        VersionCounts::record(|c| c.versions += 1);
        Self {
            directory: Arc::new(directory),
        }
    }
}

fn flat_page(ram: &[u64], word: u64) -> Vec<u64> {
    let words = usize::try_from(word)
        .ok()
        .and_then(|start| ram.get(start..))
        .unwrap_or_default();
    words[..words.len().min(PAGE_WORDS as usize)].to_vec()
}

#[cfg(test)]
mod tests {
    use common::jolt_device::JoltDevice;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use rayon::prelude::ParallelIterator;

    use super::{
        RamVersion, SegmentError, SourceMemory, PAGE_WORDS, RAM_START_ADDRESS, TILE_PAGES,
    };
    use crate::source_trace::ram::RamWords;

    // keep: (c) even a one-page cut copies RAM on an expansion worker.
    #[test]
    fn a_single_dirty_page_is_copied_on_the_pool() {
        let version = RamVersion::default().update(
            &[0],
            |_| {
                assert!(rayon::current_thread_index().is_some());
                vec![7]
            },
            std::iter::empty(),
        );
        assert_eq!(version.nonzero_words().next(), Some((0, 7)));
    }

    // keep: (c) cut RAM reverses repeated stores, removes empty pages and leaves live memory intact.
    #[test]
    fn cut_rewinds_copies_and_trims_empty_pages() {
        let first_store = 2 * PAGE_WORDS + 2;
        let last_store = 3 * PAGE_WORDS;
        let len = last_store as usize + 1;
        let mut live = vec![0; len];
        live[0] = 5;
        live[first_store as usize] = 17;
        live[last_store as usize] = 29;
        let previous = RamVersion::from_flat(&live);
        live[first_store as usize] = 31;
        live[last_store as usize] = 42;
        let memory = SourceMemory::with_data(JoltDevice::default(), RamWords::from_flat(live, len));
        let cut = previous.refresh_at(
            &memory,
            RAM_START_ADDRESS,
            &[3, 2],
            [(last_store, 0), (first_store, 25), (first_store, 17)],
        );
        assert_eq!(
            cut.par_nonzero_words().collect::<Vec<_>>(),
            [(0, 5), (first_store, 17)]
        );
        assert_eq!(cut.nonzero_extent(), first_store + 1);
        assert_eq!(cut.words_from(PAGE_WORDS as usize), &[] as &[u64]);
        assert_eq!(cut.words_from(usize::MAX), [] as [u64; 0]);
        assert_eq!(cut.words_from(first_store as usize), &[17]);
        let mut dense = vec![u64::MAX; len];
        cut.copy_into(&mut dense).unwrap();
        assert_eq!(
            (dense[PAGE_WORDS as usize], dense[first_store as usize]),
            (0, 17)
        );
        let mut rng = StdRng::seed_from_u64(610);
        for size in (0..32).map(|_| rng.gen_range(0..2 * len)) {
            let mut image = vec![u64::MAX; size];
            let result = cut.copy_into(&mut image);
            if size <= first_store as usize {
                assert!(matches!(result, Err(SegmentError::Geometry)));
            } else {
                result.unwrap();
                let expected = (0..size).map(|word| match word as u64 {
                    0 => 5,
                    word if word == first_store => 17,
                    _ => 0,
                });
                assert!(image.into_iter().eq(expected));
            }
        }
        assert_eq!(previous.nonzero_words().last(), Some((last_store, 29)));
        let (backing, _) = memory.data.flat_parts();
        assert_eq!(
            (backing[first_store as usize], backing[last_store as usize]),
            (31, 42)
        );
    }

    // keep: (c) clearing the sole word in a high tile reduces the next cut's extent.
    #[test]
    fn clearing_a_sparse_high_page_shrinks_the_next_cut() {
        let high_page = 3 * TILE_PAGES as u64 - 1;
        let high_word = (high_page + 1) * PAGE_WORDS - 1;
        let mut live = vec![0; high_word as usize + 1];
        live[0] = 7;
        let mut memory =
            SourceMemory::with_data(JoltDevice::default(), RamWords::from_flat(live, 1));
        let initial = RamVersion::from_memory(&memory, RAM_START_ADDRESS, &[]);

        *memory.data.word_mut(high_word as usize).unwrap() = 29;
        let before_clear = initial.refresh(&memory, RAM_START_ADDRESS, &[high_page]);
        assert_eq!(before_clear.nonzero_extent(), high_word + 1);

        *memory.data.word_mut(high_word as usize).unwrap() = 0;
        let after_clear = before_clear.refresh(&memory, RAM_START_ADDRESS, &[high_page]);
        assert_eq!(after_clear.nonzero_extent(), 1);
        assert_eq!(
            after_clear.par_nonzero_words().collect::<Vec<_>>(),
            [(0, 7)]
        );
        let mut dense = [u64::MAX; 4];
        after_clear.copy_into(&mut dense).unwrap();
        assert_eq!(dense, [7, 0, 0, 0]);
        let mut zeroed = [0; 4];
        assert_eq!(
            after_clear
                .copy_into_zeroed_and_sparse(&mut zeroed)
                .unwrap(),
            [(0, 7)]
        );
        assert_eq!(zeroed, [7, 0, 0, 0]);

        assert_eq!(before_clear.nonzero_extent(), high_word + 1);
        assert_eq!(
            before_clear.par_nonzero_words().collect::<Vec<_>>(),
            [(0, 7), (high_word, 29)]
        );
        assert_eq!(
            before_clear.words_from(TILE_PAGES * PAGE_WORDS as usize),
            &[] as &[u64]
        );
        assert_eq!(before_clear.words_from(high_word as usize), &[29]);
    }
}
