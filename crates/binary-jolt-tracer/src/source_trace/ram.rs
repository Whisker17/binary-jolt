//! Identity-addressed RAM and device memory for the source execution paths.
//! See the differences from the upstream emulator in
//! `docs/book/src/implementation/tracing.md`, "The source tracer".

use std::{
    any::Any,
    num::NonZeroUsize,
    panic::{catch_unwind, AssertUnwindSafe},
    thread::{available_parallelism, scope, Builder, ScopedJoinHandle},
};

use common::{
    constants::{DEFAULT_HEAP_SIZE, RAM_START_ADDRESS, STACK_CANARY_SIZE},
    jolt_device::{JoltDevice, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_riscv::{RamRead, RamWrite};
use tracer::emulator::io_gap::IoGapMemory;

use super::segment::{RamVersion, SegmentError};

#[derive(Clone, Copy)]
pub(crate) enum AccessWidth {
    Byte = 1,
    Halfword = 2,
    Word = 4,
    Doubleword = 8,
}

impl AccessWidth {
    pub(crate) fn bytes(self) -> u8 {
        self as u8
    }

    pub(crate) fn mask(self) -> u64 {
        u64::MAX >> ((8 - self.bytes()) * 8)
    }

    /// Replaces the accessed bytes of the first word. Pass a masked value.
    pub(crate) fn merge(self, word: u64, offset: u64, value: u64) -> u64 {
        let shift = offset * 8;
        (word & !(self.mask() << shift)) | (value << shift)
    }

    /// Pass the next aligned word exactly when the access straddles both words.
    pub(crate) fn extract(self, word: u64, offset: u64, second: Option<u64>) -> u64 {
        let mut value = word >> (offset * 8);
        if let Some(second) = second {
            value |= second << ((8 - offset) * 8);
        }
        value & self.mask()
    }

    pub(super) fn store_records(
        self,
        address: u64,
        value: u64,
        pre_value: u64,
        second: Option<u64>,
    ) -> (RamWrite, Option<RamWrite>) {
        let aligned = address & !7;
        let value = value & self.mask();
        let offset = address & 7;
        let post_value = self.merge(pre_value, offset, value);
        let second_write = second.map(|pre_value| {
            let bits = (offset + u64::from(self.bytes()) - 8) * 8;
            let mask = (1_u64 << bits) - 1;
            RamWrite {
                address: aligned + 8,
                pre_value,
                post_value: (pre_value & !mask) | (value >> ((8 - offset) * 8)),
            }
        });
        (
            RamWrite {
                address: aligned,
                pre_value,
                post_value,
            },
            second_write,
        )
    }
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
fn advise_hugepage(words: &mut [u64]) {
    use std::ffi::{c_int, c_void};

    const MADV_HUGEPAGE: c_int = 14;
    const MIN_BYTES: usize = 4 << 20;
    const PAGE_SIZE: usize = 4096;

    unsafe extern "C" {
        fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
    }

    let bytes = size_of_val(words);
    if bytes < MIN_BYTES {
        return;
    }
    let base = words.as_mut_ptr();
    let start = base.addr();
    let aligned_start = start.next_multiple_of(PAGE_SIZE);
    let end = start.saturating_add(bytes);
    if aligned_start < end {
        let len = (end - aligned_start) & !(PAGE_SIZE - 1);
        if len >= MIN_BYTES {
            let aligned_ptr = base.with_addr(aligned_start).cast::<c_void>();
            // SAFETY: `[aligned_start, aligned_start + len)` lies inside the
            // uniquely owned `words` slice and `MADV_HUGEPAGE` is an advisory hint.
            let _ = unsafe { madvise(aligned_ptr, len, MADV_HUGEPAGE) };
        }
    }
}

#[cfg(not(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
fn advise_hugepage(_words: &mut [u64]) {}

#[derive(Default)]
pub(crate) struct RamWords {
    words: Vec<u64>,
    high_water: usize,
    access_words: usize,
}

impl RamWords {
    pub(crate) fn from_admitted_image(
        layout: &MemoryLayout,
        image: &[(u64, u64)],
        test_elf: bool,
    ) -> Option<Self> {
        const BLOCK_WORDS: usize = 1 << 16;
        let ordered = |pair: &[(u64, u64)]| pair[0].0 < pair[1].0;
        let workers = if image.len() >= BLOCK_WORDS {
            available_parallelism().map_or(1, NonZeroUsize::get).min(8)
        } else {
            1
        };
        let is_ordered = if workers > 1 {
            check_ordered_parallel(image, workers, |chunk, prev| {
                let boundary_ok = prev
                    .zip(chunk.first())
                    .is_none_or(|(prior, &(first, _))| prior < first);
                boundary_ok && chunk.windows(2).all(ordered)
            })
        } else {
            image.windows(2).all(ordered)
        };
        if !is_ordered {
            return None;
        }
        let ram_start = RAM_START_ADDRESS.checked_sub(layout.get_lowest_address())? / 8;
        let (_, image) = image.split_at(image.partition_point(|&(word, _)| word < ram_start));
        let high_water = image.last().map_or(Some(0), |&(last, _)| {
            usize::try_from(last.checked_sub(ram_start)?.checked_add(1)?).ok()
        })?;
        let capacity = usize::try_from(layout.ram_size().ok()? / 8).ok()?;
        let access_words = if test_elf {
            capacity.min((DEFAULT_HEAP_SIZE / 8) as usize)
        } else {
            capacity
        };
        let mut words = vec![0; (high_water <= capacity).then_some(access_words.max(high_water))?];
        advise_hugepage(&mut words);
        let write = |dest: &mut [u64], start: u64, image: &[(u64, u64)]| {
            for &(word, value) in image {
                *dest.get_mut(usize::try_from(word.checked_sub(start)?).ok()?)? = value;
            }
            Some(())
        };
        if workers > 1 && high_water >= BLOCK_WORDS {
            let active = words.get_mut(..high_water)?;
            if !write_blocks_parallel(active, workers, ram_start, image, write) {
                return None;
            }
        } else {
            write(&mut words, ram_start, image)?;
        }
        Some(Self {
            words,
            high_water,
            access_words,
        })
    }

    pub(crate) fn from_flat(words: Vec<u64>, touched: usize) -> Self {
        assert!(touched <= words.len());
        Self {
            access_words: words.len(),
            words,
            high_water: touched,
        }
    }

    /// The backing and its tracked prefix length. The prefix covers the
    /// nonzero initial image and every subsequent access. Native callers
    /// maintain it by reporting touches.
    pub(crate) fn flat_parts(&self) -> (&[u64], usize) {
        (&self.words, self.high_water)
    }

    pub(crate) fn access_bytes(&self) -> u64 {
        self.access_words as u64 * 8
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        self.words.capacity().saturating_mul(size_of::<u64>())
    }

    pub(super) fn install_version(
        &mut self,
        ram: &RamVersion,
        touched: usize,
        ram_words: usize,
    ) -> Result<(), SegmentError> {
        if self.words.len() != ram_words {
            *self = Self::from_flat(vec![0; ram_words], 0);
        }
        let span = touched.max(self.high_water);
        ram.copy_into(self.words.get_mut(..span).ok_or(SegmentError::Geometry)?)?;
        self.high_water = touched;
        Ok(())
    }

    #[inline]
    pub(crate) fn word_mut(&mut self, index: usize) -> Option<&mut u64> {
        let word = self.words.get_mut(index)?;
        self.high_water = self.high_water.max(index + 1);
        Some(word)
    }

    /// Loan the backing to a synchronous native caller and count every word
    /// as touched. The caller must stop using the raw pointer before replacing
    /// the backing and pause pointer access during Rust memory callbacks.
    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn native_flat_parts(&mut self) -> (*mut u64, usize) {
        self.high_water = self.words.len();
        self.native_flat_parts_tracked()
    }

    /// As in `native_flat_parts`, but the caller reports its largest access
    /// through `observe_native_access` before snapshotting or inspecting RAM.
    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn native_flat_parts_tracked(&mut self) -> (*mut u64, usize) {
        (self.words.as_mut_ptr(), self.words.len())
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn observe_native_access(&mut self, address: u64) {
        let _ = self.touch(address);
    }

    pub(crate) fn materialized_nonzero_bytes(&self) -> Vec<(u64, u8)> {
        self.words[..self.high_water]
            .iter()
            .enumerate()
            .filter(|&(_, &word)| word != 0)
            .flat_map(|(index, word)| {
                (0..8)
                    .zip(word.to_le_bytes())
                    .filter(|&(_, byte)| byte != 0)
                    .map(move |(offset, byte)| (index as u64 * 8 + offset, byte))
            })
            .collect()
    }

    #[inline]
    fn holds(&self, address: u64) -> bool {
        (address - RAM_START_ADDRESS) / 8 < self.access_words as u64
    }

    #[inline]
    fn touch(&mut self, address: u64) -> usize {
        assert!(address >= RAM_START_ADDRESS && self.holds(address));
        let index = ((address - RAM_START_ADDRESS) / 8) as usize;
        self.high_water = self.high_water.max(index + 1);
        index
    }

    #[inline]
    fn read(&mut self, address: u64) -> u64 {
        let index = self.touch(address);
        // SAFETY: touch checks the index and native execution pauses for the
        // entire callback. Vec::as_ptr preserves pointers from as_mut_ptr.
        unsafe { self.words.as_ptr().add(index).read() }
    }

    #[inline]
    fn write(&mut self, address: u64, value: u64) {
        let index = self.touch(address);
        // SAFETY: touch checks the index and native execution pauses for the
        // entire callback. Vec::as_mut_ptr preserves the existing raw loan.
        unsafe { self.words.as_mut_ptr().add(index).write(value) };
    }
}

pub(crate) struct SourceMemory {
    pub(crate) data: RamWords,
    pub(crate) jolt_device: JoltDevice,
    pub(crate) io_gap: IoGapMemory,
    pub(crate) source_protected_words: Option<ProtectedWords>,
    pub(crate) source_misaligned_accesses: bool,
}

impl SourceMemory {
    pub(crate) fn with_data(mut jolt_device: JoltDevice, data: RamWords) -> Self {
        jolt_device.outputs.reserve(
            (jolt_device.memory_layout.max_output_size as usize)
                .saturating_sub(jolt_device.outputs.len()),
        );
        Self {
            data,
            jolt_device,
            io_gap: IoGapMemory::default(),
            source_protected_words: None,
            source_misaligned_accesses: false,
        }
    }

    pub(crate) fn replay_seed(&self) -> Self {
        let jolt_device = JoltDevice {
            inputs: self.jolt_device.inputs.clone(),
            trusted_advice: self.jolt_device.trusted_advice.clone(),
            untrusted_advice: self.jolt_device.untrusted_advice.clone(),
            outputs: Vec::new(),
            panic: false,
            memory_layout: self.jolt_device.memory_layout.clone(),
        };
        Self {
            data: RamWords::default(),
            jolt_device,
            io_gap: IoGapMemory::default(),
            source_protected_words: self.source_protected_words.clone(),
            source_misaligned_accesses: self.source_misaligned_accesses,
        }
    }

    /// Below RAM all I/O regions are doubleword aligned, so checking the
    /// effective address also admits observation of its aligned word.
    pub(crate) fn is_observable(&self, address: u64, store: bool) -> bool {
        let writable = store && !self.source_word_is_protected(address);
        let device = &self.jolt_device;
        if address >= RAM_START_ADDRESS {
            let layout = &device.memory_layout;
            address < layout.heap_end
                && self.data.holds(address)
                && (!writable
                    || !(layout.stack_end..layout.stack_end + STACK_CANARY_SIZE).contains(&address))
        } else {
            device.is_output(address)
                || device.is_io_gap(address)
                || (!writable
                    && (device.is_input(address)
                        || device.is_trusted_advice(address)
                        || device.is_untrusted_advice(address)))
        }
    }

    /// Checks a contiguous RAM port. The caller separately checks each write
    /// for changes to protected words.
    #[inline]
    pub(crate) fn admits_ram_port(&self, first: u64, words: usize, store: bool) -> bool {
        let Some(last) = words
            .checked_mul(8)
            .and_then(|bytes| bytes.checked_sub(1))
            .and_then(|bytes| first.checked_add(bytes as u64))
        else {
            return false;
        };
        let layout = &self.jolt_device.memory_layout;
        first >= RAM_START_ADDRESS
            && first.is_multiple_of(8)
            && last < layout.heap_end
            && self.data.holds(last)
            && (!store || last < layout.stack_end || first >= layout.stack_end + STACK_CANARY_SIZE)
    }

    /// Fast stores at or above this address clear code, the canary and protected words.
    pub(crate) fn store_floor(&self, code_end: u64) -> Option<u64> {
        let layout = &self.jolt_device.memory_layout;
        let protected_end = self
            .source_protected_words
            .as_ref()
            .and_then(|words| words.ranges().last())
            .map_or(0, |range| range.end);
        let protected_end = u128::from(layout.get_lowest_address()) + u128::from(protected_end) * 8;
        let canary_end = layout
            .stack_end
            .checked_add(STACK_CANARY_SIZE)?
            .checked_next_multiple_of(8)?;
        Some(
            code_end
                .max(canary_end)
                .max(u64::try_from(protected_end).unwrap_or(u64::MAX)),
        )
    }

    fn source_word_is_protected(&self, address: u64) -> bool {
        protected_word(
            &self.jolt_device.memory_layout,
            self.source_protected_words.as_ref(),
            address,
        )
    }

    /// The canary can start and end inside a doubleword. Both boundary
    /// doublewords keep their values, including their bytes outside the canary.
    fn overlaps_canary(&self, address: u64) -> bool {
        let layout = &self.jolt_device.memory_layout;
        let word = address & !7;
        word + 7 >= layout.stack_end && word < layout.stack_end + STACK_CANARY_SIZE
    }

    pub(crate) fn source_value_change_is_protected(
        &self,
        address: u64,
        before: u64,
        after: u64,
    ) -> bool {
        before != after && (self.overlaps_canary(address) || self.source_word_is_protected(address))
    }

    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn load_observed(&mut self, address: u64, width: AccessWidth) -> (u64, RamRead) {
        self.load_observed_with_second_word(address, width, None)
    }

    /// Loads a prevalidated access. Pass the next aligned word exactly when
    /// the access straddles both words.
    pub(crate) fn load_observed_with_second_word(
        &mut self,
        address: u64,
        width: AccessWidth,
        second: Option<u64>,
    ) -> (u64, RamRead) {
        let read = RamRead {
            address: address & !7,
            value: self.load_doubleword_raw(address & !7),
        };
        (width.extract(read.value, address & 7, second), read)
    }

    /// Computes write records before applying a prevalidated store. Pass the
    /// next aligned word exactly when the access straddles both words.
    pub(crate) fn prepare_observed_store(
        &mut self,
        address: u64,
        width: AccessWidth,
        value: u64,
        second: Option<u64>,
    ) -> (RamWrite, Option<RamWrite>) {
        let pre_value = self.load_doubleword_raw(address & !7);
        width.store_records(address, value, pre_value, second)
    }

    /// Applies records from `prepare_observed_store` after the caller checks
    /// both words against the store protections.
    pub(crate) fn apply_observed_store(
        &mut self,
        address: u64,
        width: AccessWidth,
        value: u64,
        write: RamWrite,
        second: Option<RamWrite>,
    ) {
        if address >= RAM_START_ADDRESS {
            self.store_doubleword_raw(write.address, write.post_value);
        } else {
            let io_bytes = (RAM_START_ADDRESS - address).min(u64::from(width.bytes()));
            for (offset, byte) in (0..io_bytes).zip(value.to_le_bytes()) {
                let address = address + offset;
                if !self.source_word_is_protected(address) {
                    if self.jolt_device.is_io_gap(address) {
                        self.io_gap.store_byte(address, byte);
                    } else {
                        self.jolt_device.store(address, byte);
                    }
                }
            }
        }
        if let Some(second) = second.filter(|word| word.address >= RAM_START_ADDRESS) {
            self.store_doubleword_raw(second.address, second.post_value);
        }
    }

    /// Reads a prevalidated, aligned doubleword.
    pub(crate) fn load_doubleword_raw(&mut self, address: u64) -> u64 {
        debug_assert!(address.is_multiple_of(8));
        if address >= RAM_START_ADDRESS {
            return self.data.read(address);
        }
        self.load_io_doubleword(address)
    }

    /// Reads a prevalidated, aligned port word without changing the replay prefix.
    pub(super) fn peek_doubleword_raw(&self, address: u64) -> u64 {
        if address >= RAM_START_ADDRESS {
            let (words, _) = self.data.flat_parts();
            words[((address - RAM_START_ADDRESS) / 8) as usize]
        } else {
            self.load_io_doubleword(address)
        }
    }

    fn load_io_doubleword(&self, address: u64) -> u64 {
        let device = &self.jolt_device;
        let layout = &device.memory_layout;
        if device.is_io_gap(address) {
            self.io_gap.load_doubleword(address)
        } else {
            if device.is_untrusted_advice(address) {
                let offset = (address - layout.untrusted_advice_start) as usize;
                if let Some(word) = device
                    .untrusted_advice
                    .get(offset..offset + 8)
                    .and_then(|bytes| bytes.try_into().ok())
                {
                    return u64::from_le_bytes(word);
                }
            }
            u64::from_le_bytes(std::array::from_fn(|offset| {
                device.load(address + offset as u64)
            }))
        }
    }

    pub(crate) fn store_doubleword_raw(&mut self, address: u64, value: u64) {
        debug_assert!(address >= RAM_START_ADDRESS && address.is_multiple_of(8));
        self.data.write(address, value);
    }

    pub(crate) fn heap_bytes(&self) -> usize {
        let device = &self.jolt_device;
        let protected = self
            .source_protected_words
            .as_ref()
            .map_or(0, |words| size_of_val(words.ranges()));
        self.data
            .capacity_bytes()
            .saturating_add(device.inputs.capacity())
            .saturating_add(device.outputs.capacity())
            .saturating_add(device.trusted_advice.capacity())
            .saturating_add(device.untrusted_advice.capacity())
            .saturating_add(protected)
    }
}

pub(super) fn protected_word(
    layout: &MemoryLayout,
    mask: Option<&ProtectedWords>,
    address: u64,
) -> bool {
    mask.is_some_and(|mask| {
        layout
            .remap_word_address(address)
            .ok()
            .flatten()
            .is_some_and(|word| mask.contains(word))
    })
}

fn check_ordered_parallel<F>(image: &[(u64, u64)], workers: usize, check_chunk: F) -> bool
where
    F: Fn(&[(u64, u64)], Option<u64>) -> bool + Sync,
{
    let chunk_len = image.len().div_ceil(workers);
    let check_chunk = &check_chunk;
    scope(|s| {
        enum ChunkOutcome<'scope> {
            Spawned(ScopedJoinHandle<'scope, bool>),
            Inline(Result<bool, Box<dyn Any + Send>>),
        }
        let mut outcomes = Vec::with_capacity(workers);
        for (chunk_idx, chunk) in image.chunks(chunk_len).enumerate() {
            let prev = (chunk_idx > 0).then(|| image[chunk_idx * chunk_len - 1].0);
            if let Ok(handle) = Builder::new().spawn_scoped(s, move || check_chunk(chunk, prev)) {
                outcomes.push(ChunkOutcome::Spawned(handle));
            } else {
                let inline = catch_unwind(AssertUnwindSafe(|| check_chunk(chunk, prev)));
                outcomes.push(ChunkOutcome::Inline(inline));
            }
        }
        let mut all_ok = true;
        for outcome in outcomes {
            let joined = match outcome {
                ChunkOutcome::Spawned(handle) => handle.join(),
                ChunkOutcome::Inline(result) => result,
            };
            match joined {
                Ok(ordered) => all_ok &= ordered,
                Err(payload) => {
                    crate::dispose_panic_payload(payload);
                    crate::record_worker_panic("scout RAM ordering worker panicked");
                    all_ok = false;
                }
            }
        }
        all_ok
    })
}

fn write_blocks_parallel<F>(
    active: &mut [u64],
    workers: usize,
    ram_start: u64,
    image: &[(u64, u64)],
    write_block: F,
) -> bool
where
    F: Fn(&mut [u64], u64, &[(u64, u64)]) -> Option<()> + Sync,
{
    let chunk_words = active.len().div_ceil(workers);
    let write_block = &write_block;
    let (ok, spawn_failed) = scope(|s| {
        let mut handles = Vec::with_capacity(workers);
        let mut spawn_failed = false;
        for (block, dest) in active.chunks_mut(chunk_words).enumerate() {
            let start = ram_start + (block * chunk_words) as u64;
            let end = start + dest.len() as u64;
            let first = image.partition_point(|&(word, _)| word < start);
            let last = image.partition_point(|&(word, _)| word < end);
            let slice = image.get(first..last);
            if let Ok(handle) = Builder::new().spawn_scoped(s, move || {
                let slice = slice?;
                write_block(dest, start, slice)
            }) {
                handles.push(handle);
            } else {
                spawn_failed = true;
                break;
            }
        }
        let mut ok = true;
        for handle in handles {
            match handle.join() {
                Ok(Some(())) => {}
                Ok(None) => ok = false,
                Err(payload) => {
                    crate::dispose_panic_payload(payload);
                    crate::record_worker_panic("scout RAM write worker panicked");
                    ok = false;
                }
            }
        }
        (ok, spawn_failed)
    });
    if !ok {
        return false;
    }
    if spawn_failed {
        return match catch_unwind(AssertUnwindSafe(|| write_block(active, ram_start, image))) {
            Ok(Some(())) => true,
            Ok(None) => false,
            Err(payload) => {
                crate::dispose_panic_payload(payload);
                crate::record_worker_panic("scout RAM write worker panicked");
                false
            }
        };
    }
    true
}

#[cfg(test)]
mod tests {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicUsize, Ordering},
    };

    use super::{check_ordered_parallel, write_blocks_parallel};
    #[cfg(feature = "transpile-experimental")]
    use super::{RamVersion, RamWords, RAM_START_ADDRESS};

    // keep: (c) replay clears native writes outside the restored RAM version
    #[cfg(feature = "transpile-experimental")]
    #[test]
    fn installing_an_earlier_ram_version_clears_native_writes() {
        let mut ram = RamWords::from_flat(vec![1, 0, 0, 0], 1);
        let (words, length) = ram.native_flat_parts_tracked();
        ram.write(RAM_START_ADDRESS + 8, 17);
        assert_eq!(ram.read(RAM_START_ADDRESS + 8), 17);
        // SAFETY: the allocation has length words and remains live across the callback accesses.
        unsafe { words.add(length - 1).write(42) };
        ram.observe_native_access(RAM_START_ADDRESS + 24);
        assert_eq!(
            ram.materialized_nonzero_bytes(),
            [(0, 1), (8, 17), (24, 42)]
        );
        ram.install_version(&RamVersion::from_flat(&[2]), 1, length)
            .unwrap();
        assert_eq!(ram.flat_parts(), (&[2, 0, 0, 0][..], 1));
        assert_eq!(ram.materialized_nonzero_bytes(), [(0, 2)]);
    }

    // keep: (b) RAM preparation drains all scoped workers on mixed failure and panic without unwinding
    #[test]
    fn parallel_ram_helpers_drain_siblings_on_failure_and_panic() {
        let image = [(0, 1), (1, 2), (2, 3), (3, 4)];
        let seen_order = AtomicUsize::new(0);
        let ordered = catch_unwind(AssertUnwindSafe(|| {
            check_ordered_parallel(&image, 2, |_, prev| {
                let _ = seen_order.fetch_add(1, Ordering::AcqRel);
                assert!(prev.is_none(), "injected order panic");
                false
            })
        }))
        .unwrap();
        assert_eq!(seen_order.load(Ordering::Acquire), 2);
        assert!(!ordered);

        let seen_write = AtomicUsize::new(0);
        let mut words = [0_u64; 4];
        let written = catch_unwind(AssertUnwindSafe(|| {
            write_blocks_parallel(&mut words, 2, 0, &image, |_, start, _| {
                let _ = seen_write.fetch_add(1, Ordering::AcqRel);
                assert_eq!(start, 0, "injected write panic");
                None
            })
        }))
        .unwrap();
        assert_eq!(seen_write.load(Ordering::Acquire), 2);
        assert!(!written);

        let seen_both = AtomicUsize::new(0);
        let both_order = catch_unwind(AssertUnwindSafe(|| {
            check_ordered_parallel(&image, 2, |chunk, _| {
                let _ = seen_both.fetch_add(1, Ordering::AcqRel);
                assert_eq!(chunk.len(), 0, "injected double order panic");
                true
            })
        }))
        .unwrap();
        assert_eq!(seen_both.load(Ordering::Acquire), 2);
        assert!(!both_order);
    }
}
