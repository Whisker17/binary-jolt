use super::{add, CensusError};
use binary_jolt_arith::WORD_BYTES;
use binary_jolt_isa::{PortAccess, PortCycle, SourceTraceRow};
use binary_jolt_tracer::SourceChunk;
use common::{constants::RAM_START_ADDRESS, jolt_device::MemoryLayout};
use jolt_riscv::RamAccess;
use libc::{MAP_ANON, MAP_FAILED, MAP_PRIVATE, PROT_READ, PROT_WRITE};
use object::{File, Object, ObjectSymbol};
use serde::Serialize;
use serde_json::{json, Value};
use std::{io::Error as IoError, ptr::NonNull};

pub(super) struct Memory {
    layout: MemoryLayout,
    stack_top: u64,
    stack_min: Option<u64>,
    cursor_address: u64,
    cursor: Cursor,
    reads: WordMap,
    writes: WordMap,
    pub cut_words: WordMap,
    tallies: [Tally; REGIONS.len()],
    address_high_water: Option<u64>,
    distinct_words: usize,
    peak_rss: usize,
}

const REGIONS: [&str; 9] = [
    "trusted_advice",
    "block_advice",
    "public_input",
    "output",
    "io_gap",
    "program",
    "stack",
    "heap",
    "ram_padding",
];

fn touch_region(layout: &MemoryLayout, stack_top: u64, address: u64) -> usize {
    if (layout.trusted_advice_start..layout.trusted_advice_end).contains(&address) {
        return 0;
    }
    if (layout.untrusted_advice_start..layout.untrusted_advice_end).contains(&address) {
        return 1;
    }
    2 + [
        layout.input_end,
        layout.io_end,
        RAM_START_ADDRESS,
        layout.stack_end,
        stack_top,
        layout.heap_end,
    ]
    .partition_point(|&end| end <= address)
}

#[derive(Clone, Copy, Default, Serialize)]
struct Tally {
    reads: usize,
    writes: usize,
    read_addresses: usize,
    write_addresses: usize,
}

pub(super) struct Cursor {
    base: u64,
    end: u64,
    high_water: Option<u64>,
}

impl Cursor {
    pub(super) fn new(base: u64, end: u64) -> Result<Self, CensusError> {
        if base >= end {
            return Err(CensusError::Geometry("allocator bounds"));
        }
        Ok(Self {
            base,
            end,
            high_water: None,
        })
    }

    pub(super) fn observe(&mut self, address: u64) -> Result<(), CensusError> {
        if !(self.base..=self.end).contains(&address) {
            return Err(CensusError::ArenaCursor(address));
        }
        self.high_water = Some(self.high_water.unwrap_or_default().max(address - self.base));
        Ok(())
    }

    pub(super) fn high_water(&self) -> Result<u64, CensusError> {
        self.high_water.ok_or(CensusError::MissingCursor)
    }
}

impl Memory {
    pub(super) fn new(elf: &[u8], layout: MemoryLayout) -> Result<Self, CensusError> {
        let elf = File::parse(elf)?;
        let symbol = |name| {
            elf.symbols()
                .find(|symbol| symbol.name().ok() == Some(name))
                .map(|symbol| symbol.address())
                .ok_or(CensusError::MissingSymbol(name))
        };
        let mut cursors = elf.symbols().filter(|symbol| {
            symbol.size() == WORD_BYTES
                && symbol
                    .name()
                    .is_ok_and(|name| name.contains("7runtime9ALLOCATOR.1.llvm."))
        });
        let cursor_address = cursors
            .next()
            .filter(|_| cursors.next().is_none())
            .map(|symbol| symbol.address())
            .ok_or(CensusError::MissingSymbol("reviewed allocator cursor"))?;
        let stack_top = symbol("__stack_top")?;
        let stack_size = symbol("__jeth_stack_size")?;
        let canary = symbol("__jeth_stack_canary_size")?;
        let end = symbol("__program_end")?;
        let heap = symbol("__jeth_heap_capacity")?;
        let advice_length = symbol("__jeth_advice_length")?;
        let advice_start = symbol("__jeth_advice_start")?;
        let output_size = symbol("__jeth_output_size")?;
        let output_start = symbol("__jeth_output_start")?;
        let ram_start = symbol("__jeth_ram_start")?;
        if (
            stack_size,
            heap,
            advice_length,
            advice_start,
            output_size,
            output_start,
            ram_start,
        ) != (
            layout.stack_size,
            layout.heap_size,
            layout.max_untrusted_advice_size,
            layout.untrusted_advice_start,
            layout.max_output_size,
            layout.output_start,
            RAM_START_ADDRESS,
        ) || end != layout.stack_end
            || end
                .checked_add(canary)
                .and_then(|n| n.checked_add(stack_size))
                != Some(stack_top)
            || stack_top.checked_add(heap) != Some(layout.heap_end)
            || !(RAM_START_ADDRESS..end).contains(&cursor_address)
        {
            return Err(CensusError::Geometry(
                "effective layout differs from ELF symbols",
            ));
        }
        let words = layout
            .max_ram_k()
            .map_err(|_| CensusError::Geometry("address aperture"))?;
        let cursor = Cursor::new(stack_top, layout.heap_end)?;
        Ok(Self {
            layout,
            stack_top,
            stack_min: None,
            cursor_address,
            cursor,
            reads: WordMap::new(words)?,
            writes: WordMap::new(words)?,
            cut_words: WordMap::new(words)?,
            tallies: [Tally::default(); REGIONS.len()],
            address_high_water: None,
            distinct_words: 0,
            peak_rss: 0,
        })
    }

    pub(super) fn source(
        &mut self,
        chunk: &SourceChunk,
        ports: &[PortCycle],
    ) -> Result<(), CensusError> {
        let mut seconds = chunk.second_words.iter().peekable();
        let mut ports = ports.iter().peekable();
        for (offset, row) in chunk.rows.iter().enumerate() {
            let cycle = add(chunk.first_cycle, offset)?;
            let absolute_row = u64::try_from(cycle)?;
            if seconds.peek().is_some_and(|word| word.row < absolute_row)
                || ports.peek().is_some_and(|call| call.cycle < cycle)
            {
                return Err(CensusError::Geometry("source sidecar order"));
            }
            let second = seconds.next_if(|word| word.row == absolute_row);
            self.source_row(row, second.map(|word| word.post_value))?;
            if let Some(port) = ports.next_if(|call| call.cycle == cycle) {
                self.source_port(port)?;
            }
        }
        if seconds.next().is_some() || ports.next().is_some() {
            return Err(CensusError::Geometry("source sidecar outside its batch"));
        }
        Ok(())
    }

    pub(super) fn source_row(
        &mut self,
        row: &SourceTraceRow,
        second: Option<u64>,
    ) -> Result<(), CensusError> {
        if let Some(write) = row.registers().rd.filter(|write| write.register == 2) {
            // _start uses AUIPC and ADDI to put sp at __stack_top.
            if self.stack_min.is_some() || write.post_value == self.stack_top {
                self.stack_min = Some(
                    self.stack_min
                        .unwrap_or(self.stack_top)
                        .min(write.post_value),
                );
            }
        }
        match row.ram_access() {
            RamAccess::Read(value) => {
                self.observe_word(value.address, true, false, None)?;
                if second.is_some() {
                    self.observe_word(next_word(value.address)?, true, false, None)?;
                }
            }
            RamAccess::Write(value) => {
                self.observe_word(value.address, false, true, Some(value.post_value))?;
                if let Some(post) = second {
                    self.observe_word(next_word(value.address)?, false, true, Some(post))?;
                }
            }
            RamAccess::NoOp if second.is_none() => {}
            RamAccess::NoOp => return Err(CensusError::Geometry("second word without scalar RAM")),
        }
        Ok(())
    }

    fn source_port(&mut self, cycle: &PortCycle) -> Result<(), CensusError> {
        let mut descriptions = cycle.call.ports();
        for port in &cycle.ports {
            let description = descriptions
                .next()
                .ok_or(CensusError::Geometry("extra source port"))?;
            if description.words != port.pre_words.len() {
                return Err(CensusError::Geometry("source port extent"));
            }
            let read = matches!(
                description.access,
                PortAccess::Read(_) | PortAccess::ReadWrite(_, _)
            );
            let write = description.access.writes();
            for (i, &word) in port.pre_words.iter().enumerate() {
                let address = word_address(port.first_address, i)?;
                let post = port
                    .xor_deltas
                    .as_ref()
                    .and_then(|deltas| deltas.get(i))
                    .map(|delta| word ^ delta);
                self.observe_word(address, read, write, post)?;
            }
        }
        if descriptions.next().is_some() {
            return Err(CensusError::Geometry("missing source port"));
        }
        Ok(())
    }

    fn observe_word(
        &mut self,
        address: u64,
        read: bool,
        write: bool,
        post: Option<u64>,
    ) -> Result<(), CensusError> {
        let word = self.word_index(address)?;
        let r = self.reads.test(word)?;
        let w = self.writes.test(word)?;
        if !r && !w {
            self.distinct_words = add(self.distinct_words, 1)?;
        }
        self.address_high_water = Some(self.address_high_water.unwrap_or(0).max(address));
        let region = touch_region(&self.layout, self.stack_top, address);
        let tally = self
            .tallies
            .get_mut(region)
            .ok_or(CensusError::Address(address))?;
        if read {
            tally.reads = add(tally.reads, 1)?;
            if self.reads.mark(word)? {
                tally.read_addresses = add(tally.read_addresses, 1)?;
            }
        }
        if write {
            tally.writes = add(tally.writes, 1)?;
            if self.writes.mark(word)? {
                tally.write_addresses = add(tally.write_addresses, 1)?;
            }
            if address == self.cursor_address {
                self.cursor
                    .observe(post.ok_or(CensusError::MissingCursor)?)?;
            }
        }
        Ok(())
    }

    pub(super) fn word_index(&self, address: u64) -> Result<usize, CensusError> {
        let relative = address
            .checked_sub(self.layout.get_lowest_address())
            .filter(|n| n.is_multiple_of(WORD_BYTES))
            .ok_or(CensusError::Address(address))?;
        Ok(usize::try_from(relative / WORD_BYTES)?)
    }

    pub(super) fn close_cut(&mut self, terminal: bool) -> Result<usize, CensusError> {
        let resident = add(
            add(self.reads.resident()?, self.writes.resident()?)?,
            self.cut_words.resident()?,
        )?;
        self.peak_rss = self.peak_rss.max(resident);
        let count = self.cut_words.count;
        if !terminal {
            self.cut_words = WordMap::new(self.cut_words.words)?;
        }
        Ok(count)
    }

    pub(super) fn json(&self, advice_bytes: usize, chunks: usize) -> Result<Value, CensusError> {
        let stack_min = self
            .stack_min
            .ok_or(CensusError::Geometry("stack pointer was not initialized"))?;
        let stack = self
            .stack_top
            .checked_sub(stack_min)
            .ok_or(CensusError::Geometry("stack high water"))?;
        let heap = self.cursor.high_water()?;
        let by_region: Value = REGIONS
            .into_iter()
            .zip(self.tallies)
            .map(|(name, counts)| (name.to_owned(), json!(counts)))
            .collect();
        let margin = |limit: u64, used: u64| -> Result<i64, CensusError> {
            Ok(i64::try_from(i128::from(limit) - i128::from(used))?)
        };
        Ok(json!({
            "stack": {
                "used_bytes": stack, "high_water_sp": stack_min, "stack_top": self.stack_top,
                "limit_bytes": self.layout.stack_size,
                "remaining_bytes": margin(self.layout.stack_size, stack)?,
            },
            "heap": {
                "allocator_high_water_bytes": heap, "cursor_address": self.cursor_address,
                "cursor_high_water_address": self.stack_top.checked_add(heap).ok_or(CensusError::Geometry("cursor high water"))?,
                "heap_base": self.stack_top, "heap_end": self.layout.heap_end,
                "limit_bytes": self.layout.heap_size, "remaining_bytes": margin(self.layout.heap_size, heap)?,
                "source": "release",
            },
            "block_advice": {
                "framed_bytes": advice_bytes, "limit_bytes": self.layout.max_untrusted_advice_size,
                "remaining_bytes": margin(self.layout.max_untrusted_advice_size, u64::try_from(advice_bytes)?)?,
            },
            "chunks": {
                "used": chunks, "limit": 256, "remaining": margin(256, u64::try_from(chunks)?)?,
            },
            "touched": {
                "address_high_water": self.address_high_water, "distinct_words": self.distinct_words,
                "by_region": by_region,
            },
            "observer_peak_rss_bytes": self.peak_rss,
            "observer_peak_rss_basis": "maximum resident bytes of observer-owned address maps sampled at cut boundaries",
        }))
    }
}

pub(super) fn word_address(first: u64, index: usize) -> Result<u64, CensusError> {
    u64::try_from(index)?
        .checked_mul(WORD_BYTES)
        .and_then(|n| first.checked_add(n))
        .ok_or(CensusError::Address(first))
}

fn next_word(address: u64) -> Result<u64, CensusError> {
    word_address(address, 1)
}

pub(super) struct WordMap {
    words: usize,
    len: usize,
    page_size: usize,
    ptr: NonNull<u8>,
    count: usize,
}

impl WordMap {
    fn new(words: usize) -> Result<Self, CensusError> {
        // SAFETY: _SC_PAGESIZE takes no pointer argument.
        let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_size = usize::try_from(page_size)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(IoError::last_os_error)?;
        let len = words
            .div_ceil(8)
            .div_ceil(page_size)
            .checked_mul(page_size)
            .filter(|&n| n != 0 && n <= isize::MAX as usize)
            .ok_or(CensusError::Geometry("observer address map"))?;
        // SAFETY: anonymous private pages have no backing descriptor. The mapping
        // is exclusively owned by this value and len is a checked page multiple.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANON,
                -1,
                0,
            )
        };
        if ptr == MAP_FAILED {
            return Err(IoError::last_os_error().into());
        }
        let ptr = NonNull::new(ptr.cast()).ok_or(CensusError::Geometry("null observer map"))?;
        Ok(Self {
            words,
            len,
            page_size,
            ptr,
            count: 0,
        })
    }

    pub(super) fn mark(&mut self, word: usize) -> Result<bool, CensusError> {
        let (ptr, bit) = self.location(word)?;
        // SAFETY: location bounds the byte in the exclusive mapping.
        let old = unsafe { *ptr };
        if old & bit != 0 {
            return Ok(false);
        }
        // SAFETY: same bound, and the mapping is writable.
        unsafe { *ptr = old | bit };
        self.count = add(self.count, 1)?;
        Ok(true)
    }

    fn test(&self, word: usize) -> Result<bool, CensusError> {
        let (ptr, bit) = self.location(word)?;
        // SAFETY: location bounds the byte within the readable mapping.
        Ok(unsafe { *ptr } & bit != 0)
    }

    fn location(&self, word: usize) -> Result<(*mut u8, u8), CensusError> {
        if word >= self.words {
            return Err(CensusError::Geometry("guest word outside observer map"));
        }
        // SAFETY: word / 8 is less than the length rounded up to full pages.
        Ok((unsafe { self.ptr.as_ptr().add(word / 8) }, 1 << (word % 8)))
    }

    fn resident(&self) -> Result<usize, CensusError> {
        let mut pages = vec![0_u8; self.len / self.page_size];
        // SAFETY: the range is an owned mapping and the vector has a byte per page.
        let result = unsafe {
            libc::mincore(
                self.ptr.as_ptr().cast(),
                self.len,
                pages.as_mut_ptr().cast(),
            )
        };
        if result != 0 {
            return Err(IoError::last_os_error().into());
        }
        Ok(pages.into_iter().filter(|state| state & 1 != 0).count() * self.page_size)
    }
}

impl Drop for WordMap {
    fn drop(&mut self) {
        // SAFETY: the pointer and length still denote exactly the owned mapping.
        let _ = unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
    }
}

#[cfg(test)]
mod tests {
    // keep: (b) block advice precedes the trusted range when its capacity is larger
    #[test]
    #[expect(clippy::unwrap_used, reason = "the fixture has valid advice geometry")]
    fn block_census_uses_named_advice_ranges() {
        use super::{touch_region, MemoryLayout, REGIONS, WORD_BYTES};
        use common::jolt_device::MemoryConfig;

        for trusted_size in [0, WORD_BYTES] {
            let layout = MemoryLayout::try_new(&MemoryConfig {
                max_trusted_advice_size: trusted_size,
                max_untrusted_advice_size: 2 * WORD_BYTES,
                program_size: Some(WORD_BYTES),
                ..MemoryConfig::default()
            })
            .unwrap();
            let stack_top = layout.heap_end - layout.heap_size;
            let label = |address| REGIONS[touch_region(&layout, stack_top, address)];
            assert_eq!(label(layout.untrusted_advice_start), "block_advice");
            assert_eq!(
                label(layout.untrusted_advice_end - WORD_BYTES),
                "block_advice"
            );
            if trusted_size > 0 {
                assert_eq!(label(layout.trusted_advice_start), "trusted_advice");
            }
            assert_eq!(label(layout.input_start), "public_input");
        }
    }
}
