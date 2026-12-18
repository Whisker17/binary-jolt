use std::collections::HashMap;

use binary_jolt_arith::WORD_BYTES;
use binary_jolt_isa::{PortCycle, SecondWord, SourceTraceRow};
use common::jolt_device::MemoryLayout;
use jolt_riscv::RamAccess;

use super::CallerError;

const PAGE_WORDS: usize = 512;

struct Page {
    words: [u64; PAGE_WORDS],
    written: [u64; PAGE_WORDS / u64::BITS as usize],
}

impl Page {
    fn new() -> Self {
        Self {
            words: [0; PAGE_WORDS],
            written: [0; PAGE_WORDS / u64::BITS as usize],
        }
    }

    fn get(&self, word: usize) -> Option<u64> {
        let (map, bit) = (word / u64::BITS as usize, word % u64::BITS as usize);
        (self.written[map] & (1 << bit) != 0).then(|| self.words[word])
    }

    fn write(&mut self, word: usize, value: u64) {
        let (map, bit) = (word / u64::BITS as usize, word % u64::BITS as usize);
        self.written[map] |= 1 << bit;
        self.words[word] = value;
    }
}

pub(super) struct Memory<'a> {
    image: &'a [(u64, u64)],
    advice: &'a [u8],
    layout: &'a MemoryLayout,
    dirty: HashMap<u64, Box<Page>>,
}

impl<'a> Memory<'a> {
    pub fn new(image: &'a [(u64, u64)], advice: &'a [u8], layout: &'a MemoryLayout) -> Self {
        Self {
            image,
            advice,
            layout,
            dirty: HashMap::new(),
        }
    }

    fn page(address: u64) -> (u64, usize) {
        let word = address / WORD_BYTES;
        (
            word / PAGE_WORDS as u64,
            (word % PAGE_WORDS as u64) as usize,
        )
    }

    fn write(&mut self, address: u64, word: u64) {
        let (page, offset) = Self::page(address);
        self.dirty
            .entry(page)
            .or_insert_with(|| Box::new(Page::new()))
            .write(offset, word);
    }

    fn word(&self, address: u64) -> Result<u64, CallerError> {
        let (page, offset) = Self::page(address);
        if let Some(word) = self.dirty.get(&page).and_then(|page| page.get(offset)) {
            return Ok(word);
        }
        if (self.layout.untrusted_advice_start..self.layout.untrusted_advice_end).contains(&address)
        {
            let index = (address - self.layout.untrusted_advice_start) as usize;
            let mut word = [0; WORD_BYTES as usize];
            for (byte, value) in word.iter_mut().zip(self.advice.iter().skip(index)) {
                *byte = *value;
            }
            return Ok(u64::from_le_bytes(word));
        }
        let index = self
            .layout
            .remapped_word_address(address)
            .map_err(|_| CallerError::Memory(address))?;
        Ok(self
            .image
            .binary_search_by_key(&index, |&(word, _)| word)
            .ok()
            .and_then(|index| self.image.get(index))
            .map_or(0, |&(_, word)| word))
    }

    pub fn read(&self, address: u64, length: u64) -> Result<Vec<u8>, CallerError> {
        if length == 0 {
            return Ok(Vec::new());
        }
        let end = address
            .checked_add(length)
            .filter(|&end| end <= self.layout.heap_end)
            .ok_or(CallerError::Memory(address))?;
        if address < self.layout.get_lowest_address() {
            return Err(CallerError::Memory(address));
        }
        let length = usize::try_from(length).map_err(|_| CallerError::Memory(address))?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| CallerError::Memory(address))?;
        let first = address - address % WORD_BYTES;
        let mut cursor = first;
        while cursor < end {
            let word = self.word(cursor)?.to_le_bytes();
            let next = cursor
                .checked_add(WORD_BYTES)
                .ok_or(CallerError::Memory(cursor))?;
            let start = address.saturating_sub(cursor) as usize;
            let stop = (end.min(next) - cursor) as usize;
            bytes.extend(word.get(start..stop).ok_or(CallerError::Memory(cursor))?);
            cursor = next;
        }
        Ok(bytes)
    }

    pub fn observe(
        &mut self,
        row: &SourceTraceRow,
        second: Option<&SecondWord>,
        call: Option<&PortCycle>,
    ) -> Result<(), CallerError> {
        if let RamAccess::Write(write) = row.ram_access() {
            self.write(write.address, write.post_value);
            if let Some(second) = second {
                let address = write
                    .address
                    .checked_add(WORD_BYTES)
                    .ok_or(CallerError::Memory(write.address))?;
                self.write(address, second.post_value);
            }
        }
        if let Some(call) = call {
            for words in &call.ports {
                if let Some(deltas) = &words.xor_deltas {
                    if words.pre_words.len() != deltas.len() {
                        return Err(CallerError::Memory(words.first_address));
                    }
                    for (index, (before, delta)) in words.pre_words.iter().zip(deltas).enumerate() {
                        let address = (index as u64)
                            .checked_mul(WORD_BYTES)
                            .and_then(|offset| words.first_address.checked_add(offset))
                            .ok_or(CallerError::Memory(words.first_address))?;
                        self.write(address, before ^ delta);
                    }
                }
            }
        }
        Ok(())
    }
}
