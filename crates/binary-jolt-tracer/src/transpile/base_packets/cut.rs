use binary_jolt_isa::Stride;
use std::sync::Arc;

use binary_jolt_arith::{layout::WORD_BYTES, Bytecode, CycleFacts};
use jolt_riscv::RamAccess;

use super::{
    NativeBasePacket, NativeBasePlan, NativeBaseProgram, NativeBaseSecondWord, TranspileError,
};

pub(in crate::transpile) const WRITE: u64 = 1 << 61;
pub(super) const INDEX_MASK: u64 = WRITE - 1;

/// A seam's absolute row ordinals and the lengths of the packet prefix's
/// transport streams. Cursor counts exclude any successor fact observed by
/// the cutter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeBaseCutCursor {
    pub source_row: usize,
    pub adapted_row: usize,
    pub old_words: usize,
    pub second_words: usize,
}

#[derive(Debug)]
pub(super) struct CutData {
    producer: Arc<()>,
    pub(super) indices: Vec<u32>,
    pub(super) ram: Vec<u64>,
    pub(super) straddles: Vec<CutStraddle>,
}

// Preloaded native artifacts still write the reserved slots.
#[repr(C)]
#[derive(Debug)]
pub(super) struct CutStraddle {
    pub(super) address: u64,
    _reserved_first_post: u64,
    pub(super) second_post: u64,
    _reserved_source: u64,
}

const _: () = assert!(size_of::<CutStraddle>() == 32);

pub(super) fn invalid() -> TranspileError {
    TranspileError::TraceLog("invalid native base cut data")
}

impl CutData {
    pub(super) fn new(producer: Arc<()>) -> Self {
        Self {
            producer,
            indices: Vec::new(),
            ram: Vec::new(),
            straddles: Vec::new(),
        }
    }

    pub(super) fn prepare(&mut self, window: usize) -> Result<(), TranspileError> {
        super::execution::prepare_slab(&mut self.indices, window)?;
        super::execution::prepare_slab(&mut self.ram, window)?;
        super::execution::prepare_slab(&mut self.straddles, window)
    }

    pub(super) fn push_extension(
        &mut self,
        index: u32,
        lowest: u64,
        access: RamAccess,
    ) -> Result<(), TranspileError> {
        self.indices.push(index);
        if let Some(word) = extension_word(lowest, access)? {
            self.ram.push(word);
        }
        Ok(())
    }
}

fn extension_word(lowest: u64, access: RamAccess) -> Result<Option<u64>, TranspileError> {
    let (address, old, new, writes) = match access {
        RamAccess::Read(read) => (read.address, read.value, read.value, 0),
        RamAccess::Write(write) => (write.address, write.pre_value, write.post_value, WRITE),
        RamAccess::NoOp => return Ok(None),
    };
    let word = address
        .checked_sub(lowest)
        .filter(|address| address.is_multiple_of(WORD_BYTES))
        .ok_or_else(invalid)?
        / WORD_BYTES;
    Ok(Some(
        word | writes | (u64::from(old != 0) << 63) | (u64::from(new != 0) << 62),
    ))
}

impl NativeBaseProgram<'_> {
    pub(super) fn cut_data<'p>(
        &self,
        packet: &'p NativeBasePacket,
    ) -> Result<&'p CutData, TranspileError> {
        let data = packet.cut_data.as_ref().ok_or_else(invalid)?;
        if !Arc::ptr_eq(&self.identity, &data.producer) {
            return Err(TranspileError::Identity);
        }
        Ok(data)
    }

    /// Visits the adapted facts used by the continuation cutter, in execution
    /// order. Register and history fields are zero, and RAM values are boolean
    /// nonzero flags. These facts are for admission only. Use native compact
    /// ingress to build the witness.
    ///
    /// A cursor is present after a source row with an aligned successor, once
    /// any straddle or call has completed. Use the cutter's admitted row count
    /// to select it. Retain the suffix when the cutter inspected later facts.
    pub fn visit_cut_facts(
        &self,
        packet: &NativeBasePacket,
        mut visit: impl FnMut(CycleFacts, Option<NativeBaseCutCursor>) -> Result<(), TranspileError>,
    ) -> Result<(), TranspileError> {
        let data = self.cut_data(packet)?;
        let bytecode = self.plan.rows_bytecode();
        let mut cursor = NativeBaseCutCursor {
            source_row: packet.start.source_row,
            adapted_row: packet.start.adapted_row,
            old_words: 0,
            second_words: 0,
        };
        let mut ram = data.ram.iter().copied();
        let mut next = data.indices.iter().copied().peekable();
        while let Some(index) = next.next() {
            let row = bytecode.rows().get(index as usize).ok_or_else(invalid)?;
            let variant = row.variant.ok_or_else(invalid)?;
            let successor = match next.peek() {
                Some(&next) => bytecode.rows().get(next as usize).ok_or_else(invalid)?.pc,
                None => packet.end.pc,
            };
            let mut fact = CycleFacts {
                bytecode_index: index,
                next_pc: successor,
                ..CycleFacts::default()
            };
            if variant.access().is_some() {
                let encoded = ram.next().ok_or_else(invalid)?;
                fact.ram_word_index = encoded & INDEX_MASK;
                fact.ram_pre_value = encoded >> 63;
                fact.ram_post_value = (encoded >> 62) & 1;
                cursor.old_words += 1;
            }
            let second = packet
                .second_words
                .get(cursor.second_words)
                .filter(|word| word.source_row == cursor.source_row);
            cursor.source_row += 1;
            cursor.adapted_row += 1;
            if let Some(second) = second {
                let _ = data
                    .straddles
                    .get(cursor.second_words)
                    .ok_or_else(invalid)?;
                cursor.second_words += 1;
                fact = second.fuse(fact)?;
            }
            visit(fact, Stride::FULL.is_text_pc(successor).then_some(cursor))?;
        }
        if ram.next().is_some()
            || cursor.source_row != packet.end.source_row
            || cursor.adapted_row != packet.end.adapted_row
            || cursor.old_words != packet.old_words.len()
            || cursor.second_words != packet.second_words.len()
            || cursor.second_words != data.straddles.len()
        {
            return Err(invalid());
        }
        Ok(())
    }
}

impl<'a> NativeBasePlan<'a> {
    /// The bytecode whose rows packet indices name: a fixture's lane bytecode.
    pub(in crate::transpile) fn rows_bytecode(self) -> &'a Bytecode {
        match self {
            Self::Registered(bytecode) => bytecode,
            Self::Fixture(bytecode) => bytecode.bytecode(),
        }
    }
}

impl NativeBaseSecondWord {
    fn fuse(&self, mut fact: CycleFacts) -> Result<CycleFacts, TranspileError> {
        if self.added_rows != 0 {
            return Err(invalid());
        }
        // The port applies a store's change to both words. The native fact
        // keeps the low word's flag.
        fact.ram_post_value = fact.ram_pre_value;
        Ok(fact)
    }
}
