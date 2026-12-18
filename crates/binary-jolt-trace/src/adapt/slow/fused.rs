//! A fused Zicclsm straddle is one native cycle at its own PC. Its native fact
//! reads and leaves the aligned low word unchanged; a port event carries both
//! words and, for a store, both write deltas.

use binary_jolt_arith::straddle::{straddles as pair_straddles, Pair, StraddleCycle};
use binary_jolt_arith::{Bytecode, BytecodeRow, CycleFacts, Variant, WORD_BYTES};
use binary_jolt_isa::{PortWords, SecondWord, SourceTraceRow};

use super::{FactPass, History, SlowReduction};
use crate::AdapterError;

impl<K> FactPass<'_, '_, K> {
    /// The native fact of a source row under fused straddles: a straddle must
    /// carry a second word, and a straddling store leaves the low word alone.
    pub(super) fn fuse(
        &self,
        cycle: usize,
        row: &BytecodeRow,
        mut origin: CycleFacts,
        straddle: bool,
        history: &mut History,
        reduction: &mut SlowReduction,
    ) -> Result<CycleFacts, AdapterError> {
        if self.pass.bytecode.straddles(&origin) != straddle {
            return Err(AdapterError::SecondWord { cycle });
        }
        let max_index = &mut reduction.base.max_index;
        *max_index = (*max_index).max(origin.ram_word_index + u64::from(straddle));
        if straddle && row.variant.is_some_and(Variant::is_store) {
            origin.ram_post_value = origin.ram_pre_value;
        }
        history.push(row, &mut origin);
        Ok(origin)
    }
}

/// Appends the port events of a chunk's fused straddles, read from the facts
/// the adapter just converted. A chunk's facts start at its first cycle, since
/// fusion adds no rows.
pub(in crate::adapt) fn events(
    bytecode: &Bytecode,
    first_cycle: usize,
    facts: &[CycleFacts],
    rows: &[SourceTraceRow],
    words: &[SecondWord],
    out: &mut Vec<StraddleCycle>,
) -> Result<(), AdapterError> {
    out.try_reserve(words.len())
        .map_err(|_| AdapterError::Allocation {
            facts: out.len().saturating_add(words.len()),
        })?;
    for word in words {
        let cycle = usize::try_from(word.row).map_err(|_| AdapterError::SecondWordOrder)?;
        let error = || AdapterError::SecondWord { cycle };
        let local = cycle.checked_sub(first_cycle).ok_or_else(error)?;
        let fact = facts.get(local).ok_or_else(error)?;
        let source = rows.get(local).ok_or_else(error)?;
        let row = bytecode
            .rows()
            .get(fact.bytecode_index as usize)
            .ok_or_else(error)?;
        let kind = row
            .variant
            .and_then(|variant| variant.line_for(bytecode.configuration()).access)
            .and_then(|access| access.kind)
            .ok_or_else(error)?;
        let offset = (fact.rs2_value.wrapping_add(row.imm) % WORD_BYTES) as u8;
        if !pair_straddles(kind, offset) {
            return Err(error());
        }
        let low = [source.ram_pre_value(), source.ram_post_value()];
        out.push(StraddleCycle {
            cycle,
            pair: Pair { kind, offset },
            words: PortWords {
                first_address: source.ram_address(),
                pre_words: vec![low[0], word.pre_value],
                xor_deltas: kind
                    .is_store()
                    .then(|| vec![low[0] ^ low[1], word.pre_value ^ word.post_value]),
            },
        });
    }
    Ok(())
}
