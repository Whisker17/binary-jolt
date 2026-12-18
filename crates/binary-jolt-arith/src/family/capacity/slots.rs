//! P1 outer equations and logical bits share the same class-local rank spans.

use super::{ranges, RecordEntries, RecordType};
use crate::integer::bigint::BigintClass;
use std::cmp::Reverse;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotSpan {
    pub class: RecordType,
    pub first_rank: u32,
    log_height: u32,
    pub slot_base: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitPiece {
    pub span: SlotSpan,
    pub first_bit: u32,
    log_width: u32,
    pub offset: u64,
}

impl SlotSpan {
    pub fn log_height(self) -> u32 {
        self.log_height
    }
}

impl BitPiece {
    pub fn log_width(self) -> u32 {
        self.log_width
    }

    pub fn area(self) -> u64 {
        1 << (self.log_width + self.span.log_height)
    }

    pub fn bit_factor(self) -> (RecordType, u32, u32) {
        (self.span.class, self.first_bit, 1 << self.log_width)
    }
}

fn class_bits(class: RecordType) -> Option<u32> {
    match class {
        RecordType::M(op) => Some(op.class().logical_bits()),
        RecordType::Bigint(flavour) => Some(BigintClass::new(flavour).logical_bits()),
        RecordType::GfMultiply(_)
        | RecordType::Keccak(_)
        | RecordType::CarrylessMultiply(_)
        | RecordType::StraddleLoad(_)
        | RecordType::StraddleStore(_) => None,
    }
}

/// Bitmask of widenable integer classes (`1 << class.id()`) that fit in the spare P1
/// domain bits `Q(sum b_j B_j) - sum b_j B_j` while maximizing bit pieces saved,
/// breaking ties by fewest spare bits spent and then least mask in catalogue order.
fn optimal_widen_mask(entries: &RecordEntries) -> u32 {
    let mut logical = 0u64;
    for entry in entries {
        if let Some(bits) = class_bits(entry.ty()) {
            logical += u64::from(bits) * u64::from(entry.capacity());
        }
    }
    if logical == 0 {
        return 0;
    }
    let spare = logical.next_power_of_two() - logical;
    if spare == 0 {
        return 0;
    }
    let mut candidates = Vec::new();
    let mut max_saved = 0usize;
    for entry in entries {
        let Some(bits) = class_bits(entry.ty()) else {
            continue;
        };
        if bits.is_power_of_two() {
            continue;
        }
        let cap = entry.capacity();
        let cost = u64::from(bits.next_power_of_two() - bits) * u64::from(cap);
        if cost > spare {
            continue;
        }
        let saved = (bits.count_ones() as usize - 1) * cap.count_ones() as usize;
        max_saved += saved;
        candidates.push((1u32 << entry.ty().id(), cost, saved));
    }
    if candidates.is_empty() {
        return 0;
    }
    // dp[s] stores the minimum (cost, widen_mask) achieving exactly s pieces saved within spare.
    let mut dp: Vec<Option<(u64, u32)>> = vec![None; max_saved + 1];
    if let Some(zero) = dp.first_mut() {
        *zero = Some((0, 0));
    }
    let mut reach = 0usize;
    for &(bit, cost, saved) in &candidates {
        let next_reach = reach + saved;
        for s in (saved..=next_reach).rev() {
            let Some((prev_cost, prev_mask)) = dp.get(s - saved).copied().flatten() else {
                continue;
            };
            let total_cost = prev_cost + cost;
            if total_cost <= spare {
                let candidate = (total_cost, prev_mask | bit);
                if let Some(slot) = dp.get_mut(s) {
                    if slot.is_none_or(|best| candidate < best) {
                        *slot = Some(candidate);
                    }
                }
            }
        }
        reach = next_reach;
    }
    dp.into_iter()
        .rev()
        .find_map(|entry| entry.map(|(_, mask)| mask))
        .unwrap_or(0)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SlotSpans {
    slots: Vec<SlotSpan>,
    pieces: Vec<BitPiece>,
    equations: u64,
    bits: u64,
    widen_mask: u32,
}

impl SlotSpans {
    /// Only present integer classes contribute. At most 23 u32 capacities
    /// times the catalogue's largest width (1281) fit comfortably in u64.
    pub fn new(entries: &RecordEntries) -> Self {
        let widen_mask = optimal_widen_mask(entries);
        Self::with_widen_mask(entries, widen_mask)
    }

    /// Places `entries` with each non-power-of-two class in `widen_mask` (`1 << class.id()`)
    /// widened to `Q(b)` columns and all others split along set bits of `b`.
    pub fn with_widen_mask(entries: &RecordEntries, widen_mask: u32) -> Self {
        let mut ranks = Vec::new();
        let mut applied_mask = 0u32;
        for entry in entries {
            let class = entry.ty();
            let Some(bits) = class_bits(class) else {
                continue;
            };
            let bit = 1u32 << class.id();
            let widened = !bits.is_power_of_two() && widen_mask & bit != 0;
            if widened {
                applied_mask |= bit;
            }
            for (first, log) in ranges(u64::from(entry.capacity())) {
                ranks.push((class, first as u32, log, bits, widened));
            }
        }
        ranks.sort_unstable_by_key(|&(class, first, log, _, _)| (Reverse(log), class.id(), first));
        let mut layout = Self {
            widen_mask: applied_mask,
            ..Self::default()
        };
        for (class, first_rank, log_height, bits, widened) in ranks {
            let span = SlotSpan {
                class,
                first_rank,
                log_height,
                slot_base: layout.equations,
            };
            layout.slots.push(span);
            layout.equations += 1 << log_height;
            if widened || bits.is_power_of_two() {
                layout.pieces.push(BitPiece {
                    span,
                    first_bit: 0,
                    log_width: bits.next_power_of_two().trailing_zeros(),
                    offset: 0,
                });
            } else {
                for (first_bit, log_width) in ranges(u64::from(bits)) {
                    layout.pieces.push(BitPiece {
                        span,
                        first_bit: first_bit as u32,
                        log_width,
                        offset: 0,
                    });
                }
            }
        }
        layout.pieces.sort_unstable_by_key(|p| {
            (
                Reverse(p.area()),
                p.span.class.id(),
                p.span.first_rank,
                p.first_bit,
            )
        });
        for piece in &mut layout.pieces {
            piece.offset = layout.bits;
            layout.bits += piece.area();
        }
        layout
    }

    pub fn widen_mask(&self) -> u32 {
        self.widen_mask
    }

    pub fn slots(&self) -> &[SlotSpan] {
        &self.slots
    }
    pub fn pieces(&self) -> &[BitPiece] {
        &self.pieces
    }

    /// No selector or equation applies at or beyond this exclusive bound.
    pub fn assigned_slots(&self) -> u64 {
        self.equations
    }

    pub fn log_slots(&self) -> Option<u32> {
        self.equations.checked_sub(1).map(u64::bit_width)
    }

    pub fn assigned_bits(&self) -> u64 {
        self.bits
    }

    pub fn log_bits(&self) -> Option<u32> {
        self.bits.checked_sub(1).map(u64::bit_width)
    }
}
