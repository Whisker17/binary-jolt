//! RAM access and image extents for cut placement.

use super::{BytecodeRow, CycleFacts};
use rayon::prelude::{IntoParallelRefIterator, ParallelIterator};

/// Whether each bytecode row stores to RAM.
pub(in crate::continuation) fn store_rows(bytecode: &[BytecodeRow]) -> Vec<bool> {
    if bytecode.len() >= 16_384 {
        bytecode
            .par_iter()
            .map(|row| row.variant.is_some_and(|variant| variant.is_store()))
            .collect()
    } else {
        bytecode
            .iter()
            .map(|row| row.variant.is_some_and(|variant| variant.is_store()))
            .collect()
    }
}

/// The change `fact` makes to the number of nonzero RAM words. Only a store
/// writes RAM: a load's post value may be left unset.
pub(in crate::continuation) fn nonzero_delta(fact: &CycleFacts, stores: &[bool]) -> i64 {
    if stores.get(fact.bytecode_index as usize) != Some(&true) {
        return 0;
    }
    i64::from(fact.ram_post_value != 0) - i64::from(fact.ram_pre_value != 0)
}

pub(in crate::continuation) fn exclusive_extent(last: Option<u64>) -> u64 {
    last.map_or(0, |word| word.saturating_add(1))
}

pub(in crate::continuation) fn access_extent(rows: &[CycleFacts]) -> u64 {
    let max = if rows.len() < (1 << 12) {
        rows.iter().map(|fact| fact.ram_word_index).max()
    } else {
        rows.par_iter().map(|fact| fact.ram_word_index).max()
    };
    exclusive_extent(max)
}

pub(in crate::continuation) fn candidates(mask: u64, minimum: u8) -> impl Iterator<Item = u8> {
    let mut remaining = mask & u64::MAX.checked_shl(minimum.into()).unwrap_or(0);
    std::iter::from_fn(move || {
        if remaining == 0 {
            return None;
        }
        let exponent = remaining.trailing_zeros() as u8;
        remaining &= remaining - 1;
        Some(exponent)
    })
}

#[derive(Clone)]
pub(super) enum JointRam {
    Pinned(Option<u8>),
    Dynamic(Box<DynamicRam>),
}

impl JointRam {
    pub(super) fn exponent(&self) -> Option<u8> {
        match self {
            Self::Pinned(exponent) => *exponent,
            Self::Dynamic(ram) => ram.select(ram.access),
        }
    }

    pub(super) fn after_access(&self, word: u64) -> Option<u8> {
        match self {
            Self::Pinned(exponent) => *exponent,
            Self::Dynamic(ram) => ram.select(ram.access.max(DynamicRam::word_bits(word))),
        }
    }

    pub(super) fn select_above(&self, exponent: u8) -> Option<u8> {
        match self {
            Self::Pinned(_) => None,
            Self::Dynamic(ram) => exponent.checked_add(1).and_then(|next| ram.select(next)),
        }
    }
}

#[derive(Clone)]
pub(super) struct DynamicRam {
    mask: u64,
    pub(super) floor: u8,
    /// The public floor and predecessor image, before any accesses in this cut.
    pub(super) initial: u8,
    pub(super) access: u8,
    /// Nonzero words above the genesis RAM floor, grouped by RAM exponent.
    /// Counts suffice because the input snapshot uses only their high-water
    /// mark and the facts carry both sides of a store.
    pub(super) nonzero: [i64; u64::BITS as usize + 1],
}

impl DynamicRam {
    pub(super) fn new(floor: u8, mask: u64) -> Self {
        Self {
            mask,
            floor,
            initial: floor,
            access: floor,
            nonzero: [0; u64::BITS as usize + 1],
        }
    }

    pub(super) fn select(&self, minimum: u8) -> Option<u8> {
        candidates(self.mask, minimum).next()
    }

    pub(super) fn word_bits(index: u64) -> u8 {
        index.bit_width() as u8
    }

    pub(super) fn add_window(
        &mut self,
        highest: u64,
        added: &[i64; u64::BITS as usize + 1],
    ) -> bool {
        let next = self.access.max(Self::word_bits(highest));
        if next != self.access && self.select(next) != self.select(self.access) {
            return false;
        }
        if !self.apply_delta(added) {
            return false;
        }
        self.access = next;
        true
    }

    pub(super) fn image_exponent(&self) -> u8 {
        self.nonzero
            .iter()
            .rposition(|&n| n > 0)
            .map_or(self.floor, |bits| self.floor.max(bits as u8))
    }

    pub(super) fn can_apply_delta(&self, added: &[i64; 65]) -> bool {
        self.nonzero
            .iter()
            .zip(added)
            .skip(usize::from(self.floor) + 1)
            .all(|(&count, &delta)| count.checked_add(delta).is_some_and(|n| n >= 0))
    }

    pub(super) fn apply_delta(&mut self, added: &[i64; 65]) -> bool {
        let mut next = self.nonzero;
        for (count, &delta) in next.iter_mut().zip(added).skip(usize::from(self.floor) + 1) {
            let Some(total) = count.checked_add(delta).filter(|&n| n >= 0) else {
                return false;
            };
            *count = total;
        }
        self.nonzero = next;
        true
    }

    pub(super) fn store(&mut self, fact: &CycleFacts, stores: &[bool], direction: i64) {
        self.count(fact.ram_word_index, direction * nonzero_delta(fact, stores));
    }

    pub(super) fn count(&mut self, word: u64, delta: i64) {
        let bits = Self::word_bits(word);
        if delta != 0 && bits > self.floor {
            self.nonzero[usize::from(bits)] += delta;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (b) a hole in the RAM mask must not force an early cut or mutate a bulk probe
    #[test]
    fn access_across_mask_hole() {
        let ram = JointRam::Dynamic(Box::new(DynamicRam::new(16, (1 << 16) | (1 << 18))));
        assert_eq!(ram.after_access(1 << 16), Some(18));
        assert_eq!(ram.after_access(1 << 18), None);
        assert_eq!(ram.after_access(u64::MAX), None);
        assert_eq!(ram.exponent(), Some(16));
        let mut bulk = DynamicRam::new(16, (1 << 16) | (1 << 18));
        bulk.access = 17;
        let mut invalid = [0; 65];
        invalid[18] = -1;
        assert!(!bulk.add_window(1 << 17, &invalid));
        assert_eq!(bulk.access, 17);
        assert!(bulk.add_window(1 << 17, &[0; 65]));
        assert_eq!(bulk.access, 18);
    }
}
