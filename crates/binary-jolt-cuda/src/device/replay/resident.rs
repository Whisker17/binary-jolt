//! Binary contributions to the shared commitment. The replay owns ranks and products.

use super::placement::PlacementPlan;
use super::ReplayError;
use binary_jolt_arith::family::binary::{GfOperand, GfRecord};
use binary_jolt_arith::{Bytecode, FamilyKind, Mode, ROW_WORDS};
use binary_jolt_verifier::stages::link::binary::shapes;
use binary_jolt_verifier::statement::FamilyDescriptor;
use std::borrow::Cow;

const KINDS: [FamilyKind; 2] = [FamilyKind::GfMultiply, FamilyKind::CarrylessMultiply];

pub struct Replay<'a, T: ?Sized = [u64], I: ?Sized = [u32]> {
    pub directory: &'a T,
    pub compact: &'a T,
    pub inc_hi: &'a T,
    pub lows: [&'a T; 3],
    pub inc: &'a T,
    pub digits: &'a I,
    pub modes: &'a T,
}

impl<T: ?Sized, I: ?Sized> Copy for Replay<'_, T, I> {}

impl<T: ?Sized, I: ?Sized> Clone for Replay<'_, T, I> {
    fn clone(&self) -> Self {
        *self
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(super) struct Family {
    offset: u64,
    stride: u64,
    live: u64,
    capacity: u64,
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct Scatter {
    directory: u64,
    compact: u64,
    inc_hi: u64,
    lows: [u64; 3],
    inc: u64,
    digits: u64,
    modes: u64,
    cycles: u64,
    pub(super) recipe: u64,
    pub(super) bits: u64,
    pub(super) status: u64,
    pub(super) receipt: u64,
    pub(super) generation: u64,
    output_words: u64,
    pub(super) class_offsets: u64,
    families: [Family; 2],
    mode_rows: u32,
    pitch: u32,
}

const _: () = assert!(size_of::<Scatter>() == 208);

#[derive(Clone)]
pub struct Plan {
    pub(super) cycles: usize,
    mode_rows: u32,
    output_words: usize,
    families: [Family; 2],
    pub(super) recipe: Vec<u64>,
    pitch: u32,
}

impl Plan {
    pub fn new(
        descriptor: &FamilyDescriptor,
        live: [usize; 2],
        floors: [u8; 2],
    ) -> Result<Self, ReplayError> {
        let invalid = ReplayError::LaunchGeometry;
        let cycles = 1usize
            .checked_shl(descriptor.log_T() as u32)
            .filter(|&cycles| cycles <= 1 << 26)
            .ok_or(ReplayError::LaunchGeometry)?;
        let rows = 1usize
            .checked_shl(descriptor.placement().log_rows() as u32)
            .ok_or(ReplayError::LaunchGeometry)?;
        if floors[1] != 0
            || live[0].checked_add(live[1]).is_none_or(|n| n > cycles)
            || cycles.checked_shl(descriptor.placement().log_committed_sheets() as u32)
                != Some(rows)
        {
            return Err(invalid);
        }

        let mut plan = Self {
            cycles,
            mode_rows: 1u32
                .checked_shl(descriptor.layout().log_K_bytecode() as u32)
                .ok_or(ReplayError::LaunchGeometry)?,
            output_words: rows
                .checked_mul(ROW_WORDS)
                .ok_or(ReplayError::LaunchGeometry)?,
            families: [Family::default(); 2],
            recipe: Vec::new(),
            pitch: 0,
        };
        let records = descriptor
            .records()
            .map_err(|_| ReplayError::LaunchGeometry)?;
        let shapes = shapes(descriptor).map_err(|_| ReplayError::LaunchGeometry)?;
        let mut entries = shapes.into_iter().zip(descriptor.binary());
        for (slot, kind) in KINDS.into_iter().enumerate() {
            let count = live[slot];
            if count == 0 {
                continue;
            }
            let (shape, family) = entries.next().ok_or(ReplayError::LaunchGeometry)?;
            let declared_capacity = if let Cow::Borrowed(declared) = &records {
                let capacity = declared.family_capacity(kind);
                let live_count = declared
                    .class_tiles(kind)
                    .map_err(|_| ReplayError::LaunchGeometry)?
                    .live();
                let expected_n = capacity
                    .checked_sub(1)
                    .ok_or(ReplayError::LaunchGeometry)?
                    .bit_width();
                if floors[slot] != 0 || live_count != count as u64 || family.n != expected_n {
                    return Err(invalid);
                }
                Some(capacity)
            } else {
                let size = (1 + count.next_power_of_two().ilog2() as u8).max(floors[slot]);
                if family.n != u32::from(size - 1) {
                    return Err(invalid);
                }
                None
            };
            if family.kind != kind.code()
                || shape.pointer().bits() != descriptor.log_T()
                || !descriptor
                    .layout()
                    .configuration()
                    .families()
                    .any(|id| id == family.kind)
            {
                return Err(invalid);
            }
            let placement = PlacementPlan::new(shape, family, rows)?;
            if count as u64 > placement.capacity
                || declared_capacity.is_some_and(|capacity| placement.capacity != capacity)
            {
                return Err(invalid);
            }
            plan.families[slot] = Family {
                offset: plan.recipe.len() as u64,
                stride: placement.stride as u64,
                live: count as u64,
                capacity: placement.capacity,
            };
            // Odd word pitch avoids aliasing shared banks across a warp.
            plan.pitch = plan.pitch.max(placement.stride as u32 | 1);
            plan.recipe.extend(placement.recipe);
        }
        if entries.next().is_some() || plan.pitch > 23 || plan.recipe.len() > (1 << 17) {
            return Err(invalid);
        }
        Ok(plan)
    }

    pub fn output_words(&self) -> usize {
        self.output_words
    }

    /// Scratch `u64` words for per-tile and total per-class rank prefixes.
    pub fn class_offset_words(&self) -> usize {
        3 * (self.cycles.div_ceil(32) + 1)
    }

    pub fn bind<T: ?Sized, I: ?Sized>(
        &self,
        replay: Replay<'_, T, I>,
        len: impl Fn(&T) -> usize,
        address: impl Fn(&T) -> Result<u64, ReplayError>,
        indices: impl FnOnce(&I) -> Result<(usize, u64), ReplayError>,
        output_words: usize,
    ) -> Result<Scatter, ReplayError> {
        let (index_count, digits) = indices(replay.digits)?;
        let live = self.families[0].live as usize;
        let directory_words = self.cycles.div_ceil(32) * 2;
        if output_words != self.output_words()
            || len(replay.modes) != self.mode_rows as usize
            || index_count != self.cycles
            || (len(replay.directory) != directory_words
                && !(self.recipe.is_empty() && len(replay.directory) == 0))
            || len(replay.compact) != 5 * live
            || len(replay.inc_hi) != live
            || replay.lows.iter().any(|low| len(low) != self.cycles)
            || len(replay.inc) != self.cycles
        {
            return Err(ReplayError::LaunchGeometry);
        }
        let [r, s, d] = replay.lows;
        Ok(Scatter {
            directory: address(replay.directory)?,
            compact: address(replay.compact)?,
            inc_hi: address(replay.inc_hi)?,
            lows: [address(r)?, address(s)?, address(d)?],
            inc: address(replay.inc)?,
            digits,
            modes: address(replay.modes)?,
            mode_rows: self.mode_rows,
            cycles: self.cycles as u64,
            output_words: output_words as u64,
            families: self.families,
            pitch: self.pitch,
            ..Scatter::default()
        })
    }
}

#[cfg(all(test, feature = "test-utils"))]
impl Plan {
    pub(super) fn place_host(
        &self,
        replay: Replay<'_>,
        bits: &mut [u64],
    ) -> Result<(), ReplayError> {
        unsafe extern "C" {
            fn binary_jolt_host_compact_scatter(args: *const Scatter);
        }
        let mut args = self.bind(
            replay,
            <[u64]>::len,
            |v| Ok(v.as_ptr() as u64),
            |v| Ok((v.len(), v.as_ptr() as u64)),
            bits.len(),
        )?;
        if self.recipe.is_empty() {
            return Ok(());
        }
        let mut status = 0u32;
        let mut receipt = [0u64; 2];
        args.recipe = self.recipe.as_ptr() as u64;
        args.bits = bits.as_mut_ptr() as u64;
        args.status = (&raw mut status) as u64;
        args.receipt = receipt.as_mut_ptr() as u64;
        args.generation = 1;
        // SAFETY: bind checked all extents. The host implementation does not retain pointers.
        unsafe { binary_jolt_host_compact_scatter(&raw const args) };
        if status != 0 || receipt != [args.generation, 0] {
            return Err(ReplayError::LaunchGeometry);
        }
        Ok(())
    }
}

/// Each bytecode row selects a kind, a flavour and the GF operand permutation.
pub fn binary_modes(bytecode: &Bytecode) -> Result<Vec<u64>, ReplayError> {
    let operand = |operand| match operand {
        GfOperand::Rs1 => 0u64,
        GfOperand::Rs2 => 1,
        GfOperand::RdPre => 2,
    };
    bytecode
        .rows()
        .iter()
        .map(|row| {
            let (kind, flavour, operands) = match row.mode {
                Some(Mode::Gf(flavour)) => {
                    let [left, right] = GfRecord::operands(flavour)
                        .map_err(|_| ReplayError::LaunchGeometry)?
                        .map(operand);
                    let extra = 3 - left - right;
                    (
                        FamilyKind::GfMultiply,
                        flavour,
                        (left << 10) | (right << 12) | (extra << 14),
                    )
                }
                Some(Mode::Cl(flavour)) if flavour < 3 => {
                    (FamilyKind::CarrylessMultiply, flavour, 0)
                }
                Some(Mode::Cl(_)) => return Err(ReplayError::LaunchGeometry),
                _ => return Ok(0),
            };
            Ok(u64::from(kind.code()) | (u64::from(flavour) << 8) | operands)
        })
        .collect()
}
