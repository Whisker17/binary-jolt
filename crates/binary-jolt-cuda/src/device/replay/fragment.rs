//! Binary ranks for the common replay decoder.

pub(super) const MAX_POINTS: usize = 65_539;
pub(super) const LANE_ROWS: u64 = 1024;
pub(super) const POINT_WORDS: usize = 40;
const BLOCK: usize = 256;
pub(super) const VIEW_WORDS: usize = 8;

#[cfg(feature = "test-utils")]
mod panel;

#[cfg(feature = "test-utils")]
use super::resident::binary_modes;
use super::{
    resident::{Plan, Replay},
    Geometry, ReplayError,
};
#[cfg(feature = "test-utils")]
use binary_jolt_arith::Bytecode;
#[cfg(feature = "test-utils")]
use binary_jolt_isa::decode_instruction;
#[cfg(feature = "test-utils")]
use binary_jolt_verifier::statement::FamilyDescriptor;
use std::ops::RangeInclusive;

#[repr(C)]
pub struct Ranks {
    points: u64,
    bases: u64,
    sums: u64,
    heads: u64,
    directory: u64,
    compact: u64,
    delta: u64,
    failure: u64,
    origin: u64,
    rows: u64,
    cycles: u64,
    lanes: u64,
    live: u64,
    pub(super) limit: u64,
}

#[repr(C)]
pub struct Execution {
    pub(super) ranks: Ranks,
    decoded: u64,
    text_rows: u64,
    tape: u64,
    words: [u64; 8],
    indices: u64,
    ram: u64,
    original: u64,
    summaries: u64,
    dense: u64,
    text: u64,
    tape_start: u64,
    tape_words: u64,
    geometry: Geometry,
}

const _: () = assert!(size_of::<Ranks>() == 112 && size_of::<Execution>() == 720);

#[derive(Clone, Copy)]
pub struct Shape {
    pub origin: u64,
    pub rows: usize,
    pub cycles: usize,
    pub lanes: usize,
    pub live: [usize; 2],
}

impl Shape {
    pub fn validate(self) -> Result<(), ReplayError> {
        if !(1..MAX_POINTS).contains(&self.lanes)
            || !self.cycles.is_power_of_two()
            || self.cycles > 1 << 26
            || !(self.lanes..=self.cycles).contains(&self.rows)
            || self.origin.checked_add(self.rows as u64).is_none()
            || self.live[0]
                .checked_add(self.live[1])
                .is_none_or(|n| n > self.rows)
        {
            return Err(ReplayError::LaunchGeometry);
        }
        Ok(())
    }

    // Empty cuts have no prefix barrier. Establish disjoint writers before dispatch.
    pub fn check_partition(self, points: &[u64]) -> Result<(), ReplayError> {
        self.validate()?;
        let (boundaries, extra) = points.as_chunks::<POINT_WORDS>();
        if !extra.is_empty()
            || boundaries.len() != self.lanes + 1
            || boundaries[0][33] != self.origin
            || boundaries[self.lanes][33] != self.origin + self.rows as u64
            || boundaries.windows(2).any(|pair| pair[0][33] >= pair[1][33])
        {
            return Err(ReplayError::LaunchGeometry);
        }
        Ok(())
    }

    pub fn occupied(self) -> bool {
        self.live != [0, 0]
    }

    pub fn phases(self) -> RangeInclusive<usize> {
        if self.occupied() {
            0..=4
        } else {
            3..=3
        }
    }

    pub fn blocks(self) -> usize {
        self.lanes.div_ceil(BLOCK)
    }
}

pub struct Source {
    #[cfg(all(test, feature = "test-utils"))]
    pub bytecode: Bytecode,
    pub shape: Shape,
    pub geometry: Geometry,
    pub points: Vec<u64>,
    pub decoded: Vec<u64>,
    pub text_rows: Vec<u64>,
    pub dense: bool,
    pub floors: [u8; 2],
    pub modes: Vec<u64>,
    pub tape_start: u64,
    pub tape: Vec<u64>,
    pub plan: Plan,
}

#[cfg(feature = "test-utils")]
pub struct Input<'a> {
    pub shape: Shape,
    pub points: Vec<u64>,
    pub raw: &'a [u32],
    pub dense: bool,
    pub entry: u64,
    pub tape_start: u64,
    pub tape: Vec<u64>,
    pub floors: [u8; 2],
}

#[cfg(feature = "test-utils")]
impl Source {
    fn instruction_views(
        raw: &[u32],
        bytecode: &Bytecode,
        modes: &[u64],
        geometry: &Geometry,
    ) -> Result<(Vec<u64>, Vec<u64>), ReplayError> {
        unsafe extern "C" {
            fn binary_jolt_fragment_decode(
                view: *const u64,
                output: *mut u64,
                count: usize,
                geometry: *const Geometry,
            ) -> bool;
        }
        let words = raw
            .len()
            .checked_mul(VIEW_WORDS)
            .ok_or(ReplayError::LaunchGeometry)?;
        let mut rows = Vec::with_capacity(words);
        for ((&word, row), &mode) in raw.iter().zip(bytecode.rows()).zip(modes) {
            let valid = row.variant.is_some() && bytecode.grid().is_text_pc(row.pc);
            rows.extend([
                row.pc,
                row.fall_through_pc,
                row.pc_plus_imm,
                row.imm,
                u64::from(row.rs1) | (u64::from(row.rs2) << 8) | (u64::from(row.rd) << 16),
                mode,
                u64::from(word),
                u64::from(valid),
            ]);
        }
        if rows.len() != words {
            return Err(ReplayError::LaunchGeometry);
        }
        let mut decoded = vec![0; words];
        // SAFETY: both slices contain eight words per instruction. The call is synchronous.
        let valid = unsafe {
            binary_jolt_fragment_decode(rows.as_ptr(), decoded.as_mut_ptr(), raw.len(), geometry)
        };
        if !valid {
            return Err(ReplayError::LaunchGeometry);
        }
        Ok((decoded, rows))
    }

    // Isolated cuts use the same canonical lowering as cold program admission.
    pub fn checked(input: Input<'_>, families: &FamilyDescriptor) -> Result<Self, ReplayError> {
        let Input {
            shape,
            points,
            raw,
            dense,
            entry,
            tape_start,
            tape,
            floors,
        } = input;
        shape.check_partition(&points)?;
        if 1usize.checked_shl(families.log_T() as u32) != Some(shape.cycles)
            || raw.is_empty()
            || entry.checked_add(4 * raw.len() as u64).is_none()
            || (dense && tape.len() != shape.rows)
            || points[34] != tape_start
            || tape_start.checked_add(tape.len() as u64)
                != Some(points[shape.lanes * POINT_WORDS + 34])
        {
            return Err(ReplayError::LaunchGeometry);
        }
        let layout = families.layout();
        let profile = layout.configuration().source_profile();
        let instructions = raw
            .iter()
            .enumerate()
            .map(|(i, &word)| {
                decode_instruction(word, entry + 4 * i as u64, false, &profile)
                    .map_err(|_| ReplayError::LaunchGeometry)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let bytecode =
            Bytecode::preprocess(&instructions, layout).map_err(|_| ReplayError::LaunchGeometry)?;
        let modes = binary_modes(&bytecode)?;
        if bytecode.pc_base() != entry
            || bytecode.extent() != raw.len() as u64
            || modes.len() < raw.len()
            || !modes.len().is_power_of_two()
        {
            return Err(ReplayError::LaunchGeometry);
        }
        let geometry = Geometry::from_layout(layout, entry, shape.cycles as u64)
            .map_err(|_| ReplayError::LaunchGeometry)?;
        let (decoded, text_rows) = Self::instruction_views(raw, &bytecode, &modes, &geometry)?;
        let plan = Plan::new(families, shape.live, floors)?;
        Ok(Self {
            #[cfg(test)]
            bytecode,
            shape,
            geometry,
            points,
            decoded,
            text_rows,
            dense,
            floors,
            modes,
            tape_start,
            tape,
            plan,
        })
    }
}

#[cfg(all(test, feature = "test-utils"))]
pub(super) fn check_status(flags: u32) -> Result<(), ReplayError> {
    if flags == 0 {
        Ok(())
    } else {
        Err(ReplayError::KernelFlags { flags })
    }
}

pub struct Banks<B, I> {
    pub bases: B,
    pub sums: B,
    pub heads: B,
    pub directory: B,
    pub compact: B,
    pub delta: B,
    pub words: [B; 8],
    pub indices: I,
    pub ram: B,
    pub original: B,
    pub summaries: B,
}

impl<B, I> Banks<B, I> {
    pub fn reserve(
        shape: Shape,
        mut allocate: impl FnMut(usize) -> Result<B, ReplayError>,
        indices: impl FnOnce(usize) -> Result<I, ReplayError>,
    ) -> Result<Self, ReplayError> {
        shape.validate()?;
        let t = shape.cycles;
        let occupied = usize::from(shape.occupied());
        Ok(Self {
            bases: allocate(occupied * shape.lanes)?,
            sums: allocate(occupied * shape.blocks())?,
            heads: allocate(occupied * shape.lanes)?,
            directory: allocate(occupied * 2 * t.div_ceil(32))?,
            compact: allocate(5 * shape.live[0])?,
            delta: allocate(shape.live[0])?,
            words: [
                allocate(t)?,
                allocate(t)?,
                allocate(t)?,
                allocate(t)?,
                allocate(t)?,
                allocate(t)?,
                allocate(t)?,
                allocate(t)?,
            ],
            indices: indices(t)?,
            ram: allocate(t)?,
            original: allocate(4 * t)?,
            summaries: allocate(4 * (shape.lanes + 1))?,
        })
    }

    pub fn replay<'a, T: ?Sized, J: ?Sized>(
        &'a self,
        modes: &'a T,
        digits: &'a J,
        view: impl Fn(&'a B) -> &'a T,
    ) -> Replay<'a, T, J> {
        Replay {
            directory: view(&self.directory),
            compact: view(&self.compact),
            inc_hi: view(&self.delta),
            lows: [
                view(&self.words[0]),
                view(&self.words[1]),
                view(&self.words[2]),
            ],
            inc: view(&self.words[5]),
            digits,
            modes,
        }
    }

    pub fn addresses(
        &mut self,
        mut f: impl FnMut(&mut B) -> Result<u64, ReplayError>,
        index: impl FnOnce(&mut I) -> Result<u64, ReplayError>,
    ) -> Result<Banks<u64, u64>, ReplayError> {
        let [r, s, d, zero, pc, inc, prev, ft2] = &mut self.words;
        Ok(Banks {
            bases: f(&mut self.bases)?,
            sums: f(&mut self.sums)?,
            heads: f(&mut self.heads)?,
            directory: f(&mut self.directory)?,
            compact: f(&mut self.compact)?,
            delta: f(&mut self.delta)?,
            words: [
                f(r)?,
                f(s)?,
                f(d)?,
                f(zero)?,
                f(pc)?,
                f(inc)?,
                f(prev)?,
                f(ft2)?,
            ],
            indices: index(&mut self.indices)?,
            ram: f(&mut self.ram)?,
            original: f(&mut self.original)?,
            summaries: f(&mut self.summaries)?,
        })
    }
}

pub struct Addresses {
    pub points: u64,
    pub decoded: u64,
    pub text_rows: u64,
    pub tape: u64,
    pub failure: u64,
}

impl Banks<u64, u64> {
    pub fn bind(self, source: &Source, input: Addresses) -> Execution {
        let shape = source.shape;
        Execution {
            ranks: Ranks {
                points: input.points,
                bases: self.bases,
                sums: self.sums,
                heads: self.heads,
                directory: self.directory,
                compact: self.compact,
                delta: self.delta,
                failure: input.failure,
                origin: shape.origin,
                rows: shape.rows as u64,
                cycles: shape.cycles as u64,
                lanes: shape.lanes as u64,
                live: shape.live[0] as u64 | ((shape.live[1] as u64) << 32),
                limit: LANE_ROWS,
            },
            decoded: input.decoded,
            text_rows: input.text_rows,
            tape: input.tape,
            words: self.words,
            indices: self.indices,
            ram: self.ram,
            original: self.original,
            summaries: self.summaries,
            dense: u64::from(source.dense),
            text: (source.text_rows.len() / VIEW_WORDS) as u64,
            tape_start: source.tape_start,
            tape_words: source.tape.len() as u64,
            geometry: source.geometry,
        }
    }
}
