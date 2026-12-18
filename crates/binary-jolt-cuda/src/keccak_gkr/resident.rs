//! The resident GKR prover takes a sliced witness, output claim and live session duplex by address.
//! The standalone fixtures own their seed staging separately from the graph.
pub mod diagnostics;
use diagnostics::Diagnostics;
#[cfg(feature = "cuda")]
pub mod graph;
mod lease;
pub use lease::AllocationSet;
use lease::GeometryKey;
mod schedule;
#[cfg(test)]
pub(in crate::keccak_gkr) mod tests;

use std::ops::{Range, RangeInclusive};
#[cfg(test)]
use std::{cell::Cell, time::Instant};

use binary_jolt_keccak::{nonce, rmfe_embedding, Proof, Shape};

use super::launch::Extent;
use super::{
    bytes_field, embed_tables, partition_counts, u32_of, Geometry, KeccakGkrBackend,
    KeccakGkrError, MAX_ARENA_BYTES, SKIP,
};
use crate::device::{PlanError, Shape as ArenaShape, TableId};
use schedule::Program;

const CONTROL: usize = 8 << 20;
const WIRE: u64 = 7 << 20;
pub(super) const CURSOR: u64 = 524_288;
pub(super) const STATE: u64 = 528_384;
const INVALID: KeccakGkrError = KeccakGkrError::Order("resident binding");

pub struct ResidentPlan {
    pub(super) geometry: Geometry,
    program: Program,
    pub(super) ticked: u32,
    regions: [usize; 5],
    pub(super) corners: [Option<usize>; 2],
    embed_offset: u64,
    ones: u32,
    #[cfg(test)]
    nonce_encode_ns: Cell<u128>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct Binding {
    pub(super) extent: Extent,
    pub(super) rows: [u64; 2],
    embed: u64,
    point: u64,
    weights: u64,
    constants: u64,
    powers: u64,
    nibbles: u64,
    eq: u64,
    out: u64,
    sums: u64,
    opening_eq: u64,
    opening: u64,
    pub(super) control: u64,
    pub(super) duplex: u64,
    instance: u64,
    lanes: u64,
    pub(super) common: u64,
    y_vars: u32,
    ones: u32,
    ticked: u32,
    fields: u32,
    draws: u32,
    nonces: u32,
    diagnostics: u32,
    fault: u32,
    pub(super) progress: u64,
    pub(super) invocation: u64,
}
const _: () = assert!(size_of::<Binding>() == 224);

impl KeccakGkrBackend {
    /// Lower the depth-12 wrapper once per admitted shape. Two absent corners
    /// reserve nothing. A declared empty corner still participates.
    ///
    /// # Errors
    /// Rejects invalid corners, tick masks, schedules and oversized layouts.
    pub fn resident_plan(
        shape: Shape,
        short: Option<usize>,
        sponge: Option<usize>,
        ticked: u32,
    ) -> Result<Option<ResidentPlan>, KeccakGkrError> {
        if short.is_none() && sponge.is_none() {
            return if ticked == 0 { Ok(None) } else { Err(INVALID) };
        }
        if shape.depth() != 12 {
            return Err(INVALID);
        }
        let mut program = Program::lower(shape, ticked)?;
        let geometry = Geometry::new(shape, partition_counts(shape, short, sponge)?)?;
        let (b, total) = geometry.layout(0)?;
        let [a, bank, small] = [b.rows[0] as usize, b.rows[1] as usize, b.embed as usize];
        let regions = [
            a,
            bank - a,
            small - bank,
            (total - small).next_multiple_of(256),
            CONTROL,
        ];
        let peak = regions.iter().sum();
        if peak >= MAX_ARENA_BYTES {
            return Err(KeccakGkrError::Budget(peak));
        }
        let (table, ones) = embed_tables(rmfe_embedding());
        let embed_offset = program.image.len() as u64;
        program
            .image
            .extend(table.into_iter().flat_map(u32::to_le_bytes));
        let samples = program.draws as usize + 12 * 3 + 12 * 2 + 10;
        let members = shape.layer_rounds() * ticked.count_ones() as usize;
        if program.image.len() > CURSOR as usize
            || 540_672 + 16 * samples > 573_440
            || 573_440 + 96 * members > 1 << 20
            || 16 * program.fields as usize + 2 * program.sites.len() > (1 << 20) - 65536
            || !Diagnostics::fits(shape.y_vars() - SKIP, program.draws as usize)
        {
            return Err(INVALID);
        }
        Ok(Some(ResidentPlan {
            geometry,
            program,
            ticked,
            regions,
            corners: [short, sponge],
            embed_offset,
            ones,
            #[cfg(test)]
            nonce_encode_ns: Cell::new(0),
        }))
    }
}

impl ResidentPlan {
    /// W, A, B, small tables, control. W may be reused for the early checks
    /// strictly after split completion. A retains S12 through its last read.
    pub fn region_bytes(&self) -> [usize; 5] {
        self.regions
    }

    /// Declare separate inclusive leases in the parent proof arena.
    ///
    /// # Errors
    /// Rejects an invalid lifetime or size.
    pub fn declare(
        &self,
        arena: &mut ArenaShape,
        live: [RangeInclusive<u32>; 5],
    ) -> Result<[TableId<u8>; 5], PlanError> {
        let [w, a, b, small, control] = live;
        let [nw, na, nb, ns, nc] = self.regions;
        arena.declaring(|arena| {
            Ok([
                arena.table(nw, w)?,
                arena.table(na, a)?,
                arena.table(nb, b)?,
                arena.table(ns, small)?,
                arena.table(nc, control)?,
            ])
        })
    }

    /// Upload once at the start of the control region before capture.
    pub fn constants(&self) -> &[u8] {
        &self.program.image
    }

    pub fn proof_bytes(&self) -> usize {
        self.program.fields as usize * 16 + 2 * self.program.sites.len()
    }

    /// Offsets from control for status, the three opening claims and the proof.
    pub fn outputs(&self) -> [Range<u64>; 3] {
        [
            CURSOR..CURSOR + 4,
            STATE..STATE + 134 * 16,
            WIRE..WIRE + self.proof_bytes() as u64,
        ]
    }

    /// Encode bounded native nonces only after the proof-wide completion fence.
    ///
    /// # Errors
    /// Rejects a partial wire, failed execution or out-of-range nonce.
    pub fn proof(&self, status: u32, bytes: &[u8]) -> Result<Proof, KeccakGkrError> {
        if status != 0 {
            return Err(KeccakGkrError::Driver {
                operation: "resident protocol",
                status: status as i32,
            });
        }
        if bytes.len() != self.proof_bytes() {
            return Err(INVALID);
        }
        let (messages, raw) = bytes.split_at(self.program.fields as usize * 16);
        #[cfg(test)]
        let start = Instant::now();
        let mut nonces = Vec::with_capacity(raw.len());
        for (&bits, &pair) in self.program.sites.iter().zip(raw.as_chunks::<2>().0) {
            nonce::write(&mut nonces, bits, u32::from(u16::from_le_bytes(pair))).ok_or(INVALID)?;
        }
        #[cfg(test)]
        self.nonce_encode_ns.set(start.elapsed().as_nanos());
        Ok(Proof {
            messages: bytes_field(messages),
            nonces,
        })
    }

    pub(super) fn binding(
        &self,
        regions: [u64; 5],
        inputs: [u64; 3],
        common: u64,
        diagnostics: bool,
        extra: impl IntoIterator<Item = (u64, usize)>,
    ) -> Result<Binding, KeccakGkrError> {
        let [extent, a, bank, small, control] = regions;
        let [duplex, instance, lanes] = inputs;
        let n = self.geometry.shape.n_log();
        let extra = extra.into_iter();
        let mut ranges = Vec::with_capacity(9 + extra.size_hint().0);
        for (base, len) in regions
            .into_iter()
            .zip(self.regions)
            .chain(inputs.into_iter().zip([208, 16 * n, 400]))
            .chain((self.ticked != 0).then_some((
                common,
                if diagnostics {
                    16 * self.geometry.shape.layer_rounds() * self.ticked.count_ones() as usize
                } else {
                    16
                },
            )))
            .chain(extra.filter(|&(_, len)| len != 0))
        {
            let end = base.checked_add(len as u64).ok_or(INVALID)?;
            if base == 0
                || base % 8 != 0
                || ranges
                    .iter()
                    .any(|&(start, stop)| start < end && base < stop)
            {
                return Err(INVALID);
            }
            ranges.push((base, end));
        }
        let (b, _) = self.geometry.layout(0)?;
        let addr = |offset| small + (offset - b.embed);
        Ok(Binding {
            extent: Extent {
                words: extent,
                ..self.geometry.extent
            },
            rows: [a, bank],
            embed: control + self.embed_offset,
            point: addr(b.point),
            weights: addr(b.weights),
            constants: addr(b.constants),
            powers: addr(b.powers),
            nibbles: addr(b.nibbles),
            eq: addr(b.eq),
            out: addr(b.out),
            sums: addr(b.sums),
            opening_eq: addr(b.opening_eq),
            opening: addr(b.opening),
            control,
            duplex,
            instance,
            lanes,
            common,
            y_vars: u32_of(self.geometry.y_vars)?,
            ones: self.ones,
            ticked: self.ticked,
            fields: self.program.fields,
            draws: self.program.draws,
            nonces: u32_of(self.program.sites.len())?,
            diagnostics: u32::from(diagnostics),
            fault: 0,
            progress: 0,
            invocation: 0,
        })
    }
}

/// Shared layers yield the duplex before the BitZ child draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Head,
    Prologue(u32),
    Rounds(u32),
    Terminals(u32),
    Beta(u32),
    Tail,
    Finished,
    Failed,
}

pub struct BoundPlan<'a> {
    pub(super) allocation: &'a AllocationSet,
    key: GeometryKey,
    pub(super) binding: Binding,
    generation: u64,
    pub(super) phase: Phase,
    pub(super) stream: Option<u64>,
}

impl ResidentPlan {
    /// Bind W, A, B, small and control, then the duplex, instance and output
    /// lanes. Ticked plans require a device JointDriver descriptor. The caller
    /// retains all leases through the last consumer.
    pub fn bind<'a>(
        &self,
        allocation: &'a AllocationSet,
        generation: u64,
        common: Option<u64>,
    ) -> Result<BoundPlan<'a>, KeccakGkrError> {
        self.bind_with_ranges(allocation, generation, common, [])
    }

    pub(super) fn bind_with_ranges<'a>(
        &self,
        allocation: &'a AllocationSet,
        generation: u64,
        common: Option<u64>,
        extra: impl IntoIterator<Item = (u64, usize)>,
    ) -> Result<BoundPlan<'a>, KeccakGkrError> {
        allocation.check(generation)?;
        let regions = allocation.regions;
        let inputs = allocation.inputs;
        if (self.ticked != 0) != common.is_some() || regions.iter().any(|a| a % 256 != 0) {
            return Err(INVALID);
        }
        let binding = self.binding(regions, inputs, common.unwrap_or_default(), false, extra)?;
        Ok(BoundPlan {
            allocation,
            key: self.key(),
            binding,
            generation,
            phase: Phase::Head,
            stream: None,
        })
    }
}

impl BoundPlan<'_> {
    pub(super) fn check_generation(&self) -> Result<(), KeccakGkrError> {
        self.allocation.check(self.generation)
    }
    #[cfg(feature = "test-utils")]
    pub(super) fn has_ticks(&self) -> bool {
        self.binding.ticked != 0
    }
    pub fn phase(&self) -> Phase {
        self.phase
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The result of a completed prologue is (product, alpha[0], alpha[1]).
    /// After the last common bind the next result is the terminal triple.
    /// The addresses are valid on the recorded stream until the next phase.
    pub fn tick_result(&self) -> Option<(u64, u64, [u64; 3])> {
        let stream = self.stream?;
        let (layer, fields) = match self.phase {
            Phase::Rounds(i) => (i, [289, 286, 287]),
            Phase::Terminals(i) => (i, [338, 339, 340]),
            _ => return None,
        };
        (self.binding.ticked & (1 << layer) != 0).then(|| {
            (
                self.generation,
                stream,
                fields.map(|i| self.binding.control + STATE + 16 * i),
            )
        })
    }

    pub(super) fn advance(&mut self) -> Result<(), KeccakGkrError> {
        self.phase = match self.phase {
            Phase::Head => Phase::Prologue(0),
            Phase::Prologue(i) => Phase::Rounds(i),
            Phase::Rounds(i) => Phase::Terminals(i),
            Phase::Terminals(i) if self.binding.ticked & (1 << i) != 0 => Phase::Beta(i),
            Phase::Terminals(11) | Phase::Beta(11) => Phase::Tail,
            Phase::Terminals(i) | Phase::Beta(i) => Phase::Prologue(i + 1),
            Phase::Tail => Phase::Finished,
            Phase::Finished | Phase::Failed => return Err(INVALID),
        };
        Ok(())
    }

    /// Ordered graph boundaries, including the extra shared terminal splits.
    pub fn phases(&self) -> Vec<Phase> {
        let mut cursor = Self {
            key: self.key,
            allocation: self.allocation,
            binding: self.binding,
            phase: self.phase,
            stream: self.stream,
            generation: self.generation,
        };
        let mut out = Vec::new();
        loop {
            let at = cursor.phase;
            if cursor.advance().is_err() {
                break;
            }
            out.push(at);
        }
        out
    }
}

impl AllocationSet {
    pub(super) fn addresses(&self) -> ([u64; 5], [u64; 3]) {
        (self.regions, self.inputs)
    }
}
