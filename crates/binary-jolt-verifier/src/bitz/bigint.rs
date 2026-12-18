//! Original-root placement and admission for the bigint fixture.

use crate::bitz::piop::BigintCounts;
use crate::bitz::piop::RecordCounts;
use binary_jolt_arith::family::segments::Rect;
pub mod pointer;
use pointer::BigintPointer;

pub mod reads;

/// Live prefix lengths for the registered Xbigint and M classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BigintHeader {
    pub counts: BigintCounts,
    pub integer_counts: RecordCounts,
}

/// Rectangles carry consecutive logical record bits with the record index above the bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintPlacement {
    pub(crate) counts: BigintCounts,
    pub(crate) classes: Vec<BigintClassPlacement>,
}

impl BigintPlacement {
    pub fn live(&self) -> u64 {
        self.counts.iter().copied().sum()
    }

    pub fn counts(&self) -> &BigintCounts {
        &self.counts
    }

    pub fn classes(&self) -> &[BigintClassPlacement] {
        &self.classes
    }

    /// The classes with port tiles, whose cycle join gathers `Advice` and
    /// `Imm` at the call cycle.
    pub fn ported(&self) -> impl Iterator<Item = &BigintClassPlacement> {
        self.classes.iter().filter(|class| class.ports.is_some())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintClassPlacement {
    pub(crate) ordinal: usize,
    pub(crate) live: u64,
    pub(crate) rects: Vec<(u32, Rect)>,
    pub(crate) pointer: Option<BigintPointer>,
    /// Port mode only: the RAM base pointers and the `Δ_C` tile.
    pub(crate) ports: Option<BigintPortTiles>,
}

/// A port-mode class's committed port tiles: one affine base pointer per
/// port, in port order, and the `Δ_C` rectangle of the written port, whose
/// local coordinates are `(z[6], ℓ[ν], g[m_c])` with `ν = ⌈log₂ words⌉`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigintPortTiles {
    pub(crate) bases: Vec<BigintPointer>,
    pub(crate) delta: Vec<Rect>,
    /// The port whose stored increment `Δ_C` the tile holds.
    pub(crate) writer: usize,
    pub(crate) words: usize,
    /// `ν`, the written port's lane bits in the plan's lowering.
    pub(crate) lane_bits: u32,
    /// `m_c`, validated once at admission from the declared capacity.
    pub(crate) capacity_log: u32,
}
impl BigintPortTiles {
    pub fn bases(&self) -> &[BigintPointer] {
        &self.bases
    }

    pub fn deltas(&self) -> &[Rect] {
        &self.delta
    }

    /// Single-span projection for legacy image and prover callers.
    #[expect(
        clippy::expect_used,
        reason = "placement requires a nonempty delta partition"
    )]
    pub fn delta(&self) -> Rect {
        *self.delta.first().expect("placed delta span")
    }

    pub fn writer(&self) -> usize {
        self.writer
    }

    pub fn words(&self) -> usize {
        self.words
    }

    /// `ν = ⌈log₂ words⌉`.
    pub fn lane_bits(&self) -> u32 {
        self.lane_bits
    }

    /// `m_c = ⌈log₂ B⌉`.
    pub fn capacity_log(&self) -> u32 {
        self.capacity_log
    }
}

impl BigintClassPlacement {
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub fn live(&self) -> u64 {
        self.live
    }

    pub fn capacity(&self) -> u64 {
        self.pointer().map_or(0, BigintPointer::capacity)
    }

    pub fn pointer(&self) -> Option<&BigintPointer> {
        self.pointer.as_ref()
    }

    pub fn rects(&self) -> &[(u32, Rect)] {
        &self.rects
    }

    /// The class's port tiles; `None` outside port mode.
    pub fn ports(&self) -> Option<&BigintPortTiles> {
        self.ports.as_ref()
    }
}
