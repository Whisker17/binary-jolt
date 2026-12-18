//! The bridge's authenticated `Bits` column reads.
//!
//! A primitive source without a `router.cycles` output closes through
//! committed `Bits` columns at the router's cycle point `r_3`: the increment
//! word of `RdOut`, the `JalrLowBit` and `KeysDiffer` flags, and a shift
//! position digit's stored indicators. The prover sends each read beside the
//! pushed weights, so the reads are absorbed with batch `router.cycles`'
//! outputs. After the record coefficients the verifier draws one `γ_k` per
//! read and hands `Σ_k γ_k read_k`, with its sparse column support, to
//! `reduce.cycles`' `BitsReduction`, which reduces it with the other `r_3`
//! functionals to the committed columns.

use super::claims::SourceId;
use super::weights::WORD_BITS;
use super::{draw, failure};
use crate::points::equality_table;
use crate::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
use binary_jolt_arith::Layout;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;
use std::ops::Range;

/// The committed increment word occupies `Bits` columns `0..64`.
pub const INC_COLUMNS: Range<usize> = 0..1 << WORD_BITS;

/// One authenticated read at `r_3`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    /// `Inc(r_bit, r_3) = Σ_{y<64} eq(r_bit, y) Bits[y](r_3)`.
    Inc,
    /// One committed bit column `Bits[c](r_3)`.
    Column(usize),
}

impl SourceId {
    /// The column reads the source's native claim needs, in the order
    /// [`SourceId::native_claim`] takes them; empty for a source the router
    /// outputs. `JalrLowBit` and `KeysDiffer` have no `r_3` endpoint of their
    /// own (they enter only the router's variant folds), so each takes one
    /// column read; `Position(u)` reads its digit's stored indicators.
    pub fn reads(self, layout: &Layout) -> Result<Vec<Read>, VerifierError> {
        Ok(match self {
            Self::RdOut | Self::RamPost => self
                .affine()
                .ok_or_else(|| failure("source has no affine decomposition"))?
                .reads()
                .to_vec(),
            Self::JalrLowBit => vec![Read::Column(layout.jalr_low_bit())],
            Self::KeysDiffer => vec![Read::Column(layout.keys_differ())],
            Self::Position(u) | Self::PositionOneHot(u) => {
                let chunk = layout
                    .pos_ra()
                    .get(u.get())
                    .copied()
                    .ok_or_else(|| failure("no such position digit"))?;
                let start = usize::from(chunk.start());
                (start..start + chunk.indicators())
                    .map(Read::Column)
                    .collect()
            }
            Self::Rs1Value
            | Self::Rs2Value
            | Self::RdPreValue
            | Self::Rs1Hi
            | Self::Rs2Hi
            | Self::RdPreHi
            | Self::Branch
            | Self::ShouldBranch
            | Self::Advice
            | Self::Imm
            | Self::RamPre
            | Self::GlobalTag
            | Self::BigintLane => Vec::new(),
        })
    }
}

/// Every registered source's reads, concatenated in registration order: the
/// order the proof sends them in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadPlan {
    reads: Vec<Read>,
    ranges: Vec<Range<usize>>,
}

impl ReadPlan {
    pub fn new(
        sources: impl IntoIterator<Item = SourceId>,
        layout: &Layout,
    ) -> Result<Self, VerifierError> {
        let mut reads = Vec::new();
        let mut ranges = Vec::new();
        for source in sources {
            let start = reads.len();
            reads.extend(source.reads(layout)?);
            ranges.push(start..reads.len());
        }
        Ok(Self { reads, ranges })
    }

    /// Every scalar-access operand, including the load increment, already
    /// has a native router opening.
    pub(crate) fn straddle(count: usize) -> Self {
        Self {
            reads: Vec::new(),
            ranges: vec![0..0; count],
        }
    }

    /// The reads in proof order.
    pub fn reads(&self) -> &[Read] {
        &self.reads
    }

    /// The number of read values the proof sends.
    pub fn len(&self) -> usize {
        self.reads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reads.is_empty()
    }

    /// Source `index`'s slice of the read `values`.
    pub fn of<'v>(&self, index: usize, values: &'v [F128]) -> Result<&'v [F128], VerifierError> {
        self.ranges
            .get(index)
            .and_then(|range| values.get(range.clone()))
            .ok_or_else(|| failure("missing column reads"))
    }

    /// Draws one `γ_k` per read and returns `Σ_k γ_k values_k` with its sparse
    /// column support: `(y, γ eq(r_bit, y))` for each increment column `y`,
    /// `(c, γ)` for a column read. Without reads it draws nothing.
    pub fn column_claim<T: FieldTranscript<F128>>(
        &self,
        values: &[F128],
        r_bit: &[F128],
        transcript: &mut T,
    ) -> Result<Option<BitsColumnClaim<F128>>, VerifierError> {
        if self.reads.is_empty() {
            return Ok(None);
        }
        if values.len() != self.reads.len() {
            return Err(failure("one value per column read"));
        }
        if r_bit.len() != WORD_BITS {
            return Err(failure("word-bit point does not have six coordinates"));
        }
        let bits = equality_table(r_bit).map_err(|error| failure(error.to_string()))?;
        let mut support = Vec::new();
        let mut value = F128::default();
        for (read, &read_value) in self.reads.iter().zip(values) {
            let gamma = draw(transcript)?;
            match *read {
                Read::Inc => support.extend(
                    INC_COLUMNS
                        .zip(&bits)
                        .map(|(column, &weight)| (column, gamma * weight)),
                ),
                Read::Column(column) => support.push((column, gamma)),
            }
            value += gamma * read_value;
        }
        Ok(Some(BitsColumnClaim { support, value }))
    }
}
