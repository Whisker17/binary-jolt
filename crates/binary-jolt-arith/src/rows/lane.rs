//! The one-lane relation `A·B′ + C″ = 0` over 64 rows
//! (`docs/book/src/protocol/piop.md`, "Constraint rows").
//!
//! For row `i < 64` of a cycle, with `θ = F128::from_raw(2)`,
//!
//! ```text
//! A  = LaneA[i]
//! B′ = LaneB[i] + θ⁴·[i = 0]·RightKeyBit
//! C″ = LaneC[i] + θ·RdResidual[i] + θ²·RamResidual[i] + θ³·NextPCResidual[i]
//!      + θ⁴·Small_C[i]
//! E  = A·B′ + C″
//! ```
//!
//! where `Small_C` holds `LessThan` at row 0, the control residual at rows 1–11,
//! and zeros elsewhere. When these inputs are
//! bits, `1, θ, …, θ⁴` separate the five components and `E = 0` on all 64 rows
//! exactly when the rail holds (`LaneA·LaneB = LaneC`), the residual words and
//! control bits are zero, and `LaneA[0]·RightKeyBit = LessThan`.

use crate::words::column::{CONTROL_RESIDUAL, CONTROL_RESIDUAL_BITS, LESS_THAN, RIGHT_KEY_BIT};
use crate::words::{LaneBlock, LaneWitness};
use jolt_field::F128;
use thiserror::Error;

/// Number of `θ`-components of `A`, `B′` and `C″`: `1, θ, …, θ⁴`.
pub const LANE_COMPONENTS: usize = 5;

/// Number of `θ`-components of `E = A·B′ + C″` on arbitrary `LaneValues`,
/// `θ⁰` through `θ⁸`; on a lane whose `A` has only the `θ⁰` component, as
/// every [`LaneWitness`] gives, components 5–8 are zero.
pub const LANE_RESIDUAL_COMPONENTS: usize = 2 * LANE_COMPONENTS - 1;

/// Number of rows of the lane, one per bit of a word.
pub const LANE_ROWS: usize = 64;

/// Number of Boolean variables selecting a lane row.
pub const LANE_ROW_VARIABLES: usize = LANE_ROWS.ilog2() as usize;

/// `θ^k`, the polynomial `x^k` of `F128`, for `k < 128`.
#[inline]
pub const fn theta_power(k: u32) -> F128 {
    F128::from_raw(match 1_u128.checked_shl(k) {
        Some(power) => power,
        None => 0,
    })
}

/// The three components of a lane row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LaneForm {
    /// `A`, the rail's left word.
    A,
    /// `B′`, the rail's right word plus `θ⁴·RightKeyBit` on row 0.
    B,
    /// `C″`, the rail's output word plus the residual, control and `LessThan`
    /// terms.
    C,
}

/// Where one routed witness column enters the lane: column `c` adds
/// `θ^component·Z[c]` to `form` at `row`. Every routed column enters exactly
/// one form at one row, so the outer claims are linear in the routed columns:
/// with `β = (c.LaneA, c.LaneB, 1)` over `(A, B, C)`, the router weight of
/// column `c` is `β_form·θ^component·eq(ρ_1, row)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneEntry {
    pub form: LaneForm,
    pub row: u8,
    pub component: u8,
}

/// The lane entry of witness column `column`, or `None` for an unrouted
/// column (13–63 and everything from 448 on).
///
/// | Columns | Form | Row | Component |
/// |---|---|---|---|
/// | 0–11 (`LessThan`, `ControlResidual`) | `C` | the column | 4 |
/// | 12 (`RightKeyBit`) | `B` | 0 | 4 |
/// | `LaneA` | `A` | `c − 64` | 0 |
/// | `LaneB` | `B` | `c − 128` | 0 |
/// | `LaneC`, `RdResidual`, `RamResidual`, `NextPCResidual` | `C` | `c mod 64` | 0, 1, 2, 3 |
pub const fn lane_entry(column: usize) -> Option<LaneEntry> {
    const fn entry(form: LaneForm, row: u8, component: u8) -> LaneEntry {
        LaneEntry {
            form,
            row,
            component,
        }
    }
    let row = (column % 64) as u8;
    match LaneBlock::of_column(column) {
        Some(LaneBlock::Small) => {
            if column == RIGHT_KEY_BIT {
                Some(entry(LaneForm::B, 0, 4))
            } else if column < RIGHT_KEY_BIT {
                Some(entry(LaneForm::C, row, 4))
            } else {
                None
            }
        }
        Some(LaneBlock::LaneA) => Some(entry(LaneForm::A, row, 0)),
        Some(LaneBlock::LaneB) => Some(entry(LaneForm::B, row, 0)),
        Some(LaneBlock::LaneC) => Some(entry(LaneForm::C, row, 0)),
        Some(LaneBlock::RdResidual) => Some(entry(LaneForm::C, row, 1)),
        Some(LaneBlock::RamResidual) => Some(entry(LaneForm::C, row, 2)),
        Some(LaneBlock::NextPCResidual) => Some(entry(LaneForm::C, row, 3)),
        None => None,
    }
}

/// The routed columns `[0, 13) ∪ [64, 448)` in increasing order,
/// 397 of them: exactly the columns with a [`lane_entry`].
pub fn routed_columns() -> impl Iterator<Item = usize> + Clone {
    (0..LaneWitness::COLUMNS).filter(|&column| lane_entry(column).is_some())
}

/// The `θ`-components of `A`, `B′` and `C″` of one cycle: bit `i` of
/// `a[k]` is the coefficient of `θ^k` in `A` at row `i`, and likewise for
/// `b` and `c`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneValues {
    pub a: [u64; LANE_COMPONENTS],
    pub b: [u64; LANE_COMPONENTS],
    pub c: [u64; LANE_COMPONENTS],
}

impl LaneValues {
    /// Forms `A`, `B′` and `C″` of the relation from the rail's lane words
    /// `[LaneA, LaneB, LaneC]`, the residual words
    /// `[RdResidual, RamResidual, NextPCResidual]`, `ControlResidual[0..11]`
    /// (bits above 10 ignored), `RightKeyBit` and `LessThan`.
    #[inline]
    pub const fn new(
        lanes: [u64; 3],
        residuals: [u64; 3],
        control_residual: u64,
        right_key_bit: bool,
        less_than: bool,
    ) -> Self {
        let [lane_a, lane_b, lane_c] = lanes;
        let [rd, ram, next_pc] = residuals;
        let control = (control_residual & ((1 << CONTROL_RESIDUAL_BITS) - 1)) << CONTROL_RESIDUAL;
        Self {
            a: [lane_a, 0, 0, 0, 0],
            b: [lane_b, 0, 0, 0, right_key_bit as u64],
            c: [
                lane_c,
                rd,
                ram,
                next_pc,
                control | ((less_than as u64) << LESS_THAN),
            ],
        }
    }

    /// The `θ`-components of `E = A·B′ + C″` at all 64 rows: component `k`
    /// is `Σ_{i+j=k} a[i] & b[j]` plus `c[k]`, with `+` the XOR. No reduction
    /// occurs, since `k ≤ 8 < 128`.
    #[inline]
    pub fn residual(&self) -> [u64; LANE_RESIDUAL_COMPONENTS] {
        let mut e = [0; LANE_RESIDUAL_COMPONENTS];
        for (i, &a) in self.a.iter().enumerate() {
            for (j, &b) in self.b.iter().enumerate() {
                if let Some(slot) = e.get_mut(i + j) {
                    *slot ^= a & b;
                }
            }
        }
        for (slot, &c) in e.iter_mut().zip(&self.c) {
            *slot ^= c;
        }
        e
    }

    /// The rows where `E ≠ 0`, as a bit set.
    #[inline]
    pub fn failing_rows(&self) -> u64 {
        self.residual().iter().fold(0, |rows, &e| rows | e)
    }

    /// Whether `E = 0` at all 64 rows.
    #[inline]
    pub fn holds(&self) -> bool {
        let Self { a, b, c } = self;
        if (a[1] | a[2] | a[3] | a[4] | b[1] | b[2] | b[3] | c[1] | c[2] | c[3]) == 0 {
            return c[0] == (a[0] & b[0]) && c[4] == (a[0] & b[4]);
        }
        self.failing_rows() == 0
    }

    /// Whether this lane meets the regular form: `A` has only `θ⁰`, `B′` and
    /// `C″` have only `θ⁰` plus a row-0 `θ⁴` bit, the lane-source contract
    /// holds (`b[4] != 0 => a[0] ∈ {0, u64::MAX}`), and `E = 0` on all 64 rows.
    #[inline]
    pub const fn is_regular(&self) -> bool {
        let Self { a, b, c } = self;
        if (a[1] | a[2] | a[3] | a[4] | b[1] | b[2] | b[3] | c[1] | c[2] | c[3]) != 0
            || ((b[4] | c[4]) >> 1) != 0
        {
            return false;
        }
        let contract_ok = b[4] == 0 || a[0] == 0 || a[0] == u64::MAX;
        contract_ok && c[0] == (a[0] & b[0]) && c[4] == ((a[0] & 1) & b[4])
    }

    /// `[A, B′, C″]` at `row` as field elements, bit `k` of each the
    /// coefficient of `θ^k`, or `None` from row 64 on.
    #[inline]
    pub fn row(&self, row: usize) -> Option<[F128; 3]> {
        if row >= LANE_ROWS {
            return None;
        }
        let pack = |words: &[u64; LANE_COMPONENTS]| {
            F128::from_raw(
                words
                    .iter()
                    .enumerate()
                    .fold(0, |raw, (k, &w)| raw | (u128::from((w >> row) & 1) << k)),
            )
        };
        Some([pack(&self.a), pack(&self.b), pack(&self.c)])
    }
}

/// The first nonzero `θ`-component of `E`, at its lowest row.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
#[error("lane row {row} fails in component θ^{component}")]
pub struct LaneFailure {
    pub row: usize,
    pub component: usize,
}

impl LaneWitness {
    /// `A`, `B′` and `C″` of this witness.
    #[inline]
    pub fn lane_values(&self) -> LaneValues {
        LaneValues::new(
            [
                self.block(LaneBlock::LaneA),
                self.block(LaneBlock::LaneB),
                self.block(LaneBlock::LaneC),
            ],
            [
                self.block(LaneBlock::RdResidual),
                self.block(LaneBlock::RamResidual),
                self.block(LaneBlock::NextPCResidual),
            ],
            self.control_residual(),
            self.right_key_bit(),
            self.less_than(),
        )
    }

    /// The rows `i` where the lane-source contract
    /// `RightKeyBit·(LaneA[i] + LaneA[0]) = 0` fails, as a bit set. An honest
    /// witness has none: `RightKeyBit` is nonzero only on comparisons, where
    /// `LaneA` is `KeysDiffer` at every row. The contract is a prover-side
    /// invariant (the `θ⁴` row-0 term of `E` is then zero during the row
    /// rounds), not part of the relation the verifier checks.
    #[inline]
    pub fn lane_source_violations(&self) -> u64 {
        if self.right_key_bit() {
            let lane_a = self.block(LaneBlock::LaneA);
            lane_a ^ 0_u64.wrapping_sub(lane_a & 1)
        } else {
            0
        }
    }
}

impl LaneValues {
    /// Returns the lowest failing component at its lowest row.
    pub fn check(&self) -> Result<(), LaneFailure> {
        match self.residual().iter().enumerate().find(|(_, &e)| e != 0) {
            Some((component, &e)) => Err(LaneFailure {
                row: e.trailing_zeros() as usize,
                component,
            }),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "test assertions use checked fixtures and panic on failure"
)]
mod tests;
