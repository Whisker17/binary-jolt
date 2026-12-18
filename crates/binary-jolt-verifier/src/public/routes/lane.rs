//! The one-lane domain: the routers' forms in the lane
//! blocks, and the column weights `w(c)` that `RouterShort` contracts the routes against.
//!
//! Column `c < 448` is the lane witness column of `binary_jolt_arith::LaneWitness`: the
//! small block (`LessThan` at 0, the control bits at 1–11, `RightKeyBit` at 12), then
//! `LaneA`, `LaneB`, `LaneC`, `RdResidual`, `RamResidual` and `NextPCResidual`.

use super::RouteTables;
use crate::points::{self, PointsError};
use binary_jolt_arith::column::CONTROL_RESIDUAL;
use binary_jolt_arith::{lane_entry, theta_power, LaneEntry, LaneForm, LaneWitness, LANE_ROWS};
use jolt_field::JoltField;
#[cfg(any(test, feature = "test-utils"))]
use {
    super::builder::Builder,
    crate::ids::Router,
    binary_jolt_arith::{
        column::{LESS_THAN, RIGHT_KEY_BIT},
        LaneBlock, Rails, Source, Variant,
    },
};

/// Variables of the lane column index: 448 columns padded to 512.
pub const COLUMN_VARIABLES: usize = 9;
const _: () = assert!(
    LaneWitness::COLUMNS <= 1 << COLUMN_VARIABLES
        && LaneWitness::COLUMNS > 1 << (COLUMN_VARIABLES - 1)
);
/// Variables of the lane row index, the length of `ρ_1`.
pub use binary_jolt_arith::LANE_ROW_VARIABLES as ROW_VARIABLES;
/// Column blocks of 64 in the padded lane domain.
const BLOCKS: usize = 1 << (COLUMN_VARIABLES - ROW_VARIABLES);

#[cfg(any(test, feature = "test-utils"))]
const LANE_A: usize = LaneBlock::LaneA.start();
#[cfg(any(test, feature = "test-utils"))]
const LANE_B: usize = LaneBlock::LaneB.start();
#[cfg(any(test, feature = "test-utils"))]
const LANE_C: usize = LaneBlock::LaneC.start();

#[cfg(any(test, feature = "test-utils"))]
impl Builder<'_> {
    /// Each rail's three words into `LaneA`, `LaneB`, `LaneC`, and `LessThan`.
    pub(super) fn lane_rails(
        &mut self,
        h: usize,
        variant: Variant,
        rails: Rails,
    ) -> Result<(), PointsError> {
        match rails {
            Rails::None => {}
            Rails::Adder { left, right, sum } => {
                // `CarryLeft` with the adder's bit-63 mask, which leaves the relation.
                for form in [right, sum] {
                    for term in form {
                        for wire in term.wires().filter(|wire| wire.out < 63) {
                            self.wire(
                                Router::Variant,
                                LANE_A + usize::from(wire.out),
                                h,
                                variant,
                                wire.source,
                                wire.bit,
                            )?;
                        }
                    }
                }
                for form in [left, sum] {
                    self.form(Router::Variant, LANE_B, h, variant, form)?;
                }
                self.carry_step(LANE_C, h, variant, [left, right, sum])?;
            }
            Rails::And { left, right, out } => {
                self.form(Router::Variant, LANE_A, h, variant, left)?;
                self.form(Router::Variant, LANE_B, h, variant, right)?;
                self.form(Router::Variant, LANE_C, h, variant, out)?;
            }
            Rails::Compare { keys, less_than } => {
                let (left, right) = keys.keys();
                for form in [left, right] {
                    self.form(Router::Variant, LANE_C, h, variant, form)?;
                }
                for row in 0..LANE_ROWS {
                    self.wire(
                        Router::Variant,
                        LANE_A + row,
                        h,
                        variant,
                        Source::KeysDiffer,
                        0,
                    )?;
                }
                self.less_than(LESS_THAN, h, variant, less_than)?;
            }
        }
        Ok(())
    }
    /// `RightKeyBit`, and `KeyDiffBelow + e_Pos` into `LaneB`: both keys' bits below
    /// `Pos`, and the constant source at `Pos`.
    pub(super) fn lane_compare(&mut self) -> Result<(), PointsError> {
        let one = self.one(Router::Compare)?;
        for (h, pos, left, right) in self.compare_keys()? {
            for term in right {
                for wire in term.wires().filter(|wire| wire.out == pos) {
                    self.wire(
                        Router::Compare,
                        RIGHT_KEY_BIT,
                        h,
                        Variant::NOOP,
                        wire.source,
                        wire.bit,
                    )?;
                }
            }
            for form in [left, right] {
                for term in form {
                    for wire in term.wires().filter(|wire| wire.out < pos) {
                        self.wire(
                            Router::Compare,
                            LANE_B + usize::from(wire.out),
                            h,
                            Variant::NOOP,
                            wire.source,
                            wire.bit,
                        )?;
                    }
                }
            }
            self.toggle(Router::Compare, LANE_B + usize::from(pos), one, h)?;
        }
        Ok(())
    }
}

/// `θ^k` in `F`.
fn theta<F: JoltField>(k: u8) -> F {
    F::from_u128_reduced(theta_power(u32::from(k)).to_raw())
}

/// The column weights of `RouterShort` over the lane, at the outer row point `ρ_1`
/// and the challenges `c.LaneA`, `c.LaneB`:
/// `w(c) = β_form·θ^component·eq(ρ_1, row)` with `β = (c.LaneA, c.LaneB, 1)` over
/// `(A, B′, C″)`, from the column's [`lane_entry`], and zero on unrouted columns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneWeights<F> {
    rho_1: Vec<F>,
    lane_a: F,
    lane_b: F,
}
impl<F: JoltField> LaneWeights<F> {
    /// `ρ_1` must hold the six row coordinates, low variable first.
    pub fn new(rho_1: &[F], lane_a: F, lane_b: F) -> Result<Self, PointsError> {
        if rho_1.len() != ROW_VARIABLES {
            return Err(PointsError::Dimension {
                expected: ROW_VARIABLES,
                actual: rho_1.len(),
            });
        }
        Ok(Self {
            rho_1: rho_1.to_vec(),
            lane_a,
            lane_b,
        })
    }
    pub fn rho_1(&self) -> &[F] {
        &self.rho_1
    }
    /// `β_form·θ^component` of one entry.
    fn scale(&self, entry: LaneEntry) -> F {
        let form = match entry.form {
            LaneForm::A => self.lane_a,
            LaneForm::B => self.lane_b,
            LaneForm::C => F::one(),
        };
        form * theta::<F>(entry.component)
    }
    /// `w(column)`, zero off the routed columns and from 448 on.
    pub fn column(&self, column: usize) -> Result<F, PointsError> {
        match lane_entry(column) {
            Some(entry) => {
                Ok(self.scale(entry) * points::eq_index(&self.rho_1, usize::from(entry.row))?)
            }
            None => Ok(F::zero()),
        }
    }
    /// `w` over the padded domain of `2^COLUMN_VARIABLES` columns, the output weights of
    /// the prover's short sum-check.
    pub fn columns(&self) -> Result<Vec<F>, PointsError> {
        let rows = points::equality_table(&self.rho_1)?;
        Ok((0..1 << COLUMN_VARIABLES)
            .map(|column| {
                lane_entry(column).map_or(F::zero(), |entry| {
                    self.scale(entry)
                        * rows
                            .get(usize::from(entry.row))
                            .copied()
                            .unwrap_or_default()
                })
            })
            .collect())
    }
    /// `ControlOne = θ⁴·eq(ρ_1, 1)`: the weight of the constant `[c = 1]` the routes add
    /// to the first control bit, which is `w(1)`.
    pub fn control_one(&self) -> Result<F, PointsError> {
        self.column(CONTROL_RESIDUAL)
    }
    /// `RouterShort`'s input claim `c.LaneA·az + c.LaneB·bz + cz + ControlOne` from the
    /// `SpartanOuter` claims at `ρ_1 ++ r_1`.
    pub fn input_claim(&self, az: F, bz: F, cz: F) -> Result<F, PointsError> {
        Ok(self.lane_a * az + self.lane_b * bz + cz + self.control_one()?)
    }
    /// The route tables at the short point `x`: blocks 1–6 scale `eq(ρ_1, ·)` by
    /// `β_b = (c.LaneA, c.LaneB, 1, θ, θ², θ³)`; block 0 has its own vector `w(l)`.
    pub(crate) fn tables(&self, x: &[F]) -> Result<RouteTables<F>, PointsError> {
        let rows = points::equality_table(&self.rho_1)?;
        let small = (0..LANE_ROWS)
            .map(|column| self.column(column))
            .collect::<Result<Vec<_>, _>>()?;
        let blocks = (0..BLOCKS)
            .map(|block| match (block, lane_entry(block * LANE_ROWS)) {
                (0, _) => (F::one(), 1),
                (_, Some(entry)) => (self.scale(entry), 0),
                (_, None) => (F::zero(), 0),
            })
            .collect();
        RouteTables::with_blocks(&[rows, small], blocks, x)
    }
}
