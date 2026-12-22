//! Geometry and endpoints for the shared arity-four exponent forest.

use super::{
    claims::{
        disclosed_parity, leaf_claim, level_parity, BitClaim, ClaimKind, LeafPoint, TensorTerm,
    },
    gkr::layer_instance_with_point,
    BitzError, OpenedLeaves, PublicInput,
};
use crate::{
    bitz::{
        generator::{partial_bases, RowBases},
        plan::{Levels, TreeShape, PARTIAL_ROW_LOG},
    },
    chains::Chains,
    field::{add_product, horner_step},
    points::{eq_index, equality_table, fill_family_equality_table},
    transcript::{absorb, Fields128},
};
use jolt_field::F128;
use jolt_sumcheck::{round_pow_bits, SingleInstance};
use jolt_transcript::{grind_bits_for_loss, FieldTranscript, Transcript, SECURITY_BITS};
use std::borrow::Cow;

pub const ARITY_LOG: usize = 2;
pub const ARITY: usize = 1 << ARITY_LOG;
const ONE: F128 = F128::from_raw(1);

type LeafAxes<'a> = (&'a [F128], &'a [F128], &'a [F128]);

/// Dimensions of the one padded arity-four circuit shared by all levels.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BatchGeometry {
    roots: usize,
    forests: usize,
    column_log: usize,
    row_log: usize,
    slot_log: usize,
}

impl BatchGeometry {
    pub(crate) fn new(max_r: u8, column_log: u8, levels: usize) -> Self {
        let row_log = if levels > 1 {
            max_r.max(PARTIAL_ROW_LOG)
        } else {
            max_r
        };
        let roots = levels.saturating_sub(1);
        let forests = levels + roots;
        Self {
            roots,
            forests,
            column_log: usize::from(column_log),
            row_log: usize::from(row_log).next_multiple_of(ARITY_LOG),
            slot_log: forests.saturating_sub(1).bit_width() as usize,
        }
    }

    fn asserted_root_count(self) -> usize {
        self.roots
    }

    fn forest_count(self) -> usize {
        self.forests
    }

    #[cfg(test)]
    pub(crate) fn variables(self) -> usize {
        self.column_log + self.row_log + self.slot_log
    }

    pub(crate) fn layers(self) -> impl ExactSizeIterator<Item = BatchLayer> {
        (0..self.row_log / ARITY_LOG).map(move |index| BatchLayer {
            index,
            parent_vars: self.column_log + self.slot_log + index * ARITY_LOG,
        })
    }

    pub(crate) fn sent_values(self) -> u64 {
        let layer_values = self
            .layers()
            .map(|layer| ARITY * (layer.parent_vars() + 1))
            .sum::<usize>();
        (self.asserted_root_count() + layer_values + self.forest_count()) as u64
    }
}

/// The forests occupy consecutive slots in level order, left before right.
/// Columns repeat and high row addresses and unused slots have identity leaves.
#[derive(Clone, Copy, Debug)]
pub struct Batch<'a> {
    levels: &'a Levels,
    geometry: BatchGeometry,
}

impl<'a> Batch<'a> {
    pub fn new(levels: &'a Levels) -> Self {
        let (mut max_r, mut columns) = (0, 0);
        for level in levels.as_slice() {
            max_r = max_r.max(level.r());
            columns = columns.max(level.column_log());
        }
        Self {
            levels,
            geometry: BatchGeometry::new(max_r, columns, levels.len()),
        }
    }

    pub const fn column_log(self) -> usize {
        self.geometry.column_log
    }

    pub const fn row_log(self) -> usize {
        self.geometry.row_log
    }

    pub const fn slot_log(self) -> usize {
        self.geometry.slot_log
    }

    pub fn forest_count(self) -> usize {
        self.geometry.forest_count()
    }

    pub fn asserted_root_count(self) -> usize {
        self.geometry.asserted_root_count()
    }

    pub fn forest_shapes(self) -> impl Iterator<Item = TreeShape> + 'a {
        self.levels
            .as_slice()
            .iter()
            .flat_map(|level| std::iter::once(level.left()).chain(level.right()))
    }

    pub fn layers(self) -> impl ExactSizeIterator<Item = BatchLayer> {
        self.geometry.layers()
    }

    pub fn sent_values(self) -> u64 {
        self.geometry.sent_values()
    }

    pub fn sent_values_with_ticks(self, plan: Chains<'_>) -> u64 {
        let Some(first_ticked) = plan.first_ticked_bitz() else {
            return self.sent_values();
        };
        let dropped = self
            .layers()
            .skip(first_ticked)
            .map(|layer| ARITY * layer.parent_vars())
            .sum::<usize>();
        self.sent_values() - dropped as u64
    }

    /// A state flip requires a fixed failing exponent identity to become true.
    /// Its discrepancy degree is bounded by the widest column point (Lemma 4).
    pub fn root_grind_bits<T: FieldTranscript<F128>>(self) -> Result<u32, BitzError> {
        grind_bits::<T>(self.column_log() as u64)
    }

    pub fn slot_grind_bits<T: FieldTranscript<F128>>(self) -> Result<u32, BitzError> {
        grind_bits::<T>(self.slot_log() as u64)
    }

    /// Ordered proof-of-work draws, with one round group per nonempty layer.
    /// Empty root and slot vectors contribute no site.
    pub fn grind_sites<T: FieldTranscript<F128>>(
        self,
    ) -> Result<Vec<(GrindSite, u32, usize)>, BitzError> {
        self.grind_sites_with_ticks::<T>(Chains::new(None, None))
    }

    pub fn grind_sites_with_ticks<T: FieldTranscript<F128>>(
        self,
        plan: Chains<'_>,
    ) -> Result<Vec<(GrindSite, u32, usize)>, BitzError> {
        let mut sites = Vec::new();
        if self.column_log() != 0 {
            sites.push((GrindSite::Root, self.root_grind_bits::<T>()?, 1));
        }
        if self.slot_log() != 0 {
            sites.push((GrindSite::Slot, self.slot_grind_bits::<T>()?, 1));
        }
        let first_ticked = plan.first_ticked_bitz();
        for layer in self.layers() {
            if layer.parent_vars != 0 && first_ticked.is_none_or(|start| layer.index < start) {
                sites.push((
                    GrindSite::Round { layer: layer.index },
                    layer.round_grind_bits::<T>(0)?,
                    layer.parent_vars,
                ));
            }
            sites.push((
                GrindSite::Child { layer: layer.index },
                layer.child_grind_bits::<T>()?,
                1,
            ));
        }
        Ok(sites)
    }

    /// Terminal and identity roots are already fixed by public data.
    pub fn bind_roots<T: Transcript>(
        self,
        transcript: &mut T,
        roots: &[F128],
    ) -> Result<(), BitzError> {
        let fields = Fields128::new(roots, self.asserted_root_count())?;
        if !roots.is_empty() {
            absorb(transcript, &fields);
        }
        Ok(())
    }

    /// Interpolate the roots, including the identity values in unused slots.
    pub fn root_claim(
        self,
        slot_point: &[F128],
        roots: &[F128],
        terminal: F128,
    ) -> Result<F128, BitzError> {
        if slot_point.len() != self.slot_log() || roots.len() != self.asserted_root_count() {
            return Err(BitzError::PointShape);
        }
        if self.forest_count() == 0 {
            return Ok(ONE);
        }
        if self.slot_log() == 0 {
            return Ok(terminal);
        }
        let high = slot_point.get(1..).ok_or(BitzError::PointShape)?;
        let mut value = ONE;
        for (pair, &root) in roots.iter().enumerate() {
            // The two roots in a pair are equal, so the low slot bit cancels.
            value += eq_index(high, pair)? * (root + ONE);
        }
        Ok(value + eq_index(slot_point, 2 * roots.len())? * (terminal + ONE))
    }

    pub fn bind_leaves<T: Transcript>(
        self,
        transcript: &mut T,
        leaves: &[F128],
    ) -> Result<(), BitzError> {
        absorb(transcript, &Fields128::new(leaves, self.forest_count())?);
        Ok(())
    }

    fn split_leaf_axes(self, point: &[F128]) -> Result<LeafAxes<'_>, BitzError> {
        let (columns, rest) = point
            .split_at_checked(self.column_log())
            .ok_or(BitzError::PointShape)?;
        let (rows, slots) = rest
            .split_at_checked(self.row_log())
            .ok_or(BitzError::PointShape)?;
        if slots.len() != self.slot_log() {
            return Err(BitzError::PointShape);
        }
        Ok((columns, rows, slots))
    }

    pub fn leaf_point(self, point: &[F128], shape: TreeShape) -> Result<LeafPoint, BitzError> {
        let (columns, rows, _) = self.split_leaf_axes(point)?;
        Ok(LeafPoint {
            rows: rows
                .get(..usize::from(shape.row_log()))
                .ok_or(BitzError::PointShape)?
                .to_vec(),
            columns: columns
                .get(..usize::from(shape.column_log()))
                .ok_or(BitzError::PointShape)?
                .to_vec(),
        })
    }

    fn leaf_claim(self, point: &[F128], leaves: &[F128]) -> Result<F128, BitzError> {
        let (_, rows, slots) = self.split_leaf_axes(point)?;
        if leaves.len() != self.forest_count() {
            return Err(BitzError::PointShape);
        }
        let mut value = ONE;
        for (slot, (shape, &leaf)) in self.forest_shapes().zip(leaves).enumerate() {
            let high_rows = rows
                .get(usize::from(shape.row_log())..)
                .ok_or(BitzError::PointShape)?;
            value += eq_index(slots, slot)? * eq_index(high_rows, 0)? * (leaf + ONE);
        }
        Ok(value)
    }

    pub fn check_leaf_claim(
        self,
        point: &[F128],
        leaves: &[F128],
        claimed: F128,
    ) -> Result<(), BitzError> {
        if self.leaf_claim(point, leaves)? != claimed {
            return Err(BitzError::LeafClaim);
        }
        Ok(())
    }

    /// Every unpadded leaf gets its own equation, including at zero mask.
    /// The parity equations use the same bottom-layer column challenge.
    pub fn bit_claims(
        self,
        point: &[F128],
        leaves: &[F128],
        terminal: &[u128],
        rows: &[RowBases],
    ) -> Result<Vec<BitClaim>, BitzError> {
        if leaves.len() != self.forest_count() || rows.len() != self.levels.len() {
            return Err(BitzError::PointShape);
        }
        let mut leaves = leaves.iter().copied();
        let mut claims = Vec::with_capacity(self.forest_count() + self.levels.len());
        for (index, (level, rows)) in self.levels.as_slice().iter().zip(rows).enumerate() {
            let point_left = self.leaf_point(point, level.left())?;
            let parity = level_parity(
                index,
                &rows.parities,
                &point_left,
                level.is_terminal().then_some(terminal),
            )?;
            claims.push(leaf_claim(
                ClaimKind::LeftLeaf,
                index,
                &rows.bases,
                point_left,
                leaves.next().ok_or(BitzError::PointShape)?,
            )?);
            if let Some(right) = level.right() {
                claims.push(leaf_claim(
                    ClaimKind::RightLeaf,
                    index,
                    partial_bases(),
                    self.leaf_point(point, right)?,
                    leaves.next().ok_or(BitzError::PointShape)?,
                )?);
            }
            claims.push(parity);
        }
        Ok(claims)
    }

    pub(in crate::bitz) fn combine_opened<'q>(
        self,
        input: &PublicInput<'_, 'q>,
        opened: &OpenedLeaves<'q>,
        partials: &[u128],
        coefficients: Vec<F128>,
    ) -> Result<(Vec<TensorTerm>, F128), BitzError> {
        let (columns, rows, _) = self.split_leaf_axes(&opened.point)?;
        let mut coefficients = coefficients.into_iter();
        let mut leaves = opened.values.iter().copied();
        let mut terms = Vec::with_capacity(self.forest_count());
        let mut value = F128::from_raw(0);
        for (index, ((level, tensor), source)) in self
            .levels
            .as_slice()
            .iter()
            .zip(&opened.tensors)
            .zip(input.row_source_iter())
            .enumerate()
        {
            let left = coefficients.next().ok_or(BitzError::PointShape)?;
            let right = level
                .right()
                .map(|shape| {
                    Ok::<_, BitzError>((shape, coefficients.next().ok_or(BitzError::PointShape)?))
                })
                .transpose()?;
            let parity = coefficients.next().ok_or(BitzError::PointShape)?;
            let column_point = columns
                .get(..usize::from(level.column_log()))
                .ok_or(BitzError::PointShape)?;
            let row_point = rows
                .get(..usize::from(level.r()))
                .ok_or(BitzError::PointShape)?;
            let mut weights = Vec::new();
            fill_family_equality_table(row_point, Some(left), &mut weights)?;
            let mut entries = weights.iter_mut();
            let complete = source.collect_rows(
                &input.prime,
                tensor,
                usize::from(level.r()),
                |_| true,
                |complete, base, odd| {
                    if let Some(entry) = entries.next() {
                        let parity = if odd { parity } else { F128::from_raw(0) };
                        *entry = horner_step(*entry, base + ONE, parity);
                    } else {
                        *complete = false;
                    }
                },
            );
            if !complete || entries.next().is_some() {
                return Err(BitzError::PointShape);
            }
            terms.push(TensorTerm {
                table: ClaimKind::LeftLeaf.table(index),
                rows: weights,
                columns: column_point.to_vec(),
            });
            let left_value = leaves.next().ok_or(BitzError::PointShape)?;
            value = add_product(value, left, left_value + ONE);

            if let Some((shape, right)) = right {
                let row_point = rows
                    .get(..usize::from(shape.row_log()))
                    .ok_or(BitzError::PointShape)?;
                let mut weights = Vec::new();
                fill_family_equality_table(row_point, Some(right), &mut weights)?;
                for (weight, &base) in weights.iter_mut().zip(partial_bases()) {
                    *weight *= base + ONE;
                }
                *weights.first_mut().ok_or(BitzError::PointShape)? += parity;
                terms.push(TensorTerm {
                    table: ClaimKind::RightLeaf.table(index),
                    rows: weights,
                    columns: column_point.to_vec(),
                });
                let right_value = leaves.next().ok_or(BitzError::PointShape)?;
                value = add_product(value, right, right_value + ONE);
            } else {
                value = add_product(
                    value,
                    parity,
                    disclosed_parity(partials, &equality_table(column_point)?),
                );
            }
        }
        if coefficients.next().is_some() || leaves.next().is_some() {
            return Err(BitzError::PointShape);
        }
        Ok((terms, value))
    }
}

pub(super) fn grind_bits<T: FieldTranscript<F128>>(loss: u64) -> Result<u32, BitzError> {
    if loss == 0 {
        return Ok(0);
    }
    grind_bits_for_loss(loss, T::challenge_set(), SECURITY_BITS).map_err(|_| BitzError::Grind)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrindSite {
    Root,
    Slot,
    Round { layer: usize },
    Child { layer: usize },
}

#[derive(Clone, Copy, Debug)]
pub struct BatchLayer {
    index: usize,
    parent_vars: usize,
}

impl BatchLayer {
    pub const fn index(self) -> usize {
        self.index
    }

    pub const fn parent_vars(self) -> usize {
        self.parent_vars
    }

    pub const fn parent_rows(self) -> usize {
        self.index * ARITY_LOG
    }

    pub const fn child_rows(self) -> usize {
        self.parent_rows() + ARITY_LOG
    }

    pub fn instance(
        self,
        point: &[F128],
        claim: F128,
    ) -> Result<Option<SingleInstance<F128>>, BitzError> {
        layer_instance_with_point(self.parent_vars, ARITY, Cow::Borrowed(point), claim)
    }

    pub fn round_grind_bits<T: FieldTranscript<F128>>(
        self,
        _round: usize,
    ) -> Result<u32, BitzError> {
        // At most ARITY values erase a false cofactor and at most one erases a
        // nonzero parity residual. The round must erase a selected failure to
        // erase every failure.
        Ok(round_pow_bits::<F128, T>(ARITY)?)
    }

    pub fn child_grind_bits<T: FieldTranscript<F128>>(self) -> Result<u32, BitzError> {
        grind_bits::<T>(ARITY_LOG as u64)
    }
}

#[cfg(test)]
#[path = "batch_tests.rs"]
mod tests;
