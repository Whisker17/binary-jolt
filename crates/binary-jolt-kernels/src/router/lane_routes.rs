//! The short router's route incidence over the one-lane columns, laid
//! out over the fold cells of a device inner recipe.
//!
//! The one-lane `RouterShort` contracts the same five folds at `r_1` as the
//! two-block one, against other output columns: the lane shapes differ from the
//! witness shapes only in their routes and output domain. The device keeps the
//! folds in the cells of the recipe built from the witness shapes, so the lane
//! routes are written over those cells, in the recipe's compact format.

use super::inner_recipe::{
    build_route_indices, dense_route_matrix, InnerFoldError, InnerFoldRecipe,
};
use super::shape::RouterShape;

/// Compact route incidence: `outputs + 1` CSR offsets, then each output's fold
/// cells in increasing output order; the format of
/// [`InnerFoldRecipe::route_indices`]. Repeated incidences cancel by XOR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactRoutes {
    outputs: usize,
    route_words: usize,
    indices: Vec<u32>,
}

impl CompactRoutes {
    /// The routes of `lane` over the fold cells of `recipe`, which was built
    /// from `folded`. Each lane shape must fold exactly as its folded shape:
    /// the same slots, sources, factors, word slots and slot map. The recipe's
    /// headers must be those of `folded`: the same cell count and slot masks.
    /// All lane shapes share one output domain.
    pub fn over_recipe(
        recipe: &InnerFoldRecipe,
        folded: &[RouterShape],
        lane: &[RouterShape],
    ) -> Result<Self, InnerFoldError> {
        let surface = InnerFoldError::Surface;
        let headers = recipe.shape_headers();
        if folded.len() != headers.len() || lane.len() != headers.len() || lane.is_empty() {
            return Err(surface("lane shape count"));
        }
        let log_outputs = lane[0].log_outputs();
        if log_outputs >= 31 {
            return Err(surface("lane output domain"));
        }
        let outputs = 1usize << log_outputs;
        for ((shape, fold), header) in lane.iter().zip(folded).zip(headers) {
            if shape.log_outputs() != log_outputs {
                return Err(surface("lane output domain"));
            }
            if !same_fold(shape, fold) {
                return Err(surface("lane shape folds another cube"));
            }
            if header[6] as usize != fold.fold_len() || header[2] | header[4] != slot_mask(fold) {
                return Err(surface("recipe header of another shape"));
            }
        }
        let indices = build_route_indices(lane, headers, outputs, recipe.route_words() * 64)?;
        Ok(Self {
            outputs,
            route_words: recipe.route_words(),
            indices,
        })
    }

    /// Output columns, `2^log_outputs` of the lane shapes.
    pub fn outputs(&self) -> usize {
        self.outputs
    }
    /// Words of one output's dense incidence row: the recipe's route words.
    pub fn route_words(&self) -> usize {
        self.route_words
    }
    /// The CSR offsets followed by the fold cells.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }
    /// Dense output-to-fold incidence, `outputs` rows of `route_words` words.
    pub fn matrix(&self) -> Vec<u64> {
        dense_route_matrix(&self.indices, self.outputs, self.route_words)
    }
}

/// Whether `a` and `b` fold the same cube from the same sources: they may
/// differ only in their routes and output domain.
fn same_fold(a: &RouterShape, b: &RouterShape) -> bool {
    a.slots() == b.slots()
        && a.sources() == b.sources()
        && a.factors() == b.factors()
        && a.word_slots() == b.word_slots()
        && a.slot_map() == b.slot_map()
}

fn slot_mask(shape: &RouterShape) -> u32 {
    shape
        .slot_map()
        .iter()
        .fold(0, |mask, &(slot, _)| mask | 1u32 << slot)
}
