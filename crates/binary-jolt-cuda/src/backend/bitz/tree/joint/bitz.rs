//! Host BitZ qualification producer (`#[cfg(test)]`) connecting explicit
//! [`BitzWitness`] inputs into [`BitzForestProducer`], reusing `tree.rs::row_bases`
//! and verifier-owned leaf normalization (`Batch::bit_claims` + `leaves::combine`).

use binary_jolt_kernels::product_tree::{
    BatchedChildren, BatchedForest, BatchedForestLayers, BatchedLayer, BitLeaves, CpuForestLayers,
};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_prover::bitz::exponent::BitzWitness;
use binary_jolt_verifier::bitz::exponent::batch::{Batch, ARITY};
use binary_jolt_verifier::bitz::exponent::claims::BitClaim;
use binary_jolt_verifier::bitz::exponent::gkr::combine_children;
use binary_jolt_verifier::bitz::exponent::{bind_terminal_partials, terminal_root, PublicInput};
use binary_jolt_verifier::bitz::generator::{partial_bases, RowBases};
use binary_jolt_verifier::bitz::leaves::{combine, CompiledLeaves};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::Levels;
use binary_jolt_verifier::transcript::PreparedTranscript;
use jolt_field::F128;

use super::super::batch::RAW_QUARTIC_FIELDS;
use super::abi::JointError;
use super::driver::{BindReceipt, BitzForestProducer, BitzLayerCursor, CheckedSelector};

const ONE: F128 = F128::from_raw(1);

type SplitFn<'a> = Box<dyn Fn(&CompiledLeaves) -> Result<Vec<F128>, JointError> + 'a>;

pub(crate) struct RealBitzProducer<'a, 'q> {
    input: &'a PublicInput<'a, 'q>,
    witness: &'a BitzWitness<'a>,
    row_bases: &'a [RowBases],
    forests: Vec<BatchedForest<CpuForestLayers<'a>>>,
    replies: Option<()>,
    pending_children: Option<BatchedChildren>,
    normalization: Option<(&'a IntegerLayout, SplitFn<'a>)>,
    normalized_splits: Option<Vec<F128>>,
    tamper_child_layer: Option<u8>,
}

impl<'a, 'q> RealBitzProducer<'a, 'q> {
    pub(crate) fn new(
        input: &'a PublicInput<'a, 'q>,
        witness: &'a BitzWitness<'a>,
        row_bases: &'a [RowBases],
    ) -> Result<Self, JointError> {
        if row_bases.len() != input.levels.as_slice().len() {
            return Err(JointError::Geometry);
        }
        Ok(Self {
            input,
            witness,
            row_bases,
            forests: Vec::new(),
            replies: None,
            pending_children: None,
            normalization: None,
            normalized_splits: None,
            tamper_child_layer: None,
        })
    }

    pub(crate) fn with_normalization(
        mut self,
        layout: &'a IntegerLayout,
        splits: impl Fn(&CompiledLeaves) -> Result<Vec<F128>, JointError> + 'a,
    ) -> Self {
        self.normalization = Some((layout, Box::new(splits)));
        self
    }

    pub(crate) fn normalized_splits(&self) -> Option<&[F128]> {
        self.normalized_splits.as_deref()
    }

    pub(crate) fn tamper_child_on(&mut self, layer: u8) {
        self.tamper_child_layer = Some(layer);
    }
}

pub(crate) struct RealBitzLayer<'a, 'w> {
    layer: BatchedLayer<'a, <CpuForestLayers<'w> as BatchedForestLayers>::Layer>,
    replies_slot: &'a mut Option<()>,
    children_slot: &'a mut Option<BatchedChildren>,
    bound_final: bool,
    tamper_child: bool,
}

impl BitzLayerCursor for RealBitzLayer<'_, '_> {
    fn round(
        &mut self,
        prev: Option<F128>,
        _round: usize,
        local_claim: F128,
    ) -> Result<[F128; RAW_QUARTIC_FIELDS], JointError> {
        let coeffs = self
            .layer
            .advance(prev, local_claim)
            .map_err(|e| JointError::Producer(e.to_string()))?
            .ok_or(JointError::Order)?;
        coeffs.try_into().map_err(|_| JointError::Polynomial)
    }

    fn last_bind(&mut self, rho: F128) -> Result<BindReceipt, JointError> {
        if self.bound_final
            || self
                .layer
                .advance(Some(rho), F128::default())
                .map_err(|e| JointError::Producer(e.to_string()))?
                .is_some()
        {
            return Err(JointError::Order);
        }
        self.bound_final = true;
        Ok(BindReceipt)
    }

    fn finish(self) -> Result<[F128; ARITY], JointError> {
        let (children, next_replies) = self
            .layer
            .finish()
            .map_err(|e| JointError::Producer(e.to_string()))?;
        let mut combined = children.combined;
        if self.tamper_child {
            combined[0] += ONE;
        }
        *self.replies_slot = Some(next_replies);
        *self.children_slot = Some(children);
        Ok(combined)
    }
}

impl<'w, T: PreparedTranscript> BitzForestProducer<T> for RealBitzProducer<'w, '_> {
    type Layer<'a>
        = RealBitzLayer<'a, 'w>
    where
        Self: 'a;

    fn levels(&self) -> &Levels {
        self.input.levels
    }

    fn bind_head(&mut self, transcript: &mut T) -> Result<(), JointError> {
        bind_terminal_partials(transcript, self.witness.terminal_partials())
            .map_err(|e| JointError::Producer(format!("bind_terminal_partials: {e}")))?;
        Ok(())
    }

    fn build_roots(&mut self, columns: &[F128]) -> Result<(Vec<F128>, F128), JointError> {
        let terminal = self.input.levels.terminal().ok_or(JointError::Geometry)?;
        let batch = Batch::new(self.input.levels);
        let mut forests = Vec::with_capacity(batch.forest_count());
        let mut prev_level = None;
        let mut weights = Vec::new();
        for (index, (level, row_bases)) in self
            .input
            .levels
            .as_slice()
            .iter()
            .zip(self.row_bases)
            .enumerate()
        {
            for (table_idx, shape_opt, bases) in [
                (index, Some(level.left()), row_bases.bases.as_slice()),
                (index + 1, level.right(), partial_bases()),
            ] {
                let Some(shape) = shape_opt else { continue };
                if prev_level != Some(index) {
                    let point = columns
                        .get(..usize::from(shape.column_log()))
                        .ok_or(JointError::Geometry)?;
                    weights = eq_table(point, None);
                    prev_level = Some(index);
                }
                let table = self.witness.table(table_idx).ok_or(JointError::Geometry)?;
                let leaves = BitLeaves::new(
                    table,
                    bases,
                    u32::from(shape.row_log()),
                    u32::from(shape.column_log()),
                )
                .map_err(|e| JointError::Producer(e.to_string()))?;
                forests.push(
                    BatchedForest::new(
                        leaves,
                        &shape.arity_logs_bottom_up(),
                        &weights,
                        batch.row_log(),
                    )
                    .map_err(|e| JointError::Producer(e.to_string()))?,
                );
            }
        }
        if forests.len() != batch.forest_count() {
            return Err(JointError::Geometry);
        }
        let mut roots = Vec::with_capacity(batch.asserted_root_count());
        for [left, right] in forests.as_chunks::<2>().0 {
            if left.claim() != right.claim() {
                return Err(JointError::Claim);
            }
            roots.push(left.claim());
        }
        let term_cols = columns
            .get(..usize::from(terminal.left().column_log()))
            .ok_or(JointError::Geometry)?;
        let term_root = terminal_root(&eq_table(term_cols, None), self.witness.terminal_partials());
        if forests.last().is_none_or(|f| f.claim() != term_root) {
            return Err(JointError::Claim);
        }
        self.forests = forests;
        Ok((roots, term_root))
    }

    fn begin_layer<'a>(
        &'a mut self,
        layer_idx: u8,
        point: &'a [F128],
    ) -> Result<Self::Layer<'a>, JointError> {
        let batch = Batch::new(self.input.levels);
        let layer = batch
            .layers()
            .nth(usize::from(layer_idx))
            .ok_or(JointError::Geometry)?;
        let batched = BatchedLayer::new(
            &mut self.forests,
            point,
            batch.column_log(),
            layer.parent_rows(),
            batch.row_log() - layer.child_rows(),
            self.replies.take(),
        )
        .map_err(|e| JointError::Producer(e.to_string()))?;
        Ok(RealBitzLayer {
            layer: batched,
            replies_slot: &mut self.replies,
            children_slot: &mut self.pending_children,
            bound_final: false,
            tamper_child: self.tamper_child_layer == Some(layer_idx),
        })
    }

    fn apply_selector(&mut self, selector: CheckedSelector) -> Result<(), JointError> {
        let children = self.pending_children.take().ok_or(JointError::Order)?;
        for (forest, native) in self.forests.iter_mut().zip(children.native()) {
            let local = selector
                .coords
                .get(..native.len().ilog2() as usize)
                .ok_or(JointError::Geometry)?;
            forest.set_claim(combine_children(native, local));
        }
        Ok(())
    }

    fn finish_leaves(&mut self, point: &[F128], claim: F128) -> Result<Vec<F128>, JointError> {
        let batch = Batch::new(self.input.levels);
        let leaves: Vec<F128> = self.forests.iter().map(BatchedForest::claim).collect();
        batch
            .check_leaf_claim(point, &leaves, claim)
            .map_err(|_| JointError::Claim)?;
        Ok(leaves)
    }

    fn normalize(
        &mut self,
        point: &[F128],
        leaves: &[F128],
        transcript: &mut T,
    ) -> Result<Vec<BitClaim>, JointError> {
        let batch = Batch::new(self.input.levels);
        let claims = batch
            .bit_claims(
                point,
                leaves,
                self.witness.terminal_partials(),
                self.row_bases,
            )
            .map_err(|e| JointError::Producer(e.to_string()))?;
        if let Some((layout, split_fn)) = &self.normalization {
            let combined = combine(layout, self.input.levels, &claims, transcript)
                .map_err(|e| JointError::Producer(format!("leaves::combine: {e}")))?;
            let splits = split_fn(&combined)?;
            let (bound_leaves, _) = combined
                .bind(&splits, transcript)
                .map_err(|e| JointError::Producer(format!("leaves::bind: {e}")))?
                .split_decoder();
            let _ = bound_leaves
                .normalize_endpoints(Default::default())
                .map_err(|e| JointError::Producer(format!("normalize_endpoints: {e}")))?;
            self.normalized_splits = Some(splits);
        }
        Ok(claims)
    }
}
