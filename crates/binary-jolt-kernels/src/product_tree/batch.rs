use super::{
    fold_row,
    leaves::{weighted_roots, WordBank},
    mul_four, BitLeaves, Endpoint, LayerAdvance, LayerChildren, LayerProver, ProductForest,
    ProductRoundInterpolation, ProductTreeError, ONE,
};
use crate::round::{eq::split_eq, fold_adjacent, recipe, BinaryField};
use jolt_field::{Accumulator, F128Accumulator, F128};
use jolt_poly::{eq_index, PointRef, UnivariatePoly};
use rayon::prelude::*;
use std::{mem, vec::IntoIter};

pub trait BatchedForestLayers {
    type Layer: BatchedTreeLayer;

    /// A real product layer, or a one-child layer over the real root columns.
    fn layer(
        &mut self,
        point: &[F128],
        arity_log: usize,
        last_root_layer: bool,
    ) -> Result<Self::Layer, <Self::Layer as BatchedTreeLayer>::Error>;
}

/// One layer's part of a transcript round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerStep {
    /// Binds the previous challenge, if any, and returns the round's quotient.
    Round { bind: Option<F128>, claim: F128 },
    /// Binds the last challenge, if any, and returns the real children.
    Children { bind: Option<F128> },
}

pub trait BatchedTreeLayer: Sized {
    type Error: From<ProductTreeError>;
    /// State shared by the layers of one batch layer, built before its first round.
    type Batch;

    /// Builds the batch of `layers`, reusing `previous`, the batch of the
    /// previous batch layer, when it fits them.
    fn batch<'l>(
        layers: impl Iterator<Item = &'l Self>,
        previous: Option<Self::Batch>,
    ) -> Result<Self::Batch, Self::Error>
    where
        Self: 'l;

    /// Takes one step of every listed layer and returns the replies in order.
    /// A device layer enqueues every step before it reads any reply.
    fn steps(
        batch: &mut Self::Batch,
        steps: Vec<(&mut Self, LayerStep)>,
    ) -> Result<Vec<Vec<F128>>, Self::Error>;
}

pub struct BatchedForest<L> {
    columns: usize,
    rows: usize,
    layers: L,
    claim: F128,
}

pub struct CpuForestLayers<'a> {
    roots: Vec<F128>,
    layers: IntoIter<LayerChildren<'a>>,
    bank: Option<WordBank>,
}

impl<'a> BatchedForest<CpuForestLayers<'a>> {
    pub fn new(
        leaves: BitLeaves<'a>,
        arities: &[u32],
        weights: &[F128],
        padded_rows: usize,
    ) -> Result<Self, ProductTreeError> {
        let columns = leaves.column_log() as usize;
        let rows = leaves.row_log() as usize;
        if weights.len() != leaves.columns() || rows.div_ceil(2) * 2 > padded_rows {
            return Err(ProductTreeError::TableShape { vars: columns });
        }
        // Only a slot with a layer above its real root needs the root table.
        let (forest, bank) = ProductForest::prepare(leaves, arities, true)?;
        let (roots, claim) = if needs_root_columns(rows, padded_rows) {
            let roots: Vec<_> = forest.root_values().collect();
            let claim = weighted_roots(roots.par_iter().copied(), weights);
            (roots, claim)
        } else {
            let claim = weighted_roots(forest.root_values(), weights);
            (Vec::new(), claim)
        };
        Ok(Self::from_layers(
            columns,
            rows,
            CpuForestLayers {
                roots,
                bank,
                layers: forest.into_layers().into_iter(),
            },
            claim,
        ))
    }
}

/// A shorter forest keeps its real roots for the layers above its own top.
pub fn needs_root_columns(rows: usize, padded_rows: usize) -> bool {
    padded_rows.saturating_sub(rows) >= 2
}

impl<L: BatchedForestLayers> BatchedForest<L> {
    pub fn from_layers(columns: usize, rows: usize, layers: L, claim: F128) -> Self {
        Self {
            columns,
            rows,
            layers,
            claim,
        }
    }

    pub fn claim(&self) -> F128 {
        self.claim
    }

    pub fn set_claim(&mut self, claim: F128) {
        self.claim = claim;
    }

    fn start_layer(
        &mut self,
        column_point: &[F128],
        row_point: &[F128],
        subtree_log: usize,
        slot_weight: F128,
    ) -> Result<SlotLayer<L::Layer>, <L::Layer as BatchedTreeLayer>::Error> {
        let columns = column_point
            .get(..self.columns)
            .ok_or(ProductTreeError::Bound)?;
        let child_rows = self.rows.saturating_sub(subtree_log);
        let rows = child_rows.saturating_sub(2);
        let arity_log = child_rows.min(2);
        let point = columns
            .iter()
            .chain(row_point.get(..rows).ok_or(ProductTreeError::Bound)?)
            .copied()
            .collect::<Vec<_>>();
        let native = self.layers.layer(
            &point,
            arity_log,
            !needs_root_columns(self.rows, subtree_log),
        )?;
        Ok(SlotLayer {
            native,
            arity: 1 << arity_log,
            columns: self.columns,
            rows,
            claim: self.claim,
            slot_weight,
            high_row_mask: ONE,
            previous: None,
            pending: None,
            children: None,
        })
    }
}

pub enum CpuTreeLayer<'a> {
    Roots { values: Vec<F128>, point: Vec<F128> },
    Product(Box<LayerProver<'a>>),
}

impl<'a> BatchedForestLayers for CpuForestLayers<'a> {
    type Layer = CpuTreeLayer<'a>;

    fn layer(
        &mut self,
        point: &[F128],
        arity_log: usize,
        last_root_layer: bool,
    ) -> Result<Self::Layer, ProductTreeError> {
        if arity_log != 0 {
            if matches!(
                self.layers.as_slice().first(),
                Some(LayerChildren::Packed { .. })
            ) {
                if let Some(bank) = self.bank.take() {
                    return Ok(CpuTreeLayer::Product(Box::new(LayerProver::from_words(
                        bank, arity_log, point,
                    )?)));
                }
            }
            let children = self.layers.next().ok_or(ProductTreeError::Bound)?;
            return Ok(CpuTreeLayer::Product(Box::new(LayerProver::new(
                children,
                arity_log as u32,
                point,
            )?)));
        }
        let values = if last_root_layer {
            mem::take(&mut self.roots)
        } else {
            self.roots.clone()
        };
        if values.len() != 1 << point.len() {
            return Err(ProductTreeError::Bound);
        }
        Ok(CpuTreeLayer::Roots {
            values,
            point: point.to_vec(),
        })
    }
}

impl BatchedTreeLayer for CpuTreeLayer<'_> {
    type Error = ProductTreeError;
    type Batch = ();

    fn batch<'l>(_: impl Iterator<Item = &'l Self>, _: Option<()>) -> Result<(), ProductTreeError>
    where
        Self: 'l,
    {
        Ok(())
    }

    fn steps(
        (): &mut (),
        steps: Vec<(&mut Self, LayerStep)>,
    ) -> Result<Vec<Vec<F128>>, ProductTreeError> {
        steps
            .into_iter()
            .map(|(layer, step)| match step {
                LayerStep::Round { bind, claim } => layer.advance(bind, claim),
                LayerStep::Children { bind } => layer.children(bind),
            })
            .collect()
    }
}

impl CpuTreeLayer<'_> {
    fn advance(&mut self, bind: Option<F128>, claim: F128) -> Result<Vec<F128>, ProductTreeError> {
        match self {
            Self::Product(layer) => layer.advance(bind, claim)?.ok_or(ProductTreeError::Bound),
            Self::Roots { values, point } => {
                if let Some(challenge) = bind {
                    fold_adjacent(values, challenge).map_err(|_| ProductTreeError::Bound)?;
                }
                let round = point.len() - values.len().ilog2() as usize;
                let eq = split_eq(&point[round..], None)?;
                let inner = eq.e_in_current();
                let slope = values
                    .par_chunks_exact(2 * inner.len())
                    .zip(eq.e_out_current())
                    .with_min_len(8)
                    .map(|(block, &outer)| {
                        let mut sum = F128Accumulator::default();
                        for (&[low, high], &weight) in block.as_chunks::<2>().0.iter().zip(inner) {
                            sum.fmadd(low + high, weight);
                        }
                        sum.reduce() * outer
                    })
                    .sum();
                Ok(linear_quotient(point[round], claim, slope))
            }
        }
    }

    fn children(&mut self, bind: Option<F128>) -> Result<Vec<F128>, ProductTreeError> {
        match self {
            Self::Product(layer) => {
                if let Some(challenge) = bind {
                    layer.finish(challenge)?;
                }
                layer.children()
            }
            Self::Roots { values, .. } => {
                if let Some(challenge) = bind {
                    fold_adjacent(values, challenge).map_err(|_| ProductTreeError::Bound)?;
                }
                if values.len() != 1 {
                    return Err(ProductTreeError::Bound);
                }
                Ok(mem::take(values))
            }
        }
    }
}

/// The product quotient with one nonidentity child.
pub fn linear_quotient(coordinate: F128, claim: F128, slope: F128) -> Vec<F128> {
    vec![claim + coordinate * slope, slope]
}

struct SlotLayer<L> {
    native: L,
    arity: usize,
    columns: usize,
    rows: usize,
    claim: F128,
    slot_weight: F128,
    high_row_mask: F128,
    previous: Option<UnivariatePoly<F128>>,
    pending: Option<F128>,
    children: Option<[F128; 4]>,
}

enum SlotPhase {
    Native,
    Claim,
    Children,
}

impl<L: BatchedTreeLayer> SlotLayer<L> {
    fn bind(&mut self, column_log: usize, round: usize, challenge: F128) {
        if let Some(polynomial) = self.previous.take() {
            self.claim = polynomial.evaluate(challenge);
            self.pending = Some(challenge);
        } else if round >= column_log + self.rows {
            self.high_row_mask *= ONE + challenge;
        }
    }

    fn phase(&self, column_log: usize, round: usize) -> SlotPhase {
        if round < self.columns || (column_log..column_log + self.rows).contains(&round) {
            SlotPhase::Native
        } else if round < column_log {
            SlotPhase::Claim
        } else {
            SlotPhase::Children
        }
    }

    /// The native layer's step in `round`, if it takes one.
    fn request(&mut self, column_log: usize, round: usize) -> Option<LayerStep> {
        match self.phase(column_log, round) {
            SlotPhase::Native => Some(LayerStep::Round {
                bind: self.pending.take(),
                claim: self.claim,
            }),
            SlotPhase::Claim => None,
            SlotPhase::Children => self.children_request(),
        }
    }

    fn children_request(&mut self) -> Option<LayerStep> {
        self.children.is_none().then(|| LayerStep::Children {
            bind: self.pending.take(),
        })
    }

    fn reply(&mut self, step: LayerStep, values: Vec<F128>) -> Result<(), L::Error> {
        match step {
            LayerStep::Round { .. } => self.previous = Some(UnivariatePoly::new(values)),
            LayerStep::Children { .. } => {
                if values.len() != self.arity {
                    return Err(ProductTreeError::Bound.into());
                }
                let mut children = [ONE; 4];
                children[..self.arity].copy_from_slice(&values);
                self.children = Some(children);
            }
        }
        Ok(())
    }

    fn quotient(
        &self,
        column_point: &[F128],
        row_point: &[F128],
        round: usize,
        endpoint: Endpoint,
    ) -> Result<[F128; 4], L::Error> {
        let column_log = column_point.len();
        let (evals, remaining_padding) = match self.phase(column_log, round) {
            SlotPhase::Native => {
                let polynomial = self.previous.as_ref().ok_or(ProductTreeError::Bound)?;
                (
                    eval_nodes(endpoint, |x| polynomial.evaluate(x)),
                    &row_point[self.rows..],
                )
            }
            SlotPhase::Claim => ([self.claim; 4], &row_point[self.rows..]),
            SlotPhase::Children => {
                let values = self.children()?;
                let evals = eval_nodes(endpoint, |x| {
                    let mask = self.high_row_mask * (ONE + x);
                    padded_children(values, mask).into_iter().product()
                });
                (evals, &row_point[round - column_log + 1..])
            }
        };
        let weight = self.slot_weight * zero_mask(remaining_padding);
        Ok(mul_four(evals.map(|value| value + ONE), [weight; 4]))
    }

    fn children(&self) -> Result<[F128; 4], L::Error> {
        Ok(self.children.ok_or(ProductTreeError::Bound)?)
    }
}

fn zero_mask(point: &[F128]) -> F128 {
    point.iter().map(|&coordinate| ONE + coordinate).product()
}

fn padded_children(children: [F128; 4], mask: F128) -> [F128; 4] {
    children.map(|value| ONE + mask * (value + ONE))
}

fn eval_nodes(endpoint: Endpoint, eval: impl Fn(F128) -> F128) -> [F128; 4] {
    let first = match endpoint {
        Endpoint::Zero => 0,
        Endpoint::One => 1,
    };
    [first, 2, 3, 4].map(|node| eval(F128::from_raw(node)))
}

pub struct BatchedChildren {
    pub combined: [F128; 4],
    native: Vec<([F128; 4], usize)>,
}

impl BatchedChildren {
    pub fn native(&self) -> impl Iterator<Item = &[F128]> {
        self.native.iter().map(|(values, arity)| &values[..*arity])
    }
}

/// A normalized layer on columns, parent rows and slots, in that bind order.
/// Before the slot axis, each forest uses only its real coordinates. Once the
/// slot axis binds, the four child values must be folded before taking their
/// product at the next round node.
pub struct BatchedLayer<'p, L: BatchedTreeLayer> {
    forests: Vec<SlotLayer<L>>,
    batch: L::Batch,
    columns: &'p [F128],
    rows: &'p [F128],
    slots: &'p [F128],
    point: &'p [F128],
    bound: usize,
    slot_children: Vec<[F128; 4]>,
    native_children: Vec<([F128; 4], usize)>,
    interpolation: ProductRoundInterpolation,
}

impl<'p, L: BatchedTreeLayer> BatchedLayer<'p, L> {
    pub fn new<F: BatchedForestLayers<Layer = L>>(
        forests: &mut [BatchedForest<F>],
        point: &'p [F128],
        column_log: usize,
        parent_rows: usize,
        subtree_log: usize,
        previous: Option<L::Batch>,
    ) -> Result<Self, L::Error> {
        let (columns, rest) = point
            .split_at_checked(column_log)
            .ok_or(ProductTreeError::Bound)?;
        let (rows, slots) = rest
            .split_at_checked(parent_rows)
            .ok_or(ProductTreeError::Bound)?;
        if forests.is_empty()
            || 1usize
                .checked_shl(slots.len() as u32)
                .is_none_or(|capacity| capacity < forests.len())
        {
            return Err(ProductTreeError::Bound.into());
        }
        let forests = forests
            .iter_mut()
            .enumerate()
            .map(|(slot, forest)| {
                let weight = eq_index(&PointRef::low_to_high(slots), slot as u128);
                forest.start_layer(columns, rows, subtree_log, weight)
            })
            .collect::<Result<Vec<SlotLayer<L>>, _>>()?;
        let batch = L::batch(forests.iter().map(|forest| &forest.native), previous)?;
        Ok(Self {
            forests,
            batch,
            columns,
            rows,
            slots,
            point,
            bound: 0,
            slot_children: Vec::new(),
            native_children: Vec::new(),
            interpolation: ProductRoundInterpolation::new(2)?,
        })
    }

    pub fn advance(
        &mut self,
        bind: Option<F128>,
        claim: F128,
    ) -> Result<Option<Vec<F128>>, L::Error> {
        let endpoint = match LayerAdvance::checked(self.point, self.bound, bind)? {
            LayerAdvance::Empty => return Ok(None),
            LayerAdvance::First { endpoint } => endpoint,
            LayerAdvance::BindAndRound {
                challenge,
                endpoint,
            } => {
                self.bind(challenge);
                endpoint
            }
            LayerAdvance::Finish { challenge } => {
                self.bind(challenge);
                return Ok(None);
            }
        };
        let slot_start = self.columns.len() + self.rows.len();
        let evals = if let Some(slot_round) = self.bound.checked_sub(slot_start) {
            self.prepare_slots()?;
            self.slot_quotient(slot_round, endpoint)
        } else {
            let (column_log, bound) = (self.columns.len(), self.bound);
            self.run_steps(|forest| forest.request(column_log, bound))?;
            let mut evals = [ONE; 4];
            for forest in &self.forests {
                let correction = forest.quotient(self.columns, self.rows, self.bound, endpoint)?;
                for (eval, term) in evals.iter_mut().zip(correction) {
                    *eval += term;
                }
            }
            evals
        };
        Ok(Some(self.interpolation.coefficients(
            self.point[self.bound],
            claim,
            &evals,
        )?))
    }

    /// Takes every requested step in one batch and hands each reply back.
    fn run_steps(
        &mut self,
        mut request: impl FnMut(&mut SlotLayer<L>) -> Option<LayerStep>,
    ) -> Result<(), L::Error> {
        let mut chosen = Vec::new();
        let mut steps = Vec::new();
        for (index, forest) in self.forests.iter_mut().enumerate() {
            if let Some(step) = request(forest) {
                chosen.push((index, step));
                steps.push((&mut forest.native, step));
            }
        }
        if steps.is_empty() {
            return Ok(());
        }
        let replies = L::steps(&mut self.batch, steps)?;
        if replies.len() != chosen.len() {
            return Err(ProductTreeError::Bound.into());
        }
        for ((index, step), reply) in chosen.into_iter().zip(replies) {
            self.forests[index].reply(step, reply)?;
        }
        Ok(())
    }

    fn prepare_slots(&mut self) -> Result<(), L::Error> {
        self.run_steps(SlotLayer::children_request)?;
        // Slot order stays public; the missing suffix represents identity
        // tuples and never needs storage.
        for forest in self.forests.drain(..) {
            let children = forest.children()?;
            self.slot_children
                .push(padded_children(children, forest.high_row_mask));
            self.native_children.push((children, forest.arity));
        }
        Ok(())
    }

    fn slot_quotient(&self, round: usize, endpoint: Endpoint) -> [F128; 4] {
        let rest = PointRef::low_to_high(&self.slots[round + 1..]);
        let mut sums = [F128Accumulator::default(); 4];
        for (index, pair) in self.slot_children.chunks(2).enumerate() {
            let weight = eq_index(&rest, index as u128);
            let low = pair[0];
            let high = pair.get(1).copied().unwrap_or([ONE; 4]);
            let slopes = std::array::from_fn::<_, 4, _>(|i| high[i] + low[i]);
            let evals = recipe::product_four(&BinaryField, low, slopes, endpoint);
            for (sum, value) in sums.iter_mut().zip(evals) {
                sum.fmadd(weight, value + ONE);
            }
        }
        sums.map(|sum| sum.reduce() + ONE)
    }

    fn bind(&mut self, challenge: F128) {
        if self.bound < self.columns.len() + self.rows.len() {
            for forest in &mut self.forests {
                forest.bind(self.columns.len(), self.bound, challenge);
            }
        } else {
            let pairs = self.slot_children.len().div_ceil(2);
            for index in 0..pairs {
                let low = self.slot_children[2 * index];
                let high = self
                    .slot_children
                    .get(2 * index + 1)
                    .copied()
                    .unwrap_or([ONE; 4]);
                self.slot_children[index] = fold_row(low, high, challenge);
            }
            self.slot_children.truncate(pairs);
        }
        self.bound += 1;
    }

    /// The children of every forest, and the batch for the next batch layer.
    pub fn finish(mut self) -> Result<(BatchedChildren, L::Batch), L::Error> {
        if self.bound != self.point.len() {
            return Err(ProductTreeError::Bound.into());
        }
        self.prepare_slots()?;
        let [combined] = self.slot_children.as_slice() else {
            return Err(ProductTreeError::Bound.into());
        };
        Ok((
            BatchedChildren {
                combined: *combined,
                native: self.native_children,
            },
            self.batch,
        ))
    }
}

#[cfg(test)]
#[path = "batch_tests.rs"]
mod tests;
