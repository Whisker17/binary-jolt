use std::{error::Error as StdError, ffi::c_void};

use binary_jolt_verifier::bitz::plan::TreeShape;
use binary_jolt_verifier::points::equality_table;
use jolt_field::F128;

use crate::bitz::launch::BitzBitViewArgs;
use crate::device::launch::blocks_for;
use crate::device::schedule::SchedulePlan;
use crate::device::{DeviceTable, ProofContext, Shape, TableId};

use super::launch::{
    binary_jolt_launch_bitz_tree, binary_jolt_launch_bitz_tree_steps, StepBind, StepRound,
    TreeArgs, TreeOperation, TreeStep, TreeSteps, MAX_STEPS,
};
use super::workspace::{
    equality_offset, root_equality_split, BindKind, Geometry, LeafStripes, RoundGrid,
};
use super::BitzTreeError;

mod placed;
#[cfg(all(test, feature = "cuda"))]
mod tests;

pub(crate) use placed::{declare_batch, PlacedBanks, PlacedForestLayout};
#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) use placed::{writer_basis, BatchPlan, ForestLease};

type FieldTable = DeviceTable<F128>;
type Error = Box<dyn StdError + Send + Sync>;
#[cfg(all(test, feature = "cuda"))]
const ZERO: F128 = F128::from_raw(0);

fn address(table: &FieldTable) -> u64 {
    table.device().addr() as u64
}

fn disjoint(a: &FieldTable, b: &FieldTable) -> bool {
    let (first, last) = if address(a) <= address(b) {
        (a, b)
    } else {
        (b, a)
    };
    address(last) - address(first) >= (first.len() * size_of::<F128>()) as u64
}

fn bit_view(args: &mut TreeArgs, view: BitzBitViewArgs) {
    [args.p[1], args.p[5], args.p[6], args.p[7]] = view.p;
    args.bit_offset = view.bit_offset;
    args.rectangles = view.rectangles;
    args.compact = view.compact;
}

fn geometry(shape: TreeShape) -> Result<Vec<Geometry>, BitzTreeError> {
    let r = u32::from(shape.row_log());
    let c = u32::from(shape.column_log());
    let mut level = r;
    shape
        .layers_top_down()
        .map(|layer| {
            level -= layer.arity_log();
            Geometry::new(r, c, level, layer)
        })
        .collect()
}

#[derive(Debug)]
pub(crate) struct FoldedForestLayout {
    shape: TreeShape,
    bases: TableId<F128>,
    subsets: TableId<F128>,
    nodes: TableId<F128>,
    roots: TableId<F128>,
    root_partial: TableId<F128>,
    point: TableId<F128>,
    equality: TableId<F128>,
    bank: TableId<F128>,
    stripes: Option<(TableId<F128>, usize)>,
    sizes: [usize; 6],
}

impl FoldedForestLayout {
    pub(crate) fn declare(arena: &mut Shape, shape: TreeShape, live: u32) -> Result<Self, Error> {
        let layers = geometry(shape)?;
        let top = *layers.first().ok_or(BitzTreeError::Geometry)?;
        let (lo, hi) = root_equality_split(top.columns as u64).unwrap_or((0, top.columns as u64));
        let mut sizes = [
            1,
            top.dense(),
            (lo + hi) as usize,
            1,
            top.columns.div_ceil(2),
            blocks_for(top.columns as u64)? as usize,
        ];
        let mut stripe_fields = 0;
        for layer in layers {
            let subset = layer.subset().2;
            let patterns = layer.packed_rounds();
            sizes[0] = sizes[0].max(subset);
            let initial = if patterns.is_some() {
                subset
            } else {
                sizes[1] = sizes[1].max(layer.dense());
                layer.dense()
            };
            let resident = layer.resident(initial, patterns, true)?;
            // Packed layers start from subsets, so their second bind bank can
            // use the nodes reserved for dense layers.
            sizes[1] = sizes[1].max(resident.banks[1]);
            sizes[2] = sizes[2].max(resident.equality);
            sizes[3] = sizes[3].max(layer.layer.parent_vars());
            sizes[4] = sizes[4].max(resident.banks[0]);
            if let Some(stripes) = resident.stripes {
                stripe_fields = stripe_fields.max(stripes.fields() as usize);
            }
        }
        let mut table = |n: usize| arena.table(n.max(1), live..=live);
        Ok(Self {
            shape,
            bases: table(top.rows)?,
            subsets: table(sizes[0])?,
            nodes: table(sizes[1])?,
            roots: table(top.columns)?,
            root_partial: table(sizes[5])?,
            point: table(sizes[3])?,
            equality: table(sizes[2])?,
            bank: table(sizes[4])?,
            stripes: (stripe_fields != 0)
                .then(|| table(stripe_fields).map(|id| (id, stripe_fields)))
                .transpose()?,
            sizes,
        })
    }

    pub(crate) fn stage<'a>(
        &self,
        ctx: &'a ProofContext,
        view: BitzBitViewArgs,
        borrowed: &[&'a FieldTable],
        bases: &[F128],
        columns: &[F128],
        (roots, index): (&FieldTable, usize),
    ) -> Result<PendingRoot<'a>, Error> {
        let layers = geometry(self.shape)?;
        let top = *layers.first().ok_or(BitzTreeError::Geometry)?;
        if bases.len() != top.rows || columns.len() != self.shape.column_log() as usize {
            return Err(BitzTreeError::Geometry.into());
        }
        let reserve = |table, fields| ctx.reserve(table, fields);
        if index >= roots.len() {
            return Err(BitzTreeError::Geometry.into());
        }
        let forest = FoldedForest {
            ctx,
            view,
            borrowed: borrowed.to_vec(),
            layers,
            bases: DeviceTable::from_host(ctx, self.bases, bases)?,
            subsets: reserve(self.subsets, self.sizes[0])?,
            nodes: reserve(self.nodes, self.sizes[1])?,
            roots: reserve(self.roots, top.columns)?,
            equality: reserve(self.equality, self.sizes[2])?,
            bank: reserve(self.bank, self.sizes[4])?,
            stripes: self
                .stripes
                .map(|(id, fields)| reserve(id, fields))
                .transpose()?,
            point: self.point,
        };
        if let Some(stripes) = &forest.stripes {
            // A packed leaf can use either nodes or subsets as its second bind bank.
            if [&forest.nodes, &forest.subsets, &forest.bank]
                .into_iter()
                .any(|table| !disjoint(stripes, table))
            {
                return Err(BitzTreeError::Geometry.into());
            }
        }
        let (weights, inner) = if let Some((lo, _)) = root_equality_split(top.columns as u64) {
            let (lo_point, hi_point) = columns.split_at(lo.ilog2() as usize);
            let mut weights = equality_table(lo_point)?;
            weights.extend(equality_table(hi_point)?);
            (weights, lo)
        } else {
            (equality_table(columns)?, 0)
        };
        ctx.write_host(&forest.equality, &weights)?;
        let partial = reserve(self.root_partial, self.sizes[5])?;
        let layer = top.layer;
        let mut root = TreeArgs::new(
            layer,
            TreeOperation::Root,
            [
                top.columns as u64,
                inner,
                0,
                0,
                0,
                0,
                0,
                self.sizes[5] as u64,
            ],
            [0; 2],
        );
        root.p[0] = address(&forest.nodes);
        root.p[2] = address(&forest.equality);
        root.p[3] = address(&forest.roots);
        root.p[4] = address(&partial);
        let mut reduce = TreeArgs::new(
            layer,
            TreeOperation::RootReduce,
            [1, self.sizes[5] as u64, 0, 0, 0, 0, 0, 0],
            [0; 2],
        );
        reduce.p[0] = address(&partial);
        reduce.p[4] = address(roots) + (index * size_of::<F128>()) as u64;
        let setup = [forest.subset(top), forest.nodes(top), root, reduce];
        Ok(PendingRoot {
            forest,
            partial,
            setup,
        })
    }
}

pub(crate) struct PendingRoot<'a> {
    pub(crate) forest: FoldedForest<'a>,
    partial: FieldTable,
    pub(crate) setup: [TreeArgs; 4],
}

impl PendingRoot<'_> {
    pub(crate) fn inputs(&self) -> impl Iterator<Item = &FieldTable> + Clone {
        let forest = &self.forest;
        forest.borrowed.iter().copied().chain([
            &forest.bases,
            &forest.subsets,
            &forest.nodes,
            &forest.roots,
            &forest.equality,
            &self.partial,
        ])
    }
}

pub(crate) struct FoldedForest<'a> {
    ctx: &'a ProofContext,
    view: BitzBitViewArgs,
    borrowed: Vec<&'a FieldTable>,
    layers: Vec<Geometry>,
    bases: FieldTable,
    subsets: FieldTable,
    nodes: FieldTable,
    roots: FieldTable,
    equality: FieldTable,
    bank: FieldTable,
    stripes: Option<FieldTable>,
    point: TableId<F128>,
}

impl FoldedForest<'_> {
    fn subset(&self, geometry: Geometry) -> TreeArgs {
        let (width, blocks, _) = geometry.subset();
        let mut args = TreeArgs::new(
            geometry.layer,
            TreeOperation::Subsets,
            [blocks as u64, width as u64, 0, 0, 0, 0, 0, 0],
            [0; 2],
        );
        args.p[0] = address(&self.bases);
        args.p[4] = address(&self.subsets);
        args
    }

    fn nodes(&self, geometry: Geometry) -> TreeArgs {
        let mut args = TreeArgs::new(
            geometry.layer,
            TreeOperation::Nodes,
            [
                geometry.dense() as u64,
                geometry.rows as u64,
                geometry.columns as u64,
                u64::from(geometry.level),
                0,
                0,
                0,
                0,
            ],
            [0; 2],
        );
        args.p[0] = address(&self.subsets);
        args.p[4] = address(&self.nodes);
        bit_view(&mut args, self.view);
        args
    }

    pub(crate) fn layer(
        &self,
        local_layer: Option<usize>,
        columns: &[F128],
        rows: &[F128],
    ) -> Result<NativeLayer<'_>, Error> {
        let geometry = *self
            .layers
            .get(local_layer.unwrap_or(0))
            .ok_or(BitzTreeError::Geometry)?;
        let virtual_root = local_layer.is_none();
        let vars = geometry.layer.parent_vars();
        let high = vars
            .checked_sub(columns.len())
            .ok_or(BitzTreeError::Geometry)?;
        let rows = rows.get(..high).ok_or(BitzTreeError::Geometry)?;
        let point: Vec<_> = columns.iter().chain(rows).copied().collect();
        let patterns = (!virtual_root).then(|| geometry.packed_rounds()).flatten();
        let mut setup = Vec::with_capacity(3);
        let (values, initial) = if virtual_root {
            (&self.roots, self.roots.len())
        } else if patterns.is_some() {
            setup.push(self.subset(geometry));
            (&self.subsets, geometry.subset().2)
        } else {
            setup.extend([self.subset(geometry), self.nodes(geometry)]);
            (&self.nodes, geometry.dense())
        };
        let sizes = geometry.resident(initial, patterns, !virtual_root)?;
        let banks = [&self.bank, if sizes.reuse { values } else { &self.nodes }];
        if initial > values.len()
            || sizes
                .banks
                .into_iter()
                .zip(banks)
                .any(|(fields, bank)| fields > bank.len())
        {
            return Err(BitzTreeError::Geometry.into());
        }
        let stripes = if let Some(layout) = sizes.stripes {
            let stripes = self
                .stripes
                .as_ref()
                .filter(|stripes| layout.fields() <= stripes.len() as u64)
                .ok_or(BitzTreeError::Geometry)?;
            let mut args = TreeArgs::new(
                geometry.layer,
                TreeOperation::Stripes,
                [
                    layout.words,
                    geometry.rows as u64,
                    geometry.columns as u64,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
                [0; 2],
            );
            bit_view(&mut args, self.view);
            args.p[4] = address(stripes);
            setup.push(args);
            Some(stripes)
        } else {
            None
        };
        let source = if point.is_empty() {
            None
        } else {
            let source = DeviceTable::from_host(self.ctx, self.point, &point)?;
            let mut args = TreeArgs::new(
                geometry.layer,
                TreeOperation::Equality,
                [sizes.equality as u64, point.len() as u64, 0, 0, 0, 0, 0, 0],
                [0; 2],
            );
            args.p[0] = address(&source);
            args.p[4] = address(&self.equality);
            setup.push(args);
            Some(source)
        };
        Ok(NativeLayer {
            geometry,
            point,
            values,
            virtual_root,
            patterns,
            stripes,
            source,
            setup,
            banks,
            forest: self,
            current: initial,
            bound: 0,
            finished: false,
            dense_shift: 0,
        })
    }
}

pub(crate) struct NativeLayer<'a> {
    forest: &'a FoldedForest<'a>,
    geometry: Geometry,
    pub(crate) point: Vec<F128>,
    values: &'a FieldTable,
    banks: [&'a FieldTable; 2],
    virtual_root: bool,
    patterns: Option<usize>,
    stripes: Option<&'a FieldTable>,
    source: Option<FieldTable>,
    pub(crate) setup: Vec<TreeArgs>,
    current: usize,
    bound: usize,
    finished: bool,
    dense_shift: usize,
}

impl NativeLayer<'_> {
    pub(crate) fn arity(&self) -> usize {
        if self.virtual_root {
            1
        } else {
            self.geometry.layer.arity()
        }
    }

    pub(crate) fn inputs(&self) -> impl Iterator<Item = &FieldTable> + Clone {
        let forest = self.forest;
        forest
            .borrowed
            .iter()
            .copied()
            .chain([
                &forest.bases,
                &forest.nodes,
                &forest.subsets,
                &forest.roots,
                &forest.equality,
                &forest.bank,
            ])
            .chain(self.stripes)
            .chain(&self.source)
    }

    /// Plans one native step. A graph supplies the past challenge slot.
    pub(crate) fn step(
        &mut self,
        has_bind: bool,
        children: bool,
        slot: u32,
    ) -> Result<TreeStep, BitzTreeError> {
        let old_bound = self.bound;
        let bound = old_bound + usize::from(has_bind);
        let vars = self.point.len();
        if self.finished || bound > vars || children != (bound == vars) {
            return Err(BitzTreeError::Bound);
        }
        let mut current = self.current;
        let mut patterns = self.patterns;
        let mut bind = StepBind::None;
        let mut output_addr = 0;
        let mut written = 0;
        let mut next_shift = self.dense_shift;
        let mut next_values = self.values;
        if has_bind {
            let next = self
                .geometry
                .bind_transition(old_bound, self.current, self.patterns)?;
            bind = match next.kind {
                BindKind::Pattern => StepBind::Pattern,
                BindKind::Materialize => StepBind::Materialize,
                BindKind::Dense => StepBind::Dense,
            };
            if !children {
                if bind == StepBind::Dense && (!self.virtual_root || old_bound != 0) {
                    next_shift += 1;
                } else {
                    next_shift = 0;
                    next_values = self.banks[old_bound % 2];
                    output_addr = address(next_values);
                    written = next.output as u64;
                }
            }
            current = next.output;
            patterns = next.patterns;
        }
        let (rows, level) = if self.virtual_root {
            (1, 0)
        } else {
            (self.geometry.rows as u64, u64::from(self.geometry.level))
        };
        let columns = self.geometry.columns as u64;
        let packed = patterns.is_some();
        let (round, n, equality, coordinate_slot) = if children {
            if packed {
                return Err(BitzTreeError::Bound);
            }
            (
                StepRound::Children,
                [1, rows, columns, level, bound as u64, 0, 0, 1],
                0,
                0,
            )
        } else {
            let (inner, grid) = self.geometry.round(bound, packed)?;
            let (round, tiles) = match (&grid, packed) {
                (RoundGrid::BucketTiles(tiles), _) => (StepRound::Buckets, *tiles),
                (_, true) => (StepRound::Packed, 0),
                _ => (StepRound::Dense, 0),
            };
            let pos = equality_offset(vars, bound).ok_or(BitzTreeError::Geometry)?;
            let source = self
                .source
                .as_ref()
                .filter(|point| bound < point.len())
                .ok_or(BitzTreeError::Bound)?;
            (
                round,
                [
                    1u64 << (vars - bound - 1),
                    rows,
                    columns,
                    level,
                    bound as u64,
                    tiles,
                    inner as u64,
                    grid.blocks(),
                ],
                pos as u64,
                address(source) + (bound * size_of::<F128>()) as u64,
            )
        };
        let mut args = TreeArgs::new(self.geometry.layer, TreeOperation::Round, n, [0; 2]);
        args.p[0] = address(self.values);
        if !children {
            args.p[2] = address(&self.forest.equality);
            args.p[3] = output_addr;
        }
        if packed || bind == StepBind::Materialize {
            if let Some(stripes) = self.stripes.filter(|_| bound != 0 && !children) {
                args.p[1] = address(stripes);
                args.compact = LeafStripes::VIEW;
                args.bit_offset = LeafStripes::COLUMN_LOG;
            } else {
                bit_view(&mut args, self.forest.view);
            }
        }
        if self.virtual_root {
            args = args.single_lane();
        }
        let descriptor = TreeStep {
            args,
            rho: [0; 2],
            equality,
            written,
            dense_shift: self.dense_shift as u64,
            bind,
            round,
            first_block: 0,
            slot,
            rho_slot: 0,
            coordinate_slot,
        };
        self.finished = children;
        self.current = current;
        self.bound = bound;
        self.patterns = patterns;
        self.values = next_values;
        self.dense_shift = next_shift;
        Ok(descriptor)
    }
}

#[expect(
    unsafe_code,
    reason = "tree setup kernels borrow the arena tables on the proof stream"
)]
pub(crate) fn enqueue_setup<'a>(
    stream: *mut c_void,
    setup: impl Iterator<Item = &'a TreeArgs>,
) -> i32 {
    for args in setup {
        // SAFETY: caller checks geometry and includes each table the kernel addresses.
        let status = SchedulePlan::bitz_launch("binary_jolt_launch_bitz_tree", || unsafe {
            binary_jolt_launch_bitz_tree(stream, args)
        });
        if status != 0 {
            return status;
        }
    }
    0
}

/// A packed bind consumes rho. Its evaluation reads the new bank and
/// consumes only the current coordinate, including a zero coordinate.
fn native_passes(step: TreeStep) -> Result<(Option<TreeStep>, TreeStep), BitzTreeError> {
    if !step.packed_pattern() {
        return Ok((None, step));
    }
    if step.args.p[3] == 0 || step.args.p[0] == step.args.p[3] {
        return Err(BitzTreeError::Geometry);
    }
    let mut bind = step;
    bind.args.n[7] = u64::from(blocks_for(step.written)?);
    bind.coordinate_slot = 0;
    let mut round = step;
    round.bind = StepBind::None;
    round.args.p[0] = step.args.p[3];
    round.args.p[3] = 0;
    round.written = 0;
    round.rho = [0; 2];
    round.rho_slot = 0;
    Ok((Some(bind), round))
}

#[expect(
    unsafe_code,
    reason = "tree round kernels borrow graph-owned tables and draw slots"
)]
pub(crate) fn enqueue(
    stream: *mut c_void,
    steps: &[TreeStep],
    replies: u64,
    cleared: u64,
    capacity: u32,
) -> i32 {
    let mut pattern = Vec::new();
    let mut rounds = Vec::with_capacity(steps.len());
    for &step in steps {
        let Ok((bind, round)) = native_passes(step) else {
            return 1; // cudaErrorInvalidValue
        };
        pattern.extend(bind);
        rounds.push(round);
    }
    for (binds, descriptors) in [(true, pattern), (false, rounds)] {
        for chunk in descriptors.chunks(MAX_STEPS) {
            let mut args = Box::new(TreeSteps {
                replies,
                cleared,
                capacity,
                count: chunk.len() as u32,
                blocks: 0,
                binds: u32::from(binds),
                steps: [chunk[0]; MAX_STEPS],
            });
            for (out, step) in args.steps.iter_mut().zip(chunk) {
                *out = *step;
                out.first_block = args.blocks;
                args.blocks += out.args.n[7] as u32;
            }
            // SAFETY: every pointer comes from an active graph table or its draw slot.
            let status =
                SchedulePlan::bitz_launch("binary_jolt_launch_bitz_tree_steps", || unsafe {
                    binary_jolt_launch_bitz_tree_steps(stream, args.as_ref())
                });
            if status != 0 {
                return status;
            }
        }
    }
    0
}

#[cfg(test)]
mod handoff {
    use super::*;
    use binary_jolt_verifier::bitz::plan::Levels;

    // keep: (e) a packed bind cannot overwrite its input before the round reads it.
    #[test]
    fn packed_step_rejects_aliases() -> Result<(), Error> {
        let levels = Levels::try_from((24, vec![8]))?;
        let shape = levels.first().ok_or(BitzTreeError::Geometry)?.left();
        let leaf = geometry(shape)?.pop().ok_or(BitzTreeError::Geometry)?;
        let mut args = TreeArgs::new(leaf.layer, TreeOperation::Round, [0; 8], [0; 2]);
        args.p[0] = 16;
        args.p[3] = 16;
        let step = TreeStep {
            args,
            rho: [7, 13],
            equality: 0,
            written: 257,
            dense_shift: 0,
            bind: StepBind::Pattern,
            round: StepRound::Packed,
            first_block: 0,
            slot: 4,
            rho_slot: 48,
            coordinate_slot: 64,
        };
        assert!(native_passes(step).is_err());
        Ok(())
    }
}
