use binary_jolt_kernels::product_tree::{pattern_rounds, TABLE_LOG};
use binary_jolt_prover::bitz::piop::logical_words;
use binary_jolt_verifier::bitz::exponent::batch::{Batch, ARITY};
use binary_jolt_verifier::bitz::exponent::claims::{
    planned_claim_tables, schedule_equation_count, ClaimKind,
};
use binary_jolt_verifier::bitz::piop::{ClassKind, IntegerLayout};
use binary_jolt_verifier::bitz::plan::Levels;

use crate::backend::bitz::tree::batch::{FOREST_STATE_FIELDS, GLOBAL_STATE_FIELDS, MATRIX_FIELDS};
use crate::device::launch::THREADS;
use crate::device::PlanError;

use super::*;

const IDENTITY: u64 = 0;
const EXPLICIT: u64 = 1;

// Match bjc_intervals::Span. A recipe above one is unique to a P1 slice and
// can only span whole columns with the same row phase.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Span {
    first: u64,
    end: u64,
    base: u64,
    recipe: u64,
}

#[derive(Clone, Debug, Default)]
struct Intervals {
    spans: Vec<Span>,
    work: u64,
    representatives: u64,
}

fn power(log: usize) -> Result<u64, BitzTreeError> {
    1u64.checked_shl(u32::try_from(log).map_err(|_| BitzTreeError::Geometry)?)
        .filter(|&n| n <= 1 << 48)
        .ok_or(BitzTreeError::Geometry)
}

fn dummy_nonzero(kind: ClassKind, first: u64, width: u64) -> bool {
    let end = (first + width).min(u64::from(kind.logical_bits()));
    let any =
        |words: &[u64]| (first..end).any(|bit| words[bit as usize / 64] >> (bit % 64) & 1 != 0);
    match kind {
        ClassKind::Bigint(class) => any(class.dummy().logical_words()),
        ClassKind::M(opcode) => any(&logical_words(opcode.class(), &opcode.dummy())),
    }
}

impl Intervals {
    fn end(&self) -> u64 {
        self.spans.last().map_or(0, |span| span.end)
    }

    fn append(&mut self, end: u64, recipe: u64) -> Result<(), BitzTreeError> {
        let first = self.end();
        if end < first || end > 1 << 48 {
            return Err(BitzTreeError::Geometry);
        }
        if end == first {
            return Ok(());
        }
        if let Some(last) = self.spans.last_mut().filter(|last| last.recipe == recipe) {
            last.end = end;
        } else {
            self.spans.push(Span {
                first,
                end,
                base: self.work,
                recipe,
            });
            if recipe > EXPLICIT {
                self.representatives += 1;
                self.work += 1;
            }
        }
        if recipe == EXPLICIT {
            self.work += end - first;
        }
        Ok(())
    }

    fn records(layout: &IntegerLayout, rows: u64) -> Result<Self, BitzTreeError> {
        let mut bits = Self::default();
        if let Some(log_width) = layout.shared_width() {
            let width = power(log_width)?;
            for (_, block) in layout.shared_record_ranges() {
                let end = block
                    .offset
                    .checked_add(block.records)
                    .and_then(|n| n.checked_mul(width))
                    .ok_or(BitzTreeError::Geometry)?;
                bits.append(end, EXPLICIT)?;
            }
        } else {
            for (index, rect) in layout.rectangles().iter().enumerate() {
                let block = layout
                    .blocks()
                    .get(rect.block)
                    .ok_or(BitzTreeError::Geometry)?;
                let width = power(rect.log_width)?;
                let size = power(rect.log_size)?;
                bits.append(rect.offset, IDENTITY)?;
                let end = rect.offset + size;
                let live = rect.offset + width * block.records;
                bits.append(live, EXPLICIT)?;
                if end > live {
                    let recipe = if !dummy_nonzero(block.kind, u64::from(rect.first_bit), width) {
                        IDENTITY
                    } else if !rows.is_multiple_of(width) {
                        EXPLICIT
                    } else {
                        index as u64 + 2
                    };
                    bits.append(end, recipe)?;
                }
            }
        }
        if bits.work == 0 {
            return Err(BitzTreeError::Geometry);
        }
        bits.append(power(layout.log_bits())?, IDENTITY)?;
        bits.group(rows)
    }

    fn group(&self, width: u64) -> Result<Self, BitzTreeError> {
        if !width.is_power_of_two() || !self.end().is_multiple_of(width) {
            return Err(BitzTreeError::Geometry);
        }
        let mut next = Self::default();
        for span in &self.spans {
            let lo = span.first.div_ceil(width);
            let hi = span.end / width;
            if lo < hi {
                next.append(lo, EXPLICIT)?;
                next.append(hi, span.recipe)?;
            }
        }
        next.append(self.end() / width, EXPLICIT)?;
        Ok(next)
    }

    fn partials(&self, rows: u64) -> Result<Self, BitzTreeError> {
        let mut bits = Self::default();
        for span in &self.spans {
            // The next level reads the packed u128 sum, including its high zeros.
            let recipe = if rows < 128 && span.recipe > EXPLICIT {
                EXPLICIT
            } else {
                span.recipe
            };
            bits.append(
                span.end.checked_mul(128).ok_or(BitzTreeError::Geometry)?,
                recipe,
            )?;
        }
        bits.group(rows)
    }

    fn dimensions(&self) -> [usize; 3] {
        [
            self.work as usize,
            self.representatives as usize,
            self.spans.len(),
        ]
    }

    fn generations(&self) -> Result<Vec<[usize; 3]>, BitzTreeError> {
        let mut out = vec![self.dimensions()];
        if self.end() > 1 {
            let mut next = self.group(2)?;
            loop {
                out.push(next.dimensions());
                if next.end() == 1 {
                    break;
                }
                next = next.group(2)?;
            }
        }
        Ok(out)
    }
}

fn forest_sizes(
    shape: TreeShape,
    columns: &Intervals,
    generations: &[[usize; 3]],
) -> Result<[usize; 15], Error> {
    let layers = geometry(shape)?;
    let top = *layers.first().ok_or(BitzTreeError::Geometry)?;
    if top.columns as u64 != columns.end() || !columns.end().is_power_of_two() {
        return Err(BitzTreeError::Geometry.into());
    }
    let (lo, hi) = root_equality_split(columns.end()).unwrap_or((0, columns.end()));
    let initial = generations.first().ok_or(BitzTreeError::Geometry)?[0];
    let mut banks = [top.layer.arity() * initial, 0];
    let mut patterns = [0; 2];
    let mut stripes = 0;
    let mut stripe_map = 0;
    let mut jobs = initial.max(1);
    let mut equality = (lo + hi) as usize;
    let mut point = 0;
    let pairs = generations.iter().skip(1).map(|g| g[0]).max().unwrap_or(1);
    for layer in layers {
        let vars = layer.layer.parent_vars();
        point = point.max(vars);
        equality = equality.max(equality_offset(vars, vars).ok_or(BitzTreeError::Geometry)?);
        let rounds = layer.packed_rounds();
        if layer.stripes(rounds).is_some() {
            let tiles = columns.group(1 << LeafStripes::COLUMN_LOG)?;
            stripes = (layer.rows * tiles.work as usize).div_ceil(8);
            stripe_map = 2 * tiles.spans.len();
        }
        let first = rounds.unwrap_or_default();
        let children = layer.rows >> layer.level;
        // A separate partial per quartic component and active CTA. At the
        // first contribution the column runs have already been paired.
        let groups = children / layer.layer.arity();
        jobs = jobs.max(groups.checked_mul(pairs).ok_or(BitzTreeError::Geometry)?);
        patterns[0] = patterns[0].max(layer.subset().2);
        for bound in 1..first {
            let entries = power((1usize << layer.level) << bound)?;
            patterns[bound % 2] = patterns[bound % 2].max(children * entries as usize);
        }
        for (k, &[work, _, _]) in generations.iter().enumerate().skip(first) {
            let bank = (k - first) % 2;
            let fields = children.checked_mul(work).ok_or(BitzTreeError::Geometry)?;
            banks[bank] = banks[bank].max(fields);
            if k + 1 == generations.len() && children > layer.layer.arity() {
                banks[1 - bank] = banks[1 - bank].max(fields / 2);
            }
        }
    }
    // Virtual roots are read-only until their first bind.
    for (k, &[work, _, _]) in generations.iter().enumerate().skip(1) {
        banks[(k - 1) % 2] = banks[(k - 1) % 2].max(work);
    }
    let maps = generations
        .iter()
        .map(|g| g[2])
        .max()
        .ok_or(BitzTreeError::Geometry)?;
    Ok([
        banks[0],
        banks[1],
        patterns[0],
        patterns[1],
        top.rows,
        initial,
        4 * blocks_for(jobs as u64)? as usize,
        point,
        equality,
        stripes,
        2 * maps,
        2 * maps,
        2 * columns.spans.len(),
        2 * generations.len(),
        stripe_map,
    ])
}

fn forest_blocks(fields: &[usize; 15]) -> Result<u32, Error> {
    let jobs = [
        fields[0],
        fields[1],
        fields[2],
        fields[3],
        fields[4],
        fields[9] * 2,
        fields[6] / 4 * THREADS as usize,
    ]
    .into_iter()
    .max()
    .ok_or(BitzTreeError::Geometry)?;
    Ok(blocks_for(jobs as u64)?)
}

fn declare_fields<const N: usize>(
    arena: &mut Shape,
    live: u32,
    sizes: [usize; N],
) -> Result<[TableId<F128>; N], PlanError> {
    let mut tables = Vec::with_capacity(N);
    for size in sizes {
        tables.push(arena.table(size.max(1), live..=live)?);
    }
    tables.try_into().map_err(|_| PlanError::Overflow)
}

#[cfg(any(feature = "cuda", all(test, feature = "test-utils")))]
pub(crate) fn writer_basis() -> Result<Vec<F128>, Error> {
    use crate::backend::bitz::tree::batch::interpolation;

    let mut basis = Vec::with_capacity(6 * MATRIX_FIELDS);
    for arity in [1, 2, 4] {
        for x in [0, 1] {
            basis.extend(interpolation(arity, F128::from_raw(x))?);
        }
    }
    Ok(basis)
}

pub(crate) fn declare_batch(
    arena: &mut Shape,
    live: u32,
    schedule: Batch<'_>,
) -> Result<([TableId<F128>; 7], [usize; 7]), PlanError> {
    let count = schedule.forest_count().max(1);
    let stages = schedule
        .layers()
        .last()
        .map_or(1, |layer| layer.parent_vars() + 1);
    let metadata = 2 * count * stages;
    let matrices = (MATRIX_FIELDS * (count + 1) + count) * stages;
    let states = FOREST_STATE_FIELDS * count;
    let slots = ARITY * count;
    let global = GLOBAL_STATE_FIELDS;
    let sizes = [metadata, matrices, states, global, slots, slots, slots];
    Ok((declare_fields(arena, live, sizes)?, sizes))
}

#[derive(Debug)]
struct PlacedForest {
    initial: Intervals,
    generations: Vec<[usize; 3]>,
    fields: [usize; 15],
    tables: [TableId<F128>; 15],
}

impl PlacedForest {
    fn validate(&self, plan: u64) -> Result<(), BitzTreeError> {
        let end = self.initial.end();
        if !end.is_power_of_two()
            || self.generations.first() != Some(&self.initial.dimensions())
            || self.generations.len() != end.ilog2() as usize + 1
            || self.tables.iter().any(|table| table.plan != plan)
            || self.tables[0] == self.tables[1]
            || self.tables[10] == self.tables[11]
        {
            return Err(BitzTreeError::Geometry);
        }
        for (k, &[jobs, reps, runs]) in self.generations.iter().enumerate() {
            if jobs > (end as usize >> k)
                || reps > jobs
                || reps > runs
                || 2 * runs > self.fields[10 + k % 2]
            {
                return Err(BitzTreeError::Geometry);
            }
        }
        Ok(())
    }
}

// Immutable verifier schedule staged with the leases. Matches bjc_tree::BatchPlan.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
struct BatchShape {
    columns: u32,
    rows: u32,
    leaf: u32,
    parity: u32,
    table: u32,
    children: [[u32; 3]; 6],
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(crate) struct BatchPlan {
    forests: u32,
    columns: u32,
    slot_log: u32,
    layers: u32,
    equations: u32,
    axes: [u32; 6],
    shapes: [BatchShape; 16],
    claims: [[u32; 2]; 23],
    table_log: u32,
}

impl BatchPlan {
    fn new(levels: &Levels) -> Result<Self, BitzTreeError> {
        let batch = Batch::new(levels);
        let layers = batch.layers().len();
        let claims = planned_claim_tables(levels);
        let mut plan = Self {
            table_log: TABLE_LOG,
            ..Self::default()
        };
        if layers == 0
            || batch.column_log() + batch.row_log() + batch.slot_log() > 37
            || batch.forest_count() > plan.shapes.len()
            || layers > plan.axes.len()
            || claims.len() > plan.claims.len()
            || claims.len() as u64 != schedule_equation_count(levels.len() as u8)
        {
            return Err(BitzTreeError::Geometry);
        }
        plan.forests = batch.forest_count() as u32;
        plan.columns = batch.column_log() as u32;
        plan.slot_log = batch.slot_log() as u32;
        plan.layers = layers as u32;
        plan.equations = claims.len() as u32;
        for (axis, layer) in plan.axes.iter_mut().zip(batch.layers()) {
            *axis = (layer.parent_vars() - batch.slot_log()) as u32;
        }
        let mut shapes = plan.shapes.iter_mut().zip(batch.forest_shapes());
        for (i, claim) in claims.iter().enumerate() {
            // The resident kernel checks each leaf against its scheduled level and role.
            let role = match claim.kind {
                ClaimKind::LeftLeaf => 0,
                ClaimKind::RightLeaf => 1,
                ClaimKind::Parity => 2,
            };
            plan.claims[i] = [claim.level as u32, role];
            if claim.kind == ClaimKind::Parity {
                continue;
            }
            let (shape, tree) = shapes.next().ok_or(BitzTreeError::Geometry)?;
            shape.columns = tree.column_log().into();
            shape.rows = tree.row_log().into();
            shape.leaf = i as u32;
            shape.parity = claims
                .iter()
                .position(|c| c.kind == ClaimKind::Parity && c.level == claim.level)
                .ok_or(BitzTreeError::Geometry)? as u32;
            shape.table = *claim.tables.first().ok_or(BitzTreeError::Geometry)? as u32;
            // Align at the leaves. Virtual layers have no child bits and arity one.
            let mut bits = shape.rows;
            let logs = tree
                .arity_logs_bottom_up()
                .into_iter()
                .chain(std::iter::repeat(0));
            for (child, log) in shape.children[..layers].iter_mut().rev().zip(logs) {
                let packed = if log == 0 {
                    1
                } else {
                    pattern_rounds(shape.rows - bits, shape.columns) as u32
                };
                *child = [bits, 1 << log, packed];
                bits -= log;
            }
        }
        if shapes.next().is_some() {
            return Err(BitzTreeError::Geometry);
        }
        Ok(plan)
    }
}

#[derive(Debug)]
pub(crate) struct PlacedForestLayout {
    schedule: BatchPlan,
    forests: Vec<PlacedForest>,
    batch: [TableId<F128>; 7],
    batch_fields: [usize; 7],
}

// Matches bjc_tree::ForestLease. Extents are in F128 elements, including
// the packed stripe words and the 32-byte run and generation descriptors.
#[repr(C)]
pub(crate) struct ForestLease {
    addresses: [u64; 15],
    fields: [u64; 15],
}

pub(crate) struct PlacedBanks {
    pub(crate) schedule: BatchPlan,
    pub(crate) leases: Vec<ForestLease>,
    pub(crate) max_blocks: u32,
    pub(crate) forests: Vec<[FieldTable; 15]>,
    pub(crate) batch: [FieldTable; 7],
    // The shared writer stages these immutable descriptors once at graph setup.
    pub(crate) descriptors: Vec<[Vec<F128>; 2]>,
}

impl PlacedForestLayout {
    pub(crate) fn declare(
        arena: &mut Shape,
        integer: &IntegerLayout,
        levels: &Levels,
        live: u32,
    ) -> Result<Self, Error> {
        let schedule = BatchPlan::new(levels)?;
        let mut forests = Vec::with_capacity(schedule.forests as usize);
        let first = levels.first().ok_or(BitzTreeError::Geometry)?;
        let mut columns = Intervals::records(integer, first.rows() as u64)?;
        for (index, level) in levels.as_slice().iter().enumerate() {
            if index != 0 {
                columns = columns.partials(level.rows() as u64)?;
            }
            let generations = columns.generations()?;
            for shape in std::iter::once(level.left()).chain(level.right()) {
                let fields = forest_sizes(shape, &columns, &generations)?;
                forests.push(PlacedForest {
                    initial: columns.clone(),
                    generations: generations.clone(),
                    fields,
                    tables: declare_fields(arena, live, fields)?,
                });
            }
        }
        let (batch, batch_fields) = declare_batch(arena, live, Batch::new(levels))?;
        Ok(Self {
            schedule,
            forests,
            batch,
            batch_fields,
        })
    }

    pub(crate) fn bind(&self, ctx: &ProofContext) -> Result<PlacedBanks, Error> {
        fn reserve<const N: usize>(
            ctx: &ProofContext,
            ids: [TableId<F128>; N],
            sizes: [usize; N],
        ) -> Result<[FieldTable; N], Error> {
            let mut tables = Vec::with_capacity(N);
            for (id, n) in ids.into_iter().zip(sizes) {
                tables.push(ctx.reserve(id, n.max(1))?);
            }
            tables
                .try_into()
                .map_err(|_| BitzTreeError::Geometry.into())
        }
        let pair = |lo: u64, hi: u64| F128::from_raw(u128::from(lo) | u128::from(hi) << 64);
        let mut banks = PlacedBanks {
            schedule: self.schedule,
            leases: Vec::with_capacity(self.forests.len()),
            max_blocks: 1,
            forests: Vec::with_capacity(self.forests.len()),
            batch: reserve(ctx, self.batch, self.batch_fields)?,
            descriptors: Vec::with_capacity(self.forests.len()),
        };
        if banks.schedule.forests as usize != self.forests.len() {
            return Err(BitzTreeError::Geometry.into());
        }
        for forest in &self.forests {
            forest.validate(self.batch[0].plan)?;
            let tables = reserve(ctx, forest.tables, forest.fields)?;
            let spans = forest
                .initial
                .spans
                .iter()
                .flat_map(|s| [pair(s.first, s.end), pair(s.base, s.recipe)])
                .collect::<Vec<_>>();
            let generations = forest
                .generations
                .iter()
                .flat_map(|&[work, reps, n]| [pair(work as u64, reps as u64), pair(n as u64, 0)])
                .collect::<Vec<_>>();
            if tables[12].len() != spans.len() || tables[13].len() != generations.len() {
                return Err(BitzTreeError::Geometry.into());
            }
            banks.max_blocks = banks.max_blocks.max(forest_blocks(&forest.fields)?);
            banks.leases.push(ForestLease {
                addresses: std::array::from_fn(|i| address(&tables[i])),
                fields: forest.fields.map(|n| n as u64),
            });
            banks.descriptors.push([spans, generations]);
            banks.forests.push(tables);
        }
        Ok(banks)
    }

    pub(crate) fn forest_count(&self) -> usize {
        self.forests.len()
    }
}

#[cfg(test)]
mod intervals {
    use super::*;
    use binary_jolt_arith::integer::bigint::WideViewKind;
    use binary_jolt_verifier::bitz::plan::{IntegerClass, BIGINT_CLASSES};

    // keep: (b) preserve deferred row replies and the no-native-reply slot suffix.
    #[cfg(all(feature = "cuda", feature = "test-utils"))]
    #[test]
    #[ignore = "requires a CUDA device"]
    #[expect(unsafe_code, reason = "the fixture borrows one checked, zeroed arena")]
    fn native_bitz_resident_slot_suffix() -> Result<(), Error> {
        use crate::device::{Device, BITZ_FRONT};

        unsafe extern "C" {
            fn binary_jolt_bitz_slot_suffix_test(
                stream: *mut c_void,
                arena: *mut c_void,
                plan: *const BatchPlan,
            ) -> i32;
        }

        let mut shape = Shape::new(8, 1, Vec::new());
        let slot = shape.table(4096, BITZ_FRONT..=BITZ_FRONT)?;
        let device = Device::new(0, &shape)?;
        let ctx = device.begin()?;
        let zeroed = vec![ZERO; 4096];
        let arena = DeviceTable::from_host(&ctx, slot, &zeroed)?;
        let plan = BatchPlan::new(&Levels::try_from((9, vec![8, 7]))?)?;
        ctx.launch(
            "BitZ paired rows and slot suffix",
            std::iter::once(&arena),
            |stream| {
                // SAFETY: CUDA copies the plan at launch. The 4096 zeroed fields stay leased through readback.
                unsafe {
                    binary_jolt_bitz_slot_suffix_test(
                        stream,
                        address(&arena) as *mut c_void,
                        &raw const plan,
                    )
                }
            },
        )?;
        assert_eq!(arena.to_host()?.first(), Some(&F128::from_raw(1)));
        Ok(())
    }

    // keep: (b) sparse recipes must retain partial counts and reject malformed leases.
    #[test]
    fn sparse_leaf_banks_and_partial_recipes() -> Result<(), Error> {
        let oversize = Levels::try_from((34, vec![12, 12, 12, 12, 12, 9]))?;
        assert!(matches!(
            BatchPlan::new(&oversize),
            Err(BitzTreeError::Geometry)
        ));
        let mut cols = Intervals::default();
        cols.append(3, EXPLICIT)?;
        cols.append(1 << 20, 2)?;
        cols.append(1 << 21, IDENTITY)?;
        assert_eq!(cols.partials(2048)?.work, 2);
        assert_eq!(cols.partials(64)?.work, 1 << 21);
        assert!(cols.group(3).is_err());
        assert!(cols.append(1, IDENTITY).is_err());
        for ordinal in 0..BIGINT_CLASSES {
            let class = IntegerClass::bigint_arithmetic(ordinal).ok_or(BitzTreeError::Geometry)?;
            let kind = ClassKind::Bigint(class);
            // Both 0 * 0 and inverse(1) have nonzero slack and zero quotient.
            // A rectangle may cover just one of those views.
            assert!(dummy_nonzero(kind, 0, kind.logical_bits().into()));
            let inverse = !class
                .views()
                .iter()
                .any(|view| view.kind == WideViewKind::A);
            let mut dummies = [0, 0];
            for view in class.views() {
                let present = dummy_nonzero(kind, view.offset.into(), view.width.into());
                let expected = match view.kind {
                    WideViewKind::Slack => true,
                    WideViewKind::B | WideViewKind::C => inverse,
                    WideViewKind::A | WideViewKind::Quotient => false,
                };
                assert_eq!(present, expected, "class {ordinal}, {view:?}");
                dummies[usize::from(present)] += 1;
            }
            assert!(dummies.into_iter().all(|count| count > 0));
            assert!(!dummy_nonzero(kind, kind.logical_bits().into(), 1));
        }
        let layout = IntegerLayout::new_bigint(257)?;
        let levels = Levels::try_from((layout.log_bits() as u8, vec![11, 10]))?;
        let mut shape = Shape::new(10, 1, Vec::new());
        let mut plan = PlacedForestLayout::declare(&mut shape, &layout, &levels, 0)?;
        #[cfg(all(feature = "test-utils", not(feature = "cuda")))]
        let check = {
            let ctx = ProofContext::unsubmitted(&shape)?;
            move |plan: &PlacedForestLayout| plan.bind(&ctx).map(drop)
        };
        #[cfg(any(not(feature = "test-utils"), feature = "cuda"))]
        let check = |plan: &PlacedForestLayout| plan.forests[0].validate(plan.batch[0].plan);
        check(&plan)?;
        plan.forests[0].generations[0][1] += 1;
        assert!(check(&plan).is_err());
        plan.forests[0].generations[0][1] -= 1;
        plan.forests[0].tables[10] = plan.forests[0].tables[11];
        assert!(check(&plan).is_err());
        Ok(())
    }
    // keep: (e) poisoned children and skipped reductions must never reach the transcript writer.
    #[cfg(feature = "test-utils")]
    #[test]
    #[expect(
        unsafe_code,
        reason = "the host fixture reads the same quartic matrix as the device"
    )]
    fn forest_requires_current_reduction_and_writer_receipts() -> Result<(), Error> {
        use crate::backend::bitz::tree::batch::interpolation;

        unsafe extern "C" {
            fn binary_jolt_bitz_forest_host(
                matrix: *const [[u128; 25]; 28],
                basis: *const F128,
                plans: *const [BatchPlan; 5],
                runs: *mut Span,
                sizes: *const [usize; 3],
            ) -> u32;
        }

        let mut matrix = [[0_u128; 25]; 28];
        let axes = std::iter::once(0)
            .chain(5..=17)
            .flat_map(|x| [(1, x), (2, x)]);
        for (table, (log, x)) in matrix.iter_mut().zip(axes) {
            *table = interpolation(1 << log, F128::from_raw(x))?.map(F128::to_raw);
        }
        let plans = [
            BatchPlan::new(&Levels::try_from((8, vec![7]))?)?,
            BatchPlan::new(&Levels::try_from((9, vec![8, 7]))?)?,
            BatchPlan::new(&Levels::try_from((10, vec![8, 8, 7]))?)?,
            BatchPlan::new(&Levels::try_from((8, vec![8]))?)?,
            BatchPlan::new(&Levels::try_from((12, vec![7]))?)?,
        ];
        let mut runs = Intervals::default();
        for (end, recipe) in [
            (3, EXPLICIT),
            (9, IDENTITY),
            (21, 2),
            (23, 3),
            (32, IDENTITY),
        ] {
            runs.append(end, recipe)?;
        }
        let sizes = runs.generations()?;
        assert_eq!((runs.spans.len(), sizes.len()), (5, 6));
        let basis = writer_basis()?;
        // SAFETY: five plans, five runs, six generations, two matrices per axis and six basis matrices.
        let failure = unsafe {
            binary_jolt_bitz_forest_host(
                &raw const matrix,
                basis.as_ptr(),
                &raw const plans,
                runs.spans.as_mut_ptr(),
                sizes.as_ptr(),
            )
        };
        assert_eq!(failure, 0);
        Ok(())
    }
}
