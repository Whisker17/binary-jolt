#[cfg(test)]
use std::error::Error as StdError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

use binary_jolt_verifier::bitz::auxiliary::reduce::term_table;
use binary_jolt_verifier::bitz::auxiliary::{AuxError, AuxSource};
use binary_jolt_verifier::bitz::exponent::claims::TensorTerm;
use binary_jolt_verifier::bitz::plan::Levels;
use jolt_field::F128;
use thiserror::Error;

use super::plan::{Plan, Projection};
use super::{FIELD_WORDS, PARTIALS, SYMBOL_LOG};
use crate::device::encoding::from_limbs;
#[cfg(feature = "cuda")]
use crate::device::schedule::SchedulePlan;
use crate::device::{
    DeviceTable, GpuError, PlanError, ProofContext, Shape, TableId, BITZ_FRONT, OUTER,
};
use crate::error::CudaError;

const SPLIT_DESCRIPTOR_FIELDS: usize = 4;

#[derive(Debug, Error)]
pub(crate) enum FoldedReductionError {
    #[error("invalid folded auxiliary reduction geometry")]
    Geometry,
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Device(#[from] GpuError),
    #[error(transparent)]
    Projection(#[from] CudaError),
    #[error(transparent)]
    Terms(#[from] AuxError),
}

mod hosted;
mod weights;

use weights::Weights;

/// The split projections and the hosted reduction reuse their tables in order.
#[derive(Clone, Debug)]
pub(crate) struct FoldedReduction {
    descriptors: TableId<F128>,
    coefficients: TableId<F128>,
    marginals: TableId<F128>,
    lift: TableId<F128>,
    bank: TableId<F128>,
    scratch: TableId<F128>,
    replies: TableId<F128>,
    symbols: usize,
    source: AuxSource,
}

struct ProjectionTables {
    plan: Plan,
    descriptors: DeviceTable<F128>,
    coefficients: DeviceTable<F128>,
}

/// The immutable rows and ordered terms determine the projections. Claim gammas
/// are drawn later and must not enter the cached values.
pub(crate) struct PreparedSplits {
    slot: TableId<F128>,
    original: DeviceTable<F128>,
    terms: Vec<TensorTerm>,
    tables: ProjectionTables,
    marginals: DeviceTable<F128>,
}

impl PreparedSplits {
    fn matches(&self, original: &DeviceTable<F128>, terms: &[&TensorTerm]) -> bool {
        self.original.lease.same_claim(&original.lease)
            && self.terms.iter().eq(terms.iter().copied())
    }
}

// Keep whole 128-row groups together. The direct factors occupy one upload
// at the start of the coefficients, followed by widened factors and equality
// tables. The descriptor order remains the transcript order.
fn place_factors(plan: &mut Plan, terms: &[&TensorTerm]) -> Vec<F128> {
    let mut direct = Vec::new();
    let mut end = plan.rows;
    plan.row_weight_base = 0;
    for (projection, term) in plan.terms.iter_mut().zip(terms) {
        projection.eq_base += plan.rows as u64;
        projection.row_base = if term.rows.len() == projection.rows as usize {
            let start = direct.len();
            direct.extend_from_slice(&term.rows);
            start
        } else {
            end -= projection.rows as usize;
            end
        } as u64;
    }
    direct
}

impl FoldedReduction {
    pub(crate) fn declare(
        shape: &mut Shape,
        source: &AuxSource,
        levels: &Levels,
    ) -> Result<Self, FoldedReductionError> {
        Self::reserve(shape, source, levels, false)
    }

    pub(crate) fn declare_resident(
        shape: &mut Shape,
        source: &AuxSource,
        levels: &Levels,
    ) -> Result<Self, FoldedReductionError> {
        Self::reserve(shape, source, levels, true)
    }

    fn reserve(
        shape: &mut Shape,
        source: &AuxSource,
        levels: &Levels,
        resident: bool,
    ) -> Result<Self, FoldedReductionError> {
        if source.layout() != &levels.aux_layout() || source.layout().tables().is_empty() {
            return Err(FoldedReductionError::Geometry);
        }
        let log = source
            .variables()
            .checked_sub(SYMBOL_LOG)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(FoldedReductionError::Geometry)?;
        let symbols = 1usize
            .checked_shl(log)
            .ok_or(FoldedReductionError::Geometry)?;
        let mut terms = Vec::new();
        for (table, next) in source
            .layout()
            .tables()
            .iter()
            .zip(levels.as_slice().iter().skip(1))
        {
            for width in [SYMBOL_LOG, SYMBOL_LOG.max(usize::from(next.r()))] {
                let columns = usize::from(table.log_bits())
                    .checked_sub(width)
                    .ok_or(FoldedReductionError::Geometry)?;
                let rows = 1usize
                    .checked_shl(width as u32)
                    .ok_or(FoldedReductionError::Geometry)?;
                terms.push(((table.offset() >> SYMBOL_LOG) as usize, rows, columns));
            }
        }
        let plan = Plan::geometry(symbols, terms.into_iter())?;
        let [descriptors, coefficients, marginals, scratch, replies, lift, bank] =
            plan.folded_lengths(resident)?;
        shape.declaring(|shape| {
            let live = BITZ_FRONT..=OUTER;
            Ok(Self {
                descriptors: shape.table(descriptors, live.clone())?,
                coefficients: shape.table(coefficients, live.clone())?,
                marginals: shape.table(marginals, live.clone())?,
                scratch: shape.table(scratch, live.clone())?,
                replies: shape.table(replies, live)?,
                lift: shape.table(lift, OUTER..=OUTER)?,
                bank: shape.table(bank, OUTER..=OUTER)?,
                symbols,
                source: source.clone(),
            })
        })
    }

    fn prepare(
        &self,
        ctx: &ProofContext,
        terms: &[&TensorTerm],
    ) -> Result<ProjectionTables, FoldedReductionError> {
        let source = &self.source;
        let shapes = terms
            .iter()
            .map(|term| {
                let table = term_table(source.layout(), term, source.variables())?;
                let rows = term.rows.len().max(PARTIALS);
                let column_log = usize::from(table.log_bits())
                    .checked_sub(rows.ilog2() as usize)
                    .ok_or(FoldedReductionError::Geometry)?;
                Ok(((table.offset() >> SYMBOL_LOG) as usize, rows, column_log))
            })
            .collect::<Result<Vec<_>, FoldedReductionError>>()?;
        let mut plan = Plan::geometry(self.symbols, shapes.into_iter())?;
        let direct = place_factors(&mut plan, terms);
        let mut descriptors = Vec::with_capacity(plan.terms.len() * SPLIT_DESCRIPTOR_FIELDS);
        for &projection in &plan.terms {
            let [first_symbol, rows, columns, row_base, eq_base, low] = projection.encode();
            descriptors.extend(
                [[first_symbol, rows], [columns, row_base], [eq_base, low]].map(from_limbs),
            );
        }
        let mut tasks = 0;
        for &projection in &plan.terms {
            tasks += byte_tiles(projection);
            descriptors.push(from_limbs([projection.tiles() as u64, tasks as u64]));
        }
        let mut first = descriptors.len();
        for term in terms.iter().filter(|term| term.rows.len() < PARTIALS) {
            descriptors.extend_from_slice(&term.rows);
        }
        descriptors.resize(descriptors.len().max(1), F128::default());
        let descriptors =
            DeviceTable::from_host(ctx, self.descriptors, &descriptors)?.into_read_only();
        let coefficients = ctx.reserve(self.coefficients, plan.lengths[1].div_ceil(FIELD_WORDS))?;
        if !direct.is_empty() {
            ctx.write_host(&coefficients, &direct)?;
        }
        for (&projection, term) in plan.terms.iter().zip(terms) {
            Weights::project(&coefficients, term, projection, &descriptors, first)?;
            if term.rows.len() < PARTIALS {
                first += term.rows.len();
            }
        }
        Ok(ProjectionTables {
            plan,
            descriptors,
            coefficients,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn evaluate_splits(
        &self,
        ctx: &ProofContext,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
        terms: &[&TensorTerm],
    ) -> Result<(Vec<F128>, PreparedSplits), FoldedReductionError> {
        let original = self.rows(ctx, rows, source)?;
        let tables = self.prepare(ctx, terms)?;
        let plan = &tables.plan;
        let marginals = ctx.reserve(self.marginals, plan.rows.max(1))?;
        let values = if terms.is_empty() {
            Vec::new()
        } else {
            let fields = plan.split_fields()?;
            let scratch = ctx.reserve(self.scratch, fields)?;
            let replies = ctx.reserve(self.replies, terms.len())?;
            let inputs = [
                &original,
                &tables.descriptors,
                &tables.coefficients,
                &scratch,
                &replies,
                &marginals,
            ];
            let args = SplitArgs {
                pointers: inputs.map(|table| table.device().addr() as u64),
                terms: terms.len() as u64,
                tasks: (fields / u8::BITS as usize) as u64,
            };
            ctx.launch("BitZ auxiliary splits", inputs.into_iter(), |stream| {
                split(stream, &args)
            })?;
            replies.to_host()?
        };
        Ok((
            values,
            PreparedSplits {
                slot: self.descriptors,
                original,
                terms: terms.iter().map(|&term| term.clone()).collect(),
                tables,
                marginals: marginals.into_read_only(),
            },
        ))
    }

    fn rows(
        &self,
        ctx: &ProofContext,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
    ) -> Result<DeviceTable<F128>, FoldedReductionError> {
        let symbols = rows
            .len()
            .checked_mul(2)
            .ok_or(FoldedReductionError::Geometry)?;
        if !ctx.same_context(&rows.ctx)
            || !rows.is_read_only()
            || &self.source != source
            || self.symbols != symbols
            || source.variables() != SYMBOL_LOG + symbols.ilog2() as usize
        {
            return Err(FoldedReductionError::Geometry);
        }
        // Each packed row is two fields. The view shares its immutable oracle lease.
        Ok(DeviceTable::new(ctx.clone(), rows.lease.clone(), symbols).into_read_only())
    }
}

fn byte_tiles(projection: Projection) -> usize {
    projection.rows as usize / u8::BITS as usize * projection.tiles()
}

impl Plan {
    fn split_fields(&self) -> Result<usize, CudaError> {
        self.terms
            .iter()
            .try_fold(0usize, |n, t| n.checked_add(byte_tiles(*t)))
            .and_then(|n| n.checked_mul(u8::BITS as usize))
            .ok_or(CudaError::LaunchGeometry)
    }

    fn joint_scratch(&self) -> usize {
        let tiles = self
            .round_geometry(0)
            .1
            .max(self.round_geometry(SYMBOL_LOG).1);
        (3 * tiles).max(self.lengths[4].div_ceil(FIELD_WORDS))
    }

    fn folded_lengths(&self, resident: bool) -> Result<[usize; 7], CudaError> {
        let count = self.terms.len();
        let fields = self.lengths.map(|n| n.div_ceil(FIELD_WORDS));
        let lengths = [
            count
                .checked_mul(SPLIT_DESCRIPTOR_FIELDS + PARTIALS / 2)
                .ok_or(CudaError::LaunchGeometry)?,
            fields[1],
            self.rows,
            self.split_fields()?.max(self.joint_scratch()),
            count.max(fields[5]),
            fields[2],
            fields[3],
        ];
        if resident {
            // Each table has its own aligned lease. The final two start at OUTER.
            for (tables, limit) in [(&lengths[..5], 8 << 20), (&lengths[5..], 144 << 20)] {
                let bytes = tables.iter().try_fold(0usize, |sum, n| {
                    sum.checked_add(
                        n.checked_mul(size_of::<F128>())?
                            .checked_next_multiple_of(256)?,
                    )
                });
                if bytes.is_none_or(|n| n > limit) {
                    return Err(CudaError::LaunchGeometry);
                }
            }
        }
        Ok(lengths)
    }
}

// keep: (c) The six-level chain fits. Oversized split scratch and OUTER banks fail separately.
#[test]
fn auxiliary_capacity_boundaries() -> Result<(), Box<dyn StdError>> {
    use binary_jolt_verifier::bitz::plan::AuxRoot;
    let levels = Levels::try_from((32, vec![11; 6]))?;
    let root = AuxRoot::at_rate(&levels, 3)?;
    let source = AuxSource::new(&levels, root.as_ref())?.ok_or(CudaError::LaunchGeometry)?;
    let _ =
        FoldedReduction::declare_resident(&mut Shape::new(16, 1, Vec::new()), &source, &levels)?;
    let _ = Plan::geometry(1 << 22, [(0, 4096, 11); 10].into_iter())?.folded_lengths(true)?;
    for (symbols, term, n) in [
        (1 << 22, (0, 4096, 17), 10),
        (1 << 22, (0, 4096, 17), 13),
        (1 << 23, (0, 128, 23), 1),
    ] {
        assert!(Plan::geometry(symbols, std::iter::repeat_n(term, n))?
            .folded_lengths(true)
            .is_err());
    }
    assert!(Plan::geometry(128, [(0, 128, 1usize << 32)].into_iter()).is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[repr(C)]
struct SplitArgs {
    pointers: [u64; 6],
    terms: u64,
    tasks: u64,
}

#[cfg(feature = "cuda")]
const _: () = assert!(size_of::<SplitArgs>() == 64);

#[cfg(feature = "cuda")]
#[expect(unsafe_code, reason = "launch signatures match the auxiliary CUDA ABI")]
unsafe extern "C" {
    fn binary_jolt_launch_bitz_aux_split_tiles(stream: *mut c_void, args: *const SplitArgs) -> i32;
    fn binary_jolt_launch_bitz_aux_split_reduce(stream: *mut c_void, args: *const SplitArgs)
        -> i32;
}

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "split evaluation holds the projected rows and coefficient table"
)]
fn split(stream: *mut c_void, args: &SplitArgs) -> i32 {
    // SAFETY: the split scratch holds all eight bit marginals per tile.
    let status = SchedulePlan::bitz_launch("binary_jolt_launch_bitz_aux_split_tiles", || unsafe {
        binary_jolt_launch_bitz_aux_split_tiles(stream, args)
    });
    if status != 0 {
        return status;
    }
    // SAFETY: tile windows are initialized, with one retained field per row and one reply per term.
    SchedulePlan::bitz_launch("binary_jolt_launch_bitz_aux_split_reduce", || unsafe {
        binary_jolt_launch_bitz_aux_split_reduce(stream, args)
    })
}

// keep: (c) direct and widened factors cannot alias one another or the equality tables.
#[test]
fn folded_factor_placement_preserves_term_order() -> Result<(), CudaError> {
    let terms = [5, 8, 6, 7].map(|log| TensorTerm {
        table: 1,
        rows: vec![F128::from_raw(log as u128); 1 << log],
        columns: vec![F128::default(); 17 - log],
    });
    let mut plan = Plan::geometry(
        1024,
        terms.iter().map(|term| {
            let width = term.rows.len().max(PARTIALS);
            (0, width, 17 - width.ilog2() as usize)
        }),
    )?;
    let direct = place_factors(&mut plan, &terms.each_ref());
    assert_eq!(direct, [&terms[1].rows[..], &terms[3].rows[..]].concat());
    assert_eq!(plan.row_weight_base, 0);
    let mut start = plan.rows;
    for (term, row_base) in plan.terms.iter().zip([512, 0, 384, 256]) {
        assert_eq!(term.row_base, row_base);
        assert_eq!(term.eq_base, start as u64);
        start += (term.low + term.columns / term.low) as usize;
    }
    assert_eq!(plan.lengths[1], start * FIELD_WORDS);
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
use binary_jolt_arith::LOG_SHEET_COLUMNS;
#[cfg(all(test, feature = "cuda"))]
use binary_jolt_prover::stages::hosted::{prove_standalone, HostedProver};
#[cfg(all(test, feature = "cuda"))]
use binary_jolt_verifier::{
    stages::{hosted::HostSchedule, reduce::cycles::columns::ColumnsClaim},
    transcript::PreparedTranscript,
};
#[cfg(all(test, feature = "cuda"))]
use jolt_sumcheck::CompressedSumcheckProof;

#[cfg(all(test, feature = "cuda"))]
#[expect(
    clippy::unwrap_used,
    reason = "the fixture runs one admitted outer member"
)]
pub(crate) fn hosted_reduction(
    member: Box<dyn HostedProver>,
    transcript: &mut impl PreparedTranscript,
) -> (CompressedSumcheckProof<F128>, ColumnsClaim) {
    let schedule = HostSchedule::standalone(&[member.degrees()])
        .unwrap()
        .into_schedule();
    let (recorded, mut outcomes) = prove_standalone(vec![member], schedule, transcript).unwrap();
    let output = outcomes.pop().unwrap();
    let (column, row) = output.point.split_at(LOG_SHEET_COLUMNS);
    let partials = output.output_claims.try_into().unwrap();
    (
        recorded.proof,
        ColumnsClaim::new(column.to_vec(), row.to_vec(), partials),
    )
}

#[cfg(all(test, feature = "cuda"))]
#[expect(clippy::unwrap_used, reason = "fixed device parity fixture")]
mod tests {
    use super::*;
    use crate::bitz::aux_reduce::plan::lift_table;
    use crate::device::{Device, DeviceTelemetry};
    use binary_jolt_prover::bitz::auxiliary::{member_for_rows, reduce};
    use binary_jolt_verifier::bitz::leaves::AuxiliaryEndpoint;
    use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion};
    use binary_jolt_verifier::transcript::recorded_fixture;
    use jolt_transcript::FieldTranscript;

    // keep: (d) Device splits and downloaded rows must reproduce the hosted rounds and terminal claim.
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
    fn folded_auxiliary_reduction_matches_cpu() {
        for (log_bits, expected_lanes) in [(9, 1), (20, 32)] {
            projection_and_reduction_parity(log_bits, &[8, 8], Some(expected_lanes));
        }
        projection_and_reduction_parity(20, &[8, 8, 8], None);
    }

    fn projection_and_reduction_parity(log_bits: u8, row_logs: &[u8], lanes: Option<usize>) {
        let version = BitzVersion::DEFAULT;
        let levels = Levels::checked(log_bits, row_logs, &version).unwrap();
        let root = AuxRoot::at_rate(&levels, 3).unwrap();
        let source = AuxSource::new(&levels, root.as_ref()).unwrap().unwrap();
        if let Some(lanes) = lanes {
            let schedule = source.schedule().unwrap();
            assert_eq!(schedule.levels()[0].lanes().unwrap(), lanes);
        }
        if lanes == Some(1) {
            assert_eq!(source.geometry().log_rows, 1);
        }
        let rows = (0..1_u64 << source.geometry().log_rows)
            .map(|i| [3, 5, 7, 11].map(|w| (i + w).wrapping_mul(0xa51c_a6e5_b29d_943f)))
            .collect::<Vec<_>>();
        let mut terms = Vec::new();
        let mut values = Vec::new();
        for (index, table) in source.layout().tables().iter().enumerate() {
            let table_bits = usize::from(table.log_bits());
            let local_terms = [6, 8].map(|row_bits| TensorTerm {
                table: index + 1,
                rows: (0..1 << row_bits).map(|i| F128::from_raw(13 + i)).collect(),
                columns: (0..table_bits - row_bits)
                    .map(|i| F128::from_raw(73 + i as u128))
                    .collect(),
            });
            let first = table.offset() as usize / u64::BITS as usize;
            let end = first + (1 << (table_bits - u64::BITS.ilog2() as usize));
            values.extend(
                reduce::evaluate_terms(&rows.as_flattened()[first..end], &local_terms.each_ref())
                    .unwrap(),
            );
            terms.extend(local_terms);
        }
        let claims = [AuxiliaryEndpoint {
            terms,
            value: values.iter().copied().sum(),
        }];
        let mut cpu = recorded_fixture(b"bitz-hosted-auxiliary");
        let mut cuda = recorded_fixture(b"bitz-hosted-auxiliary");
        let member = member_for_rows(&source, rows.clone().into(), &claims, &mut cpu).unwrap();
        let expected = hosted_reduction(member, &mut cpu);
        let mut shape = Shape::new(9, 1, Vec::new());
        let row_id = shape.table(rows.len(), 0..=u32::MAX).unwrap();
        let other_id = shape.table(rows.len(), 0..=u32::MAX).unwrap();
        let point = &expected.1.column_point[..SYMBOL_LOG];
        let reference = lift_table(point).unwrap();
        let lift_id = shape
            .table(reference.len() / FIELD_WORDS, 0..=u32::MAX)
            .unwrap();
        let reduction = FoldedReduction::declare(&mut shape, &source, &levels).unwrap();
        let device = Device::new(0, &shape).unwrap();
        let ctx = device.begin().unwrap();
        // Check the bit-to-symbol transition before it can change the next challenge.
        {
            let lift = ctx.reserve(lift_id, reference.len() / FIELD_WORDS).unwrap();
            Weights::lift(&lift, point).unwrap();
            let actual = lift.to_host().unwrap();
            for (i, &words) in reference.as_chunks::<FIELD_WORDS>().0.iter().enumerate() {
                assert_eq!(actual[i], from_limbs(words), "auxiliary lift entry {i}");
            }
        }
        let host_rows = rows;
        let rows = DeviceTable::from_host(&ctx, row_id, &host_rows)
            .unwrap()
            .into_read_only();
        let terms = claims[0].terms.iter().collect::<Vec<_>>();
        let (splits, prepared) = reduction
            .evaluate_splits(&ctx, &rows, &source, &terms)
            .unwrap();
        assert_eq!(splits, values);
        let reuse = DeviceTelemetry::now();
        let mut hosted = recorded_fixture(b"bitz-hosted-auxiliary");
        let gammas: Vec<F128> = hosted.challenge_vector(claims.len()).unwrap();
        let member = reduction
            .member(
                &rows,
                &source,
                &claims,
                &gammas,
                gammas[0] * claims[0].value,
                Some(prepared),
            )
            .unwrap();
        assert_eq!(
            DeviceTelemetry::now().since(reuse).launches,
            terms.len() as u64
        );
        assert_eq!(hosted_reduction(member, &mut hosted), expected);
        assert_eq!(cpu.events(), hosted.events());
        assert_eq!(DeviceTelemetry::now().since(reuse).h2d_bytes, 0);
        let member =
            member_for_rows(&source, rows.to_host().unwrap().into(), &claims, &mut cuda).unwrap();
        assert_eq!(hosted_reduction(member, &mut cuda), expected);
        assert_eq!(cpu.events(), cuda.events());

        if lanes == Some(1) {
            let separate: Vec<_> = terms
                .iter()
                .zip(&values)
                .map(|(&term, &value)| AuxiliaryEndpoint {
                    terms: vec![term.clone()],
                    value,
                })
                .collect();
            let mut cpu = recorded_fixture(b"bitz-distinct-gammas");
            let member = member_for_rows(&source, host_rows.into(), &separate, &mut cpu).unwrap();
            let expected = hosted_reduction(member, &mut cpu);
            let check = |split_rows: &DeviceTable<[u64; 4]>, before: &[TensorTerm], hit: bool| {
                let (_, prepared) = reduction
                    .evaluate_splits(
                        &ctx,
                        split_rows,
                        &source,
                        &before.iter().collect::<Vec<_>>(),
                    )
                    .unwrap();
                let mut transcript = recorded_fixture(b"bitz-distinct-gammas");
                let gammas: Vec<F128> = transcript.challenge_vector(separate.len()).unwrap();
                assert_ne!(gammas[0], gammas[1]);
                let input = gammas
                    .iter()
                    .zip(&separate)
                    .map(|(&g, claim)| g * claim.value)
                    .sum();
                let start = DeviceTelemetry::now();
                let member = reduction
                    .member(&rows, &source, &separate, &gammas, input, Some(prepared))
                    .unwrap();
                let delta = DeviceTelemetry::now().since(start);
                assert_eq!(delta.h2d_bytes == 0, hit);
                assert_eq!(
                    delta.launches,
                    (if hit { 1 } else { 3 }) * terms.len() as u64
                );
                assert_eq!(hosted_reduction(member, &mut transcript), expected);
                assert_eq!(cpu.events(), transcript.events());
            };
            let before = &claims[0].terms;
            check(&rows, before, true);
            let other = DeviceTable::from_host(&ctx, other_id, &vec![[0; 4]; rows.len()])
                .unwrap()
                .into_read_only();
            check(&other, before, false);
            let mut changed = before.clone();
            changed.swap(0, 1);
            check(&rows, &changed, false);
            changed.clone_from(before);
            changed[0].rows[0] += F128::from_raw(1);
            check(&rows, &changed, false);
            changed.clone_from(before);
            changed[0].columns[0] += F128::from_raw(1);
            check(&rows, &changed, false);
        }
    }
}
