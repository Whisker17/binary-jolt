//! Resident Bytecode projections for `Family::BigintRecord` and Xbigint `Family::Port`
//! behind `Group::for_statement`, `Sources`, `PortChecks`, `ProjectionPlan`, and `ResidentProjection`.

#[cfg(all(test, not(feature = "cuda")))]
mod occupied;
#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::expect_used, reason = "test fixture setup fails the test")]
mod tests;

use std::cell::Cell;
use std::ffi::c_void;
use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::mem::size_of;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

use binary_jolt_arith::MemoryFamily;
use binary_jolt_prover::bitz::bridge::sources::record_weights;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::bitz::bigint::pointer::BigintPointer;
use binary_jolt_verifier::bitz::bigint::BigintClassPlacement;
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::certificate::PointerRelation;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::equality_table;
use binary_jolt_verifier::stages::hosted::HostedMember;
use binary_jolt_verifier::stages::link::keccak::RoutedClaims;
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::reduce::ports::{PortClaims, PortEndpoint, PortGeometry};
use jolt_field::{One, Zero, F128};

use super::view::ResidentBigintPortView;
use super::{
    dispatch_kernel, launch_committed_indicators, launch_project_indicator, launch_sumcheck_bind,
    launch_sumcheck_outputs, launch_sumcheck_round, BigintBlockDesc, BigintCommittedIndicatorArgs,
    BigintProductTerm, BigintProjectIndicatorArgs, BigintScheduleError, BigintSumcheckBindArgs,
    BigintSumcheckOutputsArgs, BigintSumcheckRoundArgs, MAX_RECORD_BITS, MAX_SUMCHECK_DEGREE,
    MAX_SUMCHECK_FACTORS,
};
use crate::device::ffi::SUCCESS;
use crate::device::schedule::bytecode::projection::{
    CheckVisitor, Family, Group, Operation, ProjectionPlan, ResidentProjection, Sources, Step,
};
use crate::device::schedule::hosted_records::ports::{PortProjectionPlan, PortSourceBinding};
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, Shape, TableId};

const BLOCK_DESC_FIELDS: usize = size_of::<BigintBlockDesc>() / size_of::<F128>();
const PRODUCT_TERM_FIELDS: usize = size_of::<BigintProductTerm>() / size_of::<F128>();

const _: () = {
    assert!(size_of::<BigintBlockDesc>() == BLOCK_DESC_FIELDS * size_of::<F128>());
    assert!(size_of::<BigintProductTerm>() == PRODUCT_TERM_FIELDS * size_of::<F128>());
};

/// Computes a checked, provenance-sound device pointer offset into `table` using
/// `wrapping_byte_add` (never `pointer::add` on `ptr::without_provenance` device addresses).
fn checked_device_ptr<T>(
    table: &DeviceTable<F128>,
    elem_offset: usize,
    elem_count: usize,
) -> Result<*const T, Failure> {
    let byte_offset = elem_offset
        .checked_mul(size_of::<T>())
        .ok_or(Failure::TableShape)?;
    let byte_end = elem_offset
        .checked_add(elem_count)
        .and_then(|n| n.checked_mul(size_of::<T>()))
        .ok_or(Failure::TableShape)?;
    let capacity = table
        .len()
        .checked_mul(size_of::<F128>())
        .ok_or(Failure::TableShape)?;
    if byte_end > capacity {
        return Err(Failure::TableShape);
    }
    Ok(table.device().wrapping_byte_add(byte_offset).cast())
}

fn checked_device_mut_ptr<T>(
    table: &DeviceTable<F128>,
    elem_offset: usize,
    elem_count: usize,
) -> Result<*mut T, Failure> {
    Ok(checked_device_ptr::<T>(table, elem_offset, elem_count)?.cast_mut())
}

fn pack_u32_pair(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

fn pack_u64_pair(lo: u64, hi: u64) -> F128 {
    F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
}

pub(super) fn pack_u32_slice(values: &[u32]) -> Vec<F128> {
    if values.is_empty() {
        return vec![F128::zero()];
    }
    values
        .chunks(4)
        .map(|chunk| {
            let get = |idx| chunk.get(idx).copied().unwrap_or(0);
            pack_u64_pair(pack_u32_pair(get(0), get(1)), pack_u32_pair(get(2), get(3)))
        })
        .collect()
}

fn pack_blocks(blocks: &[BigintBlockDesc]) -> Vec<F128> {
    let mut out = Vec::with_capacity((blocks.len() * BLOCK_DESC_FIELDS).max(1));
    for block in blocks {
        out.push(pack_u64_pair(
            block.rect_row,
            pack_u32_pair(block.rect_col, block.rect_log_cols),
        ));
        out.push(pack_u64_pair(
            pack_u32_pair(block.first_indicator, block.log_width),
            pack_u32_pair(block.first_rank, block.rank_end),
        ));
    }
    if out.is_empty() {
        out.push(F128::zero());
    }
    out
}

pub(super) fn pack_terms(terms: &[BigintProductTerm]) -> Vec<F128> {
    let mut out = Vec::with_capacity((terms.len() * PRODUCT_TERM_FIELDS).max(1));
    for term in terms {
        out.push(pack_u64_pair(term.coeff[0], term.coeff[1]));
        out.push(pack_u64_pair(
            pack_u32_pair(term.num_factors, term.reserved),
            pack_u32_pair(term.factors[0], term.factors[1]),
        ));
        for &[a, b, c, d] in term.factors[2..].as_chunks::<4>().0 {
            out.push(pack_u64_pair(pack_u32_pair(a, b), pack_u32_pair(c, d)));
        }
    }
    if out.is_empty() {
        out.push(F128::zero());
    }
    out
}

pub(super) fn encode_term(coeff: F128, factors: &[usize]) -> Result<BigintProductTerm, Failure> {
    if factors.len() > MAX_SUMCHECK_FACTORS {
        return Err(Failure::RoundWidth);
    }
    let raw = coeff.to_raw();
    let mut packed = [0u32; MAX_SUMCHECK_FACTORS];
    for (slot, &factor) in packed.iter_mut().zip(factors) {
        *slot = u32::try_from(factor).map_err(|_| Failure::TableShape)?;
    }
    Ok(BigintProductTerm {
        coeff: [raw as u64, (raw >> 64) as u64],
        num_factors: factors.len() as u32,
        reserved: 0,
        factors: packed,
    })
}

fn pointer_blocks_from_pointer(
    pointer: &BigintPointer,
) -> Result<Vec<BigintBlockDesc>, ScheduleError> {
    let invalid = || ScheduleError::at(0, Failure::TableShape);
    pointer
        .blocks()
        .iter()
        .map(|block| {
            let rect = block.rect();
            let cols = block.columns();
            if !cols.len().is_power_of_two() {
                return Err(invalid());
            }
            Ok(BigintBlockDesc {
                rect_row: rect.row,
                rect_col: u32::try_from(rect.column).map_err(|_| invalid())?,
                rect_log_cols: rect.log_columns,
                first_indicator: u32::try_from(cols.start).map_err(|_| invalid())?,
                log_width: cols.len().ilog2(),
                first_rank: u32::try_from(block.records().start).map_err(|_| invalid())?,
                rank_end: u32::try_from(block.records().end).map_err(|_| invalid())?,
            })
        })
        .collect()
}

fn pointer_blocks(
    reduction: &BigintRecordReduction,
) -> Result<Vec<BigintBlockDesc>, ScheduleError> {
    pointer_blocks_from_pointer(reduction.pointer())
}

/// Evaluates resident committed indicator MLEs directly from `committed` (`BitsRow = [u64; 4]`
/// packed as 2 `F128`s per row) at `point` (supporting singleton `point.is_empty()`).
pub fn eval_committed_indicators(
    ctx: &ProofContext,
    committed: &DeviceTable<F128>,
    reduction: &BigintRecordReduction,
    point: Option<&DeviceTable<F128>>,
    blocks_id: TableId<F128>,
    out_id: TableId<F128>,
) -> Result<Vec<F128>, BigintScheduleError> {
    let log_records = reduction.shape().log_records();
    let records = 1usize << log_records;
    let indicator_count = reduction.pointer().pointer().committed_bits();
    if !committed.len().is_multiple_of(2)
        || log_records > MAX_RECORD_BITS
        || (log_records == 0 && point.is_some_and(|p| !p.is_empty()))
        || (log_records != 0 && point.is_none_or(|p| p.len() != log_records))
        || !ctx.same_context(&committed.ctx)
        || point.is_some_and(|p| !ctx.same_context(&p.ctx))
    {
        return Err(BigintScheduleError::Shape(
            "invalid committed indicator dimensions or context",
        ));
    }
    let blocks = pointer_blocks(reduction)?;
    let blocks_table = DeviceTable::from_host(ctx, blocks_id, &pack_blocks(&blocks))?;
    let out = ctx.reserve(out_id, indicator_count.max(1))?;
    let mut point_ptrs = [ptr::null::<c_void>(); MAX_RECORD_BITS];
    if let Some(point_table) = point {
        for (b, slot) in point_ptrs.iter_mut().take(log_records).enumerate() {
            *slot = checked_device_ptr::<F128>(point_table, b, 1)
                .map_err(|f| ScheduleError::at(0, f))?
                .cast();
        }
    }
    let args = BigintCommittedIndicatorArgs {
        committed_words: committed.device().cast(),
        blocks: blocks_table.device().cast(),
        out: out.device_mut().cast(),
        committed_rows: (committed.len() / 2) as u64,
        block_count: blocks.len() as u32,
        records: records as u32,
        indicator_count: indicator_count as u32,
        record_bits: log_records as u32,
        point: point_ptrs,
    };
    let mut tables = vec![committed.clone(), blocks_table.clone(), out.clone()];
    if let Some(point_table) = point {
        tables.push(point_table.clone());
    }
    dispatch_kernel(
        ctx,
        "bjg_bigint_committed_indicators",
        tables.iter(),
        |stream| {
            // SAFETY: all tables belong to `ctx`, match validated lengths, and are ordered on `stream`.
            unsafe { launch_committed_indicators(&args, stream) }
        },
    )?;
    let mut values = out.to_host()?;
    values.truncate(indicator_count);
    Ok(values)
}

#[derive(Clone, Copy)]
struct ReadProjectionMeta {
    constant: F128,
    offset: usize,
    len: usize,
}

struct BoundRecordReduction {
    proof: ProofScope,
    reduction: Arc<BigintRecordReduction>,
    num_cols: usize,
    terms: Vec<BigintProductTerm>,
    read_meta: Vec<ReadProjectionMeta>,
    read_cols: Vec<u32>,
    read_weights: Vec<F128>,
}

/// Resident Bytecode `ProjectionPlan` for one `Family::BigintRecord { class }` group.
/// Declares static table capacities purely from `BigintClassPlacement`, binds the proof-time
/// `BigintRecordReduction` with `ProofScope` validation, and projects affine indicator columns
/// directly from `sources.committed` on device (supporting singleton classes `rounds == 0`).
pub struct BigintRecordProjectionPlan {
    class: usize,
    fields: usize,
    log_records: usize,
    records: usize,
    live: usize,
    max_cols: usize,
    max_terms: usize,
    max_read_entries: usize,
    degrees: Vec<usize>,
    pointer: BigintPointer,
    blocks: Vec<BigintBlockDesc>,
    blocks_id: TableId<F128>,
    terms_id: TableId<F128>,
    read_cols_id: TableId<F128>,
    read_weights_id: TableId<F128>,
    banks_id: [TableId<F128>; 2],
    bound: Mutex<Option<BoundRecordReduction>>,
}

impl Debug for BigintRecordProjectionPlan {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("BigintRecordProjectionPlan")
            .field("class", &self.class)
            .field("fields", &self.fields)
            .field("rounds", &self.degrees.len())
            .finish_non_exhaustive()
    }
}

type CompiledRecordExpression = (
    usize,
    Vec<BigintProductTerm>,
    Vec<ReadProjectionMeta>,
    Vec<u32>,
    Vec<F128>,
);

fn compile_record_expression(
    reduction: &BigintRecordReduction,
) -> Result<CompiledRecordExpression, ScheduleError> {
    let invalid = || ScheduleError::at(0, Failure::TableShape);
    let certificate = reduction.certificate();
    let num_cols = certificate.read_count() + 3;
    let mut terms = certificate
        .terms()
        .into_iter()
        .filter(|t| !t.coefficient.is_zero())
        .map(|t| encode_term(t.coefficient, &t.factors))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| invalid())?;
    // The last column holds the masked membership weight. The direct digits
    // are the certificate's first reads, after the public equality column.
    let mut factors = vec![num_cols - 1];
    factors.extend(1..=reduction.shape().relation().digits().len());
    terms.push(encode_term(F128::one(), &factors).map_err(|_| invalid())?);
    let mut read_meta = Vec::with_capacity(certificate.read_count());
    let mut read_cols = Vec::new();
    let mut read_weights = Vec::new();
    let relation = certificate.relation();
    for read in relation.reads() {
        let offset = read_cols.len();
        let weights = relation.indicator_weights(read).map_err(|_| invalid())?;
        for (col, &weight) in weights.iter().enumerate() {
            if !weight.is_zero() {
                read_cols.push(u32::try_from(col).map_err(|_| invalid())?);
                read_weights.push(weight);
            }
        }
        read_meta.push(ReadProjectionMeta {
            constant: read.constant(),
            offset,
            len: read_cols.len() - offset,
        });
    }
    Ok((num_cols, terms, read_meta, read_cols, read_weights))
}

impl BigintRecordProjectionPlan {
    /// Declares table capacities purely from the static `BigintClassPlacement` before proving.
    /// Call [`Self::bind_reduction`] at proof time once the bridge prepares `BigintRecordReduction`.
    pub fn declare(
        shape: &mut Shape,
        group: &Group,
        stage: u32,
        class_placement: &BigintClassPlacement,
    ) -> Result<Self, ScheduleError> {
        let invalid = || ScheduleError::at(0, Failure::TableShape);
        let pointer = class_placement.pointer().ok_or_else(invalid)?.clone();
        let expected_fields = BigintRecordReduction::planned_read_count(class_placement);
        let planned_degrees =
            BigintRecordReduction::planned_degrees(class_placement).map_err(|_| invalid())?;
        let log_records = planned_degrees.len();
        let live = usize::try_from(class_placement.live()).map_err(|_| invalid())?;
        if group.family
            != (Family::BigintRecord {
                class: class_placement.ordinal(),
            })
            || group.degrees.len() != 1
            || group.sender != 0
            || group.fields != expected_fields
            || group.degrees[0] != planned_degrees
            || log_records > MAX_RECORD_BITS
            || planned_degrees.iter().any(|&d| d > MAX_SUMCHECK_DEGREE)
        {
            return Err(invalid());
        }
        let records = 1usize.checked_shl(log_records as u32).ok_or_else(invalid)?;
        let blocks = pointer_blocks_from_pointer(&pointer)?;
        let log_t = pointer.pointer().log_t() as usize;
        let ones_t = vec![F128::one(); log_t];
        let coeffs =
            vec![F128::one(); MirrorCoefficients::affine_draws(pointer.pointer().widths())];
        let relation =
            PointerRelation::new(pointer.pointer(), &ones_t, &coeffs).map_err(|_| invalid())?;
        let max_reads = relation.read_count();
        let max_read_entries = max_reads
            .checked_mul(pointer.pointer().committed_bits())
            .ok_or_else(invalid)?;
        let max_cols = max_reads.checked_add(3).ok_or_else(invalid)?;
        let max_terms = relation.terms(1, 1 + max_reads).len() + 1;

        let blocks_fields = (blocks.len() * BLOCK_DESC_FIELDS).max(1);
        let terms_fields = (max_terms * PRODUCT_TERM_FIELDS).max(1);
        let read_cols_fields = max_read_entries.div_ceil(4).max(1);
        let read_weights_fields = max_read_entries.max(1);
        let bank0_fields = max_cols.checked_mul(records).ok_or_else(invalid)?.max(1);
        let bank1_fields = max_cols
            .checked_mul((records / 2).max(1))
            .ok_or_else(invalid)?
            .max(1);
        let blocks_id = shape
            .table::<F128>(blocks_fields, stage..=stage)
            .map_err(|_| invalid())?;
        let terms_id = shape
            .table::<F128>(terms_fields, stage..=stage)
            .map_err(|_| invalid())?;
        let read_cols_id = shape
            .table::<F128>(read_cols_fields, stage..=stage)
            .map_err(|_| invalid())?;
        let read_weights_id = shape
            .table::<F128>(read_weights_fields, stage..=stage)
            .map_err(|_| invalid())?;
        let bank0_id = shape
            .table::<F128>(bank0_fields, stage..=stage)
            .map_err(|_| invalid())?;
        let bank1_id = shape
            .table::<F128>(bank1_fields, stage..=stage)
            .map_err(|_| invalid())?;
        Ok(Self {
            class: class_placement.ordinal(),
            fields: expected_fields,
            log_records,
            records,
            live,
            max_cols,
            max_terms,
            max_read_entries,
            degrees: planned_degrees,
            pointer,
            blocks,
            blocks_id,
            terms_id,
            read_cols_id,
            read_weights_id,
            banks_id: [bank0_id, bank1_id],
            bound: Mutex::new(None),
        })
    }

    fn checked_expression(
        &self,
        reduction: &BigintRecordReduction,
    ) -> Result<CompiledRecordExpression, BigintScheduleError> {
        if reduction.pointer() != &self.pointer
            || reduction.degrees() != self.degrees.as_slice()
            || reduction.read_count() != self.fields
            || reduction.shape().log_records() != self.log_records
            || reduction.shape().live() != self.live
        {
            return Err(BigintScheduleError::Shape(
                "proof-time BigintRecordReduction disagrees with declared class placement",
            ));
        }
        let (num_cols, terms, read_meta, read_cols, read_weights) =
            compile_record_expression(reduction)?;
        if num_cols > self.max_cols
            || terms.len() > self.max_terms
            || read_cols.len() > self.max_read_entries
            || read_weights.len() > self.max_read_entries
        {
            return Err(BigintScheduleError::Shape(
                "compiled record expression exceeds declared table capacities",
            ));
        }
        Ok((num_cols, terms, read_meta, read_cols, read_weights))
    }

    /// Binds the proof-time `BigintRecordReduction` to this plan for `proof`.
    pub fn bind_reduction(
        &self,
        proof: ProofScope,
        reduction: Arc<BigintRecordReduction>,
    ) -> Result<(), BigintScheduleError> {
        let (num_cols, terms, read_meta, read_cols, read_weights) =
            self.checked_expression(&reduction)?;
        let mut slot = self
            .bound
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        *slot = Some(BoundRecordReduction {
            proof,
            reduction,
            num_cols,
            terms,
            read_meta,
            read_cols,
            read_weights,
        });
        Ok(())
    }

    pub(super) fn clear_reduction(&self, proof: ProofScope) {
        let mut slot = self.bound.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.as_ref().is_some_and(|bound| bound.proof == proof) {
            *slot = None;
        }
    }

    pub fn class(&self) -> usize {
        self.class
    }

    #[cfg(test)]
    pub(super) fn prepare_for_test<'a>(
        &'a self,
        ctx: &'a ProofContext,
        expected_proof: Option<ProofScope>,
        committed: &'a DeviceTable<F128>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<PreparedBigintRecord<'a>, BinaryJoltProverError> {
        self.prepare_inner(ctx, expected_proof, committed, members)
    }

    fn prepare_inner<'a>(
        &'a self,
        ctx: &'a ProofContext,
        expected_proof: Option<ProofScope>,
        committed: &'a DeviceTable<F128>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<PreparedBigintRecord<'a>, BinaryJoltProverError> {
        let shape_err =
            || BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, Failure::TableShape)));
        let gpu_err = |e| BinaryJoltProverError::Device(Box::new(ScheduleError::Gpu(e)));
        let (
            bound_proof,
            reduction,
            num_cols,
            terms_vec,
            read_meta,
            read_cols_vec,
            read_weights_vec,
        ) = {
            let slot = self.bound.lock().map_err(|_| {
                BinaryJoltProverError::Device(Box::new(BigintScheduleError::DeviceFault))
            })?;
            let bound = slot.as_ref().ok_or_else(|| {
                BinaryJoltProverError::Device(Box::new(BigintScheduleError::Shape(
                    "record projection requires a proof-time bound BigintRecordReduction",
                )))
            })?;
            (
                bound.proof,
                Arc::clone(&bound.reduction),
                bound.num_cols,
                bound.terms.clone(),
                bound.read_meta.clone(),
                bound.read_cols.clone(),
                bound.read_weights.clone(),
            )
        };
        if let Some(proof) = expected_proof {
            if bound_proof != proof {
                return Err(BinaryJoltProverError::Device(Box::new(
                    BigintScheduleError::GenerationMismatch,
                )));
            }
        }
        let [member] = members else {
            return Err(shape_err());
        };
        if member.degrees() != self.degrees || member.input_claim() != reduction.input_claim() {
            return Err(shape_err());
        }
        match member.device_spec() {
            Some(HostedDeviceSpec::BigintRecord(spec)) => {
                if spec.indicator_count != self.fields {
                    return Err(shape_err());
                }
            }
            Some(HostedDeviceSpec::ResidentBigintRecord(spec)) => {
                if spec.indicator_count != self.fields
                    || spec.log_records != self.log_records
                    || spec.live != reduction.shape().live()
                {
                    return Err(shape_err());
                }
            }
            _ => return Err(shape_err()),
        }
        if !committed.len().is_multiple_of(2) || !ctx.same_context(&committed.ctx) {
            return Err(shape_err());
        }
        let blocks = DeviceTable::from_host(ctx, self.blocks_id, &pack_blocks(&self.blocks))
            .map_err(gpu_err)?;
        let terms_len = terms_vec.len();
        let terms =
            DeviceTable::from_host(ctx, self.terms_id, &pack_terms(&terms_vec)).map_err(gpu_err)?;
        let read_cols =
            DeviceTable::from_host(ctx, self.read_cols_id, &pack_u32_slice(&read_cols_vec))
                .map_err(gpu_err)?;
        let weights_src = if read_weights_vec.is_empty() {
            vec![F128::zero()]
        } else {
            read_weights_vec
        };
        let read_weights =
            DeviceTable::from_host(ctx, self.read_weights_id, &weights_src).map_err(gpu_err)?;

        // Reserve bank 0 on device and upload only the two non-constant host columns
        // (`eq(tau)` and live masked membership weights). The 19+ affine indicator
        // columns, the `live` mask, and zero padding tails are written directly on device.
        let bank0 = ctx
            .reserve(self.banks_id[0], (num_cols * self.records).max(1))
            .map_err(gpu_err)?;
        let eq_tau = equality_table(reduction.tau()).map_err(|_| shape_err())?;
        if eq_tau.len() != self.records {
            return Err(shape_err());
        }
        ctx.write_host_at(&bank0, 0, &eq_tau).map_err(gpu_err)?;
        let live_col = 1 + read_meta.len();
        let live = reduction.shape().live().min(self.records);
        let [omega] = reduction.offset_weights() else {
            return Err(shape_err());
        };
        let weights = record_weights(omega, self.log_records, reduction.r_bit())
            .map_err(BinaryJoltVerifierError::from)?;
        let coverage = reduction.coverage_coefficient();
        let weights_live: Vec<F128> = weights
            .into_iter()
            .take(live)
            .map(|val| val + coverage)
            .collect();
        let weights_start = (live_col + 1) * self.records;
        let weights_filled = weights_live.len();
        if !weights_live.is_empty() {
            ctx.write_host_at(&bank0, weights_start, &weights_live)
                .map_err(gpu_err)?;
        }
        let bank1 = ctx
            .reserve(
                self.banks_id[1],
                (num_cols * (self.records / 2).max(1)).max(1),
            )
            .map_err(gpu_err)?;

        let committed_rows = (committed.len() / 2) as u64;
        let fill_const_range =
            |offset: usize, count: usize, value: F128| -> Result<(), BinaryJoltProverError> {
                if count == 0 {
                    return Ok(());
                }
                if self.blocks.is_empty() {
                    let host = vec![value; count];
                    ctx.write_host_at(&bank0, offset, &host).map_err(gpu_err)?;
                    return Ok(());
                }
                let raw = value.to_raw();
                let dest_ptr = checked_device_mut_ptr::<F128>(&bank0, offset, count)
                    .map_err(|f| BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, f))))?
                    .cast();
                let records = u32::try_from(count).map_err(|_| shape_err())?;
                let args = BigintProjectIndicatorArgs {
                    committed_words: committed.device().cast(),
                    blocks: blocks.device().cast(),
                    read_cols: ptr::null(),
                    read_weights: ptr::null(),
                    dest: dest_ptr,
                    committed_rows,
                    constant: [raw as u64, (raw >> 64) as u64],
                    block_count: self.blocks.len() as u32,
                    read_len: 0,
                    records,
                    reserved: 0,
                };
                let tables = [committed.clone(), blocks.clone(), bank0.clone()];
                dispatch_kernel(
                    ctx,
                    "bjg_bigint_project_indicator",
                    tables.iter(),
                    |stream| {
                        // SAFETY: all pointers belong to `ctx` and match declared bounds.
                        unsafe { launch_project_indicator(&args, stream) }
                    },
                )
                .map_err(gpu_err)
            };
        fill_const_range(live_col * self.records, live, F128::one())?;
        fill_const_range(
            live_col * self.records + live,
            self.records - live,
            F128::zero(),
        )?;
        fill_const_range(
            weights_start + weights_filled,
            self.records - weights_filled,
            F128::zero(),
        )?;

        // Project every affine indicator column directly on device from `sources.committed`.
        for (idx, meta) in read_meta.iter().enumerate() {
            let col = 1 + idx;
            let raw_const = meta.constant.to_raw();
            let cols_ptr = if meta.len == 0 {
                ptr::null()
            } else {
                checked_device_ptr::<u32>(&read_cols, meta.offset, meta.len)
                    .map_err(|f| BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, f))))?
            };
            let weights_ptr = if meta.len == 0 {
                ptr::null()
            } else {
                checked_device_ptr::<F128>(&read_weights, meta.offset, meta.len)
                    .map_err(|f| BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, f))))?
                    .cast()
            };
            let dest_ptr = checked_device_mut_ptr::<F128>(&bank0, col * self.records, self.records)
                .map_err(|f| BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, f))))?
                .cast();
            let args = BigintProjectIndicatorArgs {
                committed_words: committed.device().cast(),
                blocks: blocks.device().cast(),
                read_cols: cols_ptr,
                read_weights: weights_ptr,
                dest: dest_ptr,
                committed_rows,
                constant: [raw_const as u64, (raw_const >> 64) as u64],
                block_count: self.blocks.len() as u32,
                read_len: meta.len as u32,
                records: self.records as u32,
                reserved: 0,
            };
            let tables = [
                committed.clone(),
                blocks.clone(),
                read_cols.clone(),
                read_weights.clone(),
                bank0.clone(),
            ];
            dispatch_kernel(
                ctx,
                "bjg_bigint_project_indicator",
                tables.iter(),
                |stream| {
                    // SAFETY: all pointers belong to `ctx` and match declared bounds.
                    unsafe { launch_project_indicator(&args, stream) }
                },
            )
            .map_err(gpu_err)?;
        }

        Ok(PreparedBigintRecord {
            plan: self,
            reduction,
            num_cols,
            terms_len,
            committed,
            blocks,
            terms,
            _read_cols: read_cols,
            _read_weights: read_weights,
            banks: [bank0, bank1],
            bound_rounds: Cell::new(0),
        })
    }
}

impl ProjectionPlan for BigintRecordProjectionPlan {
    fn scratch_fields(&self) -> usize {
        0
    }

    fn prepare<'a>(
        &'a self,
        sources: Sources<'a>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
        let committed = sources.committed.ok_or_else(|| {
            BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, Failure::TableShape)))
        })?;
        Ok(Box::new(self.prepare_inner(
            sources.context,
            Some(sources.proof),
            committed,
            members,
        )?))
    }
}

impl ProjectionPlan for Arc<BigintRecordProjectionPlan> {
    fn scratch_fields(&self) -> usize {
        (**self).scratch_fields()
    }

    fn prepare<'a>(
        &'a self,
        sources: Sources<'a>,
        members: &'a [Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + 'a>, BinaryJoltProverError> {
        (**self).prepare(sources, members)
    }
}

pub(super) struct PreparedBigintRecord<'a> {
    plan: &'a BigintRecordProjectionPlan,
    reduction: Arc<BigintRecordReduction>,
    num_cols: usize,
    terms_len: usize,
    committed: &'a DeviceTable<F128>,
    blocks: DeviceTable<F128>,
    terms: DeviceTable<F128>,
    _read_cols: DeviceTable<F128>,
    _read_weights: DeviceTable<F128>,
    banks: [DeviceTable<F128>; 2],
    bound_rounds: Cell<usize>,
}

impl PreparedBigintRecord<'_> {
    fn bind_to(
        &self,
        bank_ptrs: [*const c_void; 2],
        round: usize,
        challenge: impl Fn(usize) -> Result<*const c_void, Failure>,
        stream: *mut c_void,
    ) -> Result<Option<i32>, Failure> {
        while self.bound_rounds.get() < round {
            let b = self.bound_rounds.get();
            let pairs = self.plan.records >> (b + 1);
            let bind_args = BigintSumcheckBindArgs {
                src: bank_ptrs[b & 1],
                dst: bank_ptrs[(b + 1) & 1].cast_mut(),
                challenge: challenge(b)?,
                num_cols: self.num_cols as u32,
                src_stride: (self.plan.records >> b) as u32,
                dst_stride: pairs as u32,
                pairs: pairs as u32,
            };
            // SAFETY: pointers are validated device pointers on `stream`.
            let status = unsafe { launch_sumcheck_bind(&bind_args, stream) };
            if status != SUCCESS {
                return Ok(Some(status));
            }
            self.bound_rounds.set(b + 1);
        }
        Ok(None)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "validated device pointers, round/degree, challenge lookup, and output destination"
    )]
    fn exec_round(
        &self,
        bank_ptrs: [*const c_void; 2],
        terms_ptr: *const c_void,
        round: usize,
        degree: u8,
        challenge: impl Fn(usize) -> Result<*const c_void, Failure>,
        coeff_ptr: *const c_void,
        dest: *mut c_void,
        stream: *mut c_void,
    ) -> Result<i32, Failure> {
        if self.plan.degrees.get(round) != Some(&usize::from(degree)) {
            return Err(Failure::RoundWidth);
        }
        if let Some(status) = self.bind_to(bank_ptrs, round, challenge, stream)? {
            return Ok(status);
        }
        let round_args = BigintSumcheckRoundArgs {
            bank: bank_ptrs[round & 1],
            terms: terms_ptr.cast(),
            coefficient: coeff_ptr,
            out: dest,
            col_stride: (self.plan.records >> round) as u32,
            pairs: (self.plan.records >> (round + 1)) as u32,
            num_terms: self.terms_len as u32,
            degree: u32::from(degree),
            accumulate: 0,
            reserved: 0,
        };
        // SAFETY: pointers are validated device pointers on `stream`.
        Ok(unsafe { launch_sumcheck_round(&round_args, stream) })
    }

    fn exec_outputs(
        &self,
        bank_ptrs: [*const c_void; 2],
        terms_ptr: *const c_void,
        fields: usize,
        challenge: impl Fn(usize) -> Result<*const c_void, Failure>,
        dest: *mut c_void,
        stream: *mut c_void,
    ) -> Result<i32, Failure> {
        if fields != self.plan.fields {
            return Err(Failure::TableShape);
        }
        let rounds = self.plan.log_records;
        if let Some(status) = self.bind_to(bank_ptrs, rounds, challenge, stream)? {
            return Ok(status);
        }
        let args = BigintSumcheckOutputsArgs {
            certificate: terms_ptr.cast(),
            certificate_len: (self.terms_len - 1) as u64,
            bank: bank_ptrs[rounds & 1],
            col_indices: ptr::null(),
            constants: ptr::null(),
            out: dest,
            col_stride: 1,
            count: fields as u32,
        };
        // SAFETY: the final bank, certificate terms and output are leased on this stream.
        Ok(unsafe { launch_sumcheck_outputs(&args, stream) })
    }

    /// Executes one device sumcheck round using device-resident challenge/coefficient/output
    /// tables on `ctx`'s stream and returns synchronized host values.
    #[cfg(test)]
    pub(super) fn run_round_for_test(
        &self,
        ctx: &ProofContext,
        round: usize,
        degree: u8,
        challenges: Option<&DeviceTable<F128>>,
        coeff: &DeviceTable<F128>,
        out_id: TableId<F128>,
    ) -> Result<Vec<F128>, BigintScheduleError> {
        if coeff.len() != 1
            || !ctx.same_context(&coeff.ctx)
            || challenges.is_some_and(|c| !ctx.same_context(&c.ctx))
        {
            return Err(BigintScheduleError::Shape(
                "invalid device round test table context or length",
            ));
        }
        let width = usize::from(degree) + 1;
        let out = ctx.reserve(out_id, width)?;
        let mut tables = vec![
            self.terms.clone(),
            self.banks[0].clone(),
            self.banks[1].clone(),
            coeff.clone(),
            out.clone(),
        ];
        if let Some(ch) = challenges {
            tables.push(ch.clone());
        }
        let mut inner_err = None;
        dispatch_kernel(ctx, "bjg_bigint_sumcheck_round", tables.iter(), |stream| {
            let res = self.exec_round(
                [self.banks[0].device(), self.banks[1].device()],
                self.terms.device(),
                round,
                degree,
                |b| {
                    let ch = challenges.ok_or(Failure::UnsetValue)?;
                    checked_device_ptr::<F128>(ch, b, 1)
                        .map(|p| p.cast())
                        .map_err(|_| Failure::UnsetValue)
                },
                coeff.device(),
                out.device_mut(),
                stream,
            );
            match res {
                Ok(status) => status,
                Err(fail) => {
                    inner_err = Some(fail);
                    SUCCESS
                }
            }
        })?;
        if let Some(fail) = inner_err {
            return Err(ScheduleError::at(0, fail).into());
        }
        Ok(out.to_host()?)
    }

    /// Evaluates the folded direct digits and J using device-resident challenge/output
    /// tables on `ctx`'s stream and returns synchronized host values.
    #[cfg(test)]
    pub(super) fn run_outputs_for_test(
        &self,
        ctx: &ProofContext,
        challenges: Option<&DeviceTable<F128>>,
        out_id: TableId<F128>,
    ) -> Result<Vec<F128>, BigintScheduleError> {
        let expected_len = self.plan.log_records;
        if (expected_len == 0 && challenges.is_some_and(|c| !c.is_empty()))
            || (expected_len != 0 && challenges.is_none_or(|c| c.len() != expected_len))
            || challenges.is_some_and(|c| !ctx.same_context(&c.ctx))
        {
            return Err(BigintScheduleError::Shape(
                "invalid device output challenge table length or context",
            ));
        }
        let out = ctx.reserve(out_id, self.plan.fields.max(1))?;
        let mut tables = vec![
            self.banks[0].clone(),
            self.banks[1].clone(),
            self.terms.clone(),
            out.clone(),
        ];
        if let Some(ch) = challenges {
            tables.push(ch.clone());
        }
        let mut inner_err = None;
        dispatch_kernel(
            ctx,
            "bjg_bigint_sumcheck_outputs",
            tables.iter(),
            |stream| {
                let res = self.exec_outputs(
                    self.banks.each_ref().map(|bank| bank.device()),
                    self.terms.device(),
                    self.plan.fields,
                    |b| {
                        let ch = challenges.ok_or(Failure::UnsetValue)?;
                        checked_device_ptr::<F128>(ch, b, 1)
                            .map(|p| p.cast())
                            .map_err(|_| Failure::UnsetValue)
                    },
                    out.device_mut(),
                    stream,
                );
                match res {
                    Ok(status) => status,
                    Err(fail) => {
                        inner_err = Some(fail);
                        SUCCESS
                    }
                }
            },
        )?;
        if let Some(fail) = inner_err {
            return Err(ScheduleError::at(0, fail).into());
        }
        let mut vals = out.to_host()?;
        vals.truncate(self.plan.fields);
        Ok(vals)
    }
}

impl ResidentProjection for PreparedBigintRecord<'_> {
    fn inputs(&self) -> Vec<&DeviceTable<F128>> {
        vec![
            self.committed,
            &self.blocks,
            &self.terms,
            &self.banks[0],
            &self.banks[1],
        ]
    }

    fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure> {
        if member != 0 {
            return Err(Failure::TableShape);
        }
        let terms_ptr = step.input(&self.terms)?;
        let bank_ptrs = [step.input(&self.banks[0])?, step.input(&self.banks[1])?];
        match step.operation {
            Operation::Round { round, degree } => self.exec_round(
                bank_ptrs,
                terms_ptr,
                round,
                degree,
                |b| step.challenge(b),
                step.coefficient()?,
                step.destination,
                step.stream,
            ),
            Operation::Outputs { fields } => self.exec_outputs(
                bank_ptrs,
                terms_ptr,
                fields,
                |b| step.challenge(b),
                step.destination,
                step.stream,
            ),
        }
    }

    fn with_checks(
        &self,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        let shape_err =
            || BinaryJoltProverError::Device(Box::new(ScheduleError::at(0, Failure::ClaimShape)));
        let [wire] = wires else {
            return Err(shape_err());
        };
        if wire.len() != self.plan.fields {
            return Err(shape_err());
        }
        let check = self
            .reduction
            .member(wire.to_vec())
            .map_err(BinaryJoltVerifierError::from)?;
        let members: [&dyn HostedMember; 1] = [&check];
        visit(&members)
    }
}

/// Expected ordered member relations for one Xbigint port family in Bytecode:
/// the family's members (`PortAccess`, `PortWrite`, `PortBounds`, `PortOneHot`),
/// followed by `LinkAddr` and `LinkWeights` when linked.
pub fn expected_bigint_port_relations(
    geometry: &PortGeometry,
    linked: bool,
) -> Result<Vec<RecordRelation>, BigintScheduleError> {
    if geometry.kind() != Ok(MemoryFamily::Bigint) {
        return Err(BigintScheduleError::Shape(
            "expected MemoryFamily::Bigint port geometry",
        ));
    }
    let mut relations = geometry.family.members();
    if linked {
        relations.push(RecordRelation::LinkAddr);
        relations.push(RecordRelation::LinkWeights);
    }
    Ok(relations)
}

/// Proof-time binding handles for all declared resident Xbigint record and port
/// projection plans installed into a `Shape`'s hosted `memory.bytecode` layout.
#[derive(Clone, Debug, Default)]
pub struct BigintBytecodePlans {
    records: Vec<Arc<BigintRecordProjectionPlan>>,
    ports: Vec<Arc<PortProjectionPlan>>,
}

impl BigintBytecodePlans {
    pub(crate) fn new(
        records: Vec<Arc<BigintRecordProjectionPlan>>,
        ports: Vec<Arc<PortProjectionPlan>>,
    ) -> Self {
        Self { records, ports }
    }

    pub fn records(&self) -> &[Arc<BigintRecordProjectionPlan>] {
        &self.records
    }

    pub fn ports(&self) -> &[Arc<PortProjectionPlan>] {
        &self.ports
    }

    /// Releases every bound Z2 port view across all port plans so repeated cuts
    /// can cleanly re-reserve staged device tables on the same session.
    pub fn clear_port_views(&self) {
        for plan in &self.ports {
            plan.clear_source();
        }
    }

    /// Binds every proof-time `BigintRecordReduction` (in class ordinal order) to its
    /// declared `BigintRecordProjectionPlan` under `proof`.
    pub fn bind_record_reductions(
        &self,
        proof: ProofScope,
        reductions: impl IntoIterator<Item = Arc<BigintRecordReduction>>,
    ) -> Result<(), BigintScheduleError> {
        let reductions: Vec<_> = reductions.into_iter().collect();
        if reductions.len() != self.records.len() {
            return Err(BigintScheduleError::Shape(
                "record reduction count disagrees with declared bigint record plans",
            ));
        }
        for (plan, reduction) in self.records.iter().zip(reductions) {
            plan.bind_reduction(proof, reduction)?;
        }
        Ok(())
    }

    /// Binds every Z2 `ResidentBigintPortView` (by `family_id`) to its declared
    /// `PortProjectionPlan` under `(expected_identity, expected_invocation)`.
    pub fn bind_port_views(
        &self,
        views: &[ResidentBigintPortView],
        expected_identity: HistoryIdentity,
        expected_invocation: u64,
    ) -> Result<(), BigintScheduleError> {
        if views.len() != self.ports.len() {
            return Err(BigintScheduleError::Shape(
                "Z2 port view count disagrees with declared bigint port plans",
            ));
        }
        for plan in &self.ports {
            let view = views
                .iter()
                .find(|v| v.family_id() == plan.family_id())
                .ok_or(BigintScheduleError::Shape(
                    "missing Z2 port view for declared bigint port plan",
                ))?;
            if view.record_log() != plan.geometry().family.records
                || view.port_count() != plan.geometry().family.lowering.ports()
            {
                return Err(BigintScheduleError::Shape(
                    "Z2 port view geometry disagrees with declared bigint port plan",
                ));
            }
            view.verify_binding(expected_identity, expected_invocation)?;
            plan.bind_source(PortSourceBinding::Bigint {
                view: Box::new(view.clone()),
                expected_identity,
                expected_invocation,
                prefix: None,
            })?;
        }
        Ok(())
    }
}

/// Closes Xbigint advice/bridge/record endpoints together with port endpoints through the
/// verifier's `BigintRecordReduction::claims`, `PortClaims::new`, and `PortClaims::join`.
/// Keeps the increment column claim separate, preserves segment order and separate bit/lane
/// windows, and omits the zero-length record window at singleton.
pub struct ClosedBigintClaims {
    pub keccak: Option<RoutedClaims>,
    pub bigint: Option<Vec<TensorClaim>>,
    pub increment: Option<BitsColumnClaim<F128>>,
}

pub fn close_bigint_claims(
    advice_claims: Vec<TensorClaim>,
    record_reductions: &[(&BigintRecordReduction, &[F128], &[F128])],
    port_families: &[PortGeometry],
    port_endpoints: Vec<PortEndpoint>,
    keccak_prefix: Option<RoutedClaims>,
    increment: Option<BitsColumnClaim<F128>>,
) -> Result<ClosedBigintClaims, BigintScheduleError> {
    let mut bigint_claims = advice_claims;
    for &(reduction, point, indicators) in record_reductions {
        if point.len() != reduction.degrees().len() {
            return Err(BigintScheduleError::Shape(
                "bigint record endpoint dimension disagrees with reduction",
            ));
        }
        bigint_claims.extend(
            reduction
                .claims(point, indicators)
                .map_err(BinaryJoltVerifierError::from)?,
        );
    }
    let port_claims =
        PortClaims::new(port_families, port_endpoints).map_err(BinaryJoltVerifierError::from)?;
    let (keccak, bigint) = port_claims
        .join(
            keccak_prefix,
            (!bigint_claims.is_empty()).then_some(bigint_claims),
        )
        .map_err(BinaryJoltVerifierError::from)?;
    Ok(ClosedBigintClaims {
        keccak,
        bigint,
        increment,
    })
}
