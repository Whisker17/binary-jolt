//! Binary records in public tile order, shared by the product and gather.

use super::{
    error, invalid, BinaryRecordGroup, BinaryRecordShape, BinaryRecordTable, RecordPrepareError,
};
use crate::bitz::bridge::sources::projection::cycle::Weights;
use crate::stages::hosted::device::{BinaryRecordSpec, HostedDeviceSpec};
use crate::stages::hosted::HostedProver;
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::family::dyadic_tiles::DyadicTiledTable;
use binary_jolt_kernels::link::{FusedRecordKernel, ProductTerm, RecordColumn};
use binary_jolt_verifier::stages::link::binary::gf::RecordReduction;
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundGroupKey, SumcheckError};
use jolt_verifier::VerifierError;

trait Record {
    fn ty(class: u8) -> RecordType;
    fn fields(&self) -> (Option<usize>, u64, u64);
}

impl Record for GfRecord {
    fn ty(class: u8) -> RecordType {
        RecordType::GfMultiply(class)
    }
    fn fields(&self) -> (Option<usize>, u64, u64) {
        (self.class(), self.cycle, self.high_increment())
    }
}

impl Record for CarrylessRecord {
    fn ty(class: u8) -> RecordType {
        RecordType::CarrylessMultiply(class)
    }
    fn fields(&self) -> (Option<usize>, u64, u64) {
        (self.class(), self.cycle, self.h())
    }
}

impl BinaryRecordTable {
    pub fn gf(records: &[GfRecord], shape: &BinaryRecordShape) -> Result<Self, RecordPrepareError> {
        Self::counted(records, shape)
    }

    pub fn carryless(
        records: &[CarrylessRecord],
        shape: &BinaryRecordShape,
    ) -> Result<Self, RecordPrepareError> {
        Self::counted(records, shape)
    }

    pub(crate) fn gf_tiled(
        records: &[GfRecord],
        shape: &BinaryRecordShape,
        tiles: &DyadicTiledTable<RecordType>,
    ) -> Result<Self, RecordPrepareError> {
        Self::tiled(records, shape, tiles)
    }

    pub(crate) fn carryless_tiled(
        records: &[CarrylessRecord],
        shape: &BinaryRecordShape,
        tiles: &DyadicTiledTable<RecordType>,
    ) -> Result<Self, RecordPrepareError> {
        Self::tiled(records, shape, tiles)
    }

    fn counted<R: Record>(
        records: &[R],
        shape: &BinaryRecordShape,
    ) -> Result<Self, RecordPrepareError> {
        let mut counts = [0u32; RecordType::BINARY_CLASSES];
        for record in records {
            let class = record
                .fields()
                .0
                .ok_or_else(|| error("invalid binary class"))?;
            counts[class] = counts[class]
                .checked_add(1)
                .ok_or_else(|| error("binary count overflow"))?;
        }
        let order = [0, 1, 2].map(R::ty);
        let tiles = DyadicTiledTable::from_counts(&order, &counts).map_err(error)?;
        Self::tiled(records, shape, &tiles)
    }

    fn tiled<R: Record>(
        records: &[R],
        shape: &BinaryRecordShape,
        tiles: &DyadicTiledTable<RecordType>,
    ) -> Result<Self, RecordPrepareError> {
        let rows = 1usize << shape.records();
        if R::ty(0).family().code() != shape.kind()
            || records.len() > rows
            || records.len() as u64 != tiles.live()
        {
            return Err(error("binary records disagree with live tiles"));
        }
        let mut high = BinaryRecordGroup::new(64, rows)?;
        let mut pointers = BinaryRecordGroup::new(shape.pointer().aux_columns(), rows)?;
        let mut ranks = [0, 1, 2].map(|class| {
            tiles
                .tiles()
                .iter()
                .filter(move |tile| tile.class_id == R::ty(class))
                .flat_map(|tile| tile.global_start..tile.global_start + (1 << tile.log_size))
        });
        for record in records {
            let (class, cycle, word) = record.fields();
            let rank = class
                .and_then(|class| ranks[class].next())
                .ok_or_else(|| error("binary call outside its public class"))?
                as usize;
            high.bits[rank] = word;
            for column in shape
                .pointer()
                .encoded_columns(usize::try_from(cycle).map_err(error)?)
                .map_err(error)?
            {
                pointers.set(rank, column, true)?;
            }
        }
        for column in shape.pointer().encoded_columns(0).map_err(error)? {
            for rank in records.len()..rows {
                pointers.set(rank, column, true)?;
            }
        }
        Ok(Self {
            groups: vec![high, pointers],
        })
    }

    pub fn inc_hi(&self, rank: usize) -> Result<u64, VerifierError> {
        self.word(rank)
    }

    pub fn word(&self, rank: usize) -> Result<u64, VerifierError> {
        self.groups
            .first()
            .filter(|group| group.width == 64)
            .and_then(|group| group.bits.get(rank))
            .copied()
            .ok_or_else(|| invalid("binary word outside table"))
    }

    pub fn cycle(&self, rank: usize, shape: &BinaryRecordShape) -> Result<usize, VerifierError> {
        let pointer = shape.pointer();
        let group = self
            .groups
            .get(1)
            .filter(|g| rank < g.rows && g.width == pointer.aux_columns())
            .ok_or_else(|| invalid("binary pointer outside table"))?;
        let mut cycle = 0;
        for chunk in pointer.chunks() {
            let columns = chunk.columns.clone();
            let digit = if columns.len() <= 64 {
                let value = group.packed_word(rank, columns.start, columns.len())
                    & (u64::MAX >> (64 - columns.len()));
                if value == 0 && pointer.is_affine() {
                    0
                } else if value.is_power_of_two() {
                    value.trailing_zeros() as usize + pointer.first_digit()
                } else {
                    return Err(invalid("invalid binary pointer digit"));
                }
            } else {
                let mut value = None;
                for (index, column) in columns.enumerate() {
                    if group.bit(rank, column)?
                        && value.replace(index + pointer.first_digit()).is_some()
                    {
                        return Err(invalid("invalid binary pointer digit"));
                    }
                }
                value
                    .or_else(|| pointer.is_affine().then_some(0))
                    .ok_or_else(|| invalid("missing binary pointer digit"))?
            };
            cycle |= digit << chunk.bits.start;
        }
        Ok(cycle)
    }
}

struct Member {
    kernel: FusedRecordKernel,
    input: F128,
    reduction: RecordReduction,
}

impl ProveRounds<F128> for Member {
    fn num_rounds(&self) -> usize {
        self.reduction.degrees().len()
    }
    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        let polynomial = self.kernel.prove_round(bind, round, previous_claim)?;
        super::scoped_round(&polynomial, self.reduction.degrees()[round])
    }
    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        self.kernel.finish_rounds(bind)
    }
}

impl HostedProver for Member {
    fn serial_group(&self) -> Option<&RoundGroupKey> {
        Some(self.kernel.serial_group())
    }
    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::BinaryRecord(BinaryRecordSpec {
            kernel: &self.kernel,
            first_output: RecordReduction::PUBLIC,
            reduction: &self.reduction,
        }))
    }
    fn absorbs_input(&self) -> bool {
        false
    }
    fn degrees(&self) -> &[usize] {
        self.reduction.degrees()
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Ok(self
            .kernel
            .endpoint()
            .map_err(SumcheckError::backend)?
            .into_iter()
            .skip(RecordReduction::PUBLIC)
            .collect())
    }
}

pub fn member(
    reduction: &RecordReduction,
    table: &BinaryRecordTable,
) -> Result<Box<dyn HostedProver>, VerifierError> {
    let shape = reduction.shape();
    table.check(shape).map_err(|e| invalid(e.to_string()))?;
    let rows = 1usize << shape.records();
    let live = reduction.live();
    let (omega, r_bit, coverage) = reduction.weights();
    let mut weights = vec![F128::zero(); live];
    Weights::new(&[omega], shape.records(), r_bit)?.fill(0, &mut weights)?;
    for weight in &mut weights {
        *weight += coverage;
    }
    let prefix = |values, tail| {
        RecordColumn::from_prefix(values, rows, tail).map_err(|e| invalid(e.to_string()))
    };
    let mut columns = vec![
        prefix(Vec::new(), F128::zero())?,
        if live == rows {
            prefix(Vec::new(), F128::one())?
        } else {
            prefix(vec![F128::one(); live], F128::zero())?
        },
        prefix(weights, F128::zero())?,
    ];
    let zero_columns = shape
        .pointer()
        .encoded_columns(0)
        .map_err(|e| invalid(e.to_string()))?
        .collect::<Vec<_>>();
    let mut tails = vec![F128::zero(); reduction.read_count()];
    let mut current = tails.clone();
    let mut values = reduction
        .reads()
        .iter()
        .map(|_| Vec::with_capacity(live))
        .collect::<Vec<_>>();
    // Evaluate all reads of a group together, including every hot bit in
    // a malformed record. A zero pointer is encoded explicitly in full mode.
    for (index, group) in table.groups.iter().enumerate() {
        if !shape.is_gf() && index == 0 {
            continue;
        }
        let mut support = vec![Vec::new(); group.width];
        let mut defaults = Vec::new();
        for (i, read) in reduction
            .reads()
            .iter()
            .enumerate()
            .filter(|(_, read)| read.group == index)
        {
            tails[i] = read.constant;
            if index == 1 {
                for &column in &zero_columns {
                    tails[i] += read.weights[column];
                }
            }
            defaults.push((i, read.constant));
            for (column, &weight) in read.weights.iter().enumerate() {
                if !weight.is_zero() {
                    support[column].push((i, weight));
                }
            }
        }
        for rank in 0..rows {
            for &(i, default) in &defaults {
                current[i] = default;
            }
            for column in (0..group.width).step_by(64) {
                let len = 64.min(group.width - column);
                let mut bits = group.packed_word(rank, column, len) & (u64::MAX >> (64 - len));
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    for &(i, weight) in &support[column + bit] {
                        current[i] += weight;
                    }
                    bits &= bits - 1;
                }
            }
            for &(i, _) in &defaults {
                if rank < live || current[i] != tails[i] {
                    values[i].resize(rank, tails[i]);
                    values[i].push(current[i]);
                }
            }
        }
    }
    for (stored, tail) in values.into_iter().zip(tails) {
        columns.push(prefix(stored, tail)?);
    }
    let terms = reduction
        .terms()
        .iter()
        .map(|term| ProductTerm {
            coefficient: term.coefficient,
            factors: term.factors.clone(),
        })
        .collect();
    let mut kernels = FusedRecordKernel::with_eq(
        shape.records(),
        columns,
        vec![terms],
        reduction.tau(),
        F128::one(),
    )
    .map_err(|e| invalid(e.to_string()))?;
    let kernel = kernels
        .pop()
        .ok_or_else(|| invalid("missing binary record kernel"))?;
    let input = kernel.initial_sum().map_err(|e| invalid(e.to_string()))?;
    Ok(Box::new(Member {
        kernel,
        input,
        reduction: reduction.clone(),
    }))
}
