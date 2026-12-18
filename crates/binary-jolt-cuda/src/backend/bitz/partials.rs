#[cfg(feature = "cuda")]
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
#[cfg(feature = "cuda")]
use binary_jolt_verifier::bitz::exponent::PublicInput;
use binary_jolt_verifier::bitz::plan::Levels;
use jolt_field::F128;

#[cfg(feature = "cuda")]
use crate::bitz::launch::{
    binary_jolt_launch_bitz_partial_resident_columns,
    binary_jolt_launch_bitz_partial_tensor_subsets, binary_jolt_launch_bitz_partial_zero_rows,
    BitzBitViewArgs, ResidentColumnArgs, TensorSubsetArgs, ZeroRowsArgs,
};
#[cfg(feature = "cuda")]
use crate::device::launch::{blocks_for, MAX_BLOCKS};
#[cfg(feature = "cuda")]
use crate::device::schedule::SchedulePlan;
#[cfg(feature = "cuda")]
use crate::device::whir::AuxiliaryRows;
use crate::device::{DeviceTable, GpuError, ProofContext};
use crate::device::{PlanError, Shape, TableId};
#[cfg(feature = "cuda")]
use crate::prime_word::PrimeConstants;

#[cfg(feature = "cuda")]
use super::{device_error, BitzError};
use crate::device::BITZ_FRONT;

#[cfg(feature = "cuda")]
// The field view tracks use of the row lease by the partials and tree kernels.
pub(super) fn row_fields(rows: &DeviceTable<[u64; 4]>) -> DeviceTable<F128> {
    let fields = DeviceTable::new(rows.ctx.clone(), rows.lease.clone(), rows.len() * 2);
    if rows.is_read_only() {
        fields.into_read_only()
    } else {
        fields
    }
}

#[cfg(feature = "cuda")]
pub(super) fn auxiliary_view(table: &DeviceTable<F128>, bit_offset: u64) -> BitzBitViewArgs {
    BitzBitViewArgs {
        p: [table.device().addr() as u64, 0, 0, 0],
        rectangles: 0,
        bit_offset,
        compact: 0,
    }
}

#[derive(Debug)]
pub(super) struct PartialLayout {
    factors: TableId<F128>,
    subsets: TableId<F128>,
    terminal: TableId<F128>,
    capacities: [usize; 3],
}

impl PartialLayout {
    pub(super) fn declare(shape: &mut Shape, levels: &Levels) -> Result<Self, PlanError> {
        let r = levels
            .as_slice()
            .iter()
            .map(|level| level.r())
            .max()
            .unwrap_or_default();
        let rows = 1usize
            .checked_shl(u32::from(r))
            .ok_or(PlanError::Overflow)?;
        let width = rows.min(8);
        let entries = (rows / width)
            .checked_mul(1 << width)
            .ok_or(PlanError::Overflow)?;
        let columns = levels.terminal().map_or(1, |level| level.columns());
        Ok(Self {
            factors: shape.table((usize::from(r) * 2).max(1), BITZ_FRONT..=BITZ_FRONT)?,
            subsets: shape.table(entries, BITZ_FRONT..=BITZ_FRONT)?,
            terminal: shape.table(columns, BITZ_FRONT..=BITZ_FRONT)?,
            capacities: [(usize::from(r) * 2).max(1), entries, columns],
        })
    }

    pub(super) fn bind(&self, ctx: &ProofContext) -> Result<[DeviceTable<F128>; 3], GpuError> {
        let [factors, subsets, terminal] = self.capacities;
        Ok([
            ctx.reserve(self.factors, factors)?,
            ctx.reserve(self.subsets, subsets)?,
            ctx.reserve(self.terminal, terminal)?,
        ])
    }

    #[cfg(feature = "cuda")]
    #[expect(
        unsafe_code,
        reason = "partial kernels borrow the checked folded arena leases"
    )]
    pub(super) fn compute(
        &self,
        ctx: &ProofContext,
        input: &PublicInput<'_, '_>,
        first: BitzBitViewArgs,
        inputs: &[&DeviceTable<F128>],
        auxiliary: Option<(&AuxSource, &AuxiliaryRows)>,
    ) -> Result<Vec<u128>, BitzError> {
        let tensors = input.level_tensors()?;
        let levels = input.levels;
        let constants = PrimeConstants::new(input.prime.modulus());
        if !constants.valid()
            || !levels.admits_modulus(constants.q.value())
            || (levels.len() > 1) != auxiliary.is_some()
            || auxiliary.is_some_and(|(source, rows)| {
                source.layout() != &levels.aux_layout()
                    || rows.table().is_read_only()
                    || !ctx.same_context(&rows.table().ctx)
                    || rows.table().len() != 1usize << source.geometry().log_rows
            })
            || !(3..=4).contains(&inputs.len())
            || first.compact != 1
            || first.rectangles == 0
            || first.bit_offset != 0
            || first.p[inputs.len()..].iter().any(|&p| p != 0)
            || inputs
                .iter()
                .zip(first.p)
                .any(|(t, p)| !ctx.same_context(&t.ctx) || t.device().addr() as u64 != p)
        {
            return Err(BitzError::Shape);
        }
        let auxiliary = auxiliary.map(|(source, rows)| (source.layout(), row_fields(rows.table())));
        if let Some((_, rows)) = &auxiliary {
            let words = (rows.len() * 2) as u64;
            let args = ZeroRowsArgs {
                output: rows.device().addr() as u64,
                offset: 0,
                words,
                blocks: blocks_for(words).map_err(device_error)?,
                reserved: 0,
            };
            ctx.launch("BitZ auxiliary zero", [rows].into_iter(), |stream| {
                // SAFETY: the mutable auxiliary lease holds every addressed word.
                SchedulePlan::bitz_launch("binary_jolt_launch_bitz_partial_zero_rows", || unsafe {
                    binary_jolt_launch_bitz_partial_zero_rows(stream, &raw const args)
                })
            })?;
        }
        for (index, &level) in levels.as_slice().iter().enumerate() {
            let r = usize::from(level.r());
            let rows = 1usize << r;
            let width = rows.min(8);
            let groups = rows / width;
            let tensor = tensors.get(index).ok_or(BitzError::Shape)?;
            let mut factors: Vec<_> = tensor
                .factors()
                .get(..r)
                .ok_or(BitzError::Shape)?
                .iter()
                .flatten()
                .map(|&factor| {
                    F128::from_raw(
                        input
                            .prime
                            .to_canonical(input.prime.mul(factor, input.prime.radix())),
                    )
                })
                .collect();
            if factors.is_empty() {
                factors.push(F128::from_raw(0));
            }
            let factors = DeviceTable::from_host(ctx, self.factors, &factors)?.into_read_only();
            if factors.len() < (r * 2).max(1)
                || !factors.is_read_only()
                || !ctx.same_context(&factors.ctx)
            {
                return Err(BitzError::Shape);
            }
            let subsets = ctx.reserve(self.subsets, groups * (1 << width))?;
            let args = TensorSubsetArgs {
                constants,
                factors: factors.device().addr() as u64,
                tables: subsets.device().addr() as u64,
                rows: rows as u64,
                row_log: u32::from(level.r()),
                width: width as u32,
                blocks: (groups as u64).min(MAX_BLOCKS) as u32,
                reserved: 0,
            };
            ctx.launch(
                "BitZ partial subsets",
                [&factors, &subsets].into_iter(),
                |stream| {
                    // SAFETY: the factors are Montgomery words and the subsets lease fits the lookup table.
                    SchedulePlan::bitz_launch(
                        "binary_jolt_launch_bitz_partial_tensor_subsets",
                        || unsafe {
                            binary_jolt_launch_bitz_partial_tensor_subsets(stream, &raw const args)
                        },
                    )
                },
            )?;

            let columns = level.columns();
            let terminal = level
                .is_terminal()
                .then(|| ctx.reserve(self.terminal, columns))
                .transpose()?;
            let output = if let Some(terminal) = &terminal {
                (terminal, 0)
            } else {
                let (layout, rows) = auxiliary.as_ref().ok_or(BitzError::Shape)?;
                let table = layout.tables().get(index).ok_or(BitzError::Shape)?;
                (rows, table.offset() / 64)
            };
            let (view, aux_input) = if let Some(previous) = index.checked_sub(1) {
                let (layout, rows) = auxiliary.as_ref().ok_or(BitzError::Shape)?;
                let table = layout.tables().get(previous).ok_or(BitzError::Shape)?;
                (auxiliary_view(rows, table.offset()), Some(rows))
            } else {
                (first, None)
            };
            let args = ResidentColumnArgs {
                view,
                tables: subsets.device().addr() as u64,
                output: output.0.device().addr() as u64,
                output_word: output.1,
                rows: rows as u64,
                columns: columns as u64,
                width: width as u32,
                blocks: blocks_for(columns as u64).map_err(device_error)?,
            };
            ctx.launch(
                "BitZ partial columns",
                inputs
                    .iter()
                    .copied()
                    .chain(aux_input)
                    .chain([&subsets, output.0]),
                |stream| {
                    // SAFETY: the descriptor places consecutive tables in disjoint source and destination ranges.
                    SchedulePlan::bitz_launch(
                        "binary_jolt_launch_bitz_partial_resident_columns",
                        || unsafe {
                            binary_jolt_launch_bitz_partial_resident_columns(
                                stream,
                                &raw const args,
                            )
                        },
                    )
                },
            )?;
            if let Some(table) = terminal {
                let partials = table
                    .into_read_only()
                    .to_host()?
                    .into_iter()
                    .map(|field| field.to_raw())
                    .collect::<Vec<_>>();
                input.check_target(
                    input.levels.terminal().ok_or(BitzError::Shape)?,
                    tensors.last().ok_or(BitzError::Shape)?,
                    &partials,
                )?;
                return Ok(partials);
            }
        }
        Err(BitzError::Shape)
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
