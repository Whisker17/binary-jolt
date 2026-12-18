#![expect(
    unsafe_code,
    reason = "BitZ kernels borrow the proof stream and its leased tables"
)]

use std::ffi::c_void;

use binary_jolt_integer::{ProofPrime, Residue};
use binary_jolt_transcript::schedule::{Failure, Op};
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use jolt_field::F128;
use thiserror::Error;

use crate::bitz::compact::folded::{
    addresses, enqueue_wire, montgomery, previous, FqRoundForm, RecordMetadata, RecordTables,
    SUCCESS,
};
use crate::bitz::compact::{CompactError, CompactLayout, FoldedRecords};
use crate::device::schedule::{Producer, ProducerStep, SchedulePlan};
use crate::device::{DeviceTable, GpuError, PlanError, ProofContext, Shape, TableId, BITZ_FRONT};
use crate::prime_word::{PrimeConstants, PrimeWord};

use super::launch::{QueryArgs, QueryOp};
use super::{QueryCapabilityError, QueryGeometry};

#[cfg(all(test, feature = "test-utils"))]
mod tests;

pub(crate) enum QueryInput<'a> {
    Native(&'a FoldedRecords),
    Borrowed(RecordTables<'a>, &'a RecordMetadata),
}

impl<'a> From<&'a FoldedRecords> for QueryInput<'a> {
    fn from(records: &'a FoldedRecords) -> Self {
        Self::Native(records)
    }
}

impl<'a> From<(RecordTables<'a>, &'a RecordMetadata)> for QueryInput<'a> {
    fn from((tables, metadata): (RecordTables<'a>, &'a RecordMetadata)) -> Self {
        Self::Borrowed(tables, metadata)
    }
}

#[derive(Debug, Error)]
pub(crate) enum QueryError {
    #[error(transparent)]
    Records(#[from] CompactError),
    #[error(transparent)]
    Geometry(#[from] QueryCapabilityError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

#[derive(Debug)]
pub(crate) struct FoldedQueryLayout {
    layout: IntegerLayout,
    geom: QueryGeometry,
    metadata: Option<TableId<F128>>,
    tables: [TableId<F128>; 5],
}

impl FoldedQueryLayout {
    pub(crate) fn declare(
        shape: &mut Shape,
        layout: &IntegerLayout,
        compact: &CompactLayout,
    ) -> Result<Self, QueryError> {
        if layout.is_bigint()
            && (compact.rectangles != layout.rectangles()
                || !compact.blocks().eq(layout.blocks().iter().copied()))
        {
            return Err(QueryCapabilityError::Layout.into());
        }
        let geom = QueryGeometry::plan(layout, compact)?;
        let metadata = (geom.wide_metadata != 0)
            .then(|| shape.table(geom.wide_metadata, BITZ_FRONT..=BITZ_FRONT))
            .transpose()?;
        let tables = [
            shape.table(geom.coordinates, BITZ_FRONT..=BITZ_FRONT)?,
            shape.table(geom.class_weights, BITZ_FRONT..=BITZ_FRONT)?,
            shape.table(geom.bank, BITZ_FRONT..=BITZ_FRONT)?,
            shape.table(geom.workspace, BITZ_FRONT..=BITZ_FRONT)?,
            shape.table(5, BITZ_FRONT..=BITZ_FRONT)?,
        ];
        Ok(Self {
            layout: layout.clone(),
            geom,
            metadata,
            tables,
        })
    }

    pub(crate) fn stage<'a, 'q>(
        &'a self,
        ctx: &ProofContext,
        fq: &ProofPrime<'q>,
        records: impl Into<QueryInput<'a>>,
        rho: &[Residue<'q>],
        lambdas: &[Residue<'q>],
        claim: Residue<'q>,
    ) -> Result<FoldedQuery<'a>, QueryError> {
        let [coords, weights, bank, workspace, result] = self.tables;
        let g = &self.geom;
        if rho.len() != g.log_slots || lambdas.len() != g.coordinates - g.log_slots {
            return Err(QueryCapabilityError::Layout.into());
        }
        let records = match records.into() {
            QueryInput::Native(tables) if !self.layout.is_bigint() => tables.into(),
            QueryInput::Borrowed(tables, m) if &self.layout == m.layout() => {
                tables.validate(m, fq, ctx)?;
                tables
            }
            _ => return Err(QueryCapabilityError::Layout.into()),
        };
        let draw = rho
            .iter()
            .chain(lambdas)
            .map(|&r| F128::from_raw(montgomery(fq, r).value()))
            .collect::<Vec<_>>();
        let zero = F128::from_raw(0);
        let initial = F128::from_raw(montgomery(fq, claim).value());
        Ok(FoldedQuery {
            layout: self,
            records,
            metadata: self
                .metadata
                .map(|id| ctx.reserve(id, g.wide_metadata))
                .transpose()?,
            constants: PrimeConstants::new(fq.modulus()),
            coords: DeviceTable::from_host(ctx, coords, &draw)?,
            weights: ctx.reserve(weights, g.class_weights)?,
            bank: ctx.reserve(bank, g.bank)?,
            workspace: ctx.reserve(workspace, g.workspace)?,
            result: DeviceTable::from_host(ctx, result, &[zero, zero, initial, zero, zero])?,
        })
    }
}

pub(crate) struct FoldedQuery<'a> {
    layout: &'a FoldedQueryLayout,
    records: RecordTables<'a>,
    metadata: Option<DeviceTable<F128>>,
    constants: PrimeConstants,
    coords: DeviceTable<F128>,
    weights: DeviceTable<F128>,
    bank: DeviceTable<F128>,
    workspace: DeviceTable<F128>,
    result: DeviceTable<F128>,
}

impl FoldedQuery<'_> {
    fn common(&self) -> [&DeviceTable<F128>; 10] {
        let [payload, classes, equations, terms, rectangles] = self.records.primary();
        [
            payload,
            classes,
            equations,
            terms,
            rectangles,
            &self.coords,
            &self.weights,
            &self.bank,
            &self.workspace,
            &self.result,
        ]
    }

    pub(crate) fn tables(&self) -> Vec<&DeviceTable<F128>> {
        self.common()
            .into_iter()
            .chain(self.records.secondary())
            .chain(&self.metadata)
            .collect()
    }
}

pub(crate) struct QueryProducer<'a>(
    pub(crate) &'a FoldedQuery<'a>,
    pub(crate) Vec<&'a DeviceTable<F128>>,
);

impl Producer for QueryProducer<'_> {
    fn inputs(&self) -> &[&DeviceTable<F128>] {
        &self.1
    }

    fn enqueue(&self, step: ProducerStep<'_>) -> Result<(i32, u8), Failure> {
        let kernel = self.0;
        let g = kernel.layout.geom;
        let (wire, stream) = step.destination();
        let [payload, classes, equations, terms, rectangles, coords, weights, bank, workspace, result] =
            addresses(&step, kernel.common())?;
        if step.modulus().map(|q| q.value()) != Some(kernel.constants.q.value()) {
            return Err(Failure::Sink);
        }
        let optional = |table: Option<&DeviceTable<F128>>| {
            table.map_or(Ok(0), |t| step.input(t).map(|ptr| ptr.addr() as u64))
        };
        let terminal = matches!(step.op(), Op::Absorb { .. });
        let round = match step.op() {
            Op::AbsorbRound { round, .. } if (round as usize) < g.log_bits => round as usize,
            Op::Absorb { values, .. } if values.len == 1 => g.log_bits,
            _ => return Err(Failure::Sink),
        };
        let previous = previous(&step, round)?;
        let p = [
            payload,
            classes,
            equations,
            terms,
            rectangles,
            coords,
            weights,
            bank,
            workspace,
            if terminal { wire.addr() as u64 } else { result },
            optional(kernel.records.secondary())?,
            optional(kernel.metadata.as_ref())?,
        ];
        let status = g.passes(round, kernel.constants, p, previous.addr() as u64, |args| {
            // SAFETY: the admitted query geometry bounds every leased pointer.
            SchedulePlan::bitz_launch("binary_jolt_launch_bitz_query", || unsafe {
                binary_jolt_launch_bitz_query(stream, args)
            })
        });
        if terminal || status != SUCCESS {
            return Ok((status, 0));
        }
        let status = enqueue_wire(
            stream,
            &kernel.constants,
            result,
            result + 32,
            previous,
            wire,
            FqRoundForm::Inner,
        );
        Ok((status, 2))
    }
}

impl QueryGeometry {
    fn passes(
        self,
        round: usize,
        constants: PrimeConstants,
        p: [u64; 12],
        previous: u64,
        mut launch: impl FnMut(&QueryArgs) -> i32,
    ) -> i32 {
        let mut status = SUCCESS;
        let mut pass = |bound: usize, operation, metadata| {
            if status == SUCCESS {
                status = launch(&QueryArgs {
                    constants,
                    p,
                    classes: self.classes as u64,
                    rectangles: self.rectangles as u64,
                    log_slots: self.log_slots as u64,
                    log_bits: self.log_bits as u64,
                    tiles: self.tiles as u64,
                    columns: self.columns as u64,
                    max_width: self.max_width as u64,
                    challenge: PrimeWord::default(),
                    bound: bound as u64,
                    operation,
                    reserved: u32::from(metadata),
                    challenge_slot: if matches!(operation, QueryOp::PrepareBind | QueryOp::Bind) {
                        previous
                    } else {
                        0
                    },
                });
            }
        };
        if let Some(bound) = round.checked_sub(1) {
            if bound < self.max_width.ilog2() as usize {
                pass(bound, QueryOp::PrepareBind, false);
            }
            pass(bound, QueryOp::Bind, false);
        } else {
            if self.wide_metadata != 0 {
                // The task grid writes all coefficients and scales before the first weight read.
                pass(0, QueryOp::PrepareBind, true);
            }
            for op in [QueryOp::Weights, QueryOp::Columns, QueryOp::Initialize] {
                pass(0, op, false);
            }
        }
        if round == self.log_bits {
            pass(round, QueryOp::Terminal, false);
        } else {
            pass(round, QueryOp::Round, false);
            pass(round, QueryOp::Reduce, false);
        }
        status
    }
}

unsafe extern "C" {
    fn binary_jolt_launch_bitz_query(stream: *mut c_void, args: *const QueryArgs) -> i32;
}
