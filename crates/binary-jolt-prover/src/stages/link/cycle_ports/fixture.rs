//! The port-link fixture interface: explicit cycle cells and the provers
//! over them, for tests that drive a link member directly.

use super::{LinkColumn, PortLinkProver, PortLinkRecord};
use crate::stages::link::words::LinkDense;
use crate::stages::router::cycles::links::{backend, missing, LinkGroup, LinkSource};
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_verifier::claims::router_cycle::ports::PortCells;
use binary_jolt_verifier::points::PointsError;
use binary_jolt_verifier::stages::router::cycles::ports::{
    ClassLink, ClassLinkDraw, FlagLink, FlagLinkDraw,
};
use jolt_field::{Zero, F128};
use jolt_sumcheck::SumcheckError;
use std::sync::Arc;

/// The cycle cells the port links of one key read. Each member builds the
/// tables of the sources it reads from these cells.
pub struct PortCycleColumns {
    rounds: usize,
    cycles: Vec<PortCells>,
}

impl PortCycleColumns {
    pub fn new(cycles: &[PortCells]) -> Result<Self, SumcheckError<F128>> {
        if !cycles.len().is_power_of_two() {
            return Err(backend(PointsError::Dimension {
                expected: cycles.len().next_power_of_two(),
                actual: cycles.len(),
            }));
        }
        Ok(Self {
            rounds: cycles.len().trailing_zeros() as usize,
            cycles: cycles.to_vec(),
        })
    }

    fn column(&self, source: LinkSource) -> Result<LinkColumn, SumcheckError<F128>> {
        let dense = |cell: &dyn Fn(&PortCells) -> F128| {
            LinkColumn::Dense(Arc::new(LinkDense::new(
                self.cycles.iter().map(cell).collect(),
            )))
        };
        Ok(match source {
            LinkSource::Advice => {
                let advice = (self.cycles.iter().enumerate())
                    .filter(|(_, cells)| !cells.advice.is_zero())
                    .map(|(cycle, cells)| (cycle, cells.advice))
                    .collect();
                LinkColumn::Support(
                    CycleSupport::from_entries(advice).map_err(SumcheckError::backend)?,
                )
            }
            LinkSource::Inc => dense(&|cells| cells.inc_link),
            LinkSource::Register(register) => dense(&|cells| cells.register(register)),
            LinkSource::Imm => dense(&|cells| cells.imm),
            LinkSource::Code | LinkSource::Address => {
                return Err(missing("the reference port columns hold no straddle cells"))
            }
        })
    }
}

impl PortLinkProver {
    /// `LinkCycle_P` with outputs `W_f…, Inc, registers, Advice, Imm, count_P`.
    /// Returns an error unless live record cycles are strictly increasing.
    pub fn flag(
        link: &FlagLink,
        draw: &FlagLinkDraw,
        r_bit: &[F128],
        trace: &PortCycleColumns,
        records: &[PortLinkRecord],
    ) -> Result<Self, SumcheckError<F128>> {
        let group = LinkGroup::flag(link, draw, (r_bit, trace.rounds), records)?;
        Self::build(group, trace.rounds, |source| trace.column(source))
    }

    /// `LinkCycle_{B,c}` with outputs `W_c, Inc, registers`.
    pub fn class(
        link: &ClassLink,
        draw: &ClassLinkDraw,
        trace: &PortCycleColumns,
        records: &[PortLinkRecord],
    ) -> Result<Self, SumcheckError<F128>> {
        let group = LinkGroup::class(link, draw, trace.rounds, records)?;
        Self::build(group, trace.rounds, |source| trace.column(source))
    }
}
