//! Router folds, cycle outputs and device members.
//!
//! The device short router of batch `router.slots` and the device folds it
//! contracts.
//! The device computes the five folds at the `spartan.outer` cycle point
//! `r_1` when `router.slots` requests them.

use super::{BinaryProofState, Slot};
use crate::error::BinaryJoltProverError;
use crate::optimized::routers::{add_exit_fold, router_shapes};
use crate::plane::{BinaryWitnessView, DigitWord, TraceRef};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use binary_jolt_arith::BitLinearMap;
use binary_jolt_kernels::memory::{inc_lift, row_weights, RowWeight};
use binary_jolt_kernels::packed::scatter::ScatterPlan;
use binary_jolt_kernels::residency::{CpuResidency, Residency};
use binary_jolt_kernels::round::eq::eq_table;
use binary_jolt_kernels::router::fold::{fold_pass, FoldLayout, FoldOutput};
use binary_jolt_kernels::router::shape::RouterShape;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::{TraceGeometry, TraceView};
use binary_jolt_kernels::source::CycleSource;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::public::routes::{RouteTensors, VARIANT_COUNT_SOURCES};
use jolt_field::F128;
use jolt_kernels::{ApplyState, KernelError, LifecycleViolation};
use std::sync::Arc;

/// Router folds at the `spartan.outer` cycle point, held for the short router.
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum FoldState {
    Unwritten,
    Held(FoldTables),
    Taken,
}

#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct FoldTables {
    pub r_1: Vec<F128>,
    pub folds: Vec<Vec<F128>>,
}

/// A field buffer where the CPU backend keeps it: the host vector itself.
pub type CpuFieldBuffer = <CpuResidency as Residency>::Buffer<F128>;

impl<D: DigitWord> BinaryProofState<D> {
    /// The router shapes of a state built from `trace` and `routes`.
    pub(crate) fn router_shapes_of(
        trace: TraceRef<'_, D>,
        routes: &RouteTensors,
    ) -> Result<Vec<RouterShape>, KernelError<F128>> {
        router_shapes(trace.replay().layout(), trace.plane_view().layout, routes)
    }

    pub fn router_shapes(&self) -> Arc<[RouterShape]> {
        Arc::clone(&self.router_shapes)
    }

    /// Runs the fold on an unwritten state and passes its shapes, histograms and
    /// row weights to `read`. A held table has already released the histograms
    /// and row weights. Taken folds and a different cycle point also fail.
    pub fn fold_with_readout<R>(
        &mut self,
        common: BinaryWitnessView<'_>,
        r_1: &[F128],
        histogram_columns: &[usize],
        read: impl FnOnce(&[RouterShape], &FoldOutput) -> Result<R, KernelError<F128>>,
    ) -> Result<R, KernelError<F128>> {
        if self.fold_held_at(r_1)? {
            return Err(KernelError::Lifecycle {
                resource: "fold histograms",
                violation: LifecycleViolation::AlreadyTaken,
            });
        }
        self.run_fold(common, r_1, histogram_columns, read)
    }

    /// Shares held folds at the same cycle point. Building them here, with no
    /// histogram column, on an unwritten state is the reference-inner fallback.
    /// Taken folds or a different point are rejected before rebuilding.
    pub fn share_fold(
        &mut self,
        common: BinaryWitnessView<'_>,
        r_1: &[F128],
    ) -> Result<(), KernelError<F128>> {
        if self.fold_held_at(r_1)? {
            return Ok(());
        }
        self.run_fold(common, r_1, &[], |_, _| Ok(()))
    }

    /// Batch `router.slots`'s required take. A different point leaves the folds held; an
    /// unwritten state becomes taken while reporting the miss.
    pub fn take_fold(&mut self, r_1: &[F128]) -> Result<FoldTables, KernelError<F128>> {
        let _ = self.fold_held_at(r_1)?;
        match std::mem::replace(&mut self.fold, FoldState::Taken) {
            FoldState::Held(tables) => Ok(tables),
            FoldState::Unwritten => Err(KernelError::Lifecycle {
                resource: "fold tables",
                violation: LifecycleViolation::Unwritten,
            }),
            FoldState::Taken => Err(KernelError::Lifecycle {
                resource: "fold tables",
                violation: LifecycleViolation::AlreadyTaken,
            }),
        }
    }

    fn fold_held_at(&self, r_1: &[F128]) -> Result<bool, KernelError<F128>> {
        match &self.fold {
            FoldState::Held(tables) if tables.r_1 != r_1 => Err(KernelError::Lifecycle {
                resource: "fold tables",
                violation: LifecycleViolation::PointMismatch,
            }),
            FoldState::Held(_) => Ok(true),
            FoldState::Taken => Err(KernelError::Lifecycle {
                resource: "fold tables",
                violation: LifecycleViolation::AlreadyTaken,
            }),
            FoldState::Unwritten => Ok(false),
        }
    }

    fn run_fold<R>(
        &mut self,
        common: BinaryWitnessView<'_>,
        r_1: &[F128],
        histogram_columns: &[usize],
        read: impl FnOnce(&[RouterShape], &FoldOutput) -> Result<R, KernelError<F128>>,
    ) -> Result<R, KernelError<F128>> {
        let trace = self.prepare_source()?;
        let plan = self.source.plan()?;
        let shapes = Arc::clone(&self.router_shapes);
        let mut values = vec![Vec::new(); shapes.len()];
        if let Some(variant_cycles) = common.variant_cycles {
            let counts = variant_cycles.map(|count| count as usize);
            *values
                .get_mut(Router::Variant.index())
                .ok_or(KernelError::InvariantViolation {
                    reason: "Variant shape is absent",
                })? =
                FoldLayout::byte_bucket_values(&counts, FoldLayout::DEFAULT_BYTE_BUCKET_LIMIT);
        }
        let layout =
            FoldLayout::new(&trace, &shapes, &values).map_err(BinaryJoltKernelError::from)?;
        let mut output = fold_pass(&trace, &shapes, r_1, &plan, &layout, histogram_columns)
            .map_err(BinaryJoltKernelError::from)?;
        if common.layout.configuration().ap() {
            let branch = Router::Branch.index();
            let (Some(shape), Some(fold)) = (shapes.get(branch), output.folds.get_mut(branch))
            else {
                return Err(KernelError::InvariantViolation {
                    reason: "Branch shape is absent",
                });
            };
            add_exit_fold(common.bytecode.rows(), &output.ra_fold, shape, fold)?;
        }
        if self
            .straddle_counts
            .iter()
            .any(|support| !support.is_empty())
        {
            let index = Router::Variant.index();
            let shape = &shapes[index];
            let fold = &mut output.folds[index];
            for (source, counts) in VARIANT_COUNT_SOURCES
                .into_iter()
                .zip(self.straddle_counts.iter())
            {
                for (cycle, count) in counts.entries_in(0..common.cycle_count()) {
                    let selector = trace
                        .source()
                        .digit(trace.source().layout().variant(), cycle)
                        .ok_or(KernelError::geometry(
                            "straddle count cycle lacks a Variant selector",
                        ))?;
                    fold[shape.fold_index(source, selector)] +=
                        count * eq_index(r_1, cycle).map_err(KernelError::backend)?;
                }
            }
        }
        let readout = read(&shapes, &output)?;
        // Both callers of `run_fold` reach here only after `fold_held_at` found the fold unwritten.
        self.fold = FoldState::Held(FoldTables {
            r_1: r_1.to_vec(),
            folds: output.folds,
        });
        Ok(readout)
    }

    /// Shares the Inc lift, building it if the router did not publish one.
    pub fn inc_lift(&mut self, r_bit: &[F128]) -> Result<Arc<CpuFieldBuffer>, KernelError<F128>> {
        self.prepare_inc_lift(r_bit)?;
        self.slots.inc.share(r_bit)
    }

    pub fn take_inc(&mut self, r_bit: &[F128]) -> Result<Arc<CpuFieldBuffer>, KernelError<F128>> {
        self.prepare_inc_lift(r_bit)?;
        self.slots.inc.take(r_bit)
    }

    fn prepare_inc_lift(&mut self, r_bit: &[F128]) -> Result<(), KernelError<F128>> {
        if !self.slots.inc.is_unwritten() {
            return Ok(());
        }
        if r_bit.len() != u64::BITS.ilog2() as usize {
            return Err(KernelError::geometry(
                "Inc lift requires six bit coordinates",
            ));
        }
        let weights: [F128; 64] = eq_table(r_bit, None).try_into().map_err(|_: Vec<F128>| {
            KernelError::InvariantViolation {
                reason: "Inc lift requires 64 bit weights",
            }
        })?;
        let lift = BitLinearMap::new(&weights);
        let values = inc_lift(
            self.prepare_source()?.as_ref(),
            TraceLayout::inc_word(),
            &lift,
        )
        .map_err(BinaryJoltKernelError::from)?;
        self.slots.inc.publish(r_bit.to_vec(), Arc::new(values));
        Ok(())
    }

    pub fn take_router_weights(
        &mut self,
        point: &[F128],
        plan: &ScatterPlan<TraceView<D>>,
    ) -> Result<CpuFieldBuffer, KernelError<F128>> {
        Self::take_row_weights(&mut self.slots.router_weights, point, plan)
    }

    pub(super) fn take_row_weights(
        slot: &mut Slot<Arc<CpuFieldBuffer>>,
        point: &[F128],
        plan: &ScatterPlan<TraceView<D>>,
    ) -> Result<CpuFieldBuffer, KernelError<F128>> {
        match slot.take(point) {
            Ok(handle) => {
                Arc::try_unwrap(handle).map_err(|_| slot.error(LifecycleViolation::InUse))
            }
            Err(KernelError::Lifecycle {
                violation: LifecycleViolation::Unwritten,
                ..
            }) => row_weights(plan, RowWeight::Eq(point))
                .map_err(BinaryJoltKernelError::from)
                .map_err(Into::into),
            Err(error) => Err(error),
        }
    }
}

/// Installs the device root for the router folds.
pub struct TakeRouterSlots;

impl<D: DigitWord> ApplyState<TakeRouterSlots> for BinaryProofState<D> {
    type Output = Result<(), BinaryJoltProverError>;
    fn apply_state(&mut self, _: TakeRouterSlots) -> Self::Output {
        Ok(())
    }
}

/// Begins batch `router.cycles`: takes its device router member, whose completion the
/// stage's result then decides; see `BinaryProofState::take_routers`.
pub struct TakeRouters;

impl<D: DigitWord> ApplyState<TakeRouters> for BinaryProofState<D> {
    type Output = Result<(), BinaryJoltProverError>;
    fn apply_state(&mut self, _: TakeRouters) -> Self::Output {
        Ok(())
    }
}

impl<D: DigitWord> BinaryProofState<D> {}
