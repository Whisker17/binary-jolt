//! Numerical kernels for projections and reductions over immutable auxiliary rows.

#[cfg_attr(
    not(feature = "cuda"),
    expect(dead_code, reason = "host planning uses the table declarations")
)]
mod folded;
pub(crate) mod launch;
mod plan;

#[cfg(all(test, feature = "cuda"))]
pub(crate) use folded::hosted_reduction;
pub(crate) use folded::FoldedReduction;

#[path = "records_projection.rs"]
pub mod records_projection;

use crate::device::encoding::limbs;
use crate::error::CudaError;
use binary_jolt_verifier::bitz::plan::PARTIAL_ROW_LOG;
use binary_jolt_verifier::stages::reduce::cycles::columns::PARTIALS;
use jolt_field::F128;
use launch::{AuxArgs, AuxOp};
use plan::{Plan, Projection};

const SYMBOL_LOG: usize = PARTIAL_ROW_LOG as usize;
const FIELD_WORDS: usize = 2;
const THREADS: usize = 256;
const _: () = assert!(PARTIALS == 1 << SYMBOL_LOG && PARTIALS == u128::BITS as usize);
const ROUND_BLOCKS: usize = 4096;
const ROUND_FIELDS: usize = 2;

trait Reduction {
    type Error: From<CudaError>;

    fn plan(&self) -> &Plan;
    fn point(&self) -> &[F128];
    fn point_mut(&mut self) -> &mut Vec<F128>;
    fn launch(&self, args: AuxArgs, endpoint: bool) -> Result<(), Self::Error>;
    fn prepare_lift(&self) -> Result<(), Self::Error>;
    fn prepare_endpoint(&self) -> Result<(), Self::Error>;
    fn read<const N: usize>(&self) -> Result<[F128; N], Self::Error>;

    fn endpoint(&self) -> Result<[F128; PARTIALS], Self::Error> {
        self.prepare_endpoint()?;
        self.project(self.plan().endpoint, true, F128::from_raw(1))?;
        self.read()
    }

    fn advance(&mut self, round: usize, bind: Option<F128>) -> Result<[F128; 2], Self::Error> {
        if let Some(challenge) = bind {
            self.point_mut().push(challenge);
        }
        emit_round(
            self.plan(),
            round,
            bind.map(|x| (0, limbs(x))),
            |args| self.launch(args, false),
            || self.prepare_lift(),
        )?;
        self.read()
    }

    fn project(
        &self,
        projection: Projection,
        endpoint: bool,
        gamma: F128,
    ) -> Result<(), Self::Error> {
        emit_projection(self.plan(), projection, endpoint, gamma, |args| {
            self.launch(args, endpoint)
        })
    }
}
fn emit_round<E>(
    plan: &Plan,
    round: usize,
    bind: Option<(u64, [u64; FIELD_WORDS])>,
    mut submit: impl FnMut(AuxArgs) -> Result<(), E>,
    lift: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    if let Some((challenge_device, challenge)) = bind.filter(|_| round == SYMBOL_LOG) {
        let (pairs, _, depth) = plan.round_geometry(SYMBOL_LOG - 1);
        let row_weight_base = plan.row_weight_base as u64;
        if pairs != 0 {
            submit(AuxArgs {
                count: pairs as u64,
                depth: depth as u64,
                row_weight_base,
                bound_weights: pairs as u64,
                challenge,
                challenge_device,
                operation: AuxOp::CompactWeights,
                ..AuxArgs::default()
            })?;
        }
        lift()?;
        submit(AuxArgs {
            count: plan.symbols as u64,
            terms: plan.terms.len() as u64,
            row_weight_base,
            bound_weights: pairs as u64,
            operation: AuxOp::Expand,
            ..AuxArgs::default()
        })?;
    }
    let (pairs, tiles, depth) = plan.round_geometry(round);
    let fold = bind.filter(|_| depth != 0 && pairs != 0);
    submit(AuxArgs {
        count: pairs as u64,
        tiles: tiles as u64,
        depth: depth.saturating_sub(1) as u64,
        challenge: fold.map_or([0; FIELD_WORDS], |(_, words)| words),
        challenge_device: fold.map_or(0, |(pointer, _)| pointer),
        operation: if fold.is_some() {
            AuxOp::BindRound
        } else {
            AuxOp::Round
        },
        ..AuxArgs::default()
    })?;
    if tiles > 1 {
        submit(AuxArgs {
            count: ROUND_FIELDS as u64,
            tiles: tiles as u64,
            operation: AuxOp::Reduce,
            ..AuxArgs::default()
        })?;
    }

    Ok(())
}

fn emit_projection<E>(
    plan: &Plan,
    projection: Projection,
    endpoint: bool,
    gamma: F128,
    mut submit: impl FnMut(AuxArgs) -> Result<(), E>,
) -> Result<(), E> {
    let tiles = projection.tiles() as u64;
    submit(AuxArgs {
        projection,
        tiles,
        operation: AuxOp::Project,
        ..AuxArgs::default()
    })?;
    submit(AuxArgs {
        projection,
        count: projection.rows,
        challenge: limbs(gamma),
        row_weight_base: plan.row_weight_base as u64,
        tiles,
        operation: if endpoint {
            AuxOp::Partials
        } else {
            AuxOp::Assemble
        },
        ..AuxArgs::default()
    })
}
