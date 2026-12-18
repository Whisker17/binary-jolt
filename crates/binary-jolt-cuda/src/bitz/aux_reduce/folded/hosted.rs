//! A hosted auxiliary member over the immutable WHIR row lease.

#[cfg(feature = "cuda")]
use std::ffi::c_void;

use binary_jolt_prover::stages::hosted::{device::HostedDeviceSpec, HostedProver};
use binary_jolt_verifier::bitz::{
    auxiliary::{reduce::DEGREE, AuxSource},
    leaves::AuxiliaryEndpoint,
};
use jolt_field::F128;
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};

#[cfg(feature = "cuda")]
use super::weights::window;
use super::{
    FoldedReduction, FoldedReductionError, Plan, PreparedSplits, ProjectionTables, Weights,
    FIELD_WORDS, SYMBOL_LOG,
};
use crate::bitz::aux_reduce::{
    launch::{AuxArgs, AuxOp},
    Reduction,
};
use crate::device::encoding::limbs;
use crate::device::schedule::ram::batch::BoundMember;
#[cfg(feature = "cuda")]
use crate::device::schedule::ram::batch::{LocalStep, Projection};
#[cfg(feature = "cuda")]
use crate::device::schedule::SchedulePlan;
use crate::device::DeviceTable;
use binary_jolt_transcript::schedule::Failure;

#[cfg(feature = "cuda")]
#[expect(
    unsafe_code,
    reason = "same launch ABI as the auxiliary projection backend"
)]
unsafe extern "C" {
    fn binary_jolt_launch_bitz_aux_reduce(stream: *mut c_void, args: *const AuxArgs) -> i32;
}

pub(crate) struct Member {
    plan: Plan,
    tables: [DeviceTable<F128>; 7],
    input: F128,
    degrees: Vec<usize>,
    point: Vec<F128>,
    next: Option<usize>,
}

enum Scales<'a> {
    Host(&'a [F128]),
    Resident(&'a DeviceTable<F128>, usize),
}

impl FoldedReduction {
    pub(crate) fn member(
        &self,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
        claims: &[AuxiliaryEndpoint],
        gammas: &[F128],
        input: F128,
        prepared: Option<PreparedSplits>,
    ) -> Result<Box<dyn HostedProver>, FoldedReductionError> {
        if claims.len() != gammas.len() {
            return Err(FoldedReductionError::Geometry);
        }
        Ok(Box::new(self.assemble(
            rows,
            source,
            claims,
            Scales::Host(gammas),
            input,
            prepared,
        )?))
    }

    pub(crate) fn joint_member(
        &self,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
        claims: &[AuxiliaryEndpoint],
        (draws, start): (&DeviceTable<F128>, usize),
        input: F128,
    ) -> Result<Member, FoldedReductionError> {
        if !draws.is_read_only()
            || !rows.ctx.same_context(&draws.ctx)
            || start
                .checked_add(claims.len())
                .is_none_or(|end| end > draws.len())
        {
            return Err(FoldedReductionError::Geometry);
        }
        self.assemble(
            rows,
            source,
            claims,
            Scales::Resident(draws, start),
            input,
            None,
        )
    }

    fn assemble(
        &self,
        rows: &DeviceTable<[u64; 4]>,
        source: &AuxSource,
        claims: &[AuxiliaryEndpoint],
        scales: Scales<'_>,
        input: F128,
        prepared: Option<PreparedSplits>,
    ) -> Result<Member, FoldedReductionError> {
        let ctx = &rows.ctx;
        let original = self.rows(ctx, rows, source)?;
        if prepared.as_ref().is_some_and(|batch| {
            batch.slot != self.descriptors || !batch.original.ctx.same_context(ctx)
        }) {
            return Err(FoldedReductionError::Geometry);
        }
        let terms = claims
            .iter()
            .flat_map(|claim| &claim.terms)
            .collect::<Vec<_>>();
        let (tables, marginals) = match prepared.filter(|batch| batch.matches(&original, &terms)) {
            Some(batch) => (batch.tables, Some(batch.marginals)),
            None => (self.prepare(ctx, &terms)?, None),
        };
        let ProjectionTables {
            plan,
            descriptors,
            coefficients,
        } = tables;
        let [_, _, lift, bank, _, replies] = plan.lengths.map(|len| len.div_ceil(FIELD_WORDS));
        let tables = [
            original,
            descriptors,
            coefficients,
            ctx.reserve(self.lift, lift)?,
            ctx.reserve(self.bank, bank)?,
            ctx.reserve(self.scratch, plan.joint_scratch())?,
            ctx.reserve(self.replies, replies)?,
        ];
        let member = Member {
            plan,
            tables,
            input,
            degrees: vec![DEGREE; source.variables()],
            point: Vec::with_capacity(source.variables()),
            next: Some(0),
        };
        let claims = claims
            .iter()
            .enumerate()
            .flat_map(|(index, claim)| std::iter::repeat_n(index, claim.terms.len()));
        for (&projection, index) in member.plan.terms.iter().zip(claims) {
            let gamma = match scales {
                Scales::Host(values) => values[index],
                Scales::Resident(draws, start) => {
                    crate::bitz::aux_reduce::emit_projection(
                        &member.plan,
                        projection,
                        false,
                        F128::from_raw(1),
                        |mut args| {
                            if matches!(args.operation, AuxOp::Assemble) {
                                args.challenge_device =
                                    super::weights::window(draws, start + index, 1)?;
                            }
                            Member::submit(&member.tables, args, false, None, Some(draws))
                        },
                    )?;
                    continue;
                }
            };
            if let Some(values) = &marginals {
                Member::submit(
                    &member.tables,
                    AuxArgs {
                        projection,
                        count: projection.rows,
                        challenge: limbs(gamma),
                        tiles: 1,
                        operation: AuxOp::Assemble,
                        ..AuxArgs::default()
                    },
                    false,
                    Some(values),
                    None,
                )?;
            } else {
                member.project(projection, false, gamma)?;
            }
        }
        Ok(member)
    }
}

impl Reduction for Member {
    type Error = FoldedReductionError;

    fn plan(&self) -> &Plan {
        &self.plan
    }
    fn point(&self) -> &[F128] {
        &self.point
    }
    fn point_mut(&mut self) -> &mut Vec<F128> {
        &mut self.point
    }

    fn prepare_lift(&self) -> Result<(), Self::Error> {
        Weights::lift(&self.tables[3], self.point())
    }

    fn prepare_endpoint(&self) -> Result<(), Self::Error> {
        Weights::endpoint(
            &self.tables[3],
            &self.point()[SYMBOL_LOG..],
            self.plan.endpoint,
        )
    }

    fn read<const N: usize>(&self) -> Result<[F128; N], Self::Error> {
        let reply = &self.tables[6];
        if N > reply.len() {
            return Err(FoldedReductionError::Geometry);
        }
        let view = DeviceTable::<F128>::new(reply.ctx.clone(), reply.lease.clone(), N);
        view.to_host()?
            .try_into()
            .map_err(|_| FoldedReductionError::Geometry)
    }

    fn launch(&self, args: AuxArgs, endpoint: bool) -> Result<(), Self::Error> {
        Self::submit(&self.tables, args, endpoint, None, None)
    }
}

impl Member {
    #[cfg(not(feature = "cuda"))]
    fn submit(
        _: &[DeviceTable<F128>; 7],
        _: AuxArgs,
        _: bool,
        _: Option<&DeviceTable<F128>>,
        _: Option<&DeviceTable<F128>>,
    ) -> Result<(), FoldedReductionError> {
        Err(FoldedReductionError::Geometry)
    }

    #[cfg(feature = "cuda")]
    #[expect(unsafe_code, reason = "the projection plan bounds every table range")]
    fn submit(
        inputs: &[DeviceTable<F128>; 7],
        mut args: AuxArgs,
        endpoint: bool,
        marginals: Option<&DeviceTable<F128>>,
        draws: Option<&DeviceTable<F128>>,
    ) -> Result<(), FoldedReductionError> {
        let mut tables = inputs.each_ref();
        if endpoint {
            tables.swap(2, 3);
        }
        args.p = tables.map(|table| table.device().addr() as u64);
        if let Some(values) = marginals {
            // A retained projection is one already reduced tile per row.
            tables[5] = values;
            args.p[5] = window(
                values,
                args.projection.row_base as usize,
                args.projection.rows as usize,
            )?;
        }
        inputs[0].ctx.launch(
            "BitZ hosted auxiliary",
            tables.into_iter().chain(draws),
            |stream| {
                // SAFETY: the plan sizes all seven tables, and launch holds their leases.
                SchedulePlan::bitz_launch("binary_jolt_launch_bitz_aux_reduce", || unsafe {
                    binary_jolt_launch_bitz_aux_reduce(stream, &raw const args)
                })
            },
        )?;
        Ok(())
    }
}

impl ProveRounds<F128> for Member {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if self.next.take() != Some(round)
            || round >= self.num_rounds()
            || bind.is_some() != (round != 0)
        {
            return Err(SumcheckError::backend(FoldedReductionError::Geometry));
        }
        let stored = self.advance(round, bind).map_err(SumcheckError::backend)?;
        self.next = Some(round + 1);
        Ok(CompressedPoly::new(stored.to_vec()).decompress(previous_claim))
    }

    fn finish_rounds(&mut self, bind: F128) -> Result<(), SumcheckError<F128>> {
        if self.next.take() != Some(self.num_rounds()) {
            return Err(SumcheckError::backend(FoldedReductionError::Geometry));
        }
        self.point.push(bind);
        Ok(())
    }
}

impl HostedProver for Member {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(HostedDeviceSpec::ResidentAuxiliary)
    }
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }
    fn input_claim(&self) -> F128 {
        self.input
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        if self.point.len() != self.num_rounds() {
            return Err(SumcheckError::backend(FoldedReductionError::Geometry));
        }
        self.endpoint()
            .map(Vec::from)
            .map_err(SumcheckError::backend)
    }
}

impl Member {
    pub(crate) fn bound(&self) -> BoundMember<'_> {
        BoundMember {
            inputs: self.tables.iter().collect(),
            emit: Box::new(move |step, local| {
                #[cfg(feature = "cuda")]
                {
                    self.emit(step, local)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (step, local);
                    Err(Failure::Sink)
                }
            }),
        }
    }

    #[cfg(feature = "cuda")]
    #[expect(
        unsafe_code,
        reason = "the composite producer holds each projection and draw slot"
    )]
    fn emit(&self, step: &Projection<'_, '_>, local: LocalStep) -> Result<(i32, u8), Failure> {
        use super::weights::Lift;
        use super::PARTIALS;
        use crate::bitz::aux_reduce::{emit_projection, emit_round};
        use crate::device::schedule::outer::Slots;
        use crate::device::schedule::{cuda_memcpy_async, MEMCPY_DEVICE_TO_DEVICE, SUCCESS};
        unsafe extern "C" {
            fn binary_jolt_launch_bitz_aux_indirect(
                stream: *mut c_void,
                args: *const Weights,
            ) -> i32;
            fn binary_jolt_launch_bitz_aux_indirect_lift(
                stream: *mut c_void,
                args: *const Lift,
            ) -> i32;
            fn binary_jolt_launch_bitz_aux_folded_round(
                stream: *mut c_void,
                args: *const AuxArgs,
            ) -> i32;
            fn binary_jolt_launch_bitz_aux_scale_round(
                stream: *mut c_void,
                source: *const c_void,
                coefficient: *const c_void,
                out: *mut c_void,
            ) -> i32;
        }
        macro_rules! launch {
            ($kernel:ident, $($arg:expr),+ $(,)?) => {
                SchedulePlan::bitz_launch(stringify!($kernel), || $kernel($($arg),+))
            };
        }
        let (out, stream) = step.destination();
        let source = self.tables[6].device();
        let check = |status| {
            if status == SUCCESS {
                Ok(())
            } else {
                Err(status)
            }
        };
        let mut pointers = self.tables.each_ref().map(|t| t.device().addr() as u64);
        let address = |i| step.draw(i).map(|p| p.addr() as u64);
        match local {
            LocalStep::Round(round) if round < self.degrees.len() => {
                let bind = if round == 0 {
                    None
                } else {
                    Some((address(round)?, [0; 2]))
                };
                let mut lift = Lift {
                    output: window(&self.tables[3], 0, PARTIALS / 8 * 256)
                        .map_err(|_| Failure::TableShape)?,
                    point: [[0; 2]; SYMBOL_LOG],
                };
                if round == SYMBOL_LOG {
                    for (i, value) in lift.point.iter_mut().enumerate() {
                        value[0] = address(i + 1)?;
                    }
                }
                let result = emit_round(
                    &self.plan,
                    round,
                    bind,
                    |mut args| {
                        args.p = pointers;
                        // SAFETY: the joint scratch includes the third, linear coefficient of every tile.
                        check(unsafe {
                            match args.operation {
                                AuxOp::Round | AuxOp::BindRound | AuxOp::Reduce => {
                                    launch!(
                                        binary_jolt_launch_bitz_aux_folded_round,
                                        stream,
                                        &raw const args,
                                    )
                                }
                                _ => launch!(
                                    binary_jolt_launch_bitz_aux_reduce,
                                    stream,
                                    &raw const args
                                ),
                            }
                        })
                    },
                    || {
                        // SAFETY: emit_round invokes the lift only after all seven challenge slots exist.
                        check(unsafe {
                            launch!(
                                binary_jolt_launch_bitz_aux_indirect_lift,
                                stream,
                                &raw const lift
                            )
                        })
                    },
                );
                let coefficient = step.draw(0)?;
                // SAFETY: a quadratic round writes three fields, including the omitted linear term.
                let status = result.err().unwrap_or_else(|| unsafe {
                    launch!(
                        binary_jolt_launch_bitz_aux_scale_round,
                        stream,
                        source,
                        coefficient,
                        out
                    )
                });
                Ok((status, DEGREE as u8))
            }
            LocalStep::Outputs {
                first: 0,
                len: PARTIALS,
            } => {
                let point = (SYMBOL_LOG + 1..=self.degrees.len())
                    .map(|i| address(i).map(|p| F128::from_raw(u128::from(p))))
                    .collect::<Result<Vec<_>, _>>()?;
                let weights = Weights::split(&self.tables[3], &point, self.plan.endpoint)
                    .map_err(|_| Failure::TableShape)?;
                // SAFETY: the point contains only addresses returned by the local projection.
                let status = unsafe {
                    launch!(
                        binary_jolt_launch_bitz_aux_indirect,
                        stream,
                        &raw const weights
                    )
                };
                if status != SUCCESS {
                    return Ok((status, 0));
                }
                pointers.swap(2, 3);
                let result = emit_projection(
                    &self.plan,
                    self.plan.endpoint,
                    true,
                    F128::from_raw(1),
                    |mut args| {
                        args.p = pointers;
                        // SAFETY: the row projection references the immutable oracle and the split equality table.
                        check(unsafe {
                            launch!(binary_jolt_launch_bitz_aux_reduce, stream, &raw const args)
                        })
                    },
                );
                // SAFETY: the coalesced sender reserves exactly PARTIALS output slots.
                let status = result.err().unwrap_or_else(|| unsafe {
                    cuda_memcpy_async(
                        out,
                        source,
                        PARTIALS * size_of::<F128>(),
                        MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                });
                Ok((status, 0))
            }
            _ => Err(Failure::TableShape),
        }
    }
}
