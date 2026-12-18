//! Binary Jolt protocol stages in execution order.
// The shared derive supplies a type name; Binary Jolt's batch labels are protocol names.
//
// This is `jolt_prover::impl_stage_prover!` with hosted members: the driver
// takes the members queued for its host, records through a
// `HostedRecorder` and publishes their outcomes. With no member queued the
// recorder forwards every call and the transcript is the upstream driver's.
use crate::recorder::StreamRecorder;
use hosted::{HostedProver, HostedRecorder};
use jolt_field::JoltField;
use jolt_kernels::{KernelContext, WitnessPlane};
use jolt_prover::ProverError;
use jolt_sumcheck::{RecordedSumcheck, RoundScheduler, SumcheckRecorder};
use jolt_transcript::{FieldTranscript, ProverTranscript};

/// Typed claims and opening order of a binary proof stage.
pub trait StageAggregates<F: JoltField>: Sized {
    type Plane: WitnessPlane<F>;
    type InputClaims;
    type InputPoints;
    type Challenges;
    type OutputClaims;
    type OutputPoints;

    fn curate_opening_values(
        &self,
        claims: &Self::OutputClaims,
        points: &Self::OutputPoints,
    ) -> Result<Vec<F>, ProverError<F>>;
}

/// Proves a binary stage with the hosted members registered in the proof state.
pub trait StageProver<F: JoltField, B: ?Sized, S>: StageAggregates<F> {
    #[expect(
        clippy::too_many_arguments,
        reason = "ordered stage inputs and transcript"
    )]
    fn prove<Rec, T>(
        &self,
        kernels: &mut KernelContext<'_, F, B, Self::Plane, S>,
        scheduler: &mut dyn RoundScheduler<F>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
        recorder: Rec,
        transcript: &mut T,
    ) -> Result<Proved<F, Self, Rec::Proof>, ProverError<F>>
    where
        Rec: SumcheckRecorder<F>,
        T: FieldTranscript<F> + ProverTranscript,
    {
        self.prove_with_self_checks(
            kernels,
            scheduler,
            inputs,
            input_points,
            challenges,
            recorder,
            transcript,
            true,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "ordered stage inputs and diagnostic policy"
    )]
    fn prove_with_self_checks<Rec, T>(
        &self,
        kernels: &mut KernelContext<'_, F, B, Self::Plane, S>,
        scheduler: &mut dyn RoundScheduler<F>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
        recorder: Rec,
        transcript: &mut T,
        self_checks: bool,
    ) -> Result<Proved<F, Self, Rec::Proof>, ProverError<F>>
    where
        Rec: SumcheckRecorder<F>,
        T: FieldTranscript<F> + ProverTranscript,
    {
        self.prove_with_recorder(
            kernels,
            scheduler,
            inputs,
            input_points,
            challenges,
            |members| HostedRecorder::new(recorder, members),
            transcript,
            self_checks,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "ordered stage inputs and diagnostic policy"
    )]
    fn prove_stream<'a, T>(
        &self,
        kernels: &mut KernelContext<'_, F, B, Self::Plane, S>,
        scheduler: &mut dyn RoundScheduler<F>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
        recorder: StreamRecorder<'a>,
        transcript: &mut T,
        self_checks: bool,
    ) -> Result<(Self::OutputClaims, Self::OutputPoints), ProverError<F>>
    where
        StreamRecorder<'a>: SumcheckRecorder<F>,
        T: FieldTranscript<F> + ProverTranscript,
    {
        let proved = self.prove_with_recorder(
            kernels,
            scheduler,
            inputs,
            input_points,
            challenges,
            |members| HostedRecorder::stream(recorder, members),
            transcript,
            self_checks,
        )?;
        Ok((proved.output_claims, proved.output_points))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "ordered stage inputs and diagnostic policy"
    )]
    fn prove_with_recorder<Rec, T>(
        &self,
        kernels: &mut KernelContext<'_, F, B, Self::Plane, S>,
        scheduler: &mut dyn RoundScheduler<F>,
        inputs: &Self::InputClaims,
        input_points: &Self::InputPoints,
        challenges: &Self::Challenges,
        make_recorder: impl FnOnce(Vec<Box<dyn HostedProver>>) -> HostedRecorder<Rec>,
        transcript: &mut T,
        self_checks: bool,
    ) -> Result<Proved<F, Self, Rec::Proof>, ProverError<F>>
    where
        Rec: SumcheckRecorder<F>,
        T: FieldTranscript<F> + ProverTranscript;
}

pub struct Proved<F: JoltField, Batch: StageAggregates<F>, P> {
    pub recorded: RecordedSumcheck<F, P>,
    pub output_claims: Batch::OutputClaims,
    pub output_points: Batch::OutputPoints,
    pub final_claim: F,
}

macro_rules! impl_binary_stage_prover {
    (
        label = $label:literal,
        hosting = $hosting:expr,
        driver = { plane = $plane:ty, $(native_inc = |$inc_claims:ident| $inc:expr,)? },
        batch = $batch:ident,
        label = $generated_label:literal,
        $($members:tt)*
    ) => {
        impl_binary_stage_prover! {
            label = $label,
            hosting = $hosting,
            driver = {
                plane = $plane,
                curate = |__batch, __claims, __points| {
                    ::core::result::Result::Ok(__batch.opening_values(__claims))
                },
                $(native_inc = |$inc_claims| $inc,)?
            },
            batch = $batch,
            label = $generated_label,
            $($members)*
        }
    };
    (
        label = $label:literal,
        hosting = $hosting:expr,
        driver = {
            plane = $plane:ty,
            curate = |$curate_batch:ident, $curate_claims:ident, $curate_points:ident| $curate_body:block,
            $(native_inc = |$inc_claims:ident| $inc:expr,)?
        },
        batch = $batch:ident,
        label = $generated_label:literal,
        aggregates = {
            input_claims = $input_claims:ident,
            input_points = $input_points:ident,
            output_claims = $output_claims:ident,
            output_points = $output_points:ident,
            challenges = $challenges_ty:ident,
        },
        shape = $shape:ident,
        members = [
            $({ name: $member:ident, relation: $relation:ident, presence: $presence:ident },)+
        ]
    ) => {
        impl<F: ::jolt_field::JoltField> $crate::stages::StageAggregates<F> for $batch<F> {
            type Plane = $plane;
            type InputClaims = $input_claims<F>;
            type InputPoints = $input_points<F>;
            type Challenges = $challenges_ty<F>;
            type OutputClaims = $output_claims<F>;
            type OutputPoints = $output_points<F>;

            fn curate_opening_values(
                &self,
                $curate_claims: &Self::OutputClaims,
                $curate_points: &Self::OutputPoints,
            ) -> ::core::result::Result<::std::vec::Vec<F>, ::jolt_prover::ProverError<F>> {
                let $curate_batch = self;
                let _ = ($curate_batch, $curate_points);
                $curate_body
            }
        }

        impl<B, S> $crate::stages::StageProver<::jolt_field::F128, B, S>
            for $batch<::jolt_field::F128>
        where
            B: ?Sized
                $(+ ::jolt_kernels::PrepareKernelWithPlane<
                    ::jolt_field::F128, $relation<::jolt_field::F128>, $plane, S
                >)+,
            S: ::jolt_prover::driver::DriverState
                + ::jolt_kernels::ExternalState
                + ::jolt_kernels::ApplyState<
                    $crate::state::TakeHosted,
                    Output = Result<
                        ::std::vec::Vec<::std::boxed::Box<dyn $crate::stages::hosted::HostedProver>>,
                        ::jolt_sumcheck::SumcheckError<::jolt_field::F128>,
                    >,
                >
                + ::jolt_kernels::ApplyState<$crate::state::PublishHosted, Output = Result<(), ::jolt_sumcheck::SumcheckError<::jolt_field::F128>>>
                + 'static,
        {
            fn prove_with_recorder<Rec, T>(
                &self,
                kernels: &mut ::jolt_kernels::KernelContext<'_, ::jolt_field::F128, B, $plane, S>,
                scheduler: &mut dyn ::jolt_sumcheck::RoundScheduler<::jolt_field::F128>,
                inputs: &Self::InputClaims,
                input_points: &Self::InputPoints,
                challenges: &Self::Challenges,
                make_recorder: impl FnOnce(
                    ::std::vec::Vec<::std::boxed::Box<dyn $crate::stages::hosted::HostedProver>>,
                ) -> $crate::stages::hosted::HostedRecorder<Rec>,
                transcript: &mut T,
                self_checks: bool,
            ) -> ::core::result::Result<
                $crate::stages::Proved<::jolt_field::F128, Self, Rec::Proof>,
                ::jolt_prover::ProverError<::jolt_field::F128>,
            >
            where
                Rec: ::jolt_sumcheck::SumcheckRecorder<::jolt_field::F128>,
                T: ::jolt_transcript::FieldTranscript<::jolt_field::F128>
                    + ::jolt_transcript::ProverTranscript,
            {
                type __JoltField = ::jolt_field::F128;
                let __stage_span =
                    ::tracing::info_span!(concat!($label, "::prove")).entered();
                let __hosted = if let Some(batch) = $hosting {
                    kernels.apply_state($crate::state::TakeHosted(batch))?
                } else {
                    ::std::vec::Vec::new()
                };
                let mut recorder = make_recorder(__hosted);
                let (__batch, __coefficients) =
                    self.begin_batch(inputs, challenges, &mut recorder, transcript)?;
                recorder.schedule(&__batch, transcript)?;
                recorder.record_native_head(__batch.claimed_sum, transcript)?;

                let ($(mut $member,)+) = ($(
                    ::jolt_prover::__stage_member!(
                        prepare $presence $member, $relation, kernels, self,
                        inputs, input_points, challenges
                    ),
                )+);
                let mut __groups: ::std::vec::Vec<::jolt_kernels::BoxedSumcheckGroup<__JoltField, S>> =
                    ::std::vec::Vec::new();
                $(::jolt_prover::__stage_member!(take $presence $member, kernels, __groups);)+

                ::jolt_prover::__stage_flame!(
                    concat!($label, "_prepared"),
                    kernels.session(),
                    &__groups,
                    [$($presence $member),+]
                );

                let mut __members: ::std::vec::Vec<::jolt_sumcheck::RoundMember<'_, __JoltField>> =
                    [$(::jolt_prover::__stage_member!(round_slot $presence $member, $relation),)+]
                        .into_iter()
                        .flatten()
                        .collect();
                let mut __registrations: ::std::vec::Vec<::jolt_sumcheck::RoundGroup<'_, __JoltField>> =
                    __groups
                        .iter_mut()
                        .map(|__group| ::jolt_sumcheck::RoundGroup {
                            rounds: &mut **__group as &mut dyn ::jolt_sumcheck::GroupedRounds<__JoltField>,
                            labels: ::jolt_sumcheck::RoundLabels {
                                prove: || ::tracing::info_span!(concat!($label, "::group_round")),
                                finish: || {
                                    ::tracing::info_span!(concat!($label, "::group_finish"))
                                },
                            },
                        })
                        .collect();
                let __proved = ::jolt_sumcheck::prove_batch_with_groups(
                    &__batch,
                    &mut __members,
                    &mut __registrations,
                    scheduler,
                    &mut recorder,
                    transcript,
                )?;
                ::core::mem::drop((__members, __registrations));

                let __output_points =
                    self.derive_opening_points(&__proved.challenges, input_points)?;
                if self_checks {
                    $(::jolt_prover::__stage_member!(
                        validate $presence $member, $relation, self, input_points, __output_points,
                        challenges
                    );)+
                }

                let __output_claims = $output_claims {
                    $($member: ::jolt_prover::__stage_member!(extract $presence $member, $relation, inputs),)+
                };
                for __group in __groups {
                    kernels.park_round_group(__group);
                }
                $(::jolt_prover::__stage_member!(park $presence $member, kernels);)+

                let __opening_values =
                    $crate::stages::StageAggregates::curate_opening_values(
                        self, &__output_claims, &__output_points
                    )?;
                ::jolt_prover::__stage_shape_check!($shape, self, __output_claims);

                if self_checks {
                    let __expected = self.expected_final_claim(
                        &__batch,
                        &__proved.challenges,
                        &__coefficients,
                        input_points,
                        &__output_claims,
                        &__output_points,
                        challenges,
                    )?;
                    if __expected != __proved.final_claim {
                        return ::core::result::Result::Err(
                            ::jolt_verifier::VerifierError::StageClaimSumcheckFailed {
                                stage: $label.to_string(),
                                reason: ::std::format!(
                                    "prover final claim {:?} disagrees with the expected output fold {:?}",
                                    __proved.final_claim,
                                    __expected,
                                ),
                            }
                            .into(),
                        );
                    }
                }

                let __native_inc = None$(.or_else(|| {
                    let $inc_claims = &__output_claims;
                    $inc
                }))?;
                let (__recorded, __outcomes) =
                    recorder.finish_hosted(&__opening_values, __native_inc, transcript)?;
                if let Some(batch) = $hosting {
                    kernels.apply_state($crate::state::PublishHosted {
                        batch,
                        outcomes: __outcomes,
                    })?;
                }
                ::core::result::Result::Ok($crate::stages::Proved {
                    recorded: __recorded,
                    output_claims: __output_claims,
                    output_points: __output_points,
                    final_claim: __proved.final_claim,
                })
            }
        }
    };
}

pub mod hosted;
#[rustfmt::skip]
pub mod spartan;
#[rustfmt::skip]
pub mod router;
#[rustfmt::skip]
pub mod memory;
#[rustfmt::skip]
pub mod reduce;

pub mod link;
