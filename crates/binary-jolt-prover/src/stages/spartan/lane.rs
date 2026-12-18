//! Local prover driver and kernel registry for batch `spartan.outer` over
//! the one-lane relation.
mod direct;

use self::direct::{collect_direct, FastRow};
use crate::backend::delegate_kernels;
use crate::error::BinaryJoltProverError;
use crate::optimized::lane::SpartanOuterLanePrepare;
use crate::plane::{BinaryJoltPlane, BinaryWitnessView, DigitWord};
use crate::recorder::{ClaimRecorder, StreamRecorder};
use crate::stages::hosted::gf::TakeForms;
use crate::stages::hosted::{HostedProver, HostedRecorder};
use crate::stages::StageProver;
use crate::state::BinaryProofState;
use crate::state::{Host, HostMembers, MemberGroup};
use binary_jolt_arith::column::CONTROL_RESIDUAL;
use binary_jolt_arith::decode::CrossingControl;
use binary_jolt_kernels::outer::lane_rows::LaneSplit;
use binary_jolt_kernels::router::cycle::CycleSupport;
use binary_jolt_transcript::schedule::Output as Wire;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{VectorChallenges, VectorProver};
use binary_jolt_verifier::proof::BatchProof;
use binary_jolt_verifier::stages::spartan::lane::verify::LaneValues;
use binary_jolt_verifier::stages::spartan::lane::{self as spartan_lane, Output};
use binary_jolt_verifier::stages::spartan::lane::{
    SpartanLaneBatchChallenges, SpartanLaneBatchInputClaims, SpartanLaneBatchInputPoints,
    SpartanLaneBatchOutputClaims, SpartanLaneBatchOutputPoints, SpartanOuter,
};
use binary_jolt_verifier::statement::CheckedInputs;
use jolt_field::{JoltField, F128};
use jolt_kernels::KernelContext;
use jolt_kernels::{KernelError, KernelSlots, PrepareKernelWithPlane};
use jolt_sumcheck::{SequentialRounds, SumcheckRecorder};
use jolt_transcript::{FieldTranscript, ProverTranscript};

pub use binary_jolt_verifier::stages::spartan::lane::SpartanLaneBatchSumchecks;
#[derive(KernelSlots)]
pub struct SpartanLaneBatchKernels<F: JoltField, D: DigitWord = u64> {
    pub spartan_outer:
        Box<dyn PrepareKernelWithPlane<F, SpartanOuter<F>, BinaryJoltPlane, BinaryProofState<D>>>,
}
impl<D: DigitWord> Default for SpartanLaneBatchKernels<F128, D> {
    fn default() -> Self {
        Self {
            spartan_outer: Box::<SpartanOuterLanePrepare>::default(),
        }
    }
}
binary_jolt_verifier::spartan_lane_batch_sumchecks_members!(impl_binary_stage_prover label="spartan.outer", hosting=Some(Host::Outer), driver={plane=BinaryJoltPlane,},);

/// Proves batch `spartan.outer` at the checked cycle exponent: draws `tau`
/// and runs the lane zero-check. Invalid points or equations return a typed
/// error.
pub fn prove<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<(BatchProof<LaneValues>, Output), BinaryJoltProverError>
where
    SpartanLaneBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let (batch, challenges) = draw(checked, transcript, vectors)?;
    prove_drawn(&batch, &challenges, kernels, transcript)
}

/// Send the F2 nonce at the protected draw and the rounds at their absorbs.
pub fn prove_stream<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    vectors: &mut VectorProver,
    wire: &mut Wire,
) -> Result<Output, BinaryJoltProverError>
where
    SpartanLaneBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let (batch, challenges) = draw_stream(checked, kernels, transcript, vectors, wire)?;
    prove_drawn_stream(&batch, &challenges, kernels, transcript, wire)
}

/// Draw the whole F2 phase and queue its products before taking the outer members.
pub fn draw_stream<
    B: ?Sized,
    D: DigitWord,
    S: BitsCommitmentScheme,
    T: FieldTranscript<F128> + ProverTranscript,
>(
    checked: &CheckedInputs<'_, S>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    vectors: &mut VectorProver,
    wire: &mut Wire,
) -> Result<
    (
        SpartanLaneBatchSumchecks<F128>,
        SpartanLaneBatchChallenges<F128>,
    ),
    BinaryJoltProverError,
> {
    let product = kernels.apply_state(TakeForms);
    let (batch, tau) = spartan_lane::verify::draw_outer(
        checked.log_T(),
        &product.iter().map(|forms| forms.rounds).collect::<Vec<_>>(),
        transcript,
        &mut vectors.writing(|word| wire.append("spartan.f2", "nonce", &word.to_le_bytes())),
    )?;
    for (forms, tau) in product.into_iter().zip(tau) {
        kernels.apply_state(HostMembers {
            group: MemberGroup::Products,
            members: vec![forms.member(&tau)?],
        });
    }
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    Ok((batch, challenges))
}

/// Continue after the backend has drawn the outer challenges.
pub fn prove_drawn_stream<B: ?Sized, D: DigitWord, T: FieldTranscript<F128> + ProverTranscript>(
    batch: &SpartanLaneBatchSumchecks<F128>,
    challenges: &SpartanLaneBatchChallenges<F128>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    wire: &mut Wire,
) -> Result<Output, BinaryJoltProverError>
where
    SpartanLaneBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let (_, output) = run(batch, challenges, kernels, transcript, |members| {
        HostedRecorder::stream(
            StreamRecorder::new(wire, "spartan.outer").derived_inputs(),
            members,
        )
    })?;
    Ok(output)
}

/// The draws of batch `spartan.outer` before its rounds: `tau` through
/// `vectors`, then the batch challenges.
pub fn draw<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    transcript: &mut T,
    vectors: &mut impl VectorChallenges<T>,
) -> Result<
    (
        SpartanLaneBatchSumchecks<F128>,
        SpartanLaneBatchChallenges<F128>,
    ),
    BinaryJoltProverError,
> {
    let batch = spartan_lane::verify::from_log_T(checked.log_T(), transcript, vectors)?;
    let challenges = batch
        .draw_challenges(transcript)
        .map_err(BinaryJoltVerifierError::from)?;
    Ok((batch, challenges))
}

/// Runs the rounds of batch `spartan.outer` after [`draw`] on the CPU.
pub fn prove_drawn<B: ?Sized, D: DigitWord, T: FieldTranscript<F128> + ProverTranscript>(
    batch: &SpartanLaneBatchSumchecks<F128>,
    challenges: &SpartanLaneBatchChallenges<F128>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
) -> Result<(BatchProof<LaneValues>, Output), BinaryJoltProverError>
where
    SpartanLaneBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let (rounds, output) = run(batch, challenges, kernels, transcript, |members| {
        HostedRecorder::new(ClaimRecorder::derived_inputs(), members)
    })?;
    let values = output.claims.spartan_outer.clone();
    Ok((BatchProof { rounds, values }, output))
}

fn run<
    B: ?Sized,
    D: DigitWord,
    T: FieldTranscript<F128> + ProverTranscript,
    R: SumcheckRecorder<F128>,
>(
    batch: &SpartanLaneBatchSumchecks<F128>,
    challenges: &SpartanLaneBatchChallenges<F128>,
    kernels: &mut KernelContext<'_, F128, B, BinaryJoltPlane, BinaryProofState<D>>,
    transcript: &mut T,
    make_recorder: impl FnOnce(Vec<Box<dyn HostedProver>>) -> HostedRecorder<R>,
) -> Result<(R::Proof, Output), BinaryJoltProverError>
where
    SpartanLaneBatchSumchecks<F128>: StageProver<F128, B, BinaryProofState<D>>,
{
    let inputs = SpartanLaneBatchInputClaims {
        spartan_outer: Default::default(),
    };
    let points = batch.empty_input_points();
    let self_checks = kernels.session().prover_self_checks();
    let proved = batch.prove_with_recorder(
        kernels,
        &mut SequentialRounds,
        &inputs,
        &points,
        challenges,
        make_recorder,
        transcript,
        self_checks,
    )?;
    let output = Output {
        claims: proved.output_claims,
        points: proved.output_points,
    };
    Ok((proved.recorded.proof, output))
}

/// Every cycle's lane as the outer member reads it, from the proof's witness.
pub fn lane_split<D: DigitWord>(
    session: &BinaryProofState<D>,
    witness: BinaryWitnessView<'_>,
) -> Result<LaneSplit, KernelError<F128>> {
    let reader = session.cycle_reader(witness)?;
    let _lanes = tracing::info_span!("lane.inputs").entered();
    let cycles = reader.common().cycle_count();
    #[cfg(feature = "test-utils")]
    let straddle_disabled =
        binary_jolt_verifier::public::routes::straddle_control_disabled_for_test();
    #[cfg(not(feature = "test-utils"))]
    let straddle_disabled = false;

    let [load, store] = session.straddle_counts.as_ref();
    let combined;
    let overrides = if straddle_disabled || (load.is_empty() && store.is_empty()) {
        None
    } else if load.is_empty() {
        Some(store)
    } else if store.is_empty() {
        Some(load)
    } else {
        combined = CycleSupport::merge(&[load, store]);
        Some(&combined)
    };

    if let Ok(bits) = reader.common().bits() {
        if bits.len() >= cycles {
            if let (Some((digits, packed, _)), Ok(columns)) = (
                reader.canonical_trace_inputs(bits),
                reader.trace_base_columns(0, cycles),
            ) {
                let layout = reader.common().layout();
                let config = layout.configuration();
                let lowest_address = layout.lowest_address();
                let bytecode = reader.common().bytecode().rows();
                let ap = config.ap();
                let fast_rows: Vec<Option<FastRow>> = bytecode
                    .iter()
                    .map(|fetched| {
                        fetched.variant.map(|variant| FastRow {
                            fall_through_pc: fetched.fall_through_pc,
                            imm: fetched.imm,
                            pc_plus_imm: fetched.pc_plus_imm,
                            variant,
                            exit_branch: ap && fetched.exit,
                        })
                    })
                    .collect();
                let control_bit = 1_u64 << CrossingControl::BIT;
                let (base_xor, base_and_not, override_xor) = if straddle_disabled {
                    (0, control_bit, 0)
                } else {
                    (0, 0, control_bit)
                };
                let tail_start = reader.constant_tail();
                let split = if config.zicclsm() {
                    collect_direct::<true, D>(
                        cycles,
                        tail_start,
                        digits,
                        packed,
                        &columns,
                        bytecode,
                        &fast_rows,
                        config,
                        lowest_address,
                        base_xor,
                        base_and_not,
                        override_xor,
                        overrides,
                    )
                } else {
                    collect_direct::<false, D>(
                        cycles,
                        tail_start,
                        digits,
                        packed,
                        &columns,
                        bytecode,
                        &fast_rows,
                        config,
                        lowest_address,
                        base_xor,
                        base_and_not,
                        override_xor,
                        overrides,
                    )
                };
                return split.map_err(KernelError::backend);
            }
        }
    }

    let mask = 1 << (CONTROL_RESIDUAL + CrossingControl::BIT);
    if straddle_disabled {
        return LaneSplit::collect(cycles, |cycle| {
            let mut lane = reader.lane(cycle)?;
            lane.0[0] &= !mask;
            Ok::<_, BinaryJoltProverError>(lane.lane_values())
        })
        .map_err(KernelError::backend);
    }
    let lane = |cycle| reader.lane(cycle).map(|lane| lane.lane_values());
    LaneSplit::collect_with_overrides(cycles, lane, overrides, |cycle| {
        let mut lane = reader.lane(cycle)?;
        lane.0[0] ^= mask;
        Ok(lane.lane_values())
    })
    .map_err(KernelError::backend)
}

binary_jolt_verifier::spartan_lane_batch_sumchecks_members!(delegate_kernels stage=spartan_outer,);
