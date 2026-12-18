mod layout;

pub(crate) use layout::ReduceLayouts;

use crate::device::telemetry::Phase;
use std::error::Error;
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::DigitWord;
use binary_jolt_prover::prover::backend::ReduceCyclesInputs;
use binary_jolt_prover::prover::{CpuBackend, CpuKernels, ProvingBackend};
use binary_jolt_prover::recorder::StreamRecorder;
use binary_jolt_prover::stages::hosted::device::{
    FamilyBankRecipe, FamilyReductionSpec, HostedDeviceSpec,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::reduce::cycles::family::prove_column_values_stream;
use binary_jolt_prover::stages::StageProver;
use binary_jolt_prover::state::{Host, PublishHosted, RestoreHosted, TakeHosted};
#[cfg(any(not(test), feature = "cuda"))]
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_transcript::schedule::Output as WireOutput;
use binary_jolt_transcript::schedule::{Failure, Run, Values};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::proof::BitsColumns;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::stages::reduce::cycles::family::{FamilyMember, TensorClaim};
use binary_jolt_verifier::stages::reduce::cycles::verify::{from_upstream, Inputs, Output};
use binary_jolt_verifier::stages::reduce::cycles::ReduceCyclesBatchChallenges;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::F128;
use jolt_sumcheck::SequentialRounds;

use super::{CudaSession, StagedRows};
use crate::device::schedule::reduce_family::{FamilyDeclaration, FamilyProgram};
use crate::device::schedule::reduce_natives::NativesInputs;
#[cfg(feature = "cuda")]
use crate::device::schedule::reduce_natives::PrelaunchedRound0;
use crate::device::schedule::ScheduleError;
use crate::device::whir::{ResidentTraceRows, RowsClaim};
#[cfg(feature = "test-utils")]
use crate::device::Shape;
#[cfg(all(test, not(feature = "cuda")))]
use layout::scratch_transcript;
use layout::{CyclesLayout, CyclesSchedule};

type Proved = (BitsColumns, Output);

#[cfg(feature = "cuda")]
type EarlyRound0 = Option<PrelaunchedRound0>;
#[cfg(not(feature = "cuda"))]
type EarlyRound0 = ();

const BATCH: &str = "reduce.cycles";

fn device_error(error: impl Error + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(error))
}

fn relation_error() -> BinaryJoltProverError {
    device_error(ScheduleError::Op {
        op_index: 0,
        kind: Failure::ClaimShape,
    })
}

impl StagedRows {
    pub(super) fn can_replace(&self) -> bool {
        self.claim.retired() || (self.cpu_committed && Arc::strong_count(&self.owner) == 1)
    }
}

impl CudaSession<'_> {
    /// The number of cycle-reduction batches completed on the device.
    pub fn reduce_cycles_work(&self) -> usize {
        self.reduce_runs.load(Ordering::Relaxed)
    }

    pub(super) fn keep_rows_after_commit(&self) -> bool {
        self.shape.expand_layout().is_some() || self.shape.has_reduce_cycles()
    }

    pub(super) fn rows_for_expansion(&self, native: &[BitsRow]) -> Option<StagedRows> {
        let _ = self.shape.expand_layout()?;
        let mut staged = self.staged.lock().unwrap_or_else(PoisonError::into_inner);
        let holds = |rows: &StagedRows| rows.holds(self.context.whir_workspace(), native);
        if self.shape.has_reduce_cycles() {
            let rows = staged.as_ref().filter(|&rows| holds(rows))?;
            return Some(StagedRows {
                host: Arc::clone(&rows.host),
                claim: rows.claim.share(),
                owner: Arc::clone(&rows.owner),
                cpu_committed: rows.cpu_committed,
            });
        }
        staged.take_if(|rows| holds(rows))
    }

    pub(super) fn mark_cpu_reduce_rows(&self, owner: Option<&Arc<()>>) {
        if !self.shape.has_reduce_cycles() {
            return;
        }
        let mut staged = self.staged.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(rows) = staged
            .as_mut()
            .filter(|rows| owner.is_some_and(|owner| Arc::ptr_eq(owner, &rows.owner)))
        {
            rows.cpu_committed = true;
        }
    }

    pub(super) fn prove_reduce_cycles<
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
        D: DigitWord,
    >(
        &self,
        checked: &CheckedInputs<'_, S>,
        kernels: &mut CpuKernels<'_, D>,
        (transcript, out): (&mut T, &mut WireOutput),
        inputs: ReduceCyclesInputs<'_>,
        families: impl FnOnce(&mut T) -> Result<Vec<TensorClaim>, BinaryJoltProverError>,
        host: impl FnOnce(
            Vec<TensorClaim>,
            &mut T,
            &mut CpuKernels<'_, D>,
        ) -> Result<(), BinaryJoltProverError>,
    ) -> Result<Proved, BinaryJoltProverError> {
        let Some((layout, rows)) = self.admit_reduce_cycles(checked, &inputs) else {
            self.allow_host(BATCH)?;
            return tracing::info_span!("cuda.reduce_cycles.cpu").in_scope(|| {
                CpuBackend.reduce_cycles_stream(
                    checked,
                    kernels,
                    (transcript, out),
                    inputs,
                    families,
                    host,
                )
            });
        };
        if transcript
            .device_duplex()
            .map_err(BinaryJoltVerifierError::from)?
            .is_none()
        {
            self.allow_host(BATCH)?;
            return tracing::info_span!("cuda.reduce_cycles.cpu").in_scope(|| {
                CpuBackend.reduce_cycles_stream(
                    checked,
                    kernels,
                    (transcript, out),
                    inputs,
                    families,
                    host,
                )
            });
        }
        let inputs = from_upstream(
            checked,
            inputs.router_slots,
            inputs.router_cycles,
            inputs.memory_read,
            inputs.memory_value,
            inputs.memory_bytecode,
        )?
        .with_bridge(inputs.bridge);

        let mut hosted = Vec::new();
        #[cfg(feature = "cuda")]
        let mut prelaunched = None;
        #[cfg(not(feature = "cuda"))]
        let prelaunched = ();
        let (challenges, selection) = stage_prelude(transcript, |trial| {
            let claims = families(trial)?;
            let challenges = inputs
                .batch
                .draw_challenges(trial)
                .map_err(BinaryJoltVerifierError::from)?;
            tracing::info_span!("cuda.reduce_cycles.host_prepare")
                .in_scope(|| host(claims, trial, kernels))?;
            hosted = kernels
                .apply_state(TakeHosted(Host::Reduction))
                .map_err(device_error)?;
            let selection = match (&layout.family, hosted.as_slice()) {
                (_, []) => Some((&layout.native, None, None)),
                (Some(family), [member]) => {
                    let log_t = checked.log_T();
                    let tables = &family.tables;
                    match family_recipes(&rows.host, member.as_ref(), log_t) {
                        Ok((drawn, recipes))
                            if drawn.log_committed_sheets()
                                == checked.families().placement().log_committed_sheets()
                                && drawn.trace_columns() == checked.layout().columns() =>
                        {
                            #[cfg(feature = "cuda")]
                            {
                                prelaunched = self.try_prelaunch_round0(
                                    layout,
                                    &family.schedule,
                                    &inputs,
                                    &challenges,
                                    &rows,
                                    drawn.input_claim(),
                                    trial.integer_prover_transcript(),
                                )?;
                            }
                            match build_family_program(tables, &rows.host, drawn, recipes) {
                                Ok(program) => {
                                    Some((&family.schedule, Some((tables, program)), Some(drawn)))
                                }
                                Err(error) if has_resident_family(&hosted) => {
                                    return Err(device_error(error));
                                }
                                Err(_) => None,
                            }
                        }
                        Ok(_) => None,
                        Err(error) if has_resident_family(&hosted) => {
                            return Err(device_error(error));
                        }
                        Err(_) => None,
                    }
                }
                _ => None,
            };
            if selection.is_none() {
                #[cfg(feature = "cuda")]
                if let Some(pre) = prelaunched.take() {
                    pre.discard().map_err(device_error)?;
                }
                if has_resident_family(&hosted) {
                    return Err(device_error(ScheduleError::Unsupported {
                        op_index: 0,
                        op: "resident family reduction requires device reduce.cycles",
                    }));
                }
                self.allow_host(BATCH)?;
            }
            Ok((challenges, selection))
        })?;
        crate::device::telemetry::phase(Phase::Drawn);
        let Some((schedule, family, witness_family)) = selection else {
            return prove_drawn(self, inputs, &challenges, hosted, kernels, transcript, out);
        };
        let Some(native) = layout.admit_inputs(&inputs, &challenges) else {
            if has_resident_family(&hosted) {
                return Err(device_error(ScheduleError::Unsupported {
                    op_index: 0,
                    op: "resident family reduction cannot fall back to CPU reduce.cycles",
                }));
            }
            self.allow_host(BATCH)?;
            return prove_drawn(self, inputs, &challenges, hosted, kernels, transcript, out);
        };
        let rows_handle = ResidentTraceRows::new(&self.context, &rows.claim, rows.host.len())
            .map_err(device_error)?;
        let head = CyclesLayout::head(&inputs, &challenges)?;
        let values = schedule.values(&head, witness_family.map(FamilyMember::input_claim))?;
        let transcript = transcript.integer_prover_transcript();
        crate::device::telemetry::phase(Phase::Preparation);
        self.mark_host_quiet();
        let run = self.run_reduce_cycles(
            schedule,
            &native,
            &rows_handle,
            &rows.host,
            family.as_ref().map(|(tables, program)| (*tables, program)),
            transcript,
            &values,
            prelaunched,
        )?;
        let (proved, terminal) = schedule.finish(
            run,
            &inputs,
            &challenges,
            &head,
            witness_family,
            values,
            transcript,
            out,
        )?;
        crate::device::telemetry::phase(Phase::Publication);
        if let Some(terminal) = terminal {
            let member = hosted.pop().ok_or_else(relation_error)?;
            let outcomes = PublishHosted::from_device(
                Host::Reduction,
                vec![member],
                &proved.1.point,
                vec![terminal],
                None,
            )
            .map_err(device_error)?;
            kernels.apply_state(outcomes).map_err(device_error)?;
            self.note_reduce_family_completion();
            self.record_strict_bigint_family_reduction(kernels.session().proof_scope())
                .map_err(device_error)?;
        }
        let _ = self.reduce_runs.fetch_add(1, Ordering::Relaxed);
        Ok(proved)
    }

    /// Proves deferred column reduction directly from the session's resident committed
    /// WHIR arena rows without reading `rows.host` or calling CPU `prove_columns`.
    pub(super) fn prove_reduce_columns<T: PreparedTranscript>(
        &self,
        member: &FamilyMember,
        point: &[F128],
        columns: &[F128],
        coefficient: F128,
        residual: F128,
        transcript: (&mut T, &mut WireOutput),
    ) -> Result<Option<ColumnsClaim>, BinaryJoltProverError> {
        let cycles = 1usize
            .checked_shl(u32::try_from(member.log_t()).map_err(|_| relation_error())?)
            .ok_or_else(relation_error)?;
        let committed_sheets = 1usize
            .checked_shl(
                u32::try_from(member.log_committed_sheets()).map_err(|_| relation_error())?,
            )
            .ok_or_else(relation_error)?;
        let expected_rows = cycles
            .checked_mul(committed_sheets)
            .ok_or_else(relation_error)?;
        let claim = self
            .staged
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .filter(|rows| !rows.claim.retired() && rows.claim.rows() == expected_rows)
            .map(|rows| rows.claim.share());
        let Some(claim) = claim else {
            return Err(device_error(ScheduleError::Unsupported {
                op_index: 0,
                op: "resident column reduction missing committed rows for member geometry",
            }));
        };
        let trace_sheets = columns.len() / SHEET_COLUMNS;
        if columns.len() != member.trace_columns() || trace_sheets > committed_sheets {
            return Err(relation_error());
        }
        let rows_handle =
            ResidentTraceRows::new(&self.context, &claim, expected_rows).map_err(device_error)?;
        let mut values = Vec::with_capacity(member.committed_columns());
        values.extend_from_slice(columns);
        if trace_sheets < committed_sheets {
            self.context.whir_workspace().overwriting_expansion(|| {
                for sheet in trace_sheets..committed_sheets {
                    let sheet_cols = rows_handle
                        .evaluate_sheet(sheet, cycles, point)
                        .map_err(device_error)?;
                    values.extend_from_slice(&sheet_cols);
                }
                Ok::<(), BinaryJoltProverError>(())
            })?;
        }
        prove_column_values_stream(
            member,
            point,
            columns,
            values,
            coefficient,
            residual,
            transcript,
        )
        .map(Some)
    }

    fn admit_reduce_cycles<S: BitsCommitmentScheme>(
        &self,
        checked: &CheckedInputs<'_, S>,
        inputs: &ReduceCyclesInputs<'_>,
    ) -> Option<(&CyclesLayout, ReductionRows)> {
        let layout = self
            .shape
            .reduce_layouts_for(checked.families())
            .cycles
            .as_ref()?;
        let native = inputs.witness.bits().ok()?;
        if !layout.admits(
            checked.layout(),
            checked.log_T(),
            checked.families().has_live_records(),
        ) {
            return None;
        }
        let staged = self.staged.lock().unwrap_or_else(PoisonError::into_inner);
        let rows = staged
            .as_ref()
            .filter(|rows| rows.holds(self.context.whir_workspace(), native))?;
        Some((
            layout,
            ReductionRows {
                claim: rows.claim.share(),
                host: Arc::clone(&rows.host),
            },
        ))
    }

    #[cfg(feature = "cuda")]
    #[expect(
        clippy::too_many_arguments,
        reason = "prelaunch validates the same inputs run_reduce_cycles uses"
    )]
    fn try_prelaunch_round0(
        &self,
        layout: &CyclesLayout,
        schedule: &CyclesSchedule,
        inputs: &Inputs,
        challenges: &ReduceCyclesBatchChallenges<F128>,
        rows: &ReductionRows,
        family_claim: F128,
        transcript: &BinaryJoltTranscript,
    ) -> Result<Option<PrelaunchedRound0>, BinaryJoltProverError> {
        let Some(native) = layout.admit_inputs(inputs, challenges) else {
            return Ok(None);
        };
        let head = CyclesLayout::head(inputs, challenges)?;
        let values = schedule.values(&head, Some(family_claim))?;
        let rows_handle = ResidentTraceRows::new(&self.context, &rows.claim, rows.host.len())
            .map_err(device_error)?;
        // Drop any lingering expanded trace before leasing REDUCE_CYCLES arena tables.
        self.context.whir_workspace().overwriting_expansion(|| {
            schedule
                .composite
                .prelaunch_round0(&self.context, &native, &rows_handle, transcript, &values)
                .map(Some)
                .map_err(device_error)
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the graph and its host model share the prepared inputs"
    )]
    fn run_reduce_cycles(
        &self,
        schedule: &CyclesSchedule,
        native: &NativesInputs<'_>,
        rows: &ResidentTraceRows<'_>,
        host_rows: &[BitsRow],
        family: Option<(&FamilyDeclaration, &FamilyProgram)>,
        transcript: &BinaryJoltTranscript,
        values: &Values,
        prelaunched: EarlyRound0,
    ) -> Result<Run, BinaryJoltProverError> {
        self.context.whir_workspace().overwriting_expansion(|| {
            let span = tracing::info_span!("cuda.reduce_cycles.prepare").entered();
            let prepared_family = family
                .map(|(declaration, program)| {
                    declaration.prepare(&self.context, program, self.stream.as_deref())
                })
                .transpose()
                .map_err(device_error)?;
            #[cfg(feature = "cuda")]
            let prepared = match prelaunched {
                Some(pre) => schedule.composite.prepare_resident_prelaunched(
                    &self.context,
                    rows,
                    prepared_family
                        .as_ref()
                        .map(|(inputs, work)| (inputs, work)),
                    pre,
                ),
                None => schedule.composite.prepare_resident(
                    &self.context,
                    native,
                    rows,
                    prepared_family
                        .as_ref()
                        .map(|(inputs, work)| (inputs, work)),
                ),
            }
            .map_err(device_error)?;
            #[cfg(not(feature = "cuda"))]
            let prepared = {
                let () = prelaunched;
                schedule
                    .composite
                    .prepare_resident(
                        &self.context,
                        native,
                        rows,
                        prepared_family
                            .as_ref()
                            .map(|(inputs, work)| (inputs, work)),
                    )
                    .map_err(device_error)?
            };
            drop(span);
            #[cfg(all(test, not(feature = "cuda")))]
            {
                let mut tape = scratch_transcript(Some(transcript));
                let result = schedule
                    .composite
                    .run_host(
                        native,
                        host_rows,
                        family.map(|(_, program)| program),
                        &mut tape,
                        values,
                    )
                    .map_err(device_error);
                drop(prepared);
                result
            }
            #[cfg(not(all(test, not(feature = "cuda"))))]
            {
                let _ = host_rows;
                let start = EndState::capture(transcript)
                    .map_err(|kind| device_error(ScheduleError::Op { op_index: 0, kind }))?;
                prepared.run(&start, values).map_err(device_error)
            }
        })
    }
}

struct ReductionRows {
    claim: RowsClaim,
    host: Arc<[BitsRow]>,
}

// The host hook exposes the recipes only after the shared draws. On the
// native device path this prelude only draws challenges.
// Stage those changes on a copy until we have selected the producer.
fn stage_prelude<T: PreparedTranscript, R>(
    transcript: &mut T,
    draw: impl FnOnce(&mut T) -> Result<R, BinaryJoltProverError>,
) -> Result<R, BinaryJoltProverError> {
    let duplex = &mut transcript.integer_prover_transcript().duplex_sponge_state;
    let trial = duplex.clone();
    let original = std::mem::replace(duplex, trial);
    let result = draw(transcript);
    if result.is_err() {
        transcript.integer_prover_transcript().duplex_sponge_state = original;
    }
    result
}

fn family_recipes<'a>(
    rows: &[BitsRow],
    member: &'a dyn HostedProver,
    log_t: usize,
) -> Result<(&'a FamilyMember, &'a [FamilyBankRecipe]), ScheduleError> {
    let spec = family_spec(rows, member, log_t).ok_or(ScheduleError::ForeignSchedule)?;
    let (drawn, recipes) = spec.recipes().ok_or(ScheduleError::ForeignSchedule)?;
    if drawn.log_t() != log_t
        || drawn.input_claim() != member.input_claim()
        || drawn.degrees() != member.degrees()
    {
        return Err(ScheduleError::ForeignSchedule);
    }
    Ok((drawn, recipes))
}

fn build_family_program(
    declaration: &FamilyDeclaration,
    rows: &[BitsRow],
    drawn: &FamilyMember,
    recipes: &[FamilyBankRecipe],
) -> Result<FamilyProgram, ScheduleError> {
    let _span = tracing::info_span!("cuda.reduce_cycles.family_program").entered();
    // Admission runs on the trial transcript before acquiring the stage's device tables.
    let row_fields = size_of_val(rows) / size_of::<F128>();
    declaration
        .program(drawn, recipes, row_fields)
        .ok_or_else(|| ScheduleError::at(0, Failure::TableShape))
}

#[cfg(feature = "test-utils")]
fn family_program<'a>(
    declaration: &FamilyDeclaration,
    rows: &[BitsRow],
    member: &'a dyn HostedProver,
    log_t: usize,
) -> Result<(&'a FamilyMember, FamilyProgram), ScheduleError> {
    let (drawn, recipes) = family_recipes(rows, member, log_t)?;
    let program = build_family_program(declaration, rows, drawn, recipes)?;
    Ok((drawn, program))
}

fn has_resident_family(hosted: &[Box<dyn HostedProver>]) -> bool {
    hosted.iter().any(|member| {
        matches!(
            member.device_spec(),
            Some(HostedDeviceSpec::FamilyReduction(spec)) if spec.rows.is_none()
        )
    })
}

fn family_spec<'a>(
    rows: &[BitsRow],
    member: &'a dyn HostedProver,
    log_t: usize,
) -> Option<FamilyReductionSpec<'a>> {
    if member.exits() || member.num_rounds() != log_t {
        return None;
    }
    let HostedDeviceSpec::FamilyReduction(spec) = member.device_spec()? else {
        return None;
    };
    if let Some(spec_rows) = spec.rows {
        if !ptr::eq(spec_rows, rows) {
            return None;
        }
    }
    Some(spec)
}

#[cfg(feature = "test-utils")]
impl Shape {
    /// Runs cycle-family admission against the committed host rows without opening a device.
    pub fn admits_reduce_family(&self, rows: &[BitsRow], member: &dyn HostedProver) -> bool {
        self.admitted_reduce_family(rows, member).is_some()
    }

    pub(crate) fn admitted_reduce_family(
        &self,
        rows: &[BitsRow],
        member: &dyn HostedProver,
    ) -> Option<(&FamilyDeclaration, FamilyProgram)> {
        let family = self.reduce_layouts().cycles.as_ref()?.family.as_ref()?;
        let log_t = self.log_t() as usize;
        let (_, program) = family_program(&family.tables, rows, member, log_t).ok()?;
        Some((&family.tables, program))
    }
}

fn prove_drawn<T: PreparedTranscript, D: DigitWord>(
    session: &CudaSession<'_>,
    inputs: Inputs,
    challenges: &ReduceCyclesBatchChallenges<F128>,
    members: Vec<Box<dyn HostedProver>>,
    kernels: &mut CpuKernels<'_, D>,
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<Proved, BinaryJoltProverError> {
    let _span = tracing::info_span!("cuda.reduce_cycles.cpu").entered();
    // The shared prelude has run, and neither driver has absorbed the batch claims.
    kernels
        .apply_state(&mut RestoreHosted {
            batch: Host::Reduction,
            members,
        })
        .map_err(device_error)?;
    session.allow_host(BATCH)?;
    let proved = inputs.batch.prove(
        kernels,
        &mut SequentialRounds,
        &inputs.claims,
        &inputs.points,
        challenges,
        StreamRecorder::new(out, BATCH).derived_inputs(),
        transcript,
    )?;
    let point = proved
        .output_points
        .bits_reduction
        .columns
        .into_iter()
        .next()
        .ok_or_else(relation_error)?;
    Ok((
        BitsColumns(proved.output_claims.bits_reduction.columns),
        Output { point },
    ))
}

// keep: (b) refusal leaves the original duplex untouched and CPU fallback commits exactly one prelude
#[cfg(test)]
#[test]
fn reduction_prelude_commits_only_after_selection() -> Result<(), BinaryJoltProverError> {
    use jolt_transcript::Transcript;

    let mut transcript = layout::scratch_transcript(None);
    let mut expected = layout::scratch_transcript(None);
    let refused = stage_prelude(&mut transcript, |trial| {
        trial.append(&37u64);
        Err::<(), _>(relation_error())
    });
    assert!(refused.is_err());
    assert_eq!(transcript.duplex_sponge_state, expected.duplex_sponge_state);
    stage_prelude(&mut transcript, |trial| {
        trial.append(&37u64);
        Ok(())
    })?;
    expected.append(&37u64);
    assert_eq!(transcript.duplex_sponge_state, expected.duplex_sponge_state);
    Ok(())
}

#[cfg(test)]
mod tests;
