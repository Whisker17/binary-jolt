use binary_jolt_arith::integer::placement::RecordPlacement;
use std::{
    error::Error,
    sync::{Mutex, PoisonError},
};

use binary_jolt_prover::bitz::front::{AuxiliaryCommitted, IntegerRun, IntegerSlot};
use binary_jolt_prover::bitz::piop::PiopTranscript;
use binary_jolt_prover::commitment::BitsCommitmentProver;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_transcript::schedule::Output;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::exponent::PublicInput;
use binary_jolt_verifier::bitz::leaves::query_tensor;
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::bitz::prime;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::grinding::GrindBits;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{BinaryJoltTranscript, PreparedTranscript};
use jolt_field::F128;

use crate::backend::{CudaAuxiliaryCommitted, CudaOracle, CudaSession};
use crate::bitz::aux_reduce::records_projection::folded_view;
use crate::device::whir::{search_suffix, AuxiliaryRows, GRIND_FIELDS};
use crate::device::{DeviceTable, ExpandedTrace, ProofContext};

use crate::backend::bitz::partials::{auxiliary_view, row_fields};
use crate::backend::bitz::piop::BitzPiopError;
use crate::backend::bitz::BitzError;

use super::{Auxiliary, BitzLayouts, Forests, TreeLayout};

fn device(error: impl Error + Send + Sync + 'static) -> BinaryJoltProverError {
    BinaryJoltProverError::Device(Box::new(error))
}

impl BitzLayouts {
    fn admits(&self, prepared: &PreparedInteger) -> bool {
        if prepared.layout() != Some(&self.integer) || prepared.plan() != Some(&self.plan) {
            return false;
        }
        self.auxiliary.as_ref().map(|aux| &aux.source) == prepared.auxiliary()
    }
}

pub(in crate::backend::bitz) struct Driver<'a> {
    ctx: &'a ProofContext,
    layouts: &'a BitzLayouts,
    prepared: &'a PreparedInteger,
    placement: &'a RecordPlacement,
    tree: &'a TreeLayout,
}

impl CudaSession<'_> {
    pub(in crate::backend) fn bind_bitz_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        oracle: &CudaOracle<S>,
        transcript: &T,
    ) {
        if !self.shape.has_bitz_layouts() {
            return;
        }
        let Some(snapshot) = transcript.device_duplex().ok().flatten() else {
            return;
        };
        let mut token = self
            .bitz_trace
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match oracle {
            CudaOracle::Device(_) => *token = Some(snapshot),
            CudaOracle::Host { .. } => {
                let _ = token.take_if(|current| current == &snapshot);
            }
        }
    }

    pub(in crate::backend::bitz) fn native_integer<
        'a,
        S: BitsCommitmentScheme,
        T: PreparedTranscript,
    >(
        &'a self,
        checked: &'a CheckedInputs<'_, S>,
        slot: &IntegerSlot,
        transcript: &T,
    ) -> Result<Option<Driver<'a>>, BinaryJoltProverError> {
        let Some(layouts) = self.shape.bitz_layouts_for(checked.families()) else {
            return Ok(None);
        };
        let Forests::Control(tree) = &layouts.tree else {
            return layouts.submit_placed(&self.context, None).map(|_| None);
        };
        if S::BACKEND_ID != Some(1)
            || checked.log_T() != self.shape.log_t() as usize
            || !slot.has_native_arithmetic()
        {
            return Ok(None);
        }
        let prepared = checked.prepared_integer()?;
        if !layouts.admits(prepared) {
            return Ok(None);
        }
        let Some(snapshot) = transcript.device_duplex().map_err(device)? else {
            return Ok(None);
        };
        let mut token = self
            .bitz_trace
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if token.take_if(|current| current == &snapshot).is_none() {
            return Ok(None);
        }
        let placement = checked
            .families()
            .integer_placement()
            .ok_or_else(|| device(BitzError::Shape))?;
        Ok(Some(Driver {
            ctx: &self.context,
            layouts,
            prepared,
            placement,
            tree,
        }))
    }
}

#[expect(
    unsafe_code,
    reason = "the preload entry points initialize the BitZ CUDA kernels"
)]
unsafe extern "C" {
    fn binary_jolt_preload_bitz_sparse() -> i32;
    fn binary_jolt_preload_bitz_witness() -> i32;
    fn binary_jolt_preload_bitz_records_projection() -> i32;
    fn binary_jolt_preload_bitz_compact() -> i32;
    fn binary_jolt_preload_bitz_query() -> i32;
    fn binary_jolt_preload_bitz_partials() -> i32;
    fn binary_jolt_preload_bitz_tree() -> i32;
    fn binary_jolt_preload_bitz_aux_reduce() -> i32;
}

fn preload(ctx: &ProofContext) -> Result<(), BitzError> {
    ctx.launch("BitZ preload", std::iter::empty(), |_| {
        for kernel in [
            binary_jolt_preload_bitz_sparse,
            binary_jolt_preload_bitz_witness,
            binary_jolt_preload_bitz_records_projection,
            binary_jolt_preload_bitz_compact,
            binary_jolt_preload_bitz_query,
            binary_jolt_preload_bitz_partials,
            binary_jolt_preload_bitz_tree,
            binary_jolt_preload_bitz_aux_reduce,
        ] {
            // SAFETY: the context's CUDA device is current and no pointers cross the ABI.
            #[expect(unsafe_code, reason = "the preload has no memory arguments")]
            let status = unsafe { kernel() };
            if status != 0 {
                return status;
            }
        }
        0
    })?;
    Ok(())
}

impl Driver<'_> {
    pub(in crate::backend::bitz) fn prove<T: PreparedTranscript>(
        self,
        slot: &IntegerSlot,
        expanded: Option<&mut ExpandedTrace>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let _span = tracing::info_span!("bitz.arithmetic").entered();
        let guard = self
            .ctx
            .reserve(self.layouts.guard, GRIND_FIELDS)
            .map_err(device)?;
        let auxiliary = self
            .layouts
            .auxiliary
            .as_ref()
            .map(|aux| aux.whir.reserve(self.ctx).map(|rows| (aux, rows)))
            .transpose()
            .map_err(device)?;
        preload(self.ctx).map_err(device)?;
        let witness = slot.native_witness(self.prepared)?;
        self.prove_view(witness, expanded, auxiliary, &guard, transcript, wire)
    }

    fn prove_view<T: PreparedTranscript>(
        &self,
        witness: &BinaryJoltWitness,
        expanded: Option<&mut ExpandedTrace>,
        auxiliary: Option<(&Auxiliary, AuxiliaryRows)>,
        guard: &DeviceTable<F128>,
        transcript: &mut T,
        wire: &mut Output,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let plan = &self.layouts.plan;
        let layout = &self.layouts.integer;
        let selected = tracing::info_span!("bitz.prime").in_scope(|| {
            prime::prove_planned_with_search(
                transcript,
                &plan.schedule,
                self.prepared.version(),
                |snapshot, bits| {
                    Ok(move |first| search_suffix(guard, &snapshot, bits, first).map_err(device))
                },
            )
        })?;
        if let Some(nonce) = selected.nonce {
            wire.append("integer.prime", "nonce", &u64::from(nonce).to_le_bytes());
        }
        selected
            .modulus
            .with_lease(|fq| {
                let records = tracing::info_span!("bitz.witness").in_scope(|| {
                    self.layouts
                        .piop
                        .stage(self.ctx, &fq, witness, self.placement, expanded.as_deref())
                        .map_err(device)
                })?;
                let search = |state: &BinaryJoltTranscript, bits| {
                    let bits = GrindBits::new(bits).ok_or(BitzPiopError::Receipt)?;
                    let snapshot = state.prepare_pow().map_err(|_| BitzPiopError::Receipt)?;
                    let (nonce, _) = search_suffix(guard, &snapshot, bits, 0)?;
                    nonce.ok_or(BitzPiopError::Receipt)
                };
                let tape = PiopTranscript::new(transcript.integer_prover_transcript())
                    .with_output(wire)
                    .with_outer_search(&search)
                    .with_inner_search(&search);
                let proved = tracing::info_span!("bitz.fq_piop")
                    .in_scope(|| self.layouts.piop.prove(&fq, &records, tape))
                    .map_err(device)?;
                let tensor = query_tensor(&fq, layout, &proved.query).map_err(device)?;
                let input = PublicInput {
                    prime: fq,
                    tensor: &tensor.tensor,
                    target: tensor.target,
                    levels: &plan.schedule.levels,
                };
                let (compact, tables) = folded_view(
                    (&records).into(),
                    Some(&records.payload),
                    layout.has_m_blocks(),
                    self.layouts.piop.compact().rectangles.len(),
                )
                .map_err(device)?;
                let partials = tracing::info_span!("bitz.exponent_tables")
                    .in_scope(|| {
                        self.layouts.partials.compute(
                            self.ctx,
                            &input,
                            compact,
                            &tables,
                            auxiliary.as_ref().map(|(aux, rows)| (&aux.source, rows)),
                        )
                    })
                    .map_err(device)?;
                let committed = tracing::info_span!("bitz.auxiliary_commit").in_scope(|| {
                    auxiliary
                        .map(|(aux, rows)| commit(&aux.source, rows, transcript, Some(wire)))
                        .transpose()
                })?;
                let aux = committed
                    .as_ref()
                    .map(|(_, state)| row_fields(state.oracle.rows()));
                let exponent = tracing::info_span!("bitz.exponent")
                    .in_scope(|| {
                        self.tree.prove(
                            self.ctx,
                            &input,
                            &partials,
                            |index| {
                                if let Some(index) = index.checked_sub(1) {
                                    let rows = aux.as_ref().ok_or(BitzError::Shape)?;
                                    let source =
                                        self.prepared.auxiliary().ok_or(BitzError::Shape)?;
                                    let table = source
                                        .layout()
                                        .tables()
                                        .get(index)
                                        .ok_or(BitzError::Shape)?;
                                    return Ok((auxiliary_view(rows, table.offset()), vec![rows]));
                                }
                                Ok((compact, tables.clone()))
                            },
                            transcript,
                            wire,
                        )
                    })
                    .map_err(device)?;
                drop(aux);
                let run = IntegerRun::finish_folded(
                    self.prepared,
                    witness,
                    selected.nonce,
                    proved.proof,
                    exponent,
                    |compiled| {
                        let mut prepared = None;
                        let splits = tracing::info_span!("bitz.bridge_splits").in_scope(|| {
                            IntegerRun::device_splits(
                                compiled,
                                |jobs| self.layouts.piop.splits(&records, jobs).map_err(device),
                                |terms| {
                                    let (_, state) = committed
                                        .as_ref()
                                        .ok_or_else(|| device(BitzError::Shape))?;
                                    let aux = self
                                        .layouts
                                        .auxiliary
                                        .as_ref()
                                        .ok_or_else(|| device(BitzError::Shape))?;
                                    let (splits, batch) = aux
                                        .reduction
                                        .evaluate_splits(
                                            self.ctx,
                                            state.oracle.rows(),
                                            &aux.source,
                                            terms,
                                        )
                                        .map_err(device)?;
                                    prepared = Some(batch);
                                    Ok(splits)
                                },
                            )
                        })?;
                        let auxiliary = committed
                            .map(|(commitment, state)| {
                                let reduction = self
                                    .layouts
                                    .auxiliary
                                    .as_ref()
                                    .ok_or_else(|| device(BitzError::Shape))?
                                    .reduction
                                    .clone();
                                let rows = state.oracle.rows().clone();
                                let prepared = Mutex::new(prepared);
                                Ok::<_, BinaryJoltProverError>(AuxiliaryCommitted::Resident {
                                    commitment,
                                    member: Box::new(move |source, claims, gammas, input| {
                                        reduction
                                            .member(
                                                &rows,
                                                source,
                                                claims,
                                                gammas,
                                                input,
                                                prepared
                                                    .lock()
                                                    .unwrap_or_else(PoisonError::into_inner)
                                                    .take(),
                                            )
                                            .map_err(device)
                                    }),
                                    state: Box::new(state),
                                })
                            })
                            .transpose()?;
                        Ok((splits, partials, auxiliary))
                    },
                    (transcript, Some(wire)),
                )?;
                if let Some(trace) = expanded {
                    trace.integer_records = Some(records.raw.clone());
                }
                Ok(run)
            })
            .map_err(device)?
    }
}

pub(super) fn commit<T: PreparedTranscript>(
    source: &AuxSource,
    rows: AuxiliaryRows,
    transcript: &mut T,
    wire: Option<&mut Output>,
) -> Result<(Vec<u8>, CudaAuxiliaryCommitted), BinaryJoltProverError> {
    #[expect(
        unsafe_code,
        reason = "the partial pass initializes the resident auxiliary rows"
    )]
    // SAFETY: the partial pass zeroes the row lease and writes every live partial.
    let rows = unsafe { rows.assume_populated() };
    CudaAuxiliaryCommitted::commit(source, rows, transcript, wire)
}
