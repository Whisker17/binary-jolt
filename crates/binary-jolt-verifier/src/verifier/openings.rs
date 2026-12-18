#[cfg(all(target_os = "zkvm", feature = "test-utils"))]
use super::census;
#[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
use super::entry::{record_geometry, record_opening};
use super::{memory::Memory, reduce, CycleSession, RouterSession, SheetFold, VerifiedChunk};
use crate::advice::AdviceError;
use crate::bitz::auxiliary::{self, AuxError};
use crate::bitz::front::FrontError;
use crate::commitment::{
    BitsCommitmentScheme, BitsGeometry, BitsOpening, OpeningRequest, StaticOpening,
};
use crate::continuation::{self, Requests};
use crate::error::{BinaryJoltVerifierError, ProofDecodeError};
#[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
use crate::node_row_profile::{RowPhase, Span};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use crate::proof::stream::{ProofReads, ReadSection};
use crate::stages::{
    memory::image as memory_image,
    reduce::cycles::{
        columns,
        family::{Closure, TensorClaim},
        verify::FamilyClosure,
    },
};
use crate::statement::CheckedInputs;
use crate::transcript::SessionTranscript;
use crate::whir::{error::WhirError, merkle::MerkleScratch, WhirBits};
use binary_jolt_arith::LOG_SHEET_COLUMNS;

pub(super) fn verify_stream<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    mut router: RouterSession<'_, '_, T, S::VerifierState>,
    cycles: CycleSession,
    mut memory: Memory,
    integer_claims: Option<Vec<TensorClaim>>,
    scratch: &mut MerkleScratch,
) -> Result<(T, VerifiedChunk), BinaryJoltVerifierError> {
    record!(stage("reduce.cycles"));
    let result = reduce::verify_stream(checked, &mut router, cycles, &mut memory, integer_claims);
    record!(sync(&router.channel.transcript));
    let (output, closure, columns) = result?;
    record!(stage("open"));
    let RouterSession {
        mut channel,
        phases,
        trace: state,
        log_rows,
        genesis,
        auxiliary,
        ..
    } = router;
    phases.finish()?;
    let columns_claim;
    let folded;
    let rho;
    let trace = match closure {
        Some(FamilyClosure {
            member,
            closure:
                Closure::Columns {
                    point,
                    weight,
                    residual,
                },
        }) => {
            columns_claim =
                columns::verify_stream(&member, &point, &columns, weight, residual, &mut channel)
                    .map_err(|error| reduce::in_batch(error, "open.columns"))?;
            columns_claim.opening()
        }
        None
        | Some(FamilyClosure {
            closure: Closure::Checked,
            ..
        }) => {
            folded = SheetFold::new(
                checked.layout(),
                &columns,
                &output.point,
                &mut channel.transcript,
            )?;
            rho = channel.transcript.challenge_vector(LOG_SHEET_COLUMNS)?;
            BitsOpening {
                geometry: BitsGeometry { log_rows },
                column_point: &rho,
                row_point: &folded.row_point,
                columns: &folded.columns,
            }
        }
    };
    let request = request(checked, trace, &memory)?;
    let preprocessing = checked.preprocessing();
    #[cfg(all(target_os = "zkvm", feature = "test-utils"))]
    census::main_opening_begin();
    {
        #[cfg(all(target_os = "zkvm", feature = "node-row-profile"))]
        let _phase = Span::enter(RowPhase::Whir);
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        let _section = ProofReads::enter(ReadSection::MainOpening);
        record!(fields("trace.row", request.trace.row_point));
        record!(fields("trace.column", request.trace.column_point));
        let result = S::verify_trace_stream(
            preprocessing.scheme(),
            state,
            preprocessing.key().map(|key| key.static_state()),
            &request,
            &mut channel.stream,
            (&mut channel.transcript, scratch),
        );
        record!(sync(&channel.transcript));
        result?;
    }
    #[cfg(all(target_os = "zkvm", feature = "test-utils"))]
    census::main_opening_end();
    if let Some(pending) = auxiliary {
        #[cfg(all(target_os = "zkvm", feature = "test-utils"))]
        census::auxiliary_opening_begin();
        #[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
        {
            let claim = pending.claim().opening();
            record_opening("auxiliary", claim.row_point, claim.column_point);
        }
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        let _section = ProofReads::enter(ReadSection::AuxiliaryOpening);
        auxiliary::open_stream(
            pending,
            &mut channel.stream,
            &mut channel.transcript,
            scratch,
        )
        .map_err(|error| {
            opening_error(error, |source| {
                FrontError::from(AuxError::Whir(source)).into()
            })
        })?;
        #[cfg(all(target_os = "zkvm", feature = "test-utils"))]
        census::auxiliary_opening_end();
    }
    match (genesis, memory.advice_eval) {
        (Some(state), Some((_, claim))) => {
            #[cfg(all(target_os = "zkvm", feature = "test-utils"))]
            census::advice_opening_begin();
            let opening = claim.opening();
            #[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
            record_opening("advice", opening.row_point, opening.column_point);
            #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
            let _section = ProofReads::enter(ReadSection::AdviceOpening);
            WhirBits::verify_opening_stream(
                state,
                &opening,
                &mut channel.stream,
                &mut channel.transcript,
                scratch,
            )
            .map_err(|error| opening_error(error, |source| AdviceError::Opening(source).into()))?;
            #[cfg(all(target_os = "zkvm", feature = "test-utils"))]
            census::advice_opening_end();
        }
        (None, None) => {}
        _ => {
            return Err(BinaryJoltVerifierError::ProofShape(
                ProofDecodeError::ProofShape,
            ))
        }
    }
    channel.stream.finish()?;
    finish(checked, channel.transcript, memory.requests)
}

// The generic scheme boundary erases the concrete WHIR error. Restore the
// auxiliary or advice context without wrapping an absolute wire failure.
fn opening_error(
    error: BinaryJoltVerifierError,
    wrap: impl FnOnce(WhirError) -> BinaryJoltVerifierError,
) -> BinaryJoltVerifierError {
    let BinaryJoltVerifierError::Opening(source) = error else {
        return error;
    };
    match source.downcast::<WhirError>() {
        Ok(source) => wrap(*source),
        Err(source) => BinaryJoltVerifierError::Opening(source),
    }
}

fn request<'a, S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    trace: BitsOpening<'a>,
    memory: &'a Memory,
) -> Result<OpeningRequest<'a>, BinaryJoltVerifierError> {
    let request = OpeningRequest {
        trace,
        statics: StaticOpening::of_faces(
            checked.static_geometry(),
            memory.bytecode.face_claim(),
            memory.image.as_ref().map(memory_image::Output::face_claim),
        )
        .map_err(BinaryJoltVerifierError::ProofShape)?,
    };
    #[cfg(all(feature = "observe-openings", not(target_os = "zkvm")))]
    {
        record_geometry(checked.families(), checked.final_pc());
        record_opening("trace", request.trace.row_point, request.trace.column_point);
        if let Some(statics) = &request.statics {
            record_opening(
                "bytecode",
                statics.bytecode.row_point,
                statics.bytecode.column_point,
            );
            if let Some(image) = statics.image {
                record_opening("image", image.row_point, image.column_point);
            }
        }
    }
    Ok(request)
}

fn finish<S: BitsCommitmentScheme, T: SessionTranscript>(
    checked: &CheckedInputs<'_, S>,
    mut transcript: T,
    requests: Requests,
) -> Result<(T, VerifiedChunk), BinaryJoltVerifierError> {
    let seal = if checked.continuation().is_some() {
        Some(continuation::seal(&mut transcript)?)
    } else {
        None
    };
    Ok((
        transcript,
        VerifiedChunk {
            request_in: requests.input,
            request_out: requests.output,
            seal,
        },
    ))
}
