//! The standalone static opening: its bridge phase, then the shared body.

use super::body::bridge_tables;
use super::*;
use crate::measure::{self, Phase};
use binary_jolt_transcript::schedule::Schedule as TranscriptSchedule;
use std::{
    panic::resume_unwind,
    thread::{Builder, JoinHandle},
};

const MIN_OVERLAP_ROWS: usize = 1 << 18;

#[derive(Default)]
struct QueuedFirstRound(Option<JoinHandle<Result<FirstRound, WhirError>>>);

impl Drop for QueuedFirstRound {
    fn drop(&mut self) {
        if let Some(worker) = self.0.take() {
            let _ = worker.join();
        }
    }
}

pub(super) struct StaticBridge<'a> {
    rows: &'a Arc<Vec<[u64; 4]>>,
    points: [Vec<F128>; 2],
    queued: QueuedFirstRound,
}

impl<'a> StaticBridge<'a> {
    pub(super) fn prepare(&mut self, challenges: [F128; 3]) {
        if self.rows.len() < MIN_OVERLAP_ROWS || rayon::current_thread_index().is_some() {
            return;
        }
        let rows = Arc::clone(self.rows);
        let points = self.points.clone();
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let overlap = tracing::info_span!("whir.static_bridge_overlap");
        self.queued.0 = Builder::new()
            .name("whir-static-bridge".into())
            .spawn(move || {
                tracing::dispatcher::with_default(&dispatch, || {
                    let _overlap = overlap.entered();
                    let mut spans = Spans::default();
                    static_first_round(&rows, &points, challenges, &mut |event| {
                        spans.observe(event);
                    })
                })
            })
            .ok();
    }

    pub(super) fn first_round(
        mut self,
        challenges: [F128; 3],
        observer: &mut impl FnMut(Event),
    ) -> Result<(FirstRound, &'a [[u64; 4]]), WhirError> {
        let first = if let Some(worker) = self.queued.0.take() {
            let _wait = tracing::info_span!("whir.static_bridge_wait").entered();
            match worker.join() {
                Ok(first) => first,
                Err(panic) => resume_unwind(panic),
            }
        } else {
            static_first_round(self.rows, &self.points, challenges, observer)
        }?;
        Ok((first, self.rows.as_slice()))
    }
}

fn static_first_round(
    rows: &[[u64; 4]],
    [left, right]: &[Vec<F128>; 2],
    [alpha, alpha_right, lambda]: [F128; 3],
    observer: &mut impl FnMut(Event),
) -> Result<FirstRound, WhirError> {
    let (left, right) = bridge_tables(left, right, alpha, alpha_right, lambda, observer)?;
    measure::run(observer, Phase::BridgeFirstPass, || {
        let _site = measure::site("bridge_pass", 0, None);
        BridgeTables::first_round_faces(left, right, rows)
    })
}

/// Opens both static faces while borrowing the program's immutable level-zero state.
pub fn open_static<T: PreparedTranscript>(
    state: &StaticProverState,
    opening: &StaticOpening<'_>,
    transcript: &mut T,
) -> Result<StaticOpeningProof, WhirError> {
    open_static_impl(state, opening, transcript, &mut |_, _| {})
}

/// Opens both static faces against an explicit schedule, such as the
/// production one with a Johnson later level. This test-only schedule has no
/// soundness claim.
#[cfg(any(test, feature = "test-utils"))]
pub fn open_static_with_schedule<T: PreparedTranscript>(
    state: &StaticProverState,
    opening: &StaticOpening<'_>,
    schedule: Schedule,
    transcript: &mut T,
) -> Result<WhirOpeningProof, WhirError> {
    check_static_geometry(state, opening)?;
    open_static_body(state, opening, schedule, transcript, &mut |_, _| {})
}

pub(super) fn open_static_impl<T: PreparedTranscript>(
    state: &StaticProverState,
    opening: &StaticOpening<'_>,
    transcript: &mut T,
    inspect: &mut impl FnMut(&[F128], &MerkleTree),
) -> Result<StaticOpeningProof, WhirError> {
    check_static_geometry(state, opening)?;
    let schedule = Schedule::static_opening(opening.geometry)?;
    let proof = open_static_body(state, opening, schedule, transcript, inspect)?;
    StaticOpeningProof::new(proof, opening.geometry)
}

/// Builds the standalone static opening schedule for the supplied face selection.
pub fn static_open_schedule(
    schedule: &Schedule,
    image: bool,
) -> Result<TranscriptSchedule, WhirError> {
    Program::statics(schedule, image)?.schedule()
}

fn open_static_body<T: PreparedTranscript>(
    state: &StaticProverState,
    opening: &StaticOpening<'_>,
    schedule: Schedule,
    transcript: &mut T,
    inspect: &mut impl FnMut(&[F128], &MerkleTree),
) -> Result<WhirOpeningProof, WhirError> {
    let source = static_source(state, opening, schedule, None)?;
    let program = Program::statics(source.context.schedule(), opening.image.is_some())?;
    inspect(
        state.shared.codeword.as_deref().unwrap_or_default(),
        &state.shared.tree,
    );
    let mut spans = Spans::default();
    let mut observe = |event| spans.observe(event);
    let mut sink = Sink::new(HostEngine::host(), &mut observe, source);
    sink.run(&program, transcript)?;
    Ok(sink.single()?)
}

pub(super) fn static_source<'a>(
    state: &'a StaticProverState,
    opening: &StaticOpening<'_>,
    schedule: Schedule,
    binding: Option<OracleBinding>,
) -> Result<Source<'a>, WhirError> {
    check_static_geometry(state, opening)?;
    let _ = schedule.validate_geometry(opening.geometry.table())?;
    let mut bytecode = opening.geometry.embed(Face::Bytecode, &opening.bytecode)?;
    let mut image = match &opening.image {
        Some(claim) => opening.geometry.embed(Face::Image, claim)?,
        None => bytecode.clone(),
    };
    if let Some(oracle_binding) = binding {
        return Ok(Source {
            context: OracleContext::Geometry(schedule),
            suite: state.shared.core.suite,
            oracle: Current::BackendOracle { oracle_binding },
            bridge: Bridge::Snapshot {
                rows: OpeningRows::Backend(state.rows().len()),
                points: [bytecode, image],
                samples: Vec::new(),
            },
        });
    }
    let _ = bytecode.pop();
    let _ = image.pop();
    let values = match &state.shared.codeword {
        Some(codeword) => OracleValues::Shared(codeword),
        None => OracleValues::Deferred(DeferredRows::borrowed(
            state.shared.core.rows.as_slice(),
            CommitPlan::new(
                state.shared.core.geometry,
                state.shared.core.context.clone(),
            )?
            .with_hash_suite(state.shared.core.suite),
        )),
    };
    Ok(Source {
        context: OracleContext::Geometry(schedule),
        suite: state.shared.core.suite,
        oracle: Current::Host(Oracle {
            values,
            tree: OracleTree::Shared(&state.shared.tree),
        }),
        bridge: Bridge::Static(StaticBridge {
            rows: &state.shared.core.rows,
            points: [bytecode, image],
            queued: QueuedFirstRound::default(),
        }),
    })
}

pub(super) fn check_static_geometry(
    state: &StaticProverState,
    opening: &StaticOpening<'_>,
) -> Result<(), WhirError> {
    if state.geometry != opening.geometry {
        return Err(WhirError::StaticGeometryMismatch {
            expected: state.geometry,
            actual: opening.geometry,
        });
    }
    Ok(())
}
