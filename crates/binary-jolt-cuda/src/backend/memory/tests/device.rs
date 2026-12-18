use binary_jolt_prover::commitment::{CommitExecution, PcsDispatchError};
use binary_jolt_prover::prover::TraceCommit;
use binary_jolt_prover::prover::TraceRows;

use super::*;
use crate::{CapabilityMiss, CudaBackend, CudaSession, MemoryWork};

/// The CPU backend, recording the committed rows and commit geometry.
#[derive(Default)]
pub(super) struct Probe(Cell<Option<(usize, BitsGeometry, TraceOpening)>>);

impl Probe {
    pub(super) fn committed_rows(&self) -> usize {
        self.0.get().unwrap().0
    }
}

impl ProvingBackend for Probe {
    type Oracle<S: BitsCommitmentProver> = S::DispatchState;
    type Resident = ();

    fn from_host_state<S: BitsCommitmentProver>(state: S::DispatchState) -> S::DispatchState {
        state
    }

    fn host_state<S: BitsCommitmentProver>(
        state: S::DispatchState,
    ) -> Result<S::DispatchState, S::DispatchState> {
        Ok(state)
    }

    fn commit_trace<S: BitsCommitmentProver, T: PreparedTranscript>(
        &self,
        commit: TraceCommit<'_, S>,
        rows: TraceRows<'_>,
        transcript: &mut T,
        execution: CommitExecution,
    ) -> Result<(S::Commitment, S::DispatchState), PcsDispatchError> {
        self.0.set(Some((
            rows.host().len(),
            commit.geometry,
            commit.trace_opening,
        )));
        CpuBackend.commit_trace(commit, rows, transcript, execution)
    }
}

fn session_shape(fixture: &Fixture) -> Shape {
    let (preprocessing, statement, witness) = fixture;
    let probe = Probe::default();
    let _ = prove(preprocessing, statement, witness, &probe);
    let (rows, geometry, opening) = probe.0.get().unwrap();
    let log_t = u32::from(LOG_T);
    let mut shape = Shape::new(log_t, (rows >> log_t) as u32, Vec::new());
    let commit = CheckedCommitShape::trace(geometry, ParameterSet::default(), opening).unwrap();
    shape.commit(&commit).unwrap();
    shape.outer(1 << log_t).unwrap();
    shape
        .memory_image(log_image_words(preprocessing).max(2))
        .unwrap();
    shape
}

fn with_session<R>(fixture: &Fixture, stage: bool, run: impl FnOnce(&CudaSession<'_>) -> R) -> R {
    let (preprocessing, _, _) = fixture;
    let shape = session_shape(fixture);
    let backend = CudaBackend::new(0, &shape).unwrap();
    let session: CudaSession<'_> = backend.session(&shape).unwrap();
    if stage {
        let committed = preprocessing.verifier().program().mode() == ProgramMode::Committed;
        assert_eq!(session.stage_image(preprocessing), committed);
    }
    run(&session)
}

fn session_runs(fixture: &Fixture, stage: bool) -> (MemoryWork, MemoryWork) {
    let (preprocessing, statement, witness) = fixture;
    with_session(fixture, stage, |session| {
        let cpu = prove(preprocessing, statement, witness, &CpuBackend);
        assert_eq!(prove(preprocessing, statement, witness, session), cpu);
        (session.memory_work(), session.memory_fallbacks())
    })
}

fn assert_memory_session_refused(fixture: &Fixture, stage: bool, expected: CapabilityMiss) {
    let (preprocessing, statement, witness) = fixture;
    with_session(fixture, stage, |session| {
        crate::capability::tests::assert_ingress_refused(
            session,
            preprocessing,
            statement,
            witness,
            expected,
        );
        assert_eq!(session.memory_work(), MemoryWork::default());
        assert_eq!(session.memory_fallbacks(), MemoryWork::default());
    });
}

fn work(image: usize) -> MemoryWork {
    MemoryWork {
        image,
        ..MemoryWork::default()
    }
}

fn cpu_work(image: usize) -> MemoryWork {
    MemoryWork {
        read: 1,
        image,
        value: 1,
        bytecode: 1,
    }
}

// keep: (a) staged sessions match CPU bytes on supported programs and refuse mask 63 before memory work
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn staged_sessions_match_cpu_bytes() {
    for (name, fixture) in committed_fixtures() {
        let configuration = fixture.2.layout().configuration();
        if configuration == mask_63() {
            assert_memory_session_refused(
                &fixture,
                true,
                CapabilityMiss::Configuration { configuration },
            );
            continue;
        }
        let (device, host) = session_runs(&fixture, true);
        assert_eq!((device, host), (work(1), cpu_work(0)), "{name}");
    }
}

// keep: (a) only supported sessions can skip the public image or prove an unstaged image on the CPU
#[test]
#[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda (5090 rental)"]
fn public_or_unstaged_sessions_fall_back() {
    for configuration in [Configuration::RV64I, Configuration::RV64I.with(Addon::M)] {
        let public = fixture(configuration, ProgramMode::Public);
        assert_eq!(session_runs(&public, true), (work(0), cpu_work(0)));
        let committed = fixture(configuration, ProgramMode::Committed);
        assert_eq!(session_runs(&committed, false), (work(0), cpu_work(1)));
    }
    let configuration = mask_63();
    let expected = CapabilityMiss::Configuration { configuration };
    for (mode, stage) in [(ProgramMode::Public, true), (ProgramMode::Committed, false)] {
        assert_memory_session_refused(&fixture(configuration, mode), stage, expected);
    }
}
