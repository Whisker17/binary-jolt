use super::*;

pub(crate) fn open_snapshot_pair<T: PreparedTranscript>(
    state: ProverState,
    requests: [&BitsOpening<'_>; 2],
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), WhirError> {
    let ProverState {
        core,
        codeword,
        tree,
    } = state;
    let oracle = Current::Host(Oracle::level_zero(&core, codeword, tree)?);
    Ok(open_snapshot_pair_impl(
        core,
        oracle,
        HostEngine::host(),
        requests,
        transcript,
        out,
    )?)
}

pub(crate) fn open_snapshot_pair_backend_oracle<O: LevelZeroOracle, T: PreparedTranscript>(
    state: BackendProverState<O>,
    requests: [&BitsOpening<'_>; 2],
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), PcsExecutionError<O::Error>> {
    let BackendProverState {
        core,
        oracle,
        oracle_binding,
    } = state;
    oracle.with_open(move |commands| {
        commands.check_cpu_opening()?;
        let folds = commands.folds_snapshot_level_zero();
        let core = core.into_opening_rows(commands, folds)?;
        open_snapshot_pair_impl(
            core,
            Current::BackendOracle { oracle_binding },
            HostEngine::new(commands),
            requests,
            transcript,
            out,
        )
    })
}

fn open_snapshot_pair_impl<'a, T: PreparedTranscript, E: StdError + Send + Sync + 'static>(
    core: CommitCore<impl Into<OpeningRows<'a>>>,
    oracle: Current<'a>,
    engine: HostEngine<'a, E>,
    requests: [&BitsOpening<'_>; 2],
    transcript: &mut T,
    out: &mut WireOutput,
) -> Result<(), PcsExecutionError<E>> {
    let source = snapshot_source(core, oracle, requests)?;
    let program = Program::snapshot(source.context.schedule())?;
    let mut spans = Spans::default();
    let mut observe = |event| spans.observe(event);
    let sink = Sink::new(engine, &mut observe, source);
    sink.run_stream(&program, transcript, out)
}

fn snapshot_source<'a>(
    core: CommitCore<impl Into<OpeningRows<'a>>>,
    oracle: Current<'a>,
    [left, right]: [&BitsOpening<'_>; 2],
) -> Result<Source<'a>, WhirError> {
    let points = [
        trace_point(core.geometry, left)?,
        trace_point(core.geometry, right)?,
    ];
    let schedule = core.context.schedule();
    let _ = schedule.validate_geometry(core.geometry)?;
    if core.sample_points.len() != schedule.commit_samples() {
        return Err(WhirError::Shape {
            part: WhirPart::CommitSamples,
            expected: schedule.commit_samples(),
            actual: core.sample_points.len(),
        });
    }
    Ok(Source {
        context: core.context,
        suite: core.suite,
        oracle,
        bridge: Bridge::Snapshot {
            rows: core.rows.into(),
            points,
            samples: core.sample_points,
        },
    })
}
