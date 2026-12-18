mod block_census;
mod sample;
mod seed;

use super::producer::{check_scout_device, start_scout};
use super::{
    continuation_census::Counts, emit, peak_rss, AdviceTrace, AllocationMeasurement, BenchResult,
    Options, Routing, Spans, WallTiming,
};
use crate::ethblock_config::SOURCE_BATCH;
use binary_jolt_arith::TraceExponent;
use binary_jolt_isa::{DecodeMode, PortCall, PortCounts, PortCycle};
use binary_jolt_prover::{
    continuation::{AdmittedCut, ChunkAssembler, ChunkBuilder, PlannedChunk, ScoutedExecution},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::{
    ExecutionSummary, FactEmissionError, IncrementalMemoryCallAdapter, MemoryCallBatch,
};
use binary_jolt_tracer::{
    BinaryJoltProgram, SourceChunk, SourceChunkSink, SourceSinkError, SourceTracerBackend,
};
use binary_jolt_verifier::{statement::Statement, whir::WhirBits};
use block_census::BlockCensus;
use common::jolt_device::MemoryConfig;
use jolt_program::execution::{ExecutionDimensions, JoltProgram, TraceInputs};
use object::{
    elf::{PF_X, PT_LOAD},
    File as ObjectFile, Object, ObjectSegment, SegmentFlags,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    cell::{Cell, RefCell},
    error::Error,
    io::Error as IoError,
    num::NonZeroUsize,
    time::Instant,
};
use thiserror::Error as ThisError;

pub(super) struct KeccakRun<'a> {
    pub(super) options: &'a Options,
    pub(super) routing: &'a Routing,
    pub(super) preprocessing: &'a ProverPreprocessing<WhirBits>,
    pub(super) statement: Statement,
    pub(super) config: MemoryConfig,
    pub(super) elf: Vec<u8>,
    pub(super) spans: Spans,
    pub(super) wall_timing: Option<WallTiming>,
    pub(super) measurement: AllocationMeasurement,
}

struct MeasuredAdvice {
    trace: AdviceTrace,
    cap: u32,
}

fn trace_inputs(
    backend: SourceTracerBackend,
    advice: Option<MeasuredAdvice>,
) -> (SourceTracerBackend, Vec<u8>) {
    match advice {
        Some(advice) => (
            backend.with_protected_words(advice.trace.protected),
            advice.trace.bytes,
        ),
        None => (backend, Vec::new()),
    }
}

impl KeccakRun<'_> {
    pub(super) fn run(self, advice: Option<AdviceTrace>) -> BenchResult<()> {
        let advice = advice.map(|trace| MeasuredAdvice {
            trace,
            cap: self.routing.cap,
        });
        if self.options.sample_chunks.is_some() {
            self.sample(advice)
        } else if self.options.command == "census" {
            self.advised_census(advice)
        } else {
            Err("Keccak diagnostics require census or selected samples".into())
        }
    }

    fn advised_census(self, advice: Option<MeasuredAdvice>) -> BenchResult<()> {
        let advice = match (self.options.scoped_row, advice) {
            (true, Some(advice)) => return self.scoped_census(advice),
            (_, advice) => advice,
        };
        let start = Instant::now();
        let parameters = Default::default();
        let builder = ChunkBuilder::new(
            self.preprocessing,
            &self.statement,
            TraceExponent::try_from(u64::from(self.options.log_T))?,
            None,
            &parameters,
        )?;
        let cap = advice.as_ref().map(|advice| advice.cap);
        let bytes = advice.as_ref().map(|a| a.trace.bytes.as_slice());
        let builder = self.routing.builder(builder, bytes)?;
        let counters = builder.counters();
        let advice_bytes = bytes.map_or(0, <[u8]>::len);
        let unadvised_cap = advice.is_none().then(|| self.options.chunks.unwrap_or(256));
        let mut cutter = builder.into_admission()?;
        let mut cuts = Vec::new();
        let mut emitted = 0;
        let trace = SourceRun {
            options: self.options,
            preprocessing: self.preprocessing,
            statement: &self.statement,
            config: self.config,
            elf: self.elf,
        }
        .execute_observed(advice, &Cell::new(0.0), None, |batch| {
            cutter.queue_ports(batch.ports, batch.straddles)?;
            for &fact in batch.facts {
                let mut closed = cutter.push(fact)?;
                while let Some(cut) = closed {
                    if unadvised_cap.is_some_and(|cap| cuts.len() + 1 >= cap) {
                        return Err("census exceeds requested chunk cap".into());
                    }
                    emitted += cut.rows;
                    cuts.push(CensusCut::new(cut)?);
                    closed = cutter.drain()?;
                }
            }
            Ok(())
        })?;
        loop {
            let cut = cutter.finish_next()?;
            let terminal = cut.is_terminal();
            emitted += cut.rows;
            cuts.push(CensusCut::new(cut)?);
            if terminal {
                break;
            }
        }
        let chunk_rows: Vec<_> = cuts.iter().map(|cut| cut.rows).collect();
        if cap.is_some_and(|cap| cuts.len() > cap as usize)
            || unadvised_cap.is_some_and(|cap| cuts.len() > cap)
        {
            return Err("census exceeds the continuation cap".into());
        }
        if emitted != trace.adapted.source_rows {
            return Err("census cuts do not cover the adapted trace".into());
        }
        let (stats, peak) = self.measurement.finish_with_peak();
        emit(json!({
            "kind": "census", "guest": self.options.guest,
            "configuration": self.options.configuration.to_string(),
            "log_T": self.options.log_T, "source_cycles": trace.source_cycles,
            "source_expanded_cycles": trace.source_rows,
            "cycles": trace.adapted.source_rows, "chunks": cuts.len(),
            "cuts": cuts, "chunk_rows": chunk_rows, "continuation_cap": cap,
            "capacity_policy": self.routing.policy_json(), "cutter": self.routing.report(&counters, advice_bytes)?,
            "advice_bytes": advice_bytes, "certificate_coverage": false,
            "keccak_calls": trace.calls, "bigint_calls": trace.bigint_calls,
            "straddles": trace.second_words, "symbol_census": trace.symbol_census,
            "trace_s": start.elapsed().as_secs_f64(), "peak_rss_bytes": peak_rss()?,
            "peak_requested_bytes": peak, "final_requested_bytes": stats.final_bytes,
            "output_checked": true,
        }))
    }

    fn scoped_census(self, advice: MeasuredAdvice) -> BenchResult<()> {
        let start = Instant::now();
        let registration = self
            .preprocessing
            .verifier()
            .registration()?
            .ok_or("missing scoped ETH block registration")?;
        let framed_len = advice.trace.bytes.len();
        let cap = advice.cap;
        let parameters = Default::default();
        let builder = ChunkBuilder::new(
            self.preprocessing,
            &self.statement,
            TraceExponent::try_from(u64::from(self.options.log_T))?,
            None,
            &parameters,
        )?;
        let builder = self.routing.builder(builder, Some(&advice.trace.bytes))?;
        if let Some(path) = &self.options.seed_cuts {
            return self.capture(builder, advice, path);
        }
        let observer = RefCell::new(BlockCensus::new(
            &self.elf,
            self.preprocessing.bytecode(),
            &self.statement,
            self.preprocessing.program().metadata().entry_pc,
            TraceExponent::try_from(u64::from(self.options.log_T))?,
            registration,
        )?);

        let counters = builder.counters();
        let mut cutter = builder.into_admission()?;
        let terminal = Cell::new(None);
        let trace = SourceRun {
            options: self.options,
            preprocessing: self.preprocessing,
            statement: &self.statement,
            config: self.config,
            elf: self.elf.clone(),
        }
        .execute_observed(
            Some(advice),
            &Cell::new(0.0),
            Some(ScopedObservation {
                census: &observer,
                terminal: &terminal,
            }),
            |batch| {
                observer
                    .borrow_mut()
                    .observe_batch(batch, &mut cutter)
                    .map_err(Into::into)
            },
        );
        let mut observer = observer.into_inner();
        let pc = observer.terminal_next_pc();
        let word = terminal_word(&self.elf, pc)?;
        let terminal = terminal.into_inner();
        let trace_complete = terminal.is_some();
        let terminal = terminal.unwrap_or_default();
        let refusal = terminal
            .finish(
                trace.map(|_| ()),
                pc,
                word,
                &self.statement.device.outputs,
                || observer.drain_eof(&mut cutter, cap).map_err(Into::into),
            )
            .err();
        let mut block = observer.report(framed_len, refusal.is_some())?;
        block["terminal"] = json!({
            "next_pc": pc, "word": word, "panic": terminal.panic, "trace_complete": trace_complete,
        });
        block["output_hex"] = json!(super::hex(&terminal.outputs));
        block["outcome"] = json!(if refusal.is_some() {
            "refused"
        } else {
            "success"
        });
        if let Some(error) = &refusal {
            block["typed_error"] = json!(format!("{error:?}"));
        }
        let (stats, peak) = self.measurement.finish_with_peak();
        let rss = peak_rss()?;
        block["memory"]["host_peak_rss_bytes"] = json!(rss);
        block["memory"]["allocated_bytes"] = json!(peak);
        block["memory"]["allocated_bytes_basis"] = json!("peak host allocator requested bytes");
        emit(json!({
            "kind": "census", "guest": self.options.guest,
            "configuration": self.options.configuration.to_string(),
            "log_T": self.options.log_T, "block": block, "continuation_cap": cap,
            "capacity_policy": self.routing.policy_json(), "cutter": self.routing.report_outcome(&counters, framed_len, refusal.is_some())?,
            "advice_bytes": framed_len, "certificate_coverage": true,
            "trace_s": start.elapsed().as_secs_f64(), "peak_rss_bytes": rss,
            "peak_requested_bytes": peak, "final_requested_bytes": stats.final_bytes,
            "output_checked": refusal.is_none(),
        }))?;
        refusal.map_or(Ok(()), Err)
    }
}

#[derive(Debug, ThisError)]
enum ScopedTraceRefusal {
    #[error("guest panicked at {0:#x}")]
    Panic(u64),
    #[error("guest ended at {0:#x} without a success instruction")]
    Terminal(u64),
    #[error("guest output differs from the expected 80 bytes")]
    Output,
}

fn terminal_word(elf: &[u8], pc: u64) -> BenchResult<Option<u32>> {
    for segment in ObjectFile::parse(elf)?.segments() {
        if !matches!(segment.flags(), SegmentFlags::Elf { p_type, p_flags } if p_type == PT_LOAD && p_flags.contains(PF_X))
        {
            continue;
        }
        if let Some(bytes) = segment.data_range(pc, 4)? {
            return Ok(Some(u32::from_le_bytes(bytes.try_into()?)));
        }
    }
    Ok(None)
}

#[derive(Serialize)]
struct CensusCut {
    rows: usize,
    accessed_ram_words: u64,
    #[serde(rename = "log_K_ram")]
    log_ram: u8,
}

impl CensusCut {
    fn new(cut: AdmittedCut) -> BenchResult<Self> {
        let geometry = Self {
            rows: cut.rows,
            accessed_ram_words: cut.accessed_ram_words(),
            log_ram: cut.log_K_ram().ok_or("missing joint RAM exponent")?,
        };
        cut.successor?;
        Ok(geometry)
    }
}

pub(super) struct SourceRun<'a> {
    pub(super) options: &'a Options,
    pub(super) preprocessing: &'a ProverPreprocessing<WhirBits>,
    pub(super) statement: &'a Statement,
    pub(super) config: MemoryConfig,
    pub(super) elf: Vec<u8>,
}

pub(super) struct SourceSummary {
    pub(super) adapted: ExecutionSummary,
    pub(super) source_cycles: u64,
    pub(super) source_rows: u64,
    pub(super) second_words: u64,
    pub(super) calls: [u64; 4],
    pub(super) bigint_calls: u64,
    pub(super) symbol_census: Option<Value>,
}

#[derive(Default)]
struct ObservedTerminal {
    outputs: Vec<u8>,
    panic: bool,
}

impl ObservedTerminal {
    fn finish(
        &self,
        trace: BenchResult<()>,
        pc: u64,
        word: Option<u32>,
        expected: &[u8],
        drain_eof: impl FnOnce() -> BenchResult<()>,
    ) -> BenchResult<()> {
        trace?;
        if self.panic {
            return Err(ScopedTraceRefusal::Panic(pc).into());
        }
        if word != Some(0x0000_305b) {
            return Err(ScopedTraceRefusal::Terminal(pc).into());
        }
        if self.outputs != expected {
            return Err(ScopedTraceRefusal::Output.into());
        }
        drain_eof()
    }
}

struct ScopedObservation<'a, 'observer> {
    census: &'a RefCell<BlockCensus<'observer>>,
    terminal: &'a Cell<Option<ObservedTerminal>>,
}

struct Delivery<'a, 'observer, F> {
    adapter: IncrementalMemoryCallAdapter<'a, F, IoError>,
    adapt_s: &'a Cell<f64>,
    mark: &'a Cell<Instant>,
    symbols: Option<Counts>,
    source_rows: u64,
    second_words: u64,
    calls: [u64; 4],
    bigint_calls: u64,
    observer: Option<&'a RefCell<BlockCensus<'observer>>>,
}

impl<F> SourceChunkSink for Delivery<'_, '_, F>
where
    F: FnMut(MemoryCallBatch<'_>) -> Result<(), FactEmissionError<IoError>>,
{
    type Output = Self;
    type Error = IoError;

    fn push(&mut self, chunk: SourceChunk) -> Result<(), IoError> {
        self.deliver(chunk, Vec::new())
    }

    fn push_with_ports(
        &mut self,
        chunk: SourceChunk,
        ports: Vec<PortCycle>,
        _: PortCounts,
    ) -> Result<(), IoError> {
        self.deliver(chunk, ports)
    }

    fn finish(self, _: ExecutionDimensions) -> Result<Self, IoError> {
        Ok(self)
    }
}

impl<F> Delivery<'_, '_, F>
where
    F: FnMut(MemoryCallBatch<'_>) -> Result<(), FactEmissionError<IoError>>,
{
    fn deliver(&mut self, chunk: SourceChunk, mut ports: Vec<PortCycle>) -> Result<(), IoError> {
        if let Some(observer) = self.observer {
            observer
                .borrow_mut()
                .observe_source(&chunk, &ports)
                .map_err(IoError::other)?;
        }
        self.source_rows += chunk.rows.len() as u64;
        self.second_words += chunk.second_words.len() as u64;
        if let Some(symbols) = &mut self.symbols {
            for row in &chunk.rows {
                symbols.observe_row(row);
            }
        }
        for port in &ports {
            match port.call {
                PortCall::Keccak(call) => self.calls[call.index()] += 1,
                PortCall::Bigint(_) => self.bigint_calls += 1,
            }
        }
        self.mark.set(Instant::now());
        let pushed = self
            .adapter
            .push_with_ports(&chunk, &mut ports)
            .map_err(IoError::other);
        add_since(self.adapt_s, self.mark);
        pushed
    }
}

impl SourceRun<'_> {
    fn plan<'a>(
        self,
        builder: ChunkBuilder<'a, WhirBits>,
        advice: Option<MeasuredAdvice>,
        consume: impl FnMut(&mut ChunkAssembler<'a, WhirBits>, PlannedChunk) -> BenchResult<bool>,
    ) -> BenchResult<Option<(ScoutedExecution, [u64; 4])>> {
        #[cfg(feature = "nvtx")]
        let _execution = tracing::info_span!("continuation.trace_and_samples").entered();
        let bytecode = self.preprocessing.bytecode();
        let program = BinaryJoltProgram::from_elf_bytes_with_profile(
            self.elf,
            bytecode.configuration().source_profile(),
        );
        let advised = advice.is_some();
        let (protected, advice) = match advice {
            Some(advice) => (Some(advice.trace.protected), advice.trace.bytes),
            None => (None, Vec::new()),
        };
        let mut keccak_calls = [0; 4];
        let execution = builder.plan_execution(
            |domains, image| {
                start_scout(
                    &program,
                    bytecode,
                    DecodeMode::DataHoles,
                    protected,
                    TraceInputs::new(
                        self.statement.device.inputs.clone(),
                        advice,
                        Vec::new(),
                        self.config,
                    ),
                    domains,
                    image,
                )
            },
            |scout| {
                keccak_calls = scout.keccak_counts();
                check_scout_device(&self.statement.device, scout.device(), advised)
            },
            consume,
        )?;
        Ok(execution.map(|execution| (execution, keccak_calls)))
    }

    fn execute_observed(
        self,
        advice: Option<MeasuredAdvice>,
        adapt_s: &Cell<f64>,
        observation: Option<ScopedObservation<'_, '_>>,
        mut consume: impl FnMut(MemoryCallBatch<'_>) -> BenchResult<()>,
    ) -> BenchResult<SourceSummary> {
        #[cfg(feature = "nvtx")]
        let _execution = tracing::info_span!("continuation.trace_and_samples").entered();
        let symbols = self
            .options
            .symbol_census
            .then(|| Counts::new(&self.elf))
            .transpose()?;
        let image = self.preprocessing.image();
        let mark = Cell::new(Instant::now());
        let adapter = IncrementalMemoryCallAdapter::new(
            self.preprocessing.bytecode(),
            &image,
            self.statement.device.memory_layout.clone(),
            self.preprocessing.program().metadata().entry_pc,
            |batch| {
                add_since(adapt_s, &mark);
                let consumed = consume(batch)
                    .map_err(|error| FactEmissionError::Destination(IoError::other(error)));
                mark.set(Instant::now());
                consumed
            },
        )?;
        let source = JoltProgram::from_elf_bytes_with_profile(
            self.elf,
            self.options.configuration.source_profile().base_isa(),
        );
        let backend =
            SourceTracerBackend::for_bytecode(self.preprocessing.bytecode(), DecodeMode::DataHoles)
                .with_misaligned_accesses(self.options.configuration.zicclsm());
        let backend = if self.options.trace_parallel {
            backend
        } else {
            backend.with_streaming_rows(NonZeroUsize::new(SOURCE_BATCH).ok_or("zero source chunk")?)
        };
        let advised = advice.is_some();
        let (backend, advice) = trace_inputs(backend, advice);
        let execution = backend.trace_into(
            &source,
            TraceInputs::new(
                self.statement.device.inputs.clone(),
                advice,
                Vec::new(),
                self.config,
            ),
            Delivery {
                adapter,
                adapt_s,
                mark: &mark,
                symbols,
                source_rows: 0,
                second_words: 0,
                calls: [0; 4],
                bigint_calls: 0,
                observer: observation.as_ref().map(|state| state.census),
            },
        );
        let mut execution = execution.map_err(|error| -> Box<dyn Error + Send + Sync> {
            match error {
                SourceSinkError::Trace(error) => error.into(),
                SourceSinkError::Sink(error) => error.into(),
            }
        })?;
        let Delivery {
            adapter,
            symbols,
            source_rows,
            second_words,
            calls,
            bigint_calls,
            ..
        } = execution.trace;
        mark.set(Instant::now());
        let finished = adapter.finish();
        add_since(adapt_s, &mark);
        if advised {
            execution.device.untrusted_advice.clear();
        }
        let expected = &self.statement.device;
        let actual = &execution.device;
        if (observation.is_none() && actual != expected)
            || (observation.is_some()
                && (actual.inputs != expected.inputs
                    || actual.trusted_advice != expected.trusted_advice
                    || actual.memory_layout != expected.memory_layout))
        {
            return Err("Keccak trace public I/O differs from statement".into());
        }
        if let Some(observation) = observation {
            observation.terminal.set(Some(ObservedTerminal {
                outputs: execution.device.outputs,
                panic: execution.device.panic,
            }));
        }
        let (adapted, _) = finished?;
        Ok(SourceSummary {
            adapted,
            source_cycles: source_rows,
            source_rows,
            second_words,
            calls,
            bigint_calls,
            symbol_census: symbols.as_ref().map(Counts::report),
        })
    }
}

fn add_since(total: &Cell<f64>, mark: &Cell<Instant>) {
    total.set(total.get() + mark.get().elapsed().as_secs_f64());
}

// keep: (b) a rejected push must reach the report even before the first edge check
#[test]
fn scoped_refusal_before_first_cut() -> BenchResult<()> {
    use super::routing::metrics;
    use binary_jolt_prover::continuation::{ChunkingError, CutRefusal, CutterStats};
    let refusal = ChunkingError::NoLegalCut {
        chunk: 0,
        start: 0,
        end: 1,
        cause: CutRefusal::Boundary,
    };
    let mut stats = CutterStats {
        refusals: [0, 1, 0, 0, 0],
        ..CutterStats::default()
    };
    let error = ObservedTerminal::default()
        .finish(Err(refusal.into()), 4, None, &[], || {
            stats.by_role[0] += 1;
            Err(ChunkingError::Dimension.into())
        })
        .err()
        .ok_or("expected a refusal")?;
    assert!(matches!(
        error.downcast_ref(),
        Some(ChunkingError::NoLegalCut { chunk: 0, .. })
    ));
    assert!(metrics(stats, Some(1), false).is_err());
    let report = metrics(stats, Some(1), true)?;
    assert_eq!(report["by_role"], json!([0, 0, 0, 0]));
    assert_eq!(report["refusals"], json!(stats.refusals));
    assert!(report["planning_ns_per_boundary"].is_null());
    Ok(())
}

// keep: (b) an invalid halt preserves the published first cut without closing a last cut
#[test]
fn scoped_bad_halt_after_predecessor() -> BenchResult<()> {
    use super::routing::metrics;
    use binary_jolt_prover::continuation::CutterStats;
    let mut stats = CutterStats {
        by_role: [0, 1, 0, 0],
        predicate_calls: [1; 4],
        ..CutterStats::default()
    };
    let error = ObservedTerminal::default()
        .finish(Ok(()), 8, Some(0), &[], || {
            stats.by_role[3] += 1;
            Ok(())
        })
        .err()
        .ok_or("expected an invalid halt")?;
    assert!(matches!(
        error.downcast_ref(),
        Some(ScopedTraceRefusal::Terminal(8))
    ));
    let report = metrics(stats, Some(2), true)?;
    assert_eq!(report["by_role"], json!([0, 1, 0, 0]));
    assert_eq!(report["edge_checks"], 4);
    Ok(())
}
