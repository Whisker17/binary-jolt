use super::{continuation_census::Census, AdviceTrace, BenchResult, Options, Spans};
use binary_jolt_arith::{Bytecode, CycleFacts};
use binary_jolt_isa::DecodeMode;
use binary_jolt_prover::{
    continuation::{AssembledChunk, ChunkBuilder, PlannedChunk, SkippedChunk},
    prover::ProverPreprocessing,
};
use binary_jolt_trace::{FactEmissionError, IncrementalAdapter};
use binary_jolt_tracer::{
    segment::{RecordDomains, Scout, ScoutProducer},
    transpile::{NativeSegmentOptions, NativeSegmentProgram},
    BinaryJoltProgram, SourceTracerBackend,
};
use binary_jolt_verifier::{statement::Statement, whir::WhirBits};
use common::jolt_device::{JoltDevice, MemoryConfig};
use common::protected_words::ProtectedWords;
use jolt_program::execution::TraceInputs;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    convert::Infallible,
    io::{self, Write},
    num::NonZeroUsize,
    sync::mpsc::sync_channel,
    thread,
    time::{Duration, Instant},
};

pub(crate) struct PreparedChunk {
    pub chunk: AssembledChunk,
    pub spans: BTreeMap<String, f64>,
    pub trace_s: f64,
    pub cycles: usize,
}

pub(crate) enum PreparedCut {
    Assembled(Box<PreparedChunk>),
    Skipped {
        index: usize,
        cycles: usize,
        cut: Box<SkippedChunk>,
    },
}

pub(crate) struct TraceSummary {
    pub cycles: usize,
    pub stopped: bool,
    pub wait_s: f64,
    pub symbol_census: Value,
}

pub(crate) struct Producer<'a> {
    pub options: &'a Options,
    pub preprocessing: &'a ProverPreprocessing<WhirBits>,
    pub statement: &'a Statement,
    pub builder: ChunkBuilder<'a, WhirBits>,
    pub spans: Spans,
    pub config: MemoryConfig,
    pub decode: DecodeMode,
    pub elf: Vec<u8>,
    pub input: Vec<u8>,
    pub advice: Option<AdviceTrace>,
    pub selected_cuts: Option<&'a [usize]>,
}

pub(super) fn warm_scout(
    elf: &[u8],
    bytecode: &Bytecode,
    decode: DecodeMode,
    protected: Option<&ProtectedWords>,
    domains: &RecordDomains,
) -> BenchResult<()> {
    let source = BinaryJoltProgram::from_elf_bytes_with_profile(
        elf.to_vec(),
        bytecode.configuration().source_profile(),
    );
    let kernel = NativeSegmentProgram::compile(
        &source,
        decode,
        bytecode,
        protected.cloned(),
        domains,
        NativeSegmentOptions::default(),
    )?;
    let timing = kernel.timings();
    writeln!(
        io::stderr().lock(),
        "scout generate_s={} compile_s={} load_s={}",
        timing.generate.as_secs_f64(),
        timing.compile.as_secs_f64(),
        timing.load.as_secs_f64()
    )?;
    Ok(())
}

pub(crate) fn start_scout(
    program: &BinaryJoltProgram,
    bytecode: &Bytecode,
    decode: DecodeMode,
    protected: Option<ProtectedWords>,
    inputs: TraceInputs,
    domains: RecordDomains,
    image: &[(u64, u64)],
) -> BenchResult<Scout> {
    let warm = std::env::var_os("JOLT_WARM_SCOUT").is_some();
    let scout = Scout::for_program(program, bytecode, decode, protected, inputs, domains, image)?;
    if warm && scout.producer() != ScoutProducer::Native {
        return Err("warm scout did not run native code".into());
    }
    writeln!(io::stderr().lock(), "scout producer={:?}", scout.producer())?;
    Ok(scout)
}

impl Producer<'_> {
    pub fn run(
        self,
        mut send: impl FnMut(PreparedCut) -> BenchResult<()>,
    ) -> BenchResult<TraceSummary> {
        if self.options.command == "census" {
            return self.census();
        }
        let Self {
            options,
            preprocessing,
            statement,
            builder,
            spans,
            config,
            decode,
            elf,
            input,
            advice,
            selected_cuts,
        } = self;
        let bytecode = preprocessing.bytecode();
        let source = BinaryJoltProgram::from_elf_bytes_with_profile(
            elf,
            bytecode.configuration().source_profile(),
        );
        let advised = advice.is_some();
        let (protected, advice) = match advice {
            Some(advice) => (Some(advice.protected), advice.bytes),
            None => (None, Vec::new()),
        };
        let (cutter, mut assembler) = builder.into_scout_stages()?;
        let (cuts, received) = sync_channel::<PlannedChunk>(0);
        let (release_ram, wait_ram) = sync_channel(0);
        let dispatch = tracing::dispatcher::get_default(Clone::clone);
        let mut cycles = 0_usize;
        let mut wait_s = 0.0;
        let mut last = Instant::now();
        let stopped = thread::scope(|scope| -> BenchResult<bool> {
            let tracer = scope.spawn(move || {
                tracing::dispatcher::with_default(&dispatch, || -> BenchResult<_> {
                    let mut port_counts = ([0; 4], 0);
                    let execution = cutter.plan_execution(
                        |domains, image| {
                            start_scout(
                                &source,
                                bytecode,
                                decode,
                                protected,
                                TraceInputs::new(input, advice, Vec::new(), config),
                                domains,
                                image,
                            )
                        },
                        |scout| {
                            port_counts = (scout.keccak_counts(), scout.bigint_calls());
                            check_scout_device(&statement.device, scout.device(), advised)
                        },
                        |cut| -> BenchResult<bool> {
                            let stop = !cut.is_terminal()
                                && !options.complete
                                && options
                                    .chunks
                                    .is_some_and(|limit| cut.index().checked_add(1) == Some(limit));
                            tracing::info_span!("continuation.trace_wait", chunk = cut.index())
                                .in_scope(|| {
                                    cuts.send(cut).map_err(|_| "chunk assembler stopped")?;
                                    wait_ram.recv().map_err(|_| "chunk assembler stopped")
                                })?;
                            Ok(!stop)
                        },
                    )?;
                    Ok((execution, port_counts))
                })
            });
            let build = (move |cycles: &mut usize, wait_s: &mut f64| -> BenchResult<()> {
                for planned in received {
                    let index = planned.index();
                    let rows = planned.admitted_rows();
                    *cycles = cycles.checked_add(rows).ok_or("trace length overflow")?;
                    let prepare =
                        tracing::info_span!("continuation.prepare", chunk = index).entered();
                    let cut =
                        if selected_cuts.is_some_and(|cuts| cuts.binary_search(&index).is_err()) {
                            let cut = assembler.skip_planned(planned)?;
                            let _ = release_ram.send(());
                            drop(prepare);
                            drop(spans.take(Some(index)));
                            PreparedCut::Skipped {
                                index,
                                cycles: rows,
                                cut: Box::new(cut),
                            }
                        } else {
                            let boundary_replays = planned.boundary_replays();
                            let chunk = assembler.assemble_planned(planned, || {
                                let _ = release_ram.send(());
                            })?;
                            drop(prepare);
                            let mut phases = spans.take(Some(index));
                            let _ = phases.insert(
                                format!("{index}:boundary_replayed_segments"),
                                boundary_replays as f64,
                            );
                            let host_s = phases
                                .iter()
                                .filter(|(key, _)| key.ends_with(":continuation.chunk"))
                                .map(|(_, value)| value)
                                .sum::<f64>();
                            PreparedCut::Assembled(Box::new(PreparedChunk {
                                chunk,
                                spans: phases,
                                trace_s: excluding_build(last.elapsed(), host_s, "chunk")?,
                                cycles: rows,
                            }))
                        };
                    let wait = Instant::now();
                    send(cut)?;
                    *wait_s += wait.elapsed().as_secs_f64();
                    last = Instant::now();
                }
                Ok(())
            })(&mut cycles, &mut wait_s);
            let trace = tracer.join();
            build?;
            let (execution, (keccak_calls, bigint_calls)) =
                trace.map_err(|_| "source scout panicked")??;
            if let Some(execution) = execution {
                if options.configuration.xkeccak() {
                    let rows = execution.dimensions.trace_length;
                    super::emit(json!({
                        "kind":"trace_geometry", "source_cycles":rows,
                        "source_expanded_cycles":rows, "adapted_cycles":rows,
                        "keccak_calls":keccak_calls, "bigint_calls":bigint_calls,
                        "straddles":execution.straddles, "output_checked":true,
                    }))?;
                }
                Ok(false)
            } else {
                Ok(true)
            }
        })?;
        Ok(TraceSummary {
            cycles,
            stopped,
            wait_s,
            symbol_census: Value::Null,
        })
    }

    fn census(self) -> BenchResult<TraceSummary> {
        let bytecode = self.preprocessing.bytecode();
        let image = self.preprocessing.image();
        let sink = IncrementalAdapter::new(
            bytecode,
            &image,
            self.statement.device.memory_layout.clone(),
            self.preprocessing.program().metadata().entry_pc,
            |_: CycleFacts| Ok::<_, FactEmissionError<Infallible>>(()),
        )?
        .without_padding();
        let sink = Census::new(sink, &self.elf, self.options.symbol_census)?;
        let source = BinaryJoltProgram::from_elf_bytes_with_profile(
            self.elf,
            bytecode.configuration().source_profile(),
        );
        let backend = SourceTracerBackend::for_bytecode(bytecode, self.decode);
        let backend = if self.options.trace_parallel {
            backend
        } else {
            backend.with_streaming_rows(NonZeroUsize::new(1 << 14).ok_or("zero source chunk")?)
        };
        let execution = backend.trace_into(
            &source,
            TraceInputs::new(self.input, Vec::new(), Vec::new(), self.config),
            sink,
        )?;
        let (summary, census) = execution.trace;
        let _ = CycleFacts::stall(bytecode, summary.final_pc).ok_or("trace ends at no halt")?;
        check_scout_device(&self.statement.device, &execution.device, false)?;
        Ok(TraceSummary {
            cycles: summary.source_rows,
            stopped: false,
            wait_s: 0.0,
            symbol_census: census,
        })
    }
}

pub(crate) fn check_scout_device(
    expected: &JoltDevice,
    actual: &JoltDevice,
    advised: bool,
) -> BenchResult<()> {
    if actual.inputs != expected.inputs
        || actual.outputs != expected.outputs
        || actual.trusted_advice != expected.trusted_advice
        || (!advised && actual.untrusted_advice != expected.untrusted_advice)
        || actual.panic != expected.panic
        || actual.memory_layout != expected.memory_layout
    {
        return Err("trace public I/O differs from statement".into());
    }
    Ok(())
}

fn excluding_build(interval: Duration, host_s: f64, phase: &str) -> BenchResult<f64> {
    let host = Duration::try_from_secs_f64(host_s)
        .map_err(|e| format!("host build time {host_s} s is not a duration: {e}"))?;
    let rest = interval.checked_sub(host).ok_or_else(|| {
        format!("host build of {host:?} exceeds its containing {phase} interval of {interval:?}")
    })?;
    Ok(rest.as_secs_f64())
}
