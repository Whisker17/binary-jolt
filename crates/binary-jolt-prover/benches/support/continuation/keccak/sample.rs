use super::{
    emit, peak_rss, BenchResult, ChunkBuilder, KeccakRun, MeasuredAdvice, SourceRun, Spans,
    WallTiming,
};
use crate::continuation_cpu::{digest, observed, Options};
mod integer;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakNative;
use binary_jolt_arith::TraceExponent;
use binary_jolt_isa::PortCall;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    continuation::{handoff, ChunkWitness},
    optimized::source::SourcePreparation,
    prover::ProverPreprocessing,
};
use binary_jolt_verifier::key::FamilyEntry;
use binary_jolt_verifier::whir::WhirBits;
use serde_json::{json, Value};
use std::{collections::BTreeMap, io::Error as IoError, thread, time::Instant};

impl KeccakRun<'_> {
    pub(super) fn sample(self, advice: Option<MeasuredAdvice>) -> BenchResult<()> {
        let selected = self
            .options
            .sample_chunks
            .as_deref()
            .ok_or("missing selected chunks")?;
        let parameters = Default::default();
        let preparation = SourcePreparation::Cpu;
        let ram_chunks = if self.options.prefix {
            selected
                .last()
                .and_then(|last| last.checked_add(1))
                .ok_or("selected prefix chunk count overflows")?
        } else {
            self.options.chunks.ok_or("missing chunks")?
        };
        let source = SourceRun {
            options: self.options,
            preprocessing: self.preprocessing,
            statement: &self.statement,
            config: self.config,
            elf: self.elf,
        };
        let builder = ChunkBuilder::new(
            self.preprocessing,
            &self.statement,
            TraceExponent::try_from(u64::from(self.options.log_T))?,
            None,
            &parameters,
        )?;
        let cap = advice.as_ref().map(|a| a.cap);
        let bytes = advice.as_ref().map(|a| a.trace.bytes.as_slice());
        let builder = self.routing.builder(builder, bytes)?;
        let counters = builder.counters();
        let advice_bytes = bytes.map_or(0, <[u8]>::len);
        let start = Instant::now();
        let mut samples = Samples {
            options: self.options,
            preprocessing: self.preprocessing,
            spans: &self.spans,
            wall_timing: self
                .wall_timing
                .as_ref()
                .ok_or("missing sample wall timing")?,
            start,
            proved: 0,
            proof_s: 0.0,
        };
        // A window proves on this thread while a producer thread traces and
        // builds the next chunk, as the continuation pipeline does; isolated
        // samples prove inside the trace callback, with tracing paused.
        let (trace, chunks) = if self.options.window {
            handoff::run(
                |publish| {
                    source.select(builder, advice, selected, preparation, |index, chunk| {
                        publish((index, chunk))
                    })
                },
                |(index, chunk)| samples.prove(index, chunk),
            )?
        } else {
            source.select(builder, advice, selected, preparation, |index, chunk| {
                samples.prove(index, chunk)
            })?
        };
        if samples.proved != selected.len() * self.options.samples
            || (trace.is_some() && chunks != ram_chunks)
        {
            return Err("selected chunks or complete execution chunk count differ".into());
        }
        let (stats, peak) = self.measurement.finish_with_peak();
        let rows = trace.as_ref().map(|trace| trace.rows);
        emit(json!({
            "kind":"sample_total", "continuation_cap":cap, "guest":self.options.guest,
            "capacity_policy": self.routing.policy_json(), "cutter": self.routing.report(&counters, advice_bytes)?,
            "configuration":self.options.configuration.to_string(),
            "selected_chunks":selected, "pipelined":self.options.window,
            "samples":samples.proved,
            "chunks":chunks,
            "source_cycles":rows,
            "source_expanded_cycles":rows,
            "adapted_cycles":rows,
            "keccak_calls":trace.as_ref().map(|trace| trace.keccak_calls), "output_checked":trace.is_some(),
            "prefix":self.options.prefix, "complete_trace":trace.is_some(),
            "protocol":self.options.family_protocol,
            "isolated_chunk_proofs_verified":true, "join_verified":false,
            "proof_s":samples.proof_s, "wall_s":start.elapsed().as_secs_f64(),
            "peak_rss_bytes":peak_rss()?, "peak_requested_bytes":peak,
            "final_requested_bytes":stats.final_bytes,
        }))
    }
}

struct SampleTrace {
    rows: usize,
    keccak_calls: [u64; 4],
}

impl SourceRun<'_> {
    /// Returns no whole-execution summary when a requested prefix stops tracing.
    fn select(
        self,
        builder: ChunkBuilder<'_, WhirBits>,
        advice: Option<MeasuredAdvice>,
        selected: &[usize],
        preparation: SourcePreparation,
        mut deliver: impl FnMut(usize, ChunkWitness) -> BenchResult<()>,
    ) -> BenchResult<(Option<SampleTrace>, usize)> {
        let prefix = self.options.prefix;
        let last = *selected.last().ok_or("missing selected chunks")?;
        let backend = BinaryJoltBackend::optimized();
        let admitted: &[usize] = if self.options.family_protocol == "staged" {
            &[]
        } else {
            selected
        };
        let prover = builder.into_prover(&backend);
        let prover = match preparation {
            SourcePreparation::Cpu => prover,
        };
        let (builder, mut sealer) = prover.into_parts();
        let builder = builder.admitting_cuts(admitted);
        let mut chunks = 0;
        let trace = self.plan(builder, advice, |assembler, planned| {
            let index = planned.index();
            let terminal = planned.is_terminal();
            if selected.binary_search(&index).is_ok() {
                let chunk = assembler.assemble_planned(planned, || {})?;
                deliver(index, sealer.sample_cut(chunk)?)?;
            } else {
                sealer.skip_planned(assembler.skip_planned(planned)?)?;
            }
            chunks += 1;
            Ok(terminal || !prefix || index != last)
        })?;
        let summary = trace.map(|(trace, keccak_calls)| SampleTrace {
            rows: trace.dimensions.trace_length,
            keccak_calls,
        });
        Ok((summary, chunks))
    }
}

struct Samples<'a> {
    options: &'a Options,
    preprocessing: &'a ProverPreprocessing<WhirBits>,
    spans: &'a Spans,
    wall_timing: &'a WallTiming,
    start: Instant,
    proved: usize,
    proof_s: f64,
}

impl Samples<'_> {
    fn prove(&mut self, index: usize, chunk: ChunkWitness) -> BenchResult<()> {
        let received_s = self.start.elapsed().as_secs_f64();
        let ChunkWitness {
            statement,
            witness,
            snapshot_out,
            admission,
        } = chunk;
        drop(snapshot_out);
        let live = witness
            .port_calls()
            .iter()
            .filter(|port| matches!(port.call, PortCall::Keccak(_)))
            .count();
        let thread_policy = if self.options.threads == thread::available_parallelism()?.get() {
            "all cores"
        } else {
            "fixed threads"
        };
        let m_counts = witness.integer_records().map(|records| {
            MOpcode::ALL
                .into_iter()
                .map(|opcode| (format!("{opcode:?}"), records.cycles(opcode).len()))
                .collect::<BTreeMap<_, _>>()
        });
        emit(json!({"kind":"m_opcode_catalogue",
            "classes":MOpcode::ALL.map(|opcode| format!("{opcode:?}"))}))?;
        let producer = self.spans.take(Some(index));
        drop(self.spans.take(None));
        for sample in 0..self.options.samples {
            let load_before = load_average()?;
            emit(
                json!({"kind":"sample_start", "index":index, "sample":sample,
                "keccak_live":live, "m_counts":m_counts, "load_average":load_before,
                "peak_rss_bytes":peak_rss()?}),
            )?;
            self.wall_timing.begin()?;
            let (proof, stages, proof_s) = {
                let _span = tracing::info_span!("continuation.prove.total", chunk = index, sample)
                    .entered();
                if self.options.family_protocol == "staged" {
                    let (proof, seconds) =
                        match integer::prove_integer(self.preprocessing, &statement, &witness) {
                            Ok(proof) => proof,
                            Err(failure) => {
                                emit(json!({"kind":"integer_plan", "index":index,
                                "log_T":self.options.log_T, "m_counts":m_counts,
                                "scope":"integer_component_on_prover_failure",
                                "plan":failure.diagnostic()}))?;
                                let error = failure.error;
                                emit(json!({"kind":"sample_error", "index":index,
                                "sample":sample, "phase":"prove", "log_T":self.options.log_T,
                                "m_counts":m_counts, "error":format!("{error:?}")}))?;
                                return Err(error);
                            }
                        };
                    (proof, BTreeMap::new(), seconds)
                } else {
                    observed(self.preprocessing, &statement, &witness, admission.as_ref())?
                }
            };
            let wall = self.wall_timing.finish(proof_s)?;
            let proved_s = self.start.elapsed().as_secs_f64();
            let device_times: Option<Value> = None;
            let load_after = load_average()?;
            let spans = self.spans.take(Some(index));
            let verified = integer::verify_sample(self.preprocessing, &statement, &proof)?;
            if sample == 0 && self.options.family_protocol == "staged" {
                let plan = integer::plan_summary(verified.integer_plan.as_ref());
                emit(json!({"kind":"integer_plan", "index":index,
                    "log_T":self.options.log_T, "m_counts":m_counts, "plan":plan}))?;
            }
            let families = &self.preprocessing.program().metadata().families;
            let slots = FamilyEntry::keccak_exponents(families, verified.header.exponents())
                .ok_or("missing Keccak slots")?;
            let keccak_exponent = KeccakNative::from_entries(verified.header.records())
                .map_or(0, |batch| batch.n() + 1);
            self.proved += 1;
            self.proof_s += proof_s;
            emit(json!({
                "kind":"chunk_sample", "index":index, "sample":sample, "guest":self.options.guest,
                "configuration":self.options.configuration.to_string(), "protocol":self.options.family_protocol,
                "threads":self.options.threads, "thread_policy":thread_policy,
                "log_T":self.options.log_T, "log_K_ram":verified.header.log_K_ram(),
                "keccak_live":live, "keccak_exponent":keccak_exponent, "keccak_slots":slots, "m_counts":m_counts,
                "family_exponents":verified.header.exponents(),
                "load_average_before":load_before, "load_average_after":load_after,
                "pipelined":self.options.window, "received_s":received_s, "proved_s":proved_s,
                "proof_s":proof_s, "header_s":verified.header_s,
                "verify_s":verified.verify_s, "stages":stages,
                "device_times":device_times,
                "spans":spans, "producer_spans":producer, "stage_wall_s":wall.stage_wall_s,
                "stage_span_counts":wall.span_counts,
                "classified_span_count":wall.classified_span_count,
                "classified_union_s":wall.classified_union_s,
                "cross_category_overlap_s":wall.cross_category_overlap_s,
                "base_other_s":wall.base_other_s,
                "peak_rss_bytes":peak_rss()?,
                "proof_sha3":digest(&proof), "proof_bytes":proof.len(),
                "receipt_verified":true, "join_verified":false,
            }))?;
        }
        Ok(())
    }
}

fn load_average() -> BenchResult<[f64; 3]> {
    let mut load = [0.0; 3];
    // SAFETY: getloadavg writes at most three entries to this three-element array.
    if unsafe { libc::getloadavg(load.as_mut_ptr(), 3) } != 3 {
        return Err(IoError::last_os_error().into());
    }
    Ok(load)
}
