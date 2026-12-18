use std::sync::Arc;

use binary_jolt_arith::{records::ExecutionRecords, BitsRow, Layout, Variant};
use binary_jolt_isa::PortCycle;
use binary_jolt_kernels::{
    memory::{ports::RamPortWord, RamPortEvents},
    source::{
        layout::{PackedFields, TraceLayout},
        trace::HostTraceColumns,
    },
    BinaryJoltKernelError,
};
use binary_jolt_pcs::par_concat_into;
use binary_jolt_tracer::segment::{ColumnBuffers, Fragment, SegmentData};
use common::jolt_device::MemoryLayout;
use rayon::ThreadPool;
use tracing::info_span;

use super::{PlannedChunk, PlannedFragment};
use crate::{
    continuation::{
        budget::RecordOffsets,
        padding_fact,
        port_events::{append_call_words, append_straddle_words},
        ChunkingError,
    },
    error::BinaryJoltProverError,
    key::StaticBytecode,
    plane::{BinaryJoltWitness, CommittedBits, PrecompileCycles, Witness, WitnessTrace},
};

mod records;
mod table;
use records::{
    check_and_rebase_fragment, merge_execution_records_reusing, preallocate_task_records,
    recycle_slab, IntegerBuffers, SpareExpansion,
};
pub(super) use stream::{
    Chunk0StreamConfig, Chunk0StreamExpander, PendingPreExpandedChunk, STREAM_BATCH_SEGMENTS,
};
#[cfg(feature = "test-utils")]
pub(crate) use table::expand_table_caches_empty;
pub(super) use table::ExpandTableCache;
use table::{ExpandCacheSlot, ExpandPortEvent, ExpandTable};

const SEGMENTS_PER_TASK: usize = 64;
type ExpandedChunk<D> = (
    Witness<D>,
    Arc<[BitsRow]>,
    Records,
    Option<ExecutionRecords>,
    u64,
);

pub(super) struct Expansion<'a> {
    pub(super) spare: Option<ColumnBuffers<u64>>,
    pub(super) port_starts: Vec<(usize, usize)>,
    pub(super) port_words: Vec<RamPortWord>,
    pub(super) precompile_records: Option<ExecutionRecords>,
    pub(super) record_precompiles: bool,
    pub(super) layout: Layout,
    pub(super) bytecode: StaticBytecode,
    pub(super) io: &'a MemoryLayout,
    pub(super) cycles: usize,
    pub(super) initial_ram: Vec<(u64, u64)>,
    pub(super) initial_registers: Vec<u64>,
    pub(super) final_ram: Option<Arc<Vec<u64>>>,
    pub(super) final_ram_words: usize,
    pub(super) defer_relayout: bool,
}

pub(super) struct FusedWitness {
    pub(super) witness: BinaryJoltWitness,
}

pub(super) struct CommittedRow<D> {
    pub(super) words: [u64; TraceLayout::TRACE_WORDS],
    pub(super) digit: D,
    pub(super) bits: [BitsRow; 2],
}

struct Records {
    selectors: [u64; Variant::SELECTOR_ROWS],
    positions: PrecompileCycles,
    calls: Vec<PortCycle>,
    starts: Vec<(usize, usize)>,
    words: Vec<RamPortWord>,
    precompiles: Option<ExecutionRecords>,
}

impl Default for Records {
    fn default() -> Self {
        Self {
            selectors: [0; Variant::SELECTOR_ROWS],
            positions: PrecompileCycles::default(),
            calls: Vec::new(),
            starts: Vec::new(),
            words: Vec::new(),
            precompiles: None,
        }
    }
}

impl Records {
    fn append(
        &mut self,
        mut other: Self,
        word_start: usize,
    ) -> (Vec<RamPortWord>, Option<ExecutionRecords>) {
        for (sum, count) in self.selectors.iter_mut().zip(other.selectors) {
            *sum += count;
        }
        self.positions.append(other.positions);
        self.calls.append(&mut other.calls);
        self.starts.extend(
            other
                .starts
                .into_iter()
                .map(|(cycle, start)| (cycle, word_start + start)),
        );
        (other.words, other.precompiles)
    }
}

impl PlannedFragment {
    fn fragment<'a>(&'a self, bulk: &'a SegmentData) -> Result<Fragment<'a>, ChunkingError> {
        let data = self.data.as_deref().unwrap_or(bulk);
        if let Some([left, right]) = self.split.as_deref() {
            let local = |n: u64| {
                n.checked_sub(data.tape_origin)
                    .and_then(|v| usize::try_from(v).ok())
                    .ok_or(ChunkingError::Dimension)
            };
            let tape = local(left.checkpoint.tape_cursor)?..local(right.checkpoint.tape_cursor)?;
            return Ok(Fragment {
                entry: left.checkpoint,
                exit: right.checkpoint,
                tape: data.tape.get(tape).ok_or(ChunkingError::Dimension)?,
                ports: data
                    .ports
                    .get(self.ports.start as usize..self.ports.end as usize)
                    .ok_or(ChunkingError::Dimension)?,
                post_words: &data.post_words,
            });
        }
        Ok(Fragment::from_checkpoints(
            self.entry,
            self.exit,
            self.ports.clone(),
            data,
        )?)
    }
}

impl PlannedChunk {
    pub(super) fn expand(
        mut self,
        request: Expansion<'_>,
        pool: Option<&ThreadPool>,
    ) -> Result<FusedWitness, ChunkingError> {
        let _witness = info_span!("continuation.witness").entered();
        let _span = info_span!("trace.expand", chunk = self.index()).entered();
        if let Some(pending) = self.preexpanded.take() {
            let admitted_rows = self.admitted_rows();
            let end_registers = self.end.registers;
            drop(self);
            let pre = pending.join()?;
            return if let Some(pool) = pool {
                pool.install(|| pre.into_witness(request, admitted_rows, &end_registers))
            } else {
                pre.into_witness(request, admitted_rows, &end_registers)
            };
        }
        if let Some(pool) = pool {
            pool.install(|| self.expand_witness(request))
        } else {
            self.expand_witness(request)
        }
    }

    fn expand_witness(mut self, request: Expansion<'_>) -> Result<FusedWitness, ChunkingError> {
        let Expansion {
            spare,
            port_starts,
            port_words,
            precompile_records,
            record_precompiles,
            layout,
            bytecode,
            io,
            cycles,
            initial_ram,
            initial_registers,
            final_ram,
            final_ram_words,
            defer_relayout: _,
        } = request;
        let admitted_rows = self.admitted_rows();
        let end_registers = self.end.registers;
        let trace_layout = Arc::new(TraceLayout::new(&layout));
        let (trace, bits, summary, precompiles, final_pc) =
            if let Ok(fields) = trace_layout.fields().packed::<u64>() {
                let spare = SpareExpansion {
                    columns: spare,
                    port_starts,
                    port_words,
                    precompile_records,
                };
                let (witness, bits, summary, records, pc) = self.expand_columns(
                    &bytecode,
                    &trace_layout,
                    fields,
                    (cycles, spare),
                    io,
                    record_precompiles,
                )?;
                (WitnessTrace::Narrow(witness), bits, summary, records, pc)
            } else {
                drop(spare);
                let fields = trace_layout
                    .fields()
                    .packed()
                    .map_err(BinaryJoltKernelError::from)
                    .map_err(BinaryJoltProverError::from)?;
                let spare = SpareExpansion {
                    columns: None,
                    port_starts,
                    port_words,
                    precompile_records,
                };
                let (witness, bits, summary, records, pc) = self.expand_columns(
                    &bytecode,
                    &trace_layout,
                    fields,
                    (cycles, spare),
                    io,
                    record_precompiles,
                )?;
                (WitnessTrace::Wide(witness), bits, summary, records, pc)
            };
        // Release tape and fragment storage before building port events and admission.
        drop(self);
        let ram_ports =
            RamPortEvents::from_expansion(cycles, final_ram_words, summary.starts, summary.words)
                .map_err(BinaryJoltProverError::from)?;
        let calls = summary.calls;
        let final_registers = std::iter::once(0)
            .chain(end_registers)
            .take(initial_registers.len())
            .collect();
        let mut witness = BinaryJoltWitness {
            layout,
            bytecode,
            bits: CommittedBits::Canonical(bits),
            trace,
            ram_ports,
            port_calls: calls.into(),
            precompile_records: precompiles.map(Arc::new),
            variant_cycles: summary.selectors,
            initial_ram: Arc::new(initial_ram),
            initial_registers,
            final_registers,
            final_ram: final_ram.unwrap_or_default(),
            final_pc,
            id: Default::default(),
        };
        if admitted_rows < cycles {
            witness.trace.set_constant_tail(admitted_rows)?;
        }
        Ok(FusedWitness { witness })
    }

    fn expand_columns<D: ExpandCacheSlot>(
        &mut self,
        bytecode: &StaticBytecode,
        trace_layout: &Arc<TraceLayout>,
        fields: PackedFields<'_, D>,
        (cycles, spare): (usize, SpareExpansion<D>),
        io: &MemoryLayout,
        record_precompiles: bool,
    ) -> Result<ExpandedChunk<D>, ChunkingError> {
        let SpareExpansion {
            columns: spare_columns,
            port_starts: spare_starts,
            port_words: mut spare_port_words,
            precompile_records: spare_precompiles,
        } = spare;
        let code = bytecode.bytecode();
        let layout = trace_layout.layout();
        let encoder =
            ExpandTable::get_or_build(&self.expand_cache, layout, code, fields, &self.expander)?;
        let first = usize::try_from(self.start.row).map_err(|_| ChunkingError::Dimension)?;
        let stride = self.cut.record_counts.len();
        if self.fragment_record_offsets.len() != self.fragments.len().saturating_mul(stride) {
            return Err(ChunkingError::Dimension);
        }
        let totals = self.classes.offsets(&self.cut.record_counts)?;
        let mut buffers = IntegerBuffers::new(&totals)?;
        let mut record_destination = buffers.destinations();
        let mut tasks = Vec::new();
        let mut next = 0;
        let mut offsets = RecordOffsets::default();
        let fragment_count = self.fragments.len();
        let mut group_start = 0;
        while group_start < fragment_count {
            let group_end = (group_start + SEGMENTS_PER_TASK).min(fragment_count);
            let items = &self.fragments[group_start..group_end];
            let end = self
                .fragments
                .get(group_end)
                .map_or(self.admitted_rows(), |item| item.output_offset);
            let end_offsets = if group_end < fragment_count {
                self.classes.offsets(
                    &self.fragment_record_offsets[group_end * stride..(group_end + 1) * stride],
                )?
            } else {
                totals
            };
            let count = end.checked_sub(next).ok_or(ChunkingError::Dimension)?;
            let ports = end_offsets
                .ports
                .checked_sub(offsets.ports)
                .ok_or(ChunkingError::Dimension)?;
            tasks.push((
                count,
                (
                    group_start,
                    items,
                    record_destination.take(&offsets, &end_offsets)?,
                    offsets,
                    end_offsets,
                    next,
                    ports,
                ),
            ));
            next = end;
            offsets = end_offsets;
            group_start = group_end;
        }
        record_destination.finish()?;
        if next != self.admitted_rows() {
            return Err(ChunkingError::Dimension);
        }
        let mut final_pc = self.end.pc;
        let mut summary = Records {
            starts: spare_starts,
            ..Records::default()
        };
        summary.starts.clear();
        let padding = if next < cycles {
            let filler = padding_fact(code, self.cut.ending, final_pc)?;
            final_pc = filler.next_pc;
            let row = encoder.encode_padding(
                next,
                &filler,
                self.end.word_zero,
                &mut summary.selectors,
                &mut summary.positions,
            )?;
            for count in &mut summary.selectors {
                *count *= (cycles - next) as u64;
            }
            Some((row.words, row.digit, row.bits))
        } else {
            None
        };
        let fragment_offsets = self.fragment_record_offsets.as_slice();
        let bulk_data = &self.data;
        let classes = self.classes;
        let ((words, digits, bits), results) = self.expander.init_columns_reusing(
            cycles,
            1 << layout.log_sheets(),
            spare_columns,
            tasks,
            padding,
            |expander,
             (
                group_start,
                items,
                mut record_destination,
                mut offsets,
                end_offsets,
                start,
                ports,
            ),
             destination| {
                let mut records = Records {
                    starts: Vec::with_capacity(ports),
                    words: Vec::with_capacity(ports.saturating_mul(2)),
                    ..Records::default()
                };
                let mut task_records = record_precompiles
                    .then(|| preallocate_task_records(&offsets, &end_offsets))
                    .transpose()?;
                let mut replay_state = expander.replay_state();
                let mut cycle = start;
                for (local_idx, item) in items.iter().enumerate() {
                    if item.output_offset != cycle {
                        return Err(ChunkingError::Dimension);
                    }
                    let next_idx = group_start + local_idx + 1;
                    let after = if local_idx + 1 < items.len() {
                        classes.offsets(
                            &fragment_offsets[next_idx * stride..(next_idx + 1) * stride],
                        )?
                    } else {
                        end_offsets
                    };
                    let mut fragment_records = record_destination.take(&offsets, &after)?;
                    let mut port_offsets = offsets;
                    let before_records = task_records.as_ref().map_or([0; 4], |r| {
                        [
                            r.bigint.len(),
                            r.keccak.len(),
                            r.gf.len(),
                            r.carryless.len(),
                        ]
                    });
                    let fragment = item.fragment(bulk_data)?;
                    expander.visit_expand(
                        &mut replay_state,
                        fragment,
                        task_records.as_mut(),
                        |step, event| {
                            let (advice, port_event) = encoder.encode_step_into(
                                cycle,
                                first,
                                step,
                                event,
                                destination,
                                &mut records.selectors,
                                &mut records.positions,
                            )?;
                            if let Some((opcode, word)) = advice {
                                fragment_records.advice(cycle, opcode, word)?;
                            }
                            if let Some(port_event) = port_event {
                                records.starts.push((cycle, records.words.len()));
                                match port_event {
                                    ExpandPortEvent::Call(mut call) => {
                                        call.cycle -= first;
                                        append_call_words(
                                            &call,
                                            io,
                                            &mut port_offsets,
                                            &mut records.words,
                                        )?;
                                        records.calls.push(call);
                                    }
                                    ExpandPortEvent::Straddle {
                                        is_store,
                                        first_address,
                                        pre,
                                        deltas,
                                    } => {
                                        append_straddle_words(
                                            is_store,
                                            first_address,
                                            pre,
                                            deltas,
                                            io,
                                            &mut port_offsets,
                                            &mut records.words,
                                        )?;
                                    }
                                }
                            }
                            cycle += 1;
                            Ok::<_, ChunkingError>(())
                        },
                    )?;
                    if let Some(task_records) = &mut task_records {
                        check_and_rebase_fragment(
                            task_records,
                            before_records,
                            &offsets,
                            &after,
                            first,
                        )?;
                    }
                    fragment_records.finish()?;
                    offsets = after;
                }
                record_destination.finish()?;
                records.precompiles = task_records;
                Ok::<_, ChunkingError>(records)
            },
        )?;
        // Recycle or release tape and fragments before merging records and building the witness view.
        recycle_slab(
            std::mem::take(&mut self.data),
            self.slab_recycle.take().as_ref(),
        );
        self.fragments = Vec::new();
        self.fragment_record_offsets = Vec::new();
        let integer_records = buffers.finish();
        let mut port_words = Vec::with_capacity(results.len());
        let mut precompile_parts = record_precompiles.then(|| Vec::with_capacity(results.len()));
        let mut next_word = 0_usize;
        for result in results {
            let next = next_word
                .checked_add(result.words.len())
                .ok_or(ChunkingError::Dimension)?;
            let (words, precompiles) = summary.append(result, next_word);
            port_words.push(words);
            if let (Some(parts), Some(part)) = (&mut precompile_parts, precompiles) {
                parts.push(part);
            }
            next_word = next;
        }
        let precompiles = precompile_parts
            .map(|parts| merge_execution_records_reusing(&totals, parts, spare_precompiles))
            .transpose()?;
        let non_empty_port_words = port_words.iter().filter(|w| !w.is_empty()).count();
        summary.words = match non_empty_port_words {
            0 => Vec::new(),
            1 => port_words
                .into_iter()
                .find(|w| !w.is_empty())
                .unwrap_or_default(),
            _ => {
                par_concat_into(&port_words, &mut spare_port_words);
                spare_port_words
            }
        };
        let columns = HostTraceColumns { words, digits };
        let mut witness = Witness::new(Arc::clone(trace_layout), columns, bytecode)?;
        if layout.configuration().m() {
            witness.integer_records = Some(Arc::new(integer_records));
        }
        witness.precompile_cycles = Some(Arc::new(std::mem::take(&mut summary.positions)));
        Ok((witness, bits, summary, precompiles, final_pc))
    }
}

pub(super) mod stream {
    use std::{
        env, mem,
        sync::{
            mpsc::{channel, Receiver, Sender, SyncSender},
            Arc,
        },
        thread::{self, Builder, JoinHandle},
    };

    use binary_jolt_arith::{
        layout::TRACE_ROW_WORDS, records::ExecutionRecords, BitsRow, Configuration, Layout,
        TraceExponent, Variant,
    };
    use binary_jolt_kernels::{
        memory::{ports::RamPortWord, RamPortEvents},
        source::{
            layout::{DigitField, DigitFields, TraceLayout},
            trace::HostTraceColumns,
        },
        BinaryJoltKernelError,
    };
    use binary_jolt_tracer::segment::{FragmentExpander, SegmentData, StreamingColumns};
    use binary_jolt_verifier::{
        preprocessing::VerifierPreprocessing,
        statement::{CheckedInputs, Statement},
        whir::WhirBits,
    };
    use common::jolt_device::MemoryLayout;
    use jolt_utils::par_concat;
    use rayon::{
        prelude::{
            IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
            IntoParallelRefMutIterator, ParallelIterator,
        },
        ThreadPool, ThreadPoolBuilder,
    };
    use tracing::{info_span, warn};

    use super::{
        records::{
            check_and_rebase_fragment, merge_execution_records, preallocate_task_records,
            recycle_slab, IntegerBuffers,
        },
        table::{ExpandPortEvent, ExpandTable, ExpandTableCache, RowBitEncoder, UnpackedRow},
        Expansion, FusedWitness, Records, SEGMENTS_PER_TASK,
    };
    use crate::{
        continuation::{
            budget::{ChunkCensus, RecordClasses, RecordOffsets},
            capacity::{CapacityPolicy, CapacityProfile},
            padding_fact,
            port_events::{append_call_words, append_straddle_words},
            scout::{max_worker_threads, PlannedFragment},
            ChunkEnd, ChunkingError,
        },
        error::BinaryJoltProverError,
        integer::{IntegerRecords, OPCODES},
        key::StaticBytecode,
        plane::{
            BinaryJoltWitness, CommittedBits, DigitWord, PrecompileCycles, Witness, WitnessTrace,
        },
    };

    /// Number of 1,024-row segments per chunk-0 streaming expansion batch (2,097,152 rows =
    /// 32 tasks of 64 segments, matching 32 host threads).
    pub(in crate::continuation::scout) const STREAM_BATCH_SEGMENTS: usize = 2048;

    /// Minimum chunk cycle count before streaming chunk-0 expansion activates.
    const MIN_STREAM_CYCLES: usize = 1 << 20;

    pub(in crate::continuation::scout) struct Chunk0StreamConfig {
        pub(in crate::continuation::scout) bytecode: StaticBytecode,
        pub(in crate::continuation::scout) io: MemoryLayout,
        pub(in crate::continuation::scout) cycles: usize,
        pub(in crate::continuation::scout) log_K_bytecode: usize,
        pub(in crate::continuation::scout) lowest_address: u64,
        pub(in crate::continuation::scout) configuration: Configuration,
        pub(in crate::continuation::scout) classes: RecordClasses,
        pub(in crate::continuation::scout) stride: usize,
        pub(in crate::continuation::scout) expander: FragmentExpander,
        pub(in crate::continuation::scout) expand_cache: Arc<ExpandTableCache>,
        pub(in crate::continuation::scout) slab_recycle: Option<SyncSender<SegmentData>>,
        pub(in crate::continuation::scout) verifier: Option<VerifierPreprocessing<WhirBits>>,
        pub(in crate::continuation::scout) genesis: Box<Statement>,
        pub(in crate::continuation::scout) log_T: TraceExponent,
        pub(in crate::continuation::scout) warm_teardown: bool,
    }

    enum StreamMessage {
        Batch {
            fragments: Vec<PlannedFragment>,
            fragment_record_offsets: Vec<u64>,
            slab: Arc<SegmentData>,
            start_row: usize,
            end_row: usize,
            end_offsets: Box<RecordOffsets>,
            log_K_ram: u8,
            census: Option<Box<ChunkCensus>>,
        },
        Finish {
            fragments: Vec<PlannedFragment>,
            fragment_record_offsets: Vec<u64>,
            slab: Box<SegmentData>,
            admitted_rows: usize,
            ending: ChunkEnd,
            end_pc: u64,
            end_word_zero: u64,
            totals: Box<RecordOffsets>,
            log_K_ram: u8,
            census: Option<Box<ChunkCensus>>,
        },
    }

    /// Witness columns and records expanded incrementally during chunk-0 scouting.
    pub(in crate::continuation::scout) struct PreExpandedChunk {
        layout: Layout,
        words: [Vec<u64>; TRACE_ROW_WORDS],
        digits: Vec<u64>,
        bits: Arc<[BitsRow]>,
        integer_records: IntegerRecords,
        summary: Records,
        precompiles: Option<ExecutionRecords>,
        final_pc: u64,
    }

    /// Handle to chunk-0 expansion finishing asynchronously after scout handoff.
    pub(in crate::continuation::scout) struct PendingPreExpandedChunk {
        worker: Option<JoinHandle<Result<PreExpandedChunk, ChunkingError>>>,
        warm_teardown: bool,
    }

    impl PendingPreExpandedChunk {
        pub(in crate::continuation::scout) fn join(
            mut self,
        ) -> Result<PreExpandedChunk, ChunkingError> {
            if !self.warm_teardown {
                let handle = self.worker.take().ok_or(ChunkingError::Dimension)?;
                return info_span!("trace.expand.stream_join")
                    .in_scope(|| handle.join())
                    .map_err(|_| ChunkingError::Dimension)?;
            }
            let _span = info_span!("trace.expand.stream_join").entered();
            let handle = self.worker.take().ok_or(ChunkingError::Dimension)?;
            let join_latch = crate::prover::latch_warm_teardown_join();
            match handle.join() {
                Ok(result) => {
                    if let Some(latch) = join_latch {
                        latch.release();
                    }
                    result
                }
                Err(payload) => {
                    crate::prover::latch_warm_teardown(true);
                    crate::prover::record_warm_teardown_fault(|| {
                        "chunk-0 pre-expansion worker panicked".to_owned()
                    });
                    crate::prover::dispose_panic_payload(payload);
                    Err(ChunkingError::Dimension)
                }
            }
        }
    }

    impl Drop for PendingPreExpandedChunk {
        fn drop(&mut self) {
            if let Some(handle) = self.worker.take() {
                if !self.warm_teardown {
                    match handle.join() {
                        Ok(Ok(_)) => {}
                        Ok(Err(error)) => {
                            warn!(%error, "discarded chunk-0 pre-expansion failed");
                        }
                        Err(_) => {
                            warn!("discarded chunk-0 pre-expansion worker panicked");
                        }
                    }
                    return;
                }
                let _lease = crate::prover::enter_warm_teardown_lease(thread::panicking());
                match handle.join() {
                    Ok(Ok(_)) => {}
                    Ok(Err(error)) => {
                        warn!(%error, "discarded chunk-0 pre-expansion failed");
                    }
                    Err(payload) => {
                        warn!("discarded chunk-0 pre-expansion worker panicked");
                        crate::prover::record_warm_teardown_fault(|| {
                            "chunk-0 pre-expansion worker panicked".to_owned()
                        });
                        crate::prover::dispose_panic_payload(payload);
                    }
                }
            }
        }
    }

    pub(in crate::continuation::scout) struct Chunk0StreamExpander {
        config: Option<Box<Chunk0StreamConfig>>,
        sender: Option<Sender<StreamMessage>>,
        worker: Option<JoinHandle<Result<PreExpandedChunk, ChunkingError>>>,
        next_start_row: usize,
        active: bool,
        warm_teardown: bool,
    }

    impl Chunk0StreamExpander {
        pub(in crate::continuation::scout) fn new(config: Box<Chunk0StreamConfig>) -> Self {
            let warm_teardown = config.warm_teardown;
            Self {
                config: Some(config),
                sender: None,
                worker: None,
                next_start_row: 0,
                active: false,
                warm_teardown,
            }
        }

        pub(in crate::continuation::scout) const fn is_active(&self) -> bool {
            self.active
        }

        pub(in crate::continuation::scout) fn can_start(&self, log_K_ram: u8) -> bool {
            let Some(cfg) = &self.config else {
                return self.active;
            };
            if cfg.cycles < MIN_STREAM_CYCLES {
                return false;
            }
            let Ok(layout) = Layout::new_with_configuration(
                cfg.log_K_bytecode,
                usize::from(log_K_ram),
                cfg.lowest_address,
                cfg.configuration,
            ) else {
                return false;
            };
            layout.log_sheets() == 0 && TraceLayout::new(&layout).fields().packed::<u64>().is_ok()
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "transfers one detached fragment batch with its record offsets and census hint"
        )]
        pub(in crate::continuation::scout) fn push_batch(
            &mut self,
            fragments: Vec<PlannedFragment>,
            fragment_record_offsets: Vec<u64>,
            slab: Arc<SegmentData>,
            end_row: usize,
            end_offsets: &RecordOffsets,
            log_K_ram: u8,
            census: Option<Box<ChunkCensus>>,
        ) -> Result<(), ChunkingError> {
            if self.sender.is_none() {
                let cfg = self.config.take().ok_or(ChunkingError::Dimension)?;
                let (tx, rx) = channel();
                let dispatch = tracing::dispatcher::get_default(Clone::clone);
                let handle = Builder::new()
                    .name("chunk0-expand".into())
                    .spawn(move || {
                        tracing::dispatcher::with_default(&dispatch, || run_worker(&cfg, rx))
                    })
                    .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))?;
                self.sender = Some(tx);
                self.worker = Some(handle);
                self.active = true;
            }
            let start_row = self.next_start_row;
            self.next_start_row = end_row;
            let sender = self.sender.as_ref().ok_or(ChunkingError::Dimension)?;
            if sender
                .send(StreamMessage::Batch {
                    fragments,
                    fragment_record_offsets,
                    slab,
                    start_row,
                    end_row,
                    end_offsets: Box::new(*end_offsets),
                    log_K_ram,
                    census,
                })
                .is_err()
            {
                if let Some(handle) = self.worker.take() {
                    if !self.warm_teardown {
                        match handle.join() {
                            Ok(Err(error)) => return Err(error),
                            _ => return Err(ChunkingError::Dimension),
                        }
                    }
                    let _lease = crate::prover::enter_warm_teardown_lease(true);
                    match handle.join() {
                        Ok(Err(error)) => return Err(error),
                        Ok(Ok(_)) => return Err(ChunkingError::Dimension),
                        Err(payload) => {
                            crate::prover::record_warm_teardown_fault(|| {
                                "chunk-0 stream expander worker panicked".to_owned()
                            });
                            crate::prover::dispose_panic_payload(payload);
                            return Err(ChunkingError::Dimension);
                        }
                    }
                }
                return Err(ChunkingError::Dimension);
            }
            Ok(())
        }

        #[expect(
            clippy::too_many_arguments,
            reason = "transfers the final tail segments and cut metadata to complete chunk-0 expansion"
        )]
        pub(in crate::continuation::scout) fn submit_finish(
            mut self,
            fragments: Vec<PlannedFragment>,
            fragment_record_offsets: Vec<u64>,
            slab: Box<SegmentData>,
            admitted_rows: usize,
            ending: ChunkEnd,
            end_pc: u64,
            end_word_zero: u64,
            totals: &RecordOffsets,
            log_K_ram: u8,
            census: Option<Box<ChunkCensus>>,
        ) -> Result<Option<PendingPreExpandedChunk>, ChunkingError> {
            if !self.active {
                return Ok(None);
            }
            let sender = self.sender.take().ok_or(ChunkingError::Dimension)?;
            let _ = sender.send(StreamMessage::Finish {
                fragments,
                fragment_record_offsets,
                slab,
                admitted_rows,
                ending,
                end_pc,
                end_word_zero,
                totals: Box::new(*totals),
                log_K_ram,
                census,
            });
            drop(sender);
            let worker = self.worker.take().ok_or(ChunkingError::Dimension)?;
            Ok(Some(PendingPreExpandedChunk {
                worker: Some(worker),
                warm_teardown: self.warm_teardown,
            }))
        }
    }

    impl Drop for Chunk0StreamExpander {
        fn drop(&mut self) {
            if !self.warm_teardown {
                drop(self.sender.take());
                if self
                    .worker
                    .take()
                    .is_some_and(|handle| handle.join().is_err())
                {
                    warn!("discarded chunk-0 streaming expansion worker panicked");
                }
                return;
            }
            let _lease = crate::prover::enter_warm_teardown_lease(thread::panicking());
            drop(self.sender.take());
            if let Some(handle) = self.worker.take() {
                if let Err(payload) = handle.join() {
                    warn!("discarded chunk-0 streaming expansion worker panicked");
                    crate::prover::record_warm_teardown_fault(|| {
                        "chunk-0 stream expander worker panicked".to_owned()
                    });
                    crate::prover::dispose_panic_payload(payload);
                }
            }
        }
    }

    struct WorkerState {
        layout: Layout,
        trace_layout: Arc<TraceLayout>,
        columns: StreamingColumns<u64>,
        integer_parts: Vec<IntegerBuffers>,
        summary: Records,
        port_words: Vec<Vec<RamPortWord>>,
        precompile_parts: Vec<ExecutionRecords>,
        next_word: usize,
    }

    #[derive(Clone, Copy)]
    struct FieldSpecs {
        bc: DigitField,
        ram: DigitField,
        pos: DigitField,
        kd: DigitField,
        sb: DigitField,
        jl: DigitField,
        var: DigitField,
    }

    impl FieldSpecs {
        fn from_fields(fields: &DigitFields) -> Self {
            Self {
                bc: fields.bytecode_index(),
                ram: fields.ram_index(),
                pos: fields.position(),
                kd: fields.keys_differ(),
                sb: fields.should_branch(),
                jl: fields.jalr_low_bit(),
                var: fields.variant(),
            }
        }
    }

    #[inline(always)]
    fn repack_digit<D: DigitWord>(
        old: u64,
        inc: u64,
        from: FieldSpecs,
        to: FieldSpecs,
    ) -> (D, UnpackedRow) {
        let bc_index = (old >> from.bc.shift()) & from.bc.mask();
        let ram_index = (old >> from.ram.shift()) & from.ram.mask();
        let pos = ((old >> from.pos.shift()) & from.pos.mask()) as u8;
        let keys_differ = ((old >> from.kd.shift()) & from.kd.mask()) != 0;
        let should_branch = ((old >> from.sb.shift()) & from.sb.mask()) != 0;
        let jalr_low_bit = ((old >> from.jl.shift()) & from.jl.mask()) != 0;
        let var = (old >> from.var.shift()) & from.var.mask();
        let digit = (D::from_u64(bc_index) << to.bc.shift())
            | (D::from_u64(ram_index) << to.ram.shift())
            | (D::from_u64(u64::from(pos)) << to.pos.shift())
            | (D::from_u64(u64::from(keys_differ)) << to.kd.shift())
            | (D::from_u64(u64::from(should_branch)) << to.sb.shift())
            | (D::from_u64(u64::from(jalr_low_bit)) << to.jl.shift())
            | (D::from_u64(var) << to.var.shift());
        let row = UnpackedRow {
            inc,
            bc_index,
            ram_index,
            pos,
            keys_differ,
            should_branch,
            jalr_low_bit,
        };
        (digit, row)
    }

    fn select_stream_layout(
        cfg: &Chunk0StreamConfig,
        log_K_ram: u8,
        census: Option<&ChunkCensus>,
    ) -> Result<Layout, ChunkingError> {
        let admitted = (|| -> Option<Layout> {
            let verifier = cfg.verifier.as_ref()?;
            let census = census?;
            let profile = CapacityProfile::for_chunk(census).ok()?;
            let records = census
                .calls
                .declare(
                    &census.m,
                    &census.bigint,
                    &census.straddles,
                    &CapacityPolicy::Profile(profile),
                )
                .ok()?;
            let metadata = verifier.program().metadata();
            let advice = verifier
                .admission()
                .selected_row()
                .requires_advice_envelope();
            let checked = CheckedInputs::of_record_header(
                verifier,
                &cfg.genesis,
                cfg.log_T,
                log_K_ram,
                records,
                metadata.entry_pc,
                advice,
            )
            .ok()?;
            let candidate = checked.families().layout();
            (candidate.log_sheets() == 0
                && TraceLayout::new(candidate).fields().packed::<u64>().is_ok())
            .then(|| candidate.clone())
        })();
        if let Some(layout) = admitted {
            return Ok(layout);
        }
        Layout::new_with_configuration(
            cfg.log_K_bytecode,
            usize::from(log_K_ram),
            cfg.lowest_address,
            cfg.configuration,
        )
        .map_err(|_| ChunkingError::Dimension)
    }

    fn ensure_ram_layout(
        cfg: &Chunk0StreamConfig,
        state: &mut Option<WorkerState>,
        log_K_ram: u8,
        census: Option<&ChunkCensus>,
    ) -> Result<(), ChunkingError> {
        let target_ram = usize::from(log_K_ram);
        if let Some(active) = state.as_mut() {
            if active.layout.log_K_ram() >= target_ram {
                return Ok(());
            }
            let new_layout = select_stream_layout(cfg, log_K_ram, census)?;
            if new_layout.log_sheets() != 0 {
                return Err(ChunkingError::Dimension);
            }
            let new_trace_layout = Arc::new(TraceLayout::new(&new_layout));
            let _ = new_trace_layout
                .fields()
                .packed::<u64>()
                .map_err(|_| ChunkingError::Dimension)?;
            let from = FieldSpecs::from_fields(active.trace_layout.fields());
            let to = FieldSpecs::from_fields(new_trace_layout.fields());
            let row_encoder = RowBitEncoder::new(&new_layout)?;
            active.columns.repack_written_single_sheet(
                TraceLayout::inc_word(),
                |digit, inc, bits_row| {
                    let (new_digit, row) = repack_digit::<u64>(*digit, inc, from, to);
                    *digit = new_digit;
                    let (bits0, _) = row_encoder.encode(row);
                    *bits_row = bits0;
                },
            )?;
            active.layout = new_layout;
            active.trace_layout = new_trace_layout;
            return Ok(());
        }
        let layout = select_stream_layout(cfg, log_K_ram, census)?;
        if layout.log_sheets() != 0 {
            return Err(ChunkingError::Dimension);
        }
        let trace_layout = Arc::new(TraceLayout::new(&layout));
        let _ = trace_layout
            .fields()
            .packed::<u64>()
            .map_err(|_| ChunkingError::Dimension)?;
        let columns = StreamingColumns::new(cfg.cycles, 1)?;
        *state = Some(WorkerState {
            layout,
            trace_layout,
            columns,
            integer_parts: Vec::new(),
            summary: Records::default(),
            port_words: Vec::new(),
            precompile_parts: Vec::new(),
            next_word: 0,
        });
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "processes one detached batch of fragments directly into streaming columns"
    )]
    fn expand_fragment_batch(
        cfg: &Chunk0StreamConfig,
        state: &mut WorkerState,
        fragments: &[PlannedFragment],
        fragment_record_offsets: &[u64],
        bulk_data: &SegmentData,
        start_row: usize,
        end_row: usize,
        end_offsets: &RecordOffsets,
    ) -> Result<(), ChunkingError> {
        if fragments.is_empty() {
            if start_row != end_row {
                return Err(ChunkingError::Dimension);
            }
            return Ok(());
        }
        let stride = cfg.stride;
        if fragment_record_offsets.len() != fragments.len().saturating_mul(stride) {
            return Err(ChunkingError::Dimension);
        }
        let fields = state
            .trace_layout
            .fields()
            .packed::<u64>()
            .map_err(|_| ChunkingError::Dimension)?;
        let encoder = ExpandTable::get_or_build(
            &cfg.expand_cache,
            &state.layout,
            cfg.bytecode.bytecode(),
            fields,
            &cfg.expander,
        )?;
        let start_offsets = cfg.classes.offsets(&fragment_record_offsets[..stride])?;
        let mut batch_m = [0_usize; OPCODES];
        for (slot, (end, start)) in batch_m
            .iter_mut()
            .zip(end_offsets.m.into_iter().zip(start_offsets.m))
        {
            *slot = end.checked_sub(start).ok_or(ChunkingError::Dimension)?;
        }
        let mut batch_integers = IntegerBuffers::new(&RecordOffsets {
            m: batch_m,
            ..RecordOffsets::default()
        })?;
        let mut record_destination = batch_integers.destinations();
        let mut tasks = Vec::new();
        let mut next = start_row;
        let mut offsets = start_offsets;
        let fragment_count = fragments.len();
        let mut group_start = 0;
        while group_start < fragment_count {
            let group_end = (group_start + SEGMENTS_PER_TASK).min(fragment_count);
            let items = &fragments[group_start..group_end];
            let end = fragments
                .get(group_end)
                .map_or(end_row, |item| item.output_offset);
            let group_end_offsets = if group_end < fragment_count {
                cfg.classes.offsets(
                    &fragment_record_offsets[group_end * stride..(group_end + 1) * stride],
                )?
            } else {
                *end_offsets
            };
            let count = end.checked_sub(next).ok_or(ChunkingError::Dimension)?;
            let ports = group_end_offsets
                .ports
                .checked_sub(offsets.ports)
                .ok_or(ChunkingError::Dimension)?;
            tasks.push((
                count,
                (
                    group_start,
                    items,
                    record_destination.take(&offsets, &group_end_offsets)?,
                    offsets,
                    group_end_offsets,
                    next,
                    ports,
                ),
            ));
            next = end;
            offsets = group_end_offsets;
            group_start = group_end;
        }
        record_destination.finish()?;
        if next != end_row {
            return Err(ChunkingError::Dimension);
        }
        let classes = cfg.classes;
        let expander = &cfg.expander;
        let io = &cfg.io;
        let results = state.columns.write_batch(
            tasks,
            |(
                group_start,
                items,
                mut record_destination,
                mut offsets,
                group_end_offsets,
                start,
                ports,
            ),
             destination| {
                let mut records = Records {
                    starts: Vec::with_capacity(ports),
                    words: Vec::with_capacity(ports.saturating_mul(2)),
                    ..Records::default()
                };
                let mut task_records = preallocate_task_records(&offsets, &group_end_offsets)?;
                let mut replay_state = expander.replay_state();
                let mut cycle = start;
                for (local_idx, item) in items.iter().enumerate() {
                    if item.output_offset != cycle {
                        return Err(ChunkingError::Dimension);
                    }
                    let next_idx = group_start + local_idx + 1;
                    let after = if local_idx + 1 < items.len() {
                        classes.offsets(
                            &fragment_record_offsets[next_idx * stride..(next_idx + 1) * stride],
                        )?
                    } else {
                        group_end_offsets
                    };
                    let mut fragment_records = record_destination.take(&offsets, &after)?;
                    let mut port_offsets = offsets;
                    let before_records = [
                        task_records.bigint.len(),
                        task_records.keccak.len(),
                        task_records.gf.len(),
                        task_records.carryless.len(),
                    ];
                    let fragment = item.fragment(bulk_data)?;
                    expander.visit_expand(
                        &mut replay_state,
                        fragment,
                        Some(&mut task_records),
                        |step, event| {
                            let (advice, port_event) = encoder.encode_step_into(
                                cycle,
                                0,
                                step,
                                event,
                                destination,
                                &mut records.selectors,
                                &mut records.positions,
                            )?;
                            if let Some((opcode, word)) = advice {
                                fragment_records.advice(cycle, opcode, word)?;
                            }
                            if let Some(port_event) = port_event {
                                records.starts.push((cycle, records.words.len()));
                                match port_event {
                                    ExpandPortEvent::Call(call) => {
                                        append_call_words(
                                            &call,
                                            io,
                                            &mut port_offsets,
                                            &mut records.words,
                                        )?;
                                        records.calls.push(call);
                                    }
                                    ExpandPortEvent::Straddle {
                                        is_store,
                                        first_address,
                                        pre,
                                        deltas,
                                    } => {
                                        append_straddle_words(
                                            is_store,
                                            first_address,
                                            pre,
                                            deltas,
                                            io,
                                            &mut port_offsets,
                                            &mut records.words,
                                        )?;
                                    }
                                }
                            }
                            cycle += 1;
                            Ok::<_, ChunkingError>(())
                        },
                    )?;
                    check_and_rebase_fragment(
                        &mut task_records,
                        before_records,
                        &offsets,
                        &after,
                        0,
                    )?;
                    fragment_records.finish()?;
                    offsets = after;
                }
                record_destination.finish()?;
                records.precompiles = Some(task_records);
                Ok::<_, ChunkingError>(records)
            },
        )?;
        state.integer_parts.push(batch_integers);
        for result in results {
            let next_word = state
                .next_word
                .checked_add(result.words.len())
                .ok_or(ChunkingError::Dimension)?;
            let (words, precompiles) = state.summary.append(result, state.next_word);
            state.port_words.push(words);
            if let Some(part) = precompiles {
                state.precompile_parts.push(part);
            }
            state.next_word = next_word;
        }
        Ok(())
    }

    fn run_in_pool<T: Send>(pool: Option<&ThreadPool>, work: impl FnOnce() -> T + Send) -> T {
        if let Some(pool) = pool {
            pool.install(work)
        } else {
            work()
        }
    }

    fn run_worker(
        cfg: &Chunk0StreamConfig,
        receiver: Receiver<StreamMessage>,
    ) -> Result<PreExpandedChunk, ChunkingError> {
        let dedicated_pool: Option<ThreadPool> = env::var("BINARY_JOLT_CHUNK0_EXPAND_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .map(|threads| threads.min(max_worker_threads()))
            .filter(|&threads| threads != 0)
            .map(|threads| {
                ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .map_err(|error| BinaryJoltProverError::Scheme(Box::new(error)))
            })
            .transpose()?;
        let mut state: Option<WorkerState> = None;
        while let Ok(message) = receiver.recv() {
            match message {
                StreamMessage::Batch {
                    fragments,
                    fragment_record_offsets,
                    slab,
                    start_row,
                    end_row,
                    end_offsets,
                    log_K_ram,
                    census,
                } => {
                    let _span =
                        info_span!("trace.expand.stream_batch", start_row, end_row).entered();
                    run_in_pool(dedicated_pool.as_ref(), || -> Result<(), ChunkingError> {
                        ensure_ram_layout(cfg, &mut state, log_K_ram, census.as_deref())?;
                        let active = state.as_mut().ok_or(ChunkingError::Dimension)?;
                        expand_fragment_batch(
                            cfg,
                            active,
                            &fragments,
                            &fragment_record_offsets,
                            &slab,
                            start_row,
                            end_row,
                            &end_offsets,
                        )
                    })?;
                    drop(fragments);
                    if let Ok(slab) = Arc::try_unwrap(slab) {
                        recycle_slab(slab, cfg.slab_recycle.as_ref());
                    }
                }
                StreamMessage::Finish {
                    fragments,
                    fragment_record_offsets,
                    slab,
                    admitted_rows,
                    ending,
                    end_pc,
                    end_word_zero,
                    totals,
                    log_K_ram,
                    census,
                } => {
                    let _span = info_span!("trace.expand.stream_finish", admitted_rows).entered();
                    return run_in_pool(dedicated_pool.as_ref(), || {
                        ensure_ram_layout(cfg, &mut state, log_K_ram, census.as_deref())?;
                        let mut active = state.take().ok_or(ChunkingError::Dimension)?;
                        let tail_start = active.columns.written();
                        expand_fragment_batch(
                            cfg,
                            &mut active,
                            &fragments,
                            &fragment_record_offsets,
                            &slab,
                            tail_start,
                            admitted_rows,
                            &totals,
                        )?;
                        drop(fragments);
                        recycle_slab(*slab, cfg.slab_recycle.as_ref());
                        if active.columns.written() != admitted_rows {
                            return Err(ChunkingError::Dimension);
                        }
                        let mut final_pc = end_pc;
                        let padding = if admitted_rows < cfg.cycles {
                            let fields = active
                                .trace_layout
                                .fields()
                                .packed::<u64>()
                                .map_err(|_| ChunkingError::Dimension)?;
                            let encoder = ExpandTable::get_or_build(
                                &cfg.expand_cache,
                                &active.layout,
                                cfg.bytecode.bytecode(),
                                fields,
                                &cfg.expander,
                            )?;
                            let filler = padding_fact(cfg.bytecode.bytecode(), ending, final_pc)?;
                            final_pc = filler.next_pc;
                            let mut pad_selectors = [0_u64; Variant::SELECTOR_ROWS];
                            let mut pad_positions = PrecompileCycles::default();
                            let row = encoder.encode_padding(
                                admitted_rows,
                                &filler,
                                end_word_zero,
                                &mut pad_selectors,
                                &mut pad_positions,
                            )?;
                            let pad_count = (cfg.cycles - admitted_rows) as u64;
                            for (sum, count) in
                                active.summary.selectors.iter_mut().zip(pad_selectors)
                            {
                                *sum += count * pad_count;
                            }
                            pad_positions.append(mem::take(&mut active.summary.positions));
                            active.summary.positions = pad_positions;
                            Some((row.words, row.digit, row.bits))
                        } else {
                            None
                        };
                        let (words, digits, bits) = active.columns.finish(padding)?;
                        let integer_records = IntegerBuffers::merge(&totals, active.integer_parts)?;
                        let precompiles =
                            Some(merge_execution_records(&totals, active.precompile_parts)?);
                        let non_empty_port_words =
                            active.port_words.iter().filter(|w| !w.is_empty()).count();
                        active.summary.words = match non_empty_port_words {
                            0 => Vec::new(),
                            1 => active
                                .port_words
                                .into_iter()
                                .find(|w| !w.is_empty())
                                .unwrap_or_default(),
                            _ => par_concat(&active.port_words),
                        };
                        Ok(PreExpandedChunk {
                            layout: active.layout,
                            words,
                            digits,
                            bits,
                            integer_records,
                            summary: active.summary,
                            precompiles,
                            final_pc,
                        })
                    });
                }
            }
        }
        Err(ChunkingError::Dimension)
    }

    fn repack_to_narrow(
        old_fields: FieldSpecs,
        new_layout: &Layout,
        new_fields: FieldSpecs,
        words: [Vec<u64>; TRACE_ROW_WORDS],
        mut digits: Vec<u64>,
        mut bits: Arc<[BitsRow]>,
        admitted_rows: usize,
    ) -> Result<(HostTraceColumns<u64>, Arc<[BitsRow]>), ChunkingError> {
        let cycles = digits.len();
        let live = admitted_rows.min(cycles);
        let encoder = RowBitEncoder::new(new_layout)?;
        let inc = &words[TraceLayout::inc_word()];
        let ram_limit = 1_u64
            .checked_shl(new_fields.ram.bits() as u32)
            .unwrap_or(u64::MAX);
        let tail = if live < cycles {
            let (tail_digit, tail_row) =
                repack_digit::<u64>(digits[live], inc[live], old_fields, new_fields);
            if tail_row.ram_index >= ram_limit {
                return Err(ChunkingError::Dimension);
            }
            let (tail_b0, tail_b1) = encoder.encode(tail_row);
            Some((tail_digit, tail_b0, tail_b1))
        } else {
            None
        };
        if !encoder.two_sheets() && bits.len() == cycles {
            if let Some(bits_mut) = Arc::get_mut(&mut bits) {
                let (head_digits, tail_digits) = digits.split_at_mut(live);
                let (head_bits, tail_bits) = bits_mut.split_at_mut(live);
                head_digits
                    .par_iter_mut()
                    .zip(inc[..live].par_iter())
                    .zip(head_bits.par_iter_mut())
                    .try_for_each(|((digit, &inc_word), bits_row)| {
                        let (new_digit, row) =
                            repack_digit::<u64>(*digit, inc_word, old_fields, new_fields);
                        if row.ram_index >= ram_limit {
                            return Err(ChunkingError::Dimension);
                        }
                        *digit = new_digit;
                        let (bits0, _) = encoder.encode(row);
                        *bits_row = bits0;
                        Ok(())
                    })?;
                if let Some((tail_digit, tail_b0, _)) = tail {
                    rayon::join(
                        || tail_digits.par_iter_mut().for_each(|d| *d = tail_digit),
                        || tail_bits.par_iter_mut().for_each(|b| *b = tail_b0),
                    );
                }
                return Ok((HostTraceColumns { words, digits }, bits));
            }
        }
        drop(bits);
        let sheets = 1_usize << new_layout.log_sheets();
        let mut new_bits =
            vec![[0_u64; 4]; cycles.checked_mul(sheets).ok_or(ChunkingError::Dimension)?];
        let (head_digits, tail_digits) = digits.split_at_mut(live);
        if encoder.two_sheets() {
            let (sheet0, sheet1) = new_bits.split_at_mut(cycles);
            let (head0, tail0) = sheet0.split_at_mut(live);
            let (head1, tail1) = sheet1.split_at_mut(live);
            head_digits
                .par_iter_mut()
                .zip(inc[..live].par_iter())
                .zip(head0.par_iter_mut())
                .zip(head1.par_iter_mut())
                .try_for_each(|(((digit, &inc_word), s0), s1)| {
                    let (new_digit, row) =
                        repack_digit::<u64>(*digit, inc_word, old_fields, new_fields);
                    if row.ram_index >= ram_limit {
                        return Err(ChunkingError::Dimension);
                    }
                    *digit = new_digit;
                    let (b0, b1) = encoder.encode(row);
                    *s0 = b0;
                    *s1 = b1;
                    Ok(())
                })?;
            if let Some((tail_digit, tail_b0, tail_b1)) = tail {
                rayon::join(
                    || tail_digits.par_iter_mut().for_each(|d| *d = tail_digit),
                    || {
                        rayon::join(
                            || tail0.par_iter_mut().for_each(|b| *b = tail_b0),
                            || tail1.par_iter_mut().for_each(|b| *b = tail_b1),
                        );
                    },
                );
            }
        } else {
            let (head0, tail0) = new_bits.split_at_mut(live);
            head_digits
                .par_iter_mut()
                .zip(inc[..live].par_iter())
                .zip(head0.par_iter_mut())
                .try_for_each(|((digit, &inc_word), s0)| {
                    let (new_digit, row) =
                        repack_digit::<u64>(*digit, inc_word, old_fields, new_fields);
                    if row.ram_index >= ram_limit {
                        return Err(ChunkingError::Dimension);
                    }
                    *digit = new_digit;
                    let (b0, _) = encoder.encode(row);
                    *s0 = b0;
                    Ok(())
                })?;
            if let Some((tail_digit, tail_b0, _)) = tail {
                rayon::join(
                    || tail_digits.par_iter_mut().for_each(|d| *d = tail_digit),
                    || tail0.par_iter_mut().for_each(|b| *b = tail_b0),
                );
            }
        }
        Ok((HostTraceColumns { words, digits }, Arc::from(new_bits)))
    }

    fn repack_to_wide(
        old_fields: FieldSpecs,
        new_layout: &Layout,
        new_fields: FieldSpecs,
        words: [Vec<u64>; TRACE_ROW_WORDS],
        old_digits: Vec<u64>,
    ) -> Result<(HostTraceColumns<u128>, Arc<[BitsRow]>), ChunkingError> {
        let cycles = old_digits.len();
        let encoder = RowBitEncoder::new(new_layout)?;
        let inc = &words[TraceLayout::inc_word()];
        let ram_limit = 1_u64
            .checked_shl(new_fields.ram.bits() as u32)
            .unwrap_or(u64::MAX);
        let mut digits = vec![0_u128; cycles];
        let sheets = 1_usize << new_layout.log_sheets();
        let mut new_bits =
            vec![[0_u64; 4]; cycles.checked_mul(sheets).ok_or(ChunkingError::Dimension)?];
        if encoder.two_sheets() {
            let (sheet0, sheet1) = new_bits.split_at_mut(cycles);
            old_digits
                .into_par_iter()
                .zip(digits.par_iter_mut())
                .zip(inc.par_iter())
                .zip(sheet0.par_iter_mut())
                .zip(sheet1.par_iter_mut())
                .try_for_each(|((((old, digit), &inc_word), s0), s1)| {
                    let (new_digit, row) =
                        repack_digit::<u128>(old, inc_word, old_fields, new_fields);
                    if row.ram_index >= ram_limit {
                        return Err(ChunkingError::Dimension);
                    }
                    *digit = new_digit;
                    let (b0, b1) = encoder.encode(row);
                    *s0 = b0;
                    *s1 = b1;
                    Ok(())
                })?;
        } else {
            old_digits
                .into_par_iter()
                .zip(digits.par_iter_mut())
                .zip(inc.par_iter())
                .zip(new_bits.par_iter_mut())
                .try_for_each(|(((old, digit), &inc_word), s0)| {
                    let (new_digit, row) =
                        repack_digit::<u128>(old, inc_word, old_fields, new_fields);
                    if row.ram_index >= ram_limit {
                        return Err(ChunkingError::Dimension);
                    }
                    *digit = new_digit;
                    let (b0, _) = encoder.encode(row);
                    *s0 = b0;
                    Ok(())
                })?;
        }
        Ok((HostTraceColumns { words, digits }, Arc::from(new_bits)))
    }

    impl PreExpandedChunk {
        pub(super) fn into_witness(
            mut self,
            request: Expansion<'_>,
            admitted_rows: usize,
            end_registers: &[u64; 32],
        ) -> Result<FusedWitness, ChunkingError> {
            let Expansion {
                spare,
                port_starts,
                port_words,
                precompile_records,
                record_precompiles,
                layout,
                bytecode,
                io: _,
                cycles,
                initial_ram,
                initial_registers,
                final_ram,
                final_ram_words,
                defer_relayout,
            } = request;
            drop((spare, port_starts, port_words, precompile_records));
            if self.digits.len() != cycles {
                return Err(ChunkingError::Dimension);
            }
            let can_defer_relayout = defer_relayout
                && self.layout.log_sheets() == 0
                && layout.log_sheets() == 0
                && self.layout.configuration() == layout.configuration()
                && self.layout.log_K_bytecode() == layout.log_K_bytecode()
                && self.layout.log_K_ram() == layout.log_K_ram()
                && self.layout.lowest_address() == layout.lowest_address();
            let (witness_layout, trace, bits) = if self.layout == layout || can_defer_relayout {
                let trace_layout = Arc::new(TraceLayout::new(&self.layout));
                let columns = HostTraceColumns {
                    words: self.words,
                    digits: self.digits,
                };
                let mut witness = Witness::new(Arc::clone(&trace_layout), columns, &bytecode)?;
                if self.layout.configuration().m() {
                    witness.integer_records = Some(Arc::new(self.integer_records));
                }
                witness.precompile_cycles = Some(Arc::new(mem::take(&mut self.summary.positions)));
                (self.layout, WitnessTrace::Narrow(witness), self.bits)
            } else {
                let trace_layout = Arc::new(TraceLayout::new(&layout));
                let _repack = info_span!(
                    "trace.expand.stream_repack",
                    from_ram = self.layout.log_K_ram(),
                    to_ram = layout.log_K_ram(),
                    from_bc_chunks = self.layout.bytecode_ra().len(),
                    to_bc_chunks = layout.bytecode_ra().len(),
                    from_ram_chunks = self.layout.ram_ra().len(),
                    to_ram_chunks = layout.ram_ra().len(),
                )
                .entered();
                let old_trace_layout = TraceLayout::new(&self.layout);
                let old_fields = FieldSpecs::from_fields(old_trace_layout.fields());
                let new_fields = FieldSpecs::from_fields(trace_layout.fields());
                if trace_layout.fields().packed::<u64>().is_ok() {
                    let (columns, bits) = repack_to_narrow(
                        old_fields,
                        &layout,
                        new_fields,
                        self.words,
                        self.digits,
                        self.bits,
                        admitted_rows,
                    )?;
                    let mut witness = Witness::new(Arc::clone(&trace_layout), columns, &bytecode)?;
                    if layout.configuration().m() {
                        witness.integer_records = Some(Arc::new(self.integer_records));
                    }
                    witness.precompile_cycles =
                        Some(Arc::new(mem::take(&mut self.summary.positions)));
                    (layout, WitnessTrace::Narrow(witness), bits)
                } else {
                    let _ = trace_layout
                        .fields()
                        .packed::<u128>()
                        .map_err(BinaryJoltKernelError::from)
                        .map_err(BinaryJoltProverError::from)?;
                    drop(self.bits);
                    let (columns, bits) =
                        repack_to_wide(old_fields, &layout, new_fields, self.words, self.digits)?;
                    let mut witness = Witness::new(Arc::clone(&trace_layout), columns, &bytecode)?;
                    if layout.configuration().m() {
                        witness.integer_records = Some(Arc::new(self.integer_records));
                    }
                    witness.precompile_cycles =
                        Some(Arc::new(mem::take(&mut self.summary.positions)));
                    (layout, WitnessTrace::Wide(witness), bits)
                }
            };
            let ram_ports = RamPortEvents::from_expansion(
                cycles,
                final_ram_words,
                self.summary.starts,
                self.summary.words,
            )
            .map_err(BinaryJoltProverError::from)?;
            let calls = self.summary.calls;
            let final_registers = std::iter::once(0)
                .chain(end_registers.iter().copied())
                .take(initial_registers.len())
                .collect();
            let precompile_records = if record_precompiles {
                self.precompiles.map(Arc::new)
            } else {
                None
            };
            let mut witness = BinaryJoltWitness {
                layout: witness_layout,
                bytecode,
                bits: CommittedBits::Canonical(bits),
                trace,
                ram_ports,
                port_calls: calls.into(),
                precompile_records,
                variant_cycles: self.summary.selectors,
                initial_ram: Arc::new(initial_ram),
                initial_registers,
                final_registers,
                final_ram: final_ram.unwrap_or_default(),
                final_pc: self.final_pc,
                id: Default::default(),
            };
            if admitted_rows < cycles {
                witness.trace.set_constant_tail(admitted_rows)?;
            }
            Ok(FusedWitness { witness })
        }
    }
}
