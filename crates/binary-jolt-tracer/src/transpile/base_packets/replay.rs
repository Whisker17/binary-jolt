//! Compact node packets from the source tracer's decoded instruction loop.

use std::sync::Arc;

use binary_jolt_arith::{Addon, Bytecode, Configuration};
use binary_jolt_isa::{DecodeMode, SourceExecutionError, SourceTraceError};
use common::protected_words::ProtectedWords;
use jolt_program::execution::{ExecutionDimensions, TraceError, TraceInputs, TraceOutput};
use jolt_program::preprocess::ram::code_region;
use jolt_riscv::RamAccess;
use rayon::prelude::*;

use super::{
    execution::{check_row_bound, prepare_slab},
    NativeBaseBoundary, NativeBasePacket, NativeBasePlan, NativeBaseSecondWord,
};
use crate::{
    source_trace::{
        port_scratch,
        segment::{StepMemory, StepObserver},
        CallRecords, SourceProgram, SourceTracerBackend, CHUNK,
    },
    transpile::{checked_device, ImageCache, TranspileError},
    BinaryJoltProgram,
};

pub(in crate::transpile) struct NodeReplay {
    pub(in crate::transpile) source: Arc<SourceProgram>,
    memory_init: Vec<(u64, u8)>,
    loaded: ImageCache,
    protected: Option<ProtectedWords>,
}

impl StepMemory for NativeBasePlan<'_> {
    type Error = TranspileError;
}

impl StepObserver for NativeBasePlan<'_> {
    fn after_binary(&self, pc: u64) -> Result<(), Self::Error> {
        self.extension_index(pc).map(|_| ())
    }

    fn before_port(&self, pc: u64) -> Result<(), Self::Error> {
        self.port_index(pc).map(|_| ())
    }

    fn reserve_call<T>(&self, records: &mut Vec<T>) -> Result<(), Self::Error> {
        records
            .try_reserve(1)
            .map_err(|error| TranspileError::Allocation(error.to_string()))
    }
}

impl NodeReplay {
    pub(in crate::transpile) fn prepare(
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        mode: DecodeMode,
        protected: Option<ProtectedWords>,
    ) -> Result<Self, TranspileError> {
        if program.elf_bytes().is_empty() {
            return Err(SourceExecutionError::Trace(TraceError::MissingElfBytes).into());
        }
        let (instructions, memory_init, _, _) =
            crate::decode_with_mode(program.elf_bytes(), &program.profile(), mode)
                .map_err(|error| SourceExecutionError::Trace(TraceError::Program(error)))?;
        NativeBasePlan::Registered(bytecode).bind_fixture(&instructions)?;
        let table =
            SourceTracerBackend::for_bytecode(bytecode, mode).native_table(&instructions)?;
        let _ = code_region(instructions.iter().map(|i| (i.address(), false)), 0)
            .map_err(|error| SourceExecutionError::Trace(TraceError::Preprocessing(error)))?;
        let profile = Configuration::RV64I.with(Addon::M).source_profile();
        for instruction in &instructions {
            let pc = instruction.address();
            let source = instruction.source_instruction();
            let call = table.native_call(instruction);
            if source.row().is_compressed || (!call && !profile.supports_source(source.kind())) {
                return Err(SourceTraceError::UnsupportedInstruction {
                    pc,
                    kind: source.kind(),
                }
                .into());
            }
        }
        let decoded = instructions
            .into_par_iter()
            .map(|instruction| table.decode(instruction, false))
            .collect();
        Ok(Self {
            source: Arc::new(SourceProgram::from_decoded(decoded, table)),
            memory_init,
            loaded: ImageCache::default(),
            protected,
        })
    }

    pub(in crate::transpile) fn capture(
        &self,
        program: &BinaryJoltProgram,
        bytecode: &Bytecode,
        inputs: TraceInputs,
        limit: usize,
        mut emit: impl FnMut(NativeBasePacket) -> Result<(), TranspileError>,
    ) -> Result<TraceOutput<()>, TranspileError> {
        let device = checked_device(&inputs)?;
        let lowest = device.memory_layout.get_lowest_address();
        if lowest != bytecode.lowest_address() {
            return Err(TranspileError::Identity);
        }
        check_row_bound(limit)?;
        let mut cpu = self
            .loaded
            .instantiate(program, inputs, device, &self.memory_init)?;
        cpu.ram.source_misaligned_accesses = bytecode.configuration().zicclsm();
        cpu.ram.source_protected_words.clone_from(&self.protected);
        let mut dimensions = ExecutionDimensions::default();
        let mut start = NativeBaseBoundary::capture(&mut cpu, lowest, 0);
        loop {
            let budget = CHUNK.min(limit - start.source_row);
            let mut old_words = Vec::new();
            let mut second_words = Vec::new();
            prepare_slab(&mut old_words, budget)?;
            prepare_slab(&mut second_words, budget)?;
            let mut calls = CallRecords::default();
            let more = self.source.run_steps_mode::<true, _>(
                &mut cpu,
                &mut dimensions,
                |row, second| {
                    if !matches!(row.ram_access(), RamAccess::NoOp) {
                        old_words.push(row.ram_pre_value());
                    }
                    if let Some(word) = second {
                        second_words.push(NativeBaseSecondWord {
                            source_row: word.row as usize,
                            old: word.pre_value,
                            added_rows: 0,
                        });
                    }
                },
                Some(&mut calls),
                Some(budget),
                |_| {},
                &mut NativeBasePlan::Registered(bytecode),
                &mut port_scratch(0),
            )?;
            let end = NativeBaseBoundary::capture(&mut cpu, lowest, dimensions.trace_length);
            if end.source_row > limit || (more && end.source_row == limit) {
                return Err(TranspileError::RowLimit(limit));
            }
            // Replay only consumes old words and extension facts. It never cuts a packet.
            let packet = NativeBasePacket {
                start,
                end,
                old_words,
                second_words,
                port_calls: calls.ports,
                gf_pairs: calls.gf_pairs,
                reached_guest_end: !more,
                cut_data: None,
            };
            packet.check_capture(bytecode.configuration().port_calls())?;
            emit(packet)?;
            if !more {
                break;
            }
            start = end;
        }
        let (advice, _, _, device) = cpu.finish();
        Ok(TraceOutput::with_dimensions(
            dimensions,
            (),
            device,
            None,
            Some(advice.into_bytes()),
        ))
    }
}
