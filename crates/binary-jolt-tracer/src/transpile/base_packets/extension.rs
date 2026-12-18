use std::ops::RangeInclusive;

use binary_jolt_arith::MemoryCall;
use binary_jolt_isa::{GfPairWords, PortCycle, PortWords, SecondWord, SourceTraceRow};

use super::{cut::CutData, NativeBasePlan, TranspileError};
use crate::source_trace::{port_scratch, CallRecords, PortCapture, RowSink, SourceExecution};
use crate::transpile::Context;

#[derive(Default)]
pub(super) struct ExtensionCapture {
    rows: Vec<SourceTraceRow>,
    second_words: Vec<SecondWord>,
}

impl ExtensionCapture {
    pub(super) fn capture(
        &mut self,
        execution: &mut SourceExecution,
        rows: usize,
        bytecode: NativeBasePlan<'_>,
        cut: &mut CutData,
        gf_pairs: &mut Vec<GfPairWords>,
    ) -> Result<(), TranspileError> {
        let invalid = || TranspileError::TraceLog("invalid native base extension capture");
        let dimensions = &mut execution.dimensions;
        let start = dimensions.trace_length;
        let mut calls = CallRecords::default();
        let _ = execution.program.run_steps(
            &mut execution.cpu,
            dimensions,
            RowSink::WithSecondWords {
                rows: &mut self.rows,
                second_words: &mut self.second_words,
                calls: &mut calls,
            },
            Some(rows),
        )?;
        if dimensions.trace_length - start != rows || !self.second_words.is_empty() {
            return Err(invalid());
        }
        gf_pairs.extend(calls.gf_pairs);
        for row in self.rows.drain(..) {
            let index = bytecode
                .index_of_pc(row.pc())
                .and_then(|i| u32::try_from(i).ok())
                .ok_or_else(invalid)?;
            cut.push_extension(index, bytecode.lowest_address(), row.ram_access())?;
        }
        Ok(())
    }
}

impl Context<'_> {
    pub(in crate::transpile) fn run_fixture_call(
        &mut self,
        pc: u64,
        cycle: usize,
        bases: [u64; 3],
        scratch: Option<&mut [PortWords; 3]>,
    ) -> Result<(Option<PortCycle>, RangeInclusive<u64>), TranspileError> {
        let invalid = || TranspileError::TraceLog("invalid native fixture call");
        let index = self.program.table.lookup(pc).ok_or_else(invalid)?;
        let instruction = &self.program.instructions[index as usize];
        let arithmetic = instruction
            .instruction
            .source_instruction()
            .row()
            .inline
            .and_then(MemoryCall::from_key)
            .ok_or_else(invalid)?;
        self.cpu.update_pc(pc);
        for (register, base) in self.cpu.x[10..13].iter_mut().zip(bases) {
            *register = base as i64;
        }
        let first = std::mem::replace(&mut self.dimensions.trace_length, cycle);
        let capture = if scratch.is_none() {
            PortCapture::Facts
        } else {
            PortCapture::Disabled
        };
        let result = self.program.execute_port_call(
            self.cpu,
            self.dimensions,
            arithmetic,
            instruction.kind,
            scratch.unwrap_or(&mut port_scratch(0)),
            capture,
        );
        self.dimensions.trace_length = first;
        Ok(result?)
    }
}
