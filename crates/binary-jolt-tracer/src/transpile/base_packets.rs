use binary_jolt_isa::Stride;
use binary_jolt_isa::{GfPairWords, PortCounts, PortCycle};

use super::TranspileError;

mod checkpoint;
mod cut;
mod execution;
pub(super) mod extension;
mod native;
mod plan;
pub use plan::NativeBasePlan;
mod producer;
mod replay;
pub(super) use replay::NodeReplay;
pub(super) mod release;
mod segment_cache;
pub use checkpoint::NativeBaseCheckpoint;
use cut::CutData;
pub use cut::NativeBaseCutCursor;
pub(super) use cut::WRITE;
pub(super) use execution::NativeBaseLog;
pub use execution::{
    NativeBaseExecution, NativeSegmentOptimization, NativeSegmentOptions, NativeSegmentProgram,
    PreparedSegmentKey,
};
pub(super) use native::memory_base;
pub use producer::NativeBaseProgram;
pub use release::{NativeBaseBinary, NativeBasePreload};
pub(crate) use segment_cache::{has_segments, segment_key};

/// Execution state at a transport boundary, with absolute row ordinals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeBaseBoundary {
    pub source_row: usize,
    pub adapted_row: usize,
    pub pc: u64,
    pub registers: [u64; 32],
    pub ram_zero: u64,
}

/// A straddling access's second old word.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeBaseSecondWord {
    pub source_row: usize,
    pub old: u64,
    /// Reserved at zero by the native packet ABI.
    pub added_rows: u8,
}

/// An execution interval for compact device ingress. The prover chooses the
/// proof cut. Expansion uses authenticated RAM from the predecessor and the
/// source machine state at the boundary.
/// `old_words` contains ordinary memory accesses.
#[derive(Debug)]
pub struct NativeBasePacket {
    start: NativeBaseBoundary,
    end: NativeBaseBoundary,
    old_words: Vec<u64>,
    second_words: Vec<NativeBaseSecondWord>,
    port_calls: Vec<PortCycle>,
    gf_pairs: Vec<GfPairWords>,
    reached_guest_end: bool,
    cut_data: Option<CutData>,
}

impl NativeBasePacket {
    /// Takes ownership of one producer buffer and its straddle records.
    /// Straddles need a Zicclsm layout and add zero rows.
    pub fn new(
        plan: NativeBasePlan<'_>,
        start: NativeBaseBoundary,
        end: NativeBaseBoundary,
        max_source_rows: usize,
        old_words: Vec<u64>,
        second_words: Vec<NativeBaseSecondWord>,
    ) -> Result<Self, TranspileError> {
        let invalid = || TranspileError::TraceLog("invalid native base transport interval");
        let lane = plan.rows_bytecode().configuration();
        let source_rows = end
            .source_row
            .checked_sub(start.source_row)
            .filter(|rows| (1..=max_source_rows).contains(rows))
            .ok_or_else(invalid)?;
        if [start, end]
            .iter()
            .any(|boundary| !Stride::FULL.is_text_pc(boundary.pc) || boundary.registers[0] != 0)
            || second_words.len() > old_words.len()
            || second_words
                .windows(2)
                .any(|words| words[0].source_row >= words[1].source_row)
            || second_words.iter().any(|word| {
                !(start.source_row..end.source_row).contains(&word.source_row)
                    || word.added_rows != 0
                    || !lane.zicclsm()
            })
        {
            return Err(invalid());
        }

        let adapted_end = start.adapted_row.checked_add(source_rows);
        if adapted_end != Some(end.adapted_row) || old_words.len() > source_rows {
            return Err(invalid());
        }
        Ok(Self {
            start,
            end,
            old_words,
            second_words,
            port_calls: Vec::new(),
            gf_pairs: Vec::new(),
            reached_guest_end: false,
            cut_data: None,
        })
    }

    pub fn start(&self) -> NativeBaseBoundary {
        self.start
    }

    pub fn end(&self) -> NativeBaseBoundary {
        self.end
    }

    /// Always absent for native packets.
    pub fn scratch(&self) -> Option<([u64; 3], [u64; 3])> {
        None
    }

    pub fn old_words(&self) -> &[u64] {
        &self.old_words
    }

    pub fn second_words(&self) -> &[NativeBaseSecondWord] {
        &self.second_words
    }

    /// Whether this interval ends where the native executor finished.
    pub fn reached_guest_end(&self) -> bool {
        self.reached_guest_end
    }

    /// Ordered single-cycle calls from the host port fixture.
    pub fn port_calls(&self) -> &[PortCycle] {
        &self.port_calls
    }

    pub fn gf_pairs(&self) -> &[GfPairWords] {
        &self.gf_pairs
    }

    pub fn port_counts(&self) -> Option<PortCounts> {
        PortCounts::default().checked_extend(
            self.end.source_row - self.start.source_row,
            &self.port_calls,
        )
    }

    /// Counts guest instructions across the packet or a span clipped at cut
    /// cursors from this packet. `None` uses the corresponding packet boundary.
    /// Each port call counts as one source row.
    pub fn architectural_cycles(
        &self,
        start: Option<NativeBaseCutCursor>,
        end: Option<NativeBaseCutCursor>,
    ) -> Option<usize> {
        let first = start.map_or(self.start.source_row, |cut| cut.source_row);
        let last = end.map_or(self.end.source_row, |cut| cut.source_row);
        if first < self.start.source_row || last > self.end.source_row {
            return None;
        }
        last.checked_sub(first)
    }
}
