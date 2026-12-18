#[expect(dead_code, reason = "only phase recording is used by this benchmark")]
#[path = "../../../../binary-jolt-kernels/benches/support/allocator.rs"]
pub(super) mod allocator;
#[expect(
    dead_code,
    reason = "shares fixture reporting and allocator inventory phases with adapter benchmarks"
)]
#[path = "../profile.rs"]
mod profile;
#[expect(
    dead_code,
    reason = "adapter fixtures also time setup without a member"
)]
#[path = "../timing.rs"]
mod timing;

pub use allocator::AllocationMeasurement;
use binary_jolt_kernels::source::layout::{DigitField, PackedFields, TraceLayout};
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    commitment::BitsCommitmentProver,
    error::BinaryJoltProverError,
    plane::{BinaryJoltWitness, DigitWord, TraceRef, WitnessTraceRef},
    prover::{prove_observed, ProverPreprocessing},
};
use binary_jolt_verifier::statement::Statement;
pub use profile::Reporter;
use profile::BATCHES;
use std::sync::Arc;
use std::{
    collections::BTreeMap,
    fmt::{Display, Formatter, Result as FormatResult},
    time::{Duration, Instant},
};
use timing::Timing;
pub struct Driver {
    pub backend: BinaryJoltBackend,
    timings: [Arc<Timing>; BATCHES.len()],
}

impl Driver {
    /// Adds hook totals and available member/round attribution after the proof timer stops.
    pub fn record_phases(&self, phases: &mut BTreeMap<String, Duration>, details: bool) {
        for (stage, timing) in BATCHES.into_iter().zip(&self.timings) {
            timing.record_phases(stage, phases, details);
        }
    }

    pub fn prove<S: BitsCommitmentProver>(
        &self,
        preprocessing: &ProverPreprocessing<S>,
        statement: &Statement,
        witness: &BinaryJoltWitness,
    ) -> Result<(Vec<u8>, BTreeMap<String, Duration>), BinaryJoltProverError> {
        let mut active: Option<(&'static str, Instant)> = None;
        let mut phases = BTreeMap::new();
        let proof = prove_observed(preprocessing, statement, witness, &self.backend, |next| {
            let now = Instant::now();
            if let Some((name, start)) = active.take() {
                let key = format!("{name}_wall");
                let _ = phases.insert(key, now.duration_since(start));
            }
            if next != "complete" {
                active = Some((next, now));
            }
        })?;
        Ok((proof, phases))
    }

    pub fn new() -> Self {
        let (backend, timings) = timing::profiled_backend();
        Self { backend, timings }
    }
}

/// Aggregate trace properties; equality of digit subsequences is a sufficient
/// condition for a zero folded slope, rather than a field-dependent test.
pub struct TraceStatistics {
    pub cycles: usize,
    pub log_k_ram: usize,
    pub log_k_bytecode: usize,
    pub ram_widths: Vec<usize>,
    pub bytecode_widths: Vec<usize>,
    pub identical_terminal_suffix: usize,
    pub nonzero_ram_indices: usize,
    pub nonzero_inc: usize,
    pub zero_inc_bytes: usize,
    pub inc_bytes: usize,
    pub zero_word_bytes: usize,
    pub word_bytes: usize,
    pub ram_pairs: [PairStatistics; 4],
    pub bytecode_pairs: [PairStatistics; 4],
}

pub struct PairStatistics {
    pub round: usize,
    pub pairs: usize,
    pub identical_columns: Vec<usize>,
    pub any_identical_column: usize,
}

impl Display for TraceStatistics {
    fn fmt(&self, f: &mut Formatter<'_>) -> FormatResult {
        write!(f, "cycles={} log_k_ram={} log_k_bytecode={} ram_widths={:?} bytecode_widths={:?} identical_terminal_suffix={} nonzero_ram_indices={} nonzero_inc={} zero_inc_bytes={} inc_bytes={} zero_word_bytes={} word_bytes={}",
            self.cycles, self.log_k_ram, self.log_k_bytecode, self.ram_widths,
            self.bytecode_widths, self.identical_terminal_suffix,
            self.nonzero_ram_indices, self.nonzero_inc, self.zero_inc_bytes,
            self.inc_bytes, self.zero_word_bytes, self.word_bytes)?;
        for (name, rounds) in [("ram", &self.ram_pairs), ("bytecode", &self.bytecode_pairs)] {
            for round in rounds {
                write!(
                    f,
                    " {name}_round{}={{pairs:{} identical_columns:{:?} any_identical_column:{}}}",
                    round.round, round.pairs, round.identical_columns, round.any_identical_column
                )?;
            }
        }
        Ok(())
    }
}

pub fn trace_statistics(witness: &BinaryJoltWitness) -> TraceStatistics {
    match witness.trace() {
        WitnessTraceRef::Narrow(trace) => statistics_typed(witness, trace),
        WitnessTraceRef::Wide(trace) => statistics_typed(witness, trace),
    }
}

#[expect(
    clippy::naive_bytecount,
    reason = "the untimed trace statistics pass counts fixed eight-byte words rather than a byte buffer"
)]
#[expect(
    clippy::unwrap_used,
    reason = "benchmark witnesses use the layout-selected digit word and hold words for every cycle"
)]
fn statistics_typed<D: DigitWord>(
    witness: &BinaryJoltWitness,
    trace: TraceRef<'_, D>,
) -> TraceStatistics {
    let slice = trace.view().as_slice();
    let packed = slice.fields();
    let fields = packed.fields();
    let digits = slice.digits();
    let inc = |cycle| slice.word(TraceLayout::inc_word(), cycle).unwrap();
    let cycles = witness.cycle_count();
    let mut identical_terminal_suffix = 0;
    if let Some(last) = cycles.checked_sub(1) {
        identical_terminal_suffix = (0..cycles)
            .rev()
            .take_while(|&cycle| {
                (0..1 << witness.layout().log_sheets()).all(|sheet| {
                    witness.bits()[sheet * cycles + cycle] == witness.bits()[sheet * cycles + last]
                }) && digits[cycle] == digits[last]
                    && inc(cycle) == inc(last)
                    && witness.cycle_words(cycle).unwrap() == witness.cycle_words(last).unwrap()
            })
            .count();
    }
    let mut nonzero_ram_indices = 0;
    let mut nonzero_inc = 0;
    let mut zero_inc_bytes = 0;
    let mut zero_word_bytes = 0;
    for (cycle, &digit) in digits.iter().enumerate() {
        let words = witness.cycle_words(cycle).unwrap();
        let inc = inc(cycle);
        nonzero_ram_indices += usize::from(packed.read(fields.ram_index(), digit) != 0);
        nonzero_inc += usize::from(inc != 0);
        zero_inc_bytes += inc.to_le_bytes().iter().filter(|&&b| b == 0).count();
        for word in [
            words.rs1_value,
            words.rs2_value,
            words.rd_pre_value,
            words.ram_read_value,
            words.next_pc,
        ] {
            zero_word_bytes += word.to_le_bytes().iter().filter(|&&b| b == 0).count();
        }
    }
    TraceStatistics {
        cycles,
        log_k_ram: witness.layout().log_K_ram(),
        log_k_bytecode: witness.layout().log_K_bytecode(),
        ram_widths: fields
            .ram_fields()
            .iter()
            .map(|field| field.bits())
            .collect(),
        bytecode_widths: fields
            .bytecode_fields()
            .iter()
            .map(|field| field.bits())
            .collect(),
        identical_terminal_suffix,
        nonzero_ram_indices,
        nonzero_inc,
        zero_inc_bytes,
        inc_bytes: cycles * 8,
        zero_word_bytes,
        word_bytes: cycles * 40,
        ram_pairs: std::array::from_fn(|round| {
            PairStatistics::new(packed, digits, fields.ram_fields(), round)
        }),
        bytecode_pairs: std::array::from_fn(|round| {
            PairStatistics::new(packed, digits, fields.bytecode_fields(), round)
        }),
    }
}

impl PairStatistics {
    fn new<D: DigitWord>(
        packed: PackedFields<'_, D>,
        digits: &[D],
        fields: &[DigitField],
        round: usize,
    ) -> Self {
        let width = 1 << round;
        let mut trace_statistics = Self {
            round,
            pairs: 0,
            identical_columns: vec![0; fields.len()],
            any_identical_column: 0,
        };
        for pair in digits.chunks_exact(width * 2) {
            let (left, right) = pair.split_at(width);
            trace_statistics.pairs += 1;
            let mut any = false;
            for (field, identical) in fields.iter().zip(&mut trace_statistics.identical_columns) {
                if left
                    .iter()
                    .zip(right)
                    .all(|(&left, &right)| packed.read(*field, left) == packed.read(*field, right))
                {
                    *identical += 1;
                    any = true;
                }
            }
            trace_statistics.any_identical_column += usize::from(any);
        }
        trace_statistics
    }
}
