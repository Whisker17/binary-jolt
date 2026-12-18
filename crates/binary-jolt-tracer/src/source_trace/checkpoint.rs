use common::constants::{RAM_START_ADDRESS, REGISTER_COUNT};
use tracer::emulator::io_gap::IoGapMemory;

use super::SourceCpu;

/// Mutable source state at an instruction boundary, paired with a RAM version.
pub(crate) struct SourceCheckpoint {
    registers: [i64; REGISTER_COUNT as usize],
    pc: u64,
    trace_len: usize,
    outputs: Vec<u8>,
    panic: bool,
    io_gap: IoGapMemory,
}

impl SourceCheckpoint {
    pub(crate) fn capture(cpu: &SourceCpu) -> Self {
        Self {
            registers: cpu.x,
            pc: cpu.read_pc(),
            trace_len: cpu.trace_len,
            outputs: cpu.ram.jolt_device.outputs.clone(),
            panic: cpu.ram.jolt_device.panic,
            io_gap: cpu.ram.io_gap.clone(),
        }
    }

    pub(crate) fn install(&self, cpu: &mut SourceCpu) {
        cpu.x = self.registers;
        cpu.update_pc(self.pc);
        cpu.trace_len = self.trace_len;
        cpu.ram.jolt_device.outputs.clone_from(&self.outputs);
        cpu.ram.jolt_device.panic = self.panic;
        cpu.ram.io_gap.clone_from(&self.io_gap);
    }

    pub(super) fn diff_vs_cpu(&self, cpu: &SourceCpu) -> Option<String> {
        if self.trace_len != cpu.trace_len {
            return Some(format!(
                "trace_len: {} vs {}",
                self.trace_len, cpu.trace_len
            ));
        }
        if self.pc != cpu.read_pc() {
            return Some(format!("pc: {:#x} vs {:#x}", self.pc, cpu.read_pc()));
        }
        if self.registers != cpu.x {
            for (index, (expected, actual)) in self.registers.iter().zip(cpu.x.iter()).enumerate() {
                if expected != actual {
                    return Some(format!("x[{index}]: {expected:#x} vs {actual:#x}"));
                }
            }
        }
        let device = &cpu.ram.jolt_device;
        if self.outputs != device.outputs {
            return Some(format!(
                "device outputs: {} bytes vs {} bytes (or contents differ)",
                self.outputs.len(),
                device.outputs.len()
            ));
        }
        if self.panic != device.panic {
            return Some(format!("device panic: {} vs {}", self.panic, device.panic));
        }
        if self.io_gap != cpu.ram.io_gap {
            return Some("I/O gap contents differ".to_string());
        }
        None
    }

    // Replay divergence violates the boundary invariant.
    #[expect(clippy::panic)]
    pub(super) fn check(
        &self,
        cpu: &SourceCpu,
        index: usize,
        mut expected_nonzero: impl Iterator<Item = (u64, u64)>,
        ram_words: usize,
    ) {
        if let Some(difference) = self.diff_vs_cpu(cpu) {
            panic!("source chunk {index}: replay diverged from the execution pass: {difference}");
        }
        let (actual, actual_touched) = cpu.ram.data.flat_parts();
        if actual.len() != ram_words {
            let address = RAM_START_ADDRESS + actual.len().min(ram_words) as u64 * 8;
            panic!("source chunk {index}: RAM capacity differs at {address:#x}");
        }
        let mut actual_nonzero = actual[..actual_touched]
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, value)| value != 0)
            .map(|(word, value)| (word as u64, value));
        loop {
            let expected = expected_nonzero.next();
            let observed = actual_nonzero.next();
            if let (None, None) = (expected, observed) {
                break;
            }
            if expected != observed {
                let word = expected
                    .map_or(u64::MAX, |(word, _)| word)
                    .min(observed.map_or(u64::MAX, |(word, _)| word));
                let expected = expected
                    .filter(|entry| entry.0 == word)
                    .map_or(0, |entry| entry.1);
                let observed = observed
                    .filter(|entry| entry.0 == word)
                    .map_or(0, |entry| entry.1);
                let address = RAM_START_ADDRESS + word * 8;
                panic!("source chunk {index}: replay diverged from the execution pass: RAM at {address:#x}: {expected:#x} vs {observed:#x}");
            }
        }
    }
}
