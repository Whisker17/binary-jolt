use binary_jolt_isa::{Stride, INSTRUCTION_BYTES};
#[cfg(test)]
use std::cell::Cell;
use std::ops::RangeInclusive;

use binary_jolt_arith::records::{BigintCallRecord, ExecutionRecords, KeccakRecord};
use binary_jolt_arith::Bytecode;
use binary_jolt_isa::{GfPairWords, PortCall, PortCycle, PortWords};

use super::bigint;
use super::segment::step::StepMemory;
use super::*;

#[derive(Default)]
pub(super) struct MemoryBlocks<'a> {
    pub(super) ports: &'a [(u64, MemoryCall)],
    pub(super) fixture: bool,
}

#[derive(Default)]
pub(crate) struct CallRecords {
    pub(crate) ports: Vec<PortCycle>,
    pub(crate) gf_pairs: Vec<GfPairWords>,
    pub(crate) execution: Option<ExecutionRecords>,
}

impl CallRecords {
    pub(crate) fn new(record_precompiles: bool) -> Self {
        Self {
            execution: record_precompiles.then(ExecutionRecords::default),
            ..Self::default()
        }
    }
}

pub(crate) enum PortCapture<'a> {
    Disabled,
    Facts,
    Records(&'a mut ExecutionRecords),
}

pub(crate) fn port_scratch(capacity: usize) -> [PortWords; 3] {
    std::array::from_fn(|_| PortWords {
        first_address: 0,
        pre_words: Vec::with_capacity(capacity),
        xor_deltas: None,
    })
}

#[cfg(test)]
thread_local! {
    pub(crate) static MALFORM_PORT: Cell<Option<fn(&mut PortCycle)>> = const { Cell::new(None) };
}

impl SourceProgram {
    #[cfg(feature = "transpile-experimental")]
    pub(crate) fn execute_port_call(
        &self,
        cpu: &mut SourceCpu,
        dimensions: &mut ExecutionDimensions,
        arithmetic: MemoryCall,
        kind: Kind,
        scratch: &mut [PortWords; 3],
        capture: PortCapture<'_>,
    ) -> Result<(Option<PortCycle>, RangeInclusive<u64>), SourceTraceError> {
        self.execute_port_call_mode::<true, _>(
            cpu, dimensions, arithmetic, kind, scratch, capture, &mut Live,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the shared port step has a selectable memory source"
    )]
    pub(super) fn execute_port_call_mode<const RECORD: bool, M: StepMemory>(
        &self,
        cpu: &mut SourceCpu,
        dimensions: &mut ExecutionDimensions,
        arithmetic: MemoryCall,
        kind: Kind,
        scratch: &mut [PortWords; 3],
        capture: PortCapture<'_>,
        memory: &mut M,
    ) -> Result<(Option<PortCycle>, RangeInclusive<u64>), M::Error> {
        let pc = cpu.read_pc();
        let cycle = dimensions.trace_length;
        let unsupported = SourceTraceError::UnsupportedInstruction { pc, kind };
        let _ = cycle.checked_add(1).ok_or(unsupported)?;
        let _ = cpu.trace_len.checked_add(1).ok_or(unsupported)?;
        let call = match arithmetic {
            MemoryCall::Keccak(flavour) => PortCall::Keccak(flavour),
            MemoryCall::Bigint(flavour) => PortCall::Bigint(flavour),
        };
        let ports = &mut scratch[..call.ports().count()];
        let mut bounds = dimensions.ram_bounds;
        for (port, snapshot) in call.ports().zip(&mut *ports) {
            let base = cpu.read_register(port.base_register) as u64;
            let first_address = base
                .checked_add(8 * port.ram_first_word as u64)
                .ok_or(SourceTraceError::OutOfBounds { pc, address: base })?;
            InstructionTable::check_port(cpu, pc, first_address, port.words, port.access.writes())?;
            snapshot.first_address = first_address;
            snapshot.pre_words.clear();
            snapshot.pre_words.reserve_exact(port.words);
            for lane in 0..port.words {
                let address = first_address + 8 * lane as u64;
                snapshot
                    .pre_words
                    .push(cpu.ram.peek_doubleword_raw(address));
            }
            bounds.observe(first_address);
            bounds.observe(first_address + 8 * (port.words - 1) as u64);
        }

        let (writer, descriptor) = call
            .ports()
            .enumerate()
            .find(|(_, descriptor)| descriptor.access.writes())
            .ok_or(unsupported)?;
        let base = ports[writer].first_address;
        let first = descriptor.record_first_word;
        let mut keccak_record = None;
        let mut bigint_record = None;
        if RECORD && matches!(capture, PortCapture::Records(_)) {
            match arithmetic {
                MemoryCall::Keccak(flavour) => {
                    keccak_record = Some(KeccakRecord::from_ports_with_output(
                        flavour, cycle, ports, None,
                    ));
                }
                MemoryCall::Bigint(flavour) => {
                    bigint_record = Some(BigintCallRecord {
                        flavour,
                        cycle,
                        outputs: bigint::port_output(flavour, pc, ports, unsupported)?,
                    });
                }
            }
        }
        let keccak_output;
        let bigint_output;
        let new_words = {
            let output = match arithmetic {
                MemoryCall::Keccak(flavour) => {
                    if let Some((_, output)) = &keccak_record {
                        output.as_slice()
                    } else {
                        keccak_output = KeccakRecord::port_output(flavour, ports);
                        keccak_output.as_slice()
                    }
                }
                MemoryCall::Bigint(flavour) => {
                    if let Some(record) = &bigint_record {
                        record.outputs.result().as_slice()
                    } else {
                        bigint_output = bigint::port_result(flavour, pc, ports, unsupported)?;
                        bigint_output.as_slice()
                    }
                }
            };
            &output[first..first + descriptor.words]
        };
        let mut old_words = [0; 32];
        let old_words = &mut old_words[..descriptor.words];
        old_words.copy_from_slice(&ports[writer].pre_words);
        let writes = || {
            old_words
                .iter()
                .zip(new_words)
                .enumerate()
                .map(|(lane, (&old, &new))| RamWrite {
                    address: base + 8 * lane as u64,
                    pre_value: old,
                    post_value: new,
                })
        };
        for write in writes() {
            self.check_store_word(&cpu.ram, pc, write.address, write)?;
        }
        memory.port(cycle as u64, call, ports, writer, new_words);
        let payload = if !RECORD || matches!(capture, PortCapture::Disabled) {
            None
        } else {
            let mut payload = PortCycle {
                cycle,
                call,
                ports: ports
                    .iter()
                    .map(|port| PortWords {
                        first_address: port.first_address,
                        pre_words: port.pre_words.clone(),
                        xor_deltas: None,
                    })
                    .collect(),
            };
            payload.ports[writer].xor_deltas = Some(
                writes()
                    .map(|write| write.pre_value ^ write.post_value)
                    .collect(),
            );
            #[cfg(test)]
            if let Some(mutate) = MALFORM_PORT.take() {
                mutate(&mut payload);
            }
            let expected = call.ports().zip(ports).map(|(recipe, snapshot)| {
                (
                    snapshot.first_address,
                    recipe.words,
                    recipe.access.writes().then_some(recipe.words),
                )
            });
            let actual = payload.ports.iter().map(|port| {
                (
                    port.first_address,
                    port.pre_words.len(),
                    port.xor_deltas.as_ref().map(Vec::len),
                )
            });
            if payload.call != call || payload.cycle != cycle || !expected.eq(actual) {
                return Err(unsupported.into());
            }
            Some(payload)
        };
        for write in writes() {
            cpu.ram.apply_observed_store(
                write.address,
                AccessWidth::Doubleword,
                write.post_value,
                write,
                None,
            );
        }
        if let PortCapture::Records(records) = capture {
            records
                .keccak
                .extend(keccak_record.map(|(record, _)| record));
            records.bigint.extend(bigint_record);
        }
        dimensions.ram_bounds = bounds;
        cpu.update_pc(pc.wrapping_add(INSTRUCTION_BYTES));
        Ok((payload, base..=base + 8 * (descriptor.words - 1) as u64))
    }
}

impl SourceTracerBackend {
    /// Uses the source profile, alignment rule, expansion-row assignments and
    /// port-call rows of lowered bytecode. Every entry point runs each
    /// registered port call as one checked port cycle, and `trace_into`
    /// delivers its records through `SourceChunkSink::push_with_ports`.
    pub fn for_bytecode(bytecode: &Bytecode, decode_mode: DecodeMode) -> Self {
        use binary_jolt_arith::Variant;

        let configuration = bytecode.configuration();
        let mut backend = Self::default()
            .with_decode_mode(decode_mode)
            .with_profile(configuration.source_profile())
            .with_misaligned_accesses(configuration.zicclsm());
        let mut ports = configuration.port_calls().then(Vec::new);
        for row in bytecode.decoded_rows() {
            let (Some(ports), Some(call)) = (ports.as_mut(), row.call) else {
                continue;
            };
            let enabled = match call {
                MemoryCall::Keccak(_) => configuration.xkeccak(),
                MemoryCall::Bigint(_) => configuration.xbigint(),
            };
            if enabled && row.variant == Some(Variant::ADVICE) {
                ports.push((row.pc, call));
            }
        }
        backend.port_calls = ports;
        backend
    }
}

/// Binds each registered port call to its decoded source call at the same PC.
pub(super) fn port_plan(
    table: &InstructionTable,
    instructions: &[Instruction],
    ports: &[(u64, MemoryCall)],
) -> Result<BTreeSet<u64>, SourceExecutionError> {
    let mut origins = BTreeSet::new();
    for &(pc, call) in ports {
        let index = table
            .lookup(pc)
            .filter(|_| Stride::FULL.is_text_pc(pc))
            .ok_or(TraceError::Backend("port call origin is absent"))?;
        let key = instructions[index as usize]
            .source_instruction()
            .row()
            .inline;
        if key.and_then(MemoryCall::from_key) != Some(call) || !origins.insert(pc) {
            return Err(TraceError::Backend("port call origin differs from the call plan").into());
        }
    }
    Ok(origins)
}

impl InstructionTable {
    pub(super) fn check_port(
        cpu: &SourceCpu,
        pc: u64,
        base: u64,
        words: usize,
        output: bool,
    ) -> Result<(), SourceTraceError> {
        if !cpu.ram.admits_ram_port(base, words, output) {
            for word in 0..words {
                Self::check_port_word(cpu, pc, base, 8 * word as u64, output)?;
            }
        }
        Ok(())
    }

    fn check_port_word(
        cpu: &SourceCpu,
        pc: u64,
        base: u64,
        offset: u64,
        output: bool,
    ) -> Result<(), SourceTraceError> {
        let address = base
            .checked_add(offset)
            .ok_or(SourceTraceError::OutOfBounds { pc, address: base })?;
        if address & 7 != 0 {
            return Err(SourceTraceError::MisalignedAccess {
                pc,
                address,
                width: 8,
            });
        }
        // Writes need a readable pre-value as well as write permission.
        if !cpu.ram.is_observable(address, false)
            || !cpu.ram.is_observable(address + 7, false)
            || (output
                && (!cpu.ram.is_observable(address, true)
                    || !cpu.ram.is_observable(address + 7, true)))
        {
            return Err(SourceTraceError::OutOfBounds { pc, address });
        }
        Ok(())
    }
}
