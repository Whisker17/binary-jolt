use super::{FactTable, ReplayContext, ReplayRow, ReplayState};
use crate::error::BinaryJoltProverError;
use crate::key::StaticBytecode;
use crate::plane::{BinaryJoltWitness, CommittedBits, Witness, WitnessId, WitnessTrace};
use binary_jolt_arith::{BitsRow, Configuration, CycleFacts, Layout, TraceExponent};
use binary_jolt_kernels::memory::ports::RamPortEvents;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::{HostTraceColumns, TraceBuildError};
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_tracer::segment::copy_zeroed_bits;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use jolt_kernels::KernelError;
use jolt_prover::ProverError;
use std::error::Error as StdError;
use std::fmt::{Display, Formatter, Result as FmtResult};
use std::mem::size_of;
use std::sync::Arc;

/// A semantic replay failure can be deferred by the tracing adapter. A failed
/// destination must stop immediately, even if an unconsumed suffix is malformed.
#[derive(Debug)]
pub enum IncrementalReplayError<E> {
    Replay(BinaryJoltProverError),
    Destination(E),
    Closed,
}

impl<E> From<BinaryJoltProverError> for IncrementalReplayError<E> {
    fn from(error: BinaryJoltProverError) -> Self {
        Self::Replay(error)
    }
}

impl<E: Display> Display for IncrementalReplayError<E> {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Replay(error) => error.fmt(f),
            Self::Destination(error) => error.fmt(f),
            Self::Closed => f.write_str("incremental replay is closed"),
        }
    }
}

impl<E: StdError + 'static> StdError for IncrementalReplayError<E> {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        match self {
            Self::Replay(error) => Some(error),
            Self::Destination(error) => Some(error),
            Self::Closed => None,
        }
    }
}

/// Single-pass canonical witness construction with one pending successor row.
pub struct IncrementalReplay {
    layout: Layout,
    trace_layout: Arc<TraceLayout>,
    bytecode: StaticBytecode,
    fact_table: FactTable<u64>,
    has_pad_index: bool,
    initial_ram: Vec<(u64, u64)>,
    ram_ports: RamPortEvents,
    final_ram: Vec<u64>,
    state: ReplayState<'static>,
    columns: HostTraceColumns<u64>,
    bits: Arc<[BitsRow]>,
    cycles: usize,
    pending: Option<(usize, ReplayRow<u64, [BitsRow; 1]>)>,
    next: usize,
    closed: bool,
}

impl IncrementalReplay {
    /// Capability checks for the frozen one-sheet, narrow RV64I ingress. Call
    /// before admission so unsupported shapes cannot engage the device.
    pub fn check_capability(layout: &Layout) -> Result<(), BinaryJoltProverError> {
        if layout.log_sheets() != 0 {
            return Err(BinaryJoltProverError::UnsupportedTraceWidth {
                log_sheets: layout.log_sheets(),
            });
        }
        if layout.configuration() != Configuration::RV64I {
            return Err(BinaryJoltProverError::Prover(ProverError::Kernel(
                KernelError::Unsupported {
                    reason: "incremental ingress requires RV64I",
                },
            )));
        }
        let _ = TraceLayout::new(layout)
            .fields()
            .packed::<u64>()
            .map_err(BinaryJoltKernelError::from)?;
        Ok(())
    }

    pub fn new(
        layout: Layout,
        bytecode: StaticBytecode,
        initial_ram: Vec<(u64, u64)>,
        log_T: usize,
    ) -> Result<Self, BinaryJoltProverError> {
        let log_T = TraceExponent::try_from(log_T as u64).map_err(BinaryJoltVerifierError::from)?;
        Self::new_with_ram_ports(layout, bytecode, initial_ram, log_T, RamPortEvents::EMPTY)
    }

    pub(super) fn new_with_ram_ports(
        layout: Layout,
        bytecode: StaticBytecode,
        initial_ram: Vec<(u64, u64)>,
        log_T: TraceExponent,
        ram_ports: RamPortEvents,
    ) -> Result<Self, BinaryJoltProverError> {
        let cycles = log_T.cycles();
        Self::check_capability(&layout)?;
        if bytecode.bytecode().configuration() != layout.configuration() {
            return Err(BinaryJoltProverError::OutputLayoutMismatch);
        }
        if cycles < 2 {
            return Err(BinaryJoltProverError::TraceDimension {
                log_T: usize::from(log_T.get()),
            });
        }
        let trace_layout = Arc::new(TraceLayout::new(&layout));
        let fields = trace_layout
            .fields()
            .packed::<u64>()
            .map_err(BinaryJoltKernelError::from)?;
        let fact_table = FactTable::new(&layout, bytecode.bytecode(), fields)?;
        let has_pad_index = bytecode.bytecode().pad_index().is_some();
        let final_ram = BinaryJoltWitness::initial_state(&layout, &initial_ram)?;
        ram_ports.validate_shape(cycles, final_ram.len())?;
        let state = ReplayState::new(0, 0);
        let columns = HostTraceColumns::allocate(cycles).map_err(BinaryJoltKernelError::from)?;
        if cycles
            .checked_mul(size_of::<BitsRow>())
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(BinaryJoltProverError::from(BinaryJoltKernelError::from(
                TraceBuildError::AllocationSize {
                    cycles,
                    element_size: size_of::<BitsRow>(),
                },
            )));
        }
        let bits = copy_zeroed_bits(&[], cycles);
        Ok(Self {
            trace_layout,
            layout,
            bytecode,
            fact_table,
            has_pad_index,
            initial_ram,
            ram_ports,
            final_ram,
            state,
            columns,
            bits,
            cycles,
            pending: None,
            next: 0,
            closed: false,
        })
    }

    fn emit_row<E>(
        columns: &mut HostTraceColumns<u64>,
        bits: &mut Arc<[BitsRow]>,
        offset: usize,
        row: ReplayRow<u64, [BitsRow; 1]>,
        emit: &mut (impl FnMut(usize, [u64; 6], u64, BitsRow) -> Result<(), E> + ?Sized),
    ) -> Result<(), IncrementalReplayError<E>> {
        emit(offset, row.words, row.digits, row.bits[0])
            .map_err(IncrementalReplayError::Destination)?;
        for (column, value) in columns.words.iter_mut().zip(row.words) {
            column[offset] = value;
        }
        columns.digits[offset] = row.digits;
        let bits = Arc::get_mut(bits).ok_or(BinaryJoltProverError::SharedBuffer)?;
        bits[offset] = row.bits[0];
        Ok(())
    }

    /// A successful push accepts exactly one fact. The prior row is delivered
    /// before checking this row's operand semantics, matching materialized replay.
    pub fn push<E>(
        &mut self,
        fact: CycleFacts,
        emit: &mut (impl FnMut(usize, [u64; 6], u64, BitsRow) -> Result<(), E> + ?Sized),
    ) -> Result<(), IncrementalReplayError<E>> {
        if self.closed {
            return Err(IncrementalReplayError::Closed);
        }
        // Mark closed before calling a destination: an unwind cannot leave a
        // partially emitted builder reusable if its caller catches the panic.
        self.closed = true;
        let result = self.push_open(fact, emit);
        if result.is_ok() {
            self.closed = false;
        } else {
            self.pending = None;
        }
        result
    }

    fn push_open<E>(
        &mut self,
        fact: CycleFacts,
        emit: &mut (impl FnMut(usize, [u64; 6], u64, BitsRow) -> Result<(), E> + ?Sized),
    ) -> Result<(), IncrementalReplayError<E>> {
        if self.next >= self.cycles {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle: self.next,
                rows: self.cycles,
            }
            .into());
        }
        let index = fact.bytecode_index as usize;
        let entry = self
            .fact_table
            .entries()
            .get(index)
            .and_then(Option::as_ref)
            .ok_or(BinaryJoltProverError::InvalidBytecode {
                cycle: self.next,
                index: u64::from(fact.bytecode_index),
            })?;
        if let Some((offset, mut row)) = self.pending.take() {
            row.words[TraceLayout::next_pc()] = entry.pc;
            Self::emit_row(&mut self.columns, &mut self.bits, offset, row, emit)?;
        }
        let mut registers = self.state.registers;
        let row = ReplayContext::build_fact_row::<1, _>(
            &self.fact_table,
            self.bytecode.bytecode().rows(),
            self.has_pad_index,
            (index, entry),
            &fact,
            (self.next, self.ram_ports.at(self.next), None),
            &mut registers,
            &mut self.state,
            &mut self.final_ram.as_mut_slice(),
        )?;
        self.state.registers = registers;
        self.pending = Some((self.next, row));
        self.next += 1;
        Ok(())
    }

    /// Checks exact coverage and the final fetched PC before publishing the last
    /// immutable row and the retained witness. The adapter separately seals the
    /// canonical padded geometry and fixed-point suffix before this call.
    pub fn finish<E>(
        mut self,
        final_pc: u64,
        emit: &mut (impl FnMut(usize, [u64; 6], u64, BitsRow) -> Result<(), E> + ?Sized),
    ) -> Result<BinaryJoltWitness, IncrementalReplayError<E>> {
        self.seal(final_pc, emit)?;
        let (columns, bits) = (self.columns, self.bits);
        let mut trace = Witness::new(self.trace_layout, columns, &self.bytecode)?;
        trace.precompile_cycles = Some(Arc::new(self.state.precompile_cycles));
        let initial_registers = vec![0; self.layout.configuration().register_count()];
        let final_registers = self.state.registers.as_mut_slice().to_vec();
        Ok(BinaryJoltWitness {
            port_calls: Arc::default(),
            precompile_records: Some(Arc::default()),
            initial_registers,
            final_registers,
            layout: self.layout,
            bytecode: self.bytecode,
            bits: CommittedBits::Canonical(bits),
            trace: WitnessTrace::Narrow(trace),
            variant_cycles: self.state.counts,
            initial_ram: Arc::new(self.initial_ram),
            ram_ports: self.ram_ports,
            final_ram: Arc::new(self.final_ram),
            final_pc,
            id: WitnessId::default(),
        })
    }

    fn seal<E>(
        &mut self,
        final_pc: u64,
        emit: &mut (impl FnMut(usize, [u64; 6], u64, BitsRow) -> Result<(), E> + ?Sized),
    ) -> Result<(), IncrementalReplayError<E>> {
        if self.closed {
            return Err(IncrementalReplayError::Closed);
        }
        self.closed = true;
        if self.next != self.cycles {
            return Err(BinaryJoltProverError::RowCount {
                expected: self.cycles,
                bits: self.next,
                words: self.next,
            }
            .into());
        }
        let _ = self
            .bytecode
            .bytecode()
            .final_pc_index(final_pc)
            .map_err(BinaryJoltProverError::from)?;
        if let Some((offset, mut row)) = self.pending.take() {
            row.words[TraceLayout::next_pc()] = final_pc;
            Self::emit_row(&mut self.columns, &mut self.bits, offset, row, emit)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "literal fixtures fail their tests")]
mod tests {
    use super::*;
    use binary_jolt_arith::{Bytecode, Variant};
    use binary_jolt_isa::{decode_instruction, Profile};
    use std::convert::Infallible;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn fixture() -> (IncrementalReplay, [CycleFacts; 4]) {
        let layout = Layout::new(2, 5, 0).unwrap();
        let instructions: Vec<_> = (0..4)
            .map(|index| {
                decode_instruction(0x0000_006f, 4 * index, false, &Profile::RV64I).unwrap()
            })
            .collect();
        let bytecode =
            StaticBytecode::new(Bytecode::preprocess(&instructions, &layout).unwrap()).unwrap();
        (
            IncrementalReplay::new(layout, bytecode, vec![(0, 9), (7, 11)], 2).unwrap(),
            std::array::from_fn(|index| CycleFacts {
                bytecode_index: index as u32,
                ..CycleFacts::default()
            }),
        )
    }

    #[test]
    fn incremental_replay_emits_literal_successors_digits_bits_and_final_state() {
        let (mut replay, facts) = fixture();
        let mut emitted = Vec::new();
        let mut emit = |offset, words, digits, bits| {
            emitted.push((offset, words, digits, bits));
            Ok::<_, Infallible>(())
        };
        for fact in facts {
            replay.push(fact, &mut emit).unwrap();
        }
        let witness = replay.finish(12, &mut emit).unwrap();
        assert_eq!(
            emitted,
            [
                (0, [0, 0, 0, 9, 4, 0], 38 << 16, [0, 0, 0, 0]),
                (1, [0, 0, 0, 9, 8, 0], (38 << 16) | 1, [0, 1 << 48, 0, 0]),
                (2, [0, 0, 0, 9, 12, 0], (38 << 16) | 2, [0, 1 << 49, 0, 0]),
                (3, [0, 0, 0, 9, 12, 0], (38 << 16) | 3, [0, 1 << 50, 0, 0]),
            ]
        );
        assert_eq!(witness.final_pc(), 12);
        assert_eq!(witness.initial_ram(), [(0, 9), (7, 11)]);
        assert_eq!(witness.final_ram()[0], 9);
        assert_eq!(witness.final_ram()[7], 11);
        assert_eq!(witness.final_ram().iter().sum::<u64>(), 20);
        assert_eq!(witness.variant_cycles()[Variant::JAL_X0.index()], 4);
        assert_eq!(witness.variant_cycles().iter().sum::<u64>(), 4);
        assert_eq!(
            witness.bits().as_ref(),
            emitted.iter().map(|row| row.3).collect::<Vec<_>>()
        );
    }

    #[test]
    fn incremental_replay_faults_and_callback_unwinds_close_the_builder() {
        for panic in [false, true] {
            let (mut replay, facts) = fixture();
            replay
                .push(facts[0], &mut |_, _, _, _| Ok::<_, &'static str>(()))
                .unwrap();
            let result = catch_unwind(AssertUnwindSafe(|| {
                replay.push(facts[1], &mut |_, _, _, _| {
                    assert!(!panic, "emission unwind");
                    Err("destination fault")
                })
            }));
            if panic {
                assert!(result.is_err());
            } else {
                assert!(matches!(
                    result.unwrap(),
                    Err(IncrementalReplayError::Destination("destination fault"))
                ));
            }
            assert!(matches!(
                replay.push(facts[2], &mut |_, _, _, _| Ok::<_, Infallible>(())),
                Err(IncrementalReplayError::Closed)
            ));
            assert!(matches!(
                replay.finish(12, &mut |_, _, _, _| Ok::<_, Infallible>(())),
                Err(IncrementalReplayError::Closed)
            ));
        }
        let (mut replay, _) = fixture();
        assert!(matches!(
            replay.push(
                CycleFacts {
                    bytecode_index: u32::MAX,
                    ..CycleFacts::default()
                },
                &mut |_, _, _, _| Ok::<_, Infallible>(())
            ),
            Err(IncrementalReplayError::Replay(
                BinaryJoltProverError::InvalidBytecode { cycle: 0, .. }
            ))
        ));
        assert!(matches!(
            replay.finish(12, &mut |_, _, _, _| Ok::<_, Infallible>(())),
            Err(IncrementalReplayError::Closed)
        ));
    }

    #[test]
    fn incremental_replay_refuses_early_finish_and_unsupported_geometry() {
        let (replay, _) = fixture();
        assert!(matches!(
            replay.finish(12, &mut |_, _, _, _| Ok::<_, Infallible>(())),
            Err(IncrementalReplayError::Replay(
                BinaryJoltProverError::RowCount {
                    expected: 4,
                    bits: 0,
                    words: 0
                }
            ))
        ));
        // One sheet holds `20 + 32 + 9 + 6 = 67` packed bits, past the 64-bit word.
        let wide = Layout::new(20, 32, 0).unwrap();
        assert_eq!(wide.log_sheets(), 0);
        assert!(matches!(
            IncrementalReplay::check_capability(&wide),
            Err(BinaryJoltProverError::Kernel(BinaryJoltKernelError::Trace(
                TraceBuildError::PackedWidth {
                    required: 67,
                    available: 64
                }
            )))
        ));
    }
}

#[cfg(test)]
#[expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "literal architecture fixture must build"
)]
mod state_tests {
    use super::*;
    use binary_jolt_arith::{BitsBuilder, Bytecode, Variant};
    use binary_jolt_isa::{decode_instruction, Profile};
    use std::convert::Infallible;

    #[test]
    fn incremental_replay_rejects_expansion_bytecode_with_a_native_layout() {
        use binary_jolt_arith::Addon;

        let layout = Layout::new(12, 10, 0).unwrap();
        let expansion_layout =
            Layout::new_with_configuration(12, 10, 0, Configuration::RV64I.with(Addon::Xgf128))
                .unwrap();
        let instruction = decode_instruction(0x0000_006f, 0, false, &Profile::RV64I).unwrap();
        let bytecode = Bytecode::preprocess(&[instruction], &expansion_layout)
            .unwrap()
            .with_continuations()
            .unwrap();
        assert!(bytecode.pad_index().is_some());
        assert!(matches!(
            IncrementalReplay::new(
                layout,
                StaticBytecode::new(bytecode).unwrap(),
                Vec::new(),
                1
            ),
            Err(BinaryJoltProverError::OutputLayoutMismatch)
        ));
    }

    #[test]
    fn incremental_replay_updates_register_and_ram_xor_state_from_literal_facts() {
        let layout = Layout::new(2, 5, 0).unwrap();
        let instructions: Vec<_> = [0x0070_0093, 0xffe0_8093, 0x0010_3023, 0x0000_006f]
            .into_iter()
            .enumerate()
            .map(|(index, word)| {
                decode_instruction(word, 4 * index as u64, false, &Profile::RV64I).unwrap()
            })
            .collect();
        let bytecode = Bytecode::preprocess(&instructions, &layout).unwrap();
        let facts = [
            CycleFacts {
                bytecode_index: 0,
                rd_post_value: 7,
                next_pc: 4,
                ..CycleFacts::default()
            },
            CycleFacts {
                bytecode_index: 1,
                rs1_value: 7,
                rd_pre_value: 7,
                rd_post_value: 5,
                next_pc: 8,
                ..CycleFacts::default()
            },
            CycleFacts {
                bytecode_index: 2,
                rd_pre_value: 5,
                rd_post_value: 5,
                ram_pre_value: 9,
                ram_post_value: 5,
                next_pc: 12,
                ..CycleFacts::default()
            },
            CycleFacts {
                bytecode_index: 3,
                next_pc: 12,
                ..CycleFacts::default()
            },
        ];
        let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
        let mut replay = IncrementalReplay::new(
            layout.clone(),
            StaticBytecode::new(bytecode.clone()).unwrap(),
            vec![(0, 9)],
            2,
        )
        .unwrap();
        let mut emitted = Vec::new();
        let mut emit = |index, words, digits, bits| {
            emitted.push((index, words, digits, bits));
            Ok::<_, Infallible>(())
        };
        for fact in facts {
            replay.push(fact, &mut emit).unwrap();
        }
        let witness = replay.finish(12, &mut emit).unwrap();
        assert_eq!(
            emitted.iter().map(|row| row.1).collect::<Vec<_>>(),
            [
                [0, 0, 0, 9, 4, 7],
                [7, 0, 7, 9, 8, 2],
                [0, 0, 5, 9, 12, 12],
                [0, 0, 0, 5, 12, 0],
            ]
        );
        assert_eq!(
            emitted.iter().map(|row| row.2).collect::<Vec<_>>(),
            [0, 1, (25 << 16) | 2, (38 << 16) | 3]
        );
        for (row, fact) in emitted.iter().zip(facts) {
            assert_eq!(row.3, builder.bits_row(&fact).unwrap());
        }
        assert_eq!(witness.final_ram()[0], 5);
        assert_eq!(witness.variant_cycles()[Variant::ADD.index()], 2);
        assert_eq!(witness.variant_cycles()[Variant::SD.index()], 1);
        assert_eq!(witness.variant_cycles()[Variant::JAL_X0.index()], 1);
    }
    // keep: (c) all lanes see the pre-cycle state across replay boundaries
    #[test]
    fn replay_port_origins_are_atomic_across_chunks_and_streaming() {
        use binary_jolt_arith::{Addon, LoweringInstruction, Mode};
        use binary_jolt_kernels::memory::ports::{
            RamPortAccess, RamPortError, RamPortId, RamPortWord,
        };
        use rayon::ThreadPoolBuilder;
        use std::cell::RefCell;

        let layout =
            Layout::from_admitted_widths(3, 5, 0, Configuration::RV64I, &[3], &[2, 3]).unwrap();
        // The byte access lets the scalar row read the real low word at byte seven
        // under the feat layout. The port words carry the two effects of SH.
        let instructions: Vec<_> = [
            0x0000_006f,
            0x01f0_0093,
            0x4560_0193,
            0x0030_8023,
            0x0000_8103,
            0x0f70_0093,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, word)| {
            decode_instruction(word, 4 * index as u64, false, &Profile::RV64I).unwrap()
        })
        .collect();
        let bytecode =
            StaticBytecode::new(Bytecode::preprocess(&instructions, &layout).unwrap()).unwrap();
        const OLD_LOW: u64 = 0x8877_6655_4433_2211;
        const OLD_HIGH: u64 = 0x1122_3344_5566_77ee;
        const NEW_LOW: u64 = 0x5677_6655_4433_2211;
        const NEW_HIGH: u64 = 0x1122_3344_5566_7704;
        const LAST_LOW: u64 = 0x5600_0000_0000_0077;
        const LAST_HIGH: u64 = 0xf00d_0000_0000_0004;
        let initial = vec![
            (0, 9),
            (3, OLD_LOW),
            (4, OLD_HIGH),
            (30, LAST_LOW),
            (31, LAST_HIGH),
        ];
        let mut facts = vec![CycleFacts::default(); 1 << 13];
        facts[0].bytecode_index = 1;
        facts[0].rd_post_value = 31;
        facts[1].bytecode_index = 2;
        facts[1].rd_post_value = 0x456;
        facts[4095] = CycleFacts {
            bytecode_index: 3,
            rs2_value: 31,
            rd_pre_value: 0x456,
            rd_post_value: 0x456,
            ram_word_index: 3,
            ram_pre_value: OLD_LOW,
            ram_post_value: OLD_LOW,
            ..CycleFacts::default()
        };
        facts[4096] = CycleFacts {
            bytecode_index: 4,
            rs2_value: 31,
            rd_post_value: 0x456,
            ram_word_index: 3,
            ram_pre_value: NEW_LOW,
            ..CycleFacts::default()
        };
        facts[8190].bytecode_index = 5;
        facts[8190].rd_pre_value = 31;
        facts[8190].rd_post_value = 247;
        facts[8191] = CycleFacts {
            bytecode_index: 3,
            rs2_value: 247,
            rd_pre_value: 0x456,
            rd_post_value: 0x456,
            ram_word_index: 30,
            ram_pre_value: LAST_LOW,
            ram_post_value: LAST_LOW,
            ..CycleFacts::default()
        };

        let word = |cycle, port, lane, address, access| {
            (
                cycle,
                RamPortWord {
                    id: RamPortId {
                        family: 0,
                        record: cycle,
                        port,
                        lane,
                    },
                    address,
                    access,
                },
            )
        };
        let read = |old| RamPortAccess::Read { old: Some(old) };
        let write = |old, delta| RamPortAccess::Write { old, delta };
        let effects = [
            word(4094, 0, 0, 0, write(None, 4)),
            word(4095, 0, 0, 3, write(Some(OLD_LOW), 0xde00_0000_0000_0000)),
            word(4095, 0, 1, 4, write(Some(OLD_HIGH), 0xea)),
            word(4095, 1, 0, 3, read(OLD_LOW)),
            word(4096, 0, 0, 3, read(NEW_LOW)),
            word(4096, 0, 1, 4, read(NEW_HIGH)),
            word(8191, 0, 0, 30, write(Some(LAST_LOW), 0)),
            word(8191, 0, 1, 31, write(Some(LAST_HIGH), 0)),
        ];
        let ports = RamPortEvents::new(facts.len(), 32, effects).unwrap();
        let mut overflow = effects;
        overflow[6].1.address = 31;
        overflow[7].1.address = 32;
        assert!(matches!(
            RamPortEvents::new(facts.len(), 32, overflow),
            Err(RamPortError::Address {
                address: 32,
                words: 32
            })
        ));

        let check = |witness: BinaryJoltWitness| {
            let pre_words = [4094, 4095, 4096, 4097, 8191]
                .map(|cycle| witness.cycle_words(cycle).unwrap().ram_read_value);
            assert_eq!(pre_words, [9, OLD_LOW, NEW_LOW, 13, LAST_LOW]);
            assert_eq!(witness.layout().inc(&witness.bits()[4095]), 0);
            assert_eq!(witness.layout().inc(&witness.bits()[4096]), 0x456);
            assert_eq!(witness.final_registers()[2], 0x456);
            assert_eq!(witness.ram_ports.at(4095).len(), 3);
            let mut terminal = [0; 32];
            for (index, value) in [
                (0, 13),
                (3, NEW_LOW),
                (4, NEW_HIGH),
                (30, LAST_LOW),
                (31, LAST_HIGH),
            ] {
                terminal[index] = value;
            }
            assert_eq!(witness.final_ram(), terminal);
        };
        let advice_layout = Layout::from_admitted_widths(
            3,
            5,
            0,
            Configuration::RV64I.with(Addon::Zbc),
            &[3],
            &[2, 3],
        )
        .unwrap();
        let mut descriptors: Vec<_> = instructions
            .into_iter()
            .map(LoweringInstruction::Source)
            .collect();
        descriptors.push(LoweringInstruction::Family {
            pc: 24,
            mode: Mode::Cl(0),
            rs1: 0,
            rs2: 0,
            rd: 4,
        });
        let advice_bytecode =
            Bytecode::preprocess_descriptors(&descriptors, &advice_layout).unwrap();
        let advice = advice_bytecode.index_of_pc(24).unwrap();
        assert_eq!(
            advice_bytecode.rows()[advice].variant,
            Some(Variant::ADVICE)
        );
        let advice_bytecode = StaticBytecode::new(advice_bytecode).unwrap();
        let replay = |facts: &[CycleFacts], ports| {
            BinaryJoltWitness::from_facts_with_ram_ports(
                advice_layout.clone(),
                advice_bytecode.clone(),
                facts,
                initial.clone(),
                vec![0; 32],
                ports,
            )
        };
        let mut advice_facts = facts.clone();
        for cycle in [4093, 4094, 4097] {
            advice_facts[cycle].bytecode_index = u32::try_from(advice).unwrap();
        }
        let pools = [1, 2].map(|threads| {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        });
        for pool in &pools {
            check(
                pool.install(|| replay(&advice_facts, ports.clone()))
                    .unwrap(),
            );
        }

        let incremental = |ports| {
            IncrementalReplay::new_with_ram_ports(
                layout.clone(),
                bytecode.clone(),
                initial.clone(),
                TraceExponent::literal::<13>(),
                ports,
            )
        };
        let mut stream = incremental(ports).unwrap();
        let mut emitted = Vec::new();
        let mut emit = |cycle, words, _, _| {
            emitted.push((cycle, words));
            Ok::<_, Infallible>(())
        };
        for &fact in &facts {
            stream.push(fact, &mut emit).unwrap();
        }
        check(stream.finish(0, &mut emit).unwrap());
        assert_eq!(emitted.len(), facts.len());
        assert_eq!(emitted[8191].1[TraceLayout::ram_read_value()], LAST_LOW);
        assert_eq!(emitted[8191].1[TraceLayout::next_pc()], 0);

        for (cycles, words) in [(facts.len() * 2, 32), (facts.len(), 64)] {
            let invalid = RamPortEvents::new(cycles, words, effects).unwrap();
            for pool in &pools {
                assert!(matches!(
                    pool.install(|| replay(&advice_facts, invalid.clone())),
                    Err(BinaryJoltProverError::RamPort(RamPortError::Shape))
                ));
            }
            assert!(matches!(
                incremental(invalid),
                Err(BinaryJoltProverError::RamPort(RamPortError::Shape))
            ));
        }

        let faults = [
            (4095, Some((2, write(Some(0), 0xea))), None),
            (
                4096,
                Some((5, read(0))),
                Some((4, word(4096, 1, 0, 0, write(None, 7)))),
            ),
            (4095, None, None),
        ];
        for (cycle, bad_old, earlier_write) in faults {
            let mut bad_effects = effects.to_vec();
            if let Some((occurrence, access)) = bad_old {
                bad_effects[occurrence].1.access = access;
            }
            if let Some((offset, write)) = earlier_write {
                bad_effects.insert(offset, write);
            }
            let check_fault = |error| match error {
                BinaryJoltProverError::RamPortPreValue {
                    cycle: failed,
                    id,
                    expected,
                    found,
                } => {
                    assert_eq!(failed, cycle);
                    let (wrong_word, _) = bad_old.unwrap();
                    assert_eq!(id, effects[wrong_word].1.id);
                    assert_eq!(Some(expected), effects[wrong_word].1.access.old());
                    assert_eq!(found, 0);
                }
                BinaryJoltProverError::RamPortNativeStore {
                    cycle: failed,
                    increment: 1,
                } => assert_eq!((failed, bad_old), (cycle, None)),
                other => panic!("unexpected replay fault at cycle {cycle}: {other}"),
            };
            let invalid = RamPortEvents::new(facts.len(), 32, bad_effects).unwrap();
            let mut bad_facts = advice_facts.clone();
            if bad_old.is_none() {
                bad_facts[cycle].ram_post_value ^= 1;
            }
            bad_facts[cycle + 1].bytecode_index = u32::MAX;
            for pool in &pools {
                let Err(error) = pool.install(|| replay(&bad_facts, invalid.clone())) else {
                    panic!("materialized replay accepted a fault at cycle {cycle}");
                };
                check_fault(error);
            }

            let mut replay = incremental(invalid).unwrap();
            let emitted = RefCell::new(Vec::new());
            let mut emit = |cycle, words, digits, bits| {
                emitted.borrow_mut().push((cycle, words, digits, bits));
                Ok::<_, Infallible>(())
            };
            for &fact in &facts[..cycle] {
                replay.push(fact, &mut emit).unwrap();
            }
            let register_prefix = replay.state.registers.as_mut_slice().to_vec();
            let ram_prefix = replay.final_ram.clone();
            let mut expected_emitted = emitted.borrow().clone();
            let (previous, row) = replay.pending.as_ref().unwrap();
            let mut words = row.words;
            words[TraceLayout::next_pc()] = if cycle == 4095 { 12 } else { 16 };
            expected_emitted.push((*previous, words, row.digits, row.bits[0]));
            let Err(IncrementalReplayError::Replay(error)) =
                replay.push(bad_facts[cycle], &mut emit)
            else {
                panic!("incremental replay accepted a fault at cycle {cycle}");
            };
            check_fault(error);
            assert_eq!(
                replay.state.registers.as_mut_slice(),
                register_prefix.as_slice()
            );
            assert_eq!(replay.final_ram, ram_prefix);
            assert_eq!(replay.next, cycle);
            assert!(matches!(
                replay.push(facts[cycle], &mut emit),
                Err(IncrementalReplayError::Closed)
            ));
            assert_eq!(*emitted.borrow(), expected_emitted);
        }
    }
}
