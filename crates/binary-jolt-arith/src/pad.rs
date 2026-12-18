//! Continuation PAD row and successor-form check at trusted key derivation.
use std::{
    num::NonZeroUsize,
    thread::{available_parallelism, scope},
};

use super::{Bytecode, BytecodeError, BytecodeRow, Configuration, INSTRUCTION_BYTES};
use super::{MemoryCall, MemoryFamily};
use crate::{decode::Source, Variant};

impl Bytecode {
    /// Adds one unreachable self-loop after the source and family rows.
    pub fn with_continuations(mut self) -> Result<Self, BytecodeError> {
        if !self.configuration.ap() || self.grid.pad_index().is_some() {
            return Err(BytecodeError::ContinuationOption);
        }
        let extent = self.grid.extent();
        if extent as usize == self.rows.len() {
            self.log_K += 1;
            let capacity = Self::capacity(self.log_K, self.configuration)?;
            self.rows
                .try_reserve_exact(capacity - self.rows.len())
                .map_err(|_| BytecodeError::TableAllocationFailed { rows: capacity })?;
            self.rows.resize(capacity, BytecodeRow::default());
        }
        Self::check_aperture(
            self.grid.pc_base(),
            extent + 1,
            self.log_K,
            self.configuration,
        )?;
        let index = extent as usize;
        // check_aperture bounds every odd PC inside the table by 2^64.
        let pc = self
            .grid
            .odd_pc(index as u64)
            .ok_or(BytecodeError::ContinuationOption)?;
        let pad = BytecodeRow {
            variant: Some(Variant::NOOP),
            exit: true,
            pc,
            fall_through_pc: pc.wrapping_add(INSTRUCTION_BYTES),
            pc_plus_imm: pc,
            ..BytecodeRow::default()
        };
        *self
            .rows
            .get_mut(index)
            .ok_or(BytecodeError::ContinuationOption)? = pad;
        self.grid = self.grid.with_pad_index(Some(index as u64));
        Ok(self)
    }

    pub fn pad_index(&self) -> Option<usize> {
        self.grid.pad_index().map(|index| index as usize)
    }
    pub fn pad_pc(&self) -> Option<u64> {
        self.grid.pad_pc()
    }

    /// K-PAD: fail closed if a decode line acquires an unclassified successor.
    /// The runtime JALR form has bit zero cleared by its row constraints.
    pub fn check_pad_predecessors(&self) -> bool {
        let Some(index) = self.pad_index() else {
            return true;
        };
        let Some(pc) = self.pad_pc() else {
            return false;
        };
        let expected = BytecodeRow {
            variant: Some(Variant::NOOP),
            exit: true,
            pc,
            fall_through_pc: pc.wrapping_add(INSTRUCTION_BYTES),
            pc_plus_imm: pc,
            ..BytecodeRow::default()
        };
        if self.rows.get(index) != Some(&expected) {
            return false;
        }
        let configuration = self.configuration;
        let check_row = |i: usize, row: &BytecodeRow| -> bool {
            let Some(variant) = row.variant else {
                return true;
            };
            if i == index {
                return true;
            }
            let line = variant.line_for(configuration);
            if row.exit {
                return row.pc_plus_imm != pc;
            }
            let [term] = line.next_pc_expected else {
                return false;
            };
            if term.from() != 0 || term.to() != 0 || term.length() != 64 || term.fill() {
                return false;
            }
            let base_safe = match term.source() {
                Source::FallThroughPC => row.fall_through_pc != pc,
                Source::PCPlusImm => row.pc_plus_imm != pc,
                Source::PC => row.pc != pc,
                Source::NextPC => matches!(variant, Variant::JALR | Variant::JALR_X0),
                Source::Rs1Value
                | Source::Rs2Value
                | Source::RdWriteValue
                | Source::Imm
                | Source::Inc
                | Source::RamReadValue
                | Source::RamAddress
                | Source::Pos
                | Source::KeysDiffer
                | Source::ShouldBranch
                | Source::JalrLowBit
                | Source::One
                | Source::RdPreValue
                | Source::PrevAddress
                | Source::PrevFT2
                | Source::LowestAddress => false,
            };
            base_safe && (line.branch.is_none() || row.pc_plus_imm != pc)
        };
        const PAR_MIN_ROWS: usize = 65_536;
        let workers = if self.rows.len() >= PAR_MIN_ROWS {
            available_parallelism().map_or(1, NonZeroUsize::get).min(16)
        } else {
            1
        };
        if workers <= 1 {
            return self
                .rows
                .iter()
                .enumerate()
                .all(|(i, row)| check_row(i, row));
        }
        check_rows_parallel(&self.rows, workers, check_row)
    }

    /// Changes a retained row without re-deriving the key, for adversarial tests.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn replace_row_for_test(&mut self, index: usize, row: BytecodeRow) {
        if let Some(slot) = self.rows.get_mut(index) {
            *slot = row;
        }
    }
}

fn check_rows_parallel<F>(rows: &[BytecodeRow], workers: usize, check_row: F) -> bool
where
    F: Fn(usize, &BytecodeRow) -> bool + Sync,
{
    if rows.is_empty() {
        return true;
    }
    let chunk_len = rows.len().div_ceil(workers.max(1));
    let check_row = &check_row;
    scope(|s| {
        let handles: Vec<_> = rows
            .chunks(chunk_len)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let base = chunk_idx * chunk_len;
                s.spawn(move || {
                    chunk
                        .iter()
                        .enumerate()
                        .all(|(offset, row)| check_row(base + offset, row))
                })
            })
            .collect();
        let mut all_ok = true;
        for handle in handles {
            let chunk_ok = handle.join().unwrap_or(false);
            all_ok = all_ok && chunk_ok;
        }
        all_ok
    })
}

impl Configuration {
    /// Minimum RAM exponent covering all supplied exclusive word extents.
    pub fn ram_exponent(self, extents: impl IntoIterator<Item = u64>) -> Option<u8> {
        let words = extents
            .into_iter()
            .fold(1_u64 << self.min_log_ram(), u64::max);
        let words = [MemoryFamily::Keccak, MemoryFamily::Bigint]
            .into_iter()
            .filter(|family| self.port_calls() && family.enabled(self))
            .flat_map(|family| {
                (0..=u8::MAX).map_while(move |flavour| MemoryCall::from_index(family, flavour))
            })
            .flat_map(|call| call.port_call().ports())
            .try_fold(words, |extent, port| {
                Some(extent.max(port.ram_first_word.checked_add(port.words)? as u64))
            })?;
        Some(words.checked_next_power_of_two()?.ilog2() as u8)
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect fixed decoded rows and successor tables"
)]
mod tests {
    use super::*;
    use crate::bytecode::ApertureError;
    use crate::integer::MOpcode;
    use crate::layout::set_bit;
    use crate::{
        Addon, BaseWords, BitsRow, Codec, Configuration, LaneWitness, Layout, Mode, Words,
    };
    use binary_jolt_isa::decode_instruction as decode_binary_instruction;
    use binary_jolt_isa::{BinaryJoltExtension, Profile};
    use jolt_program::image::decode::decode_instruction;
    use jolt_riscv::RV64IMAC_JOLT;

    // keep: (e) continuation padding rejects a wrapped PC range
    #[test]
    fn pad_rejects_growth_past_the_pc_range() {
        let profile = Profile::RV64I.with(BinaryJoltExtension::Xgf128);
        let pc_base = u64::MAX - 15;
        // FMUL128 x6:x7, x2:x3, x4:x5, followed by two ECALLs.
        let decoded = [0xc041_030b, 0x0000_0073, 0x0000_0073]
            .into_iter()
            .enumerate()
            .map(|(i, word)| {
                decode_binary_instruction(word, pc_base + 4 * i as u64, false, &profile).unwrap()
            })
            .collect::<Vec<_>>();
        for configuration in admitted_pad_configurations().filter(|c| c.xgf128()) {
            let layout = Layout::new_with_configuration(2, 6, 0, configuration).unwrap();
            let code = Bytecode::preprocess(&decoded, &layout).unwrap();
            assert_eq!(
                (code.extent(), code.pad_index(), code.rows().len()),
                (3, None, 4)
            );
            let padded = code.with_continuations().unwrap();
            assert_eq!(padded.pad_index(), Some(3));
            assert_eq!(padded.pad_pc(), Some(pc_base + 13));
            assert!(padded.check_pad_predecessors());
        }
        for configuration in
            admitted_pad_configurations().filter(|configuration| configuration.ap())
        {
            let layout = Layout::new_with_configuration(2, 8, 0, configuration).unwrap();
            let decoded = [0, 4, 8, 12].map(|offset| {
                decode_binary_instruction(
                    0x0000_0013,
                    pc_base + offset,
                    false,
                    &configuration.source_profile(),
                )
                .unwrap()
            });
            let code = Bytecode::preprocess(&decoded, &layout).unwrap();
            assert_eq!(code.log_K(), 2);
            assert_eq!(
                code.with_continuations().unwrap_err(),
                BytecodeError::PcRange(ApertureError::BaseOverflow { pc_base, rows: 8 }),
                "{configuration}"
            );
        }
    }

    // keep: (c) the row catalogue and K-PAD exclude every non-PAD predecessor
    #[test]
    fn successor_form_inventory_covers_every_expansion_decode_line() {
        for configuration in admitted_pad_configurations() {
            for variant in configuration.variants() {
                let expected = match variant {
                    Variant::JAL | Variant::JAL_X0 => Source::PCPlusImm,
                    Variant::JALR | Variant::JALR_X0 => Source::NextPC,
                    Variant::ECALL | Variant::EBREAK | Variant::SUCCESS => Source::PC,
                    Variant::ADD
                    | Variant::SUB
                    | Variant::ADDW
                    | Variant::SUBW
                    | Variant::AND
                    | Variant::OR
                    | Variant::XOR
                    | Variant::SLT
                    | Variant::SLTU
                    | Variant::SLL
                    | Variant::SRL
                    | Variant::SRA
                    | Variant::SLLW
                    | Variant::SRLW
                    | Variant::SRAW
                    | Variant::LB
                    | Variant::LH
                    | Variant::LW
                    | Variant::LD
                    | Variant::LBU
                    | Variant::LHU
                    | Variant::LWU
                    | Variant::SB
                    | Variant::SH
                    | Variant::SW
                    | Variant::SD
                    | Variant::BEQ
                    | Variant::BNE
                    | Variant::BLT
                    | Variant::BGE
                    | Variant::BLTU
                    | Variant::BGEU
                    | Variant::AUIPC
                    | Variant::NOOP
                    | Variant::LOAD1_X0
                    | Variant::LOAD2_X0
                    | Variant::LOAD4_X0
                    | Variant::LOAD8_X0
                    | Variant::CAPADDR
                    | Variant::CAPRET
                    | Variant::ADVICE => Source::FallThroughPC,
                };
                let line = variant.line_for(configuration);
                assert_eq!(
                    line.next_pc_expected.len(),
                    1,
                    "{configuration} {variant:?}"
                );
                let term = line.next_pc_expected[0];
                assert_eq!(
                    (
                        term.source(),
                        term.from(),
                        term.to(),
                        term.length(),
                        term.fill()
                    ),
                    (expected, 0, 0, 64, false)
                );
                assert_eq!(
                    line.branch.is_some(),
                    matches!(
                        variant,
                        Variant::BEQ
                            | Variant::BNE
                            | Variant::BLT
                            | Variant::BGE
                            | Variant::BLTU
                            | Variant::BGEU
                    )
                );
            }
            check_pad_successor_cases(configuration);
        }
    }

    fn admitted_pad_configurations() -> impl Iterator<Item = Configuration> {
        // The four C0 add-ons and both scoped add-ons exhaust the mask space.
        (0..=u16::MAX).map_while(Configuration::from_mask)
    }

    // keep: (e) padding checks only executable successors
    #[test]
    fn pad_checks_only_actual_successors() {
        let configuration = Configuration::RV64I.with(Addon::Xgf128);
        let layout = Layout::new_with_configuration(11, 8, 0, configuration).unwrap();
        // ADDI's PC + imm equals PAD_PC but is no successor.
        let decoded = [0x0090_0093, 0x0011_31a3]
            .into_iter()
            .enumerate()
            .map(|(i, word)| {
                decode_instruction(word, 0x100 + 4 * i as u64, false, RV64IMAC_JOLT).unwrap()
            })
            .collect::<Vec<_>>();
        let original = Bytecode::preprocess(&decoded, &layout).unwrap();
        let code = original.clone().with_continuations().unwrap();
        assert_eq!(code.pad_index(), Some(2));
        assert_eq!(code.rows()[0].pc_plus_imm, code.rows()[0].pc);
        assert!(code.check_pad_predecessors());
        let mut unread = code.clone();
        unread.rows[0].pc_plus_imm = code.pad_pc().unwrap();
        assert!(unread.check_pad_predecessors());
        let mut bad = code.clone();
        bad.rows[2].exit = false;
        assert!(!bad.check_pad_predecessors());
        assert!(code.with_continuations().is_err());
    }
    // keep: (e) successor validation rejects each incoming edge to padding
    #[test]
    fn pad_rejects_each_successor_form() {
        let configuration = Configuration::RV64I.with(Addon::Xgf128);
        let layout = Layout::new_with_configuration(11, 8, 0, configuration).unwrap();
        let decoded = [decode_instruction(0x0000_0013, 0x100, false, RV64IMAC_JOLT).unwrap()];
        let code = Bytecode::preprocess(&decoded, &layout)
            .unwrap()
            .with_continuations()
            .unwrap();
        assert!(code.check_pad_predecessors());
        let pc = code.pad_pc().unwrap();
        let row = code.rows[0];
        let target = BytecodeRow {
            pc_plus_imm: pc,
            ..row
        };
        let variant = |variant, row| BytecodeRow {
            variant: Some(variant),
            ..row
        };
        let cases = [
            (
                "exit",
                BytecodeRow {
                    exit: true,
                    ..target
                },
            ),
            ("direct jump", variant(Variant::JAL, target)),
            ("taken branch", variant(Variant::BEQ, target)),
            (
                "fall-through",
                BytecodeRow {
                    fall_through_pc: pc,
                    ..row
                },
            ),
            ("self", variant(Variant::ECALL, BytecodeRow { pc, ..row })),
        ];
        for (name, row) in cases {
            let mut bad = code.clone();
            bad.rows[0] = row;
            assert!(!bad.check_pad_predecessors(), "{name}");
        }
    }

    /// K-PAD accepts the runtime `JALR` form; the row's low-bit control is what
    /// keeps a computed successor off PAD's odd PC.
    // keep: (e) JALR constraints reject the padding PC
    #[test]
    fn runtime_jalr_cannot_land_on_pad() {
        for configuration in admitted_pad_configurations().filter(|c| c.ap()) {
            let layout = Layout::new_with_configuration(2, 8, 0, configuration).unwrap();
            let decoded = [(0x0000_00e7, 0x100), (0x0000_0067, 0x104)]
                .map(|(word, pc)| decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap());
            let mut code = Bytecode::preprocess(&decoded, &layout)
                .unwrap()
                .with_continuations()
                .unwrap();
            let pc = code.pad_pc().unwrap();
            for (index, variant) in [Variant::JALR, Variant::JALR_X0].into_iter().enumerate() {
                assert_eq!(code.rows[index].variant, Some(variant));
                code.rows[index].imm = pc;
                assert!(code.check_pad_predecessors());
                check_jalr(&layout, &code.rows[index], index as u64, pc);
            }
        }
    }

    fn check_jalr(layout: &Layout, row: &BytecodeRow, index: u64, pc: u64) {
        for (next_pc, low, accepted) in
            [(pc - 1, true, true), (pc, false, false), (pc, true, false)]
        {
            let mut bits: BitsRow = [0; 4];
            layout.write_bytecode_index(&mut bits, index).unwrap();
            layout.write_ram_index(&mut bits, 0).unwrap();
            layout.write_pos(&mut bits, 0).unwrap();
            set_bit(&mut bits, layout.jalr_low_bit(), low);
            let base = BaseWords {
                next_pc,
                rd_write_value: if row.rd == 0 { 0 } else { row.fall_through_pc },
                ..BaseWords::default()
            };
            let witness = LaneWitness::compute(layout, row, &base, &bits);
            assert_eq!(
                layout.check_one_hot(&bits).is_ok() && witness.lane_values().holds(),
                accepted,
                "next={next_pc:#x} low={low}"
            );
        }
    }

    fn check_pad_successor_cases(configuration: Configuration) {
        let layout = Layout::new_with_configuration(2, 8, 0, configuration).unwrap();
        let decoded = [0x100, 0x104].map(|pc| {
            decode_binary_instruction(0x0000_0013, pc, false, &configuration.source_profile())
                .unwrap()
        });
        let code = Bytecode::preprocess(&decoded, &layout).unwrap();
        if !configuration.ap() {
            assert_eq!(code.pad_pc(), None);
            assert_eq!(
                code.with_continuations().unwrap_err(),
                BytecodeError::ContinuationOption
            );
            return;
        }
        let mut code = code.with_continuations().unwrap();
        let pad_pc = code.pad_pc().unwrap();
        assert_eq!(pad_pc % INSTRUCTION_BYTES, 1);
        for pc_base in 0x101..=0x103 {
            assert_eq!(
                Bytecode::check_aperture(pc_base, 3, 2, configuration),
                Err(ApertureError::PcAlignment { pc_base })
            );
        }
        assert!(code.check_pad_predecessors());
        let index = code.pad_index().unwrap();
        let pad = code.rows[index];
        assert_eq!(
            pad,
            BytecodeRow {
                exit: true,
                variant: Some(Variant::NOOP),
                pc: pad_pc,
                fall_through_pc: pad_pc.wrapping_add(INSTRUCTION_BYTES),
                pc_plus_imm: pad_pc,
                ..BytecodeRow::default()
            }
        );
        code.rows[index].exit = false;
        assert!(!code.check_pad_predecessors());
        code.rows[index] = pad;
        let pad_words = Words::compute(&layout, &pad, &BaseWords::default(), &BitsRow::default());
        assert_eq!(pad_words.next_pc_expected, pad_pc);
        let codec = Codec::for_configuration(configuration, code.lowest_address(), code.pc_base());
        assert!(codec.encode(&pad).is_ok());
        for variant in configuration.variants() {
            let seed = successor_row(configuration, variant);
            let mut covered = false;
            // Static successors copy a whole word. Enumerate equality with PAD for
            // each source, and include both text and expansion PCs for codec admission.
            for pc in [code.pc_base(), pad_pc - 4, pad_pc] {
                for fall_through_pc in [pc + 4, pad_pc] {
                    for pc_plus_imm in [pc, pad_pc, pad_pc + 3] {
                        for exit in [false, true] {
                            let row = BytecodeRow {
                                exit,
                                pc,
                                fall_through_pc,
                                pc_plus_imm,
                                ..seed
                            };
                            let encodable = codec.encode(&row).is_ok();
                            if exit && !encodable {
                                continue;
                            }
                            // Even unread targets rejected by the codec must be inert in K-PAD.
                            let reaches_pad = [false, true].into_iter().any(|taken| {
                                let mut bits = BitsRow::default();
                                set_bit(&mut bits, layout.should_branch(), taken);
                                Words::compute(&layout, &row, &BaseWords::default(), &bits)
                                    .next_pc_expected
                                    == pad_pc
                            });
                            code.rows[0] = row;
                            assert_eq!(
                                code.check_pad_predecessors(),
                                !reaches_pad,
                                "{configuration} {row:?}"
                            );
                            if !encodable || reaches_pad {
                                continue;
                            }
                            covered = true;
                            assert_successors_miss_pad(&layout, &row, pad_pc);
                        }
                    }
                }
            }
            assert!(covered, "no admitted {variant:?} row for {configuration}");
        }
    }

    fn successor_row(configuration: Configuration, variant: Variant) -> BytecodeRow {
        let mut row = BytecodeRow {
            variant: Some(variant),
            rd: 1,
            ..BytecodeRow::default()
        };
        if variant == Variant::ADVICE {
            row.mode = [Mode::Mul(MOpcode::MUL), Mode::Gf(0), Mode::Cl(0)]
                .into_iter()
                .find(|mode| mode.admitted(configuration));
            if let Some(mode) = row.mode {
                row.imm = u64::from(mode.code());
                if matches!(mode, Mode::Gf(_)) {
                    row.pair = true;
                    row.rd = 2;
                    row.rs1 = 4;
                    row.rs2 = 6;
                }
            } else {
                let family = if configuration.xkeccak() {
                    MemoryFamily::Keccak
                } else {
                    MemoryFamily::Bigint
                };
                row = MemoryCall::from_index(family, 0)
                    .unwrap()
                    .lower_port_call(0);
            }
        }
        row
    }

    fn assert_successors_miss_pad(layout: &Layout, row: &BytecodeRow, pad_pc: u64) {
        let base = BaseWords {
            next_pc: pad_pc,
            ..BaseWords::default()
        };
        // Branch and the low three position bits exhaust the Boolean and offset
        // selectors. For JALR every odd word has the same low bit as PAD_PC.
        for branch in [false, true] {
            for offset in 0..8 {
                for jalr_low in [false, true] {
                    let mut bits = BitsRow::default();
                    layout.write_pos(&mut bits, offset).unwrap();
                    set_bit(&mut bits, layout.should_branch(), branch);
                    set_bit(&mut bits, layout.jalr_low_bit(), jalr_low);
                    let words = Words::compute(layout, row, &base, &bits);
                    assert!(
                        words.next_pc_expected != pad_pc || words.control_residual != 0,
                        "{} {row:?} reaches {pad_pc:#x} at branch={branch}, offset={offset}, jalr_low={jalr_low}",
                        layout.configuration()
                    );
                }
            }
        }
    }

    // keep: (a) continuation padding grows a full code table
    #[test]
    fn pad_grows_the_table_at_the_capacity_boundary() {
        let decoded = (0..2048)
            .map(|i| {
                decode_instruction(0x0000_0013, 0x100 + 4 * i as u64, false, RV64IMAC_JOLT).unwrap()
            })
            .collect::<Vec<_>>();
        for configuration in admitted_pad_configurations().filter(|c| c.ap()) {
            let layout = Layout::new_with_configuration(11, 8, 0, configuration).unwrap();
            let code = Bytecode::preprocess(&decoded, &layout).unwrap();
            assert_eq!(code.log_K(), 11);
            let padded = code.with_continuations().unwrap();
            assert_eq!(padded.log_K(), 12);
            assert_eq!(padded.pad_index(), Some(2048));
            assert!(padded.check_pad_predecessors());
        }
    }

    // keep: (b) parallel PAD check joins all workers before combining results
    #[test]
    fn parallel_pad_check_joins_all_workers_without_unwinding() {
        let rows = [BytecodeRow::default(); 4];
        let ok = check_rows_parallel(&rows, 2, |index, _| {
            assert!(index != 2, "injected PAD check panic");
            index != 0
        });
        assert!(!ok);
    }
}
