use std::cmp::Reverse;
use std::ops::{Deref, DerefMut};

use binary_jolt_isa::{SourceExecutionError, SourceTraceError};
use common::{
    constants::{DEFAULT_HEAP_SIZE, RAM_START_ADDRESS},
    jolt_device::{JoltDevice, MemoryConfig},
};
use jolt_program::execution::{JoltProgram, TraceError, TraceInputs};
use tracer::{
    emulator::{
        cpu::Cpu, elf_analyzer::ElfAnalyzer, io_gap::IoGapMemory, terminal::DummyTerminal, Emulator,
    },
    parallel::ChunkWorker,
    AdviceTape,
};

use super::ram::{RamWords, SourceMemory};

pub(crate) struct SourceCpu {
    cpu: Cpu,
    pub(crate) ram: SourceMemory,
    advice: AdviceTape,
}

impl Deref for SourceCpu {
    type Target = Cpu;

    fn deref(&self) -> &Cpu {
        &self.cpu
    }
}

impl DerefMut for SourceCpu {
    fn deref_mut(&mut self) -> &mut Cpu {
        &mut self.cpu
    }
}

impl SourceCpu {
    pub(super) fn replay_workers(&self) -> impl Fn() -> Self + use<> {
        let ram = self.ram.replay_seed();
        // ChunkWorker sets the upstream CPU's replay mode, suppressing call frames.
        let template = ChunkWorker::new(&Emulator::new(Box::new(DummyTerminal::default())));
        move || Self {
            cpu: template.cpu().save_state_with_empty_memory(),
            ram: ram.replay_seed(),
            advice: AdviceTape::new(),
        }
    }

    #[expect(
        clippy::panic,
        reason = "source and upstream execution reject invalid input lengths during device setup"
    )]
    pub(crate) fn from_image(entry: u64, words: RamWords, inputs: TraceInputs) -> Self {
        let device = JoltDevice::try_with_io(
            &inputs.memory_config,
            &inputs.inputs,
            &inputs.trusted_advice,
            &inputs.untrusted_advice,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        Self::from_device(entry, words, device, inputs.advice_tape)
    }

    pub(crate) fn from_device(
        entry: u64,
        words: RamWords,
        device: JoltDevice,
        advice_tape: Option<Vec<u8>>,
    ) -> Self {
        let mut cpu = Self {
            cpu: Cpu::new(Box::new(DummyTerminal::default())),
            ram: SourceMemory::with_data(device, words),
            advice: AdviceTape::from_bytes(advice_tape.unwrap_or_default()),
        };
        cpu.update_pc(entry);
        cpu
    }

    #[expect(clippy::print_stdout, reason = "display the guest backtrace status")]
    pub(crate) fn finish(self) -> (AdviceTape, RamWords, IoGapMemory, JoltDevice) {
        if self.ram.jolt_device.panic {
            tracing::error!(
                target: "tracer",
                "Guest program terminated due to panic after {} cycles.",
                self.trace_len
            );
            println!("  <no backtrace available>");
            println!("note: run `trace_and_analyze` with `JOLT_BACKTRACE=1` environment variable to enable backtraces");
        }
        (
            self.advice,
            self.ram.data,
            self.ram.io_gap,
            self.ram.jolt_device,
        )
    }
}

impl RamWords {
    pub(crate) fn scout_image_has_tohost(
        elf: &[u8],
        program_end: u64,
    ) -> Result<bool, SourceExecutionError> {
        const SHT_SYMTAB: u32 = 2;
        let invalid = || TraceError::Backend("invalid ELF64 section header table");
        let header = elf
            .get(..64)
            .filter(|header| header.starts_with(b"\x7fELF\x02\x01"))
            .ok_or_else(invalid)?;
        let offset = u64::from_le_bytes(header[40..48].try_into().map_err(|_| invalid())?);
        let count = u16::from_le_bytes(header[60..62].try_into().map_err(|_| invalid())?);
        // The object decoder treats a zero offset as an absent table. The
        // upstream loader follows the raw count, including in that case.
        if (offset == 0 && count != 0)
            || offset
                .checked_add(64 * u64::from(count))
                .is_none_or(|end| end > elf.len() as u64)
        {
            return Err(invalid().into());
        }
        let analyzer = ElfAnalyzer::new(elf);
        let header = analyzer.read_header();
        let sections = analyzer.read_section_headers(&header);
        let mut tohost = None;
        for symbols in sections
            .iter()
            .filter(|section| section.sh_type == SHT_SYMTAB)
        {
            if let Some(strings) = sections.get(symbols.sh_link as usize) {
                for section in [symbols, strings] {
                    if section
                        .sh_offset
                        .checked_add(section.sh_size)
                        .is_none_or(|end| end > elf.len() as u64)
                    {
                        return Err(
                            TraceError::Backend("ELF symbol data extends past the image").into(),
                        );
                    }
                }
                let sym_bytes = &elf
                    [symbols.sh_offset as usize..(symbols.sh_offset + symbols.sh_size) as usize];
                let str_bytes = &elf
                    [strings.sh_offset as usize..(strings.sh_offset + strings.sh_size) as usize];
                for entry in sym_bytes.as_chunks::<24>().0 {
                    let st_info = entry[4];
                    if (st_info & 0x2) != 0x2 && (st_info & 0xf) != 0 {
                        continue;
                    }
                    let st_name =
                        u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]) as usize;
                    let Some(tail) = str_bytes.get(st_name..) else {
                        continue;
                    };
                    if tail.starts_with(b"tohost") && tail.get(6).is_none_or(|&b| b == 0) {
                        tohost = Some(u64::from_le_bytes([
                            entry[8], entry[9], entry[10], entry[11], entry[12], entry[13],
                            entry[14], entry[15],
                        ]));
                    }
                }
            }
        }

        // The upstream loader caps a riscv-tests ELF's backing at DEFAULT_HEAP_SIZE.
        let test_end = RAM_START_ADDRESS + DEFAULT_HEAP_SIZE;
        let test_elf = tohost.is_some_and(|address| address != 0);
        if test_elf && program_end > test_end && loaded_image_words(elf) > DEFAULT_HEAP_SIZE / 8 {
            return Err(SourceTraceError::OutOfBounds {
                pc: header.e_entry,
                address: test_end,
            }
            .into());
        }
        Ok(test_elf)
    }

    /// Compare both ELF interpretations before executing. In particular, the
    /// source decoder includes note sections that the upstream loader skips.
    pub(crate) fn load(
        program: &JoltProgram,
        config: &MemoryConfig,
        memory_init: &[(u64, u8)],
    ) -> Result<(u64, Self), SourceTraceError> {
        let device = JoltDevice::new(config);
        let mut loader = Emulator::new(Box::new(DummyTerminal::default()));
        loader.get_mut_cpu().mmu.jolt_device = Some(device);
        let elf = program.elf_bytes();
        loader.setup_program(elf);
        let loaded_words = loaded_image_words(elf);
        let entry = loader.get_cpu().read_pc();
        let ram = if memory_init.windows(2).all(|pair| pair[0].0 < pair[1].0) {
            Self::from_checked_image(loader, loaded_words, memory_init.iter().copied())?
        } else {
            let mut order: Vec<_> = (0..memory_init.len()).collect();
            // Overlapping sections appear in ELF order. The last byte at an address wins.
            order.sort_unstable_by_key(|&index| (memory_init[index].0, Reverse(index)));
            order.dedup_by_key(|index| memory_init[*index].0);
            let decoded = order.iter().map(|&index| memory_init[index]);
            Self::from_checked_image(loader, loaded_words, decoded)?
        };
        Ok((entry, ram))
    }

    fn from_checked_image(
        loader: Emulator,
        loaded_words: u64,
        decoded: impl Iterator<Item = (u64, u8)> + Clone,
    ) -> Result<Self, SourceTraceError> {
        let loaded = &loader.get_cpu().mmu.memory.memory;
        let capacity = loaded.data.get_num_doublewords();
        let nonzero = decoded.filter(|&(_, byte)| byte != 0);
        let mut upcoming = nonzero.clone().peekable();
        for index in 0..loaded_words.min(capacity as u64) {
            let offset = index * 8;
            let word_address = RAM_START_ADDRESS + offset;
            let mut expected = 0;
            while let Some((address, byte)) =
                upcoming.next_if(|&(address, _)| address & !7 == word_address)
            {
                expected |= u64::from(byte) << ((address & 7) * 8);
            }
            let difference = loaded.get_doubleword(offset) ^ expected;
            if difference != 0 {
                return Err(SourceTraceError::ImageMismatch {
                    address: word_address + u64::from(difference.trailing_zeros() / 8),
                });
            }
        }
        if let Some((address, _)) = upcoming.next() {
            return Err(SourceTraceError::ImageMismatch { address });
        }
        drop(loader);

        let mut words = vec![0; capacity];
        let mut touched = 0;
        for (address, byte) in nonzero {
            let index = ((address - RAM_START_ADDRESS) / 8) as usize;
            words[index] |= u64::from(byte) << ((address & 7) * 8);
            touched = index + 1;
        }
        Ok(Self::from_flat(words, touched))
    }
}

fn loaded_image_words(elf: &[u8]) -> u64 {
    // Read the ELF64 section table in place, as setup_program's loader does:
    // 64-byte little-endian headers at e_shoff, including section zero. The
    // loader has read each of these fields, so every slice is in bounds. The
    // decoded image can omit a written section, so it cannot bound this comparison.
    let field = |offset: usize, bytes: usize| {
        elf[offset..offset + bytes]
            .iter()
            .rev()
            .fold(0, |value, &byte| (value << 8) | u64::from(byte))
    };
    let section_table = field(40, 8) as usize;
    (0..field(60, 2) as usize)
        .map(|index| section_table + 64 * index)
        .filter(|&header| {
            // PROGBITS, INIT_ARRAY, FINI_ARRAY, PREINIT_ARRAY.
            matches!(field(header + 4, 4), 1 | 14 | 15 | 16)
                && field(header + 16, 8) >= RAM_START_ADDRESS
                && field(header + 24, 8) != 0
                && field(header + 32, 8) != 0
        })
        .map(|header| {
            (field(header + 16, 8) - RAM_START_ADDRESS + field(header + 32, 8)).div_ceil(8)
        })
        .max()
        .unwrap_or(0)
}
