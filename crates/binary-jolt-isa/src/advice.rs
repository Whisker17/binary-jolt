use std::{
    num::NonZeroUsize,
    panic::{catch_unwind, AssertUnwindSafe},
    thread::{available_parallelism, scope, Builder, ScopedJoinHandle},
};

use crate::elf::{decode_meta, decode_meta_with_words, DecodedElfMeta};
use crate::{DecodeMode, Profile, Stride};
use common::{
    constants::RAM_START_ADDRESS,
    jolt_device::{MemoryConfig, MemoryLayout},
    protected_words::ProtectedWords,
};
use jolt_program::image::Rv64ProgramImage;
use jolt_program::ProgramError;
use jolt_riscv::SourceInstruction;
use object::elf::SHF_WRITE;
use object::{File, Object, ObjectSection, SectionFlags};

type ValidatedAdviceElf<'a> = (
    DecodedElfMeta<'a>,
    MemoryConfig,
    MemoryLayout,
    ProtectedWords,
);

/// An ELF whose writable sections avoid the entire protected source-code hull.
/// The decoded instructions, memory image and layout remain one admitted value.
#[derive(Debug, Clone)]
pub struct AdmittedAdviceElf {
    image: Rv64ProgramImage,
    memory_config: MemoryConfig,
    protected: ProtectedWords,
}

impl AdmittedAdviceElf {
    /// Decodes an uncompressed source image and admits its actual writable sections.
    /// Code holes are protected even when their bytes decode as no instruction.
    pub fn decode(
        elf: &[u8],
        memory_config: MemoryConfig,
        profile: &Profile,
        mode: DecodeMode,
    ) -> Result<Self, ProgramError> {
        let (meta, memory_config, _, protected) =
            Self::decode_validated(elf, memory_config, profile, mode)?;
        let image = meta.into_program_image();
        Ok(Self {
            image,
            memory_config,
            protected,
        })
    }

    /// Decodes an uncompressed source image and folds loaded sections directly into
    /// sorted nonzero RAM words without expanding a byte-level `memory_init` vector.
    pub fn decode_with_words(
        elf: &[u8],
        mut memory_config: MemoryConfig,
        profile: &Profile,
        mode: DecodeMode,
    ) -> Result<(Self, Vec<(u64, u64)>), ProgramError> {
        let invalid = || ProgramError::MalformedImage("invalid advised source PC range");
        let mut validated_layout = None;
        let (meta, words) = decode_meta_with_words(elf, profile, Some(mode), |program_end| {
            memory_config.program_size = Some(program_end - RAM_START_ADDRESS);
            let layout = MemoryLayout::try_new(&memory_config).map_err(|_| invalid())?;
            let lowest = layout.get_lowest_address();
            validated_layout = Some(layout);
            Ok(lowest)
        })?;
        let memory = validated_layout.ok_or_else(invalid)?;
        let (base, end) = advised_pc_bounds(&meta.instructions)?;
        let extent = Stride::FULL.slots(end - base) + 1;
        let protected = admit_writable_ranges(&meta.writable_ranges, &memory, base, extent)?;
        let image = Rv64ProgramImage {
            instructions: meta.instructions,
            memory_init: Vec::new(),
            program_end: meta.program_end,
            entry_address: meta.entry_address,
        };
        Ok((
            Self {
                image,
                memory_config,
                protected,
            },
            words,
        ))
    }

    fn decode_validated<'a>(
        elf: &'a [u8],
        mut memory_config: MemoryConfig,
        profile: &Profile,
        mode: DecodeMode,
    ) -> Result<ValidatedAdviceElf<'a>, ProgramError> {
        let meta = decode_meta(elf, profile, Some(mode))?;
        memory_config.program_size = Some(meta.program_end - RAM_START_ADDRESS);
        let invalid = || ProgramError::MalformedImage("invalid advised source PC range");
        let memory = MemoryLayout::try_new(&memory_config).map_err(|_| invalid())?;
        let (base, end) = advised_pc_bounds(&meta.instructions)?;
        let extent = Stride::FULL.slots(end - base) + 1;
        let protected = admit_writable_ranges(&meta.writable_ranges, &memory, base, extent)?;
        Ok((meta, memory_config, memory, protected))
    }

    pub fn into_parts(self) -> (Rv64ProgramImage, MemoryConfig, ProtectedWords) {
        (self.image, self.memory_config, self.protected)
    }

    pub fn image(&self) -> &Rv64ProgramImage {
        &self.image
    }

    pub fn memory_config(&self) -> MemoryConfig {
        self.memory_config
    }

    pub fn protected_words(&self) -> &ProtectedWords {
        &self.protected
    }
}

fn advised_pc_bounds(instructions: &[SourceInstruction]) -> Result<(u64, u64), ProgramError> {
    const PAR_MIN_INSTRUCTIONS: usize = 32_768;
    let invalid = || ProgramError::MalformedImage("invalid advised source PC range");
    if instructions.is_empty() {
        return Err(invalid());
    }
    let scan_chunk = |slice: &[SourceInstruction]| -> Result<(u64, u64), ProgramError> {
        let mut base = u64::MAX;
        let mut end = 0_u64;
        for instruction in slice {
            let row = instruction.row();
            let address = row.address as u64;
            if row.is_compressed || !Stride::FULL.is_text_pc(address) {
                return Err(invalid());
            }
            base = base.min(address);
            end = end.max(address);
        }
        Ok((base, end))
    };
    let workers = if instructions.len() >= PAR_MIN_INSTRUCTIONS {
        available_parallelism().map_or(1, NonZeroUsize::get).min(16)
    } else {
        1
    };
    advised_pc_bounds_parallel(instructions, workers, scan_chunk)
}

fn advised_pc_bounds_parallel<F>(
    instructions: &[SourceInstruction],
    workers: usize,
    scan_chunk: F,
) -> Result<(u64, u64), ProgramError>
where
    F: Fn(&[SourceInstruction]) -> Result<(u64, u64), ProgramError> + Sync,
{
    let invalid = || ProgramError::MalformedImage("invalid advised source PC range");
    if instructions.is_empty() {
        return Err(invalid());
    }
    if workers <= 1 {
        return scan_chunk(instructions);
    }
    let chunk_len = instructions.len().div_ceil(workers);
    let scan_chunk = &scan_chunk;
    scope(|s| {
        type BoundsChunk = Result<(u64, u64), ProgramError>;
        enum ChunkOutcome<'scope> {
            Spawned(ScopedJoinHandle<'scope, BoundsChunk>),
            Inline(Result<BoundsChunk, ()>),
        }
        let mut outcomes = Vec::with_capacity(workers);
        for chunk in instructions.chunks(chunk_len) {
            if let Ok(handle) = Builder::new().spawn_scoped(s, move || scan_chunk(chunk)) {
                outcomes.push(ChunkOutcome::Spawned(handle));
            } else {
                let inline = catch_unwind(AssertUnwindSafe(|| scan_chunk(chunk))).map_err(|_| ());
                outcomes.push(ChunkOutcome::Inline(inline));
            }
        }
        let mut base = u64::MAX;
        let mut end = 0_u64;
        let mut first_error = None;
        let mut panicked = false;
        for outcome in outcomes {
            let joined = match outcome {
                ChunkOutcome::Spawned(handle) => handle.join().map_err(|_| ()),
                ChunkOutcome::Inline(result) => result,
            };
            match joined {
                Ok(Ok((lo, hi))) => {
                    base = base.min(lo);
                    end = end.max(hi);
                }
                Ok(Err(error)) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
                Err(()) => panicked = true,
            }
        }
        if panicked {
            Err(invalid())
        } else if let Some(error) = first_error {
            Err(error)
        } else {
            Ok((base, end))
        }
    })
}

fn admit_writable_ranges(
    writable_ranges: &[(u64, u64)],
    memory: &MemoryLayout,
    pc_base: u64,
    extent: u64,
) -> Result<ProtectedWords, ProgramError> {
    let invalid = || ProgramError::MalformedImage("invalid protected RAM domain");
    let words = memory.max_ram_k().map_err(|_| invalid())?;
    let mask = ProtectedWords::new(memory, pc_base, extent, words as u64).map_err(|_| invalid())?;
    let lowest = u128::from(memory.get_lowest_address());
    for &(start, end) in writable_ranges {
        let start = u128::from(start).checked_sub(lowest).ok_or_else(invalid)? / 8;
        let end = u128::from(end)
            .checked_sub(lowest)
            .ok_or_else(invalid)?
            .div_ceil(8);
        if mask
            .ranges()
            .iter()
            .any(|range| start < u128::from(range.end) && u128::from(range.start) < end)
        {
            return Err(ProgramError::MalformedImage(
                "writable section overlaps the protected code region",
            ));
        }
    }
    Ok(mask)
}

/// Checks writable ELF sections against the advised execution's canonical mask.
/// The caller supplies the authenticated uncompressed source extent, including PC
/// gaps and excluding synthetic bytecode, and its checked memory layout.
pub fn admit_advice_elf(
    elf: &[u8],
    memory: &MemoryLayout,
    pc_base: u64,
    extent: u64,
) -> Result<ProtectedWords, ProgramError> {
    let invalid = || ProgramError::MalformedImage("invalid protected RAM domain");
    let words = memory.max_ram_k().map_err(|_| invalid())?;
    let mask = ProtectedWords::new(memory, pc_base, extent, words as u64).map_err(|_| invalid())?;
    let obj = File::parse(elf).map_err(|_| ProgramError::MalformedImage("invalid ELF object"))?;
    let lowest = u128::from(memory.get_lowest_address());
    for section in obj.sections().filter(|section| {
        section.address() >= RAM_START_ADDRESS
            && matches!(section.flags(), SectionFlags::Elf { sh_flags, .. } if sh_flags.contains(SHF_WRITE))
    }) {
        let start = u128::from(section.address());
        let end = start + u128::from(section.size());
        if end > 1_u128 << 64 {
            return Err(ProgramError::MalformedImage("section extent overflows address space"));
        }
        if start == end {
            continue;
        }
        let start = start.checked_sub(lowest).ok_or_else(invalid)? / 8;
        let end = end.checked_sub(lowest).ok_or_else(invalid)?.div_ceil(8);
        if mask.ranges().iter().any(|range| start < u128::from(range.end) && u128::from(range.start) < end) {
            return Err(ProgramError::MalformedImage("writable section overlaps the protected code region"));
        }
    }
    Ok(mask)
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "test fixture decoding and unwind assertions should fail tests loudly"
)]
mod tests {
    use std::{
        panic::{catch_unwind, AssertUnwindSafe},
        sync::atomic::{AtomicUsize, Ordering},
    };

    use common::constants::RAM_START_ADDRESS;
    use jolt_program::ProgramError;
    use jolt_riscv::SourceInstruction;

    use super::advised_pc_bounds_parallel;
    use crate::{decode_instruction, Profile};

    // keep: (b) PC bounds scan drains all scoped workers on mixed error and panic without unwinding
    #[test]
    fn advised_pc_bounds_drains_siblings_on_error_and_panic() {
        let insts: Vec<SourceInstruction> = (0..4_u64)
            .map(|i| {
                decode_instruction(
                    0x0000_0013,
                    RAM_START_ADDRESS + 4 * i,
                    false,
                    &Profile::RV64I,
                )
                .expect("decode nop")
            })
            .collect();
        let seen = AtomicUsize::new(0);
        let mixed = catch_unwind(AssertUnwindSafe(|| {
            advised_pc_bounds_parallel(&insts, 2, |chunk| {
                let _ = seen.fetch_add(1, Ordering::AcqRel);
                let first = chunk[0].row().address as u64;
                assert_ne!(first, RAM_START_ADDRESS + 8, "injected PC scan panic");
                Err(ProgramError::MalformedImage("injected PC scan error"))
            })
        }))
        .expect("mixed error and panic must not unwind");
        assert_eq!(seen.load(Ordering::Acquire), 2);
        assert!(matches!(
            mixed,
            Err(ProgramError::MalformedImage(
                "invalid advised source PC range"
            ))
        ));

        let seen_both = AtomicUsize::new(0);
        let both = catch_unwind(AssertUnwindSafe(|| {
            advised_pc_bounds_parallel(&insts, 2, |chunk| {
                let _ = seen_both.fetch_add(1, Ordering::AcqRel);
                assert_eq!(chunk.len(), 0, "injected double PC scan panic");
                Ok((0, 0))
            })
        }))
        .expect("double panic must not unwind");
        assert_eq!(seen_both.load(Ordering::Acquire), 2);
        assert!(matches!(
            both,
            Err(ProgramError::MalformedImage(
                "invalid advised source PC range"
            ))
        ));
    }
}
