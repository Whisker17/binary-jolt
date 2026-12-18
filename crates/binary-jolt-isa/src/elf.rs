use common::constants::RAM_START_ADDRESS;
use jolt_program::{
    image::Rv64ProgramImage,
    preprocess::{ram::code_region, PreprocessingError},
    ProgramError,
};
use jolt_riscv::{uncompress_rv64_instruction, SourceInstruction};
use object::elf::SHF_WRITE;
use object::{File, Object, ObjectSection, ObjectSymbol, SectionFlags, SectionKind, SymbolKind};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BinaryHeap, HashMap},
    num::NonZeroUsize,
    ops::Range,
    panic::{catch_unwind, AssertUnwindSafe},
    thread::{available_parallelism, scope, Builder, ScopedJoinHandle},
};

use crate::{decode_instruction, Profile, Stride, INSTRUCTION_BYTES};

/// Projects a decoded image into Binary Jolt's word-addressed RAM.
pub trait ImageWords {
    /// Folds image bytes into sorted nonzero little-endian RAM words.
    /// Later bytes at the same address replace earlier bytes.
    fn image_words(&self, lowest: u64) -> Result<Vec<(u64, u64)>, ProgramError>;
}

impl ImageWords for Rv64ProgramImage {
    fn image_words(&self, lowest: u64) -> Result<Vec<(u64, u64)>, ProgramError> {
        image_words_from_bytes(&self.memory_init, lowest)
    }
}

fn image_words_from_bytes(
    memory_init: &[(u64, u8)],
    lowest: u64,
) -> Result<Vec<(u64, u64)>, ProgramError> {
    let below_base = || ProgramError::MalformedImage("image address is below the RAM base");
    let mut out = Vec::with_capacity(memory_init.len().div_ceil(8));
    let mut current: Option<(u64, u64)> = None;
    let mut index = 0;

    while index < memory_init.len() {
        let (address, byte) = memory_init[index];
        let relative = address.checked_sub(lowest).ok_or_else(below_base)?;
        let word_index = relative >> 3;
        let lane = relative & 7;

        if lane == 0 && address <= u64::MAX - 7 && current.is_none_or(|(cur, _)| word_index > cur) {
            let start_index = index;
            let mut next_addr = address;
            let mut next_word = word_index;
            while let Some(&[e0, e1, e2, e3, e4, e5, e6, e7]) = memory_init.get(index..index + 8) {
                let contiguous = (e0.0 ^ next_addr)
                    | (e1.0 ^ next_addr.wrapping_add(1))
                    | (e2.0 ^ next_addr.wrapping_add(2))
                    | (e3.0 ^ next_addr.wrapping_add(3))
                    | (e4.0 ^ next_addr.wrapping_add(4))
                    | (e5.0 ^ next_addr.wrapping_add(5))
                    | (e6.0 ^ next_addr.wrapping_add(6))
                    | (e7.0 ^ next_addr.wrapping_add(7));
                if contiguous != 0 || next_addr > u64::MAX - 7 {
                    break;
                }
                if let Some((cur, word)) = current.take() {
                    if word != 0 {
                        out.push((cur, word));
                    }
                }
                let word = u64::from_le_bytes([e0.1, e1.1, e2.1, e3.1, e4.1, e5.1, e6.1, e7.1]);
                current = Some((next_word, word));
                index += 8;
                next_word += 1;
                if let Some(advanced) = next_addr.checked_add(8) {
                    next_addr = advanced;
                } else {
                    break;
                }
            }
            if index != start_index {
                continue;
            }
        }

        let shift = lane * 8;
        match current {
            Some((cur, ref mut word)) if word_index == cur => {
                *word = (*word & !(0xff << shift)) | (u64::from(byte) << shift);
            }
            Some((cur, word)) if word_index > cur => {
                if word != 0 {
                    out.push((cur, word));
                }
                current = Some((word_index, u64::from(byte) << shift));
            }
            None => {
                current = Some((word_index, u64::from(byte) << shift));
            }
            Some((cur, word)) => {
                if word != 0 {
                    out.push((cur, word));
                }
                let mut words: BTreeMap<u64, u64> = out.into_iter().collect();
                for &(address, byte) in &memory_init[index..] {
                    let relative = address.checked_sub(lowest).ok_or_else(below_base)?;
                    let entry = words.entry(relative >> 3).or_insert(0_u64);
                    let shift = (relative & 7) * 8;
                    *entry = (*entry & !(0xff << shift)) | (u64::from(byte) << shift);
                }
                return Ok(words.into_iter().filter(|(_, word)| *word != 0).collect());
            }
        }
        index += 1;
    }

    if let Some((cur, word)) = current {
        if word != 0 {
            out.push((cur, word));
        }
    }
    Ok(out)
}

pub(crate) fn image_words_from_sections(
    sections: &[(u64, &[u8])],
    lowest: u64,
) -> Result<Vec<(u64, u64)>, ProgramError> {
    let below_base = || ProgramError::MalformedImage("image address is below the RAM base");
    let total_bytes: usize = sections.iter().map(|(_, data)| data.len()).sum();
    let mut out = Vec::with_capacity(total_bytes.div_ceil(8));
    let mut current: Option<(u64, u64)> = None;
    let mut prev_end = 0_u64;

    for (sec_idx, &(start, raw_data)) in sections.iter().enumerate() {
        if raw_data.is_empty() {
            continue;
        }
        if start < prev_end {
            if let Some((cur, word)) = current.take() {
                if word != 0 {
                    out.push((cur, word));
                }
            }
            let mut words: BTreeMap<u64, u64> = out.into_iter().collect();
            for &(start, raw_data) in &sections[sec_idx..] {
                for (offset, &byte) in raw_data.iter().enumerate() {
                    let relative = (start + offset as u64)
                        .checked_sub(lowest)
                        .ok_or_else(below_base)?;
                    let entry = words.entry(relative >> 3).or_insert(0_u64);
                    let shift = (relative & 7) * 8;
                    *entry = (*entry & !(0xff << shift)) | (u64::from(byte) << shift);
                }
            }
            return Ok(words.into_iter().filter(|(_, word)| *word != 0).collect());
        }

        let relative = start.checked_sub(lowest).ok_or_else(below_base)?;
        let lane = (relative & 7) as usize;
        let lead = if lane == 0 {
            0
        } else {
            (8 - lane).min(raw_data.len())
        };
        if lead > 0 {
            let word_index = relative >> 3;
            let mut word = match current.take() {
                Some((cur, w)) if cur == word_index => w,
                Some((cur, w)) => {
                    if w != 0 {
                        out.push((cur, w));
                    }
                    0
                }
                None => 0,
            };
            for (i, &byte) in raw_data[..lead].iter().enumerate() {
                let shift = (lane + i) * 8;
                word = (word & !(0xff << shift)) | (u64::from(byte) << shift);
            }
            current = Some((word_index, word));
        }

        let rest = &raw_data[lead..];
        if !rest.is_empty() {
            if let Some((cur, word)) = current.take() {
                if word != 0 {
                    out.push((cur, word));
                }
            }
            let base_word = (relative + lead as u64) >> 3;
            let (chunks, tail) = rest.as_chunks::<8>();
            for (i, &chunk) in chunks.iter().enumerate() {
                let word = u64::from_le_bytes(chunk);
                if word != 0 {
                    out.push((base_word + i as u64, word));
                }
            }
            if !tail.is_empty() {
                let mut word = 0_u64;
                for (i, &byte) in tail.iter().enumerate() {
                    word |= u64::from(byte) << (i * 8);
                }
                current = Some((base_word + chunks.len() as u64, word));
            }
        }
        prev_end = start.saturating_add(raw_data.len() as u64);
    }

    if let Some((cur, word)) = current {
        if word != 0 {
            out.push((cur, word));
        }
    }
    Ok(out)
}

/// Selects how executable sections containing data are decoded.
///
/// `Strict` validates the existing halfword instruction stream. `DataHoles`
/// examines complete, four-byte-aligned little-endian slots in each merged text
/// range, in address order without resynchronising. A slot is retained exactly
/// when instruction decoding under the selected profile succeeds; rejected
/// slots and leading or trailing fragments are omitted. The instruction list
/// stays dense and in address order.
///
/// Both modes preserve every section byte in `memory_init`, plus `program_end`
/// and `entry_address`, and return the same errors for invalid ELF objects,
/// ELF32 images, overflowing section extents and unreadable section data.
/// Without compressed instructions, any image accepted by `Strict` has the same
/// decoded image under `DataHoles`. A data word that decodes is an instruction.
///
/// `DataHoles` gives up detecting corrupted encodings, unsupported instructions
/// and truncated intended code: it cannot distinguish data from damage, so an
/// unreached fault stays undetected and a reached hole in `SourceTracerBackend`
/// returns `PcOutsideProgram` instead of the suppressed decode error.
/// `DataHoles` rejects profiles containing compressed instructions with
/// `ProgramError::MalformedImage("decode mode unsupported by profile")`
/// before ELF parsing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecodeMode {
    #[default]
    Strict,
    DataHoles,
}

#[derive(Clone, Copy)]
enum MappingSymbol {
    Code,
    Data,
}

/// Decodes executable bytes according to RISC-V mapping symbols. Data ranges
/// stay in initial memory, and writable sections must avoid the code region.
pub fn decode_elf(elf: &[u8], profile: &Profile) -> Result<Rv64ProgramImage, ProgramError> {
    decode_image(elf, profile, None)
}

/// Decodes executable bytes in source mode and preserves all loaded bytes,
/// the image end and entry point. Source mode ignores mapping symbols and
/// rejects writable sections that share a doubleword with a decoded instruction.
pub fn decode_elf_with_mode(
    elf: &[u8],
    profile: &Profile,
    mode: DecodeMode,
) -> Result<Rv64ProgramImage, ProgramError> {
    decode_image(elf, profile, Some(mode))
}

/// Decodes executable instructions, image end, and entry point in source mode
/// without expanding loaded sections into a byte-level `memory_init` vector.
pub fn decode_elf_instructions_with_mode(
    elf: &[u8],
    profile: &Profile,
    mode: DecodeMode,
) -> Result<(Vec<SourceInstruction>, u64, u64), ProgramError> {
    let meta = decode_meta(elf, profile, Some(mode))?;
    Ok((meta.instructions, meta.program_end, meta.entry_address))
}

/// Decodes executable instructions and folds loaded sections directly into
/// sorted nonzero little-endian RAM words without intermediate byte expansion.
#[expect(
    clippy::type_complexity,
    reason = "matches the decoded ELF instruction, word image, end, and entry tuple"
)]
pub fn decode_elf_words_with_mode(
    elf: &[u8],
    profile: &Profile,
    mode: DecodeMode,
    lowest: u64,
) -> Result<(Vec<SourceInstruction>, Vec<(u64, u64)>, u64, u64), ProgramError> {
    let (meta, words) = decode_meta_with_words(elf, profile, Some(mode), |_| Ok(lowest))?;
    Ok((
        meta.instructions,
        words,
        meta.program_end,
        meta.entry_address,
    ))
}

pub(crate) struct DecodedElfMeta<'a> {
    pub(crate) instructions: Vec<SourceInstruction>,
    pub(crate) sections: Vec<(u64, &'a [u8])>,
    pub(crate) writable_ranges: Vec<(u64, u64)>,
    pub(crate) total_init_bytes: usize,
    pub(crate) program_end: u64,
    pub(crate) entry_address: u64,
}

impl DecodedElfMeta<'_> {
    pub(crate) fn into_program_image(self) -> Rv64ProgramImage {
        let mut memory_init = Vec::with_capacity(self.total_init_bytes);
        for (start, raw_data) in self.sections {
            memory_init.extend(
                raw_data
                    .iter()
                    .enumerate()
                    .map(|(offset, &byte)| (start + offset as u64, byte)),
            );
        }
        Rv64ProgramImage {
            instructions: self.instructions,
            memory_init,
            program_end: self.program_end,
            entry_address: self.entry_address,
        }
    }
}

fn decode_image(
    elf: &[u8],
    profile: &Profile,
    source_mode: Option<DecodeMode>,
) -> Result<Rv64ProgramImage, ProgramError> {
    Ok(decode_meta(elf, profile, source_mode)?.into_program_image())
}

pub(crate) fn decode_meta<'a>(
    elf: &'a [u8],
    profile: &Profile,
    source_mode: Option<DecodeMode>,
) -> Result<DecodedElfMeta<'a>, ProgramError> {
    let (meta, _) = decode_meta_inner(
        elf,
        profile,
        source_mode,
        None::<fn(u64) -> Result<u64, ProgramError>>,
    )?;
    Ok(meta)
}

type WordImage = Vec<(u64, u64)>;

pub(crate) fn decode_meta_with_words<'a, F>(
    elf: &'a [u8],
    profile: &Profile,
    source_mode: Option<DecodeMode>,
    lowest_for_program_end: F,
) -> Result<(DecodedElfMeta<'a>, WordImage), ProgramError>
where
    F: FnOnce(u64) -> Result<u64, ProgramError>,
{
    let (meta, words) = decode_meta_inner(elf, profile, source_mode, Some(lowest_for_program_end))?;
    Ok((meta, words.unwrap_or_default()))
}

fn decode_meta_inner<'a, F>(
    elf: &'a [u8],
    profile: &Profile,
    source_mode: Option<DecodeMode>,
    lowest_for_program_end: Option<F>,
) -> Result<(DecodedElfMeta<'a>, Option<WordImage>), ProgramError>
where
    F: FnOnce(u64) -> Result<u64, ProgramError>,
{
    let mode = source_mode.unwrap_or_default();
    if mode == DecodeMode::DataHoles && profile.supports_compressed() {
        return Err(ProgramError::MalformedImage(
            "decode mode unsupported by profile",
        ));
    }
    let obj = File::parse(elf).map_err(|_| ProgramError::MalformedImage("invalid ELF object"))?;
    if let File::Elf32(_) = &obj {
        return Err(ProgramError::UnsupportedArchitecture(
            "jolt-program supports RV64/ELF64 program images only",
        ));
    }

    let mut sections = Vec::new();
    let mut total_init_bytes = 0_usize;
    let mut program_end = RAM_START_ADDRESS;
    let mut text_ranges = Vec::new();
    let mut mapping_symbols: HashMap<_, Vec<_>> = HashMap::new();
    if source_mode.is_none() {
        for symbol in obj.symbols() {
            // Mapping symbols are local STT_NOTYPE; a global or typed `$x...`
            // label is an ordinary symbol.
            if !symbol.is_local() || symbol.kind() != SymbolKind::Unknown {
                continue;
            }
            let (Some(section), Ok(name)) = (symbol.section_index(), symbol.name()) else {
                continue;
            };
            let kind = if name.starts_with("$x") {
                MappingSymbol::Code
            } else if name == "$d" || name.starts_with("$d.") {
                MappingSymbol::Data
            } else {
                continue;
            };
            mapping_symbols
                .entry(section)
                .or_default()
                .push((symbol.address(), kind));
        }
    }
    let mut data_ranges = Vec::new();
    let mut writable_ranges = Vec::new();

    for section in obj
        .sections()
        .filter(|section| section.address() >= RAM_START_ADDRESS)
    {
        let start = section.address();
        let end = start
            .checked_add(section.size())
            .ok_or(ProgramError::MalformedImage(
                "section extent overflows address space",
            ))?;
        program_end = program_end.max(end);

        let raw_data = section
            .data()
            .map_err(|_| ProgramError::MalformedImage("section data is not readable"))?;

        if matches!(section.flags(), SectionFlags::Elf { sh_flags, .. } if sh_flags.contains(SHF_WRITE))
            && start < end
        {
            writable_ranges.push((start, end));
        }
        if section.kind() == SectionKind::Text {
            text_ranges.push((start, end));
            if let Some(symbols) = mapping_symbols.get_mut(&section.index()) {
                symbols.retain(|(address, _)| (start..end).contains(address));
                // At a shared address the code symbol sorts last and wins.
                symbols
                    .sort_by_key(|&(address, kind)| (address, matches!(kind, MappingSymbol::Code)));
                for (index, &(address, kind)) in symbols.iter().enumerate() {
                    let next = symbols.get(index + 1).map_or(end, |(address, _)| *address);
                    if address < next && matches!(kind, MappingSymbol::Data) {
                        data_ranges.push((address, next));
                    }
                }
            }
        }

        if !raw_data.is_empty() {
            total_init_bytes = total_init_bytes.saturating_add(raw_data.len());
            sections.push((start, raw_data));
        }
    }

    let lowest = lowest_for_program_end
        .map(|compute| compute(program_end))
        .transpose()?;

    let data_ranges = merge_ranges(data_ranges);
    let merged_text = merge_ranges(text_ranges);
    let estimated_instructions: usize = merged_text
        .iter()
        .map(|&(start, end)| usize::try_from((end - start) / INSTRUCTION_BYTES).unwrap_or(0))
        .sum();
    let (instructions, words) = scope(|s| {
        let sections_ref = &sections;
        let words_handle = lowest.map(|base| {
            Builder::new()
                .spawn_scoped(s, move || image_words_from_sections(sections_ref, base))
                .map_err(|_| base)
        });
        let decode_result = (|| -> Result<Vec<SourceInstruction>, ProgramError> {
            let mut instructions = Vec::with_capacity(estimated_instructions);
            let mut span_index = SectionSpanIndex::new(&sections);
            let mut decode = |range: Range<u64>| {
                let start = range.start;
                let raw_data = span_index.read_range(range);
                decode_text_section(start, &raw_data, &mut instructions, profile, mode)
            };
            for (start, end) in merged_text {
                let mut cursor = start;
                for &(data_start, data_end) in data_ranges
                    .iter()
                    .filter(|(data_start, data_end)| *data_start < end && *data_end > start)
                {
                    decode(cursor..data_start)?;
                    cursor = data_end;
                }
                decode(cursor..end)?;
            }
            Ok(instructions)
        })();
        let words_result = words_handle
            .map(|handle| match handle {
                Ok(handle) => handle
                    .join()
                    .map_err(|_| ProgramError::MalformedImage("image words worker panicked"))?,
                Err(base) => image_words_from_sections(sections_ref, base),
            })
            .transpose();
        (decode_result, words_result)
    });
    let instructions = instructions?;
    let words = words?;

    let invalid_extent = || ProgramError::MalformedImage("invalid source instruction extent");
    let writable_words = merge_ranges(
        writable_ranges
            .iter()
            .map(|&(start, end)| (start / 8, end.div_ceil(8)))
            .collect(),
    );
    if source_mode.is_some() {
        check_writable_overlap_source(&instructions, &writable_words)?;
    } else {
        let source_extents = instructions.iter().map(|instruction| {
            let row = instruction.row();
            (row.address as u64, row.is_compressed)
        });
        let code = code_region(source_extents, 0).map_err(|_| invalid_extent())?;
        if !code.is_empty()
            && writable_words.iter().any(|&(start_word, end_word)| {
                (code.start as u64) < end_word && start_word < code.end as u64
            })
        {
            return Err(ProgramError::MalformedImage(
                "writable section overlaps the protected code region",
            ));
        }
    }

    Ok((
        DecodedElfMeta {
            instructions,
            sections,
            writable_ranges,
            total_init_bytes,
            program_end,
            entry_address: obj.entry(),
        },
        words,
    ))
}

fn check_writable_overlap_chunk(
    instructions: &[SourceInstruction],
    writable_words: &[(u64, u64)],
) -> Result<(), ProgramError> {
    let invalid_extent = || ProgramError::MalformedImage("invalid source instruction extent");
    let mut cursor = instructions.first().map_or(0_usize, |first| {
        let code_start = (first.row().address as u64) / 8;
        writable_words.partition_point(|&(_, end)| end <= code_start)
    });
    for instruction in instructions {
        let row = instruction.row();
        let address = row.address as u64;
        let len = if row.is_compressed { 2_u64 } else { 4_u64 };
        let end = address.checked_add(len).ok_or_else(invalid_extent)?;
        let code_start = address / 8;
        let code_end = end.div_ceil(8);
        let _ = usize::try_from(code_end).map_err(|_| invalid_extent())?;
        if cursor > 0 && writable_words[cursor - 1].1 > code_start {
            cursor = writable_words.partition_point(|&(_, end)| end <= code_start);
        }
        while cursor < writable_words.len() && writable_words[cursor].1 <= code_start {
            cursor += 1;
        }
        if cursor < writable_words.len() && writable_words[cursor].0 < code_end {
            return Err(ProgramError::MalformedImage(
                "writable section shares a protected code doubleword",
            ));
        }
    }
    Ok(())
}

fn check_writable_overlap_source(
    instructions: &[SourceInstruction],
    writable_words: &[(u64, u64)],
) -> Result<(), ProgramError> {
    const PAR_MIN_INSTRUCTIONS: usize = 32_768;
    let workers = if instructions.len() >= PAR_MIN_INSTRUCTIONS {
        available_parallelism().map_or(1, NonZeroUsize::get).min(16)
    } else {
        1
    };
    check_writable_overlap_parallel(instructions, workers, |chunk| {
        check_writable_overlap_chunk(chunk, writable_words)
    })
}

fn check_writable_overlap_parallel<F>(
    instructions: &[SourceInstruction],
    workers: usize,
    check_chunk: F,
) -> Result<(), ProgramError>
where
    F: Fn(&[SourceInstruction]) -> Result<(), ProgramError> + Sync,
{
    if workers <= 1 || instructions.is_empty() {
        return check_chunk(instructions);
    }
    let chunk_len = instructions.len().div_ceil(workers);
    let check_chunk = &check_chunk;
    scope(|s| {
        enum ChunkOutcome<'scope> {
            Spawned(ScopedJoinHandle<'scope, Result<(), ProgramError>>),
            Inline(Result<Result<(), ProgramError>, ()>),
        }
        let mut outcomes = Vec::with_capacity(workers);
        for chunk in instructions.chunks(chunk_len) {
            if let Ok(handle) = Builder::new().spawn_scoped(s, move || check_chunk(chunk)) {
                outcomes.push(ChunkOutcome::Spawned(handle));
            } else {
                let inline = catch_unwind(AssertUnwindSafe(|| check_chunk(chunk))).map_err(|_| ());
                outcomes.push(ChunkOutcome::Inline(inline));
            }
        }
        let mut first_error = None;
        let mut panicked = false;
        for outcome in outcomes {
            let joined = match outcome {
                ChunkOutcome::Spawned(handle) => handle.join().map_err(|_| ()),
                ChunkOutcome::Inline(result) => result,
            };
            match joined {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
                Err(()) => panicked = true,
            }
        }
        if panicked {
            Err(ProgramError::MalformedImage(
                "overlap check worker panicked",
            ))
        } else if let Some(error) = first_error {
            Err(error)
        } else {
            Ok(())
        }
    })
}

struct SectionSpan<'a> {
    start: u64,
    end: u64,
    data: &'a [u8],
}

/// Sorted, disjoint address-span view over ELF sections with last-section-wins precedence.
struct SectionSpanIndex<'a> {
    spans: Vec<SectionSpan<'a>>,
    cursor: usize,
    #[cfg(test)]
    visits: usize,
}

impl<'a> SectionSpanIndex<'a> {
    fn new(sections: &[(u64, &'a [u8])]) -> Self {
        Self {
            spans: build_section_spans(sections),
            cursor: 0,
            #[cfg(test)]
            visits: 0,
        }
    }

    #[cfg(test)]
    fn visits(&self) -> usize {
        self.visits
    }

    fn read_range(&mut self, range: Range<u64>) -> Cow<'a, [u8]> {
        if range.is_empty() {
            return Cow::Borrowed(&[]);
        }
        if self
            .cursor
            .checked_sub(1)
            .and_then(|idx| self.spans.get(idx))
            .is_some_and(|span| span.end > range.start)
        {
            self.cursor = self.spans.partition_point(|span| span.end <= range.start);
        }
        while let Some(span) = self.spans.get(self.cursor) {
            if span.end <= range.start {
                #[cfg(test)]
                {
                    self.visits += 1;
                }
                self.cursor += 1;
            } else {
                break;
            }
        }
        let Some(first) = self.spans.get(self.cursor) else {
            let len = usize::try_from(range.end - range.start).unwrap_or(usize::MAX);
            return Cow::Owned(vec![0_u8; len]);
        };
        #[cfg(test)]
        {
            self.visits += 1;
        }
        if first.start >= range.end {
            let len = usize::try_from(range.end - range.start).unwrap_or(usize::MAX);
            return Cow::Owned(vec![0_u8; len]);
        }
        if first.start <= range.start && first.end >= range.end {
            let lo = (range.start - first.start) as usize;
            let hi = (range.end - first.start) as usize;
            if first.end == range.end {
                self.cursor += 1;
            }
            return Cow::Borrowed(&first.data[lo..hi]);
        }
        let len = usize::try_from(range.end - range.start).unwrap_or(usize::MAX);
        let mut buf = vec![0_u8; len];
        let start_cursor = self.cursor;
        while let Some(span) = self.spans.get(self.cursor) {
            if self.cursor != start_cursor {
                #[cfg(test)]
                {
                    self.visits += 1;
                }
            }
            if span.start >= range.end {
                break;
            }
            let ov_start = range.start.max(span.start);
            let ov_end = range.end.min(span.end);
            if ov_start < ov_end {
                let src_lo = (ov_start - span.start) as usize;
                let src_hi = (ov_end - span.start) as usize;
                let dst_lo = (ov_start - range.start) as usize;
                let dst_hi = (ov_end - range.start) as usize;
                buf[dst_lo..dst_hi].copy_from_slice(&span.data[src_lo..src_hi]);
            }
            if span.end <= range.end {
                self.cursor += 1;
            } else {
                break;
            }
        }
        Cow::Owned(buf)
    }
}

fn build_section_spans<'a>(sections: &[(u64, &'a [u8])]) -> Vec<SectionSpan<'a>> {
    let mut prev_end = 0_u64;
    let is_sorted_disjoint = sections.iter().all(|&(start, raw_data)| {
        let end = start.saturating_add(raw_data.len() as u64);
        let ok = start < end && start >= prev_end;
        prev_end = end;
        ok
    });
    if is_sorted_disjoint {
        return sections
            .iter()
            .map(|&(start, data)| {
                let end = start.saturating_add(data.len() as u64);
                SectionSpan {
                    start,
                    end,
                    data: &data[..(end - start) as usize],
                }
            })
            .collect();
    }

    let mut sorted = Vec::with_capacity(sections.len());
    for (ord, &(start, raw_data)) in sections.iter().enumerate() {
        let end = start.saturating_add(raw_data.len() as u64);
        if start < end {
            sorted.push((start, end, ord));
        }
    }
    sorted.sort_unstable_by_key(|&(start, _, _)| start);

    // Sweep boundaries in ascending address order; max-heap picks highest section ordinal.
    let mut active: BinaryHeap<(usize, u64)> = BinaryHeap::new();
    let mut spans: Vec<SectionSpan<'a>> = Vec::with_capacity(sorted.len());
    let mut last_ord: Option<usize> = None;
    let mut next_idx = 0_usize;
    let mut cursor = 0_u64;

    loop {
        while active.peek().is_some_and(|&(_, end)| end <= cursor) {
            let _ = active.pop();
        }
        if active.is_empty() {
            let Some(&(start, _, _)) = sorted.get(next_idx) else {
                break;
            };
            cursor = start;
        }
        while let Some(&(start, end, ord)) = sorted.get(next_idx) {
            if start > cursor {
                break;
            }
            if end > cursor {
                active.push((ord, end));
            }
            next_idx += 1;
        }
        let Some(&(win_ord, win_end)) = active.peek() else {
            continue;
        };
        let stop = match sorted.get(next_idx) {
            Some(&(next_start, _, _)) => win_end.min(next_start),
            None => win_end,
        };
        let (sec_start, sec_data) = sections[win_ord];
        if last_ord == Some(win_ord) {
            if let Some(last) = spans.last_mut() {
                if last.end == cursor {
                    let lo = (last.start - sec_start) as usize;
                    let hi = (stop - sec_start) as usize;
                    last.end = stop;
                    last.data = &sec_data[lo..hi];
                    cursor = stop;
                    continue;
                }
            }
        }
        let lo = (cursor - sec_start) as usize;
        let hi = (stop - sec_start) as usize;
        spans.push(SectionSpan {
            start: cursor,
            end: stop,
            data: &sec_data[lo..hi],
        });
        last_ord = Some(win_ord);
        cursor = stop;
    }

    spans
}

fn merge_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable_by_key(|(start, _)| *start);
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        if let Some((_, previous_end)) = merged.last_mut() {
            if start <= *previous_end {
                *previous_end = (*previous_end).max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    merged
}

fn decode_text_section(
    section_address: u64,
    raw_data: &[u8],
    instructions: &mut Vec<SourceInstruction>,
    profile: &Profile,
    mode: DecodeMode,
) -> Result<(), ProgramError> {
    if mode == DecodeMode::DataHoles {
        const PAR_MIN_SLOTS: usize = 16_384;
        let stride = Stride::FULL.bytes();
        let leading = ((stride - section_address % stride) % stride) as usize;
        let slots = raw_data
            .get(leading..)
            .unwrap_or_default()
            .as_chunks::<{ INSTRUCTION_BYTES as usize }>()
            .0;
        if slots.is_empty() {
            return Ok(());
        }
        let Some(base_address) = section_address.checked_add(leading as u64) else {
            return Err(ProgramError::MalformedImage(
                "section extent overflows address space",
            ));
        };
        let workers = if slots.len() >= PAR_MIN_SLOTS {
            available_parallelism().map_or(1, NonZeroUsize::get).min(16)
        } else {
            1
        };
        if workers <= 1 {
            for (slot, &[b0, b1, b2, b3]) in slots.iter().enumerate() {
                let word = u32::from_le_bytes([b0, b1, b2, b3]);
                let address = base_address + slot as u64 * INSTRUCTION_BYTES;
                if let Ok(instruction) = decode_instruction(word, address, false, profile) {
                    instructions.push(instruction);
                }
            }
            return Ok(());
        }
        let parts = decode_data_holes_parallel(slots, base_address, workers, |word, address| {
            decode_instruction(word, address, false, profile)
        })?;
        let total: usize = parts.iter().map(Vec::len).sum();
        if total != 0 {
            let base_len = instructions.len();
            instructions.reserve(total);
            let copied = scope(|s| {
                let mut spare = &mut instructions.spare_capacity_mut()[..total];
                let mut handles = Vec::with_capacity(parts.len());
                let mut spawn_failed = false;
                for part in &parts {
                    let (dst, rest) = spare.split_at_mut(part.len());
                    spare = rest;
                    if !part.is_empty() {
                        if let Ok(handle) = Builder::new().spawn_scoped(s, move || {
                            let _ = dst.write_copy_of_slice(part.as_slice());
                        }) {
                            handles.push(handle);
                        } else {
                            spawn_failed = true;
                            break;
                        }
                    }
                }
                let mut panicked = false;
                for handle in handles {
                    if handle.join().is_err() {
                        panicked = true;
                    }
                }
                if panicked {
                    Err(ProgramError::MalformedImage(
                        "instruction decode copy worker panicked",
                    ))
                } else {
                    Ok(!spawn_failed)
                }
            })?;
            if copied {
                // SAFETY: every scoped copy completed and initialized `base_len..base_len + total`.
                unsafe {
                    instructions.set_len(base_len + total);
                }
            } else {
                for part in parts {
                    instructions.extend(part);
                }
            }
        }
        return Ok(());
    }
    let mut offset = 0;
    while offset < raw_data.len() {
        let address = section_address + offset as u64;
        if !address.is_multiple_of(2) {
            return Err(PreprocessingError::InvalidBytecodeAddress(address as usize).into());
        }
        let Some(&[b0, b1]) = raw_data.get(offset..offset + 2) else {
            return Err(ProgramError::MalformedImage(
                "truncated instruction halfword",
            ));
        };

        let first_halfword = u16::from_le_bytes([b0, b1]);
        if (first_halfword & 0b11) != 0b11 {
            if first_halfword != 0 {
                let word = uncompress_rv64_instruction(first_halfword);
                let instruction = decode_instruction(word, address, true, profile)?;
                instructions.push(instruction);
            }
            offset += 2;
            continue;
        }

        let end = offset + INSTRUCTION_BYTES as usize;
        let Some(&[b0, b1, b2, b3]) = raw_data.get(offset..end) else {
            return Err(ProgramError::MalformedImage(
                "truncated RV64 instruction word",
            ));
        };

        let word = u32::from_le_bytes([b0, b1, b2, b3]);
        let instruction = decode_instruction(word, address, false, profile)?;
        instructions.push(instruction);
        offset = end;
    }

    Ok(())
}

fn decode_data_holes_parallel<F>(
    slots: &[[u8; INSTRUCTION_BYTES as usize]],
    base_address: u64,
    workers: usize,
    decode_word: F,
) -> Result<Vec<Vec<SourceInstruction>>, ProgramError>
where
    F: Fn(u32, u64) -> Result<SourceInstruction, ProgramError> + Sync,
{
    decode_data_holes_with_spawn(slots, base_address, workers, decode_word, |_| true)
}

fn decode_data_holes_with_spawn<F, A>(
    slots: &[[u8; INSTRUCTION_BYTES as usize]],
    base_address: u64,
    workers: usize,
    decode_word: F,
    allow_spawn: A,
) -> Result<Vec<Vec<SourceInstruction>>, ProgramError>
where
    F: Fn(u32, u64) -> Result<SourceInstruction, ProgramError> + Sync,
    A: Fn(usize) -> bool,
{
    if slots.is_empty() {
        return Ok(Vec::new());
    }
    let chunk_slots = slots.len().div_ceil(workers.max(1));
    let decode_word = &decode_word;
    let decode_chunk = |start_slot: usize, chunk: &[[u8; INSTRUCTION_BYTES as usize]]| {
        let mut out = Vec::with_capacity(chunk.len());
        for (offset, &[b0, b1, b2, b3]) in chunk.iter().enumerate() {
            let word = u32::from_le_bytes([b0, b1, b2, b3]);
            let address = base_address + (start_slot + offset) as u64 * INSTRUCTION_BYTES;
            if let Ok(instruction) = decode_word(word, address) {
                out.push(instruction);
            }
        }
        out
    };
    let decode_chunk = &decode_chunk;
    scope(|s| {
        enum ChunkOutcome<'scope> {
            Spawned(ScopedJoinHandle<'scope, Vec<SourceInstruction>>),
            Inline(Result<Vec<SourceInstruction>, ()>),
        }
        let mut outcomes = Vec::with_capacity(workers.max(1));
        for (chunk_idx, chunk) in slots.chunks(chunk_slots).enumerate() {
            let start_slot = chunk_idx * chunk_slots;
            let spawned = allow_spawn(chunk_idx)
                .then(|| Builder::new().spawn_scoped(s, move || decode_chunk(start_slot, chunk)))
                .and_then(Result::ok);
            if let Some(handle) = spawned {
                outcomes.push(ChunkOutcome::Spawned(handle));
            } else {
                let inline = catch_unwind(AssertUnwindSafe(|| decode_chunk(start_slot, chunk)))
                    .map_err(|_| ());
                outcomes.push(ChunkOutcome::Inline(inline));
            }
        }
        let mut parts = Vec::with_capacity(outcomes.len());
        let mut panicked = false;
        for outcome in outcomes {
            let joined = match outcome {
                ChunkOutcome::Spawned(handle) => handle.join().map_err(|_| ()),
                ChunkOutcome::Inline(result) => result,
            };
            if let Ok(part) = joined {
                if !panicked {
                    parts.push(part);
                }
            } else {
                panicked = true;
            }
        }
        if panicked {
            Err(ProgramError::MalformedImage("ELF decode worker panicked"))
        } else {
            Ok(parts)
        }
    })
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    reason = "fixture decoding failures should fail tests loudly"
)]
mod tests;
