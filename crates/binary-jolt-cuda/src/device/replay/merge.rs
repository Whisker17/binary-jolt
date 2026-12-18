//! Unified single-store destination word merge cutting verifier [`Rect`]
//! placements at sheet and 64-bit word edges, rejecting overlaps, gaps,
//! duplicate writers, and truncation before any scatter runs. Every `(row, word)`
//! across the full committed destination receives an explicit single-store write
//! so reused device storage never retains stale words.

use std::collections::BTreeMap;
use std::mem::size_of;

use binary_jolt_arith::family::segments::{Placement, Rect};
use binary_jolt_arith::{Layout, ROW_WORDS, SHEET_COLUMNS};
use thiserror::Error;

use crate::device::DeviceCopy;

pub const MERGE_FAILURE_BIT: u32 = 1 << 13;

/// Source of bits merged into a committed [`BitsRow`](binary_jolt_arith::BitsRow) word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentSource {
    /// Copy bits directly from the native trace sheet word at the same row.
    NativeWord,
    /// Read `bit_width` bits per row starting at `word_offset`, `bit_offset`,
    /// stepping by `stride_words` per local row in the family word buffer.
    FamilyWords {
        word_offset: u64,
        bit_offset: u32,
        stride_words: u32,
    },
    /// Fill with constant dummy bits from `word` starting at `bit_offset`.
    DummyConstant { word: u64, bit_offset: u32 },
}

/// Expected native trace suffix across `[active_rows, sheet_rows)` on each trace sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeSuffix {
    /// Full-length cut (`active_rows == sheet_rows`) or native rows carry the entire sheet.
    FullNative,
    /// Short nonterminal cut whose native suffix `[active_rows, sheet_rows)` carries
    /// the canonical PAD bytecode indicators (`Layout::write_bytecode_index_in_sheet`).
    CanonicalPad { pad_index: u64 },
}

/// Computes the canonical native PAD row words on `sheet` for `pad_index` using
/// `binary-jolt-arith`'s `Layout::write_bytecode_index_in_sheet`.
pub fn canonical_pad_words(
    layout: &Layout,
    sheet: usize,
    pad_index: u64,
) -> Result<[u64; ROW_WORDS], MergePlanError> {
    let mut row = [0u64; ROW_WORDS];
    layout
        .write_bytecode_index_in_sheet(&mut row, pad_index, sheet)
        .map_err(|_| MergePlanError::OutOfBounds { owner: "pad_index" })?;
    Ok(row)
}

/// High-level placement contribution backed by a verifier [`Rect`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacementSegment {
    pub owner: &'static str,
    pub rect: Rect,
    pub source: SegmentSource,
}

/// Compiled word-aligned bit-slice segment matching `x_ingress::WordSegment`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WordSegment {
    pub dest_row_start: u64,
    pub dest_row_count: u64,
    pub dest_word: u32,
    pub dest_bit_offset: u32,
    pub bit_width: u32,
    pub source_kind: u32,
    pub source_word_offset: u64,
    pub source_bit_offset: u32,
    pub source_stride_words: u32,
}

const _: () = assert!(size_of::<WordSegment>() == 48);
// SAFETY: plain u64/u32 fields with no implicit padding.
unsafe impl DeviceCopy for WordSegment {}

/// Device launch descriptor matching `x_ingress::MergeLaunch`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MergeLaunch {
    pub segments: u64,
    pub group_offsets: u64,
    pub dest_rows: u64,
    pub native_rows: u64,
    pub family_words: u64,
    pub failure_latch: u64,
    pub segment_count: u64,
    pub group_count: u64,
    pub dest_row_count: u64,
    pub native_row_count: u64,
    pub family_word_len: u64,
    pub failure_bit: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<MergeLaunch>() == 96);

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum MergePlanError {
    #[error("invalid sheet geometry (log_t={log_t}, sheets={sheets})")]
    Geometry { log_t: u32, sheets: u32 },
    #[error("placement segment {owner} exceeds committed table bounds")]
    OutOfBounds { owner: &'static str },
    #[error("placement segment {owner} truncates its source buffer")]
    Truncation { owner: &'static str },
    #[error("overlapping or duplicate writers for row range {row_start}..{row_end} word {word}")]
    Overlap {
        row_start: u64,
        row_end: u64,
        word: u32,
    },
    #[error(
        "uncovered bit gap in row range {row_start}..{row_end} word {word} (mask {covered:#018x})"
    )]
    Gap {
        row_start: u64,
        row_end: u64,
        word: u32,
        covered: u64,
    },
    #[error("merge kernel latched failure flags {flags:#x}")]
    KernelFlags { flags: u32 },
}

/// Compiled single-store destination word merge schedule covering every
/// `(row, word)` in `[0, total_rows) × [0, ROW_WORDS)`. Fields are private so
/// validated descriptors cannot be mutated before FFI submission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementMergePlan {
    total_rows: u64,
    required_native_rows: u64,
    required_family_words: u64,
    has_contributions: bool,
    full_word_coverage: bool,
    segments: Vec<WordSegment>,
    group_offsets: Vec<u32>,
    max_group_rows: u32,
}

fn bit_mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

fn native_column_masks(layout: &Layout, log_t: usize) -> Vec<[u64; ROW_WORDS]> {
    let sheet_rows = 1u64 << log_t;
    let native_sheets = 1usize << layout.log_sheets();
    let mut masks = vec![[u64::MAX; ROW_WORDS]; native_sheets];
    for spare in Placement::spare(layout, log_t) {
        let sheet = (spare.row / sheet_rows) as usize;
        if sheet >= native_sheets {
            continue;
        }
        let col_end = spare.column + (1usize << spare.log_columns);
        let mut cur = spare.column;
        while cur < col_end {
            let word = cur / 64;
            let next = col_end.min((word + 1) * 64);
            let bits = (next - cur) as u32;
            masks[sheet][word] &= !(bit_mask(bits) << ((cur % 64) as u32));
            cur = next;
        }
    }
    masks
}

fn push_mask_segments(
    out: &mut Vec<PlacementSegment>,
    owner: &'static str,
    row: u64,
    log_rows: u32,
    word: usize,
    mut rem: u64,
    source_for_bit: impl Fn(u32) -> SegmentSource,
) {
    while rem != 0 {
        let b = rem.trailing_zeros();
        let run_len = (rem >> b).trailing_ones();
        let max_align = if b == 0 {
            64
        } else {
            1u32 << b.trailing_zeros()
        };
        let width = max_align.min(1u32 << run_len.ilog2());
        out.push(PlacementSegment {
            owner,
            rect: Rect {
                column: word * 64 + b as usize,
                row,
                log_columns: width.ilog2(),
                log_rows,
            },
            source: source_for_bit(b),
        });
        rem &= !(bit_mask(width) << b);
    }
}

fn push_row_span_segments(
    out: &mut Vec<PlacementSegment>,
    owner: &'static str,
    mut cur_row: u64,
    row_end: u64,
    align_cap: u64,
    masks: &[u64; ROW_WORDS],
    source_for: impl Fn(usize, u32) -> SegmentSource,
) {
    while cur_row < row_end {
        let rem_rows = row_end - cur_row;
        let align_rows = if cur_row == 0 {
            align_cap
        } else {
            1u64 << cur_row.trailing_zeros()
        };
        let step = align_rows.min(1u64 << rem_rows.ilog2());
        let log_rows = step.ilog2();
        for (word, &mask) in masks.iter().enumerate() {
            push_mask_segments(out, owner, cur_row, log_rows, word, mask, |b| {
                source_for(word, b)
            });
        }
        cur_row += step;
    }
}

impl PlacementMergePlan {
    /// Cuts `contributions` at sheet boundaries (`2^log_t`) and 64-bit word
    /// edges, validating disjoint writers, native row bounds, and family word
    /// bounds. Untouched `(row, word)` intervals emit explicit zero-fill segments
    /// so reused device storage never retains stale words.
    pub fn compile(
        log_t: u32,
        committed_sheets: u32,
        native_row_count: u64,
        family_word_len: u64,
        contributions: &[PlacementSegment],
        require_full_word_coverage: bool,
    ) -> Result<Self, MergePlanError> {
        if committed_sheets == 0 || !committed_sheets.is_power_of_two() || log_t > 26 {
            return Err(MergePlanError::Geometry {
                log_t,
                sheets: committed_sheets,
            });
        }
        let sheet_rows = 1u64.checked_shl(log_t).ok_or(MergePlanError::Geometry {
            log_t,
            sheets: committed_sheets,
        })?;
        let total_rows = sheet_rows.checked_mul(u64::from(committed_sheets)).ok_or(
            MergePlanError::Geometry {
                log_t,
                sheets: committed_sheets,
            },
        )?;
        if require_full_word_coverage && contributions.is_empty() {
            return Err(MergePlanError::Gap {
                row_start: 0,
                row_end: total_rows,
                word: 0,
                covered: 0,
            });
        }

        let mut required_native_rows = 0u64;
        let mut required_family_words = 0u64;
        let mut raw_pieces: Vec<(&'static str, WordSegment)> = Vec::new();
        for seg in contributions {
            let width = 1usize
                .checked_shl(seg.rect.log_columns)
                .ok_or(MergePlanError::OutOfBounds { owner: seg.owner })?;
            let height = 1u64
                .checked_shl(seg.rect.log_rows)
                .ok_or(MergePlanError::OutOfBounds { owner: seg.owner })?;
            let col_end = seg
                .rect
                .column
                .checked_add(width)
                .ok_or(MergePlanError::OutOfBounds { owner: seg.owner })?;
            let row_end = seg
                .rect
                .row
                .checked_add(height)
                .ok_or(MergePlanError::OutOfBounds { owner: seg.owner })?;
            if col_end > SHEET_COLUMNS || row_end > total_rows {
                return Err(MergePlanError::OutOfBounds { owner: seg.owner });
            }

            let mut cur_row = seg.rect.row;
            while cur_row < row_end {
                let sheet_end = ((cur_row / sheet_rows) + 1) * sheet_rows;
                let piece_row_end = row_end.min(sheet_end);
                let piece_rows = piece_row_end - cur_row;
                let row_delta = cur_row - seg.rect.row;

                let mut cur_col = seg.rect.column;
                while cur_col < col_end {
                    let word = (cur_col / 64) as u32;
                    let word_edge = ((cur_col / 64) + 1) * 64;
                    let piece_col_end = col_end.min(word_edge);
                    let piece_bits = (piece_col_end - cur_col) as u32;
                    let dest_bit_offset = (cur_col % 64) as u32;
                    let col_delta = (cur_col - seg.rect.column) as u32;

                    let (source_kind, source_word_offset, source_bit_offset, source_stride_words) =
                        match seg.source {
                            SegmentSource::NativeWord => {
                                if row_end > native_row_count {
                                    return Err(MergePlanError::Truncation { owner: seg.owner });
                                }
                                required_native_rows = required_native_rows.max(row_end);
                                (1u32, 0u64, dest_bit_offset, 0u32)
                            }
                            SegmentSource::FamilyWords {
                                word_offset,
                                bit_offset,
                                stride_words,
                            } => {
                                let total_bit = u64::from(bit_offset) + u64::from(col_delta);
                                let extra_words = total_bit / 64;
                                let eff_bit = (total_bit % 64) as u32;
                                let eff_word = word_offset
                                    .checked_add(extra_words)
                                    .and_then(|w| {
                                        row_delta
                                            .checked_mul(u64::from(stride_words))
                                            .and_then(|d| w.checked_add(d))
                                    })
                                    .ok_or(MergePlanError::Truncation { owner: seg.owner })?;
                                let last_row_offset = (piece_rows - 1)
                                    .checked_mul(u64::from(stride_words))
                                    .and_then(|d| eff_word.checked_add(d))
                                    .ok_or(MergePlanError::Truncation { owner: seg.owner })?;
                                let span_words = if eff_bit + piece_bits > 64 { 2 } else { 1 };
                                let needed_end = last_row_offset
                                    .checked_add(span_words)
                                    .ok_or(MergePlanError::Truncation { owner: seg.owner })?;
                                if needed_end > family_word_len {
                                    return Err(MergePlanError::Truncation { owner: seg.owner });
                                }
                                required_family_words = required_family_words.max(needed_end);
                                (2u32, eff_word, eff_bit, stride_words)
                            }
                            SegmentSource::DummyConstant { word, bit_offset } => {
                                if bit_offset.checked_add(piece_bits).is_none_or(|e| e > 64) {
                                    return Err(MergePlanError::Truncation { owner: seg.owner });
                                }
                                (3u32, word, bit_offset, 0u32)
                            }
                        };

                    raw_pieces.push((
                        seg.owner,
                        WordSegment {
                            dest_row_start: cur_row,
                            dest_row_count: piece_rows,
                            dest_word: word,
                            dest_bit_offset,
                            bit_width: piece_bits,
                            source_kind,
                            source_word_offset,
                            source_bit_offset,
                            source_stride_words,
                        },
                    ));
                    cur_col = piece_col_end;
                }
                cur_row = piece_row_end;
            }
        }

        // Partition every destination word across [0, total_rows) into elementary
        // disjoint row intervals so every (row, word) receives one explicit store.
        let mut by_word: [Vec<WordSegment>; ROW_WORDS] = Default::default();
        for (_, piece) in raw_pieces {
            by_word[piece.dest_word as usize].push(piece);
        }

        let mut segments = Vec::new();
        let mut group_offsets = vec![0u32];
        let mut max_group_rows = 0u32;
        let mut full_word_coverage = true;

        for (word_idx, word_pieces) in by_word.into_iter().enumerate() {
            let mut cuts = Vec::with_capacity(word_pieces.len() * 2 + 2);
            cuts.push(0);
            cuts.push(total_rows);
            for p in &word_pieces {
                cuts.push(p.dest_row_start);
                cuts.push(p.dest_row_start + p.dest_row_count);
            }
            cuts.sort_unstable();
            cuts.dedup();

            let mut intervals: BTreeMap<(u64, u64), Vec<WordSegment>> = BTreeMap::new();
            for span in cuts.windows(2) {
                let (lo, hi) = (span[0], span[1]);
                if lo >= hi {
                    continue;
                }
                let mut active = Vec::new();
                let mut covered = 0u64;
                for p in &word_pieces {
                    let p_end = p.dest_row_start + p.dest_row_count;
                    if p.dest_row_start <= lo && hi <= p_end {
                        let mask = bit_mask(p.bit_width) << p.dest_bit_offset;
                        if (covered & mask) != 0 {
                            return Err(MergePlanError::Overlap {
                                row_start: lo,
                                row_end: hi,
                                word: word_idx as u32,
                            });
                        }
                        covered |= mask;
                        let delta = lo - p.dest_row_start;
                        let adjusted_offset = if p.source_kind == 2 {
                            p.source_word_offset + delta * u64::from(p.source_stride_words)
                        } else {
                            p.source_word_offset
                        };
                        active.push(WordSegment {
                            dest_row_start: lo,
                            dest_row_count: hi - lo,
                            source_word_offset: adjusted_offset,
                            ..*p
                        });
                    }
                }
                if active.is_empty() {
                    // Explicit zero-fill overwrites any stale word in reused storage.
                    active.push(WordSegment {
                        dest_row_start: lo,
                        dest_row_count: hi - lo,
                        dest_word: word_idx as u32,
                        dest_bit_offset: 0,
                        bit_width: 64,
                        source_kind: 3,
                        source_word_offset: 0,
                        source_bit_offset: 0,
                        source_stride_words: 0,
                    });
                } else if covered != u64::MAX {
                    if require_full_word_coverage {
                        return Err(MergePlanError::Gap {
                            row_start: lo,
                            row_end: hi,
                            word: word_idx as u32,
                            covered,
                        });
                    }
                    full_word_coverage = false;
                }
                let _ = intervals.insert((lo, hi), active);
            }

            for ((lo, hi), active) in intervals {
                let rows = u32::try_from(hi - lo).map_err(|_| MergePlanError::Geometry {
                    log_t,
                    sheets: committed_sheets,
                })?;
                max_group_rows = max_group_rows.max(rows);
                segments.extend(active);
                let next_offset =
                    u32::try_from(segments.len()).map_err(|_| MergePlanError::Geometry {
                        log_t,
                        sheets: committed_sheets,
                    })?;
                group_offsets.push(next_offset);
            }
        }

        Ok(Self {
            total_rows,
            required_native_rows,
            required_family_words,
            has_contributions: !contributions.is_empty(),
            full_word_coverage,
            segments,
            group_offsets,
            max_group_rows,
        })
    }

    pub const fn total_rows(&self) -> u64 {
        self.total_rows
    }

    pub const fn required_native_rows(&self) -> u64 {
        self.required_native_rows
    }

    pub const fn required_family_words(&self) -> u64 {
        self.required_family_words
    }

    pub const fn covers_full_destination(&self) -> bool {
        self.full_word_coverage && self.has_contributions
    }

    /// Validates that every active native bit of `layout`, every padded native
    /// suffix bit per `suffix` (canonical PAD bytecode indicators on short
    /// nonterminal cuts, or `NativeWord` on full/terminal sheets), and every bit
    /// of every admitted family rectangle in `placement` is covered by the exact
    /// expected source kind and value.
    pub fn validate_admitted_placement(
        &self,
        layout: &Layout,
        placement: &Placement,
        active_rows: u64,
        suffix: NativeSuffix,
    ) -> Result<(), MergePlanError> {
        let log_sheets = placement.log_committed_sheets();
        let Some(log_t) = placement.log_rows().checked_sub(log_sheets) else {
            return Err(MergePlanError::OutOfBounds { owner: "dest" });
        };
        let sheet_rows = 1u64
            .checked_shl(log_t as u32)
            .ok_or(MergePlanError::OutOfBounds { owner: "dest" })?;
        let total_rows = sheet_rows
            .checked_mul(placement.committed_sheets())
            .ok_or(MergePlanError::OutOfBounds { owner: "dest" })?;
        if !self.covers_full_destination()
            || self.total_rows != total_rows
            || active_rows > sheet_rows
        {
            return Err(MergePlanError::OutOfBounds { owner: "dest" });
        }
        let native_sheets = 1usize << layout.log_sheets();
        let native_masks = native_column_masks(layout, log_t);
        for (sheet, masks) in native_masks.iter().enumerate().take(native_sheets) {
            let row_start = (sheet as u64) * sheet_rows;
            let active_end = row_start + active_rows;
            let sheet_end = row_start + sheet_rows;
            if active_rows > 0 {
                for (word, &mask) in masks.iter().enumerate() {
                    if mask != 0 {
                        self.check_rect_coverage(row_start, active_end, word as u32, mask, 1)?;
                    }
                }
            }
            if active_rows < sheet_rows {
                match suffix {
                    NativeSuffix::FullNative => {
                        for (word, &mask) in masks.iter().enumerate() {
                            if mask != 0 {
                                self.check_rect_coverage(
                                    active_end,
                                    sheet_end,
                                    word as u32,
                                    mask,
                                    1,
                                )?;
                            }
                        }
                    }
                    NativeSuffix::CanonicalPad { pad_index } => {
                        let pad_words = canonical_pad_words(layout, sheet, pad_index)?;
                        for (word, &mask) in masks.iter().enumerate() {
                            if mask != 0 {
                                self.check_pad_suffix_coverage(
                                    active_end,
                                    sheet_end,
                                    word as u32,
                                    mask,
                                    pad_words[word],
                                )?;
                            }
                        }
                    }
                }
            }
        }
        for rect in placement.rects() {
            let width = 1usize
                .checked_shl(rect.log_columns)
                .ok_or(MergePlanError::OutOfBounds { owner: "family" })?;
            let height = 1u64
                .checked_shl(rect.log_rows)
                .ok_or(MergePlanError::OutOfBounds { owner: "family" })?;
            let col_end = rect
                .column
                .checked_add(width)
                .ok_or(MergePlanError::OutOfBounds { owner: "family" })?;
            let row_end = rect
                .row
                .checked_add(height)
                .ok_or(MergePlanError::OutOfBounds { owner: "family" })?;
            if col_end > SHEET_COLUMNS || row_end > total_rows {
                return Err(MergePlanError::OutOfBounds { owner: "family" });
            }
            let mut cur_col = rect.column;
            while cur_col < col_end {
                let word = (cur_col / 64) as u32;
                let next_col = col_end.min(((cur_col / 64) + 1) * 64);
                let bits = (next_col - cur_col) as u32;
                let mask = bit_mask(bits) << ((cur_col % 64) as u32);
                self.check_rect_coverage(rect.row, row_end, word, mask, 2)?;
                cur_col = next_col;
            }
        }
        Ok(())
    }

    /// Compiles a complete single-store merge plan directly from the admitted
    /// `(layout, placement)`, native suffix policy (emitting canonical PAD
    /// bytecode indicators across `[active_rows, sheet_rows)` on short
    /// nonterminal cuts), and per-rectangle `FamilyWords` sources, filling
    /// spare bits explicitly with zero constants and verifying exact coverage.
    pub fn compile_admitted_placement(
        layout: &Layout,
        placement: &Placement,
        active_rows: u64,
        suffix: NativeSuffix,
        native_row_count: u64,
        family_word_len: u64,
        family_sources: &[SegmentSource],
    ) -> Result<Self, MergePlanError> {
        let log_sheets = placement.log_committed_sheets();
        let log_t = placement
            .log_rows()
            .checked_sub(log_sheets)
            .ok_or(MergePlanError::OutOfBounds { owner: "dest" })?;
        let sheets =
            u32::try_from(placement.committed_sheets()).map_err(|_| MergePlanError::Geometry {
                log_t: log_t as u32,
                sheets: 0,
            })?;
        let sheet_rows = 1u64
            .checked_shl(log_t as u32)
            .ok_or(MergePlanError::Geometry {
                log_t: log_t as u32,
                sheets,
            })?;
        if active_rows > sheet_rows || family_sources.len() != placement.rects().len() {
            return Err(MergePlanError::OutOfBounds { owner: "placement" });
        }
        let mut contributions = Vec::new();
        let native_masks = native_column_masks(layout, log_t);
        for (sheet, masks) in native_masks.iter().enumerate() {
            let row_start = (sheet as u64) * sheet_rows;
            let active_end = row_start + active_rows;
            let sheet_end = row_start + sheet_rows;
            push_row_span_segments(
                &mut contributions,
                "native_active",
                row_start,
                active_end,
                sheet_rows,
                masks,
                |_, _| SegmentSource::NativeWord,
            );
            if active_rows < sheet_rows {
                match suffix {
                    NativeSuffix::FullNative => push_row_span_segments(
                        &mut contributions,
                        "native_suffix",
                        active_end,
                        sheet_end,
                        sheet_rows,
                        masks,
                        |_, _| SegmentSource::NativeWord,
                    ),
                    NativeSuffix::CanonicalPad { pad_index } => {
                        let pad_words = canonical_pad_words(layout, sheet, pad_index)?;
                        push_row_span_segments(
                            &mut contributions,
                            "native_pad",
                            active_end,
                            sheet_end,
                            sheet_rows,
                            masks,
                            |word, bit| SegmentSource::DummyConstant {
                                word: pad_words[word],
                                bit_offset: bit,
                            },
                        );
                    }
                }
            }
        }
        for (&rect, &source) in placement.rects().iter().zip(family_sources) {
            if !matches!(source, SegmentSource::FamilyWords { .. }) {
                return Err(MergePlanError::OutOfBounds { owner: "family" });
            }
            contributions.push(PlacementSegment {
                owner: "family_rect",
                rect,
                source,
            });
        }
        let total_rows = sheet_rows * u64::from(sheets);
        let mut fill_segments = Vec::new();
        for word in 0..ROW_WORDS {
            let word_lo = word * 64;
            let word_hi = word_lo + 64;
            let mut cuts = vec![0u64, total_rows];
            for seg in &contributions {
                let w = 1usize << seg.rect.log_columns;
                if seg.rect.column < word_hi && seg.rect.column + w > word_lo {
                    cuts.push(seg.rect.row);
                    cuts.push(seg.rect.row + (1u64 << seg.rect.log_rows));
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            for span in cuts.windows(2) {
                let (lo, hi) = (span[0], span[1]);
                if lo >= hi {
                    continue;
                }
                let mut covered = 0u64;
                for seg in &contributions {
                    let s_lo = seg.rect.row;
                    let s_hi = s_lo + (1u64 << seg.rect.log_rows);
                    if s_lo <= lo && hi <= s_hi {
                        let c_lo = seg.rect.column.max(word_lo);
                        let c_hi =
                            (seg.rect.column + (1usize << seg.rect.log_columns)).min(word_hi);
                        if c_lo < c_hi {
                            covered |= bit_mask((c_hi - c_lo) as u32) << ((c_lo - word_lo) as u32);
                        }
                    }
                }
                if covered != 0 && covered != u64::MAX {
                    let mut cur = lo;
                    while cur < hi {
                        let rem = hi - cur;
                        let align = if cur == 0 {
                            total_rows
                        } else {
                            1u64 << cur.trailing_zeros()
                        };
                        let step = align.min(1u64 << rem.ilog2());
                        push_mask_segments(
                            &mut fill_segments,
                            "spare_zero",
                            cur,
                            step.ilog2(),
                            word,
                            !covered,
                            |_| SegmentSource::DummyConstant {
                                word: 0,
                                bit_offset: 0,
                            },
                        );
                        cur += step;
                    }
                }
            }
        }
        contributions.extend(fill_segments);
        let plan = Self::compile(
            log_t as u32,
            sheets,
            native_row_count,
            family_word_len,
            &contributions,
            true,
        )?;
        plan.validate_admitted_placement(layout, placement, active_rows, suffix)?;
        Ok(plan)
    }

    fn check_pad_suffix_coverage(
        &self,
        row_start: u64,
        row_end: u64,
        word: u32,
        req_mask: u64,
        expected_pad_word: u64,
    ) -> Result<(), MergePlanError> {
        let mut cuts = vec![row_start, row_end];
        for seg in &self.segments {
            if seg.dest_word != word || seg.source_kind != 3 {
                continue;
            }
            let s_lo = seg.dest_row_start;
            let s_hi = s_lo + seg.dest_row_count;
            if s_lo < row_end && s_hi > row_start {
                cuts.push(s_lo.max(row_start));
                cuts.push(s_hi.min(row_end));
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        for span in cuts.windows(2) {
            let (lo, hi) = (span[0], span[1]);
            if lo >= hi {
                continue;
            }
            let mut valid = 0u64;
            for seg in &self.segments {
                if seg.dest_word != word
                    || seg.source_kind != 3
                    || seg.dest_row_start > lo
                    || hi > seg.dest_row_start + seg.dest_row_count
                {
                    continue;
                }
                let seg_mask = bit_mask(seg.bit_width) << seg.dest_bit_offset;
                let emitted = ((seg.source_word_offset >> seg.source_bit_offset)
                    & bit_mask(seg.bit_width))
                    << seg.dest_bit_offset;
                let check = seg_mask & req_mask;
                if (emitted & check) == (expected_pad_word & check) {
                    valid |= seg_mask;
                }
            }
            if (valid & req_mask) != req_mask {
                return Err(MergePlanError::Gap {
                    row_start: lo,
                    row_end: hi,
                    word,
                    covered: valid,
                });
            }
        }
        Ok(())
    }

    fn check_rect_coverage(
        &self,
        row_start: u64,
        row_end: u64,
        word: u32,
        req_mask: u64,
        expected_kind: u32,
    ) -> Result<(), MergePlanError> {
        let mut cuts = vec![row_start, row_end];
        for seg in &self.segments {
            if seg.dest_word != word || seg.source_kind != expected_kind {
                continue;
            }
            let s_lo = seg.dest_row_start;
            let s_hi = s_lo + seg.dest_row_count;
            if s_lo < row_end && s_hi > row_start {
                cuts.push(s_lo.max(row_start));
                cuts.push(s_hi.min(row_end));
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        for span in cuts.windows(2) {
            let (lo, hi) = (span[0], span[1]);
            if lo >= hi {
                continue;
            }
            let mut covered = 0u64;
            for seg in &self.segments {
                if seg.dest_word == word
                    && seg.source_kind == expected_kind
                    && seg.dest_row_start <= lo
                    && hi <= seg.dest_row_start + seg.dest_row_count
                {
                    covered |= bit_mask(seg.bit_width) << seg.dest_bit_offset;
                }
            }
            if (covered & req_mask) != req_mask {
                return Err(MergePlanError::Gap {
                    row_start: lo,
                    row_end: hi,
                    word,
                    covered,
                });
            }
        }
        Ok(())
    }

    pub fn segments(&self) -> &[WordSegment] {
        &self.segments
    }

    pub fn group_offsets(&self) -> &[u32] {
        &self.group_offsets
    }

    pub const fn max_group_rows(&self) -> u32 {
        self.max_group_rows
    }

    pub fn group_count(&self) -> usize {
        self.group_offsets.len().saturating_sub(1)
    }

    /// Builds a checked [`MergeLaunch`] validating actual device buffer extents.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors the flat MergeLaunch pointer and extent table"
    )]
    pub fn build_launch(
        &self,
        segments_addr: u64,
        group_offsets_addr: u64,
        dest_rows_addr: u64,
        dest_row_count: u64,
        native_rows_addr: u64,
        native_row_count: u64,
        family_words_addr: u64,
        family_word_len: u64,
        failure_latch_addr: u64,
    ) -> Result<MergeLaunch, MergePlanError> {
        if dest_row_count != self.total_rows {
            return Err(MergePlanError::OutOfBounds { owner: "dest" });
        }
        if native_row_count < self.required_native_rows
            || (self.required_native_rows != 0 && native_rows_addr == 0)
        {
            return Err(MergePlanError::Truncation { owner: "native" });
        }
        if family_word_len < self.required_family_words
            || (self.required_family_words != 0 && family_words_addr == 0)
        {
            return Err(MergePlanError::Truncation { owner: "family" });
        }
        Ok(MergeLaunch {
            segments: segments_addr,
            group_offsets: group_offsets_addr,
            dest_rows: dest_rows_addr,
            native_rows: native_rows_addr,
            family_words: family_words_addr,
            failure_latch: failure_latch_addr,
            segment_count: self.segments.len() as u64,
            group_count: self.group_count() as u64,
            dest_row_count,
            native_row_count,
            family_word_len,
            failure_bit: MERGE_FAILURE_BIT,
            pad: 0,
        })
    }

    /// Runs the host-model merge into an existing `dest` buffer (allowing tests
    /// to prefill stale words and verify complete single-store coverage).
    #[cfg(feature = "test-utils")]
    pub fn run_host_into(
        &self,
        dest: &mut [[u64; ROW_WORDS]],
        native_rows: &[[u64; ROW_WORDS]],
        family_words: &[u64],
    ) -> Result<(), MergePlanError> {
        unsafe extern "C" {
            fn binary_jolt_merge_words_host(args: *const MergeLaunch);
        }
        let mut latch = 0u32;
        let launch = self.build_launch(
            self.segments.as_ptr() as u64,
            self.group_offsets.as_ptr() as u64,
            dest.as_mut_ptr() as u64,
            dest.len() as u64,
            if native_rows.is_empty() {
                0
            } else {
                native_rows.as_ptr() as u64
            },
            native_rows.len() as u64,
            if family_words.is_empty() {
                0
            } else {
                family_words.as_ptr() as u64
            },
            family_words.len() as u64,
            (&raw mut latch) as u64,
        )?;
        // SAFETY: all slices outlive the synchronous host-model call and match plan bounds.
        unsafe { binary_jolt_merge_words_host(&raw const launch) };
        if latch != 0 {
            return Err(MergePlanError::KernelFlags { flags: latch });
        }
        Ok(())
    }
}
