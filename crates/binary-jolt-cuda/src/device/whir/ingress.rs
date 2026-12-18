//! On-card expansion of native `BitsRow`s and sparse family-rectangle overlays
//! during trace ingress, using the last native tile as zero-extra-VRAM scratch.

#[cfg(feature = "cuda")]
use std::cell::Cell;
use std::mem::{size_of, size_of_val};
#[cfg(feature = "cuda")]
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "cuda")]
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
#[cfg(feature = "cuda")]
use std::thread::{self, Builder, JoinHandle};
#[cfg(feature = "cuda")]
use std::time::{Duration, Instant};

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::{BitsRow, Chunk, MAX_CHUNKS, SHEET_COLUMNS};
#[cfg(feature = "cuda")]
use binary_jolt_prover::continuation::CompactIngressSource;
use binary_jolt_prover::plane::CompactIngressInputs;
use binary_jolt_prover::prover::record_warm_teardown_fault;
#[cfg(feature = "cuda")]
use binary_jolt_prover::prover::{
    dispose_panic_payload, latch_warm_teardown, latch_warm_teardown_join,
};
use rayon::prelude::*;
#[cfg(feature = "cuda")]
use rayon::{ThreadPool, ThreadPoolBuilder};
#[cfg(feature = "cuda")]
use tracing::field::Empty;

use super::tile_rows_for;
#[cfg(feature = "cuda")]
use super::{rows_offset, ClaimedRows, FoldedWhirError};
#[cfg(all(feature = "test-utils", feature = "cuda"))]
use crate::device::ffi::vram;
#[cfg(feature = "cuda")]
use crate::device::ffi::{
    cuda_event_record, cuda_event_synchronize, cuda_memcpy_async, cuda_set_device,
    cuda_stream_synchronize, cuda_stream_wait_event, Handle, Status, MEMCPY_DEVICE_TO_DEVICE,
    MEMCPY_HOST_TO_DEVICE, SUCCESS,
};
#[cfg(feature = "cuda")]
use crate::device::plan::ALIGN;
#[cfg(feature = "cuda")]
use crate::device::telemetry;
#[cfg(feature = "cuda")]
use crate::device::{DeviceInner, GpuError, ProofContext};

const MAX_INGRESS_CHUNKS: usize = MAX_CHUNKS * 2;
/// Cap rows per family-rectangle overlay strip so launch grids stay modest.
const MAX_OVERLAY_STRIP_ROWS: usize = 1 << 22;
const HOST_COPY_CHUNK: usize = 1 << 20;
const PACK_BLOCK_ROWS: usize = 256;
const PACK_BLOCKS_PER_TASK: usize = 64;
const STAGED_PAYLOAD_ALIGN: usize = 256;
#[cfg(feature = "cuda")]
const _: () = assert!(STAGED_PAYLOAD_ALIGN as u64 == ALIGN);
#[cfg(feature = "cuda")]
const STAGING_PACK_THREADS: usize = 4;
#[cfg(feature = "cuda")]
const POST_REDUCE_STAGING_PACK_THREADS: usize = 8;
/// Chunk cap for paced staged H2D transfers while the preceding proof runs so
/// `staging.stream` yields the copy engine without starving small H2D copies.
#[cfg(feature = "cuda")]
const STAGING_STREAM_CHUNK_BYTES: usize = 8 << 20;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct IngressChunk {
    col_start: u16,
    digit_shift: u8,
    digit_mask: u8,
}

const _: () = assert!(size_of::<IngressChunk>() == 4);

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IngressExpandArgs {
    inc: u64,
    digits: u64,
    dst: u64,
    count: u64,
    chunks: [IngressChunk; MAX_INGRESS_CHUNKS],
    chunk_count: u8,
    sheet: u8,
    pos_shift: u8,
    keys_differ_shift: u8,
    should_branch_shift: u8,
    jalr_low_bit_shift: u8,
    pad: u16,
}

#[cfg(feature = "cuda")]
const _: () = assert!(size_of::<IngressExpandArgs>() == 136);

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IngressFillArgs {
    dst: u64,
    count: u64,
    row: [u64; 4],
}

#[cfg(feature = "cuda")]
const _: () = assert!(size_of::<IngressFillArgs>() == 48);

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IngressOverlayArgs {
    dst: u64,
    src: u64,
    count: u64,
    column: u32,
    width: u32,
}

#[cfg(feature = "cuda")]
const _: () = assert!(size_of::<IngressOverlayArgs>() == 32);

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IngressExpandPackedArgs {
    packed: u64,
    dst: u64,
    count: u64,
    chunks: [IngressChunk; MAX_INGRESS_CHUNKS],
    chunk_count: u8,
    sheet: u8,
    pos_shift: u8,
    keys_differ_shift: u8,
    should_branch_shift: u8,
    jalr_low_bit_shift: u8,
    ram_shift: u8,
    ram_bits: u8,
}

#[cfg(feature = "cuda")]
const _: () = assert!(size_of::<IngressExpandPackedArgs>() == 128);

#[cfg(feature = "cuda")]
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct IngressOverlaySparseArgs {
    dst: u64,
    packed: u64,
    count: u64,
    active_blocks: u32,
    word_mask: u32,
}

#[cfg(feature = "cuda")]
const _: () = assert!(size_of::<IngressOverlaySparseArgs>() == 32);

/// Per-sheet native `BitsRow` expansion parameters derived from a layout and
/// packed 64-bit digit field shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CompactBitsSpec {
    sheets: usize,
    chunks: [[IngressChunk; MAX_INGRESS_CHUNKS]; 2],
    chunk_counts: [u8; 2],
    pos_shift: u8,
    keys_differ_shift: u8,
    should_branch_shift: u8,
    jalr_low_bit_shift: u8,
    ram_shift: u8,
    ram_bits: u8,
    can_pack_digits: bool,
}

impl CompactBitsSpec {
    fn from_inputs(inputs: &CompactIngressInputs<'_>) -> Option<Self> {
        let log_sheets = inputs.layout.log_sheets();
        if log_sheets > 1 {
            return None;
        }
        let sheets = 1_usize << log_sheets;
        let mut chunks = [[IngressChunk::default(); MAX_INGRESS_CHUNKS]; 2];
        let mut counts = [0_usize; 2];
        let mut push_group = |start_shift: u8, group: &[Chunk]| -> Option<()> {
            let mut shift = usize::from(start_shift);
            for &chunk in group {
                let bits = usize::from(chunk.bits());
                if bits == 0 || bits > 6 || shift + bits > 64 {
                    return None;
                }
                let start = usize::from(chunk.start());
                let sheet = start / SHEET_COLUMNS;
                if sheet >= sheets || counts[sheet] >= MAX_INGRESS_CHUNKS {
                    return None;
                }
                let entry = IngressChunk {
                    col_start: (start % SHEET_COLUMNS) as u16,
                    digit_shift: shift as u8,
                    digit_mask: ((1_usize << bits) - 1) as u8,
                };
                chunks[sheet][counts[sheet]] = entry;
                counts[sheet] += 1;
                shift += bits;
            }
            Some(())
        };
        push_group(inputs.bytecode_shift, inputs.layout.bytecode_ra())?;
        push_group(inputs.ram_shift, inputs.layout.ram_ra())?;
        let ram_bits: usize = inputs
            .layout
            .ram_ra()
            .iter()
            .map(|c| usize::from(c.bits()))
            .sum();
        let ram_shift = usize::from(inputs.ram_shift);
        let mut can_pack_digits = ram_bits <= 32 && ram_shift + ram_bits <= 64;
        if can_pack_digits {
            let fits_non_ram = |start: usize, len: usize| -> bool {
                (start..start + len).all(|bit| {
                    if bit >= ram_shift && bit < ram_shift + ram_bits {
                        return false;
                    }
                    let mapped = if bit < ram_shift { bit } else { bit - ram_bits };
                    mapped < 32
                })
            };
            let bc_bits: usize = inputs
                .layout
                .bytecode_ra()
                .iter()
                .map(|c| usize::from(c.bits()))
                .sum();
            can_pack_digits = fits_non_ram(usize::from(inputs.bytecode_shift), bc_bits)
                && fits_non_ram(usize::from(inputs.pos_shift), 6)
                && fits_non_ram(usize::from(inputs.keys_differ_shift), 1)
                && fits_non_ram(usize::from(inputs.should_branch_shift), 1)
                && fits_non_ram(usize::from(inputs.jalr_low_bit_shift), 1);
        }
        Some(Self {
            sheets,
            chunks,
            chunk_counts: [counts[0] as u8, counts[1] as u8],
            pos_shift: inputs.pos_shift,
            keys_differ_shift: inputs.keys_differ_shift,
            should_branch_shift: inputs.should_branch_shift,
            jalr_low_bit_shift: inputs.jalr_low_bit_shift,
            ram_shift: inputs.ram_shift,
            ram_bits: ram_bits as u8,
            can_pack_digits,
        })
    }

    fn expand_row(&self, sheet: usize, inc: u64, digit: u64) -> BitsRow {
        let mut row = [0_u64; 4];
        if sheet == 0 {
            row[0] = inc;
            let pos = ((digit >> self.pos_shift) & 0x3f) as u32;
            let pos_lo = pos & 0x7;
            let pos_hi = pos >> 3;
            if (digit >> self.should_branch_shift) & 0x1 != 0 {
                row[1] |= 0x1;
            }
            if (digit >> self.jalr_low_bit_shift) & 0x1 != 0 {
                row[1] |= 0x1 << 1;
            }
            if pos_lo != 0 {
                row[1] |= 0x1_u64 << (pos_lo + 1);
            }
            if pos_hi != 0 {
                row[1] |= 0x1_u64 << (pos_hi + 8);
            }
            if (digit >> self.keys_differ_shift) & 0x1 != 0 {
                row[1] |= 0x1_u64 << 16;
            }
        }
        let count = usize::from(self.chunk_counts[sheet]);
        for &c in &self.chunks[sheet][..count] {
            let d = ((digit >> c.digit_shift) & u64::from(c.digit_mask)) as usize;
            if d != 0 {
                let col = usize::from(c.col_start) + d - 1;
                row[col >> 6] |= 0x1_u64 << (col & 0x3f);
            }
        }
        row
    }
}

fn valid_rects(rects: &[Rect], total_rows: usize) -> bool {
    rects.iter().all(|rect| {
        if rect.log_columns > 8 {
            return false;
        }
        let width = 1_usize << rect.log_columns;
        let Some(rect_rows) = 1_usize.checked_shl(rect.log_rows) else {
            return false;
        };
        let Ok(row_start) = usize::try_from(rect.row) else {
            return false;
        };
        rect.column < SHEET_COLUMNS
            && rect.column.is_multiple_of(width)
            && row_start
                .checked_add(rect_rows)
                .is_some_and(|end| end <= total_rows)
    })
}

/// Phase-2 strip range for `rect` excluding the sheet-0 scratch tile
/// `[scratch_start .. cycles)`. Because `rect` is dyadic, at most one
/// contiguous subrange remains outside `[scratch_start .. cycles)`.
fn phase2_rect_range(rect: &Rect, scratch_start: usize, cycles: usize) -> Option<(usize, usize)> {
    let start = usize::try_from(rect.row).ok()?;
    let end = start.checked_add(1_usize.checked_shl(rect.log_rows)?)?;
    if end <= scratch_start || start >= cycles {
        Some((start, end))
    } else if start < scratch_start {
        Some((start, scratch_start))
    } else {
        None
    }
}

fn rect_intersects_scratch(rect: &Rect, scratch_start: usize, cycles: usize) -> bool {
    let Ok(start) = usize::try_from(rect.row) else {
        return true;
    };
    let Some(end) = 1_usize
        .checked_shl(rect.log_rows)
        .and_then(|len| start.checked_add(len))
    else {
        return true;
    };
    start < cycles && end > scratch_start
}

fn overlay_strip_capacity(width: usize, slot_bytes: usize) -> usize {
    let slot_words = slot_bytes / 8;
    if width <= 64 {
        let rows_per_word = 64 / width;
        let max_rows = slot_words
            .saturating_mul(rows_per_word)
            .min(MAX_OVERLAY_STRIP_ROWS);
        (max_rows / rows_per_word).max(1) * rows_per_word
    } else {
        let words_per_row = width / 64;
        (slot_words / words_per_row).max(1)
    }
}

fn overlay_packed_bytes(width: usize, count: usize) -> usize {
    if width <= 64 {
        let rows_per_word = 64 / width;
        count.div_ceil(rows_per_word) * 8
    } else {
        count * (width / 64) * 8
    }
}

/// Packs `strip` rows of `rect` into `dst` (little-endian `u64` words) and
/// reports whether any bit was non-zero.
fn pack_rect_strip(strip: &[BitsRow], rect: &Rect, dst: &mut [u8]) -> bool {
    const WORDS_PER_TASK: usize = 4096;
    let width = 1_usize << rect.log_columns;
    let nonzero = AtomicBool::new(false);
    if width <= 64 {
        let word_idx = rect.column / 64;
        let bit_off = rect.column % 64;
        let mask = u64::MAX >> (64 - width);
        let rows_per_word = 64 / width;
        let packed_words = strip.len().div_ceil(rows_per_word);
        let out = &mut dst[..packed_words * 8];
        out.par_chunks_mut(WORDS_PER_TASK * 8)
            .enumerate()
            .for_each(|(chunk_idx, bytes)| {
                let first_word = chunk_idx * WORDS_PER_TASK;
                let mut chunk_or = 0_u64;
                for (offset, slot) in bytes.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let w = first_word + offset;
                    let base = w * rows_per_word;
                    let end = (base + rows_per_word).min(strip.len());
                    let mut acc = 0_u64;
                    for (slot_i, row) in strip[base..end].iter().enumerate() {
                        let bits = (row[word_idx] >> bit_off) & mask;
                        acc |= bits << (slot_i * width);
                    }
                    chunk_or |= acc;
                    slot.copy_from_slice(&acc.to_le_bytes());
                }
                if chunk_or != 0 {
                    nonzero.store(true, Ordering::Relaxed);
                }
            });
    } else if width == 128 {
        let word_idx = rect.column / 64;
        let out = &mut dst[..strip.len() * 16];
        out.par_chunks_mut(WORDS_PER_TASK * 16)
            .zip(strip.par_chunks(WORDS_PER_TASK))
            .for_each(|(bytes, rows)| {
                let mut chunk_or = 0_u64;
                for (slot, row) in bytes.as_chunks_mut::<16>().0.iter_mut().zip(rows) {
                    let v0 = row[word_idx];
                    let v1 = row[word_idx + 1];
                    chunk_or |= v0 | v1;
                    slot[..8].copy_from_slice(&v0.to_le_bytes());
                    slot[8..16].copy_from_slice(&v1.to_le_bytes());
                }
                if chunk_or != 0 {
                    nonzero.store(true, Ordering::Relaxed);
                }
            });
    } else {
        let out = &mut dst[..strip.len() * 32];
        out.par_chunks_mut(WORDS_PER_TASK * 32)
            .zip(strip.par_chunks(WORDS_PER_TASK))
            .for_each(|(bytes, rows)| {
                let mut chunk_or = 0_u64;
                for (slot, row) in bytes.as_chunks_mut::<32>().0.iter_mut().zip(rows) {
                    chunk_or |= row[0] | row[1] | row[2] | row[3];
                    slot[..8].copy_from_slice(&row[0].to_le_bytes());
                    slot[8..16].copy_from_slice(&row[1].to_le_bytes());
                    slot[16..24].copy_from_slice(&row[2].to_le_bytes());
                    slot[24..32].copy_from_slice(&row[3].to_le_bytes());
                }
                if chunk_or != 0 {
                    nonzero.store(true, Ordering::Relaxed);
                }
            });
    }
    nonzero.load(Ordering::Relaxed)
}

#[inline]
fn pack_non_ram(digit: u64, ram_shift: u8, ram_bits: u8) -> u32 {
    let rs = u32::from(ram_shift);
    let rb = u32::from(ram_bits);
    let lo_mask = if rs == 0 { 0 } else { (1_u64 << rs) - 1 };
    let hi_shift = rs + rb;
    let hi = if hi_shift >= 64 {
        0
    } else {
        (digit >> hi_shift) << rs
    };
    ((digit & lo_mask) | hi) as u32
}

/// Packs `(inc, digits)` for a sheet-0 tile into 256-row zero-skip blocks.
/// Returns `Some(packed_bytes)` when strictly smaller than raw `count * 16` and
/// within `dst.len()`, else `None` so the caller falls back to raw transfer.
fn pack_native_tile(
    inc: &[u64],
    digits: &[u64],
    ram_shift: u8,
    ram_bits: u8,
    dst: &mut [u8],
) -> Option<usize> {
    let count = inc.len();
    if count == 0 || digits.len() != count {
        return None;
    }
    let num_blocks = count.div_ceil(PACK_BLOCK_ROWS);
    let ram_mask = if ram_bits == 32 {
        u64::from(u32::MAX)
    } else {
        (1_u64 << ram_bits) - 1
    };
    let mut block_words = vec![0_u32; num_blocks];
    block_words
        .par_chunks_mut(PACK_BLOCKS_PER_TASK)
        .enumerate()
        .for_each(|(task_idx, words_out)| {
            let b_start = task_idx * PACK_BLOCKS_PER_TASK;
            for (local_b, slot) in words_out.iter_mut().enumerate() {
                let start = (b_start + local_b) * PACK_BLOCK_ROWS;
                let rows = PACK_BLOCK_ROWS.min(count - start);
                let mut n_ram = 0_usize;
                let mut n_lo = 0_usize;
                let mut n_hi = 0_usize;
                for (&d, &v) in digits[start..start + rows]
                    .iter()
                    .zip(&inc[start..start + rows])
                {
                    if ((d >> ram_shift) & ram_mask) != 0 {
                        n_ram += 1;
                    }
                    if (v as u32) != 0 {
                        n_lo += 1;
                    }
                    if (v >> 32) != 0 {
                        n_hi += 1;
                    }
                }
                *slot = (rows + 24 + n_ram + n_lo + n_hi) as u32;
            }
        });
    let header_words = num_blocks + 1;
    let mut offsets = Vec::with_capacity(header_words);
    let mut cur = u32::try_from(header_words).ok()?;
    for &w in &block_words {
        offsets.push(cur);
        cur = cur.checked_add(w)?;
    }
    offsets.push(cur);
    let total_bytes = (cur as usize).checked_mul(4)?;
    if total_bytes >= count * 16 || total_bytes > dst.len() {
        return None;
    }
    let (hdr_bytes, mut body) = dst[..total_bytes].split_at_mut(header_words * 4);
    for (slot, &off) in hdr_bytes.as_chunks_mut::<4>().0.iter_mut().zip(&offsets) {
        slot.copy_from_slice(&off.to_le_bytes());
    }
    let num_tasks = num_blocks.div_ceil(PACK_BLOCKS_PER_TASK);
    let mut task_slices = Vec::with_capacity(num_tasks);
    for task_idx in 0..num_tasks {
        let b0 = task_idx * PACK_BLOCKS_PER_TASK;
        let b1 = (b0 + PACK_BLOCKS_PER_TASK).min(num_blocks);
        let bytes = ((offsets[b1] - offsets[b0]) as usize) * 4;
        let (head, tail) = body.split_at_mut(bytes);
        task_slices.push(head);
        body = tail;
    }
    task_slices
        .into_par_iter()
        .enumerate()
        .for_each(|(task_idx, mut slice)| {
            let b0 = task_idx * PACK_BLOCKS_PER_TASK;
            let b1 = (b0 + PACK_BLOCKS_PER_TASK).min(num_blocks);
            let mut ram_vals = [0_u32; PACK_BLOCK_ROWS];
            let mut lo_vals = [0_u32; PACK_BLOCK_ROWS];
            let mut hi_vals = [0_u32; PACK_BLOCK_ROWS];
            for (local_b, &blk_words) in block_words[b0..b1].iter().enumerate() {
                let start = (b0 + local_b) * PACK_BLOCK_ROWS;
                let rows = PACK_BLOCK_ROWS.min(count - start);
                let blk_bytes = (blk_words as usize) * 4;
                let (blk, rest) = slice.split_at_mut(blk_bytes);
                slice = rest;
                let words = blk.as_chunks_mut::<4>().0;
                let mut m_ram = [0_u32; 8];
                let mut m_lo = [0_u32; 8];
                let mut m_hi = [0_u32; 8];
                let mut n_ram = 0_usize;
                let mut n_lo = 0_usize;
                let mut n_hi = 0_usize;
                for (local, word) in words[..rows].iter_mut().enumerate() {
                    let i = start + local;
                    let d = digits[i];
                    word.copy_from_slice(&pack_non_ram(d, ram_shift, ram_bits).to_le_bytes());
                    let rv = ((d >> ram_shift) & ram_mask) as u32;
                    let warp = local >> 5;
                    let bit = 1_u32 << (local & 31);
                    if rv != 0 {
                        m_ram[warp] |= bit;
                        ram_vals[n_ram] = rv;
                        n_ram += 1;
                    }
                    let v = inc[i];
                    let lv = v as u32;
                    let hv = (v >> 32) as u32;
                    if lv != 0 {
                        m_lo[warp] |= bit;
                        lo_vals[n_lo] = lv;
                        n_lo += 1;
                    }
                    if hv != 0 {
                        m_hi[warp] |= bit;
                        hi_vals[n_hi] = hv;
                        n_hi += 1;
                    }
                }
                let mut at = rows;
                for &m in &m_ram {
                    words[at].copy_from_slice(&m.to_le_bytes());
                    at += 1;
                }
                for &m in &m_lo {
                    words[at].copy_from_slice(&m.to_le_bytes());
                    at += 1;
                }
                for &m in &m_hi {
                    words[at].copy_from_slice(&m.to_le_bytes());
                    at += 1;
                }
                for &rv in &ram_vals[..n_ram] {
                    words[at].copy_from_slice(&rv.to_le_bytes());
                    at += 1;
                }
                for &lv in &lo_vals[..n_lo] {
                    words[at].copy_from_slice(&lv.to_le_bytes());
                    at += 1;
                }
                for &hv in &hi_vals[..n_hi] {
                    words[at].copy_from_slice(&hv.to_le_bytes());
                    at += 1;
                }
            }
        });
    Some(total_bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OverlayPlan {
    NarrowRect {
        column: usize,
        log_columns: u32,
        start: usize,
        end: usize,
    },
    Masked {
        start: usize,
        end: usize,
        mask: [u64; 4],
    },
}

fn rect_word_mask(rect: &Rect) -> [u64; 4] {
    let width = 1_usize << rect.log_columns;
    let mut mask = [0_u64; 4];
    if width <= 64 {
        let word = rect.column / 64;
        let off = rect.column % 64;
        let m = u64::MAX >> (64 - width);
        mask[word] = m << off;
    } else if width == 128 {
        let word = rect.column / 64;
        mask[word] = u64::MAX;
        mask[word + 1] = u64::MAX;
    } else {
        mask = [u64::MAX; 4];
    }
    mask
}

/// Coalesces Phase-2 rectangles into disjoint row segments so co-located family
/// rectangles scan `host_rows` once instead of once per rectangle.
fn coalesce_phase2_segments(
    rects: &[Rect],
    scratch_start: usize,
    cycles: usize,
) -> Vec<OverlayPlan> {
    let mut active = Vec::with_capacity(rects.len());
    let mut pts = Vec::with_capacity(rects.len() * 2);
    for rect in rects {
        if let Some((r_start, r_end)) = phase2_rect_range(rect, scratch_start, cycles) {
            if r_start < r_end {
                active.push((r_start, r_end, *rect));
                pts.push(r_start);
                pts.push(r_end);
            }
        }
    }
    if pts.is_empty() {
        return Vec::new();
    }
    pts.sort_unstable();
    pts.dedup();
    let mut out: Vec<OverlayPlan> = Vec::new();
    for pair in pts.windows(2) {
        let a = pair[0];
        let b = pair[1];
        let mut count = 0_usize;
        let mut single = None;
        let mut mask = [0_u64; 4];
        for &(r_start, r_end, rect) in &active {
            if r_start <= a && b <= r_end {
                count += 1;
                single = Some(rect);
                let rm = rect_word_mask(&rect);
                for (dst, src) in mask.iter_mut().zip(rm) {
                    *dst |= src;
                }
            }
        }
        if count == 0 {
            continue;
        }
        let plan = match single {
            Some(rect) if count == 1 && rect.log_columns <= 4 => OverlayPlan::NarrowRect {
                column: rect.column,
                log_columns: rect.log_columns,
                start: a,
                end: b,
            },
            _ => OverlayPlan::Masked {
                start: a,
                end: b,
                mask,
            },
        };
        match (out.last_mut(), plan) {
            (
                Some(OverlayPlan::Masked {
                    end: prev_end,
                    mask: prev_mask,
                    ..
                }),
                OverlayPlan::Masked {
                    start,
                    end,
                    mask: next_mask,
                },
            ) if *prev_end == start && *prev_mask == next_mask => {
                *prev_end = end;
            }
            (
                Some(OverlayPlan::NarrowRect {
                    column: pc,
                    log_columns: pl,
                    end: prev_end,
                    ..
                }),
                OverlayPlan::NarrowRect {
                    column,
                    log_columns,
                    start,
                    end,
                },
            ) if *prev_end == start && *pc == column && *pl == log_columns => {
                *prev_end = end;
            }
            _ => out.push(plan),
        }
    }
    out
}

/// Packs a narrow (`width <= 16`) rect strip and trims leading/trailing all-zero
/// `u64` words so padded tails are neither DMA'd nor overlaid.
fn pack_narrow_rect_trimmed(
    strip: &[BitsRow],
    column: usize,
    log_columns: u32,
    dst: &mut [u8],
) -> Option<(usize, usize, usize)> {
    let rect = Rect {
        column,
        row: 0,
        log_columns,
        log_rows: 0,
    };
    let width = 1_usize << log_columns;
    let rows_per_word = 64 / width;
    let packed_words = strip.len().div_ceil(rows_per_word);
    if !pack_rect_strip(strip, &rect, dst) {
        return None;
    }
    let chunks = dst[..packed_words * 8].as_chunks::<8>().0;
    let first_w = chunks.iter().position(|c| *c != [0; 8])?;
    let last_w = chunks.iter().rposition(|c| *c != [0; 8])?;
    let trimmed_bytes = (last_w + 1 - first_w) * 8;
    if first_w != 0 {
        dst.copy_within(first_w * 8..(last_w + 1) * 8, 0);
    }
    let first_row = first_w * rows_per_word;
    let end_row = ((last_w + 1) * rows_per_word).min(strip.len());
    Some((first_row, end_row - first_row, trimmed_bytes))
}

fn active_word_indices(mask: [u64; 4]) -> (u32, [usize; 4], usize) {
    let mut word_mask = 0_u32;
    let mut words = [0_usize; 4];
    let mut k = 0_usize;
    for (w, &m) in mask.iter().enumerate() {
        if m != 0 {
            word_mask |= 1_u32 << w;
            words[k] = w;
            k += 1;
        }
    }
    (word_mask, words, k)
}

/// Counts per-256-row-block packed word sizes across `strip`, returning only
/// nonzero `(block_idx, words)` entries.
fn plan_sparse_overlay_window(
    strip: &[BitsRow],
    mask: [u64; 4],
    words: &[usize],
) -> Vec<(u32, u32)> {
    let count = strip.len();
    let num_blocks = count.div_ceil(PACK_BLOCK_ROWS);
    let k = words.len();
    let mut block_words = vec![0_u32; num_blocks];
    block_words
        .par_chunks_mut(PACK_BLOCKS_PER_TASK)
        .enumerate()
        .for_each(|(task_idx, out)| {
            let b0 = task_idx * PACK_BLOCKS_PER_TASK;
            for (local_b, slot) in out.iter_mut().enumerate() {
                let start = (b0 + local_b) * PACK_BLOCK_ROWS;
                let end = (start + PACK_BLOCK_ROWS).min(count);
                let mut nz = 0_usize;
                for row in &strip[start..end] {
                    for &w in words {
                        let v = row[w] & mask[w];
                        if (v as u32) != 0 {
                            nz += 1;
                        }
                        if (v >> 32) != 0 {
                            nz += 1;
                        }
                    }
                }
                if nz != 0 {
                    *slot = (1 + 16 * k + nz) as u32;
                }
            }
        });
    block_words
        .into_iter()
        .enumerate()
        .filter_map(|(b, w)| (w != 0).then_some((b as u32, w)))
        .collect()
}

/// Packs a batch of nonzero 256-row blocks into `dst` for `bjg_ingress_overlay_sparse`.
fn pack_sparse_overlay_batch(
    strip: &[BitsRow],
    mask: [u64; 4],
    words: &[usize],
    batch: &[(u32, u32)],
    dst: &mut [u8],
) -> usize {
    let count = strip.len();
    let k = words.len();
    let header_words = batch.len();
    let mut offsets = Vec::with_capacity(header_words + 1);
    let mut cur = header_words as u32;
    for &(_, w) in batch {
        offsets.push(cur);
        cur += w;
    }
    offsets.push(cur);
    let total_bytes = (cur as usize) * 4;
    let (hdr_bytes, mut body) = dst[..total_bytes].split_at_mut(header_words * 4);
    for (slot, &off) in hdr_bytes
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(&offsets[..header_words])
    {
        slot.copy_from_slice(&off.to_le_bytes());
    }
    let num_tasks = batch.len().div_ceil(PACK_BLOCKS_PER_TASK);
    let mut task_slices = Vec::with_capacity(num_tasks);
    for task_idx in 0..num_tasks {
        let i0 = task_idx * PACK_BLOCKS_PER_TASK;
        let i1 = (i0 + PACK_BLOCKS_PER_TASK).min(batch.len());
        let bytes = ((offsets[i1] - offsets[i0]) as usize) * 4;
        let (head, tail) = body.split_at_mut(bytes);
        task_slices.push(head);
        body = tail;
    }
    task_slices
        .into_par_iter()
        .enumerate()
        .for_each(|(task_idx, mut slice)| {
            let i0 = task_idx * PACK_BLOCKS_PER_TASK;
            let i1 = (i0 + PACK_BLOCKS_PER_TASK).min(batch.len());
            let mut lo_vals = [[0_u32; PACK_BLOCK_ROWS]; 4];
            let mut hi_vals = [[0_u32; PACK_BLOCK_ROWS]; 4];
            for &(block_idx, bw) in &batch[i0..i1] {
                let blk_bytes = (bw as usize) * 4;
                let (blk, rest) = slice.split_at_mut(blk_bytes);
                slice = rest;
                let out_w = blk.as_chunks_mut::<4>().0;
                out_w[0].copy_from_slice(&block_idx.to_le_bytes());
                let start = (block_idx as usize) * PACK_BLOCK_ROWS;
                let rows = PACK_BLOCK_ROWS.min(count - start);
                let mut m_lo = [[0_u32; 8]; 4];
                let mut m_hi = [[0_u32; 8]; 4];
                let mut n_lo = [0_usize; 4];
                let mut n_hi = [0_usize; 4];
                for local in 0..rows {
                    let row = &strip[start + local];
                    let warp = local >> 5;
                    let bit = 1_u32 << (local & 31);
                    for (j, &w) in words.iter().enumerate() {
                        let v = row[w] & mask[w];
                        let lv = v as u32;
                        let hv = (v >> 32) as u32;
                        if lv != 0 {
                            m_lo[j][warp] |= bit;
                            lo_vals[j][n_lo[j]] = lv;
                            n_lo[j] += 1;
                        }
                        if hv != 0 {
                            m_hi[j][warp] |= bit;
                            hi_vals[j][n_hi[j]] = hv;
                            n_hi[j] += 1;
                        }
                    }
                }
                let mut at = 1_usize;
                for ml in &m_lo[..k] {
                    for &m in ml {
                        out_w[at].copy_from_slice(&m.to_le_bytes());
                        at += 1;
                    }
                }
                for mh in &m_hi[..k] {
                    for &m in mh {
                        out_w[at].copy_from_slice(&m.to_le_bytes());
                        at += 1;
                    }
                }
                for j in 0..k {
                    for &lv in &lo_vals[j][..n_lo[j]] {
                        out_w[at].copy_from_slice(&lv.to_le_bytes());
                        at += 1;
                    }
                    for &hv in &hi_vals[j][..n_hi[j]] {
                        out_w[at].copy_from_slice(&hv.to_le_bytes());
                        at += 1;
                    }
                }
            }
        });
    total_bytes
}

fn copy_u64_slice_par(src: &[u64], dst: &mut [u8]) {
    let byte_len = size_of_val(src);
    // SAFETY: `u64` is plain data with no padding; reading its bytes is valid.
    let src_bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), byte_len) };
    dst.par_chunks_mut(HOST_COPY_CHUNK)
        .zip(src_bytes.par_chunks(HOST_COPY_CHUNK))
        .for_each(|(d, s)| d.copy_from_slice(s));
}

fn align_up_usize(value: usize, align: usize) -> Option<usize> {
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

fn reserve_top_down(
    top: &mut usize,
    floor: usize,
    actual_bytes: usize,
) -> Result<usize, StageAbort> {
    let padded = align_up_usize(actual_bytes, STAGED_PAYLOAD_ALIGN).ok_or(StageAbort::Failed(
        "staged ingress payload alignment overflow",
    ))?;
    let Some(dst) = top.checked_sub(padded) else {
        return Err(StageAbort::Failed(
            "staged ingress top-down reservation underflow",
        ));
    };
    if dst < floor {
        return Err(StageAbort::Failed(
            "staged ingress payload exceeded arena tail",
        ));
    }
    *top = dst;
    Ok(dst)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StageAbort {
    Cancelled,
    #[cfg(feature = "cuda")]
    Cuda,
    Failed(&'static str),
}

fn record_staging_worker_fault(strict_teardown: bool, reason: &'static str) {
    if strict_teardown {
        record_warm_teardown_fault(|| reason.to_owned());
    }
}

fn record_stage_abort(strict_teardown: bool, abort: StageAbort) {
    match abort {
        StageAbort::Cancelled => {}
        #[cfg(feature = "cuda")]
        StageAbort::Cuda => {}
        StageAbort::Failed(reason) => record_staging_worker_fault(strict_teardown, reason),
    }
}

#[derive(Clone, Debug)]
enum StagedIngressOp {
    Fill {
        dst_row: usize,
        count: usize,
        row: BitsRow,
    },
    ExpandPacked {
        dst_row: usize,
        count: usize,
        payload_offset: usize,
    },
    ExpandRaw {
        sheet: u8,
        dst_row: usize,
        count: usize,
        payload_offset: usize,
    },
    OverlayRect {
        dst_row: usize,
        count: usize,
        column: u32,
        width: u32,
        payload_offset: usize,
    },
    OverlaySparse {
        dst_row: usize,
        count: usize,
        active_blocks: u32,
        word_mask: u32,
        payload_offset: usize,
    },
    CopyTail {
        dst_row: usize,
        count: usize,
        payload_offset: usize,
    },
}

impl StagedIngressOp {
    fn payload_offset_mut(&mut self) -> Option<&mut usize> {
        match self {
            Self::Fill { .. } => None,
            Self::ExpandPacked { payload_offset, .. }
            | Self::ExpandRaw { payload_offset, .. }
            | Self::OverlayRect { payload_offset, .. }
            | Self::OverlaySparse { payload_offset, .. }
            | Self::CopyTail { payload_offset, .. } => Some(payload_offset),
        }
    }
}

fn rebase_op_offsets(ops: &mut [StagedIngressOp], base: usize) -> Option<()> {
    for op in ops {
        if let Some(off) = op.payload_offset_mut() {
            *off = off.checked_sub(base)?;
        }
    }
    Some(())
}

struct PackedIngressMeta {
    spec: CompactBitsSpec,
    total_rows: usize,
    cycles: usize,
    expand_end: usize,
    ops: Vec<StagedIngressOp>,
}

trait IngressPayloadSink {
    fn max_chunk_bytes(&self) -> usize;

    fn run_parallel<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        work()
    }

    fn write_op<M: Send>(
        &mut self,
        max_bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, StageAbort> + Send,
    ) -> Result<Option<(usize, M)>, StageAbort>;

    fn write_verbatim(&mut self, bytes: &[u8]) -> Result<usize, StageAbort>;
}

#[cfg(test)]
struct VecSink<'a> {
    buf: Vec<u8>,
    scratch: Vec<u8>,
    budget: usize,
    cancelled: Option<&'a AtomicBool>,
}

#[cfg(test)]
impl<'a> VecSink<'a> {
    fn new(
        budget: usize,
        chunk_bytes: usize,
        initial_cap: usize,
        cancelled: Option<&'a AtomicBool>,
    ) -> Self {
        Self {
            buf: Vec::with_capacity(initial_cap.min(budget)),
            scratch: vec![0_u8; chunk_bytes],
            budget,
            cancelled,
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    fn check_cancelled(&self) -> Result<(), StageAbort> {
        if self
            .cancelled
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
        {
            Err(StageAbort::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
impl IngressPayloadSink for VecSink<'_> {
    fn max_chunk_bytes(&self) -> usize {
        self.scratch.len()
    }

    fn write_op<M: Send>(
        &mut self,
        max_bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, StageAbort> + Send,
    ) -> Result<Option<(usize, M)>, StageAbort> {
        self.check_cancelled()?;
        if max_bytes == 0 || max_bytes > self.scratch.len() {
            return Err(StageAbort::Failed(
                "staged ingress chunk exceeded scratch capacity",
            ));
        }
        let Some((actual_bytes, meta)) = fill(&mut self.scratch[..max_bytes])? else {
            return Ok(None);
        };
        if actual_bytes == 0 {
            return Ok(None);
        }
        if actual_bytes > max_bytes {
            return Err(StageAbort::Failed(
                "staged ingress packed size exceeded chunk bound",
            ));
        }
        let aligned = align_up_usize(self.buf.len(), STAGED_PAYLOAD_ALIGN).ok_or(
            StageAbort::Failed("staged ingress payload alignment overflow"),
        )?;
        let end = aligned
            .checked_add(actual_bytes)
            .ok_or(StageAbort::Failed("staged ingress payload size overflow"))?;
        if end > self.budget {
            return Err(StageAbort::Failed("staged ingress payload exceeded budget"));
        }
        self.buf.resize(aligned, 0);
        self.buf.extend_from_slice(&self.scratch[..actual_bytes]);
        Ok(Some((aligned, meta)))
    }

    fn write_verbatim(&mut self, bytes: &[u8]) -> Result<usize, StageAbort> {
        self.check_cancelled()?;
        let aligned = align_up_usize(self.buf.len(), STAGED_PAYLOAD_ALIGN).ok_or(
            StageAbort::Failed("staged ingress payload alignment overflow"),
        )?;
        let end = aligned
            .checked_add(bytes.len())
            .ok_or(StageAbort::Failed("staged ingress payload size overflow"))?;
        if end > self.budget {
            return Err(StageAbort::Failed("staged ingress payload exceeded budget"));
        }
        self.buf.resize(aligned, 0);
        self.buf.extend_from_slice(bytes);
        Ok(aligned)
    }
}

fn pack_compact_ingress_into<S: IngressPayloadSink>(
    host_rows: &[BitsRow],
    compact: &CompactIngressInputs<'_>,
    rects: &[Rect],
    upload_bytes: usize,
    sink: &mut S,
) -> Result<Option<PackedIngressMeta>, StageAbort> {
    let total_rows = host_rows.len();
    let cycles = compact.inc.len();
    if compact.digits.len() != cycles || !total_rows.is_multiple_of(cycles) {
        return Ok(None);
    }
    let Some(spec) = CompactBitsSpec::from_inputs(compact) else {
        return Ok(None);
    };
    let Some(native_rows) = spec.sheets.checked_mul(cycles) else {
        return Ok(None);
    };
    if total_rows < native_rows || !valid_rects(rects, total_rows) {
        return Ok(None);
    }
    let max_slot = upload_bytes.min(sink.max_chunk_bytes());
    let Some(tile_rows) = tile_rows_for(cycles, max_slot) else {
        return Ok(None);
    };
    let scratch_start = cycles - tile_rows;
    let slot_bytes = tile_rows * 16;
    let expand_end = compact
        .constant_tail
        .filter(|&tail| tail < cycles)
        .unwrap_or(cycles);

    let mut ops = Vec::new();

    if total_rows > native_rows {
        ops.push(StagedIngressOp::Fill {
            dst_row: native_rows,
            count: total_rows - native_rows,
            row: [0; 4],
        });
    }

    for sheet in 0..spec.sheets {
        let sheet_limit = if sheet == 0 { scratch_start } else { cycles };
        let active = expand_end.min(sheet_limit);
        let mut row = 0;
        while row < active {
            let count = tile_rows.min(active - row);
            let dst_row = sheet * cycles + row;
            let inc_slice = &compact.inc[row..row + count];
            let digit_slice = &compact.digits[row..row + count];
            if sheet == 0 && spec.can_pack_digits {
                if let Some((payload_offset, packed)) = sink.write_op(slot_bytes, |slot| {
                    if let Some(packed_bytes) = pack_native_tile(
                        inc_slice,
                        digit_slice,
                        spec.ram_shift,
                        spec.ram_bits,
                        slot,
                    ) {
                        return Ok(Some((packed_bytes, true)));
                    }
                    let raw_bytes = count * 16;
                    let (inc_dst, digit_dst) = slot[..raw_bytes].split_at_mut(count * 8);
                    copy_u64_slice_par(inc_slice, inc_dst);
                    copy_u64_slice_par(digit_slice, digit_dst);
                    Ok(Some((raw_bytes, false)))
                })? {
                    if packed {
                        ops.push(StagedIngressOp::ExpandPacked {
                            dst_row,
                            count,
                            payload_offset,
                        });
                    } else {
                        ops.push(StagedIngressOp::ExpandRaw {
                            sheet: 0,
                            dst_row,
                            count,
                            payload_offset,
                        });
                    }
                }
            } else {
                let bytes = if sheet == 0 { count * 16 } else { count * 8 };
                if let Some((payload_offset, ())) = sink.write_op(bytes, |slot| {
                    if sheet == 0 {
                        let (inc_dst, digit_dst) = slot.split_at_mut(count * 8);
                        copy_u64_slice_par(inc_slice, inc_dst);
                        copy_u64_slice_par(digit_slice, digit_dst);
                    } else {
                        copy_u64_slice_par(digit_slice, slot);
                    }
                    Ok(Some((bytes, ())))
                })? {
                    ops.push(StagedIngressOp::ExpandRaw {
                        sheet: sheet as u8,
                        dst_row,
                        count,
                        payload_offset,
                    });
                }
            }
            row += count;
        }
        if expand_end < sheet_limit {
            let pad_row =
                spec.expand_row(sheet, compact.inc[expand_end], compact.digits[expand_end]);
            ops.push(StagedIngressOp::Fill {
                dst_row: sheet * cycles + expand_end,
                count: sheet_limit - expand_end,
                row: pad_row,
            });
        }
    }

    for plan in coalesce_phase2_segments(rects, scratch_start, cycles) {
        match plan {
            OverlayPlan::NarrowRect {
                column,
                log_columns,
                start,
                end,
            } => {
                let width = 1_usize << log_columns;
                let max_strip = overlay_strip_capacity(width, slot_bytes);
                let mut cur = start;
                while cur < end {
                    let count = max_strip.min(end - cur);
                    let bytes = overlay_packed_bytes(width, count);
                    let strip = &host_rows[cur..cur + count];
                    if let Some((payload_offset, (first_row, trimmed_count))) =
                        sink.write_op(bytes, |slot| {
                            Ok(
                                pack_narrow_rect_trimmed(strip, column, log_columns, slot).map(
                                    |(first_row, trimmed_count, trimmed_bytes)| {
                                        (trimmed_bytes, (first_row, trimmed_count))
                                    },
                                ),
                            )
                        })?
                    {
                        ops.push(StagedIngressOp::OverlayRect {
                            dst_row: cur + first_row,
                            count: trimmed_count,
                            column: column as u32,
                            width: width as u32,
                            payload_offset,
                        });
                    }
                    cur += count;
                }
            }
            OverlayPlan::Masked { start, end, mask } => {
                let (word_mask, words_arr, k) = active_word_indices(mask);
                let words = &words_arr[..k];
                let slot_words = slot_bytes / 4;
                let mut cur = start;
                while cur < end {
                    let win = MAX_OVERLAY_STRIP_ROWS.min(end - cur);
                    let strip = &host_rows[cur..cur + win];
                    let active_blocks =
                        sink.run_parallel(|| plan_sparse_overlay_window(strip, mask, words));
                    let mut idx = 0;
                    while idx < active_blocks.len() {
                        let mut end_idx = idx;
                        let mut sum_words = 0_usize;
                        while end_idx < active_blocks.len() {
                            let next_words = sum_words + (active_blocks[end_idx].1 as usize) + 1;
                            if next_words > slot_words {
                                break;
                            }
                            sum_words = next_words;
                            end_idx += 1;
                        }
                        let batch = &active_blocks[idx..end_idx];
                        if let Some((payload_offset, n_blocks)) =
                            sink.write_op(slot_bytes, |slot| {
                                let bytes =
                                    pack_sparse_overlay_batch(strip, mask, words, batch, slot);
                                Ok(Some((bytes, batch.len() as u32)))
                            })?
                        {
                            ops.push(StagedIngressOp::OverlaySparse {
                                dst_row: cur,
                                count: win,
                                active_blocks: n_blocks,
                                word_mask,
                                payload_offset,
                            });
                        }
                        idx = end_idx;
                    }
                    cur += win;
                }
            }
        }
    }

    let scratch_has_family = rects
        .iter()
        .any(|rect| rect_intersects_scratch(rect, scratch_start, cycles));
    if expand_end <= scratch_start && !scratch_has_family {
        let pad_row = spec.expand_row(0, compact.inc[expand_end], compact.digits[expand_end]);
        ops.push(StagedIngressOp::Fill {
            dst_row: scratch_start,
            count: tile_rows,
            row: pad_row,
        });
    } else {
        let tail = &host_rows[scratch_start..cycles];
        let byte_len = size_of_val(tail);
        // SAFETY: `BitsRow = [u64; 4]` has no padding; viewing its bytes is valid.
        let tail_bytes =
            unsafe { std::slice::from_raw_parts(tail.as_ptr().cast::<u8>(), byte_len) };
        let payload_offset = sink.write_verbatim(tail_bytes)?;
        ops.push(StagedIngressOp::CopyTail {
            dst_row: scratch_start,
            count: tile_rows,
            payload_offset,
        });
    }

    Ok(Some(PackedIngressMeta {
        spec,
        total_rows,
        cycles,
        expand_end,
        ops,
    }))
}

/// Gate coordinating post-`REDUCE_CYCLES` entry into the arena tail and
/// uncontended full-rate completion for cross-chunk ingress staging.
#[cfg(feature = "cuda")]
#[derive(Debug, Default)]
pub(crate) struct ReduceGate {
    state: Mutex<ReduceGateState>,
    ready: Condvar,
    ready_flag: AtomicBool,
    cancelled: AtomicBool,
    host_quiet: AtomicBool,
    uncontended: AtomicBool,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ReduceGateState {
    #[default]
    Waiting,
    Ready,
    Cancelled,
}

#[cfg(feature = "cuda")]
impl ReduceGate {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn signal_ready(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if *guard == ReduceGateState::Waiting {
            *guard = ReduceGateState::Ready;
            self.ready_flag.store(true, Ordering::Release);
            self.ready.notify_all();
        }
    }

    /// Marks the active cut past its host-heavy stages (entering card-bound
    /// `reduce.cycles`) so background packing may widen without hurting it.
    pub(crate) fn mark_host_quiet(&self) {
        self.host_quiet.store(true, Ordering::Release);
    }

    /// Marks the active cut's GPU work finished so background staging switches
    /// from paced transfers to full-rate uncontended transfers.
    pub(crate) fn mark_uncontended(&self) {
        self.uncontended.store(true, Ordering::Release);
    }

    /// Cancels only if `signal_ready` has not yet fired, preventing deadlock on
    /// a healthy cut that completes without invoking `reduce_cycles_stream`.
    pub(crate) fn cancel_if_waiting(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if *guard == ReduceGateState::Waiting {
            *guard = ReduceGateState::Cancelled;
            self.cancelled.store(true, Ordering::Release);
            self.ready.notify_all();
        }
    }

    /// Unconditionally cancels any waiting or in-progress staging transfer.
    pub(crate) fn cancel(&self) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = ReduceGateState::Cancelled;
        self.cancelled.store(true, Ordering::Release);
        self.ready.notify_all();
    }

    fn wait_ready(&self) -> bool {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        while *guard == ReduceGateState::Waiting {
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *guard == ReduceGateState::Ready
    }

    fn is_ready(&self) -> bool {
        self.ready_flag.load(Ordering::Acquire)
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn is_host_quiet(&self) -> bool {
        self.host_quiet.load(Ordering::Acquire)
    }

    fn is_uncontended(&self) -> bool {
        self.uncontended.load(Ordering::Acquire)
    }
}

/// Compact ingress payload already staged in the dead tail of the working
/// arena for the next chunk cut.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(crate) struct StagedIngress {
    arena_addr: usize,
    arena_generation: u64,
    stage_offset: usize,
    stage_len: usize,
    h2d_bytes: u64,
    rows: Weak<[BitsRow]>,
    total_rows: usize,
    cycles: usize,
    expand_end: usize,
    spec: CompactBitsSpec,
    rects: Vec<Rect>,
    ops: Vec<StagedIngressOp>,
}

#[cfg(feature = "cuda")]
const STAGED_INGRESS_PANIC: &str = "staged ingress worker panicked";

/// In-flight background staging worker for the next chunk's compact ingress.
/// Joining or dropping always waits for the worker to exit so neither the
/// witness nor the device handle outlives the request.
#[cfg(feature = "cuda")]
#[derive(Debug)]
pub(crate) struct PendingIngress {
    gate: Arc<ReduceGate>,
    worker: Option<JoinHandle<Option<StagedIngress>>>,
    strict_teardown: bool,
}

#[cfg(feature = "cuda")]
impl PendingIngress {
    pub(crate) fn join(mut self) -> Result<Option<StagedIngress>, &'static str> {
        let Some(handle) = self.worker.take() else {
            return Ok(None);
        };
        if !self.strict_teardown {
            return Ok(handle.join().ok().flatten());
        }
        let join_latch = latch_warm_teardown_join();
        match handle.join() {
            Ok(staged) => {
                if let Some(latch) = join_latch {
                    latch.release();
                }
                Ok(staged)
            }
            Err(payload) => {
                latch_warm_teardown(true);
                record_warm_teardown_fault(|| STAGED_INGRESS_PANIC.to_owned());
                dispose_panic_payload(payload);
                Err(STAGED_INGRESS_PANIC)
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for PendingIngress {
    fn drop(&mut self) {
        if let Some(handle) = self.worker.take() {
            self.gate.cancel();
            if !self.strict_teardown {
                let _ = handle.join();
                return;
            }
            let join_latch = if thread::panicking() {
                latch_warm_teardown(true);
                None
            } else {
                latch_warm_teardown_join()
            };
            match handle.join() {
                Ok(_) => {
                    if let Some(latch) = join_latch {
                        latch.release();
                    }
                }
                Err(payload) => {
                    latch_warm_teardown(true);
                    record_warm_teardown_fault(|| STAGED_INGRESS_PANIC.to_owned());
                    dispose_panic_payload(payload);
                }
            }
        }
    }
}

#[cfg(feature = "cuda")]
fn report_staging_cuda_status(
    strict_teardown: bool,
    teardown_faulted: &AtomicBool,
    op: &'static str,
    status: Status,
) -> bool {
    if status == SUCCESS {
        return true;
    }
    if strict_teardown {
        teardown_faulted.store(true, Ordering::Release);
        record_warm_teardown_fault(|| {
            format!(
                "staged ingress {op} failed: {}",
                GpuError::from_status(op, status)
            )
        });
    }
    false
}

#[cfg(feature = "cuda")]
fn check_staging_cuda_status(device: &DeviceInner, op: &'static str, status: Status) -> bool {
    report_staging_cuda_status(device.strict_teardown, &device.teardown_faulted, op, status)
}

#[cfg(feature = "cuda")]
fn drain_staging_abort(device: &DeviceInner) {
    // SAFETY: drain partial staging transfers before dropping `device`.
    let status = unsafe { cuda_stream_synchronize(device.staging.stream) };
    if device.strict_teardown {
        let _ = report_staging_cuda_status(
            true,
            &device.teardown_faulted,
            "cudaStreamSynchronize",
            status,
        );
    }
}

#[cfg(feature = "cuda")]
pub(crate) struct StagedIngressTarget {
    pub chunk: usize,
    pub device: Arc<DeviceInner>,
    pub plan_bytes: u64,
    pub open_high_water: u64,
    pub gate: Arc<ReduceGate>,
    pub prior_expand: Option<Arc<ReduceGate>>,
}

#[cfg(feature = "cuda")]
static STAGING_PACK_POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

#[cfg(feature = "cuda")]
static POST_REDUCE_STAGING_PACK_POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();

#[cfg(feature = "cuda")]
fn build_pack_pool(threads: usize, prefix: &'static str) -> Option<ThreadPool> {
    let max_threads = rayon::current_num_threads().max(1);
    let count = threads.clamp(1, max_threads);
    ThreadPoolBuilder::new()
        .num_threads(count)
        .thread_name(move |idx| format!("{prefix}-{idx}"))
        .build()
        .ok()
}

#[cfg(feature = "cuda")]
fn staging_pack_pool() -> Option<&'static ThreadPool> {
    let init = || build_pack_pool(STAGING_PACK_THREADS, "bj-ingress-pack");
    STAGING_PACK_POOL.get_or_init(init).as_ref()
}

#[cfg(feature = "cuda")]
fn post_reduce_staging_pack_pool() -> Option<&'static ThreadPool> {
    POST_REDUCE_STAGING_PACK_POOL
        .get_or_init(|| {
            let cap = (rayon::current_num_threads() / 2)
                .clamp(STAGING_PACK_THREADS, POST_REDUCE_STAGING_PACK_THREADS);
            build_pack_pool(cap, "bj-ingress-drain")
        })
        .as_ref()
}

#[cfg(feature = "cuda")]
pub(crate) fn prime_staging_pack_pool() -> Result<(), &'static str> {
    if staging_pack_pool().is_some() && post_reduce_staging_pack_pool().is_some() {
        Ok(())
    } else {
        Err("failed to initialize CUDA staged ingress packing pool")
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn broadcast_staging_pack_pool<R: Send>(op: impl Fn() -> R + Sync) -> Vec<R> {
    let mut results = Vec::new();
    if let Some(pool) = STAGING_PACK_POOL.get().and_then(Option::as_ref) {
        results.extend(pool.broadcast(|_| op()));
    }
    if let Some(pool) = POST_REDUCE_STAGING_PACK_POOL.get().and_then(Option::as_ref) {
        results.extend(pool.broadcast(|_| op()));
    }
    results
}

#[cfg(feature = "cuda")]
fn run_pack<R: Send>(pool: &ThreadPool, gate: &ReduceGate, work: impl FnOnce() -> R + Send) -> R {
    if gate.is_uncontended() {
        work()
    } else {
        pool.install(work)
    }
}

#[cfg(feature = "cuda")]
struct StagingStreamEngine<'a> {
    device: &'a DeviceInner,
    gate: &'a ReduceGate,
    pool: &'a ThreadPool,
    unwind_armed: Option<&'a Cell<bool>>,
    slot_idx: usize,
    slot_in_flight: [bool; 2],
    h2d_bytes_paced: u64,
    h2d_bytes_uncontended: u64,
}

#[cfg(feature = "cuda")]
impl<'a> StagingStreamEngine<'a> {
    fn new(
        device: &'a DeviceInner,
        gate: &'a ReduceGate,
        pool: &'a ThreadPool,
        unwind_armed: Option<&'a Cell<bool>>,
    ) -> Self {
        Self {
            device,
            gate,
            pool,
            unwind_armed,
            slot_idx: 0,
            slot_in_flight: [false; 2],
            h2d_bytes_paced: 0,
            h2d_bytes_uncontended: 0,
        }
    }

    fn total_h2d_bytes(&self) -> u64 {
        self.h2d_bytes_paced
            .saturating_add(self.h2d_bytes_uncontended)
    }

    fn wait_slot(&mut self, slot: usize) -> Result<(), StageAbort> {
        if !self.slot_in_flight[slot] {
            return Ok(());
        }
        // SAFETY: `slots[slot].done` was recorded on `staging.stream` for this device.
        let status = unsafe { cuda_event_synchronize(self.device.staging.slots[slot].done) };
        if !check_staging_cuda_status(self.device, "cudaEventSynchronize", status) {
            return Err(StageAbort::Cuda);
        }
        self.slot_in_flight[slot] = false;
        Ok(())
    }

    fn fill_and_enqueue<M: Send>(
        &mut self,
        max_bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, StageAbort> + Send,
        reserve_dst: impl FnOnce(usize) -> Result<usize, StageAbort>,
    ) -> Result<Option<(usize, M)>, StageAbort> {
        if self.gate.is_cancelled() {
            return Err(StageAbort::Cancelled);
        }
        if max_bytes == 0 || max_bytes > self.device.staging.slot_bytes {
            return Err(StageAbort::Failed(
                "staged ingress chunk exceeded staging slot",
            ));
        }
        let s = self.slot_idx;
        self.wait_slot(s)?;
        // SAFETY: `wait_slot(s)` confirmed no DMA reads `slots[s].host`, only this
        // worker accesses `device.staging.slots`, and `max_bytes <= slot_bytes`.
        let host = unsafe {
            std::slice::from_raw_parts_mut(
                self.device.staging.slots[s].host.cast::<u8>(),
                max_bytes,
            )
        };
        let Some((actual_bytes, meta)) = run_pack(self.pool, self.gate, || fill(host))? else {
            return Ok(None);
        };
        if actual_bytes == 0 {
            return Ok(None);
        }
        if actual_bytes > max_bytes {
            return Err(StageAbort::Failed(
                "staged ingress packed size exceeded slot bound",
            ));
        }
        let arena_offset = reserve_dst(actual_bytes)?;
        self.enqueue_slot(s, arena_offset, actual_bytes)?;
        Ok(Some((arena_offset, meta)))
    }

    fn enqueue_slot(
        &mut self,
        slot: usize,
        arena_offset: usize,
        bytes: usize,
    ) -> Result<(), StageAbort> {
        let uncontended = self.gate.is_uncontended();
        if !uncontended {
            // Drain the preceding copy so `staging.stream` empties between slots and
            // lets higher-priority main-stream H2D copies claim the copy engine.
            self.wait_slot(slot ^ 1)?;
        }
        if self.gate.is_cancelled() {
            return Err(StageAbort::Cancelled);
        }
        let dst = self.device.arena.wrapping_byte_add(arena_offset);
        let src = self.device.staging.slots[slot].host.cast_const();
        // SAFETY: `[arena_offset .. arena_offset + bytes)` lies inside the validated dead
        // arena tail and `slots[slot].host` is an idle pinned buffer of at least `bytes`.
        let status = unsafe {
            cuda_memcpy_async(
                dst,
                src,
                bytes,
                MEMCPY_HOST_TO_DEVICE,
                self.device.staging.stream,
            )
        };
        if !check_staging_cuda_status(self.device, "cudaMemcpyAsync", status) {
            return Err(StageAbort::Cuda);
        }
        if let Some(armed) = self.unwind_armed {
            armed.set(true);
        }
        if uncontended {
            self.h2d_bytes_uncontended = self.h2d_bytes_uncontended.saturating_add(bytes as u64);
        } else {
            self.h2d_bytes_paced = self.h2d_bytes_paced.saturating_add(bytes as u64);
        }
        // SAFETY: `slots[slot].done` and `staging.stream` belong to `device`.
        let status = unsafe {
            cuda_event_record(
                self.device.staging.slots[slot].done,
                self.device.staging.stream,
            )
        };
        if !check_staging_cuda_status(self.device, "cudaEventRecord", status) {
            return Err(StageAbort::Cuda);
        }
        self.slot_in_flight[slot] = true;
        self.slot_idx ^= 1;
        Ok(())
    }

    fn stream_host_bytes(&mut self, arena_offset: usize, bytes: &[u8]) -> Result<(), StageAbort> {
        let mut at = 0;
        while at < bytes.len() {
            if self.gate.is_cancelled() {
                return Err(StageAbort::Cancelled);
            }
            let chunk_cap = if self.gate.is_uncontended() {
                self.device.staging.slot_bytes
            } else {
                STAGING_STREAM_CHUNK_BYTES.min(self.device.staging.slot_bytes)
            };
            let len = chunk_cap.min(bytes.len() - at);
            let s = self.slot_idx;
            self.wait_slot(s)?;
            // SAFETY: `wait_slot(s)` confirmed `slots[s].host` is idle and `len <= slot_bytes`.
            let host = unsafe {
                std::slice::from_raw_parts_mut(self.device.staging.slots[s].host.cast::<u8>(), len)
            };
            let src = &bytes[at..at + len];
            run_pack(self.pool, self.gate, || {
                host.par_chunks_mut(HOST_COPY_CHUNK)
                    .zip(src.par_chunks(HOST_COPY_CHUNK))
                    .for_each(|(d, s)| d.copy_from_slice(s));
            });
            self.enqueue_slot(s, arena_offset + at, len)?;
            at += len;
        }
        Ok(())
    }

    fn record_done(&self) -> Result<(), StageAbort> {
        // SAFETY: `staging.done` and `staging.stream` belong to `device`.
        let status =
            unsafe { cuda_event_record(self.device.staging.done, self.device.staging.stream) };
        if !check_staging_cuda_status(self.device, "cudaEventRecord", status) {
            return Err(StageAbort::Cuda);
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
struct StagingUnwindDrain<'a> {
    device: &'a DeviceInner,
    armed: Cell<bool>,
}

#[cfg(feature = "cuda")]
impl Drop for StagingUnwindDrain<'_> {
    fn drop(&mut self) {
        if self.armed.get() && thread::panicking() {
            drain_staging_abort(self.device);
        }
    }
}

#[cfg(feature = "cuda")]
struct DirectH2DSink<'a> {
    engine: StagingStreamEngine<'a>,
    stage_offset: usize,
    budget: usize,
    cursor: usize,
}

#[cfg(feature = "cuda")]
impl<'a> DirectH2DSink<'a> {
    fn new(
        device: &'a DeviceInner,
        gate: &'a ReduceGate,
        pool: &'a ThreadPool,
        stage_offset: usize,
        budget: usize,
        unwind_armed: Option<&'a Cell<bool>>,
    ) -> Self {
        Self {
            engine: StagingStreamEngine::new(device, gate, pool, unwind_armed),
            stage_offset,
            budget,
            cursor: 0,
        }
    }
}

#[cfg(feature = "cuda")]
impl IngressPayloadSink for DirectH2DSink<'_> {
    fn max_chunk_bytes(&self) -> usize {
        self.engine.device.staging.slot_bytes
    }

    fn run_parallel<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        run_pack(self.engine.pool, self.engine.gate, work)
    }

    fn write_op<M: Send>(
        &mut self,
        max_bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, StageAbort> + Send,
    ) -> Result<Option<(usize, M)>, StageAbort> {
        let stage_offset = self.stage_offset;
        let budget = self.budget;
        let cursor = &mut self.cursor;
        let mut rel_offset = 0;
        let reserve = |actual_bytes| {
            let aligned = align_up_usize(*cursor, STAGED_PAYLOAD_ALIGN).ok_or(
                StageAbort::Failed("staged ingress payload alignment overflow"),
            )?;
            let end = aligned
                .checked_add(actual_bytes)
                .ok_or(StageAbort::Failed("staged ingress payload size overflow"))?;
            if end > budget {
                return Err(StageAbort::Failed(
                    "staged ingress payload exceeded direct budget",
                ));
            }
            *cursor = end;
            rel_offset = aligned;
            Ok(stage_offset + aligned)
        };
        let res = self.engine.fill_and_enqueue(max_bytes, fill, reserve)?;
        Ok(res.map(|(_, meta)| (rel_offset, meta)))
    }

    fn write_verbatim(&mut self, bytes: &[u8]) -> Result<usize, StageAbort> {
        let aligned = align_up_usize(self.cursor, STAGED_PAYLOAD_ALIGN).ok_or(
            StageAbort::Failed("staged ingress payload alignment overflow"),
        )?;
        let end = aligned
            .checked_add(bytes.len())
            .ok_or(StageAbort::Failed("staged ingress payload size overflow"))?;
        if end > self.budget {
            return Err(StageAbort::Failed(
                "staged ingress payload exceeded direct budget",
            ));
        }
        self.engine
            .stream_host_bytes(self.stage_offset + aligned, bytes)?;
        self.cursor = end;
        Ok(aligned)
    }
}

#[cfg(feature = "cuda")]
struct StagingPools<'a> {
    pack: &'a ThreadPool,
    drain: &'a ThreadPool,
}

#[cfg(feature = "cuda")]
struct BufferedSlice {
    arena_offset: usize,
    range: Range<usize>,
}

/// Top-down Regime-B sink: packs pre-reduce ops directly into one contiguous
/// host buffer on `pack_pool`, then on `after_reduce` drains buffered slices
/// and packs any remaining ops directly into pinned slots on `drain_pool`.
#[cfg(feature = "cuda")]
struct HybridStageSink<'a> {
    engine: StagingStreamEngine<'a>,
    pack_pool: &'a ThreadPool,
    open_end: usize,
    initial_top: usize,
    top: usize,
    dma_active: bool,
    buf: Vec<u8>,
    write_pos: usize,
    buffered: Vec<BufferedSlice>,
    buffered_bytes: u64,
    dma_time: Duration,
    gate_wait_time: Duration,
}

#[cfg(feature = "cuda")]
impl<'a> HybridStageSink<'a> {
    fn new(
        device: &'a DeviceInner,
        gate: &'a ReduceGate,
        pools: StagingPools<'a>,
        open_end: usize,
        capacity: usize,
        initial_cap: usize,
        unwind_armed: Option<&'a Cell<bool>>,
    ) -> Self {
        let initial_top = capacity & !(STAGED_PAYLOAD_ALIGN - 1);
        let cap = if gate.is_ready() { 0 } else { initial_cap };
        let buf = vec![0_u8; cap];
        Self {
            engine: StagingStreamEngine::new(device, gate, pools.drain, unwind_armed),
            pack_pool: pools.pack,
            open_end,
            initial_top,
            top: initial_top,
            dma_active: false,
            buf,
            write_pos: 0,
            buffered: Vec::new(),
            buffered_bytes: 0,
            dma_time: Duration::ZERO,
            gate_wait_time: Duration::ZERO,
        }
    }

    fn stage_offset(&self) -> usize {
        self.top
    }

    fn stage_len(&self) -> usize {
        self.initial_top.saturating_sub(self.top)
    }

    fn active_pool(&self) -> &'a ThreadPool {
        if self.dma_active || self.engine.gate.is_host_quiet() {
            self.engine.pool
        } else {
            self.pack_pool
        }
    }

    fn ensure_len(&mut self, max_bytes: usize) -> Result<usize, StageAbort> {
        let start = self.write_pos;
        let Some(needed) = start.checked_add(max_bytes) else {
            return Err(StageAbort::Failed(
                "staged ingress host buffer size overflow",
            ));
        };
        if needed > self.buf.len() {
            self.buf.resize(needed, 0);
        }
        Ok(start)
    }

    fn append_verbatim(&mut self, bytes: &[u8]) -> Result<Range<usize>, StageAbort> {
        let start = self.ensure_len(bytes.len())?;
        let end = start + bytes.len();
        if !bytes.is_empty() {
            let pool = self.active_pool();
            let gate = self.engine.gate;
            let dst = &mut self.buf[start..end];
            run_pack(pool, gate, || {
                dst.par_chunks_mut(HOST_COPY_CHUNK)
                    .zip(bytes.par_chunks(HOST_COPY_CHUNK))
                    .for_each(|(d, s)| d.copy_from_slice(s));
            });
        }
        self.write_pos = end;
        Ok(start..end)
    }

    fn activate_dma_and_drain(&mut self) -> Result<(), StageAbort> {
        if self.dma_active {
            return Ok(());
        }
        let started = Instant::now();
        let device = self.engine.device;
        // SAFETY: select the arena's device, drain any prior staging copy, and wait for
        // `after_reduce` before writing into the post-reduce dead arena tail.
        unsafe {
            if !check_staging_cuda_status(device, "cudaSetDevice", cuda_set_device(device.ordinal))
            {
                return Err(StageAbort::Cuda);
            }
            if !check_staging_cuda_status(
                device,
                "cudaStreamSynchronize",
                cuda_stream_synchronize(device.staging.stream),
            ) {
                return Err(StageAbort::Cuda);
            }
            if !check_staging_cuda_status(
                device,
                "cudaStreamWaitEvent",
                cuda_stream_wait_event(device.staging.stream, device.staging.after_reduce, 0),
            ) {
                return Err(StageAbort::Cuda);
            }
        }
        self.dma_active = true;
        let chunks = std::mem::take(&mut self.buffered);
        for chunk in chunks {
            self.engine
                .stream_host_bytes(chunk.arena_offset, &self.buf[chunk.range])?;
        }
        self.dma_time += started.elapsed();
        Ok(())
    }

    fn try_activate_dma(&mut self) -> Result<(), StageAbort> {
        if self.engine.gate.is_cancelled() {
            return Err(StageAbort::Cancelled);
        }
        if !self.dma_active && self.engine.gate.is_ready() {
            self.activate_dma_and_drain()?;
        }
        Ok(())
    }

    fn finish(&mut self) -> Result<(), StageAbort> {
        if !self.dma_active {
            let wait_started = Instant::now();
            let ready = self.engine.gate.wait_ready();
            self.gate_wait_time = wait_started.elapsed();
            if !ready {
                return Err(StageAbort::Cancelled);
            }
            self.activate_dma_and_drain()?;
        }
        self.engine.record_done()
    }
}

#[cfg(feature = "cuda")]
impl IngressPayloadSink for HybridStageSink<'_> {
    fn max_chunk_bytes(&self) -> usize {
        self.engine.device.staging.slot_bytes
    }

    fn run_parallel<R: Send>(&self, work: impl FnOnce() -> R + Send) -> R {
        run_pack(self.active_pool(), self.engine.gate, work)
    }

    fn write_op<M: Send>(
        &mut self,
        max_bytes: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, StageAbort> + Send,
    ) -> Result<Option<(usize, M)>, StageAbort> {
        self.try_activate_dma()?;
        if self.dma_active {
            let open_end = self.open_end;
            let top = &mut self.top;
            let started = Instant::now();
            let reserve = |actual_bytes| reserve_top_down(top, open_end, actual_bytes);
            let res = self.engine.fill_and_enqueue(max_bytes, fill, reserve)?;
            self.dma_time += started.elapsed();
            return Ok(res);
        }
        let slot_bytes = self.engine.device.staging.slot_bytes;
        if max_bytes == 0 || max_bytes > slot_bytes {
            return Err(StageAbort::Failed(
                "staged ingress chunk exceeded staging slot",
            ));
        }
        let start = self.ensure_len(max_bytes)?;
        let pack_pool = self.active_pool();
        let gate = self.engine.gate;
        let slice = &mut self.buf[start..start + max_bytes];
        let Some((actual_bytes, meta)) = run_pack(pack_pool, gate, || fill(slice))? else {
            return Ok(None);
        };
        if actual_bytes == 0 {
            return Ok(None);
        }
        if actual_bytes > max_bytes {
            return Err(StageAbort::Failed(
                "staged ingress packed size exceeded slot bound",
            ));
        }
        let arena_offset = reserve_top_down(&mut self.top, self.open_end, actual_bytes)?;
        let end = start + actual_bytes;
        self.write_pos = end;
        self.buffered_bytes = self.buffered_bytes.saturating_add(actual_bytes as u64);
        self.buffered.push(BufferedSlice {
            arena_offset,
            range: start..end,
        });
        Ok(Some((arena_offset, meta)))
    }

    fn write_verbatim(&mut self, bytes: &[u8]) -> Result<usize, StageAbort> {
        self.try_activate_dma()?;
        let arena_offset = reserve_top_down(&mut self.top, self.open_end, bytes.len())?;
        if self.dma_active {
            let started = Instant::now();
            self.engine.stream_host_bytes(arena_offset, bytes)?;
            self.dma_time += started.elapsed();
        } else {
            let range = self.append_verbatim(bytes)?;
            self.buffered_bytes = self.buffered_bytes.saturating_add(bytes.len() as u64);
            self.buffered.push(BufferedSlice {
                arena_offset,
                range,
            });
        }
        Ok(arena_offset)
    }
}

/// Spawns a background worker to pack and DMA `source`'s compact ingress into
/// the dead tail of `target.device`'s arena.
#[cfg(feature = "cuda")]
pub(crate) fn spawn_staged_ingress(
    target: StagedIngressTarget,
    source: CompactIngressSource,
    rects: Vec<Rect>,
    upload_bytes: usize,
) -> Option<PendingIngress> {
    if !target.device.staging.is_ready()
        || target.device.arena.is_null()
        || target.device.arena_generation() == 0
    {
        return None;
    }
    let capacity = target.device.arena_capacity();
    let plan_end = usize::try_from(target.plan_bytes)
        .ok()
        .and_then(|v| align_up_usize(v, STAGED_PAYLOAD_ALIGN))?;
    let open_end = usize::try_from(target.open_high_water)
        .ok()
        .and_then(|v| align_up_usize(v, STAGED_PAYLOAD_ALIGN))?;
    if plan_end > capacity || open_end > capacity {
        return None;
    }
    let tail_above_plan = capacity - plan_end;
    let tail_above_open = capacity - open_end;
    let estimated_bytes = source.rows().len().saturating_mul(6);
    let direct_threshold = estimated_bytes.clamp(1 << 20, 800 << 20);
    let use_direct = tail_above_plan >= direct_threshold;
    if !use_direct && tail_above_open < (1 << 20) {
        return None;
    }
    let gate_handle = Arc::clone(&target.gate);
    let strict_teardown = target.device.strict_teardown;
    let dispatch = tracing::dispatcher::get_default(Clone::clone);
    let worker = match Builder::new()
        .name("bj-ingress-stage".into())
        .spawn(move || {
            tracing::dispatcher::with_default(&dispatch, || {
                let started = Instant::now();
                let span = tracing::info_span!(
                    "cuda.whir.staged_ingress_worker",
                    chunk = target.chunk,
                    direct = use_direct,
                    tail_above_plan,
                    tail_above_open,
                    h2d_bytes_paced = Empty,
                    h2d_bytes_uncontended = Empty,
                    buffered_bytes = Empty,
                    pack_ms = Empty,
                    gate_wait_ms = Empty,
                    dma_ms = Empty,
                    total_ms = Empty,
                );
                let _entered = span.enter();
                let StagedIngressTarget {
                    device,
                    gate,
                    prior_expand,
                    ..
                } = target;
                let arena_addr = device.arena.addr();
                let arena_generation = device.arena_generation();
                let rows_weak = Arc::downgrade(source.rows());
                let strict_drain = if strict_teardown {
                    Some(StagingUnwindDrain {
                        device: &device,
                        armed: Cell::new(false),
                    })
                } else {
                    None
                };
                let unwind_armed = strict_drain.as_ref().map(|drain| &drain.armed);
                if use_direct {
                    // Initialize on this OS thread (outside any caller expansion pool)
                    // so `rayon::current_num_threads()` sees the global pool size.
                    let Some(pool) = staging_pack_pool() else {
                        record_staging_worker_fault(
                            strict_teardown,
                            "CUDA staged ingress packing pool unavailable",
                        );
                        return None;
                    };
                    let wait_prior_expand = prior_expand.is_some();
                    let wait_started = Instant::now();
                    if let Some(expand_gate) = prior_expand {
                        if !expand_gate.wait_ready() {
                            return None;
                        }
                    }
                    let gate_wait_ms = if wait_prior_expand {
                        wait_started.elapsed().as_secs_f64() * 1e3
                    } else {
                        0.0
                    };
                    if gate.is_cancelled() {
                        return None;
                    }
                    // SAFETY: bind this worker to `device.ordinal`, drain any prior staging
                    // copy, and order after the active cut's staged expansion if present.
                    unsafe {
                        if !check_staging_cuda_status(
                            &device,
                            "cudaSetDevice",
                            cuda_set_device(device.ordinal),
                        ) {
                            return None;
                        }
                        if !check_staging_cuda_status(
                            &device,
                            "cudaStreamSynchronize",
                            cuda_stream_synchronize(device.staging.stream),
                        ) {
                            return None;
                        }
                        if wait_prior_expand
                            && !check_staging_cuda_status(
                                &device,
                                "cudaStreamWaitEvent",
                                cuda_stream_wait_event(
                                    device.staging.stream,
                                    device.staging.after_expand,
                                    0,
                                ),
                            )
                        {
                            return None;
                        }
                    }
                    let mut sink = DirectH2DSink::new(
                        &device,
                        &gate,
                        pool,
                        plan_end,
                        tail_above_plan,
                        unwind_armed,
                    );
                    let packed = {
                        let compact = source.compact_inputs()?;
                        pack_compact_ingress_into(
                            source.rows(),
                            &compact,
                            &rects,
                            upload_bytes,
                            &mut sink,
                        )
                    };
                    drop(source);
                    let h2d_bytes_paced = sink.engine.h2d_bytes_paced;
                    let h2d_bytes_uncontended = sink.engine.h2d_bytes_uncontended;
                    let h2d_bytes = sink.engine.total_h2d_bytes();
                    let meta = match packed {
                        Ok(Some(meta)) => meta,
                        Ok(None) => {
                            drain_staging_abort(&device);
                            return None;
                        }
                        Err(abort) => {
                            record_stage_abort(strict_teardown, abort);
                            drain_staging_abort(&device);
                            return None;
                        }
                    };
                    if h2d_bytes == 0 {
                        drain_staging_abort(&device);
                        return None;
                    }
                    if let Err(abort) = sink.engine.record_done() {
                        record_stage_abort(strict_teardown, abort);
                        drain_staging_abort(&device);
                        return None;
                    }
                    let stage_len = sink.cursor;
                    let total_ms = started.elapsed().as_secs_f64() * 1e3;
                    let _ = span.record("h2d_bytes_paced", h2d_bytes_paced);
                    let _ = span.record("h2d_bytes_uncontended", h2d_bytes_uncontended);
                    let _ = span.record("buffered_bytes", 0_u64);
                    let _ = span.record("pack_ms", (total_ms - gate_wait_ms).max(0.0));
                    let _ = span.record("gate_wait_ms", gate_wait_ms);
                    let _ = span.record("dma_ms", 0.0_f64);
                    let _ = span.record("total_ms", total_ms);
                    drop(strict_drain);
                    drop(device);
                    Some(StagedIngress {
                        arena_addr,
                        arena_generation,
                        stage_offset: plan_end,
                        stage_len,
                        h2d_bytes,
                        rows: rows_weak,
                        total_rows: meta.total_rows,
                        cycles: meta.cycles,
                        expand_end: meta.expand_end,
                        spec: meta.spec,
                        rects,
                        ops: meta.ops,
                    })
                } else {
                    // Initialize on this OS thread (outside any caller expansion pool)
                    // so `rayon::current_num_threads()` sees the global pool size.
                    let Some(pack) = staging_pack_pool() else {
                        record_staging_worker_fault(
                            strict_teardown,
                            "CUDA staged ingress packing pool unavailable",
                        );
                        return None;
                    };
                    let Some(drain) = post_reduce_staging_pack_pool() else {
                        record_staging_worker_fault(
                            strict_teardown,
                            "CUDA staged ingress packing pool unavailable",
                        );
                        return None;
                    };
                    let pools = StagingPools { pack, drain };
                    let initial_cap = estimated_bytes
                        .saturating_add(device.staging.slot_bytes)
                        .min(tail_above_open)
                        .min(800 << 20);
                    let mut sink = HybridStageSink::new(
                        &device,
                        &gate,
                        pools,
                        open_end,
                        capacity,
                        initial_cap,
                        unwind_armed,
                    );
                    let packed = {
                        let compact = source.compact_inputs()?;
                        pack_compact_ingress_into(
                            source.rows(),
                            &compact,
                            &rects,
                            upload_bytes,
                            &mut sink,
                        )
                    };
                    drop(source);
                    let mut meta = match packed {
                        Ok(Some(meta)) => meta,
                        Ok(None) => {
                            if sink.dma_active {
                                drain_staging_abort(&device);
                            }
                            return None;
                        }
                        Err(abort) => {
                            record_stage_abort(strict_teardown, abort);
                            if sink.dma_active {
                                drain_staging_abort(&device);
                            }
                            return None;
                        }
                    };
                    if let Err(abort) = sink.finish() {
                        record_stage_abort(strict_teardown, abort);
                        if sink.dma_active {
                            drain_staging_abort(&device);
                        }
                        return None;
                    }
                    let stage_offset = sink.stage_offset();
                    let stage_len = sink.stage_len();
                    let h2d_bytes_paced = sink.engine.h2d_bytes_paced;
                    let h2d_bytes_uncontended = sink.engine.h2d_bytes_uncontended;
                    let h2d_bytes = sink.engine.total_h2d_bytes();
                    let buffered_bytes = sink.buffered_bytes;
                    let gate_wait_ms = sink.gate_wait_time.as_secs_f64() * 1e3;
                    let dma_ms = sink.dma_time.as_secs_f64() * 1e3;
                    let dma_active = sink.dma_active;
                    drop(sink);
                    let rebase_failed = stage_len != 0
                        && h2d_bytes != 0
                        && rebase_op_offsets(&mut meta.ops, stage_offset).is_none();
                    if stage_len == 0 || h2d_bytes == 0 || rebase_failed {
                        if rebase_failed {
                            record_staging_worker_fault(
                                strict_teardown,
                                "CUDA staged ingress offset rebase underflow",
                            );
                        }
                        if dma_active {
                            drain_staging_abort(&device);
                        }
                        return None;
                    }
                    let total_ms = started.elapsed().as_secs_f64() * 1e3;
                    let _ = span.record("h2d_bytes_paced", h2d_bytes_paced);
                    let _ = span.record("h2d_bytes_uncontended", h2d_bytes_uncontended);
                    let _ = span.record("buffered_bytes", buffered_bytes);
                    let _ = span.record("pack_ms", (total_ms - gate_wait_ms - dma_ms).max(0.0));
                    let _ = span.record("gate_wait_ms", gate_wait_ms);
                    let _ = span.record("dma_ms", dma_ms);
                    let _ = span.record("total_ms", total_ms);
                    drop(strict_drain);
                    drop(device);
                    Some(StagedIngress {
                        arena_addr,
                        arena_generation,
                        stage_offset,
                        stage_len,
                        h2d_bytes,
                        rows: rows_weak,
                        total_rows: meta.total_rows,
                        cycles: meta.cycles,
                        expand_end: meta.expand_end,
                        spec: meta.spec,
                        rects,
                        ops: meta.ops,
                    })
                }
            })
        }) {
        Ok(worker) => worker,
        Err(error) => {
            if strict_teardown {
                record_warm_teardown_fault(|| {
                    format!("failed to spawn CUDA staged ingress worker: {error}")
                });
            }
            return None;
        }
    };
    Some(PendingIngress {
        gate: gate_handle,
        worker: Some(worker),
        strict_teardown,
    })
}

/// Expands a pre-staged compact ingress from the dead arena tail when `staged`
/// matches this cut's arena and inputs, otherwise falls back to on-demand
/// [`stage_rows_compact`].
#[cfg(feature = "cuda")]
pub(crate) fn stage_rows_compact_or_staged(
    ctx: &ProofContext,
    offset: u64,
    host_rows: &Arc<[BitsRow]>,
    compact: CompactIngressInputs<'_>,
    rects: &[Rect],
    staged: Option<StagedIngress>,
) -> Result<Option<ClaimedRows>, FoldedWhirError> {
    if let Some(staged) = staged {
        if let Some(claimed) =
            try_expand_staged_ingress(ctx, offset, host_rows, &compact, rects, staged)?
        {
            return Ok(Some(claimed));
        }
        ctx.drain_staged_ingress()?;
    }
    stage_rows_compact(ctx, offset, host_rows, compact, rects)
}

#[cfg(feature = "cuda")]
fn try_expand_staged_ingress(
    ctx: &ProofContext,
    offset: u64,
    host_rows: &Arc<[BitsRow]>,
    compact: &CompactIngressInputs<'_>,
    rects: &[Rect],
    staged: StagedIngress,
) -> Result<Option<ClaimedRows>, FoldedWhirError> {
    let device = ctx.device();
    let total_rows = host_rows.len();
    if rows_offset(&device.plan, total_rows) != Some(offset) {
        return Err(FoldedWhirError::Binding);
    }
    let cycles = compact.inc.len();
    if compact.digits.len() != cycles || !total_rows.is_multiple_of(cycles) {
        return Ok(None);
    }
    let Some(spec) = CompactBitsSpec::from_inputs(compact) else {
        return Ok(None);
    };
    let expand_end = compact
        .constant_tail
        .filter(|&tail| tail < cycles)
        .unwrap_or(cycles);
    let total_bytes = total_rows
        .checked_mul(size_of::<BitsRow>())
        .ok_or(FoldedWhirError::Geometry)?;
    let committed_end = offset
        .checked_add(total_bytes as u64)
        .ok_or(FoldedWhirError::Geometry)?;
    let stage_start = staged.stage_offset as u64;
    let Some(stage_end) = stage_start.checked_add(staged.stage_len as u64) else {
        return Ok(None);
    };
    let rows_match = staged
        .rows
        .upgrade()
        .is_some_and(|rows| Arc::ptr_eq(&rows, host_rows));
    let disjoint = committed_end <= stage_start || stage_end <= offset;
    if staged.arena_addr != device.arena.addr()
        || staged.arena_generation != device.arena_generation()
        || staged.h2d_bytes == 0
        || !rows_match
        || staged.total_rows != total_rows
        || staged.cycles != cycles
        || staged.expand_end != expand_end
        || staged.spec != spec
        || staged.rects.as_slice() != rects
        || stage_end > device.arena_capacity() as u64
        || committed_end > device.plan.bytes()
        || !disjoint
    {
        return Ok(None);
    }

    let _span = tracing::info_span!(
        "cuda.whir.staged_ingress_expand",
        rows = total_rows,
        staged_bytes = staged.stage_len,
        ops = staged.ops.len(),
    )
    .entered();

    let mut claimed = ClaimedRows::claim(ctx.whir_workspace(), total_rows)?;
    #[cfg(feature = "test-utils")]
    vram::mark(
        "ingress",
        device.compute.addr(),
        ctx.scratch().addr(),
        claimed.claim.generation,
    );

    let base_start = usize::try_from(offset).map_err(|_| FoldedWhirError::Geometry)?;
    let base_addr = device.arena.wrapping_byte_add(base_start).addr() as u64;
    let stage_base = device.arena.wrapping_byte_add(staged.stage_offset);
    let stage_base_addr = stage_base.addr() as u64;

    let order_copy = stage_start < device.plan.bytes();
    ctx.expand_staged_ingress(order_copy, |stream, check| {
        for op in &staged.ops {
            match *op {
                StagedIngressOp::Fill {
                    dst_row,
                    count,
                    row,
                } => {
                    let args = IngressFillArgs {
                        dst: base_addr + (dst_row as u64) * 32,
                        count: count as u64,
                        row,
                    };
                    // SAFETY: `args.dst` spans `count` rows inside `committed rows`.
                    let status = unsafe { bjg_ingress_fill_row(&raw const args, stream) };
                    check("bjg_ingress_fill_row", status)?;
                }
                StagedIngressOp::ExpandPacked {
                    dst_row,
                    count,
                    payload_offset,
                } => {
                    let args = IngressExpandPackedArgs {
                        packed: stage_base_addr + payload_offset as u64,
                        dst: base_addr + (dst_row as u64) * 32,
                        count: count as u64,
                        chunks: spec.chunks[0],
                        chunk_count: spec.chunk_counts[0],
                        sheet: 0,
                        pos_shift: spec.pos_shift,
                        keys_differ_shift: spec.keys_differ_shift,
                        should_branch_shift: spec.should_branch_shift,
                        jalr_low_bit_shift: spec.jalr_low_bit_shift,
                        ram_shift: spec.ram_shift,
                        ram_bits: spec.ram_bits,
                    };
                    // SAFETY: `args.packed` is in staged tail and `args.dst` in `committed rows`.
                    let status = unsafe { bjg_ingress_expand_tile_packed(&raw const args, stream) };
                    check("bjg_ingress_expand_tile_packed", status)?;
                }
                StagedIngressOp::ExpandRaw {
                    sheet,
                    dst_row,
                    count,
                    payload_offset,
                } => {
                    let src = stage_base_addr + payload_offset as u64;
                    let sheet_idx = usize::from(sheet);
                    let args = IngressExpandArgs {
                        inc: if sheet == 0 { src } else { 0 },
                        digits: if sheet == 0 {
                            src + (count as u64) * 8
                        } else {
                            src
                        },
                        dst: base_addr + (dst_row as u64) * 32,
                        count: count as u64,
                        chunks: spec.chunks[sheet_idx],
                        chunk_count: spec.chunk_counts[sheet_idx],
                        sheet,
                        pos_shift: spec.pos_shift,
                        keys_differ_shift: spec.keys_differ_shift,
                        should_branch_shift: spec.should_branch_shift,
                        jalr_low_bit_shift: spec.jalr_low_bit_shift,
                        pad: 0,
                    };
                    // SAFETY: `src` lies in the staged tail and `args.dst` in `committed rows`.
                    let status = unsafe { bjg_ingress_expand_tile(&raw const args, stream) };
                    check("bjg_ingress_expand_tile", status)?;
                }
                StagedIngressOp::OverlayRect {
                    dst_row,
                    count,
                    column,
                    width,
                    payload_offset,
                } => {
                    let args = IngressOverlayArgs {
                        dst: base_addr + (dst_row as u64) * 32,
                        src: stage_base_addr + payload_offset as u64,
                        count: count as u64,
                        column,
                        width,
                    };
                    // SAFETY: `args.src` lies in the staged tail and `args.dst` spans `count` rows.
                    let status = unsafe { bjg_ingress_overlay_rect(&raw const args, stream) };
                    check("bjg_ingress_overlay_rect", status)?;
                }
                StagedIngressOp::OverlaySparse {
                    dst_row,
                    count,
                    active_blocks,
                    word_mask,
                    payload_offset,
                } => {
                    let args = IngressOverlaySparseArgs {
                        dst: base_addr + (dst_row as u64) * 32,
                        packed: stage_base_addr + payload_offset as u64,
                        count: count as u64,
                        active_blocks,
                        word_mask,
                    };
                    // SAFETY: `args.packed` is in staged tail and `args.dst` spans `count` rows.
                    let status = unsafe { bjg_ingress_overlay_sparse(&raw const args, stream) };
                    check("bjg_ingress_overlay_sparse", status)?;
                }
                StagedIngressOp::CopyTail {
                    dst_row,
                    count,
                    payload_offset,
                } => {
                    let dst_ptr = device
                        .arena
                        .wrapping_byte_add(base_start + dst_row * size_of::<BitsRow>());
                    let src_ptr = stage_base.wrapping_byte_add(payload_offset).cast_const();
                    let bytes = count * size_of::<BitsRow>();
                    // SAFETY: staged tail and `committed rows` are disjoint inside `device.arena`.
                    let status = unsafe {
                        cuda_memcpy_async(dst_ptr, src_ptr, bytes, MEMCPY_DEVICE_TO_DEVICE, stream)
                    };
                    check("cudaMemcpyAsync", status)?;
                }
            }
        }
        Ok(())
    })?;

    telemetry::attribute_local_h2d(staged.h2d_bytes);
    Arc::get_mut(&mut claimed.claim)
        .ok_or(FoldedWhirError::Binding)?
        .staged = true;
    Ok(Some(claimed))
}

/// Claims `ctx`'s WHIR workspace and stages `host_rows` by uploading compact
/// `(inc, digit)` tiles plus non-zero family-rectangle strips and expanding
/// `BitsRow`s on the device using the last native tile as scratch (zero extra
/// VRAM). Returns `Ok(None)` before claiming if compact ingress does not apply.
#[cfg(feature = "cuda")]
fn stage_rows_compact(
    ctx: &ProofContext,
    offset: u64,
    host_rows: &[BitsRow],
    compact: CompactIngressInputs<'_>,
    rects: &[Rect],
) -> Result<Option<ClaimedRows>, FoldedWhirError> {
    let total_rows = host_rows.len();
    if rows_offset(&ctx.device().plan, total_rows) != Some(offset) {
        return Err(FoldedWhirError::Binding);
    }
    let cycles = compact.inc.len();
    if compact.digits.len() != cycles || !total_rows.is_multiple_of(cycles) {
        return Ok(None);
    }
    let Some(spec) = CompactBitsSpec::from_inputs(&compact) else {
        return Ok(None);
    };
    let native_rows = spec
        .sheets
        .checked_mul(cycles)
        .ok_or(FoldedWhirError::Geometry)?;
    if total_rows < native_rows || !valid_rects(rects, total_rows) {
        return Ok(None);
    }
    let Some(tile_rows) = tile_rows_for(cycles, ctx.device().upload_slot_bytes()) else {
        return Ok(None);
    };
    let scratch_start = cycles - tile_rows;
    let slot_bytes = tile_rows * 16;
    let total_bytes = total_rows
        .checked_mul(size_of::<BitsRow>())
        .ok_or(FoldedWhirError::Geometry)?;
    let scratch_offset = offset
        .checked_add((scratch_start as u64) * 32)
        .ok_or(FoldedWhirError::Geometry)?;

    let mut claimed = ClaimedRows::claim(ctx.whir_workspace(), total_rows)?;
    #[cfg(feature = "test-utils")]
    vram::mark(
        "ingress",
        ctx.device().copy.addr(),
        ctx.scratch().addr(),
        claimed.claim.generation,
    );

    let mut pipe = ctx.begin_compact_ingress(offset, total_bytes, scratch_offset, slot_bytes)?;

    // Phase 0: zero any growth sheets above the native trace sheets.
    if total_rows > native_rows {
        let fill_args = IngressFillArgs {
            dst: pipe.row_addr(native_rows)?,
            count: (total_rows - native_rows) as u64,
            row: [0; 4],
        };
        pipe.launch_compute("bjg_ingress_fill_row", |stream| {
            // SAFETY: `fill_args.dst` spans `total_rows - native_rows` rows in the arena.
            unsafe { bjg_ingress_fill_row(&raw const fill_args, stream) }
        })?;
    }

    // Phase 1: expand native sheets except sheet 0's last tile (scratch).
    let expand_end = compact
        .constant_tail
        .filter(|&tail| tail < cycles)
        .unwrap_or(cycles);
    for sheet in 0..spec.sheets {
        let sheet_limit = if sheet == 0 { scratch_start } else { cycles };
        let active = expand_end.min(sheet_limit);
        let mut row = 0;
        while row < active {
            let count = tile_rows.min(active - row);
            let dst = pipe.row_addr(sheet * cycles + row)?;
            let inc_slice = &compact.inc[row..row + count];
            let digit_slice = &compact.digits[row..row + count];
            if sheet == 0 && spec.can_pack_digits {
                pipe.send_packed_and_compute(
                    |slot| {
                        if let Some(packed_bytes) = pack_native_tile(
                            inc_slice,
                            digit_slice,
                            spec.ram_shift,
                            spec.ram_bits,
                            slot,
                        ) {
                            return Ok(Some((packed_bytes, true)));
                        }
                        let raw_bytes = count * 16;
                        let (inc_dst, digit_dst) = slot[..raw_bytes].split_at_mut(count * 8);
                        copy_u64_slice_par(inc_slice, inc_dst);
                        copy_u64_slice_par(digit_slice, digit_dst);
                        Ok(Some((raw_bytes, false)))
                    },
                    "bjg_ingress_expand_tile",
                    |dev_slot, packed, stream| {
                        if packed {
                            let args = IngressExpandPackedArgs {
                                packed: dev_slot,
                                dst,
                                count: count as u64,
                                chunks: spec.chunks[0],
                                chunk_count: spec.chunk_counts[0],
                                sheet: 0,
                                pos_shift: spec.pos_shift,
                                keys_differ_shift: spec.keys_differ_shift,
                                should_branch_shift: spec.should_branch_shift,
                                jalr_low_bit_shift: spec.jalr_low_bit_shift,
                                ram_shift: spec.ram_shift,
                                ram_bits: spec.ram_bits,
                            };
                            // SAFETY: `dev_slot` holds the packed tile and `dst` lies in the arena.
                            unsafe { bjg_ingress_expand_tile_packed(&raw const args, stream) }
                        } else {
                            let args = IngressExpandArgs {
                                inc: dev_slot,
                                digits: dev_slot + (count as u64) * 8,
                                dst,
                                count: count as u64,
                                chunks: spec.chunks[0],
                                chunk_count: spec.chunk_counts[0],
                                sheet: 0,
                                pos_shift: spec.pos_shift,
                                keys_differ_shift: spec.keys_differ_shift,
                                should_branch_shift: spec.should_branch_shift,
                                jalr_low_bit_shift: spec.jalr_low_bit_shift,
                                pad: 0,
                            };
                            // SAFETY: `dev_slot` holds the raw tile and `dst` lies in the arena.
                            unsafe { bjg_ingress_expand_tile(&raw const args, stream) }
                        }
                    },
                )?;
            } else {
                let bytes = if sheet == 0 { count * 16 } else { count * 8 };
                pipe.send_and_compute(
                    bytes,
                    |slot| {
                        if sheet == 0 {
                            let (inc_dst, digit_dst) = slot.split_at_mut(count * 8);
                            copy_u64_slice_par(inc_slice, inc_dst);
                            copy_u64_slice_par(digit_slice, digit_dst);
                        } else {
                            copy_u64_slice_par(digit_slice, slot);
                        }
                        Ok(true)
                    },
                    "bjg_ingress_expand_tile",
                    |dev_slot, stream| {
                        let args = IngressExpandArgs {
                            inc: if sheet == 0 { dev_slot } else { 0 },
                            digits: if sheet == 0 {
                                dev_slot + (count as u64) * 8
                            } else {
                                dev_slot
                            },
                            dst,
                            count: count as u64,
                            chunks: spec.chunks[sheet],
                            chunk_count: spec.chunk_counts[sheet],
                            sheet: sheet as u8,
                            pos_shift: spec.pos_shift,
                            keys_differ_shift: spec.keys_differ_shift,
                            should_branch_shift: spec.should_branch_shift,
                            jalr_low_bit_shift: spec.jalr_low_bit_shift,
                            pad: 0,
                        };
                        // SAFETY: `dev_slot` holds the uploaded tile and `dst` lies in the arena.
                        unsafe { bjg_ingress_expand_tile(&raw const args, stream) }
                    },
                )?;
            }
            row += count;
        }
        if expand_end < sheet_limit {
            let pad_row =
                spec.expand_row(sheet, compact.inc[expand_end], compact.digits[expand_end]);
            let fill_args = IngressFillArgs {
                dst: pipe.row_addr(sheet * cycles + expand_end)?,
                count: (sheet_limit - expand_end) as u64,
                row: pad_row,
            };
            pipe.launch_compute("bjg_ingress_fill_row", |stream| {
                // SAFETY: `fill_args.dst` spans `[expand_end .. sheet_limit)` on `sheet`.
                unsafe { bjg_ingress_fill_row(&raw const fill_args, stream) }
            })?;
        }
    }

    // Phase 2: overlay non-zero family-rectangle strips outside the scratch tile,
    // coalesced per disjoint row interval with zero-block skipping.
    for plan in coalesce_phase2_segments(rects, scratch_start, cycles) {
        match plan {
            OverlayPlan::NarrowRect {
                column,
                log_columns,
                start,
                end,
            } => {
                let width = 1_usize << log_columns;
                let max_strip = overlay_strip_capacity(width, slot_bytes);
                let mut cur = start;
                while cur < end {
                    let count = max_strip.min(end - cur);
                    let bytes = overlay_packed_bytes(width, count);
                    let strip = &host_rows[cur..cur + count];
                    let base_dst = pipe.row_addr(cur)?;
                    pipe.send_packed_and_compute(
                        |slot| {
                            Ok(pack_narrow_rect_trimmed(
                                strip,
                                column,
                                log_columns,
                                &mut slot[..bytes],
                            )
                            .map(
                                |(first_row, trimmed_count, trimmed_bytes)| {
                                    (trimmed_bytes, (first_row, trimmed_count))
                                },
                            ))
                        },
                        "bjg_ingress_overlay_rect",
                        |dev_slot, (first_row, trimmed_count), stream| {
                            let args = IngressOverlayArgs {
                                dst: base_dst + (first_row as u64) * 32,
                                src: dev_slot,
                                count: trimmed_count as u64,
                                column: column as u32,
                                width: width as u32,
                            };
                            // SAFETY: `dev_slot` holds trimmed rect words and `dst` spans `trimmed_count` rows.
                            unsafe { bjg_ingress_overlay_rect(&raw const args, stream) }
                        },
                    )?;
                    cur += count;
                }
            }
            OverlayPlan::Masked { start, end, mask } => {
                let (word_mask, words_arr, k) = active_word_indices(mask);
                let words = &words_arr[..k];
                let slot_words = slot_bytes / 4;
                let mut cur = start;
                while cur < end {
                    let win = MAX_OVERLAY_STRIP_ROWS.min(end - cur);
                    let strip = &host_rows[cur..cur + win];
                    let active_blocks = plan_sparse_overlay_window(strip, mask, words);
                    let dst = pipe.row_addr(cur)?;
                    let mut idx = 0;
                    while idx < active_blocks.len() {
                        let mut end_idx = idx;
                        let mut sum_words = 0_usize;
                        while end_idx < active_blocks.len() {
                            let next_words = sum_words + (active_blocks[end_idx].1 as usize) + 1;
                            if next_words > slot_words {
                                break;
                            }
                            sum_words = next_words;
                            end_idx += 1;
                        }
                        let batch = &active_blocks[idx..end_idx];
                        pipe.send_packed_and_compute(
                            |slot| {
                                let bytes =
                                    pack_sparse_overlay_batch(strip, mask, words, batch, slot);
                                Ok(Some((bytes, batch.len() as u32)))
                            },
                            "bjg_ingress_overlay_sparse",
                            |dev_slot, n_blocks, stream| {
                                let args = IngressOverlaySparseArgs {
                                    dst,
                                    packed: dev_slot,
                                    count: win as u64,
                                    active_blocks: n_blocks,
                                    word_mask,
                                };
                                // SAFETY: `dev_slot` holds sparse block payload and `dst` spans `win` rows.
                                unsafe { bjg_ingress_overlay_sparse(&raw const args, stream) }
                            },
                        )?;
                        idx = end_idx;
                    }
                    cur += win;
                }
            }
        }
    }

    // Phase 3: finalize sheet 0's last tile `[scratch_start .. cycles)`.
    let scratch_has_family = rects
        .iter()
        .any(|rect| rect_intersects_scratch(rect, scratch_start, cycles));
    if expand_end <= scratch_start && !scratch_has_family {
        let pad_row = spec.expand_row(0, compact.inc[expand_end], compact.digits[expand_end]);
        let fill_args = IngressFillArgs {
            dst: pipe.row_addr(scratch_start)?,
            count: tile_rows as u64,
            row: pad_row,
        };
        pipe.launch_compute("bjg_ingress_fill_row", |stream| {
            // SAFETY: compute stream order places this fill after all scratch consumers.
            unsafe { bjg_ingress_fill_row(&raw const fill_args, stream) }
        })?;
    } else {
        let tail = &host_rows[scratch_start..cycles];
        let byte_len = size_of_val(tail);
        // SAFETY: `BitsRow = [u64; 4]` has no padding; viewing its bytes is valid.
        let tail_bytes =
            unsafe { std::slice::from_raw_parts(tail.as_ptr().cast::<u8>(), byte_len) };
        pipe.stream_verbatim(scratch_offset, tail_bytes)?;
    }

    drop(pipe);
    Arc::get_mut(&mut claimed.claim)
        .ok_or(FoldedWhirError::Binding)?
        .staged = true;
    Ok(Some(claimed))
}

#[cfg(feature = "cuda")]
mod raw {
    use super::{
        Handle, IngressExpandArgs, IngressExpandPackedArgs, IngressFillArgs, IngressOverlayArgs,
        IngressOverlaySparseArgs, Status,
    };
    extern "C" {
        // `cuda/device/ingress_expand.cu`.
        #[link_name = "bjg_ingress_expand_tile"]
        pub(super) fn bjg_ingress_expand_tile(
            args: *const IngressExpandArgs,
            stream: Handle,
        ) -> Status;
        #[link_name = "bjg_ingress_expand_tile_packed"]
        pub(super) fn bjg_ingress_expand_tile_packed(
            args: *const IngressExpandPackedArgs,
            stream: Handle,
        ) -> Status;
        #[link_name = "bjg_ingress_fill_row"]
        pub(super) fn bjg_ingress_fill_row(args: *const IngressFillArgs, stream: Handle) -> Status;
        #[link_name = "bjg_ingress_overlay_rect"]
        pub(super) fn bjg_ingress_overlay_rect(
            args: *const IngressOverlayArgs,
            stream: Handle,
        ) -> Status;
        #[link_name = "bjg_ingress_overlay_sparse"]
        pub(super) fn bjg_ingress_overlay_sparse(
            args: *const IngressOverlaySparseArgs,
            stream: Handle,
        ) -> Status;
    }
}

#[cfg(feature = "cuda")]
unsafe fn bjg_ingress_expand_tile(args: *const IngressExpandArgs, stream: Handle) -> Status {
    crate::device::telemetry::called("bjg_ingress_expand_tile");
    // SAFETY: forwarded from the caller.
    unsafe { raw::bjg_ingress_expand_tile(args, stream) }
}

#[cfg(feature = "cuda")]
unsafe fn bjg_ingress_expand_tile_packed(
    args: *const IngressExpandPackedArgs,
    stream: Handle,
) -> Status {
    crate::device::telemetry::called("bjg_ingress_expand_tile_packed");
    // SAFETY: forwarded from the caller.
    unsafe { raw::bjg_ingress_expand_tile_packed(args, stream) }
}

#[cfg(feature = "cuda")]
unsafe fn bjg_ingress_fill_row(args: *const IngressFillArgs, stream: Handle) -> Status {
    crate::device::telemetry::called("bjg_ingress_fill_row");
    // SAFETY: forwarded from the caller.
    unsafe { raw::bjg_ingress_fill_row(args, stream) }
}

#[cfg(feature = "cuda")]
unsafe fn bjg_ingress_overlay_rect(args: *const IngressOverlayArgs, stream: Handle) -> Status {
    crate::device::telemetry::called("bjg_ingress_overlay_rect");
    // SAFETY: forwarded from the caller.
    unsafe { raw::bjg_ingress_overlay_rect(args, stream) }
}

#[cfg(feature = "cuda")]
unsafe fn bjg_ingress_overlay_sparse(
    args: *const IngressOverlaySparseArgs,
    stream: Handle,
) -> Status {
    crate::device::telemetry::called("bjg_ingress_overlay_sparse");
    // SAFETY: forwarded from the caller.
    unsafe { raw::bjg_ingress_overlay_sparse(args, stream) }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture failures fail the test")]
mod tests {
    use super::*;
    use crate::RELEASE_CONFIGURATION;
    use binary_jolt_arith::Configuration;
    use binary_jolt_prover::plane::WitnessTraceRef;
    use binary_jolt_prover::test_programs::{program_words_fixture_with_facts, Program};
    use binary_jolt_verifier::program::ProgramMode;
    use binary_jolt_verifier::whir::WhirBits;

    fn overlay_model(dst: &mut [BitsRow], src_bytes: &[u8], rect: &Rect) {
        let width = 1_usize << rect.log_columns;
        let words: Vec<u64> = src_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        for (idx, row) in dst.iter_mut().enumerate() {
            if width <= 64 {
                let word_idx = rect.column / 64;
                let bit_off = rect.column % 64;
                let rows_per_word = 64 / width;
                let packed = words[idx / rows_per_word];
                let slot = idx % rows_per_word;
                let mask = u64::MAX >> (64 - width);
                let bits = (packed >> (slot * width)) & mask;
                row[word_idx] |= bits << bit_off;
            } else if width == 128 {
                let word_idx = rect.column / 64;
                row[word_idx] |= words[idx * 2];
                row[word_idx + 1] |= words[idx * 2 + 1];
            } else {
                for w in 0..4 {
                    row[w] |= words[idx * 4 + w];
                }
            }
        }
    }

    fn expand_packed_model(spec: &CompactBitsSpec, packed_bytes: &[u8], out: &mut [BitsRow]) {
        let count = out.len();
        let num_blocks = count.div_ceil(PACK_BLOCK_ROWS);
        let words: Vec<u32> = packed_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let lo_mask = if spec.ram_shift == 0 {
            0
        } else {
            (1_u64 << spec.ram_shift) - 1
        };
        for b in 0..num_blocks {
            let base = b * PACK_BLOCK_ROWS;
            let rows = PACK_BLOCK_ROWS.min(count - base);
            let p = &words[words[b] as usize..];
            let m_ram = &p[rows..rows + 8];
            let m_lo = &p[rows + 8..rows + 16];
            let m_hi = &p[rows + 16..rows + 24];
            let tot_ram: usize = m_ram.iter().map(|m| m.count_ones() as usize).sum();
            let tot_lo: usize = m_lo.iter().map(|m| m.count_ones() as usize).sum();
            let vals_ram = &p[rows + 24..];
            let vals_lo = &vals_ram[tot_ram..];
            let vals_hi = &vals_lo[tot_lo..];
            let mut r_idx = 0;
            let mut l_idx = 0;
            let mut h_idx = 0;
            for local in 0..rows {
                let warp = local >> 5;
                let bit = 1_u32 << (local & 31);
                let non_ram = u64::from(p[local]);
                let rv = if (m_ram[warp] & bit) != 0 {
                    let v = vals_ram[r_idx];
                    r_idx += 1;
                    u64::from(v)
                } else {
                    0
                };
                let lv = if (m_lo[warp] & bit) != 0 {
                    let v = vals_lo[l_idx];
                    l_idx += 1;
                    u64::from(v)
                } else {
                    0
                };
                let hv = if (m_hi[warp] & bit) != 0 {
                    let v = vals_hi[h_idx];
                    h_idx += 1;
                    u64::from(v)
                } else {
                    0
                };
                let digit = (non_ram & lo_mask)
                    | ((non_ram & !lo_mask) << spec.ram_bits)
                    | (rv << spec.ram_shift);
                let inc = lv | (hv << 32);
                out[base + local] = spec.expand_row(0, inc, digit);
            }
        }
    }

    fn overlay_sparse_model(
        dst: &mut [BitsRow],
        packed_bytes: &[u8],
        active_blocks: usize,
        word_mask: u32,
    ) {
        let (_, words_arr, k) = active_word_indices([
            u64::from(word_mask & 1 != 0),
            u64::from(word_mask & 2 != 0),
            u64::from(word_mask & 4 != 0),
            u64::from(word_mask & 8 != 0),
        ]);
        let words: Vec<u32> = packed_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for b in 0..active_blocks {
            let p = &words[words[b] as usize..];
            let block_row = (p[0] as usize) * PACK_BLOCK_ROWS;
            let lo_masks = &p[1..=(8 * k)];
            let hi_masks = &p[(1 + 8 * k)..=(16 * k)];
            let mut vals = &p[1 + 16 * k..];
            for j in 0..k {
                let lm = &lo_masks[8 * j..8 * (j + 1)];
                let hm = &hi_masks[8 * j..8 * (j + 1)];
                let tot_lo: usize = lm.iter().map(|m| m.count_ones() as usize).sum();
                let tot_hi: usize = hm.iter().map(|m| m.count_ones() as usize).sum();
                let lv = &vals[..tot_lo];
                let hv = &vals[tot_lo..tot_lo + tot_hi];
                vals = &vals[tot_lo + tot_hi..];
                let mut li = 0;
                let mut hi = 0;
                for local in 0..PACK_BLOCK_ROWS {
                    let warp = local >> 5;
                    let bit = 1_u32 << (local & 31);
                    let lo = if (lm[warp] & bit) != 0 {
                        let v = lv[li];
                        li += 1;
                        u64::from(v)
                    } else {
                        0
                    };
                    let high = if (hm[warp] & bit) != 0 {
                        let v = hv[hi];
                        hi += 1;
                        u64::from(v)
                    } else {
                        0
                    };
                    let row = block_row + local;
                    if row < dst.len() {
                        dst[row][words_arr[j]] |= lo | (high << 32);
                    }
                }
            }
        }
    }

    fn run_compact_model(
        host_rows: &[BitsRow],
        compact: &CompactIngressInputs<'_>,
        rects: &[Rect],
        tile_rows: usize,
    ) -> Vec<BitsRow> {
        let spec = CompactBitsSpec::from_inputs(compact).unwrap();
        let cycles = compact.inc.len();
        let total_rows = host_rows.len();
        let scratch_start = cycles - tile_rows;
        let slot_bytes = tile_rows * 16;
        let expand_end = compact
            .constant_tail
            .filter(|&tail| tail < cycles)
            .unwrap_or(cycles);
        let mut out = vec![[u64::MAX; 4]; total_rows];
        let native_rows = spec.sheets * cycles;
        if total_rows > native_rows {
            out[native_rows..total_rows].fill([0; 4]);
        }
        let mut buf = vec![0_u8; slot_bytes];
        for sheet in 0..spec.sheets {
            let sheet_limit = if sheet == 0 { scratch_start } else { cycles };
            let active = expand_end.min(sheet_limit);
            let mut row = 0;
            while row < active {
                let count = tile_rows.min(active - row);
                if sheet == 0 && spec.can_pack_digits {
                    if let Some(packed_bytes) = pack_native_tile(
                        &compact.inc[row..row + count],
                        &compact.digits[row..row + count],
                        spec.ram_shift,
                        spec.ram_bits,
                        &mut buf,
                    ) {
                        expand_packed_model(
                            &spec,
                            &buf[..packed_bytes],
                            &mut out[row..row + count],
                        );
                        row += count;
                        continue;
                    }
                }
                for r in row..row + count {
                    out[sheet * cycles + r] =
                        spec.expand_row(sheet, compact.inc[r], compact.digits[r]);
                }
                row += count;
            }
            if expand_end < sheet_limit {
                let pad =
                    spec.expand_row(sheet, compact.inc[expand_end], compact.digits[expand_end]);
                out[sheet * cycles + expand_end..sheet * cycles + sheet_limit].fill(pad);
            }
        }
        for plan in coalesce_phase2_segments(rects, scratch_start, cycles) {
            match plan {
                OverlayPlan::NarrowRect {
                    column,
                    log_columns,
                    start,
                    end,
                } => {
                    let rect = Rect {
                        column,
                        row: 0,
                        log_columns,
                        log_rows: 0,
                    };
                    let width = 1_usize << log_columns;
                    let max_strip = overlay_strip_capacity(width, slot_bytes);
                    let mut cur = start;
                    while cur < end {
                        let count = max_strip.min(end - cur);
                        let bytes = overlay_packed_bytes(width, count);
                        if let Some((first_row, trimmed_count, trimmed_bytes)) =
                            pack_narrow_rect_trimmed(
                                &host_rows[cur..cur + count],
                                column,
                                log_columns,
                                &mut buf[..bytes],
                            )
                        {
                            overlay_model(
                                &mut out[cur + first_row..cur + first_row + trimmed_count],
                                &buf[..trimmed_bytes],
                                &rect,
                            );
                        }
                        cur += count;
                    }
                }
                OverlayPlan::Masked { start, end, mask } => {
                    let (word_mask, words_arr, k) = active_word_indices(mask);
                    let words = &words_arr[..k];
                    let slot_words = slot_bytes / 4;
                    let mut cur = start;
                    while cur < end {
                        let win = MAX_OVERLAY_STRIP_ROWS.min(end - cur);
                        let strip = &host_rows[cur..cur + win];
                        let active_blocks = plan_sparse_overlay_window(strip, mask, words);
                        let mut idx = 0;
                        while idx < active_blocks.len() {
                            let mut end_idx = idx;
                            let mut sum_words = 0_usize;
                            while end_idx < active_blocks.len() {
                                let next_words =
                                    sum_words + (active_blocks[end_idx].1 as usize) + 1;
                                if next_words > slot_words {
                                    break;
                                }
                                sum_words = next_words;
                                end_idx += 1;
                            }
                            let batch = &active_blocks[idx..end_idx];
                            let bytes =
                                pack_sparse_overlay_batch(strip, mask, words, batch, &mut buf);
                            overlay_sparse_model(
                                &mut out[cur..cur + win],
                                &buf[..bytes],
                                batch.len(),
                                word_mask,
                            );
                            idx = end_idx;
                        }
                        cur += win;
                    }
                }
            }
        }
        let scratch_has_family = rects
            .iter()
            .any(|rect| rect_intersects_scratch(rect, scratch_start, cycles));
        if expand_end <= scratch_start && !scratch_has_family {
            let pad = spec.expand_row(0, compact.inc[expand_end], compact.digits[expand_end]);
            out[scratch_start..cycles].fill(pad);
        } else {
            out[scratch_start..cycles].copy_from_slice(&host_rows[scratch_start..cycles]);
        }
        out
    }

    fn growth_fixture(native: &[BitsRow], cycles: usize) -> (Vec<BitsRow>, [Rect; 3]) {
        let mut with_growth = Vec::with_capacity(cycles * 2);
        with_growth.extend_from_slice(native);
        with_growth.resize(cycles * 2, [0; 4]);
        let rects = [
            Rect {
                column: 188,
                row: 0,
                log_columns: 2,
                log_rows: 13,
            },
            Rect {
                column: 192,
                row: 0,
                log_columns: 6,
                log_rows: 14,
            },
            Rect {
                column: 128,
                row: cycles as u64,
                log_columns: 7,
                log_rows: 13,
            },
        ];
        for (i, row) in with_growth.iter_mut().enumerate().take(1 << 13) {
            row[2] |= ((i as u64) & 0xf) << (188 - 128);
        }
        for (i, row) in with_growth.iter_mut().enumerate().take(cycles) {
            if i % 3 == 0 {
                row[3] = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            }
        }
        for i in 0..(1 << 13) {
            with_growth[cycles + i][2] = (i as u64) ^ 0x55aa_55aa;
            with_growth[cycles + i][3] = (i as u64).wrapping_add(1);
        }
        (with_growth, rects)
    }

    // keep: (c) compact on-card BitsRow expansion and family rect overlay match host rows
    #[test]
    fn compact_ingress_model_matches_host_rows() {
        for configuration in [Configuration::RV64I, RELEASE_CONFIGURATION] {
            let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
                Program::ByteCopy,
                14,
                Program::ByteCopy.words(),
                3,
                ProgramMode::Committed,
                configuration,
            );
            let WitnessTraceRef::Narrow(trace) = witness.trace() else {
                unreachable!("fixture layout fits 64-bit digits");
            };
            let cycles = witness.cycle_count();
            let native = witness.bits();
            assert!(witness.layout().used_columns() <= 188);
            let compact = trace.compact_ingress_inputs(native).unwrap();
            let copied = native.to_vec();
            assert!(trace.compact_ingress_inputs(&copied).is_none());
            let tile_rows = tile_rows_for(cycles, 32 << 20).unwrap();
            let expanded = run_compact_model(native, &compact, &[], tile_rows);
            assert_eq!(expanded.as_slice(), native.as_ref());
            let (with_growth, rects) = growth_fixture(native, cycles);
            assert!(valid_rects(&rects, with_growth.len()));
            let got = run_compact_model(&with_growth, &compact, &rects, tile_rows);
            assert_eq!(got, with_growth);
        }
    }

    fn replay_staged_model(meta: &PackedIngressMeta, payload: &[u8]) -> Vec<BitsRow> {
        let mut out = vec![[u64::MAX; 4]; meta.total_rows];
        for op in &meta.ops {
            match *op {
                StagedIngressOp::Fill {
                    dst_row,
                    count,
                    row,
                } => out[dst_row..dst_row + count].fill(row),
                StagedIngressOp::ExpandPacked {
                    dst_row,
                    count,
                    payload_offset,
                } => {
                    expand_packed_model(
                        &meta.spec,
                        &payload[payload_offset..],
                        &mut out[dst_row..dst_row + count],
                    );
                }
                StagedIngressOp::ExpandRaw {
                    sheet,
                    dst_row,
                    count,
                    payload_offset,
                } => {
                    let bytes = &payload[payload_offset..];
                    let words: Vec<u64> = bytes[..count * if sheet == 0 { 16 } else { 8 }]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| u64::from_le_bytes(*c))
                        .collect();
                    let (inc, digits) = if sheet == 0 {
                        (&words[..count], &words[count..])
                    } else {
                        (&words[..0], &words[..count])
                    };
                    for (i, &digit) in digits.iter().enumerate() {
                        let inc_word = if sheet == 0 { inc[i] } else { 0 };
                        out[dst_row + i] =
                            meta.spec.expand_row(usize::from(sheet), inc_word, digit);
                    }
                }
                StagedIngressOp::OverlayRect {
                    dst_row,
                    count,
                    column,
                    width,
                    payload_offset,
                } => {
                    let rect = Rect {
                        column: column as usize,
                        row: 0,
                        log_columns: width.trailing_zeros(),
                        log_rows: 0,
                    };
                    let bytes = overlay_packed_bytes(width as usize, count);
                    overlay_model(
                        &mut out[dst_row..dst_row + count],
                        &payload[payload_offset..payload_offset + bytes],
                        &rect,
                    );
                }
                StagedIngressOp::OverlaySparse {
                    dst_row,
                    count,
                    active_blocks,
                    word_mask,
                    payload_offset,
                } => {
                    overlay_sparse_model(
                        &mut out[dst_row..dst_row + count],
                        &payload[payload_offset..],
                        active_blocks as usize,
                        word_mask,
                    );
                }
                StagedIngressOp::CopyTail {
                    dst_row,
                    count,
                    payload_offset,
                } => {
                    let words: Vec<u64> = payload[payload_offset..payload_offset + count * 32]
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|c| u64::from_le_bytes(*c))
                        .collect();
                    out[dst_row..dst_row + count].copy_from_slice(words.as_chunks::<4>().0);
                }
            }
        }
        out
    }

    // keep: (c) staged compact ingress packing and op replay match host rows bit-for-bit
    #[test]
    fn staged_compact_ingress_pack_matches_host_rows() {
        for configuration in [Configuration::RV64I, RELEASE_CONFIGURATION] {
            let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
                Program::ByteCopy,
                14,
                Program::ByteCopy.words(),
                3,
                ProgramMode::Committed,
                configuration,
            );
            let WitnessTraceRef::Narrow(trace) = witness.trace() else {
                unreachable!("fixture layout fits 64-bit digits");
            };
            let cycles = witness.cycle_count();
            let native = witness.bits();
            let compact = trace.compact_ingress_inputs(native).unwrap();
            let (with_growth, rects) = growth_fixture(native, cycles);
            let mut sink = VecSink::new(16 << 20, 1 << 20, 1 << 20, None);
            let meta =
                pack_compact_ingress_into(&with_growth, &compact, &rects, 32 << 20, &mut sink)
                    .unwrap()
                    .unwrap();
            assert_eq!(meta.cycles, cycles);
            let expected_end = compact
                .constant_tail
                .filter(|&t| t < cycles)
                .unwrap_or(cycles);
            assert_eq!(meta.expand_end, expected_end);
            let payload = sink.into_bytes();
            assert_eq!(replay_staged_model(&meta, &payload), with_growth);

            let mut tiny = VecSink::new(1024, 1 << 20, 1024, None);
            assert!(matches!(
                pack_compact_ingress_into(&with_growth, &compact, &rects, 32 << 20, &mut tiny),
                Err(StageAbort::Failed(_))
            ));
        }
    }

    // keep: (c) top-down staged payload offsets rebase and replay host rows bit-for-bit
    #[test]
    fn top_down_staged_offsets_rebase_and_replay_host_rows() {
        struct TopDownSink {
            floor: usize,
            initial_top: usize,
            top: usize,
            scratch: Vec<u8>,
            chunks: Vec<(usize, Vec<u8>)>,
        }
        impl IngressPayloadSink for TopDownSink {
            fn max_chunk_bytes(&self) -> usize {
                self.scratch.len()
            }
            fn write_op<M: Send>(
                &mut self,
                max_bytes: usize,
                fill: impl FnOnce(&mut [u8]) -> Result<Option<(usize, M)>, StageAbort> + Send,
            ) -> Result<Option<(usize, M)>, StageAbort> {
                let Some((actual, meta)) = fill(&mut self.scratch[..max_bytes])? else {
                    return Ok(None);
                };
                if actual == 0 {
                    return Ok(None);
                }
                let dst = reserve_top_down(&mut self.top, self.floor, actual)?;
                self.chunks.push((dst, self.scratch[..actual].to_vec()));
                Ok(Some((dst, meta)))
            }
            fn write_verbatim(&mut self, bytes: &[u8]) -> Result<usize, StageAbort> {
                let dst = reserve_top_down(&mut self.top, self.floor, bytes.len())?;
                self.chunks.push((dst, bytes.to_vec()));
                Ok(dst)
            }
        }

        let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            14,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            RELEASE_CONFIGURATION,
        );
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("fixture layout fits 64-bit digits");
        };
        let cycles = witness.cycle_count();
        let native = witness.bits();
        let compact = trace.compact_ingress_inputs(native).unwrap();
        let (with_growth, rects) = growth_fixture(native, cycles);
        let floor = 4096;
        let initial_top = floor + (16 << 20);
        let mut sink = TopDownSink {
            floor,
            initial_top,
            top: initial_top,
            scratch: vec![0_u8; 1 << 20],
            chunks: Vec::new(),
        };
        let mut meta =
            pack_compact_ingress_into(&with_growth, &compact, &rects, 32 << 20, &mut sink)
                .unwrap()
                .unwrap();
        let stage_offset = sink.top;
        let stage_len = sink.initial_top - stage_offset;
        assert!(stage_offset >= floor && stage_len > 0);
        rebase_op_offsets(&mut meta.ops, stage_offset).unwrap();
        let mut flat = vec![0_u8; stage_len];
        for (dst, data) in sink.chunks {
            let rel = dst - stage_offset;
            flat[rel..rel + data.len()].copy_from_slice(&data);
        }
        assert_eq!(replay_staged_model(&meta, &flat), with_growth);
    }

    // keep: (c) on-card compact ingress kernels reproduce host BitsRow bit-for-bit
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
    fn device_compact_ingress_matches_host_rows() {
        use crate::device::Shape;
        use crate::CudaBackend;

        let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            14,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            RELEASE_CONFIGURATION,
        );
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("fixture layout fits 64-bit digits");
        };
        let cycles = witness.cycle_count();
        let native = witness.bits();
        let compact = trace.compact_ingress_inputs(native).unwrap();
        let (with_growth, rects) = growth_fixture(native, cycles);
        let shape = Shape::new(cycles.ilog2(), 2, Vec::new());
        let backend = CudaBackend::new(0, &shape).unwrap();
        let session = backend.session(&shape).unwrap();
        let ctx = session.context();
        let offset = rows_offset(&ctx.device().plan, with_growth.len()).unwrap();
        let _claimed = stage_rows_compact(ctx, offset, &with_growth, compact, &rects)
            .unwrap()
            .unwrap();
        let mut got_words = vec![0_u64; with_growth.len() * 4];
        ctx.whir_download(&mut [(offset, &mut got_words)]).unwrap();
        assert_eq!(got_words.as_chunks::<4>().0, with_growth.as_slice());
    }

    // keep: (b) staged ingress survives Reduce/Open traffic and records Ingress H2D telemetry
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
    fn device_staged_ingress_survives_reduce_open_traffic_and_matches_host_rows() {
        use crate::device::telemetry::{Producer, Stage};
        use crate::device::{Shape, WarmPool, OPEN, REDUCE_CYCLES};
        use crate::CudaBackend;

        let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            14,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            RELEASE_CONFIGURATION,
        );
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("fixture layout fits 64-bit digits");
        };
        let cycles = witness.cycle_count();
        let native = witness.bits();
        let compact = trace.compact_ingress_inputs(native).unwrap();
        let (with_growth, rects) = growth_fixture(native, cycles);
        let rows: Arc<[BitsRow]> = Arc::from(with_growth);

        const REDUCE_WORDS: usize = 1 << 16;
        let mut shape_k = Shape::new(cycles.ilog2(), 2, Vec::new());
        let reduce_id = shape_k
            .table::<u64>(REDUCE_WORDS, REDUCE_CYCLES..=REDUCE_CYCLES)
            .unwrap();
        let open_id = shape_k.table::<u64>(1 << 14, OPEN..=OPEN).unwrap();
        let shape_next = Shape::new(cycles.ilog2(), 2, Vec::new());

        let warm = WarmPool::for_log_t(0, cycles.ilog2() as u8).unwrap();
        let backend = CudaBackend::new_from_warm(&warm, &shape_k).unwrap();
        let session_k = backend.session(&shape_k).unwrap();
        let ctx_k = session_k.context();
        let device_k = ctx_k.device_inner();
        let capacity = device_k.arena_capacity();
        let open_end =
            align_up_usize(backend.open_high_water() as usize, STAGED_PAYLOAD_ALIGN).unwrap();
        assert!(capacity > open_end + (1 << 20));

        let gate = Arc::new(ReduceGate::new());
        let (stage_offset, stage_len, h2d_bytes, meta) = std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                let pools = StagingPools {
                    pack: staging_pack_pool().unwrap(),
                    drain: post_reduce_staging_pack_pool().unwrap(),
                };
                let mut sink = HybridStageSink::new(
                    &device_k,
                    &gate,
                    pools,
                    open_end,
                    capacity,
                    rows.len() * 6,
                    None,
                );
                let mut meta = pack_compact_ingress_into(
                    &rows,
                    &compact,
                    &rects,
                    device_k.plan.upload_bytes(),
                    &mut sink,
                )
                .unwrap()
                .unwrap();
                sink.finish().unwrap();
                let stage_offset = sink.stage_offset();
                let stage_len = sink.stage_len();
                let h2d_bytes = sink.engine.total_h2d_bytes();
                assert!(stage_offset >= open_end);
                assert!(h2d_bytes > 0);
                rebase_op_offsets(&mut meta.ops, stage_offset).unwrap();
                (stage_offset, stage_len, h2d_bytes, meta)
            });

            let reduce_tbl = ctx_k.reserve(reduce_id, REDUCE_WORDS).unwrap();
            let reduce_fill = vec![0xa5a5_5a5a_u64; REDUCE_WORDS];
            ctx_k.write_host(&reduce_tbl, &reduce_fill).unwrap();
            drop(reduce_tbl);
            ctx_k.record_after_reduce().unwrap();
            gate.signal_ready();
            let open_tbl = ctx_k.reserve(open_id, 1 << 14).unwrap();
            let open_fill = vec![0xdead_beef_u64; 1 << 14];
            ctx_k.write_host(&open_tbl, &open_fill).unwrap();
            drop(open_tbl);
            gate.mark_uncontended();

            worker.join().unwrap()
        });
        let staged = StagedIngress {
            arena_addr: device_k.arena.addr(),
            arena_generation: device_k.arena_generation(),
            stage_offset,
            stage_len,
            h2d_bytes,
            rows: Arc::downgrade(&rows),
            total_rows: meta.total_rows,
            cycles: meta.cycles,
            expand_end: meta.expand_end,
            spec: meta.spec,
            rects: rects.to_vec(),
            ops: meta.ops,
        };
        drop(device_k);
        let ctx_k = ctx_k.clone();
        drop(session_k);
        ctx_k.finish_cut().unwrap();

        let backend = backend.replan(&shape_next).unwrap();
        let session_next = backend.session(&shape_next).unwrap();
        let ctx_next = session_next.context();
        let offset = rows_offset(&ctx_next.device().plan, rows.len()).unwrap();
        let (claimed, events) = telemetry::observe(Stage::Ingress, Producer::Batch, || {
            stage_rows_compact_or_staged(ctx_next, offset, &rows, compact, &rects, Some(staged))
        });
        let _claimed = claimed.unwrap().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].traffic.h2d_bytes, h2d_bytes);
        assert!(events[0].traffic.launches > 0);
        let mut got_words = vec![0_u64; rows.len() * 4];
        ctx_next
            .whir_download(&mut [(offset, &mut got_words)])
            .unwrap();
        assert_eq!(got_words.as_chunks::<4>().0, rows.as_ref());
    }

    // keep: (c) uncontended post-reduce direct staging tail reproduces host rows bit-for-bit
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "device suite: cargo nextest run --run-ignored only -p binary-jolt-cuda"]
    fn device_hybrid_staging_uncontended_direct_tail_matches_host_rows() {
        use crate::device::{Shape, WarmPool, OPEN, REDUCE_CYCLES};
        use crate::CudaBackend;

        let (_, _, witness, _) = program_words_fixture_with_facts::<WhirBits>(
            Program::ByteCopy,
            14,
            Program::ByteCopy.words(),
            3,
            ProgramMode::Committed,
            RELEASE_CONFIGURATION,
        );
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            unreachable!("fixture layout fits 64-bit digits");
        };
        let cycles = witness.cycle_count();
        let native = witness.bits();
        let compact = trace.compact_ingress_inputs(native).unwrap();
        let (with_growth, rects) = growth_fixture(native, cycles);
        let rows: Arc<[BitsRow]> = Arc::from(with_growth);

        const REDUCE_WORDS: usize = 1 << 16;
        let mut shape_k = Shape::new(cycles.ilog2(), 2, Vec::new());
        let reduce_id = shape_k
            .table::<u64>(REDUCE_WORDS, REDUCE_CYCLES..=REDUCE_CYCLES)
            .unwrap();
        let _open_id = shape_k.table::<u64>(1 << 14, OPEN..=OPEN).unwrap();
        let shape_next = Shape::new(cycles.ilog2(), 2, Vec::new());

        let warm = WarmPool::for_log_t(0, cycles.ilog2() as u8).unwrap();
        let backend = CudaBackend::new_from_warm(&warm, &shape_k).unwrap();
        let session_k = backend.session(&shape_k).unwrap();
        let ctx_k = session_k.context();
        let device_k = ctx_k.device_inner();
        let capacity = device_k.arena_capacity();
        let open_end =
            align_up_usize(backend.open_high_water() as usize, STAGED_PAYLOAD_ALIGN).unwrap();
        let reduce_tbl = ctx_k.reserve(reduce_id, REDUCE_WORDS).unwrap();
        let reduce_fill = vec![0x5a5a_a5a5_u64; REDUCE_WORDS];
        ctx_k.write_host(&reduce_tbl, &reduce_fill).unwrap();
        drop(reduce_tbl);
        ctx_k.record_after_reduce().unwrap();

        let gate = ReduceGate::new();
        gate.signal_ready();
        gate.mark_uncontended();
        let pools = StagingPools {
            pack: staging_pack_pool().unwrap(),
            drain: post_reduce_staging_pack_pool().unwrap(),
        };
        let mut sink = HybridStageSink::new(&device_k, &gate, pools, open_end, capacity, 0, None);
        let mut meta = pack_compact_ingress_into(
            &rows,
            &compact,
            &rects,
            device_k.plan.upload_bytes(),
            &mut sink,
        )
        .unwrap()
        .unwrap();
        sink.finish().unwrap();
        assert_eq!(sink.buffered_bytes, 0);
        assert_eq!(sink.engine.h2d_bytes_paced, 0);
        assert!(sink.engine.h2d_bytes_uncontended > 0);
        let stage_offset = sink.stage_offset();
        let stage_len = sink.stage_len();
        let h2d_bytes = sink.engine.total_h2d_bytes();
        rebase_op_offsets(&mut meta.ops, stage_offset).unwrap();
        drop(sink);

        let staged = StagedIngress {
            arena_addr: device_k.arena.addr(),
            arena_generation: device_k.arena_generation(),
            stage_offset,
            stage_len,
            h2d_bytes,
            rows: Arc::downgrade(&rows),
            total_rows: meta.total_rows,
            cycles: meta.cycles,
            expand_end: meta.expand_end,
            spec: meta.spec,
            rects: rects.to_vec(),
            ops: meta.ops,
        };
        drop(device_k);
        let ctx_k = ctx_k.clone();
        drop(session_k);
        ctx_k.finish_cut().unwrap();

        let backend = backend.replan(&shape_next).unwrap();
        let session_next = backend.session(&shape_next).unwrap();
        let ctx_next = session_next.context();
        let offset = rows_offset(&ctx_next.device().plan, rows.len()).unwrap();
        let _claimed =
            stage_rows_compact_or_staged(ctx_next, offset, &rows, compact, &rects, Some(staged))
                .unwrap()
                .unwrap();
        let mut got_words = vec![0_u64; rows.len() * 4];
        ctx_next
            .whir_download(&mut [(offset, &mut got_words)])
            .unwrap();
        assert_eq!(got_words.as_chunks::<4>().0, rows.as_ref());
    }

    // keep: (b) warm pending ingress latches joins, faults on panic or CUDA error,
    // and resets both staging pack pools; cold keeps head disposal and fallback.
    #[cfg(feature = "cuda")]
    #[test]
    #[expect(
        clippy::panic,
        reason = "simulates unwind with panicked staging ingress worker"
    )]
    fn warm_pending_ingress_reports_panics_cuda_status_and_resets_pack_pool_tls() {
        use crate::device::telemetry::DeviceTelemetry;
        use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault, WarmTeardownWatchdog};
        use std::any::Any;
        use std::panic::{catch_unwind, panic_any, AssertUnwindSafe};

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }

        #[derive(Default)]
        struct JoinWatchdogState {
            next_token: u64,
            request: Option<bool>,
            joins: Vec<u64>,
        }

        #[derive(Default)]
        struct JoinWatchdog {
            state: Mutex<JoinWatchdogState>,
            notify: Condvar,
        }

        impl WarmTeardownWatchdog for JoinWatchdog {
            fn latch_request(&self, fault: bool) {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                let needs_arm = match state.request {
                    None => true,
                    Some(is_fault) => fault && !is_fault,
                };
                if needs_arm {
                    state.request = Some(fault);
                    self.notify.notify_all();
                }
            }

            fn latch_request_join(&self) -> Option<u64> {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                state.next_token = state.next_token.wrapping_add(1);
                let token = state.next_token;
                state.joins.push(token);
                self.notify.notify_all();
                Some(token)
            }

            fn release_request_join(&self, token: u64) {
                let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(index) = state.joins.iter().position(|&id| id == token) {
                    let _ = state.joins.swap_remove(index);
                    self.notify.notify_all();
                }
            }

            fn enter_scoped(&self, _fault: bool) -> Box<dyn Any + Send> {
                Box::new(())
            }
        }

        let cold_dropped = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&cold_dropped);
        let cold_join = PendingIngress {
            gate: Arc::new(ReduceGate::new()),
            worker: Some(thread::spawn(move || -> Option<StagedIngress> {
                panic_any(DropFlag(flag));
            })),
            strict_teardown: false,
        }
        .join();
        assert!(matches!(cold_join, Ok(None)));
        assert!(cold_dropped.load(Ordering::Acquire));

        let watchdog = Arc::new(JoinWatchdog::default());
        let clean_fault = Arc::new(WarmRequestFault::default());
        let _clean_scope = WarmFaultScope::enter_with_watchdog(
            Arc::clone(&clean_fault),
            Arc::clone(&watchdog) as Arc<dyn WarmTeardownWatchdog>,
        );
        let saw_join_latch = Arc::new(AtomicBool::new(false));
        let worker_wd = Arc::clone(&watchdog);
        let worker_saw = Arc::clone(&saw_join_latch);
        let clean_join = PendingIngress {
            gate: Arc::new(ReduceGate::new()),
            worker: Some(thread::spawn(move || -> Option<StagedIngress> {
                let guard = worker_wd
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let (guard, _) = worker_wd
                    .notify
                    .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                        state.joins.is_empty()
                    })
                    .unwrap_or_else(PoisonError::into_inner);
                worker_saw.store(!guard.joins.is_empty(), Ordering::Release);
                None
            })),
            strict_teardown: true,
        }
        .join();
        assert!(matches!(clean_join, Ok(None)));
        assert!(saw_join_latch.load(Ordering::Acquire));
        assert_eq!(
            watchdog
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joins
                .len(),
            0
        );
        assert!(!clean_fault.is_faulted());

        let saw_drop_latch = Arc::new(AtomicBool::new(false));
        let clean_drop_gate = Arc::new(ReduceGate::new());
        let worker_wd = Arc::clone(&watchdog);
        let worker_saw = Arc::clone(&saw_drop_latch);
        let worker_gate = Arc::clone(&clean_drop_gate);
        drop(PendingIngress {
            gate: clean_drop_gate,
            worker: Some(thread::spawn(move || -> Option<StagedIngress> {
                let guard = worker_wd
                    .state
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let (guard, _) = worker_wd
                    .notify
                    .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                        state.joins.is_empty()
                    })
                    .unwrap_or_else(PoisonError::into_inner);
                worker_saw.store(
                    !guard.joins.is_empty() && worker_gate.is_cancelled(),
                    Ordering::Release,
                );
                None
            })),
            strict_teardown: true,
        });
        assert!(saw_drop_latch.load(Ordering::Acquire));
        assert_eq!(
            watchdog
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .joins
                .len(),
            0
        );
        assert!(!clean_fault.is_faulted());

        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter(Arc::clone(&fault));
        let warm_dropped = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&warm_dropped);
        let drop_gate = Arc::new(ReduceGate::new());
        let pending_gate = Arc::clone(&drop_gate);
        let warm_unwind = catch_unwind(AssertUnwindSafe(|| {
            let _pending = PendingIngress {
                gate: pending_gate,
                worker: Some(thread::spawn(move || -> Option<StagedIngress> {
                    panic_any(DropFlag(flag));
                })),
                strict_teardown: true,
            };
            panic!("simulated warm unwind");
        }));
        assert!(warm_unwind.is_err());
        assert!(drop_gate.is_cancelled());
        assert!(!warm_dropped.load(Ordering::Acquire));
        assert!(fault.is_faulted());

        let join_wd = Arc::new(JoinWatchdog::default());
        let join_fault = Arc::new(WarmRequestFault::default());
        let _join_scope = WarmFaultScope::enter_with_watchdog(
            Arc::clone(&join_fault),
            Arc::clone(&join_wd) as Arc<dyn WarmTeardownWatchdog>,
        );
        let warm_join = PendingIngress {
            gate: Arc::new(ReduceGate::new()),
            worker: Some(thread::spawn(|| -> Option<StagedIngress> {
                panic!("simulated staging worker panic");
            })),
            strict_teardown: true,
        }
        .join();
        assert_eq!(warm_join.unwrap_err(), STAGED_INGRESS_PANIC);
        assert!(join_fault.is_faulted());
        assert_eq!(
            join_wd
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .request,
            Some(true)
        );

        let cold_flag = AtomicBool::new(false);
        let status_fault = Arc::new(WarmRequestFault::default());
        let _status_scope = WarmFaultScope::enter(Arc::clone(&status_fault));
        assert!(!report_staging_cuda_status(
            false,
            &cold_flag,
            "cudaStreamSynchronize",
            1
        ));
        assert!(!cold_flag.load(Ordering::Acquire));
        assert!(!status_fault.is_faulted());

        let warm_flag = AtomicBool::new(false);
        assert!(!report_staging_cuda_status(
            true,
            &warm_flag,
            "cudaStreamSynchronize",
            1
        ));
        assert!(warm_flag.load(Ordering::Acquire));
        assert!(status_fault.is_faulted());

        prime_staging_pack_pool().unwrap();
        let expected_threads = staging_pack_pool().unwrap().current_num_threads()
            + post_reduce_staging_pack_pool()
                .unwrap()
                .current_num_threads();
        let _ = broadcast_staging_pack_pool(|| telemetry::attribute_local_h2d(64));
        let before = broadcast_staging_pack_pool(|| DeviceTelemetry::local().h2d_bytes);
        assert_eq!(before.len(), expected_threads);
        assert!(before.into_iter().all(|bytes| bytes >= 64));
        telemetry::reset_request_telemetry().unwrap();
        let after = broadcast_staging_pack_pool(|| DeviceTelemetry::local().h2d_bytes);
        assert_eq!(after.len(), expected_threads);
        assert!(after.into_iter().all(|bytes| bytes == 0));
    }

    // keep: (b) strict staged ingress faults host errors while keeping cancellations clean
    #[test]
    fn warm_staged_ingress_faults_actual_host_errors_not_cancellations() {
        use binary_jolt_prover::prover::{WarmFaultScope, WarmRequestFault};
        use std::sync::Arc;

        let fault = Arc::new(WarmRequestFault::default());
        let _scope = WarmFaultScope::enter(Arc::clone(&fault));

        record_stage_abort(true, StageAbort::Cancelled);
        record_stage_abort(false, StageAbort::Failed("cold failure ignored"));
        record_staging_worker_fault(false, "cold worker failure ignored");
        assert!(!fault.is_faulted());

        let mut top = 128;
        let overflow = reserve_top_down(&mut top, 96, 64);
        assert!(matches!(overflow, Err(StageAbort::Failed(_))));
        if let Err(abort) = overflow {
            record_stage_abort(true, abort);
        }
        assert!(fault.is_faulted());

        let worker_fault = Arc::new(WarmRequestFault::default());
        let _worker_scope = WarmFaultScope::enter(Arc::clone(&worker_fault));
        record_staging_worker_fault(true, "CUDA staged ingress offset rebase underflow");
        assert!(worker_fault.is_faulted());
    }
}
