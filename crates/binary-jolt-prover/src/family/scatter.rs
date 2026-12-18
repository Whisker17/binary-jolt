//! Row-band fused scatter for disjoint family rectangles in the committed table.

use std::ops::Range;

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::{BitsRow, SHEET_COLUMNS};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use tracing::field::Empty;

use crate::error::BinaryJoltProverError;

/// Default row-band height: 16,384 rows * 32 bytes = 512 KiB, fitting in per-core L2
/// while keeping band count and per-band dispatch low on a 2.15 GB (`2^26`-row) table.
const BASE_BAND_ROWS: usize = 16_384;

type BandWriteFn<'a> =
    Box<dyn Fn(&mut [BitsRow], usize) -> Result<(), BinaryJoltProverError> + Send + Sync + 'a>;

/// One validated rectangle scatter whose `write(slice, first_row)` populates
/// live cells for rectangle rows `first_row .. first_row + slice.len()`.
pub(crate) struct BandJob<'a> {
    rect_start: usize,
    rect_end: usize,
    live_end: usize,
    rows_per_record: usize,
    write: BandWriteFn<'a>,
}

impl<'a> BandJob<'a> {
    /// Builds a job covering the live prefix of `rect`, rounded up to whole records
    /// (`rows_per_record`) so every band slice begins and ends on a record boundary.
    pub(crate) fn new_live(
        total_rows: usize,
        rect: Rect,
        rows_per_record: usize,
        live_rows: usize,
        write: impl Fn(&mut [BitsRow], usize) -> Result<(), BinaryJoltProverError> + Send + Sync + 'a,
    ) -> Option<Self> {
        let cols = 1_usize.checked_shl(rect.log_columns)?;
        if rect.column.checked_add(cols)? > SHEET_COLUMNS {
            return None;
        }
        let rect_start = usize::try_from(rect.row).ok()?;
        let height = 1_usize.checked_shl(rect.log_rows)?;
        let rect_end = rect_start.checked_add(height)?;
        if rect_end > total_rows || rows_per_record == 0 || !rows_per_record.is_power_of_two() {
            return None;
        }
        let mask = rows_per_record - 1;
        let aligned_live = live_rows.checked_add(mask)? & !mask;
        if aligned_live > height {
            return None;
        }
        let live_end = rect_start.checked_add(aligned_live)?;
        Some(Self {
            rect_start,
            rect_end,
            live_end,
            rows_per_record,
            write: Box::new(write),
        })
    }

    fn rows_per_record(&self) -> usize {
        self.rows_per_record
    }

    fn apply(&self, slice: &mut [BitsRow], first_row: usize) -> Result<(), BinaryJoltProverError> {
        (self.write)(slice, first_row)
    }
}

/// Exact number of rectangle rows occupied by `live_len` records of width `2^log_width`.
pub(crate) fn live_row_count(
    rect_log_columns: u32,
    log_width: u32,
    live_len: usize,
) -> Option<usize> {
    if live_len == 0 {
        return Some(0);
    }
    if log_width >= rect_log_columns {
        let rows_per_record = 1_usize.checked_shl(log_width - rect_log_columns)?;
        live_len.checked_mul(rows_per_record)
    } else {
        let recs_per_row = 1_usize.checked_shl(rect_log_columns - log_width)?;
        Some(live_len.div_ceil(recs_per_row))
    }
}

/// Maps rectangle row range `first_row .. first_row + row_count` to its whole-record
/// range clamped to `live_len`. Callers guarantee `first_row` and `row_count` are
/// multiples of `1 << log_width.saturating_sub(rect_log_columns)`.
pub(crate) fn band_record_range(
    rect_log_columns: u32,
    log_width: u32,
    first_row: usize,
    row_count: usize,
    live_len: usize,
) -> Range<usize> {
    let (start, end) = if log_width >= rect_log_columns {
        let shift = log_width - rect_log_columns;
        (first_row >> shift, (first_row + row_count) >> shift)
    } else {
        let shift = rect_log_columns - log_width;
        (first_row << shift, (first_row + row_count) << shift)
    };
    start.min(live_len)..end.min(live_len)
}

/// Applies all prepared rectangle jobs across `values` in one parallel row-band pass.
///
/// Alignment invariant (independent of Rayon pool width):
/// - `band_rows` is a power of two at least `BASE_BAND_ROWS` and at least every job's
///   power-of-two `rows_per_record`, and never depends on `rayon::current_num_threads()`.
/// - Each dyadic rectangle has `rect_start` divisible by `height = 1 << rect.log_rows`,
///   and `live_end - rect_start` divisible by `rows_per_record`.
/// - When `height <= band_rows`, the rectangle lies inside a single band, so `first_row == 0`
///   and `slice.len() == live_end - rect_start`, a multiple of `rows_per_record`.
/// - When `height > band_rows`, both `rect_start` and every intersecting band start are
///   multiples of `band_rows` (hence `rows_per_record`), so `first_row` and
///   `min(live_end, band_end) - band_start` are exact multiples of `rows_per_record`.
pub(crate) fn execute_band_jobs(
    values: &mut [BitsRow],
    jobs: &[BandJob<'_>],
) -> Result<(), BinaryJoltProverError> {
    if jobs.is_empty() || values.is_empty() {
        return Ok(());
    }
    let max_rows_per_record = jobs.iter().map(BandJob::rows_per_record).max().unwrap_or(1);
    let band_rows = BASE_BAND_ROWS.max(max_rows_per_record);
    let span = tracing::info_span!(
        "mext.witness.committed_rows.scatter",
        jobs = jobs.len(),
        band_rows,
        active_bands = Empty,
    )
    .entered();

    if values.len() <= band_rows {
        let _ = span.record("active_bands", 1_usize);
        for job in jobs {
            if job.live_end > job.rect_start {
                job.apply(&mut values[job.rect_start..job.live_end], 0)?;
            }
        }
        return Ok(());
    }

    let all_aligned = values.len().is_multiple_of(band_rows)
        && jobs.iter().all(|job| {
            let height = job.rect_end - job.rect_start;
            if height <= band_rows {
                job.rect_start / band_rows == (job.rect_end - 1) / band_rows
            } else {
                job.rect_start.is_multiple_of(band_rows) && job.rect_end.is_multiple_of(band_rows)
            }
        });
    if !all_aligned {
        let _ = span.record("active_bands", 1_usize);
        for job in jobs {
            if job.live_end > job.rect_start {
                job.apply(&mut values[job.rect_start..job.live_end], 0)?;
            }
        }
        return Ok(());
    }

    let band_count = values.len() / band_rows;
    let mut counts = vec![0_usize; band_count];
    let mut total_pairs = 0_usize;
    for job in jobs {
        if job.live_end == job.rect_start {
            continue;
        }
        let first_band = job.rect_start / band_rows;
        let end_band = job.live_end.div_ceil(band_rows);
        for count in &mut counts[first_band..end_band] {
            *count += 1;
        }
        total_pairs += end_band - first_band;
    }
    if total_pairs == 0 {
        let _ = span.record("active_bands", 0_usize);
        return Ok(());
    }
    let mut offsets = Vec::with_capacity(band_count + 1);
    let mut cursor = 0_usize;
    let mut active_bands = 0_usize;
    offsets.push(0);
    for &count in &counts {
        if count != 0 {
            active_bands += 1;
        }
        cursor += count;
        offsets.push(cursor);
    }
    let _ = span.record("active_bands", active_bands);
    let mut write_pos = offsets[..band_count].to_vec();
    let mut job_ids = vec![0_u32; total_pairs];
    for (job_idx, job) in jobs.iter().enumerate() {
        if job.live_end == job.rect_start {
            continue;
        }
        let first_band = job.rect_start / band_rows;
        let end_band = job.live_end.div_ceil(band_rows);
        let id = job_idx as u32;
        for pos in &mut write_pos[first_band..end_band] {
            job_ids[*pos] = id;
            *pos += 1;
        }
    }

    values
        .par_chunks_mut(band_rows)
        .enumerate()
        .try_for_each(|(band_idx, band)| {
            let start = offsets[band_idx];
            let end = offsets[band_idx + 1];
            if start == end {
                return Ok(());
            }
            let band_start = band_idx * band_rows;
            let band_end = band_start + band.len();
            for &job_id in &job_ids[start..end] {
                let job = &jobs[job_id as usize];
                let slice_start = job.rect_start.saturating_sub(band_start);
                let slice_end = job.live_end.min(band_end) - band_start;
                let first_row = band_start.saturating_sub(job.rect_start);
                job.apply(&mut band[slice_start..slice_end], first_row)?;
            }
            Ok(())
        })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "row-band scatter parity fixtures must construct valid pools and jobs"
)]
mod tests {
    use super::{band_record_range, execute_band_jobs, live_row_count, BandJob};
    use crate::error::BinaryJoltProverError;
    use binary_jolt_arith::family::segments::Rect;
    use rayon::ThreadPoolBuilder;

    // keep: (c) fused row-band scatter matches serial across pool widths 1, 3, 12 and 20 with multi-row records and live-prefix clamping
    #[test]
    fn band_scatter_matches_serial_across_pool_widths() {
        let total_rows = 65_536;
        let tall_a = Rect {
            column: 0,
            row: 0,
            log_columns: 4,
            log_rows: 16,
        };
        let tall_b = Rect {
            column: 16,
            row: 0,
            log_columns: 4,
            log_rows: 16,
        };
        let sub_band = Rect {
            column: 32,
            row: 16_384 + 128,
            log_columns: 5,
            log_rows: 6,
        };
        let empty_live = Rect {
            column: 64,
            row: 32_768,
            log_columns: 6,
            log_rows: 15,
        };
        let live_a = 10_003;
        let live_b = 2;
        let live_sub = 25;
        let jobs = vec![
            BandJob::new_live(
                total_rows,
                tall_a,
                2,
                live_row_count(tall_a.log_columns, 5, live_a).unwrap(),
                move |slice, first_row| {
                    assert_eq!(first_row % 2, 0);
                    assert_eq!(slice.len() % 2, 0);
                    let range = band_record_range(4, 5, first_row, slice.len(), live_a);
                    for (local, rec) in range.enumerate() {
                        slice[local * 2][0] |= ((rec as u64) & 0xf) | 1;
                        slice[local * 2 + 1][0] |= (((rec >> 4) as u64) & 0xf) | 2;
                    }
                    Ok(())
                },
            )
            .unwrap(),
            BandJob::new_live(
                total_rows,
                tall_b,
                8192,
                live_row_count(tall_b.log_columns, 17, live_b).unwrap(),
                move |slice, first_row| {
                    assert_eq!(first_row % 8192, 0);
                    assert_eq!(slice.len() % 8192, 0);
                    let range = band_record_range(4, 17, first_row, slice.len(), live_b);
                    for (local, rec) in range.enumerate() {
                        slice[local * 8192][0] |= ((rec as u64 + 3) & 0xf) << 16;
                        slice[local * 8192 + 8191][0] |= ((rec as u64 + 5) & 0xf) << 16;
                    }
                    Ok(())
                },
            )
            .unwrap(),
            BandJob::new_live(
                total_rows,
                sub_band,
                1,
                live_row_count(sub_band.log_columns, 4, live_sub).unwrap(),
                move |slice, first_row| {
                    assert_eq!(first_row, 0);
                    let range = band_record_range(5, 4, first_row, slice.len(), live_sub);
                    for (local, rec) in range.enumerate() {
                        let shift = 32 + 16 * (local % 2);
                        slice[local / 2][0] |= ((rec as u64 + 1) & 0xffff) << shift;
                    }
                    Ok(())
                },
            )
            .unwrap(),
            BandJob::new_live(total_rows, empty_live, 1, 0, move |_, _| {
                Err(BinaryJoltProverError::OutputLayoutMismatch)
            })
            .unwrap(),
        ];
        let mut expected = vec![[0_u64; 4]; total_rows];
        for job in &jobs {
            if job.live_end > job.rect_start {
                job.apply(&mut expected[job.rect_start..job.live_end], 0)
                    .unwrap();
            }
        }
        for threads in [1, 3, 12, 20] {
            let mut actual = vec![[0_u64; 4]; total_rows];
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| execute_band_jobs(&mut actual, &jobs))
                .unwrap();
            assert_eq!(actual, expected, "mismatch at {threads} threads");
        }
    }

    // keep: (c) band height scales to max rows_per_record above BASE_BAND_ROWS and preserves record-stride alignment and zero dead tails across pool widths
    #[test]
    fn band_scatter_scales_band_height_and_preserves_dead_tail() {
        let total_rows = 131_072;
        let giant = Rect {
            column: 0,
            row: 0,
            log_columns: 2,
            log_rows: 17,
        };
        let keccak_like = Rect {
            column: 64,
            row: 0,
            log_columns: 6,
            log_rows: 17,
        };
        let live_giant = 3;
        let live_keccak = 4100;
        let keccak_rows = live_row_count(keccak_like.log_columns, 9, live_keccak).unwrap();
        assert_eq!(keccak_rows, live_keccak * 8);
        let jobs = vec![
            BandJob::new_live(
                total_rows,
                giant,
                32_768,
                live_row_count(giant.log_columns, 17, live_giant).unwrap(),
                move |slice, first_row| {
                    assert!(first_row.is_multiple_of(32_768));
                    assert!(slice.len().is_multiple_of(32_768));
                    let range = band_record_range(2, 17, first_row, slice.len(), live_giant);
                    for (local, rec) in range.enumerate() {
                        slice[local * 32_768][0] |= (rec as u64 + 1) & 0x3;
                        slice[local * 32_768 + 32_767][0] |= ((rec as u64 + 2) & 0x3) << 2;
                    }
                    Ok(())
                },
            )
            .unwrap(),
            BandJob::new_live(
                total_rows,
                keccak_like,
                8,
                keccak_rows,
                move |slice, first_row| {
                    assert!(first_row.is_multiple_of(8));
                    assert!(slice.len().is_multiple_of(8));
                    let range = band_record_range(6, 9, first_row, slice.len(), live_keccak);
                    for (local, rec) in range.enumerate() {
                        slice[local * 8][1] |= (rec as u64) | 1;
                        slice[local * 8 + 7][1] |= (rec as u64) ^ 0x55;
                    }
                    Ok(())
                },
            )
            .unwrap(),
        ];
        let mut expected = vec![[0_u64; 4]; total_rows];
        for job in &jobs {
            job.apply(&mut expected[job.rect_start..job.live_end], 0)
                .unwrap();
        }
        assert!(expected[live_giant * 32_768..]
            .iter()
            .all(|row| row[0] == 0));
        assert!(expected[keccak_rows..].iter().all(|row| row[1] == 0));
        for threads in [1, 3, 4, 12, 16, 20] {
            let mut actual = vec![[0_u64; 4]; total_rows];
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| execute_band_jobs(&mut actual, &jobs))
                .unwrap();
            assert_eq!(actual, expected, "mismatch at {threads} threads");
        }
    }
}
