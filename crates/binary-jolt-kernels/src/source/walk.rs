use super::validation::{GroupColumns, RowColumn, WitnessOutputs, MAX_COLUMNS, ROW_CHUNK};
use super::{
    check_validation_size, CycleSource, CycleValidation, GroupChunk, GroupData, GroupPlan,
    OptionalGroup, PrepareRequest, PreparedGroups, PresentGroup, SourceError, ValidatedTrace,
};
use crate::par::CycleChunks;
use rayon::prelude::*;
use std::{mem::size_of, sync::Arc};

impl<S: CycleSource> ValidatedTrace<S> {
    /// When `emit` is false, requested groups are planned and checked without
    /// allocating or writing their bytes.
    pub(super) fn prepare_with(
        source: Arc<S>,
        request: PrepareRequest,
        emit: bool,
    ) -> Result<(Self, PreparedGroups), SourceError> {
        let cycles = source.cycles();
        if !cycles.is_power_of_two() {
            return Err(SourceError::CycleCount { cycles });
        }
        let rows = source.bytecode_rows();
        if !rows.is_power_of_two() {
            return Err(SourceError::BytecodeRows { rows });
        }
        let columns = source.digit_columns();
        if columns > MAX_COLUMNS {
            return Err(SourceError::ColumnCapacity {
                columns,
                max_columns: MAX_COLUMNS,
            });
        }
        check_validation_size::<usize>(columns, "digit widths")?;
        check_validation_size::<RowColumn>(columns, "row digit cache columns")?;
        let mut widths = Vec::with_capacity(columns);
        let mut row_columns = Vec::new();
        let mut bounds = Vec::with_capacity(columns);
        for column in 0..columns {
            let bits = source.bits(column);
            if bits > 15 {
                return Err(SourceError::Width { column, bits });
            }
            widths.push(bits);
            let bound = 1 << bits;
            bounds.push(bound as u16);
            if source.by_row(column) {
                row_columns.push(RowColumn { column, bound });
            }
        }
        let cache_len =
            rows.checked_mul(row_columns.len())
                .ok_or(SourceError::ValidationScratchSize {
                    name: "row digit cache",
                    len: rows,
                    element_size: row_columns.len(),
                })?;
        check_validation_size::<u16>(cache_len, "row digit cache")?;
        let mut row_cache = (rows <= cycles).then(|| vec![0_u16; cache_len]);
        let mut groups = PreparedGroups {
            present: request
                .present
                .into_iter()
                .map(|columns| {
                    GroupPlan::new(columns, &widths, cycles, 8)
                        .map(|plan| PresentGroup(GroupData::allocate(plan, emit)))
                })
                .collect::<Result<_, _>>()?,
            optional: request
                .optional
                .into_iter()
                .map(|columns| {
                    GroupPlan::new(columns, &widths, cycles, 7)
                        .map(|plan| OptionalGroup(GroupData::allocate(plan, emit)))
                })
                .collect::<Result<_, _>>()?,
        };
        let mut present = vec![0_u16; columns];
        for group in &groups.present {
            for &column in &group.0.columns {
                present[column] = 1;
            }
        }
        let group_count = groups
            .present
            .iter()
            .filter(|g| !g.0.bytes.is_empty())
            .count()
            + groups
                .optional
                .iter()
                .filter(|g| !g.0.bytes.is_empty())
                .count();
        let witness_memory = emit && WitnessOutputs::select(columns, &row_columns, &groups);
        if !row_columns.is_empty() {
            let check_chunk = |chunk: usize, cache: &mut [u16]| {
                for (offset, output) in cache.chunks_exact_mut(row_columns.len()).enumerate() {
                    let row = chunk * ROW_CHUNK + offset;
                    for (slot, RowColumn { column, bound }) in output.iter_mut().zip(&row_columns) {
                        let digit = source.row_digit(*column, row);
                        if let Some(digit) = digit.filter(|digit| digit >= bound) {
                            return Some(SourceError::RowDigitRange {
                                column: *column,
                                row,
                                digit,
                                bound: *bound,
                            });
                        }
                        *slot = digit.map_or(0, |digit| (digit + 1) as u16);
                    }
                }
                None
            };
            // Sparse traces still validate every row, retaining only bounded scratch.
            let error = if let Some(cache) = &mut row_cache {
                cache
                    .par_chunks_mut(ROW_CHUNK * row_columns.len())
                    .enumerate()
                    .map(|(chunk, cache)| check_chunk(chunk, cache))
                    .find_first(Option::is_some)
            } else {
                (0..rows.div_ceil(ROW_CHUNK))
                    .into_par_iter()
                    .map_init(
                        || vec![0; ROW_CHUNK * row_columns.len()],
                        |cache, chunk| {
                            let len = (rows - chunk * ROW_CHUNK).min(ROW_CHUNK) * row_columns.len();
                            check_chunk(chunk, &mut cache[..len])
                        },
                    )
                    .find_first(Option::is_some)
            };
            if let Some(Some(error)) = error {
                return Err(error);
            }
        }
        let validation = CycleValidation {
            bounds: &bounds,
            present: &present,
            row_columns: &row_columns,
            witness_memory,
            row_cache: row_cache.as_deref(),
        };
        let geometry = CycleChunks::new(cycles.ilog2() as usize, 0)
            .map_err(|_| SourceError::CycleCount { cycles })?;
        let chunk_count = cycles / geometry.chunk_len();
        let validate = |chunk: usize, output: &mut [Option<GroupChunk<'_>>]| {
            let start = chunk * geometry.chunk_len();
            validation.validate_chunk(
                source.as_ref(),
                start..start + geometry.chunk_len(),
                rows,
                output,
            )
        };
        let error = if group_count == 0 {
            (0..chunk_count)
                .into_par_iter()
                .map(|chunk| validate(chunk, &mut []))
                .find_first(Result::is_err)
        } else {
            let len =
                chunk_count
                    .checked_mul(group_count)
                    .ok_or(SourceError::ValidationScratchSize {
                        name: "group chunk metadata",
                        len: chunk_count,
                        element_size: size_of::<GroupChunk<'_>>(),
                    })?;
            check_validation_size::<Option<GroupChunk<'_>>>(len, "group chunk metadata")?;
            let mut chunks: Vec<Option<GroupChunk<'_>>> =
                std::iter::repeat_with(|| None).take(len).collect();
            let views: Vec<_> = groups
                .present
                .iter_mut()
                .map(|group| (&group.0.columns[..], &mut group.0.bytes[..], false))
                .chain(
                    groups
                        .optional
                        .iter_mut()
                        .map(|group| (&group.0.columns[..], &mut group.0.bytes[..], true)),
                )
                .filter(|(_, bytes, _)| !bytes.is_empty())
                .collect();
            check_validation_size::<GroupColumns<'_>>(views.len(), "group plans")?;
            let plans: Vec<_> = views
                .iter()
                .map(|(columns, _, _)| GroupColumns::new(columns))
                .collect();
            for (group_index, ((columns, bytes, optional), plan)) in
                views.into_iter().zip(&plans).enumerate()
            {
                let stride = columns.len();
                for (slot, bytes) in chunks
                    .iter_mut()
                    .skip(group_index)
                    .step_by(group_count)
                    .zip(bytes.chunks_mut(geometry.chunk_len() * stride))
                {
                    *slot = Some(GroupChunk {
                        bytes,
                        columns: plan,
                        bias: u16::from(!optional),
                    });
                }
            }
            chunks
                .par_chunks_mut(group_count)
                .enumerate()
                .map(|(chunk, output)| validate(chunk, output))
                .find_first(Result::is_err)
        };
        if let Some(Err(error)) = error {
            return Err(error);
        }
        Ok((
            Self {
                source,
                #[cfg(feature = "test-utils")]
                witness_memory,
            },
            groups,
        ))
    }
}
