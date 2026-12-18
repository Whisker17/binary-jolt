use super::{FIELD_WORDS, PARTIALS, ROUND_BLOCKS, ROUND_FIELDS, SYMBOL_LOG, THREADS};
use crate::device::encoding::limbs;
use crate::error::CudaError;
#[cfg(all(test, feature = "cuda"))]
use binary_jolt_arith::lift::BitLinearMap;
use binary_jolt_kernels::packed::BytePlan;
use binary_jolt_verifier::points::equality_table;
use jolt_field::F128;

pub(super) const DESCRIPTOR_WORDS: usize = 6;
const MAX_TILES: usize = 64;
const TILE_FIELDS: usize = (8 << 20) / size_of::<u128>();
const LIFT_FIELDS: usize = (PARTIALS / 8) * 256;

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub(super) struct Projection {
    pub first_symbol: u64,
    pub rows: u64,
    pub columns: u64,
    pub row_base: u64,
    pub eq_base: u64,
    pub low: u64,
}

impl Projection {
    pub fn tiles(self) -> usize {
        (self.columns as usize)
            .div_ceil(THREADS)
            .min(MAX_TILES)
            .min((TILE_FIELDS / self.rows as usize).max(1))
    }

    pub fn encode(self) -> [u64; DESCRIPTOR_WORDS] {
        [
            self.first_symbol,
            self.rows,
            self.columns,
            self.row_base,
            self.eq_base,
            self.low,
        ]
    }
}

pub(super) struct Plan {
    pub terms: Vec<Projection>,
    pub row_weight_base: usize,
    pub rows: usize,
    pub symbols: usize,
    pub lengths: [usize; 6],
    pub endpoint: Projection,
}

impl Plan {
    pub(super) fn geometry(
        symbols: usize,
        terms: impl Iterator<Item = (usize, usize, usize)>,
    ) -> Result<Self, CudaError> {
        let invalid = CudaError::LaunchGeometry;
        if symbols < 2 || !symbols.is_power_of_two() {
            return Err(invalid);
        }
        let mut projections = Vec::with_capacity(terms.size_hint().0);
        let mut row_base = 0usize;
        let mut row_weight_base = 0usize;
        let endpoint = Projection {
            first_symbol: 0,
            rows: PARTIALS as u64,
            columns: symbols as u64,
            row_base: 0,
            eq_base: 0,
            low: 1 << (symbols.trailing_zeros() / 2),
        };
        let mut scratch = PARTIALS * endpoint.tiles();
        for (first_symbol, rows, column_log) in terms {
            let row_log = rows.trailing_zeros() as usize;
            let columns = 1usize
                .checked_shl(u32::try_from(column_log).map_err(|_| CudaError::LaunchGeometry)?)
                .ok_or(CudaError::LaunchGeometry)?;
            let span = (rows >> SYMBOL_LOG)
                .checked_mul(columns)
                .ok_or(CudaError::LaunchGeometry)?;
            if !rows.is_power_of_two()
                || row_log < SYMBOL_LOG
                || !first_symbol.is_multiple_of(span)
                || first_symbol
                    .checked_add(span)
                    .is_none_or(|end| end > symbols)
            {
                return Err(invalid);
            }
            let layout = BytePlan::new(rows).map_err(|_| CudaError::LaunchGeometry)?;
            let fields = layout
                .row_bytes()
                .checked_mul(8)
                .ok_or(CudaError::LaunchGeometry)?;
            let eq_base = row_weight_base;
            let low = 1 << (column_log / 2);
            row_weight_base = eq_base
                .checked_add(low + columns / low)
                .ok_or(CudaError::LaunchGeometry)?;
            let projection = Projection {
                first_symbol: first_symbol as u64,
                rows: fields as u64,
                columns: columns as u64,
                row_base: row_base as u64,
                eq_base: eq_base as u64,
                low: low as u64,
            };
            scratch = scratch.max(
                fields
                    .checked_mul(projection.tiles())
                    .ok_or(CudaError::LaunchGeometry)?,
            );
            projections.push(projection);
            row_base = row_base
                .checked_add(fields)
                .ok_or(CudaError::LaunchGeometry)?;
        }
        let largest_round = symbols.max(row_base);
        let (_, tiles) = round_geometry(largest_round);
        scratch = scratch.max(tiles * ROUND_FIELDS);
        let bank = largest_round
            .checked_mul(2 * FIELD_WORDS)
            .ok_or(CudaError::LaunchGeometry)?;
        let descriptor_words = projections
            .len()
            .max(1)
            .checked_mul(DESCRIPTOR_WORDS)
            .ok_or(CudaError::LaunchGeometry)?;
        let coefficient_fields = row_weight_base
            .checked_add(row_base)
            .ok_or(CudaError::LaunchGeometry)?;
        let endpoint_low = endpoint.low as usize;
        let endpoint_tables = endpoint_low + symbols / endpoint_low;
        let lengths = [
            descriptor_words,
            coefficient_fields
                .max(1)
                .checked_mul(FIELD_WORDS)
                .ok_or(CudaError::LaunchGeometry)?,
            LIFT_FIELDS.max(endpoint_tables) * FIELD_WORDS,
            bank,
            scratch
                .checked_mul(FIELD_WORDS)
                .ok_or(CudaError::LaunchGeometry)?,
            PARTIALS * FIELD_WORDS,
        ];
        Ok(Self {
            terms: projections,
            row_weight_base,
            rows: row_base,
            symbols,
            lengths,
            endpoint,
        })
    }

    pub fn round_geometry(&self, round: usize) -> (usize, usize, usize) {
        let (rows, depth) = if round < SYMBOL_LOG {
            (self.rows, round)
        } else {
            (self.symbols, round - SYMBOL_LOG)
        };
        let (pairs, tiles) = round_geometry(rows >> depth);
        (pairs, tiles, depth)
    }
}

fn round_geometry(active: usize) -> (usize, usize) {
    let pairs = active / 2;
    (pairs, pairs.div_ceil(THREADS).clamp(1, ROUND_BLOCKS))
}

pub(super) fn extend_split(out: &mut Vec<u64>, point: &[F128]) -> Result<usize, CudaError> {
    let (low, high) = point.split_at(point.len() / 2);
    for half in [low, high] {
        out.extend(
            equality_table(half)
                .map_err(|_| CudaError::LaunchGeometry)?
                .into_iter()
                .flat_map(limbs),
        );
    }
    Ok(1 << low.len())
}

#[cfg(all(test, feature = "cuda"))]
pub(super) fn lift_table(point: &[F128]) -> Result<Vec<u64>, CudaError> {
    let weights: [F128; PARTIALS] = equality_table(point)
        .map_err(|_| CudaError::LaunchGeometry)?
        .try_into()
        .map_err(|_| CudaError::LaunchGeometry)?;
    Ok(weights
        .as_chunks::<64>()
        .0
        .iter()
        .flat_map(|weights| {
            let map = BitLinearMap::new(weights);
            map.tables()
                .as_flattened()
                .iter()
                .copied()
                .flat_map(limbs)
                .collect::<Vec<_>>()
        })
        .collect())
}
