use super::tables::{fill_table, Encoding};
use super::{column_sheets, ReductionError, BITS_LEGS};
use binary_jolt_arith::{fill_interleaved_subset_sums, BitsRow, ROW_WORDS, SHEET_COLUMNS};
use jolt_field::F128;

const ZERO: F128 = F128::from_raw(0);

/// Two linear maps of the sheet-major packed Bits rows of one cycle, compiled for the
/// device packed-row G pass. Column `c` is bit `c % 64` of word `c / 64`;
/// byte `b` contains columns `8*b..8*b+8`, low bit first.
///
/// Only bytes with a nonzero weight in at least one map are retained. Omitted
/// bytes contribute zero. The tables occupy at most `2*64*256` field elements.
#[derive(Clone, Debug)]
pub struct PackedBitsWeights {
    sheets: usize,
    bytes: Vec<u8>,
    tables: Vec<[F128; BITS_LEGS]>,
}

impl PackedBitsWeights {
    /// Rejects weights outside the admitted one- or two-sheet geometry.
    pub fn new(weights: &[Vec<F128>; BITS_LEGS]) -> Result<Self, ReductionError> {
        let sheets = column_sheets(weights[0].len()).ok_or(ReductionError::WeightLength {
            weight: 0,
            actual: weights[0].len(),
        })?;
        for (weight, values) in weights.iter().enumerate() {
            if values.len() != sheets * SHEET_COLUMNS {
                return Err(ReductionError::WeightLength {
                    weight,
                    actual: values.len(),
                });
            }
        }
        let mut bytes = Vec::new();
        let mut tables = Vec::new();
        for byte in 0..(32 * sheets) as u8 {
            let start = usize::from(byte) * 8;
            if weights
                .iter()
                .all(|weight| weight[start..start + 8].iter().all(|&value| value == ZERO))
            {
                continue;
            }
            bytes.push(byte);
            let offset = tables.len();
            tables.resize(offset + 256, [ZERO; BITS_LEGS]);
            fill_interleaved_subset_sums(
                &mut tables[offset..],
                (start..start + 8).map(|column| weights.each_ref().map(|weight| weight[column])),
            );
        }
        Ok(Self {
            sheets,
            bytes,
            tables,
        })
    }

    pub fn sheets(&self) -> usize {
        self.sheets
    }

    /// Active packed-byte indices, ascending and unique in `0..32*sheets`.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// For active byte slot `s` and byte value `v`, entry `256*s+v` contains
    /// the two sums of weights selected by `v` at columns `8*bytes[s]..+8`.
    pub fn tables(&self) -> &[[F128; BITS_LEGS]] {
        &self.tables
    }
}

struct SparseWord {
    start: usize,
    word: usize,
    mask: u64,
    weights: [F128; 64],
}

/// The increment is dense. Flags and one-hot columns outside it usually
/// select only a few weights per word, even when the map spans two sheets.
pub(super) struct PackedG {
    increment: Vec<[F128; BITS_LEGS]>,
    sparse: [Vec<SparseWord>; BITS_LEGS],
}

impl PackedG {
    pub(super) fn new(cycles: usize, weights: &[Vec<F128>; BITS_LEGS]) -> Self {
        let mut increment = Vec::with_capacity(8 * 256);
        for byte in 0..8 {
            fill_table(
                &mut increment,
                weights,
                &[0, 1],
                8 * byte,
                8,
                Encoding::Bits,
            );
        }
        let sparse = weights.each_ref().map(|leg| {
            leg.as_chunks::<64>()
                .0
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(index, weights)| {
                    let mask = weights.iter().enumerate().fold(0, |mask, (bit, &weight)| {
                        mask | (u64::from(weight != ZERO) << bit)
                    });
                    (mask != 0).then_some(SparseWord {
                        start: (index / ROW_WORDS) * cycles,
                        word: index % ROW_WORDS,
                        mask,
                        weights: *weights,
                    })
                })
                .collect()
        });
        Self { increment, sparse }
    }

    pub(super) fn tile(
        &self,
        rows: &[BitsRow],
        start: usize,
        len: usize,
        output: &mut [[F128; 256]; BITS_LEGS],
    ) {
        let [left, right] = output;
        let tables = &self.increment.as_chunks::<256>().0[..8];
        for ((a, b), row) in left.iter_mut().zip(right).zip(&rows[start..start + len]) {
            let word = row[0];
            let mut sums = [ZERO; BITS_LEGS];
            if word != 0 {
                let bytes = word.to_le_bytes();
                for i in 0..4 {
                    let [x, y] = tables[i][usize::from(bytes[i])];
                    sums[0] += x;
                    sums[1] += y;
                }
                if word >> 32 != 0 {
                    for i in 4..8 {
                        let [x, y] = tables[i][usize::from(bytes[i])];
                        sums[0] += x;
                        sums[1] += y;
                    }
                }
            }
            [*a, *b] = sums;
        }
        for (column, words) in output.iter_mut().zip(&self.sparse) {
            for word in words {
                let base = word.start + start;
                for (dst, row) in column.iter_mut().zip(&rows[base..base + len]) {
                    let mut bits = row[word.word] & word.mask;
                    while bits != 0 {
                        *dst += word.weights[bits.trailing_zeros() as usize];
                        bits &= bits - 1;
                    }
                }
            }
        }
    }
}
