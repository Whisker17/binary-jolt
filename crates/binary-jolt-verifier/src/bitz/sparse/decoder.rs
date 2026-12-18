//! The public packed-REM shift/mask coefficient.

use jolt_field::{One, Zero, F128};
use std::collections::{btree_map::Entry, BTreeMap};

use super::SparseError;
use crate::bitz::bridge::weights::Omega;
use crate::field::add_product;
use crate::points::{eq, eq_index, equality_table};

/// The already-bound Q/G coefficient tensors. Their record variables remain
/// multilinear when the public shift/mask table is contracted at bit points.
#[derive(Clone, Debug)]
pub struct DecoderWeights {
    q: Omega,
    g: Omega,
    word_bits: usize,
    log_records: usize,
}

impl DecoderWeights {
    pub fn new(
        q: Omega,
        g: Omega,
        word_bits: usize,
        log_records: usize,
    ) -> Result<Self, SparseError> {
        if !matches!(word_bits, 32 | 64)
            || log_records >= usize::BITS as usize
            || !q.fits(log_records)
            || !g.fits(log_records)
        {
            return Err(SparseError::Weight);
        }
        Ok(Self {
            q,
            g,
            word_bits,
            log_records,
        })
    }

    pub fn word_bits(&self) -> usize {
        self.word_bits
    }

    pub fn log_records(&self) -> usize {
        self.log_records
    }

    /// Contracts the record coordinates first, before forming a shift/mask
    /// table. Work depends on the compact public tables, never the trace.
    pub fn contract_at(&self, record: &[F128]) -> Result<([F128; 64], [F128; 64]), SparseError> {
        if record.len() != self.log_records {
            return Err(SparseError::Shape);
        }
        Ok((contract(&self.q, record)?, contract(&self.g, record)?))
    }

    pub fn evaluate(
        &self,
        record: &[F128],
        bits: &[F128],
        position: &[F128],
    ) -> Result<F128, SparseError> {
        if !(self.word_bits.ilog2() as usize..=6).contains(&bits.len()) || position.len() != 6 {
            return Err(SparseError::Shape);
        }
        let (q, g) = self.contract_at(record)?;
        let bit_weights = equality_table(bits).map_err(|_| SparseError::Shape)?;
        let position_weights = equality_table(position).map_err(|_| SparseError::Shape)?;
        Ok(position_weights
            .iter()
            .take(self.word_bits)
            .enumerate()
            .map(|(k, &weight)| {
                weight
                    * column(&q, &g, self.word_bits, k)
                        .iter()
                        .zip(&bit_weights)
                        .map(|(&value, &bit_weight)| value * bit_weight)
                        .sum::<F128>()
            })
            .sum())
    }

    /// Prepares the public source rows and interns matching record factors.
    /// Columns are contracted and reused within a bounded record tile.
    pub fn bit_rows(&self) -> Result<DecoderBitWeights, SparseError> {
        let mut records = Vec::new();
        let mut groups = Vec::new();
        for (omega, quotient) in [(&self.q, true), (&self.g, false)] {
            for tensor in omega.table_tensors() {
                let record = RecordFactor::intern(
                    &mut records,
                    tensor.start(),
                    tensor.low_log(),
                    tensor.point(),
                );
                // A scalar table weighs each word's lowest bit.
                let rows = tensor.word_rows().collect();
                groups.push(BitGroup {
                    record,
                    quotient,
                    coefficient: tensor.coefficient,
                    rows,
                });
            }
        }
        Ok(DecoderBitWeights {
            records,
            groups,
            word_bits: self.word_bits,
            log_records: self.log_records,
        })
    }

    /// Contracts source-bit coordinates into bounded public position tables.
    pub fn position_rows(&self, bits: &[F128]) -> Result<DecoderPositionWeights, SparseError> {
        self.bit_rows()?.position_rows(bits)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RecordFactor {
    start: usize,
    low_log: usize,
    point: Vec<F128>,
}

impl RecordFactor {
    fn intern(records: &mut Vec<Self>, start: usize, low_log: usize, point: &[F128]) -> usize {
        if let Some(index) = records.iter().position(|record| {
            record.start == start && record.low_log == low_log && record.point == point
        }) {
            return index;
        }
        let index = records.len();
        records.push(Self {
            start,
            low_log,
            point: point.to_vec(),
        });
        index
    }

    fn row(&self, record: usize) -> Option<usize> {
        let local = record.checked_sub(self.start)?;
        let end = 1usize << (self.low_log + self.point.len());
        (local < end).then_some(local & ((1usize << self.low_log) - 1))
    }

    fn tile(&self, start: usize, len: usize) -> Result<Vec<F128>, SparseError> {
        let mut values = vec![F128::zero(); len];
        let end = start.checked_add(len).ok_or(SparseError::Shape)?;
        let first = start.max(self.start);
        let last = end.min(self.start + (1usize << (self.low_log + self.point.len())));
        if first >= last {
            return Ok(values);
        }
        let varying = ((last - first).ilog2() as usize)
            .saturating_sub(self.low_log)
            .min(self.point.len());
        let (low, high) = self
            .point
            .split_at_checked(varying)
            .ok_or(SparseError::Weight)?;
        let mut masses = equality_table(low).map_err(|_| SparseError::Weight)?;
        let fixed = eq_index(high, (first - self.start) >> (self.low_log + varying))
            .map_err(|_| SparseError::Weight)?;
        for mass in &mut masses {
            *mass *= fixed;
        }
        let mask = masses.len() - 1;
        for (slot, value) in values
            .get_mut(first - start..last - start)
            .ok_or(SparseError::Shape)?
            .iter_mut()
            .enumerate()
        {
            let index = ((first - self.start + slot) >> self.low_log) & mask;
            *value = *masses.get(index).ok_or(SparseError::Weight)?;
        }
        Ok(values)
    }
}

fn validate_tile(log_records: usize, start: usize, len: usize) -> Result<(), SparseError> {
    if !len.is_power_of_two()
        || len > 256
        || !start.is_multiple_of(len)
        || start
            .checked_add(len)
            .is_none_or(|end| end > 1usize << log_records)
    {
        return Err(SparseError::Shape);
    }
    Ok(())
}

fn tile_equalities(
    records: &[RecordFactor],
    start: usize,
    len: usize,
) -> Result<Vec<Vec<F128>>, SparseError> {
    records
        .iter()
        .map(|record| record.tile(start, len))
        .collect()
}

#[derive(Clone, Debug)]
struct BitGroup {
    record: usize,
    quotient: bool,
    coefficient: F128,
    rows: Vec<[F128; 64]>,
}

impl BitGroup {
    fn column(
        &self,
        row: usize,
        position: u8,
        prefix: &[F128],
        word_bits: usize,
    ) -> Result<Vec<F128>, SparseError> {
        let row = self.rows.get(row).ok_or(SparseError::Weight)?;
        let zero = [F128::zero(); 64];
        let (q, g) = if self.quotient {
            (row, &zero)
        } else {
            (&zero, row)
        };
        let values = column(q, g, word_bits, usize::from(position));
        if prefix == [F128::one()] {
            return Ok(values.to_vec());
        }
        Ok(values
            .chunks_exact(prefix.len())
            .map(|column| {
                column
                    .iter()
                    .zip(prefix)
                    .map(|(&value, &mass)| value * mass)
                    .sum()
            })
            .collect())
    }
}

/// Public source rows with shared record equalities. Each tile caches columns
/// for one group at a time, independently of the padded record capacity.
#[derive(Clone, Debug)]
pub struct DecoderBitWeights {
    records: Vec<RecordFactor>,
    groups: Vec<BitGroup>,
    word_bits: usize,
    log_records: usize,
}

/// The support of a checked decoder record factor in low-coordinate order.
pub struct DecoderRecordSupport<'a> {
    pub start: usize,
    pub low_log: usize,
    pub point: &'a [F128],
}

/// One group of source-bit rows and its shared record factor.
pub struct DecoderCoefficientGroup<'a> {
    pub factor: usize,
    pub coefficient: F128,
    pub source: DecoderSource,
    pub rows: &'a [[F128; 64]],
}

impl DecoderBitWeights {
    /// Interned record supports indexed by the coefficient groups.
    pub fn record_supports(&self) -> impl ExactSizeIterator<Item = DecoderRecordSupport<'_>> {
        self.records.iter().map(|factor| DecoderRecordSupport {
            start: factor.start,
            low_log: factor.low_log,
            point: &factor.point,
        })
    }

    /// Borrows the checked public rows before bit or position binding.
    pub fn coefficient_groups(&self) -> impl ExactSizeIterator<Item = DecoderCoefficientGroup<'_>> {
        self.groups.iter().map(|group| DecoderCoefficientGroup {
            factor: group.record,
            coefficient: group.coefficient,
            source: if group.quotient {
                DecoderSource::Quotient
            } else {
                DecoderSource::Gap
            },
            rows: &group.rows,
        })
    }

    /// Projects the prepared source rows after all source-bit coordinates bind.
    pub fn position_rows(&self, bits: &[F128]) -> Result<DecoderPositionWeights, SparseError> {
        if !(self.word_bits.ilog2() as usize..=6).contains(&bits.len()) {
            return Err(SparseError::Shape);
        }
        let bit_weights = equality_table(bits).map_err(|_| SparseError::Shape)?;
        let groups = self
            .groups
            .iter()
            .map(|group| PositionGroup {
                record: group.record,
                coefficient: group.coefficient,
                rows: group
                    .rows
                    .iter()
                    .map(|row| project_positions(row, group.quotient, self.word_bits, &bit_weights))
                    .collect(),
            })
            .collect();
        Ok(DecoderPositionWeights {
            records: self.records.clone(),
            groups,
            bound: 0,
            log_records: self.log_records,
        })
    }

    /// Contracts the public groups into flat prefix-contracted source-bit columns.
    /// `prefix` is the low-bit equality table. Tiles are aligned powers of two
    /// with at most 256 records. An absent position omits a zero advice word.
    pub fn columns_at_tile(
        &self,
        prefix: &[F128],
        start: usize,
        positions: &[Option<u8>],
    ) -> Result<Vec<F128>, SparseError> {
        validate_tile(self.log_records, start, positions.len())?;
        if !prefix.len().is_power_of_two()
            || prefix.len() > 32
            || positions.iter().flatten().any(|&position| position >= 64)
        {
            return Err(SparseError::Shape);
        }
        let equalities = tile_equalities(&self.records, start, positions.len())?;
        let width = 64 / prefix.len();
        let mut values = vec![F128::zero(); positions.len() * width];
        for group in &self.groups {
            let factor = self.records.get(group.record).ok_or(SparseError::Weight)?;
            let masses = equalities.get(group.record).ok_or(SparseError::Weight)?;
            let mut columns = BTreeMap::new();
            for (slot, (&position, &mass)) in positions.iter().zip(masses).enumerate() {
                let Some(position) = position else { continue };
                let Some(row) = factor.row(start + slot) else {
                    continue;
                };
                let coefficient = group.coefficient * mass;
                if coefficient.is_zero() {
                    continue;
                }
                let column = match columns.entry((row, position)) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => {
                        entry.insert(group.column(row, position, prefix, self.word_bits)?)
                    }
                };
                let values = values
                    .get_mut(slot * width..(slot + 1) * width)
                    .ok_or(SparseError::Shape)?;
                for (value, &public) in values.iter_mut().zip(column.iter()) {
                    if !public.is_zero() {
                        *value = add_product(*value, coefficient, public);
                    }
                }
            }
        }
        Ok(values)
    }
}

fn contract(omega: &Omega, record: &[F128]) -> Result<[F128; 64], SparseError> {
    let mut values = [F128::zero(); 64];
    for tensor in omega.table_tensors() {
        let (low, rest) = record
            .split_at_checked(tensor.low_log())
            .ok_or(SparseError::Weight)?;
        let (high, outside) = rest
            .split_at_checked(tensor.point().len())
            .ok_or(SparseError::Weight)?;
        let coefficient = tensor.coefficient
            * eq(high, tensor.point()).map_err(|_| SparseError::Weight)?
            * eq_index(outside, tensor.start() >> (tensor.low_log() + high.len()))
                .map_err(|_| SparseError::Weight)?;
        let low_weights = equality_table(low).map_err(|_| SparseError::Weight)?;
        for (row, &weight) in tensor.bit_tables().zip(&low_weights) {
            let coefficient = coefficient * weight;
            for (value, &bit) in values.iter_mut().zip(row) {
                *value = add_product(*value, coefficient, bit);
            }
        }
    }
    Ok(values)
}

/// The public coefficient source at an in-range Boolean vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoderSource {
    Quotient,
    Gap,
}

/// Returns the source and bit selected by the Boolean shift/mask rule.
/// Word-only tables are zero-extended on either axis in a six-bit prefix.
#[inline]
pub fn decoder_source(width: usize, position: usize, bit: usize) -> Option<(DecoderSource, usize)> {
    if position >= width || bit >= width {
        None
    } else if bit >= position {
        Some((DecoderSource::Quotient, bit - position))
    } else {
        Some((DecoderSource::Gap, bit))
    }
}

fn column(q: &[F128], g: &[F128], width: usize, position: usize) -> [F128; 64] {
    std::array::from_fn(|bit| match decoder_source(width, position, bit) {
        Some((DecoderSource::Quotient, index)) => q.get(index).copied().unwrap_or_default(),
        Some((DecoderSource::Gap, index)) => g.get(index).copied().unwrap_or_default(),
        None => F128::zero(),
    })
}

fn project_positions(
    values: &[F128],
    quotient: bool,
    width: usize,
    bit_weights: &[F128],
) -> Vec<F128> {
    let zero = [F128::zero(); 64];
    let (q, g) = if quotient {
        (values, zero.as_slice())
    } else {
        (zero.as_slice(), values)
    };
    (0..64)
        .map(|k| {
            column(q, g, width, k)
                .iter()
                .zip(bit_weights)
                .map(|(&value, &weight)| value * weight)
                .sum()
        })
        .collect()
}

#[derive(Clone, Debug)]
struct PositionGroup {
    record: usize,
    coefficient: F128,
    rows: Vec<Vec<F128>>,
}

/// Public Kdec tables after fixing the source-bit point. Only these bounded
/// public tables are folded during position rounds, never a 4096-entry table
/// per trace record.
#[derive(Clone, Debug)]
pub struct DecoderPositionWeights {
    records: Vec<RecordFactor>,
    groups: Vec<PositionGroup>,
    bound: usize,
    log_records: usize,
}

impl DecoderPositionWeights {
    fn visit_tile(
        &self,
        start: usize,
        len: usize,
        mut visit: impl FnMut(usize, &[F128], F128) -> Result<(), SparseError>,
    ) -> Result<(), SparseError> {
        let equalities = tile_equalities(&self.records, start, len)?;
        for group in &self.groups {
            let factor = self.records.get(group.record).ok_or(SparseError::Weight)?;
            let masses = equalities.get(group.record).ok_or(SparseError::Weight)?;
            for (slot, &mass) in masses.iter().enumerate() {
                if let Some(row) = factor.row(start + slot) {
                    let row = group.rows.get(row).ok_or(SparseError::Weight)?;
                    visit(slot, row, group.coefficient * mass)?;
                }
            }
        }
        Ok(())
    }

    /// Contracts the public groups for one aligned record tile at the selected
    /// remaining position suffixes, sharing each record equality table.
    pub fn pairs_at_tile(
        &self,
        start: usize,
        positions: &[Option<u8>],
    ) -> Result<Vec<[F128; 2]>, SparseError> {
        validate_tile(self.log_records, start, positions.len())?;
        if self.bound >= 6 || positions.iter().flatten().any(|&position| position >= 64) {
            return Err(SparseError::Shape);
        }
        let mut values = vec![[F128::zero(); 2]; positions.len()];
        self.visit_tile(start, positions.len(), |slot, row, coefficient| {
            if let Some(position) = positions.get(slot).copied().flatten() {
                let suffix = usize::from(position) >> (self.bound + 1);
                let pair = row
                    .get(2 * suffix..2 * suffix + 2)
                    .ok_or(SparseError::Weight)?;
                for (value, &entry) in values
                    .get_mut(slot)
                    .ok_or(SparseError::Shape)?
                    .iter_mut()
                    .zip(pair)
                {
                    *value += coefficient * entry;
                }
            }
            Ok(())
        })?;
        Ok(values)
    }

    /// The final public coefficient for each record in one aligned tile.
    pub fn values_at_tile(&self, start: usize, len: usize) -> Result<Vec<F128>, SparseError> {
        validate_tile(self.log_records, start, len)?;
        if self.bound != 6 {
            return Err(SparseError::Shape);
        }
        let mut values = vec![F128::zero(); len];
        self.visit_tile(start, len, |slot, row, coefficient| {
            *values.get_mut(slot).ok_or(SparseError::Shape)? +=
                coefficient * row.first().copied().ok_or(SparseError::Weight)?;
            Ok(())
        })?;
        Ok(values)
    }

    pub fn bind(&mut self, challenge: F128) -> Result<(), SparseError> {
        if self.bound >= 6 {
            return Err(SparseError::Shape);
        }
        for group in &mut self.groups {
            for row in &mut group.rows {
                let half = row.len() / 2;
                for index in 0..half {
                    let pair = row
                        .get(2 * index..2 * index + 2)
                        .ok_or(SparseError::Weight)?;
                    let value = pair.first().copied().ok_or(SparseError::Weight)?
                        + challenge * pair.iter().copied().sum::<F128>();
                    *row.get_mut(index).ok_or(SparseError::Weight)? = value;
                }
                row.truncate(half);
            }
        }
        self.bound += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "tests index fixed Boolean specification tables"
    )]

    use super::{DecoderWeights, SparseError};
    use crate::bitz::bridge::weights::{Omega, OmegaTensor, TableBits};
    use crate::points::{eq_index, equality_table};
    use jolt_field::{One, Zero, F128};
    use std::ops::Range;

    fn element(index: usize) -> F128 {
        F128::from_raw((index as u128 + 3) * 0x1234_5678_9abc_def1)
    }

    // keep: (c) Sparse decoder weights agree with dense shift masks
    #[test]
    fn decoder_is_the_boolean_shift_mask_extension() {
        let high = vec![element(19)];
        let q_table = (0..256).map(element).collect::<Vec<_>>();
        let g_table = (256..512).map(element).collect::<Vec<_>>();
        let omega = |table: Vec<F128>| {
            Omega::tensors(vec![OmegaTensor::new(
                0,
                high.clone(),
                TableBits::Word,
                table,
            )
            .unwrap()])
            .unwrap()
        };
        for (width, bit_rounds) in [(32, 5), (32, 6), (64, 6)] {
            let weights =
                DecoderWeights::new(omega(q_table.clone()), omega(g_table.clone()), width, 3)
                    .unwrap();
            let r_record = (31..34).map(element).collect::<Vec<_>>();
            let r_bit = (41..41 + bit_rounds).map(element).collect::<Vec<_>>();
            let r_position = (51..57).map(element).collect::<Vec<_>>();
            let record_mass = equality_table(&r_record).unwrap();
            let bit_mass = equality_table(&r_bit).unwrap();
            let position_mass = equality_table(&r_position).unwrap();
            let mut expected = F128::zero();
            let mut vertex_values = [F128::zero(); 8];
            for (record, &mass) in record_mass.iter().enumerate() {
                let high_factor = eq_index(&high, record >> 2).unwrap();
                let row = record & 3;
                for (t, &t_mass) in bit_mass.iter().enumerate().take(width) {
                    for (k, &k_mass) in position_mass.iter().enumerate().take(width) {
                        let coefficient = if t >= k {
                            q_table[64 * row + t - k]
                        } else {
                            g_table[64 * row + t]
                        };
                        vertex_values[record] += high_factor * t_mass * k_mass * coefficient;
                    }
                }
                expected += mass * vertex_values[record];
            }
            assert_eq!(
                weights.evaluate(&r_record, &r_bit, &r_position).unwrap(),
                expected
            );

            let mut public = weights.position_rows(&r_bit).unwrap();
            for &coordinate in &r_position {
                public.bind(coordinate).unwrap();
            }
            assert_eq!(
                public.values_at_tile(0, vertex_values.len()).unwrap(),
                vertex_values
            );
            if width == 32 {
                for k in 32..64 {
                    let position = (0..6)
                        .map(|bit| {
                            if k >> bit & 1 == 1 {
                                F128::one()
                            } else {
                                F128::zero()
                            }
                        })
                        .collect::<Vec<_>>();
                    assert!(weights
                        .evaluate(&r_record, &r_bit, &position)
                        .unwrap()
                        .is_zero());
                }
            }
        }
    }

    // keep: (e) Sparse decoder rejects invalid tile extents
    #[test]
    fn decoder_tiles_reject_invalid_extents() {
        let weights = DecoderWeights::new(Omega::default(), Omega::default(), 64, 9).unwrap();
        let bits = weights.bit_rows().unwrap();
        let unbound = bits.position_rows(&[F128::one(); 6]).unwrap();
        let mut bound = unbound.clone();
        for _ in 0..6 {
            bound.bind(F128::one()).unwrap();
        }

        let positions = [None; 512];
        for (start, len) in [(0, 512), (1, 2), (512, 2)] {
            assert!(matches!(
                bits.columns_at_tile(&[F128::one()], start, &positions[..len]),
                Err(SparseError::Shape)
            ));
            assert!(matches!(
                unbound.pairs_at_tile(start, &positions[..len]),
                Err(SparseError::Shape)
            ));
            assert!(matches!(
                bound.values_at_tile(start, len),
                Err(SparseError::Shape)
            ));
        }
        assert!(matches!(
            bound.values_at_tile(0, usize::MAX),
            Err(SparseError::Shape)
        ));
    }

    // keep: (c) Boolean tile coefficients agree with record-window masks
    #[test]
    fn tiled_decoder_coefficients_preserve_shift_masks_and_record_windows() {
        let mut q = Omega::tensors(vec![OmegaTensor::new(
            0,
            (11..15).map(element).collect(),
            TableBits::Word,
            (0..256).map(element).collect(),
        )
        .unwrap()])
        .unwrap();
        let window = |start, points: Range<usize>, bits: usize, coefficient| {
            let word = std::array::from_fn(|bit| element(bits + bit));
            let tensor = OmegaTensor::word_window(start, points.map(element).collect(), &word);
            Omega::tensors(vec![tensor.unwrap().scaled(element(coefficient))]).unwrap()
        };
        let repeated = window(16, 21..25, 31, 7);
        q.add_scaled(element(9), &repeated);
        let mut g = q.clone();
        g.add_scaled(element(10), &repeated);
        g.add_scaled(element(12), &window(64, 41..47, 51, 13));
        let bits = (71..77).map(element).collect::<Vec<_>>();
        let position_point = (81..87).map(element).collect::<Vec<_>>();
        for width in [32, 64] {
            let weights = DecoderWeights::new(q.clone(), g.clone(), width, 7).unwrap();
            let prepared = weights.bit_rows().unwrap();
            for depth in 0..6 {
                let prefix = equality_table(&bits[..depth]).unwrap();
                let suffix = equality_table(&bits[depth..]).unwrap();
                for start in (0..128).step_by(16) {
                    let positions: Vec<_> = (start..start + 16)
                        .map(|record| (record % 7 != 0).then_some([0, 31, 32, 47, 63][record % 5]))
                        .collect();
                    let columns = prepared
                        .columns_at_tile(&prefix, start, &positions)
                        .unwrap();
                    for (slot, (&position, column)) in positions
                        .iter()
                        .zip(columns.chunks_exact(suffix.len()))
                        .enumerate()
                    {
                        let actual = column
                            .iter()
                            .zip(&suffix)
                            .map(|(&a, &b)| a * b)
                            .sum::<F128>();
                        let expected = position.map_or(F128::zero(), |position| {
                            let record = (0..7)
                                .map(|bit| F128::from_raw(((start + slot) >> bit & 1) as u128))
                                .collect::<Vec<_>>();
                            let position = (0..6)
                                .map(|bit| {
                                    F128::from_raw((usize::from(position) >> bit & 1) as u128)
                                })
                                .collect::<Vec<_>>();
                            weights.evaluate(&record, &bits, &position).unwrap()
                        });
                        assert_eq!(
                            actual,
                            expected,
                            "width={width} depth={depth} record={}",
                            start + slot
                        );
                    }
                }
            }
            let mut positions = prepared.position_rows(&bits).unwrap();
            for (depth, &challenge) in position_point.iter().enumerate() {
                for start in (0..128).step_by(16) {
                    let selected = (start..start + 16)
                        .map(|record| Some([0, 31, 32, 47, 63][record % 5]))
                        .collect::<Vec<_>>();
                    let pairs = positions.pairs_at_tile(start, &selected).unwrap();
                    for (slot, (pair, selected)) in pairs.iter().zip(selected).enumerate() {
                        let record = (0..7)
                            .map(|bit| F128::from_raw(((start + slot) >> bit & 1) as u128))
                            .collect::<Vec<_>>();
                        for (endpoint, &actual) in pair.iter().enumerate() {
                            let mut point = (0..6)
                                .map(|bit| {
                                    F128::from_raw(
                                        (usize::from(selected.unwrap()) >> bit & 1) as u128,
                                    )
                                })
                                .collect::<Vec<_>>();
                            point[..depth].copy_from_slice(&position_point[..depth]);
                            point[depth] = F128::from_raw(endpoint as u128);
                            assert_eq!(actual, weights.evaluate(&record, &bits, &point).unwrap());
                        }
                    }
                }
                positions.bind(challenge).unwrap();
            }
            for start in (0..128).step_by(16) {
                for (slot, actual) in positions
                    .values_at_tile(start, 16)
                    .unwrap()
                    .into_iter()
                    .enumerate()
                {
                    let record = (0..7)
                        .map(|bit| F128::from_raw(((start + slot) >> bit & 1) as u128))
                        .collect::<Vec<_>>();
                    assert_eq!(
                        actual,
                        weights.evaluate(&record, &bits, &position_point).unwrap()
                    );
                }
            }
        }
    }
}
