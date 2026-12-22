//! Public endpoint weights `ω(i, b)` and the live-record mass.
//!
//! A GKR endpoint's weight is a sum of at most [`MAX_TERMS`] table-window
//! tensors ([`OmegaTensor`]): each is a coefficient times a public table over
//! the low records and bits of an aligned record window, times an equality
//! tensor on the window's remaining record coordinates. A scalar opcode-lane
//! source takes the bit-zero selector as its bit factor instead of 64 copies
//! of one value, whose sum would cancel in characteristic two.
//!
//! The bounded weight forms never expand a record
//! row into its own endpoint: a rank-one window term is a tensor with one
//! table row ([`OmegaTensor::word_window`], [`OmegaTensor::scalar_window`]),
//! and an arbitrary public table on an aligned window of at most
//! [`MAX_TERMS`] rows is one such term per nonzero row
//! ([`Omega::table_window`]).

use super::claims::SourceId;
use super::failure;
use super::gather::SOURCE_COUNT;
use crate::points::{eq, eq_index, equality_table};
use binary_jolt_arith::family::capacity::tile_charge;
use binary_jolt_arith::family::dyadic_tiles::DyadicTile as RecordTile;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::integer::MOpcode;
use jolt_field::{Field, One, Zero, F128};
use jolt_verifier::VerifierError;
#[cfg(test)]
use std::cell::Cell;
use std::collections::{btree_map::Entry, BTreeMap};
use std::sync::{Arc, OnceLock};
use thiserror::Error;
pub mod active;
#[path = "weight_recipe.rs"]
mod recipe;
#[path = "weights/tiles.rs"]
pub mod tiles;

pub use tiles::{tensor_intersection, weighted_prefix_mass, weighted_tile_mass};

/// The six low word-bit coordinates of a native source word.
pub const WORD_BITS: usize = 6;

/// Maximum translated tensors per provider, endpoint and word offset, before merging.
pub const MAX_TERMS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("compact weight has {terms} tensors, exceeding {MAX_TERMS}")]
pub struct TermLimit {
    pub terms: usize,
}

/// Charge every possible live prefix of this capacity before allocating weights.
pub fn term_charge(capacity: u32, windows_per_tile: usize) -> Result<usize, TermLimit> {
    let terms = windows_per_tile.saturating_mul(tile_charge(capacity) as usize);
    if terms > MAX_TERMS {
        return Err(TermLimit { terms });
    }
    Ok(terms)
}

/// Checks each list before merging and sizes the resulting claim.
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::bitz) struct TermBudget {
    terms: usize,
    lists: usize,
}

#[derive(Default)]
pub(super) struct SourceBudgets([Option<(SourceId, TermBudget)>; SOURCE_COUNT]);

impl SourceBudgets {
    pub(super) fn charge(&mut self, source: SourceId, count: usize) -> Result<(), VerifierError> {
        let slot = self
            .0
            .get_mut(source.code() as usize)
            .ok_or_else(|| failure("unknown bridge source"))?;
        let (_, budget) = slot.get_or_insert((source, TermBudget::default()));
        budget
            .add(count)
            .ok_or_else(|| failure("invalid translated endpoint size"))
    }

    pub(super) fn entries(self) -> Vec<(SourceId, TermBudget)> {
        self.0.into_iter().flatten().collect()
    }
}

impl TermBudget {
    pub(in crate::bitz) fn add(&mut self, terms: usize) -> Option<()> {
        if terms > MAX_TERMS {
            return None;
        }
        self.terms = self.terms.checked_add(terms)?;
        self.lists = self.lists.checked_add(1)?;
        Some(())
    }

    pub(in crate::bitz) fn total(&self) -> Option<usize> {
        self.total_for(self.lists)
    }

    pub(in crate::bitz) fn total_for(&self, declared: usize) -> Option<usize> {
        (self.lists <= declared && self.terms <= MAX_TERMS.checked_mul(declared)?)
            .then_some(self.terms)
    }
}

/// The bit coordinates of a compact weight table. A scalar table has one
/// entry per record and weighs the bit-zero selector `eq(0, b)`, so a
/// scalar source never sums 64 copies of one value, which would cancel in
/// characteristic two.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TableBits {
    Word,
    Scalar,
}

impl TableBits {
    pub const fn width(self) -> usize {
        match self {
            Self::Word => 1 << WORD_BITS,
            Self::Scalar => 1,
        }
    }
}

/// Maximum exponent of a compact bridge tensor's table, independent of the BitZ level size.
pub const COMPACT_TENSOR_LOG_LIMIT: u8 = 12;

/// Owned or shared prefix of a record-coordinate equality point.
/// Empty points allocate nothing; tile splits reuse the parent owner.
#[derive(Clone, Debug)]
pub(in crate::bitz) struct PointSlice {
    owner: Option<Arc<Vec<F128>>>,
    len: usize,
}

impl PointSlice {
    pub(in crate::bitz) fn new(point: Vec<F128>) -> Self {
        let len = point.len();
        let owner = (!point.is_empty()).then(|| Arc::new(point));
        Self { owner, len }
    }

    fn empty() -> Self {
        Self {
            owner: None,
            len: 0,
        }
    }

    pub(super) fn prefix(&self, len: usize) -> Self {
        let len = len.min(self.len);
        if len == 0 {
            Self::empty()
        } else {
            Self {
                owner: self.owner.as_ref().map(Arc::clone),
                len,
            }
        }
    }

    fn as_slice(&self) -> &[F128] {
        self.owner
            .as_deref()
            .and_then(|point| point.get(..self.len))
            .unwrap_or_default()
    }

    fn len(&self) -> usize {
        self.len
    }

    fn identity(&self) -> (usize, usize) {
        let ptr = self
            .owner
            .as_ref()
            .map_or(0, |point| Arc::as_ptr(point).addr());
        (ptr, self.len)
    }
}

impl PartialEq for PointSlice {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for PointSlice {}

/// `coefficient * table[bit + bit_width * (row + low_record)] * eq(point, high_record)`
/// on one aligned record window. The table has at most `2^COMPACT_TENSOR_LOG_LIMIT`
/// entries; the remaining record variables stay factored. This expresses an
/// EX row table without expanding a record row into a separate endpoint.
/// Tiles of one window keep its table and select their rows by `row`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OmegaTensor {
    pub coefficient: F128,
    start: usize,
    point: PointSlice,
    bits: TableBits,
    table: Arc<Vec<F128>>,
    row: usize,
    low_log: usize,
}

impl OmegaTensor {
    pub fn new(
        start: usize,
        point: Vec<F128>,
        bits: TableBits,
        table: Vec<F128>,
    ) -> Result<Self, VerifierError> {
        Self::with_shared_table(start, point, bits, Arc::new(table))
    }

    /// The rank-one term `eq(point, i - start) · eq(word, b)`: one word row on
    /// the aligned window at `start`.
    pub fn word_window(
        start: usize,
        point: Vec<F128>,
        word: &[F128; WORD_BITS],
    ) -> Result<Self, VerifierError> {
        let row = equality_table(word).map_err(|error| failure(error.to_string()))?;
        Self::new(start, point, TableBits::Word, row)
    }

    /// The rank-one membership weight `eq(point, i - start) · X^b`.
    pub(crate) fn packed_word_window(
        start: usize,
        point: Vec<F128>,
    ) -> Result<Self, VerifierError> {
        Self::with_shared_table(start, point, TableBits::Word, Arc::clone(Self::packing()))
    }

    fn packing() -> &'static Arc<Vec<F128>> {
        static PACKING: OnceLock<Arc<Vec<F128>>> = OnceLock::new();
        PACKING.get_or_init(|| {
            Arc::new(
                (0..TableBits::Word.width())
                    .map(|bit| F128::from_raw(1 << bit))
                    .collect(),
            )
        })
    }

    pub(super) fn membership_factor(&self, bits: &[F128]) -> Result<F128, VerifierError> {
        let factor = match self.bits {
            TableBits::Scalar => {
                bit_zero(bits)?
                    * self
                        .table()
                        .first()
                        .copied()
                        .ok_or_else(|| failure("empty membership table"))?
            }
            TableBits::Word => {
                if bits.len() != WORD_BITS || self.table() != Self::packing().as_slice() {
                    return Err(failure("expected packed immediate membership"));
                }
                // X^b factors over the six binary digits of b.
                bits.iter()
                    .enumerate()
                    .map(|(i, &r)| {
                        F128::one() + r * (F128::one() + F128::from_raw(1u128 << (1 << i)))
                    })
                    .product::<F128>()
            }
        };
        Ok(self.coefficient * factor)
    }

    fn scalar_unit() -> &'static Arc<Vec<F128>> {
        static UNIT: OnceLock<Arc<Vec<F128>>> = OnceLock::new();
        UNIT.get_or_init(|| Arc::new(vec![F128::one()]))
    }

    /// The rank-one term `eq(point, i - start) · eq(0, b)`: the bit-zero
    /// selector of a scalar source on the aligned window at `start`.
    pub fn scalar_window(start: usize, point: Vec<F128>) -> Result<Self, VerifierError> {
        Self::with_shared_table(
            start,
            point,
            TableBits::Scalar,
            Arc::clone(Self::scalar_unit()),
        )
    }

    /// This tensor with its coefficient multiplied by `coefficient`.
    #[must_use]
    pub fn scaled(mut self, coefficient: F128) -> Self {
        self.coefficient = coefficient * self.coefficient;
        self
    }

    pub(in crate::bitz) fn with_shared_table(
        start: usize,
        point: Vec<F128>,
        bits: TableBits,
        table: Arc<Vec<F128>>,
    ) -> Result<Self, VerifierError> {
        let low_log = Self::table_log(bits, table.len())?;
        Self::validated(start, PointSlice::new(point), bits, table, 0, low_log)
    }

    /// Rows `[row, row + 2^low_log)` of `table` on the aligned window at `start`.
    pub(in crate::bitz) fn on_rows(
        start: usize,
        point: PointSlice,
        bits: TableBits,
        table: Arc<Vec<F128>>,
        row: usize,
        low_log: usize,
    ) -> Result<Self, VerifierError> {
        let rows = Self::table_log(bits, table.len())?;
        if low_log > rows || !row.is_multiple_of(1 << low_log) || row >> rows != 0 {
            return Err(failure("a tile leaves its low weight table"));
        }
        Self::validated(start, point, bits, table, row, low_log)
    }

    fn validated(
        start: usize,
        point: PointSlice,
        bits: TableBits,
        table: Arc<Vec<F128>>,
        row: usize,
        low_log: usize,
    ) -> Result<Self, VerifierError> {
        let size = low_log
            .checked_add(point.len())
            .and_then(|log| u32::try_from(log).ok())
            .and_then(|log| 1usize.checked_shl(log))
            .ok_or_else(|| failure("weight window too wide"))?;
        if !start.is_multiple_of(size) {
            return Err(failure("a compact weight window is not aligned"));
        }
        Ok(Self {
            coefficient: F128::one(),
            start,
            point,
            bits,
            table,
            row,
            low_log,
        })
    }

    fn table_log(bits: TableBits, entries: usize) -> Result<usize, VerifierError> {
        if !entries.is_power_of_two()
            || entries > (1 << COMPACT_TENSOR_LOG_LIMIT)
            || entries < bits.width()
        {
            return Err(failure(
                "a compact weight table exceeds the BitZ row geometry",
            ));
        }
        Ok((entries / bits.width()).trailing_zeros() as usize)
    }

    pub fn start(&self) -> usize {
        self.start
    }
    pub fn point(&self) -> &[F128] {
        self.point.as_slice()
    }
    pub(in crate::bitz) fn point_owner(&self, len: usize) -> Option<&Arc<Vec<F128>>> {
        self.point
            .owner
            .as_ref()
            .filter(|p| p.len() == len && self.point.len == len)
    }
    pub fn bits(&self) -> TableBits {
        self.bits
    }
    pub fn table(&self) -> &[F128] {
        let width = self.bits.width();
        self.table
            .get(self.row * width..(self.row + self.low_records()) * width)
            .unwrap_or_default()
    }
    /// The shared table and the offset of this tensor's first entry in it.
    pub(in crate::bitz) fn table_owner(&self) -> (&Arc<Vec<F128>>, usize) {
        (&self.table, self.row * self.bits.width())
    }
    pub fn low_log(&self) -> usize {
        self.low_log
    }
    pub fn low_records(&self) -> usize {
        1 << self.low_log
    }
    pub fn local_log(&self) -> usize {
        self.low_log + self.point.len()
    }

    pub fn fits(&self, log_records: usize) -> bool {
        let width = self.local_log();
        log_records.checked_sub(width).is_some_and(|rest| {
            rest >= usize::BITS as usize || (self.start >> width) < (1usize << rest)
        })
    }

    /// One small bit table per low record, in record order. The prover can
    /// accumulate each group's source word in one pass through the records.
    pub fn bit_tables(&self) -> impl Iterator<Item = &[F128]> {
        self.table().chunks_exact(self.bits.width())
    }

    /// Each low record's bit row over the whole word: a word table's row, or a
    /// scalar entry `t` as `t · eq(0, b)`, which reads the word's lowest bit.
    pub fn word_rows(&self) -> impl Iterator<Item = [F128; 1 << WORD_BITS]> + '_ {
        self.bit_tables().map(|row| {
            let mut word = [F128::zero(); 1 << WORD_BITS];
            for (entry, &value) in word.iter_mut().zip(row) {
                *entry = value;
            }
            word
        })
    }

    /// The table contracted at `r_bit`, one coefficient per low record.
    pub fn fold_bits(&self, r_bit: &[F128]) -> Result<Vec<F128>, VerifierError> {
        Ok(fold_table(self.bits, self.table(), r_bit)?
            .into_iter()
            .map(|value| self.coefficient * value)
            .collect())
    }

    /// `low` is this tensor's table contracted at the bit point, without the coefficient.
    fn evaluate_folded(&self, record: &[F128], rows: &[F128]) -> Result<F128, VerifierError> {
        Ok(self.coefficient * self.evaluate_rows(record, rows)?)
    }

    pub fn evaluate(&self, record: &[F128], r_bit: &[F128]) -> Result<F128, VerifierError> {
        self.evaluate_rows(record, &self.fold_bits(r_bit)?)
    }

    fn evaluate_rows(&self, record: &[F128], rows: &[F128]) -> Result<F128, VerifierError> {
        Ok(self.record_factor(record)? * self.low_value(record, rows)?)
    }

    fn low_value(&self, record: &[F128], rows: &[F128]) -> Result<F128, VerifierError> {
        let low = record
            .get(..self.low_log)
            .ok_or_else(|| failure("compact weight wider than the record space"))?;
        let value = if low.is_empty() {
            rows.first().copied().unwrap_or_default()
        } else if let [r] = low {
            let &[a, b] = rows else {
                return Err(failure("a tile leaves its low weight table"));
            };
            crate::field::add_product(a, *r, a + b)
        } else if low.len() <= WORD_BITS {
            let mut buf = [F128::zero(); 1 << WORD_BITS];
            let low_weights = buf
                .get_mut(..(1usize << low.len()))
                .ok_or_else(|| failure("compact weight wider than the record space"))?;
            crate::points::fill_eq_table_slice(low, low_weights);
            crate::field::dot(low_weights, rows)
        } else {
            let low_weights = equality_table(low).map_err(|error| failure(error.to_string()))?;
            crate::field::dot(&low_weights, rows)
        };
        Ok(value)
    }

    fn record_factor(&self, record: &[F128]) -> Result<F128, VerifierError> {
        let (high, outside) = record
            .get(self.low_log..)
            .and_then(|rest| rest.split_at_checked(self.point.len()))
            .ok_or_else(|| failure("compact weight wider than the record space"))?;
        let value = eq(high, self.point()).map_err(|error| failure(error.to_string()))?;
        let index = self.start >> self.local_log();
        if outside.is_empty() && index == 0 {
            Ok(value)
        } else {
            Ok(value * eq_index(outside, index).map_err(|error| failure(error.to_string()))?)
        }
    }
}

#[derive(PartialEq, Eq)]
struct RecordIdentity {
    point: (usize, usize),
    start: usize,
    low_log: usize,
}

struct LaneTerm {
    record: RecordIdentity,
    factor: F128,
    table: (usize, usize, TableBits),
    value: F128,
}

#[derive(Default)]
struct BitWeights {
    scalar: Option<F128>,
    word: Option<Vec<F128>>,
}

impl BitWeights {
    fn weights(&mut self, bits: TableBits, r_bit: &[F128]) -> Result<&[F128], VerifierError> {
        match bits {
            TableBits::Scalar => {
                let scalar = match &mut self.scalar {
                    Some(value) => value,
                    slot @ None => slot.insert(bit_zero(r_bit)?),
                };
                Ok(std::slice::from_ref(scalar))
            }
            TableBits::Word => {
                if self.word.is_none() {
                    self.word = Some(word_weights(r_bit)?);
                }
                self.word
                    .as_deref()
                    .ok_or_else(|| failure("word-bit point does not have six coordinates"))
            }
        }
    }
}

enum FoldedTable {
    Single(F128),
    Rows { values: Vec<F128>, ready: Vec<bool> },
}

/// Cache for unscaled tensors at a single record and bit point. Clones keep
/// their table and point owners, while scaling changes only the coefficient.
/// Shared bit rows are contracted once per table owner and reused across windows.
#[derive(Default)]
pub(super) struct WeightContractions {
    // Adjacent lanes have the same tile order. Keep the last term at each
    // position and check its geometry and row owner before reusing either factor.
    values: Vec<LaneTerm>,
    tables: FoldedTables,
}

#[derive(Default)]
struct FoldedTables {
    folded: BTreeMap<(usize, TableBits), FoldedTable>,
    bit_weights: BitWeights,
}

impl FoldedTables {
    fn folded_rows(
        &mut self,
        tensor: &OmegaTensor,
        r_bit: &[F128],
    ) -> Result<&[F128], VerifierError> {
        let width = tensor.bits.width();
        let total_rows = tensor.table.len() / width;
        let table_key = (Arc::as_ptr(&tensor.table).addr(), tensor.bits);
        let range = tensor.row..tensor.row + tensor.low_records();
        if total_rows == 1 {
            let entry = match self.folded.entry(table_key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => {
                    let weights = self.bit_weights.weights(tensor.bits, r_bit)?;
                    entry.insert(FoldedTable::Single(contract(tensor.table(), weights)))
                }
            };
            let FoldedTable::Single(value) = entry else {
                return Err(failure("a tile leaves its low weight table"));
            };
            return Ok(std::slice::from_ref(value));
        }
        let entry = self
            .folded
            .entry(table_key)
            .or_insert_with(|| FoldedTable::Rows {
                values: vec![F128::zero(); total_rows],
                ready: vec![false; total_rows],
            });
        let FoldedTable::Rows { values, ready } = entry else {
            return Err(failure("a tile leaves its low weight table"));
        };
        let used = ready
            .get_mut(range.clone())
            .ok_or_else(|| failure("a tile leaves its low weight table"))?;
        let slice = values
            .get_mut(range.clone())
            .ok_or_else(|| failure("a tile leaves its low weight table"))?;
        if used.iter().any(|&done| !done) {
            let weights = self.bit_weights.weights(tensor.bits, r_bit)?;
            for ((slot, done), row) in slice
                .iter_mut()
                .zip(used.iter_mut())
                .zip(tensor.table().chunks_exact(width))
            {
                if !*done {
                    *slot = contract(row, weights);
                    *done = true;
                }
            }
        }
        Ok(slice)
    }
}

impl WeightContractions {
    pub(super) fn evaluate(
        &mut self,
        weight: &Omega,
        record: &[F128],
        bits: &[F128],
    ) -> Result<F128, VerifierError> {
        let mut sum = F128::zero();
        let terms = weight.table_tensors();
        self.values
            .reserve(terms.len().saturating_sub(self.values.len()));
        for (index, tensor) in terms.iter().enumerate() {
            let record_key = RecordIdentity {
                point: tensor.point.identity(),
                start: tensor.start,
                low_log: tensor.low_log,
            };
            let table = (Arc::as_ptr(&tensor.table).addr(), tensor.row, tensor.bits);
            let cached = self
                .values
                .get(index)
                .filter(|term| term.record == record_key);
            let factor = match cached {
                Some(term) => term.factor,
                None => tensor.record_factor(record)?,
            };
            let value = if let Some(term) = cached.filter(|term| term.table == table) {
                term.value
            } else {
                let rows = self.tables.folded_rows(tensor, bits)?;
                let value = factor * tensor.low_value(record, rows)?;
                let term = LaneTerm {
                    record: record_key,
                    factor,
                    table,
                    value,
                };
                if let Some(slot) = self.values.get_mut(index) {
                    *slot = term;
                } else {
                    self.values.push(term);
                }
                value
            };
            sum = crate::field::add_product(sum, tensor.coefficient, value);
        }
        Ok(sum)
    }
}

/// A public weight `ω(i, b)`: a sum of table-window tensors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Omega {
    tensors: Vec<OmegaTensor>,
}

impl Omega {
    pub(super) fn with_capacity(terms: usize) -> Self {
        Self {
            tensors: Vec::with_capacity(terms),
        }
    }

    /// A compact BitZ weight `Σ_k c_k T_k(i, b)` of `k <= MAX_TERMS` tensors;
    /// each is one bounded public table, not one endpoint per record row, and
    /// more tensors are refused rather than split across endpoints.
    pub fn tensors(tensors: Vec<OmegaTensor>) -> Result<Self, VerifierError> {
        if tensors.len() > MAX_TERMS {
            return Err(failure("too many compact weight tensors"));
        }
        Ok(Self { tensors })
    }

    pub(super) fn from_public_tiles(tensors: Vec<OmegaTensor>) -> Self {
        Self { tensors }
    }

    pub fn table_tensors(&self) -> &[OmegaTensor] {
        &self.tensors
    }

    pub fn term_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn fits(&self, log_records: usize) -> bool {
        self.tensors.iter().all(|tensor| tensor.fits(log_records))
    }

    /// A table-window weight `Σ_{i<n} table[i] [record = start + i] row(b)`:
    /// an arbitrary public table on the aligned window `[start, start + n)`,
    /// `n` a power of two of at most [`MAX_TERMS`] rows, times one bit row of
    /// `bits.width()` entries. Each nonzero row is one width-zero window term
    /// on the shared bit row, so the table stays one endpoint.
    pub fn table_window(
        start: usize,
        table: &[F128],
        bits: TableBits,
        row: Vec<F128>,
    ) -> Result<Self, VerifierError> {
        if row.len() != bits.width() {
            return Err(failure("a table window bit row does not match its bits"));
        }
        if !table.len().is_power_of_two() || table.len() > MAX_TERMS {
            return Err(failure(
                "a table window has a power-of-two length of at most MAX_TERMS rows",
            ));
        }
        if !start.is_multiple_of(table.len()) {
            return Err(failure("a table window start is not aligned to its size"));
        }
        let nonzero = table.iter().filter(|value| !value.is_zero()).count();
        if nonzero == 0 {
            return Ok(Self::default());
        }
        let row = Arc::new(row);
        let mut tensors = Vec::with_capacity(nonzero);
        for (index, &coefficient) in table.iter().enumerate() {
            if !coefficient.is_zero() {
                tensors.push(
                    OmegaTensor::on_rows(
                        start + index,
                        PointSlice::empty(),
                        bits,
                        Arc::clone(&row),
                        0,
                        0,
                    )?
                    .scaled(coefficient),
                );
            }
        }
        Ok(Self { tensors })
    }

    pub(super) fn scaled(mut self, coefficient: F128) -> Self {
        for term in &mut self.tensors {
            term.coefficient *= coefficient;
        }
        self
    }

    /// Appends `coefficient · other`, the per-source combination of
    /// endpoint weights by native source word.
    pub fn add_scaled(&mut self, coefficient: F128, other: &Self) {
        self.tensors
            .extend(other.tensors.iter().map(|tensor| OmegaTensor {
                coefficient: coefficient * tensor.coefficient,
                ..tensor.clone()
            }));
    }

    pub(super) fn try_add_scaled(
        &mut self,
        coefficient: F128,
        other: &Self,
    ) -> Result<(), TermLimit> {
        let terms = self.term_count().saturating_add(other.term_count());
        if terms > MAX_TERMS {
            return Err(TermLimit { terms });
        }
        self.add_scaled(coefficient, other);
        Ok(())
    }

    pub(in crate::bitz) fn push_tensor(&mut self, tensor: OmegaTensor) -> Result<(), TermLimit> {
        if self.term_count() >= MAX_TERMS {
            return Err(TermLimit {
                terms: self.term_count() + 1,
            });
        }
        self.tensors.push(tensor);
        Ok(())
    }

    fn intersections<'a>(
        &'a self,
        opcode: MOpcode,
        placement: &'a RecordPlacement,
    ) -> impl Iterator<Item = (&'a OmegaTensor, (usize, usize, usize))> + 'a {
        let tiles = placement
            .tiles()
            .iter()
            .filter(move |tile| tile.class_id == opcode);
        let intersection = |tile: &RecordTile<MOpcode>, start: usize, log: usize| {
            let local = tile.local_start as usize;
            let first = start.max(local);
            if first - start >= 1 << log || first - local >= 1 << tile.log_size {
                return None;
            }
            Some((
                first - start,
                tile.global_start as usize + first - local,
                log.min(tile.log_size as usize),
            ))
        };
        self.table_tensors().iter().flat_map(move |tensor| {
            tiles.clone().filter_map(move |tile| {
                intersection(tile, tensor.start(), tensor.local_log()).map(|range| (tensor, range))
            })
        })
    }

    pub(super) fn translated_len(
        &self,
        opcode: MOpcode,
        placement: &RecordPlacement,
    ) -> Result<usize, VerifierError> {
        let terms = self
            .intersections(opcode, placement)
            .take(MAX_TERMS + 1)
            .count();
        if terms > MAX_TERMS {
            return Err(failure("too many translated endpoint tensors"));
        }
        Ok(terms)
    }

    /// Restricts class-local windows to live ranks and changes their origin to the unified root.
    pub(crate) fn on_tiles(
        &self,
        opcode: MOpcode,
        placement: &RecordPlacement,
    ) -> Result<Self, VerifierError> {
        let mut mapped = Self::with_capacity(self.translated_len(opcode, placement)?);
        self.add_on_tiles(opcode, placement, F128::one(), &mut mapped)?;
        Ok(mapped)
    }

    pub(super) fn add_on_tiles(
        &self,
        opcode: MOpcode,
        placement: &RecordPlacement,
        coefficient: F128,
        mapped: &mut Self,
    ) -> Result<(), VerifierError> {
        let eq = |point: &[F128], index| {
            eq_index(point, index).map_err(|error| failure(error.to_string()))
        };
        for (tensor, (offset, global, log)) in self.intersections(opcode, placement) {
            if log == tensor.local_log() {
                mapped.tensors.push(OmegaTensor {
                    start: global,
                    ..tensor.clone().scaled(coefficient)
                });
                continue;
            }
            let low = tensor.low_log();
            let prefix_len = log.saturating_sub(low);
            let (_, fixed) = tensor
                .point()
                .split_at_checked(prefix_len)
                .ok_or_else(|| failure("compact weight wider than the record space"))?;
            let mut piece = OmegaTensor::on_rows(
                global,
                tensor.point.prefix(prefix_len),
                tensor.bits,
                Arc::clone(&tensor.table),
                tensor.row + (offset & ((1 << low) - 1)),
                log.min(low),
            )?;
            piece.coefficient =
                coefficient * tensor.coefficient * eq(fixed, offset >> log.max(low))?;
            mapped.tensors.push(piece);
        }
        Ok(())
    }

    /// Whether every term is a scalar-source term.
    pub fn is_scalar(&self) -> bool {
        self.tensors
            .iter()
            .all(|tensor| tensor.bits == TableBits::Scalar)
    }

    /// `ω~(ρ, r_bit)`.
    pub fn evaluate(&self, record: &[F128], r_bit: &[F128]) -> Result<F128, VerifierError> {
        if r_bit.len() != WORD_BITS {
            return Err(failure("word-bit point does not have six coordinates"));
        }
        let mut cache = FoldedTables::default();
        let mut sum = F128::zero();
        for group in self.tensors.chunk_by(|a, b| {
            a.row == b.row
                && a.low_log == b.low_log
                && a.bits == b.bits
                && Arc::ptr_eq(&a.table, &b.table)
        }) {
            let first = group.first().ok_or_else(|| failure("empty tensor group"))?;
            let rows = cache.folded_rows(first, r_bit)?;
            for tensor in group {
                sum += tensor.evaluate_folded(record, rows)?;
            }
        }
        Ok(sum)
    }
}

#[cfg(test)]
thread_local! {
    static ROW_CONTRACTIONS: Cell<usize> = const { Cell::new(0) };
}

/// The bit-zero selector `eq(0, r_bit)` a [`TableBits::Scalar`] entry weighs.
fn bit_zero(r_bit: &[F128]) -> Result<F128, VerifierError> {
    if r_bit.len() != WORD_BITS {
        return Err(failure("word-bit point does not have six coordinates"));
    }
    Ok(r_bit.iter().map(|&r| F128::one() - r).product())
}

/// The weights a [`TableBits::Word`] row contracts against at `r_bit`.
fn word_weights(r_bit: &[F128]) -> Result<Vec<F128>, VerifierError> {
    if r_bit.len() != WORD_BITS {
        return Err(failure("word-bit point does not have six coordinates"));
    }
    equality_table(r_bit).map_err(|error| failure(error.to_string()))
}

#[inline]
fn contract(row: &[F128], weights: &[F128]) -> F128 {
    #[cfg(test)]
    ROW_CONTRACTIONS.with(|count| count.set(count.get() + 1));
    crate::field::dot(row, weights)
}

/// Each `bits.width()`-entry row of `table` contracted at `r_bit`.
fn fold_table(bits: TableBits, table: &[F128], r_bit: &[F128]) -> Result<Vec<F128>, VerifierError> {
    let weights: &[F128] = match bits {
        TableBits::Word => &word_weights(r_bit)?,
        TableBits::Scalar => &[bit_zero(r_bit)?],
    };
    Ok(table
        .chunks_exact(bits.width())
        .map(|row| contract(row, weights))
        .collect())
}

/// `Σ_{i<n} eq(point, i)`: the extension of the live-record indicator
/// `live(i) = [i < n]` at `point`, with `O(len)` multiplications.
pub fn prefix_mass<F: Field>(point: &[F], live: usize) -> Result<F, VerifierError> {
    let records = u32::try_from(point.len())
        .ok()
        .and_then(|bits| 1_usize.checked_shl(bits))
        .ok_or_else(|| failure("record point too wide"))?;
    if live > records {
        return Err(failure("more live records than the record space holds"));
    }
    if live == records {
        return Ok(F::one());
    }
    // High coordinate first: the prefix [0, n) either stays in the low half,
    // or covers it and continues in the high half.
    let mut prefix = [F::zero(), F::one()];
    for (bit, &coordinate) in point.iter().enumerate().rev() {
        prefix = recipe::prefix_step(
            prefix,
            coordinate,
            F::one(),
            (live >> bit) & 1 != 0,
            |a, b| a + b,
            |a, b| a - b,
            |a, b| a * b,
        );
    }
    let [mass, _] = prefix;
    Ok(mass)
}

/// `Σ_{i>=live} eq(point, i)`, over the point's Boolean record space.
pub fn dummy_mass<F: Field>(point: &[F], live: usize) -> Result<F, VerifierError> {
    Ok(recipe::complement(
        F::one(),
        prefix_mass(point, live)?,
        |a, b| a - b,
    ))
}

#[cfg(test)]
mod tests;
