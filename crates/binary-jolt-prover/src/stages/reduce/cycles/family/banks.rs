use super::materialize::phi_bit_mask;
use super::read::{
    dot_phi_masked, BankGeometry, CompiledRead, ConstantCube, EqualityWeight, ProjectionPrefix,
    SourceRestriction,
};
use super::sources::{equality_range, WordSource, ZeroInterval};
use super::sumcheck;
use crate::error::BinaryJoltProverError;
use crate::stages::hosted::device::{FamilyBankRecipe, FamilyBankSpec};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::{fill_interleaved_subset_sums, BitsRow};
use binary_jolt_kernels::round::{bind_pair, quadratic as pair_quadratic};
use binary_jolt_verifier::stages::reduce::cycles::columns::COLUMNS_DEGREE;
use binary_jolt_verifier::stages::reduce::cycles::family::{FamilyMember, Window};
use jolt_field::{One, Zero, F128};
use jolt_kernels::KernelError;
use jolt_sumcheck::SumcheckError;
use rayon::prelude::*;
use std::collections::HashMap;

pub(super) type SiblingCache = HashMap<(usize, usize), [F128; 64]>;

pub(super) struct BankRecipe {
    pub(super) rect: Rect,
    /// The rectangle before Boolean point coordinates were folded into `rect`.
    pub(super) discovery: Rect,
    pub(super) slot_bits: usize,
    pub(super) point: Vec<F128>,
    pub(super) phi: Vec<[F128; 64]>,
}

impl BankRecipe {
    pub(super) fn device_view(&self, source_index: usize, log_t: usize) -> FamilyBankSpec<'_> {
        let row = self.rect.row as usize;
        let sheet_start = (row >> log_t) << log_t;
        FamilyBankSpec {
            rect: self.rect,
            slot_bits: self.slot_bits,
            source_index,
            sheet_start,
            word: self.rect.column / 64,
            phi: &self.phi,
            point: &self.point,
            // The entire interval is still backed by its original rows.
            pattern_start: row - sheet_start,
            pattern: &[],
            retained_rows: 1 << self.rect.log_rows,
        }
    }

    pub(super) fn add(
        &mut self,
        read: &CompiledRead<'_>,
        gamma: F128,
    ) -> Result<(), BinaryJoltProverError> {
        let (sheet_slot, sheet_weight) = read.sheet(self.rect)?;
        let gamma = gamma * sheet_weight;
        let column_bits = read.read.rect.log_columns as usize;
        let width = 1 << column_bits;
        let bank_column = self.rect.column;
        let mut accumulate = |local: usize, coefficient: F128| {
            let column = local & (width - 1);
            let slot = local >> column_bits;
            if slot >> self.slot_bits == sheet_slot && !read.read.omitted.contains(&column) {
                let bit = (read.read.rect.column + column) % 64;
                self.phi[slot & ((1 << self.slot_bits) - 1)][bit] += gamma * coefficient;
            }
        };
        if let Some((owner_bits, equalities)) = &read.column_records {
            let owner_bits = *owner_bits;
            let start = bank_column.saturating_sub(read.read.rect.column);
            let end = (bank_column + 64 - read.read.rect.column).min(width);
            for column in start..end {
                let owner_column = column & ((1 << owner_bits) - 1);
                if let Some(index) = owner_column.checked_sub(read.fixed) {
                    accumulate(
                        column,
                        read.coefficient(index) * equalities[column >> owner_bits],
                    );
                }
            }
            return Ok(());
        }
        let first = read.read.rect.column + (read.fixed & (width - 1));
        let start = bank_column.saturating_sub(first);
        let end = (bank_column + 64)
            .saturating_sub(first)
            .min(width)
            .min(read.table_len());
        if start >= end {
            return Ok(());
        }
        let first_slot = sheet_slot << self.slot_bits;
        let table_start = (first_slot << column_bits)
            .saturating_sub(read.fixed)
            .min(read.table_len());
        let table_end = (((first_slot + (1 << self.slot_bits)) << column_bits)
            .saturating_sub(read.fixed))
        .min(read.table_len());
        for slot in table_start / width..table_end.div_ceil(width) {
            for offset in start..end {
                let index = slot * width + offset;
                accumulate(read.fixed | index, read.coefficient(index));
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        self,
        rows: &[BitsRow],
        source_index: usize,
        source: WordSource,
    ) -> Result<ContractedBank, BinaryJoltProverError> {
        let phase = if self.slot_bits == 0 {
            let phi_mask = phi_bit_mask(&self.phi[0]);
            BankPhase::Projected {
                phi: Box::new(self.phi[0]),
                phi_mask,
                state: source
                    .materialize(
                        &self.phi[0],
                        self.point,
                        self.rect,
                        self.slot_bits,
                        rows,
                        &[],
                    )
                    .map_err(sumcheck)?,
            }
        } else {
            let equality = equality_range(
                &self.point,
                0,
                source.regions[0].retained_rows >> self.slot_bits,
            )?;
            BankPhase::Slots {
                phi: self.phi,
                values: SlotValues::Records(equality),
                point: self.point,
            }
        };
        Ok(ContractedBank {
            rect: self.rect,
            slot_bits: self.slot_bits,
            source_index,
            source,
            phase,
        })
    }
}

/// The member's reads, merged into one recipe per bank geometry and bank point.
pub(super) fn bank_recipes(
    member: &FamilyMember,
    geometry: BankGeometry,
) -> Result<Vec<BankRecipe>, BinaryJoltProverError> {
    let mut banks = Vec::new();
    visit_banks(
        member,
        geometry,
        true,
        |index, discovery, rect, point, compiled, (claim, _)| {
            if index == banks.len() {
                banks.push(BankRecipe {
                    rect,
                    discovery,
                    slot_bits: compiled.bank_slot_bits(),
                    point,
                    phi: vec![[F128::zero(); 64]; 1 << compiled.bank_slot_bits()],
                });
            }
            banks[index].add(compiled, member.gammas()[claim])
        },
    )?;
    Ok(banks)
}

pub(super) fn device_recipes(
    member: &FamilyMember,
    geometry: BankGeometry,
) -> Result<Vec<FamilyBankRecipe>, BinaryJoltProverError> {
    let mut banks = Vec::new();
    visit_banks(
        member,
        geometry,
        false,
        |index, _, rect, point, compiled, read| {
            if index == banks.len() {
                banks.push(FamilyBankRecipe {
                    rect,
                    slot_bits: compiled.bank_slot_bits(),
                    point,
                    reads: Vec::new(),
                });
            }
            banks[index].reads.push(read);
            Ok(())
        },
    )?;
    banks.sort_by_key(|bank| (bank.rect.row >> member.log_t(), bank.rect.column));
    Ok(banks)
}

fn visit_banks(
    member: &FamilyMember,
    geometry: BankGeometry,
    materialize: bool,
    mut visit: impl FnMut(
        usize,
        Rect,
        Rect,
        Vec<F128>,
        &CompiledRead<'_>,
        (usize, usize),
    ) -> Result<(), BinaryJoltProverError>,
) -> Result<(), BinaryJoltProverError> {
    let mut bank_ids = HashMap::new();
    for (claim_id, claim) in member.claims().iter().enumerate() {
        for (read_id, read) in claim.reads.iter().enumerate() {
            // Empty advice retains its claim and gamma but contributes no bank.
            let empty = match read.windows.as_slice() {
                [Window::Table(table), Window::Vertex(_)] => {
                    matches!(table.as_slice(), [value] if value.is_zero())
                }
                [Window::Table(table)] if matches!(geometry, BankGeometry::MOnly) => {
                    table.iter().all(Zero::is_zero)
                }
                _ => false,
            };
            if empty && !matches!(geometry, BankGeometry::FoldBoolean) {
                continue;
            }
            let compiled = CompiledRead::with_geometry(read, member.log_t(), geometry, materialize)
                .ok_or_else(|| {
                    sumcheck(SumcheckError::backend(
                        KernelError::<F128>::InvariantViolation {
                            reason: "family read has unsupported bank geometry or windows",
                        },
                    ))
                })?;
            for (discovery, rect, point) in compiled.banks() {
                let key = (
                    rect.column,
                    rect.row,
                    rect.log_rows,
                    compiled.bank_slot_bits(),
                    point.clone(),
                );
                let next = bank_ids.len();
                let bank = *bank_ids.entry(key).or_insert(next);
                visit(bank, discovery, rect, point, &compiled, (claim_id, read_id))?;
            }
        }
    }
    Ok(())
}

#[repr(align(64))]
struct SlotByteMap([[F128; 2]; 256]);

pub(super) struct SlotMaps {
    tables: Vec<SlotByteMap>,
}

impl SlotMaps {
    pub(super) fn new(weight: F128, low: &[F128; 64], high: &[F128; 64]) -> Self {
        let mut tables = Vec::with_capacity(8);
        for byte in 0..8 {
            tables.push(SlotByteMap([[F128::zero(); 2]; 256]));
            fill_interleaved_subset_sums(
                &mut tables[byte].0,
                (0..8).map(|bit| {
                    let column = 8 * byte + bit;
                    [weight * low[column], weight * (low[column] + high[column])]
                }),
            );
        }
        Self { tables }
    }

    #[inline]
    fn evaluate(&self, word: u64) -> [F128; 2] {
        if word == 0 {
            return [F128::zero(); 2];
        }
        let mut values = self.tables[0].0[(word & 0xff) as usize];
        for (byte, table) in self.tables.iter().enumerate().take(4).skip(1) {
            let [low, delta] = table.0[((word >> (8 * byte)) & 0xff) as usize];
            values[0] += low;
            values[1] += delta;
        }
        if word >> 32 != 0 {
            for (byte, table) in self.tables.iter().enumerate().skip(4) {
                let [low, delta] = table.0[((word >> (8 * byte)) & 0xff) as usize];
                values[0] += low;
                values[1] += delta;
            }
        }
        values
    }

    #[inline]
    pub(super) fn accumulate(&self, sums: &mut [F128; 3], low: u64, high: u64) {
        let [low_value, delta] = self.evaluate(low);
        let [low_difference, delta_difference] = self.evaluate(low ^ high);
        sums[0] += low_value;
        sums[1] += low_difference + delta;
        sums[2] += delta_difference;
    }
}

pub(super) enum BankState {
    Materialized {
        weight: EqualityWeight,
        intervals: Vec<ZeroInterval>,
        boxes: Vec<ConstantCube>,
    },
    Collapsed {
        weight: EqualityWeight,
        center: F128,
        sibling: Option<F128>,
    },
}

pub(super) enum SlotValues {
    Records(Vec<F128>),
    Projected(Vec<[F128; 64]>),
}

pub(super) fn fold_slots(slots: &mut Vec<[F128; 64]>, challenge: F128) {
    for pair in 0..slots.len() / 2 {
        let [low, high] = &mut slots.as_chunks_mut::<2>().0[pair];
        // The second output is low + challenge * (high + low).
        F128::transpose_butterfly_assign(high, low, challenge);
        slots[pair] = *low;
    }
    slots.truncate(slots.len() / 2);
}

enum BankPhase {
    Slots {
        phi: Vec<[F128; 64]>,
        values: SlotValues,
        point: Vec<F128>,
    },
    Projected {
        phi: Box<[F128; 64]>,
        phi_mask: u64,
        state: BankState,
    },
}

pub(super) struct ContractedBank {
    rect: Rect,
    slot_bits: usize,
    pub(super) source_index: usize,
    source: WordSource,
    phase: BankPhase,
}

impl ContractedBank {
    pub(super) fn device_view(&self) -> FamilyBankSpec<'_> {
        let (phi, point) = match &self.phase {
            BankPhase::Slots { phi, point, .. } => (phi.as_slice(), point.as_slice()),
            BankPhase::Projected { phi, state, .. } => {
                let weight = match state {
                    BankState::Materialized { weight, .. }
                    | BankState::Collapsed { weight, .. } => weight,
                };
                (
                    std::slice::from_ref(&**phi),
                    &weight.point[..self.rect.log_rows as usize],
                )
            }
        };
        let region = &self.source.regions[0];
        FamilyBankSpec {
            rect: self.rect,
            slot_bits: self.slot_bits,
            source_index: self.source_index,
            sheet_start: self.source.sheet_start,
            word: self.source.word,
            phi,
            point,
            pattern_start: region.start,
            pattern: &region.pattern,
            retained_rows: region.retained_rows,
        }
    }
}

impl BankState {
    fn bind(&mut self, challenge: F128) {
        match self {
            Self::Materialized {
                weight,
                intervals,
                boxes,
            } => {
                let products = intervals
                    .iter()
                    .map(|interval| interval.values.len().div_ceil(2))
                    .sum::<usize>();
                let _span = tracing::debug_span!(
                    "mext.reduce_cycles.hull.bind",
                    products,
                    retained_capacity = intervals
                        .iter()
                        .map(|interval| interval.values.capacity())
                        .sum::<usize>(),
                )
                .entered();
                weight.bind(challenge);
                intervals
                    .par_iter_mut()
                    .for_each(|interval| interval.bind(challenge));
                for cube in boxes {
                    cube.bind(challenge);
                }
            }
            Self::Collapsed {
                weight,
                center,
                sibling,
            } => {
                if let Some(other) = sibling.take() {
                    let (low, high) = if weight.point[weight.bound].is_zero() {
                        (*center, other)
                    } else {
                        (other, *center)
                    };
                    *center = bind_pair(low, high, challenge);
                }
                weight.bind(challenge);
            }
        }
    }

    fn collapse(&mut self, index: usize) -> Vec<ZeroInterval> {
        if let Self::Materialized {
            weight,
            intervals,
            boxes,
        } = self
        {
            let residual: F128 = intervals.iter().map(|interval| interval.at(index)).sum();
            let baseline: F128 = boxes.iter().map(|cube| cube.value).sum();
            let dropped = std::mem::take(intervals);
            *self = Self::Collapsed {
                weight: weight.clone(),
                center: residual + baseline,
                sibling: None,
            };
            return dropped;
        }
        Vec::new()
    }

    fn bind_and_collapse(&mut self, challenge: F128, index: usize) -> Vec<ZeroInterval> {
        if let Self::Materialized {
            weight,
            intervals,
            boxes,
        } = self
        {
            weight.bind(challenge);
            let residual: F128 = intervals
                .iter()
                .map(|interval| {
                    bind_pair(
                        interval.at(2 * index),
                        interval.at(2 * index + 1),
                        challenge,
                    )
                })
                .sum();
            for cube in boxes.iter_mut() {
                cube.bind(challenge);
            }
            let baseline: F128 = boxes.iter().map(|cube| cube.value).sum();
            let dropped = std::mem::take(intervals);
            *self = Self::Collapsed {
                weight: weight.clone(),
                center: residual + baseline,
                sibling: None,
            };
            return dropped;
        }
        Vec::new()
    }
}

impl ContractedBank {
    /// Returns `(source_index, sibling, phi_mask)` when this bank will read an
    /// early sibling (`round < cut`) on the upcoming `bind_and_coefficients`.
    pub(super) fn pending_sibling(
        &self,
        round: usize,
        challenge: Option<F128>,
        cut: usize,
    ) -> Option<(usize, usize, u64)> {
        if round >= cut {
            return None;
        }
        let own = &self.source.regions[0];
        let sibling = (own.start >> round) ^ 1;
        match &self.phase {
            BankPhase::Slots { phi, .. } => {
                if round == self.slot_bits && round == own.log_rows {
                    let mask = phi.iter().fold(0u64, |acc, slot| acc | phi_bit_mask(slot));
                    (mask != 0).then_some((self.source_index, sibling, mask))
                } else {
                    None
                }
            }
            BankPhase::Projected {
                phi_mask, state, ..
            } => {
                if *phi_mask == 0 {
                    return None;
                }
                let (weight, will_collapse) = match state {
                    BankState::Collapsed { weight, .. } => (weight, true),
                    BankState::Materialized { weight, .. } => (weight, round == own.log_rows),
                };
                if !will_collapse {
                    return None;
                }
                let scale = match challenge {
                    Some(c) => weight.scale * (F128::one() + weight.point[weight.bound] + c),
                    None => weight.scale,
                };
                (!scale.is_zero()).then_some((self.source_index, sibling, *phi_mask))
            }
        }
    }

    pub(super) fn bind(
        &mut self,
        challenge: F128,
        rows: &[BitsRow],
        bound: &[F128],
    ) -> Result<(), SumcheckError<F128>> {
        match &mut self.phase {
            BankPhase::Slots { phi, point, values } => {
                fold_slots(phi, challenge);
                if let SlotValues::Projected(slots) = values {
                    if bound.len() < self.slot_bits {
                        fold_slots(slots, challenge);
                    }
                }
                if bound.len() == self.slot_bits {
                    let phi_mask = phi_bit_mask(&phi[0]);
                    let phi = Box::new(phi[0]);
                    let state = self.source.materialize(
                        &phi,
                        std::mem::take(point),
                        self.rect,
                        self.slot_bits,
                        rows,
                        bound,
                    )?;
                    self.phase = BankPhase::Projected {
                        phi,
                        phi_mask,
                        state,
                    };
                }
            }
            BankPhase::Projected { state, .. } => state.bind(challenge),
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "fused bind+coefficients mirrors the separate calls plus shared caches"
    )]
    pub(super) fn bind_and_coefficients(
        &mut self,
        challenge: Option<F128>,
        rows: &[BitsRow],
        bound: &[F128],
        source: &SourceRestriction,
        prefix: Option<&ProjectionPrefix<'_>>,
        siblings: Option<&SiblingCache>,
        retired: &mut Vec<ZeroInterval>,
    ) -> Result<[F128; COLUMNS_DEGREE + 1], SumcheckError<F128>> {
        let Some(challenge) = challenge else {
            return self.coefficients(rows, bound, source, prefix, siblings, retired);
        };
        let own = &self.source.regions[0];
        let round = bound.len();
        match &mut self.phase {
            BankPhase::Slots { .. } => {
                self.bind(challenge, rows, bound)?;
                self.coefficients(rows, bound, source, prefix, siblings, retired)
            }
            BankPhase::Projected { state, .. } => {
                let index = own.start >> round;
                if round == own.log_rows && matches!(state, BankState::Materialized { .. }) {
                    retired.extend(state.bind_and_collapse(challenge, index));
                    return self.coefficients(rows, bound, source, prefix, siblings, retired);
                }
                match state {
                    BankState::Materialized {
                        weight,
                        intervals,
                        boxes,
                    } => {
                        weight.bind(challenge);
                        for cube in boxes.iter_mut() {
                            cube.bind(challenge);
                        }
                        if weight.scale.is_zero() {
                            intervals
                                .par_iter_mut()
                                .for_each(|interval| interval.bind(challenge));
                            return Ok([F128::zero(); 3]);
                        }
                        weight.bind_and_hull_coefficients(challenge, intervals, boxes)
                    }
                    BankState::Collapsed { .. } => {
                        state.bind(challenge);
                        self.coefficients(rows, bound, source, prefix, siblings, retired)
                    }
                }
            }
        }
    }

    pub(super) fn coefficients(
        &mut self,
        rows: &[BitsRow],
        bound: &[F128],
        source: &SourceRestriction,
        prefix: Option<&ProjectionPrefix<'_>>,
        siblings: Option<&SiblingCache>,
        retired: &mut Vec<ZeroInterval>,
    ) -> Result<[F128; COLUMNS_DEGREE + 1], SumcheckError<F128>> {
        let own = &self.source.regions[0];
        match &mut self.phase {
            BankPhase::Projected {
                phi,
                phi_mask,
                state,
            } => {
                let round = bound.len();
                let index = own.start >> round;
                if round == own.log_rows {
                    retired.extend(state.collapse(index));
                }
                match state {
                    BankState::Materialized {
                        weight,
                        intervals,
                        boxes,
                    } => weight.hull_coefficients(intervals, boxes),
                    BankState::Collapsed {
                        weight,
                        center,
                        sibling,
                    } => {
                        if weight.scale.is_zero() {
                            return Ok([F128::zero(); 3]);
                        }
                        let other = if *phi_mask == 0 {
                            F128::zero()
                        } else if let Some(values) =
                            siblings.and_then(|cache| cache.get(&(self.source_index, index ^ 1)))
                        {
                            dot_phi_masked(phi, values, *phi_mask)
                        } else {
                            let values = source.sibling_values(
                                rows,
                                self.source.log_t,
                                prefix,
                                round,
                                index ^ 1,
                            )?;
                            dot_phi_masked(phi, &values, *phi_mask)
                        };
                        *sibling = Some(other);
                        let pair = if index.is_multiple_of(2) {
                            [*center, other]
                        } else {
                            [other, *center]
                        };
                        let _span = tracing::debug_span!(
                            "mext.reduce_cycles.collapsed.pair",
                            supported_pairs = 1,
                            projection_products = if round >= source.schedule.cut { 64 } else { 0 },
                            products = 3,
                        )
                        .entered();
                        let w0 = if index.is_multiple_of(2) {
                            weight.scale
                        } else {
                            F128::zero()
                        };
                        Ok(pair_quadratic(
                            [w0, weight.scale],
                            [pair[0], pair[0] + pair[1]],
                        ))
                    }
                }
            }
            BankPhase::Slots { phi, values, .. } => self
                .source
                .slot_coefficients_cached(phi, values, rows, bound),
        }
    }
}
