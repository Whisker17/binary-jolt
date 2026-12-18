//! Reachable entries of the shifted-equality matrices.
use super::port::HeadEntry;
use super::{AuxRead, PointerChunk, PointerError, PointerLayout};
use crate::field::dot;
use crate::points::EqualityWindows;
use jolt_field::{Field, One, Zero, F128};
use std::sync::Arc;

impl PointerChunk {
    pub(super) fn point<'a>(&self, point: &'a [F128]) -> Result<&'a [F128], PointerError> {
        point.get(self.bits.clone()).ok_or(PointerError::Dimension {
            expected: self.bits.end,
            actual: point.len(),
        })
    }
}

/// Coefficient of one digit for a fixed shift (including the incoming carry).
pub(crate) fn shifted_digit(eq: &[F128], digit: usize, shift: usize, outgoing: usize) -> F128 {
    shifted_index(eq.len(), digit, shift, outgoing)
        .and_then(|index| eq.get(index).copied())
        .unwrap_or_default()
}

/// The low digit of `digit + shift` in radix `radix` when its carry is `outgoing`.
pub(crate) fn shifted_index(
    radix: usize,
    digit: usize,
    shift: usize,
    outgoing: usize,
) -> Option<usize> {
    let (first_offset, low) = shifted_starts(radix, digit, shift, outgoing.checked_mul(radix)?)?;
    (first_offset == 0 && low < radix).then_some(low)
}

/// First aligned indices in the offset and equality tables, respectively.
pub(crate) fn shifted_starts(
    radix: usize,
    digit: usize,
    shift: usize,
    carry_base: usize,
) -> Option<(usize, usize)> {
    if digit >= radix {
        return None;
    }
    // Matching offsets satisfy 0 <= digit + shift + offset - carry_base < radix.
    // Subtract before adding the digit so the unreduced sum need not fit usize.
    Some(if let Some(after_carry) = shift.checked_sub(carry_base) {
        (0, after_carry.saturating_add(digit))
    } else {
        let before_carry = carry_base - shift;
        (
            before_carry.saturating_sub(digit),
            digit.saturating_sub(before_carry),
        )
    })
}

#[cfg(test)]
fn shifted_offset_dot(
    eq: &[F128],
    offsets: &[F128],
    digit: usize,
    incoming: usize,
    carry_base: usize,
) -> F128 {
    let Some((first_offset, low)) = shifted_starts(eq.len(), digit, incoming, carry_base) else {
        return F128::zero();
    };
    let offsets = offsets.get(first_offset..).unwrap_or_default();
    let eq = eq.get(low..).unwrap_or_default();
    let len = offsets.len().min(eq.len());
    dot(
        offsets.get(..len).unwrap_or_default(),
        eq.get(..len).unwrap_or_default(),
    )
}

/// Read indices in row-major order. A missing entry is structurally zero
/// or lies outside every path from initial carry zero to final carry zero.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CarryMatrix {
    entries: [[Option<usize>; 2]; 2],
    direct: Option<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PointerFactorPlan {
    matrices: Arc<[CarryMatrix]>,
    lane_bits: usize,
    count: usize,
}

impl PointerFactorPlan {
    pub(crate) fn new(layout: &PointerLayout, lane_bits: usize) -> Self {
        let mut count = 0;
        let mut can_carry = false;
        let matrices = layout
            .chunks()
            .iter()
            .map(|chunk| {
                let varies = chunk.bits.start < lane_bits;
                let direct = (!varies).then_some(count);
                let mut entries = [[None; 2]; 2];
                for (incoming, row) in entries.iter_mut().enumerate() {
                    if incoming == 1 && !can_carry {
                        continue;
                    }
                    for (outgoing, entry) in row.iter_mut().enumerate() {
                        if outgoing == 1
                            && (chunk.bits.end == layout.bits() || (incoming == 0 && !varies))
                        {
                            continue;
                        }
                        *entry = Some(count);
                        count += 1;
                    }
                }
                can_carry |= varies;
                CarryMatrix { entries, direct }
            })
            .collect();
        Self {
            matrices,
            lane_bits,
            count,
        }
    }

    pub(crate) fn bind(
        &self,
        layout: &PointerLayout,
        address: &[F128],
        lane: &[F128],
    ) -> Result<PointerFactor, PointerError> {
        self.bind_with_tables(
            layout,
            address,
            lane,
            &mut EqualityWindows::default(),
            &mut EqualityWindows::default(),
        )
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "eq length is radix and chunk columns length is radix - first_digit"
    )]
    pub(crate) fn bind_with_tables(
        &self,
        layout: &PointerLayout,
        address: &[F128],
        lane: &[F128],
        address_eq: &mut EqualityWindows,
        lane_eq: &mut EqualityWindows,
    ) -> Result<PointerFactor, PointerError> {
        for (expected, actual) in [(layout.bits(), address.len()), (self.lane_bits, lane.len())] {
            if expected != actual {
                return Err(PointerError::Dimension { expected, actual });
            }
        }
        let mut reads = Vec::with_capacity(self.count);
        let affine = layout.is_affine();
        for (index, (matrix, chunk)) in self.matrices.iter().zip(layout.chunks()).enumerate() {
            let eq = address_eq.table(address, chunk.bits.clone())?;
            let offsets = (chunk.bits.start < lane.len())
                .then(|| lane_eq.table(lane, chunk.bits.start..chunk.bits.end.min(lane.len())))
                .transpose()?;
            let cols = chunk.columns.len();
            if let Some(offsets) = offsets {
                let r = eq.len();
                let m = offsets.len();
                let first_digit = usize::from(affine);
                let need_out0 = matrix.entries[0][0].is_some() || matrix.entries[1][0].is_some();
                let need_out1 = matrix.entries[0][1].is_some() || matrix.entries[1][1].is_some();
                let corr0 = if need_out0 {
                    let mut v = Vec::with_capacity(r);
                    for u in 0..r {
                        let len = m.min(r - u);
                        v.push(dot(&offsets[..len], &eq[u..u + len]));
                    }
                    v
                } else {
                    Vec::new()
                };
                let corr1 = if need_out1 {
                    let max_u = if matrix.entries[1][1].is_some() {
                        r
                    } else {
                        r.saturating_sub(1)
                    };
                    let mut v = F128::zeroed_vec(max_u + 1);
                    if m > 0 {
                        let u_start = r.saturating_sub(m - 1);
                        for (u, slot) in v.iter_mut().enumerate().take(max_u + 1).skip(u_start) {
                            let off = r - u;
                            let len = (m - off).min(r);
                            *slot = dot(&offsets[off..off + len], &eq[..len]);
                        }
                    }
                    v
                } else {
                    Vec::new()
                };
                let mut corr0_opt = Some(corr0);
                for (incoming, row) in matrix.entries.iter().enumerate() {
                    for (outgoing, entry) in row.iter().enumerate() {
                        if entry.is_none() {
                            continue;
                        }
                        let table: &[F128] = if outgoing == 0 {
                            corr0_opt.as_deref().unwrap_or_default()
                        } else {
                            &corr1
                        };
                        if outgoing == 0
                            && incoming == 0
                            && !affine
                            && cols == r
                            && matrix.entries[1][0].is_none()
                        {
                            let weights = corr0_opt.take().unwrap_or_default();
                            reads.push(AuxRead::from_digit_weights(
                                layout,
                                (index, chunk),
                                Arc::new(weights),
                                F128::zero(),
                            )?);
                            continue;
                        }
                        let constant = if affine {
                            table.get(incoming).copied().unwrap_or_default()
                        } else {
                            F128::zero()
                        };
                        let mut weights = Vec::with_capacity(cols);
                        let start = first_digit + incoming;
                        let avail = table.len().saturating_sub(start).min(cols);
                        if constant.is_zero() {
                            weights.extend_from_slice(&table[start..start + avail]);
                            weights.resize(cols, F128::zero());
                        } else {
                            for &v in &table[start..start + avail] {
                                weights.push(v + constant);
                            }
                            weights.resize(cols, constant);
                        }
                        reads.push(AuxRead::from_digit_weights(
                            layout,
                            (index, chunk),
                            Arc::new(weights),
                            constant,
                        )?);
                    }
                }
                continue;
            }
            for (incoming, row) in matrix.entries.iter().enumerate() {
                for (outgoing, entry) in row.iter().enumerate() {
                    if entry.is_none() {
                        continue;
                    }
                    if incoming == 0 && outgoing == 0 && !affine && eq.len() == cols {
                        reads.push(AuxRead::from_digit_weights(
                            layout,
                            (index, chunk),
                            Arc::clone(eq),
                            F128::zero(),
                        )?);
                    } else if incoming == 0 && outgoing == 0 && affine && cols < eq.len() {
                        let constant = eq[0];
                        let mut weights = Vec::with_capacity(cols);
                        for &v in &eq[1..=cols] {
                            weights.push(v + constant);
                        }
                        reads.push(AuxRead::from_digit_weights(
                            layout,
                            (index, chunk),
                            Arc::new(weights),
                            constant,
                        )?);
                    } else if incoming == 1 && outgoing == 0 {
                        let constant = if affine {
                            eq.get(1).copied().unwrap_or_default()
                        } else {
                            F128::zero()
                        };
                        let mut weights = Vec::with_capacity(cols);
                        let start = 1 + usize::from(affine);
                        for &v in eq.get(start..).unwrap_or_default() {
                            weights.push(v + constant);
                        }
                        weights.resize(cols, constant);
                        reads.push(AuxRead::from_digit_weights(
                            layout,
                            (index, chunk),
                            Arc::new(weights),
                            constant,
                        )?);
                    } else if incoming == 1 && outgoing == 1 && eq.len() >= 2 {
                        let mut weights = F128::zeroed_vec(cols);
                        if let Some(last) = weights.last_mut() {
                            *last = eq[0];
                        }
                        reads.push(AuxRead::from_digit_weights(
                            layout,
                            (index, chunk),
                            Arc::new(weights),
                            F128::zero(),
                        )?);
                    } else {
                        reads.push(AuxRead::digit(layout, (index, chunk), |digit| {
                            Ok(shifted_digit(eq, digit, incoming, outgoing))
                        })?);
                    }
                }
            }
        }
        Ok(PointerFactor {
            reads: Arc::new(reads),
            plan: self.clone(),
        })
    }

    pub(crate) fn direct_reads(&self) -> impl Iterator<Item = Option<usize>> + '_ {
        self.matrices.iter().map(|matrix| matrix.direct)
    }

    /// Every kept matrix entry, by chunk and then in row-major order.
    pub(crate) fn entries(&self) -> impl Iterator<Item = HeadEntry> + '_ {
        self.matrices
            .iter()
            .enumerate()
            .flat_map(|(chunk, matrix)| {
                (matrix.entries.iter().enumerate()).flat_map(move |(incoming, row)| {
                    (row.iter().enumerate()).filter_map(move |(outgoing, entry)| {
                        entry.map(|read| HeadEntry {
                            chunk,
                            incoming,
                            outgoing,
                            read,
                        })
                    })
                })
            })
    }

    fn visit_products(&self, mut product: impl FnMut(&[usize])) {
        fn visit(
            matrices: &[CarryMatrix],
            carry: bool,
            path: &mut Vec<usize>,
            product: &mut impl FnMut(&[usize]),
        ) {
            let Some((matrix, rest)) = matrices.split_first() else {
                product(path);
                return;
            };
            let row = if carry {
                matrix.entries[1]
            } else {
                matrix.entries[0]
            };
            for (outgoing, entry) in row.into_iter().enumerate() {
                if let Some(index) = entry {
                    path.push(index);
                    visit(rest, outgoing != 0, path, product);
                    let _last_entry = path.pop();
                }
            }
        }
        visit(
            &self.matrices,
            false,
            &mut Vec::with_capacity(self.matrices.len()),
            &mut product,
        );
    }

    /// The paths in row-major order, back to final carry zero.
    pub(crate) fn flat_products(&self) -> Vec<usize> {
        let mut products = Vec::with_capacity(self.matrices.len() * self.matrices.len());
        self.visit_products(|path| products.extend_from_slice(path));
        products
    }

    fn products(&self) -> Vec<Vec<usize>> {
        let mut products = Vec::new();
        self.visit_products(|path| products.push(path.to_vec()));
        products
    }

    pub(crate) fn count(&self) -> usize {
        self.count
    }

    pub(crate) fn matrices_entries(&self) -> impl Iterator<Item = [[Option<usize>; 2]; 2]> + '_ {
        self.matrices.iter().map(|matrix| matrix.entries)
    }
}

/// Compiled linear reads for the non-overflow column of the matrix product.
#[derive(Clone, Debug)]
pub struct PointerFactor {
    reads: Arc<Vec<AuxRead>>,
    plan: PointerFactorPlan,
}

impl PointerFactor {
    pub fn one_slot(layout: &PointerLayout, point: &[F128]) -> Result<Self, PointerError> {
        Self::compile(layout, point, &[])
    }

    pub(crate) fn one_slot_with_tables(
        layout: &PointerLayout,
        point: &[F128],
        tables: &mut EqualityWindows,
    ) -> Result<Self, PointerError> {
        PointerFactorPlan::new(layout, 0).bind_with_tables(
            layout,
            point,
            &[],
            tables,
            &mut EqualityWindows::default(),
        )
    }

    pub fn two_slot(
        layout: &PointerLayout,
        point: &[F128],
        slot: F128,
    ) -> Result<Self, PointerError> {
        Self::compile(layout, point, &[slot])
    }

    pub(crate) fn compile(
        layout: &PointerLayout,
        address: &[F128],
        lane: &[F128],
    ) -> Result<Self, PointerError> {
        PointerFactorPlan::new(layout, lane.len()).bind(layout, address, lane)
    }

    pub(super) fn check_dimensions(
        &self,
        layout: &PointerLayout,
        point: &[F128],
    ) -> Result<(), PointerError> {
        for (expected, actual) in [
            (layout.bits(), point.len()),
            (layout.chunks().len(), self.plan.matrices.len()),
        ] {
            if expected != actual {
                return Err(PointerError::Dimension { expected, actual });
            }
        }
        Ok(())
    }

    pub(crate) fn direct_reads(&self) -> impl Iterator<Item = Option<usize>> + '_ {
        self.plan.direct_reads()
    }

    pub fn reads(&self) -> &[AuxRead] {
        &self.reads
    }

    pub(super) fn share_reads(&self) -> Arc<Vec<AuxRead>> {
        Arc::clone(&self.reads)
    }

    pub fn is_two_slot(&self) -> bool {
        self.plan.lane_bits == 1
    }

    pub fn products(&self) -> Vec<Vec<usize>> {
        self.plan.products()
    }

    pub fn evaluate_aux(&self, aux: &[F128]) -> Result<F128, PointerError> {
        let values = self
            .reads
            .iter()
            .map(|read| read.evaluate(aux))
            .collect::<Result<Vec<_>, _>>()?;
        self.evaluate(&values)
    }

    /// Multiply the sparse matrices on the authenticated linear read values.
    pub fn evaluate(&self, values: &[F128]) -> Result<F128, PointerError> {
        if self.reads.len() != values.len() {
            return Err(PointerError::Dimension {
                expected: self.reads.len(),
                actual: values.len(),
            });
        }
        let mut state = [F128::one(), F128::zero()];
        for matrix in self.plan.matrices.iter() {
            let mut next = [F128::zero(); 2];
            for (input, row) in state.into_iter().zip(matrix.entries) {
                for (output, entry) in next.iter_mut().zip(row) {
                    if let Some(index) = entry {
                        let value = values.get(index).ok_or(PointerError::Dimension {
                            expected: index + 1,
                            actual: values.len(),
                        })?;
                        *output += input * *value;
                    }
                }
            }
            state = next;
        }
        Ok(state[0])
    }
}

#[cfg(test)]
mod tests;
