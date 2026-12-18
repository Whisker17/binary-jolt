//! Canonical product expressions for the `RecordCheck` sum-check members.
//!
//! Inputs are linear column reads, including public equality weights. Keeping
//! pointer reads separate preserves their product extension off the record cube.

use super::pointer::MirrorCertificate;
use jolt_field::F128;
use std::ops::Range;
use thiserror::Error;

const ZERO: F128 = F128::from_raw(0);
const ONE: F128 = F128::from_raw(1);
const MAX_RECORD_SLOTS: usize = 5;

/// A record table's call and slot variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordGeometry {
    calls: usize,
    slots: usize,
}

impl RecordGeometry {
    pub fn new(calls: usize, slots: usize) -> Result<Self, RecordCheckError> {
        if slots > MAX_RECORD_SLOTS
            || calls
                .checked_add(slots)
                .is_none_or(|n| n >= usize::BITS as usize)
        {
            return Err(RecordCheckError::Geometry { calls, slots });
        }
        Ok(Self { calls, slots })
    }

    pub fn calls(self) -> usize {
        self.calls
    }
    pub fn slots(self) -> usize {
        self.slots
    }
    pub fn rounds(self) -> usize {
        self.calls + self.slots
    }
}

/// Variables on which a linear read may depend. The kernel validates this
/// declaration against its full-domain table before proving.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColumnScope {
    Record,
    Call,
    Slot,
}

impl ColumnScope {
    pub fn contains(self, geometry: RecordGeometry, round: usize) -> bool {
        round < geometry.rounds()
            && match self {
                Self::Record => true,
                Self::Call => round >= geometry.slots(),
                Self::Slot => round < geometry.slots(),
            }
    }
}

/// A monomial in linear column reads. Repeated factors represent powers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProductTerm {
    pub coefficient: F128,
    pub factors: Vec<usize>,
}

/// A pointer factor expressed in its primitive chunk or carry-matrix reads.
#[derive(Clone, Debug)]
pub struct PointerPolynomial {
    columns: Vec<ColumnScope>,
    terms: Vec<ProductTerm>,
}

impl PointerPolynomial {
    pub fn new(
        columns: Vec<ColumnScope>,
        terms: Vec<ProductTerm>,
    ) -> Result<Self, RecordCheckError> {
        validate_terms(columns.len(), &terms)?;
        if columns.is_empty() || terms.is_empty() {
            return Err(RecordCheckError::EmptyPointer);
        }
        Ok(Self { columns, terms })
    }

    pub fn columns(&self) -> &[ColumnScope] {
        &self.columns
    }
    pub fn terms(&self) -> &[ProductTerm] {
        &self.terms
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordRelation {
    LinkWeights,
    LinkCount,
    LinkTable,
    OneHot,
    GroupFlags,
    GfIdentity,
    IncHiAt,
    ClIdentity,
    PortAccess,
    PortWrite,
    PortBounds,
    PortOneHot,
    LinkAddr,
}

#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum RecordCheckError {
    #[error("invalid record geometry: {calls} call bits and {slots} slot bits")]
    Geometry { calls: usize, slots: usize },
    #[error("column {column} is outside the {columns} declared reads")]
    Column { column: usize, columns: usize },
    #[error("expected {expected} values, got {actual}")]
    Values { expected: usize, actual: usize },
    #[error("a pointer must contain primitive reads and a product")]
    EmptyPointer,
    #[error("a flag family must have at least one flavour")]
    EmptyFlags,
    #[error("record expression size overflow")]
    Size,
    #[error("expected {expected} term coefficients, got {actual}")]
    Terms { expected: usize, actual: usize },
}

fn validate_terms(columns: usize, terms: &[ProductTerm]) -> Result<(), RecordCheckError> {
    for term in terms {
        for &column in &term.factors {
            if column >= columns {
                return Err(RecordCheckError::Column { column, columns });
            }
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
struct NarrowedScope {
    slots: Range<u8>,
    calls: bool,
}

/// A local sum-check member and its verifier endpoint expression. The host
/// supplies the committed/virtual linear reads in the documented column order.
#[derive(Clone, Debug)]
pub struct RecordCheck {
    relation: RecordRelation,
    geometry: RecordGeometry,
    columns: Vec<ColumnScope>,
    narrowed: Option<Vec<NarrowedScope>>,
    terms: Vec<ProductTerm>,
}

impl RecordCheck {
    /// A member with the given reads and product terms, each factor a read index.
    pub fn new(
        relation: RecordRelation,
        geometry: RecordGeometry,
        columns: Vec<ColumnScope>,
        terms: Vec<ProductTerm>,
    ) -> Result<Self, RecordCheckError> {
        validate_terms(columns.len(), &terms)?;
        Ok(Self {
            relation,
            geometry,
            columns,
            narrowed: None,
            terms,
        })
    }

    /// As [`Self::new`], with each column depending only on `slots[column]`
    /// among the slot variables its scope allows.
    pub fn with_slots(
        relation: RecordRelation,
        geometry: RecordGeometry,
        columns: Vec<ColumnScope>,
        slots: Vec<Range<usize>>,
        terms: Vec<ProductTerm>,
    ) -> Result<Self, RecordCheckError> {
        let mut check = Self::new(relation, geometry, columns, terms)?;
        let error = RecordCheckError::Geometry {
            calls: geometry.calls(),
            slots: geometry.slots(),
        };
        if slots.len() != check.columns.len() {
            return Err(error);
        }
        let mut narrowed = Vec::with_capacity(slots.len());
        for (slots, scope) in slots.into_iter().zip(&check.columns) {
            let slots = if slots.is_empty() {
                0..0
            } else {
                if *scope == ColumnScope::Call || slots.end > geometry.slots() {
                    return Err(error);
                }
                // This nonempty interval is bounded by MAX_RECORD_SLOTS.
                slots.start as u8..slots.end as u8
            };
            narrowed.push(NarrowedScope {
                slots,
                calls: *scope != ColumnScope::Slot,
            });
        }
        check.narrowed = Some(narrowed);
        Ok(check)
    }

    /// Reads: `eq(r_link,(i,g))`, one flag per basis weight, pointer reads.
    pub fn link_weights(
        geometry: RecordGeometry,
        rho: &[F128],
        pointer: &PointerPolynomial,
    ) -> Result<Self, RecordCheckError> {
        if rho.is_empty() {
            return Err(RecordCheckError::EmptyFlags);
        }
        let _columns = rho
            .len()
            .checked_add(pointer.columns.len())
            .and_then(|n| n.checked_add(1))
            .ok_or(RecordCheckError::Size)?;
        let mut columns = vec![ColumnScope::Record];
        columns.extend(vec![ColumnScope::Call; rho.len()]);
        columns.extend_from_slice(&pointer.columns);
        let mut terms = Vec::new();
        for (flavour, &coefficient) in rho.iter().enumerate() {
            for term in &pointer.terms {
                let mut factors = vec![0, 1 + flavour];
                factors.extend(term.factors.iter().map(|index| 1 + rho.len() + index));
                terms.push(ProductTerm {
                    coefficient: coefficient * term.coefficient,
                    factors,
                });
            }
        }
        Self::new(RecordRelation::LinkWeights, geometry, columns, terms)
    }

    /// Reads: flags, pointer reads. One term per flag gives `live=sum flags`.
    pub fn link_count(
        geometry: RecordGeometry,
        flags: usize,
        pointer: &PointerPolynomial,
    ) -> Result<Self, RecordCheckError> {
        if flags == 0 {
            return Err(RecordCheckError::EmptyFlags);
        }
        let _columns = flags
            .checked_add(pointer.columns.len())
            .ok_or(RecordCheckError::Size)?;
        let mut columns = vec![ColumnScope::Call; flags];
        columns.extend_from_slice(&pointer.columns);
        let mut terms = Vec::new();
        for flavour in 0..flags {
            for term in &pointer.terms {
                let mut factors = vec![flavour];
                factors.extend(term.factors.iter().map(|index| flags + index));
                terms.push(ProductTerm {
                    coefficient: term.coefficient,
                    factors,
                });
            }
        }
        Self::new(RecordRelation::LinkCount, geometry, columns, terms)
    }

    /// Reads: equality, flags, three linear record forms per flavour.
    /// `alpha` orders the two input links, output link and mode link. Slot
    /// masks belong in the linear form read.
    pub fn link_table(
        geometry: RecordGeometry,
        flags: usize,
        alpha: [F128; 4],
    ) -> Result<Self, RecordCheckError> {
        if flags == 0 {
            return Err(RecordCheckError::EmptyFlags);
        }
        let forms = flags.checked_mul(3).ok_or(RecordCheckError::Size)?;
        let _columns = forms
            .checked_add(flags)
            .and_then(|n| n.checked_add(1))
            .ok_or(RecordCheckError::Size)?;
        let mut columns = vec![ColumnScope::Record];
        columns.extend(vec![ColumnScope::Call; flags]);
        columns.extend(vec![ColumnScope::Record; forms]);
        let mut terms = Vec::new();
        for flavour in 0..flags {
            for (link, &coefficient) in alpha.iter().take(3).enumerate() {
                terms.push(ProductTerm {
                    coefficient,
                    factors: vec![0, 1 + flavour, 1 + flags + 3 * flavour + link],
                });
            }
            terms.push(ProductTerm {
                coefficient: alpha.last().copied().unwrap_or(ZERO),
                factors: vec![0, 1 + flavour],
            });
        }
        Self::new(RecordRelation::LinkTable, geometry, columns, terms)
    }

    /// Reads over the pointer's own variables: equality, the pointer factor's
    /// reads, the mirror certificate's reads (`A_0` for a two-slot pointer,
    /// `Ā_u` per certified chunk, `G`), and finally `used`. Read values include their
    /// public constants.
    pub fn one_hot(
        rounds: usize,
        certificate: &MirrorCertificate,
    ) -> Result<Self, RecordCheckError> {
        let geometry = RecordGeometry::new(rounds, 0)?;
        let used = certificate
            .factor_reads()
            .checked_add(certificate.reads().len())
            .and_then(|n| n.checked_add(1))
            .ok_or(RecordCheckError::Size)?;
        let columns = vec![ColumnScope::Record; used + 1];
        let terms = certificate.terms(1, &[vec![used]]);
        Self::new(RecordRelation::OneHot, geometry, columns, terms)
    }

    /// Reads over call variables: equality then flags. Pair coefficients are
    /// in lexicographic `(f,f')` order, `f<f'`.
    pub fn group_flags(
        rounds: usize,
        flags: usize,
        beta: &[F128],
    ) -> Result<Self, RecordCheckError> {
        if flags < 2 {
            return Err(RecordCheckError::EmptyFlags);
        }
        let expected = flags.checked_mul(flags - 1).ok_or(RecordCheckError::Size)? / 2;
        if beta.len() != expected {
            return Err(RecordCheckError::Values {
                expected,
                actual: beta.len(),
            });
        }
        let pairs = (0..flags).flat_map(|f| ((f + 1)..flags).map(move |other| (f, other)));
        let terms = beta
            .iter()
            .zip(pairs)
            .map(|(&coefficient, (f, other))| ProductTerm {
                coefficient,
                factors: vec![0, 1 + f, 1 + other],
            })
            .collect();
        Self::new(
            RecordRelation::GroupFlags,
            RecordGeometry::new(rounds, 0)?,
            vec![ColumnScope::Record; 1 + flags],
            terms,
        )
    }

    /// Reads: equality, packed `A,B,P` in `F128`.
    pub fn gf_identity(rounds: usize) -> Result<Self, RecordCheckError> {
        Self::new(
            RecordRelation::GfIdentity,
            RecordGeometry::new(rounds, 0)?,
            vec![ColumnScope::Record; 4],
            vec![
                ProductTerm {
                    coefficient: ONE,
                    factors: vec![0, 1, 2],
                },
                ProductTerm {
                    coefficient: ONE,
                    factors: vec![0, 3],
                },
            ],
        )
    }

    /// Reads: equality, 64-bit packed `X,Y,P_lo,P_hi`. Degree-126 products
    /// do not reduce modulo the degree-128 field polynomial.
    pub fn cl_identity(rounds: usize) -> Result<Self, RecordCheckError> {
        Self::new(
            RecordRelation::ClIdentity,
            RecordGeometry::new(rounds, 0)?,
            vec![ColumnScope::Record; 5],
            vec![
                ProductTerm {
                    coefficient: ONE,
                    factors: vec![0, 1, 2],
                },
                ProductTerm {
                    coefficient: ONE,
                    factors: vec![0, 3],
                },
                ProductTerm {
                    coefficient: F128::from_raw(1u128 << 64),
                    factors: vec![0, 4],
                },
            ],
        )
    }

    pub fn relation(&self) -> RecordRelation {
        self.relation
    }
    pub fn geometry(&self) -> RecordGeometry {
        self.geometry
    }
    pub fn rounds(&self) -> usize {
        self.geometry.rounds()
    }
    pub fn columns(&self) -> &[ColumnScope] {
        &self.columns
    }
    #[cfg(test)]
    pub(crate) fn into_terms(self) -> Vec<ProductTerm> {
        self.terms
    }

    pub fn terms(&self) -> &[ProductTerm] {
        &self.terms
    }

    /// Whether column `column`'s table depends on variable `round`. The kernel
    /// takes its variable domains from here and checks them on the tables.
    pub fn depends(&self, column: usize, round: usize) -> bool {
        match &self.narrowed {
            Some(narrowed) if round < self.geometry.slots() => narrowed
                .get(column)
                .is_some_and(|scope| scope.slots.contains(&(round as u8))),
            Some(_) | None => self
                .columns
                .get(column)
                .is_some_and(|scope| scope.contains(self.geometry, round)),
        }
    }

    /// Actual per-variable degree, including call-only reads and slot-only
    /// masks. No caller-provided degree can understate the expression.
    pub fn degrees(&self) -> Vec<usize> {
        let slots = self.geometry.slots();
        let rounds = self.rounds();
        if rounds == 0 {
            return Vec::new();
        }
        if let Some(narrowed) = self.narrowed.as_deref().filter(|_| slots != 0) {
            return self.narrowed_degrees(narrowed);
        }
        let mut slot_degree = 1;
        let mut call_degree = 1;
        for term in &self.terms {
            let mut term_slot = 0;
            let mut term_call = 0;
            for &column in &term.factors {
                if let Some(scope) = self.columns.get(column) {
                    term_slot += usize::from(*scope != ColumnScope::Call);
                    term_call += usize::from(*scope != ColumnScope::Slot);
                }
            }
            slot_degree = slot_degree.max(term_slot);
            call_degree = call_degree.max(term_call);
        }
        let mut degrees = Vec::with_capacity(rounds);
        degrees.resize(slots, slot_degree);
        degrees.resize(rounds, call_degree);
        degrees
    }

    fn narrowed_degrees(&self, narrowed: &[NarrowedScope]) -> Vec<usize> {
        Self::degrees_for(
            self.geometry,
            self.terms.iter().map(|term| term.factors.as_slice()),
            |column| {
                narrowed.get(column).map(|scope| {
                    (
                        scope.calls,
                        usize::from(scope.slots.start)..usize::from(scope.slots.end),
                    )
                })
            },
        )
    }

    pub(crate) fn scoped_degrees<'a>(
        geometry: RecordGeometry,
        scopes: &[(ColumnScope, Range<u8>)],
        terms: impl Iterator<Item = (&'a [usize], &'a [usize])> + Clone,
    ) -> Vec<usize> {
        if geometry.slots() == 0 && scopes.iter().all(|(scope, _)| *scope != ColumnScope::Slot) {
            let degree = terms
                .map(|(left, right)| left.len() + right.len())
                .max()
                .unwrap_or(1)
                .max(1);
            return vec![degree; geometry.calls()];
        }
        // Each byte counts the factors using that coordinate. Byte five
        // counts the factors using every record coordinate.
        const SLOT_ONES: u64 = 0x01_01_01_01_01;
        let weights: Vec<_> = scopes
            .iter()
            .map(|(scope, slots)| {
                let lanes = if slots.is_empty() {
                    0
                } else {
                    let below = |bits| (1u64 << (8 * bits)) - 1;
                    SLOT_ONES & (below(slots.end) ^ below(slots.start))
                };
                lanes | (u64::from(*scope != ColumnScope::Slot) << (8 * MAX_RECORD_SLOTS))
            })
            .collect();
        let mut degrees = vec![1; geometry.rounds()];
        let mut calls = 1;
        for (left, right) in terms.clone() {
            if left.len() + right.len() >= 256 {
                return Self::degrees_for(
                    geometry,
                    terms.map(|(first, last)| first.iter().chain(last)),
                    |column| {
                        scopes.get(column).map(|(scope, slots)| {
                            (
                                *scope != ColumnScope::Slot,
                                usize::from(slots.start)..usize::from(slots.end),
                            )
                        })
                    },
                );
            }
            let packed = left
                .iter()
                .chain(right)
                .filter_map(|&column| weights.get(column))
                .sum::<u64>();
            calls = calls.max((packed >> (8 * MAX_RECORD_SLOTS)) as usize);
            for (slot, degree) in degrees.iter_mut().take(geometry.slots()).enumerate() {
                *degree = (*degree).max(((packed >> (8 * slot)) & 255) as usize);
            }
        }
        for d in degrees.iter_mut().skip(geometry.slots()) {
            *d = calls;
        }
        degrees
    }

    fn degrees_for<'a>(
        geometry: RecordGeometry,
        terms: impl Iterator<Item = impl IntoIterator<Item = &'a usize>>,
        scope: impl Fn(usize) -> Option<(bool, Range<usize>)>,
    ) -> Vec<usize> {
        let mut slot_degrees = [1; MAX_RECORD_SLOTS];
        let mut call_degree = 1;
        for factors in terms {
            let mut term_slots = [0; MAX_RECORD_SLOTS];
            let mut term_call = 0;
            for &column in factors {
                if let Some((calls, slots)) = scope(column) {
                    term_call += usize::from(calls);
                    if let Some(degrees) = term_slots.get_mut(slots) {
                        for degree in degrees {
                            *degree += 1;
                        }
                    }
                }
            }
            for (maximum, degree) in slot_degrees.iter_mut().zip(term_slots) {
                *maximum = (*maximum).max(degree);
            }
            call_degree = call_degree.max(term_call);
        }
        let mut degrees = Vec::with_capacity(geometry.rounds());
        degrees.extend(slot_degrees.into_iter().take(geometry.slots()));
        degrees.resize(geometry.rounds(), call_degree);
        degrees
    }

    /// Evaluate the endpoint expression. The equality read at column zero
    /// (every member except `LinkCount`) is public: the host derives it from
    /// `r_link` and the member's tail point, rather than accepting an opening.
    pub fn evaluate(&self, values: &[F128]) -> Result<F128, RecordCheckError> {
        if values.len() != self.columns.len() {
            return Err(RecordCheckError::Values {
                expected: self.columns.len(),
                actual: values.len(),
            });
        }
        evaluate_products(
            values,
            self.terms
                .iter()
                .map(|term| (term.coefficient, term.factors.iter().copied())),
        )
    }
}

pub(crate) fn evaluate_products<I: IntoIterator<Item = usize>>(
    values: &[F128],
    terms: impl IntoIterator<Item = (F128, I)>,
) -> Result<F128, RecordCheckError> {
    let mut sum = ZERO;
    for (coefficient, factors) in terms {
        let mut product = coefficient;
        for column in factors {
            product *= values
                .get(column)
                .copied()
                .ok_or(RecordCheckError::Column {
                    column,
                    columns: values.len(),
                })?;
        }
        sum += product;
    }
    Ok(sum)
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the fixed scopes and factors form a valid member"
)]
mod tests {
    use super::*;

    // keep: (c) narrowed slot degrees count powers and overlap, with call degrees set by column scope.
    #[test]
    fn record_degrees_count_powers_in_slot_ranges_and_call_scope() {
        let columns = [
            ColumnScope::Record,
            ColumnScope::Call,
            ColumnScope::Slot,
            ColumnScope::Record,
            ColumnScope::Slot,
        ];
        let terms =
            [vec![0, 0, 1, 2], vec![2, 2, 2, 3, 3], vec![4; 4]].map(|factors| ProductTerm {
                coefficient: ONE,
                factors,
            });
        for calls in [0, 2] {
            let geometry = RecordGeometry::new(calls, 5).unwrap();
            let narrowed = RecordCheck::with_slots(
                RecordRelation::PortAccess,
                geometry,
                columns.to_vec(),
                vec![1..3, 0..0, 0..2, 3..4, usize::MAX..usize::MAX],
                terms.to_vec(),
            )
            .unwrap();
            let full = RecordCheck::new(
                RecordRelation::PortAccess,
                geometry,
                columns.to_vec(),
                terms.to_vec(),
            )
            .unwrap();
            assert!(!narrowed.depends(4, 0));
            assert!(!narrowed.depends(4, usize::MAX));
            assert_eq!(
                narrowed.degrees().as_slice(),
                [3, 3, 2, 2, 1, 3, 3].get(..5 + calls).unwrap()
            );
            assert_eq!(
                full.degrees().as_slice(),
                [5, 5, 5, 5, 5, 3, 3].get(..5 + calls).unwrap()
            );
        }
    }
}
