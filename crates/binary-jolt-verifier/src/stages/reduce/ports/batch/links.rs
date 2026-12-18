//! The late link member `LinkAddr_P`, after a linked family's record members
//! in the `reduce.ports` batch, over the terms its client supplies.

use super::super::builder::{Builder, Coefficient, MemberPlan};
use super::super::family::{
    CarryKind, CyclePoint, Functional, PortError, PortFamily, PortPoints, Selector,
};
use super::super::linear::{linear, Kind as LinearKind};
use super::super::members::missing;
use super::super::members::{PortColumn, PortMember};
use super::super::reads::{PortReads, ReadPlan};
use super::geometry::{aligned, PortGeometry};
use crate::points::WordLift;
use crate::stages::link::pointer::scalar::address_word;
use crate::stages::link::record::RecordRelation;
use crate::stages::router::cycles::ports::{ClassLink, ClassLinkDraw};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::WORD_BYTES;
use jolt_field::{One, F128};
use std::ops::Range;

/// One client's late link of one family: `Σ_g eq(record, g) Σ_t c_t
/// sel_t(g) X_{π_t}(g, r_bit)`, which must equal the target its early proof
/// bound. The client fixes the terms from its own draws; the key admits it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortLink {
    /// The record equality point, `m_P` coordinates, low first.
    pub record: Vec<F128>,
    pub terms: Vec<LinkTerm>,
}

/// `coefficient · selector(g) · X_port(g, r_bit)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkTerm {
    pub port: usize,
    pub coefficient: F128,
    pub selector: LinkSelector,
}

/// The record indicator a link term reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkSelector {
    /// Flavour `f`'s committed flag, in a flag-selected family.
    Flag(usize),
    /// The live-record indicator, in a live-selected family.
    Live,
}

/// A linked family's late link and the targets its early proofs bound.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FamilyLink<'a> {
    pub link: &'a PortLink,
    /// `LinkAddr`'s target: Keccak's bound share, or a class's whole `z_{link,c}`.
    pub target: F128,
    /// An Xbigint class's `w_c = W_c(r_3)`, `LinkWeights`'s target.
    pub weight: Option<F128>,
}

/// Per family in key order, a linked family's link; `None` for a family
/// without a link.
pub type FamilyLinks<'a> = [Option<FamilyLink<'a>>];

impl PortLink {
    /// Class `c`'s link: `E = eq(r_{link,c}, g)` and one
    /// live-selected term `α_{c,π} X_π` per port, whose register `Reg_π` the
    /// router side reads. `α_{c,inc}` has no term: `Inc` is zero at a call.
    pub fn class(link: &ClassLink, draw: &ClassLinkDraw) -> Result<Self, PortError> {
        if draw.registers.len() != link.registers.len() || draw.r_link.len() != link.record_bits {
            return Err(PortError::Geometry("a class draw off its link"));
        }
        let terms = (draw.registers.iter().enumerate())
            .map(|(port, &coefficient)| LinkTerm {
                port,
                coefficient,
                selector: LinkSelector::Live,
            })
            .collect();
        Ok(Self {
            record: draw.r_link.clone(),
            terms,
        })
    }
}

struct AddressMonomials {
    high: u64,
    terms: Vec<(Option<u64>, Range<usize>)>,
    factors: Vec<PortColumn>,
}

impl AddressMonomials {
    fn term(&mut self, lift: Option<u64>, factors: impl IntoIterator<Item = PortColumn>) {
        let start = self.factors.len();
        self.factors.extend(factors);
        self.terms.push((lift, start..self.factors.len()));
    }
}

impl PortGeometry {
    /// Whether `rect` passes the edge checks [`super::PortFamilies::new`]
    /// applies to every segment: aligned, inside one sheet, and its far row
    /// fits a `u64`.
    pub fn aligned(rect: &Rect) -> bool {
        aligned(rect)
    }
}

impl PortFamily {
    /// `link`'s members after the family's record members, each with its
    /// target: `LinkAddr`, then for a class `LinkWeights`.
    pub fn link_members(
        &self,
        reads: &PortReads,
        points: &PortPoints,
        link: &FamilyLink<'_>,
    ) -> Result<Vec<(PortMember, F128)>, PortError> {
        let mut members = vec![(self.link_addr(reads, points, link.link)?, link.target)];
        if let Some(weight) = link.weight {
            members.push((self.link_weights(reads, link.link)?, weight));
        }
        Ok(members)
    }

    /// `LinkWeights_{B,c}`: `Σ_g E(g) live(g) Φ_{r_3}(g)`
    /// at `link`'s record point, which must equal the sent `w_c`. `reads` must
    /// carry `r_3`.
    pub fn link_weights(
        &self,
        reads: &PortReads,
        link: &PortLink,
    ) -> Result<PortMember, PortError> {
        self.check_link_point(&link.record)?;
        self.plan_link_weights(&reads.plan)?
            .bind(self, &link.record, |_| Ok(F128::one()))
    }

    pub(super) fn plan_link_weights(&self, reads: &ReadPlan) -> Result<MemberPlan, PortError> {
        let (Selector::Tiles(tiles), true) = (&self.selector, reads.linked) else {
            return Err(PortError::Geometry("link weights need a live class at r_3"));
        };
        let tile = PortColumn::Tile {
            class: tiles.class(),
        };
        let mut builder = Builder::new(self, reads);
        let equality = builder.column(PortColumn::Equality);
        let tile = builder.column(tile);
        let cycle: Vec<_> = (0..self.cycle.chunks().len())
            .map(|chunk| {
                builder.column(PortColumn::Read(Functional::Cycle {
                    point: CyclePoint::Link,
                    chunk,
                }))
            })
            .collect();
        builder.indexed(Coefficient::One, &[equality, tile], &cycle);
        builder.finish(RecordRelation::LinkWeights, false)
    }

    pub(super) fn check_link_point(&self, point: &[F128]) -> Result<(), PortError> {
        if point.len() != self.records {
            return Err(PortError::Geometry(
                "a link point over the record coordinates",
            ));
        }
        Ok(())
    }

    /// `LinkAddr_P` over `link`'s terms, at the record
    /// coordinates. Each term's selector must be a column the family commits;
    /// `X_π` is the byte address of [`PortReads::address`], its carry
    /// recurrence expanded into products of address and carry reads.
    pub fn link_addr(
        &self,
        reads: &PortReads,
        points: &PortPoints,
        link: &PortLink,
    ) -> Result<PortMember, PortError> {
        self.check_link_point(&link.record)?;
        let lift = WordLift::new(&points.r_bit)?;
        self.plan_link_addr(
            &reads.plan,
            link.terms.iter().map(|term| (term.port, term.selector)),
        )?
        .bind(self, &link.record, |recipe| {
            link_coefficient(recipe, link, &lift)
        })
    }

    pub(super) fn plan_link_addr(
        &self,
        reads: &ReadPlan,
        terms: impl IntoIterator<Item = (usize, LinkSelector)>,
    ) -> Result<MemberPlan, PortError> {
        let mut builder = Builder::new(self, reads);
        let equality = builder.column(PortColumn::Equality);
        let mut addresses = vec![None; self.bases.len()];
        for (term, (port, selector)) in terms.into_iter().enumerate() {
            let selector = match (selector, &self.selector) {
                (LinkSelector::Flag(f), Selector::Flags) if f < self.lowering.flavours().len() => {
                    PortColumn::Read(Functional::Flag(f))
                }
                (LinkSelector::Live, Selector::Tiles(tiles)) => PortColumn::Tile {
                    class: tiles.class(),
                },
                _ => {
                    return Err(PortError::Geometry(
                        "a link selector the family does not commit",
                    ));
                }
            };
            let slot = addresses
                .get_mut(port)
                .ok_or(PortError::Geometry("a port outside the bases"))?;
            let prefix = [equality, builder.column(selector)];
            let (high, terms, factors) = if let Some(indexed) = slot {
                indexed
            } else {
                let monomials = self.address_monomials(reads, port)?;
                let factors = monomials
                    .factors
                    .into_iter()
                    .map(|read| builder.column(read))
                    .collect::<Vec<_>>();
                slot.insert((monomials.high, monomials.terms, factors))
            };
            builder.indexed(
                Coefficient::Link {
                    term,
                    lift: Some(*high),
                },
                &prefix,
                &[],
            );
            for (lift, range) in terms {
                let factors = factors.get(range.clone()).ok_or_else(missing)?;
                builder.indexed(Coefficient::Link { term, lift: *lift }, &prefix, factors);
            }
        }
        builder.finish(RecordRelation::LinkAddr, false)
    }

    /// The byte address's high word and the expanded carry recurrence.
    /// A coefficient word is lifted at the proof's bit point.
    fn address_monomials(
        &self,
        reads: &ReadPlan,
        port: usize,
    ) -> Result<AddressMonomials, PortError> {
        let scalar = reads.address(port)?;
        let layout = self
            .bases
            .get(port)
            .ok_or(PortError::Geometry("a port outside the bases"))?;
        let overflow = PortError::Geometry("a byte address past the word");
        let low_bit = (WORD_BYTES.ilog2() as usize)
            .checked_add(layout.bits())
            .and_then(|bit| u32::try_from(bit).ok())
            .ok_or(overflow.clone())?;
        let span = 1_u64.checked_shl(low_bit).ok_or(overflow.clone())?;
        let address = self.ram.lowest_address();
        let high = address & !(span - 1);
        let high_delta = if address & (span - 1) == 0 {
            0
        } else {
            high.checked_add(span).ok_or(overflow)? ^ high
        };
        let digits = scalar.digits();
        let mut monomials = AddressMonomials {
            high,
            terms: Vec::with_capacity(digits.len()),
            factors: Vec::with_capacity(digits.len()),
        };
        let mut generates = Vec::new();
        let carry = |start, end| {
            (start..end)
                .zip(digits.get(start..end).unwrap_or_default())
                .map(move |(chunk, digit)| {
                    let kind = if chunk == start {
                        CarryKind::Generate
                    } else {
                        CarryKind::Propagate
                    };
                    PortColumn::Read(Functional::Carry {
                        port,
                        chunk,
                        kind,
                        addend: digit.addend,
                    })
                })
        };
        for (chunk, digit) in digits.iter().enumerate() {
            let read = |delta| PortColumn::Read(Functional::Address { port, chunk, delta });
            if digit.word.is_some() {
                monomials.term(None, [read(false)]);
            }
            if digit.word_delta.is_some() {
                let descriptor = layout.chunks().get(chunk).ok_or_else(missing)?;
                let linear = linear(
                    descriptor,
                    layout.is_affine(),
                    1,
                    LinearKind::Address {
                        addend: digit.addend,
                        delta: true,
                    },
                );
                let (lift, factor) = if linear.is_constant() {
                    (Some(address_word(descriptor, digit.addend, 0, true)), None)
                } else {
                    (None, Some(read(true)))
                };
                for &start in generates.iter().rev() {
                    monomials.term(lift, factor.into_iter().chain(carry(start, chunk)));
                }
            }
            if digit.generate.is_some() {
                generates.push(chunk);
            }
        }
        for start in generates.into_iter().rev() {
            monomials.term(Some(high_delta), carry(start, digits.len()));
        }
        Ok(monomials)
    }
}

pub(super) fn link_coefficient(
    recipe: Coefficient,
    link: &PortLink,
    lift: &WordLift<F128>,
) -> Result<F128, PortError> {
    if let Coefficient::Link { term, lift: word } = recipe {
        let coefficient = link.terms.get(term).ok_or_else(missing)?.coefficient;
        Ok(word.map_or(coefficient, |word| coefficient * lift.evaluate(word)))
    } else {
        Err(missing())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "test fixtures use checked valid geometry"
)]
mod tests;
