//! A straddle family's record-only members:
//! `LinkWeights`, `LinkCount`, `LinkTable`, and the cycle `OneHot`,
//! before the core members.

use super::super::builder::{Builder, Coefficient, MemberPlan, MirrorBuilder};
use super::super::family::{Functional, Pointer, PortError, PortFamily, Selector};
use super::super::members::PortColumn;
use super::super::reads::ReadPlan;
use super::{StraddlePoint, StraddleRead};
use crate::stages::link::pointer::mirror_summand;
use crate::stages::link::record::RecordRelation;

/// The record-only relations in member order.
const RELATIONS: [RecordRelation; 4] = [
    RecordRelation::LinkWeights,
    RecordRelation::LinkCount,
    RecordRelation::LinkTable,
    RecordRelation::OneHot,
];

impl PortFamily {
    /// The record-only members of a straddle family; none for another family.
    pub(in super::super) fn straddle_members(&self) -> &'static [RecordRelation] {
        match self.lowering.straddle_family() {
            Some(_) => &RELATIONS,
            None => &[],
        }
    }

    fn cycle_reads(&self, point: StraddlePoint) -> impl Iterator<Item = PortColumn> {
        (0..self.cycle.chunks().len()).map(move |chunk| {
            PortColumn::Read(Functional::Straddle(StraddleRead::Cycle { point, chunk }))
        })
    }

    /// One record-only member. `LinkWeights` comes first and spans the lane
    /// cube, which the family's first member must; its lane mask `[ℓ < 1]`
    /// counts each record once.
    pub(in super::super) fn plan_straddle(
        &self,
        relation: RecordRelation,
        reads: &ReadPlan,
    ) -> Result<MemberPlan, PortError> {
        let Selector::Tiles(tiles) = &self.selector else {
            return Err(PortError::Geometry("a scalar family needs public tiles"));
        };
        let class = tiles.class();
        let live = PortColumn::Tile { class };
        let mut builder = Builder::new(self, reads);
        match relation {
            RecordRelation::LinkWeights | RecordRelation::LinkCount => {
                let cycle: Vec<_> = self
                    .cycle_reads(StraddlePoint::Link)
                    .map(|key| builder.column(key))
                    .collect();
                if relation == RecordRelation::LinkWeights {
                    let mask = builder.column(PortColumn::Mask { words: 1 });
                    for key in [PortColumn::JointTile { class }, PortColumn::TraceWeight] {
                        let weight = builder.column(key);
                        builder.indexed(Coefficient::One, &[mask, weight], &cycle);
                    }
                } else {
                    let selector = builder.column(live);
                    builder.indexed(Coefficient::One, &[selector], &cycle);
                }
            }
            RecordRelation::LinkTable => {
                // The public sum of class codes and offsets is already evaluated
                // at u. Multiplying it by E(g) preserves it since Σ_g E(g) = 1.
                builder.term(Coefficient::StraddleClass, &[PortColumn::Equality]);
                let base = PortColumn::Read(Functional::Straddle(StraddleRead::Base));
                builder.term(
                    Coefficient::StraddleAddress,
                    &[PortColumn::Equality, live, base],
                );
            }
            RecordRelation::OneHot => {
                let equality = builder.column(PortColumn::Equality);
                let direct: Vec<_> = self
                    .cycle
                    .certified()
                    .map(|(chunk, _)| {
                        (
                            chunk,
                            builder.column(PortColumn::Read(Functional::Straddle(
                                StraddleRead::Cycle {
                                    point: StraddlePoint::Link,
                                    chunk,
                                },
                            ))),
                        )
                    })
                    .collect();
                let mirrored: Vec<_> = direct
                    .iter()
                    .map(|&(chunk, _)| {
                        builder.column(PortColumn::Read(Functional::Straddle(
                            StraddleRead::Mirror { chunk },
                        )))
                    })
                    .collect();
                let padding = [builder.column(PortColumn::Read(Functional::Straddle(
                    StraddleRead::Padding,
                )))];
                let used = [builder.column(live)];
                let mut sink = MirrorBuilder {
                    builder: &mut builder,
                    pointer: Pointer::Cycle,
                    selector: |_: &mut Builder<'_>, index| index,
                };
                mirror_summand(
                    &mut sink,
                    equality,
                    direct
                        .into_iter()
                        .zip(mirrored)
                        .map(|((i, a), b)| (i, (a, b))),
                    |_, _, (direct, mirror)| [direct, mirror],
                    padding,
                    |_, padding| (padding, used.iter().copied()),
                );
            }
            RecordRelation::GroupFlags
            | RecordRelation::GfIdentity
            | RecordRelation::IncHiAt
            | RecordRelation::ClIdentity
            | RecordRelation::PortAccess
            | RecordRelation::PortWrite
            | RecordRelation::PortBounds
            | RecordRelation::PortOneHot
            | RecordRelation::LinkAddr => {
                return Err(PortError::Geometry("not a straddle record-only member"));
            }
        }
        builder.finish(relation, relation == RecordRelation::LinkWeights)
    }
}
