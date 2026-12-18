//! The five early checks at the partition's flag-link point.

use super::{error, KeccakPortLinkDraw, LinkOutput, LINK_MEMBER_COUNT};
use crate::points;
use crate::stages::hosted::HostedMember;
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::stages::link::pointer::mirror_terms;
use crate::stages::link::record::{
    ColumnScope, ProductTerm, RecordCheck, RecordGeometry, RecordRelation,
};
use crate::stages::router::cycles::ports::FlagLinkDraw;
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;

/// One member column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkColumn {
    /// `eq(point, ·)` over the member's variables.
    Equality,
    Output(LinkOutput),
}

impl LinkColumn {
    pub fn scope(self) -> ColumnScope {
        ColumnScope::Call
    }
}

/// An early member: its relation, the source of each column and the point of
/// its equality column.
#[derive(Clone, Debug)]
pub struct LinkMember {
    check: RecordCheck,
    columns: Vec<LinkColumn>,
    point: Vec<F128>,
}

impl LinkMember {
    pub fn check(&self) -> &RecordCheck {
        &self.check
    }

    pub fn columns(&self) -> &[LinkColumn] {
        &self.columns
    }

    pub fn point(&self) -> &[F128] {
        &self.point
    }
}

#[derive(Default)]
struct Builder {
    columns: Vec<LinkColumn>,
    terms: Vec<ProductTerm>,
}

impl Builder {
    fn column(&mut self, column: LinkColumn) -> usize {
        if let Some(index) = self.columns.iter().position(|&other| other == column) {
            return index;
        }
        self.columns.push(column);
        self.columns.len() - 1
    }

    fn term(&mut self, coefficient: F128, factors: impl IntoIterator<Item = LinkColumn>) {
        let factors = factors
            .into_iter()
            .map(|column| self.column(column))
            .collect();
        self.terms.push(ProductTerm {
            coefficient,
            factors,
        });
    }

    fn finish(
        self,
        relation: RecordRelation,
        geometry: RecordGeometry,
        point: &[F128],
    ) -> Result<LinkMember, VerifierError> {
        let scopes = self.columns.iter().map(|column| column.scope()).collect();
        Ok(LinkMember {
            check: RecordCheck::new(relation, geometry, scopes, self.terms).map_err(error)?,
            columns: self.columns,
            point: point.to_vec(),
        })
    }
}

const FLAGS: [LinkColumn; 2] = [
    LinkColumn::Output(LinkOutput::Flag(0)),
    LinkColumn::Output(LinkOutput::Flag(1)),
];

impl KeccakPortShape {
    /// The early members in host order, each over the record coordinates.
    pub fn link_members(
        &self,
        draw: &KeccakPortLinkDraw,
        link: &FlagLinkDraw,
        r_3: &[F128],
    ) -> Result<Vec<LinkMember>, VerifierError> {
        let records = self.record_bits();
        let r_call = &link.r_link;
        if r_call.len() != records {
            return Err(error("r_link spans the record bits"));
        }
        self.members(draw, link.lane, r_call, r_3, None)
    }

    /// Compile the same relations with symbolic coefficients. The record point
    /// and cycle reads bind later. Only their dimensions affect the factors.
    pub fn link_template(
        &self,
        draw: &KeccakPortLinkDraw,
        lane: F128,
        mirror_constant: F128,
    ) -> Result<Vec<LinkMember>, VerifierError> {
        let record = vec![F128::zero(); self.record_bits()];
        let cycle = vec![F128::zero(); self.cycle_layout().bits()];
        self.members(draw, lane, &record, &cycle, Some(mirror_constant))
    }

    fn members(
        &self,
        draw: &KeccakPortLinkDraw,
        lane: F128,
        r_call: &[F128],
        r_3: &[F128],
        mirror_constant: Option<F128>,
    ) -> Result<Vec<LinkMember>, VerifierError> {
        let one = RecordGeometry::new(self.record_bits(), 0).map_err(error)?;
        let pointer = self.cycle_certificate(draw, r_3)?;
        let chunks: Vec<usize> = pointer.factor.direct_reads().flatten().collect();
        let paths: Vec<Vec<LinkColumn>> = (pointer.factor.products().into_iter())
            .map(|path| {
                path.into_iter()
                    .map(|read| {
                        let chunk = chunks.iter().position(|&other| other == read);
                        chunk
                            .map(|chunk| LinkColumn::Output(LinkOutput::Cycle(chunk)))
                            .ok_or_else(|| error("a cycle path outside the direct reads"))
                    })
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        let equality = LinkColumn::Equality;
        let mut members = Vec::with_capacity(LINK_MEMBER_COUNT);

        let mut weights = Builder::default();
        for (flag, &rho) in FLAGS.iter().zip(&draw.rho) {
            for path in &paths {
                weights.term(
                    rho,
                    [equality, *flag].into_iter().chain(path.iter().copied()),
                );
            }
        }
        members.push(weights.finish(RecordRelation::LinkWeights, one, r_call)?);

        let mut count = Builder::default();
        for flag in FLAGS {
            for path in &paths {
                count.term(F128::one(), [flag].into_iter().chain(path.iter().copied()));
            }
        }
        members.push(count.finish(RecordRelation::LinkCount, one, r_call)?);

        let mut table = Builder::default();
        for flag in FLAGS {
            table.term(lane, [equality, flag]);
        }
        members.push(table.finish(RecordRelation::LinkTable, one, r_call)?);

        let mut one_hot = Builder::default();
        let _equality = one_hot.column(equality);
        let blocks = self.cycle.block_count();
        let mut column = |output| one_hot.column(LinkColumn::Output(output));
        let layout = self.cycle_layout();
        let direct: Vec<_> = layout
            .certified()
            .map(|(i, _)| (i, column(LinkOutput::Cycle(i))))
            .collect();
        let pairs: Vec<_> = direct
            .into_iter()
            .map(|(i, read)| (i, (read, column(LinkOutput::Mirror(i)))))
            .collect();
        let padding: Vec<_> = (0..blocks)
            .map(|i| column(LinkOutput::Padding(i)))
            .collect();
        let used: Vec<_> = (0..2).map(|i| vec![column(LinkOutput::Flag(i))]).collect();
        one_hot.terms = mirror_terms(
            pointer.certificate.coefficients(),
            mirror_constant.unwrap_or_else(|| pointer.certificate.constant()),
            pairs,
            &padding,
            &used,
        );
        members.push(one_hot.finish(RecordRelation::OneHot, one, r_call)?);

        let mut group = Builder::default();
        let [first, second] = FLAGS;
        group.term(draw.prefix, [equality, second, first]);
        members.push(group.finish(RecordRelation::GroupFlags, one, r_call)?);

        Ok(members)
    }
}

/// An early member with its claimed sum and the early outputs sent by GroupFlags.
#[derive(Clone, Debug)]
pub struct LinkCheck {
    member: LinkMember,
    degrees: Vec<usize>,
    input: F128,
    outputs: Vec<F128>,
    /// The output each column reads, by column.
    values: Vec<Option<F128>>,
}

impl LinkCheck {
    /// `outputs` holds the early outputs in `wire` order.
    pub fn new(
        member: LinkMember,
        input: F128,
        outputs: &[F128],
        wire: &[LinkOutput],
    ) -> Result<Self, VerifierError> {
        let values = (member.columns.iter())
            .map(|column| match column {
                LinkColumn::Output(output) => wire
                    .iter()
                    .position(|other| other == output)
                    .and_then(|index| outputs.get(index).copied())
                    .map(Some)
                    .ok_or_else(|| error("a member output outside the wire")),
                LinkColumn::Equality => Ok(None),
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            degrees: member.check.degrees(),
            member,
            input,
            outputs: outputs.to_vec(),
            values,
        })
    }
}

impl HostedMember for LinkCheck {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> &[F128] {
        if self.member.check.relation() == RecordRelation::GroupFlags {
            &self.outputs
        } else {
            &[]
        }
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        let values = (self.member.columns.iter().zip(&self.values))
            .map(|(column, value)| match (column, value) {
                (_, Some(value)) => Ok(*value),
                (LinkColumn::Equality, None) => {
                    points::eq(&self.member.point, point).map_err(error)
                }
                (LinkColumn::Output(_), None) => Err(error("an unbound member output")),
            })
            .collect::<Result<Vec<_>, _>>()?;
        if values.is_empty() {
            return Ok(F128::zero());
        }
        self.member.check.evaluate(&values).map_err(error)
    }
}
