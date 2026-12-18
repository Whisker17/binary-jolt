//! Occupied straddle links hosted in `router.cycles`.

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixed test values")]
mod tests;

use crate::claims::router_cycle::ports::{
    evaluate_link, evaluate_slots, LinkOutput, LinkSource, LinkTerm,
};
use crate::grinding::{GroupKind, PhaseGroups};
use crate::points::{visit_ram_address, WordLift};
use crate::stages::hosted::HostedMember;
use crate::stages::reduce::cycles::bits_reduction::BitsColumnClaim;
use crate::stages::reduce::ports::{StraddleBound, StraddlePoints};
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::Layout;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

const STAGE: &str = "router.cycles:zicclsm";

fn error(reason: &str) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_owned(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkDraws {
    pub alpha: [F128; 2],
    pub u: Vec<F128>,
}

impl LinkDraws {
    pub fn terms(&self) -> Vec<LinkTerm> {
        let [kind, place] = self.alpha;
        vec![
            LinkTerm::with_source(kind, 0, LinkSource::Code),
            LinkTerm::with_source(place, 0, LinkSource::Address),
        ]
    }

    pub fn output_slots(first: bool) -> Vec<LinkOutput> {
        first
            .then_some([
                LinkOutput::Source(LinkSource::Code),
                LinkOutput::Source(LinkSource::Address),
            ])
            .into_iter()
            .flatten()
            .chain([LinkOutput::Weight(0)])
            .collect()
    }
}

/// The router's Zicclsm draws.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StraddleDraws {
    /// Per family in [`Family::ALL`] order, its link draws when occupied.
    pub links: [Option<LinkDraws>; 2],
}

impl StraddleDraws {
    /// Draws for each occupied family
    /// `(α_K, α_A)` as one message and `u_P` over its `m_P` record bits.
    pub fn draw<T: FieldTranscript<F128>>(
        records: [Option<usize>; 2],
        transcript: &mut T,
    ) -> Result<Self, VerifierError> {
        Self::draw_groups(records, &mut |group| {
            transcript
                .challenge_vector(group.len())
                .map_err(|_| VerifierError::TranscriptRejected)
        })
    }

    pub(super) fn draw_groups<E: From<VerifierError>>(
        records: [Option<usize>; 2],
        draw: &mut impl FnMut(GroupKind) -> Result<Vec<F128>, E>,
    ) -> Result<Self, E> {
        let mut links = [None, None];
        for (link, records) in links.iter_mut().zip(records) {
            if let Some(records) = records {
                let alpha = <[F128; 2]>::try_from(draw(GroupKind::Linear { len: 2 })?)
                    .map_err(|_| error("two link coefficients"))?;
                *link = Some(LinkDraws {
                    alpha,
                    u: draw(GroupKind::Point { len: records })?,
                });
            }
        }
        Ok(Self { links })
    }

    /// Appends the groups [`Self::draw`] squeezes to the link phase, in its
    /// order, with a separate relation per occupied family.
    pub fn push_groups(records: [Option<usize>; 2], phase: &mut PhaseGroups) {
        for records in records.into_iter().flatten() {
            let relation = phase.next_relation();
            phase.push(GroupKind::Linear { len: 2 }, relation);
            phase.push(GroupKind::Point { len: records }, relation);
        }
    }

    /// The points the straddle families' record-only members read.
    pub fn points(&self, r_3: Vec<F128>) -> StraddlePoints {
        StraddlePoints {
            r_3,
            links: self.links.clone(),
            trace: [None, None],
        }
    }
}

/// The hosted router cells. Shared trace words come from the native router.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StraddleValues {
    pub cells: Option<[F128; 2]>,
    pub families: [Option<StraddleFamilyValues>; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StraddleFamilyValues {
    pub count: F128,
    pub link: F128,
    pub weight: F128,
}

impl StraddleValues {
    pub fn members(
        &self,
        draws: &StraddleDraws,
        log_T: usize,
    ) -> Result<Vec<StraddleCycleMember>, VerifierError> {
        let populated = self.families.map(|value| value.is_some());
        if !draws.links.iter().map(Option::is_some).eq(populated)
            || self.cells.is_some() != populated.contains(&true)
        {
            return Err(error(
                "straddle router values disagree with the declared families",
            ));
        }
        let mut members = Vec::new();
        let mut cells = self.cells;
        for (values, link) in self.families.into_iter().zip(&draws.links) {
            let (Some(values), Some(link), Some([code, address])) = (values, link, self.cells)
            else {
                continue;
            };
            let source = |source| {
                Some(match source {
                    LinkSource::Code => code,
                    LinkSource::Address => address,
                    LinkSource::Register(_)
                    | LinkSource::Inc
                    | LinkSource::Advice
                    | LinkSource::Imm => return None,
                })
            };
            let weights = [values.weight];
            let outputs = evaluate_slots(
                LinkDraws::output_slots(cells.take().is_some()),
                &weights,
                source,
            )?;
            let terminal = evaluate_link(&link.terms(), &weights, source)?;
            members.push(StraddleCycleMember {
                degrees: vec![2; log_T],
                input: values.link,
                outputs,
                terminal,
            });
        }
        Ok(members)
    }

    pub(crate) fn column_claims(
        &self,
        layout: &Layout,
        r_bit: &[F128],
    ) -> Result<Vec<BitsColumnClaim<F128>>, VerifierError> {
        let [pos, _] = layout.pos_ra();
        let mut claims = Vec::new();
        if let Some([_, address]) = self.cells {
            let mut support = Vec::new();
            let lift = WordLift::new(r_bit).map_err(|_| error("invalid bit point"))?;
            visit_ram_address(pos, layout.ram_ra(), &lift, |column, weight| {
                support.push((column, weight));
                Ok(())
            })
            .map_err(|_| error("invalid relative address layout"))?;
            claims.push(BitsColumnClaim {
                support,
                value: address,
            });
        }
        Ok(claims)
    }

    pub fn bound(&self, family: Family) -> Option<StraddleBound> {
        let index = Family::ALL.iter().position(|&other| other == family)?;
        let value = self.families.get(index)?.as_ref()?;
        Some(StraddleBound {
            weights: value.weight,
            count: value.count,
            link: value.link,
        })
    }
}

/// One member of the batch, with its final claim from its outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StraddleCycleMember {
    degrees: Vec<usize>,
    input: F128,
    outputs: Vec<F128>,
    terminal: F128,
}

impl HostedMember for StraddleCycleMember {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn absorbs_outputs(&self) -> bool {
        false
    }

    fn wire_outputs(&self) -> &[F128] {
        &self.outputs
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        if point.len() != self.degrees.len() {
            return Err(error("an endpoint off the cycle cube"));
        }
        Ok(self.terminal)
    }
}
