//! `LinkCycle_P` and `LinkCycle_{B,c}` as hosted members of `router.cycles`.

use super::{
    ClassLink, ClassLinkDraw, FlagLink, FlagLinkDraw, PortLinkDraws, PortLinkValues, PortLinks,
};
use crate::claims::router_cycle::ports::{ClassLinkClaims, FlagLinkClaims, PortCells};
use crate::proof::RouterCycleValues;
use crate::stages::hosted::HostedMember;
use jolt_field::F128;
use jolt_verifier::VerifierError;

fn error(reason: String) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "router.cycles:ports".to_owned(),
        reason,
    }
}

/// One port link over the `log_T` cycle rounds, hosted after the native links.
/// Its endpoint is `r_3`, where its terminal value reads only its outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortLinkMember {
    degrees: Vec<usize>,
    z_link: F128,
    outputs: Vec<F128>,
    wire: Vec<F128>,
    final_claim: F128,
}

impl PortLinkMember {
    /// A flag family's member; `r_bit` is the six-coordinate word point.
    pub fn flag(
        link: &FlagLink,
        draw: &FlagLinkDraw,
        z_link: F128,
        claims: &FlagLinkClaims,
        log_T: usize,
        r_bit: &[F128],
    ) -> Result<Self, VerifierError> {
        let codes = link
            .codes(r_bit)
            .map_err(|source| error(source.to_string()))?;
        Ok(Self {
            degrees: vec![2; log_T],
            z_link,
            outputs: claims.outputs(link)?,
            wire: claims
                .weights
                .iter()
                .copied()
                .chain([claims.count])
                .collect(),
            final_claim: claims.final_claim(link, draw, &codes)?,
        })
    }

    pub fn class(
        link: &ClassLink,
        draw: &ClassLinkDraw,
        z_link: F128,
        claims: &ClassLinkClaims,
        log_T: usize,
    ) -> Result<Self, VerifierError> {
        Ok(Self {
            degrees: vec![2; log_T],
            z_link,
            outputs: claims.outputs(link)?,
            wire: vec![claims.weight],
            final_claim: claims.final_claim(link, draw)?,
        })
    }
}

impl PortLinks {
    /// The members in hosting order, flag families then classes, from the wire
    /// values and the router's cells. `Advice(r_3)` must be sent and the
    /// `inc_link` cell present whenever a link is.
    pub fn members(
        &self,
        draws: &PortLinkDraws,
        values: &PortLinkValues,
        router: &RouterCycleValues,
        log_T: usize,
        r_bit: &[F128],
    ) -> Result<Vec<PortLinkMember>, VerifierError> {
        if draws.flags.len() != self.flags.len()
            || values.flags.len() != self.flags.len()
            || draws.classes.len() != self.classes.len()
            || values.classes.len() != self.classes.len()
        {
            return Err(error("port link values do not match the links".to_owned()));
        }
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let (Some(inc_link), Some(advice)) = (values.inc_cell(router), router.advice) else {
            return Err(error(
                "a port link needs inc_link and Advice(r_3)".to_owned(),
            ));
        };
        let cells = PortCells {
            inc_link,
            rs1_value: router.rs1_value,
            rs2_value: router.rs2_value,
            rd_pre_value: router.rd_pre_value,
            advice,
            imm: router.imm,
        };
        let mut members = Vec::with_capacity(self.flags.len() + self.classes.len());
        for ((link, draw), value) in self.flags.iter().zip(&draws.flags).zip(&values.flags) {
            let claims = FlagLinkClaims {
                weights: value.weights.clone(),
                cells,
                count: value.count,
            };
            members.push(PortLinkMember::flag(
                link,
                draw,
                value.z_link,
                &claims,
                log_T,
                r_bit,
            )?);
        }
        for ((link, draw), value) in self.classes.iter().zip(&draws.classes).zip(&values.classes) {
            let claims = ClassLinkClaims {
                weight: value.weight,
                cells,
            };
            members.push(PortLinkMember::class(
                link,
                draw,
                value.z_link,
                &claims,
                log_T,
            )?);
        }
        if let Some(inc) = values.inc_link {
            let first = members
                .first_mut()
                .ok_or_else(|| error("missing Inc owner".to_owned()))?;
            // Flag counts follow the increment. Class members have a single weight.
            let weights = values.flags.first().map_or(1, |flag| flag.weights.len());
            first.wire.insert(weights, inc);
        }
        Ok(members)
    }
}

impl HostedMember for PortLinkMember {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.z_link
    }

    fn absorbs_outputs(&self) -> bool {
        false
    }

    fn wire_outputs(&self) -> &[F128] {
        &self.wire
    }

    fn output_claims(&self) -> &[F128] {
        &self.outputs
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        if point.len() != self.degrees.len() {
            return Err(error(format!(
                "endpoint has {} coordinates, not {}",
                point.len(),
                self.degrees.len()
            )));
        }
        Ok(self.final_claim)
    }
}
