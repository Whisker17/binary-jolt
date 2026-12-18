//! Each occupied family's late link from the router's port links.

use super::super::family::PortError;
use super::geometry::{PortFamilies, PortGeometry};
use super::links::{FamilyLink, LinkSelector, PortLink};
use crate::stages::link::keccak_port::link::late_link;
use crate::stages::router::cycles::ports::{
    ClassLink, FlagLink, PortLinkDraws, PortLinkValues, PortLinks,
};
use binary_jolt_arith::MemoryFamily;
use jolt_field::F128;
use jolt_verifier::VerifierError;

/// A family's owned late link and the targets [`FamilyLink`] borrows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LateLink {
    pub link: PortLink,
    pub target: F128,
    pub weight: Option<F128>,
}

impl LateLink {
    pub fn family(&self) -> FamilyLink<'_> {
        FamilyLink {
            link: &self.link,
            target: self.target,
            weight: self.weight,
        }
    }
}

/// What `reduce.ports` reads from `router.cycles` for its late links: the
/// port link draws and sent values, `r_3`, and the Keccak early proof's
/// bound address share when a Keccak family is occupied.
#[derive(Clone, Copy, Debug)]
pub struct LateInputs<'a> {
    pub draws: &'a PortLinkDraws,
    pub values: &'a PortLinkValues,
    pub r_3: &'a [F128],
    pub keccak_addresses: &'a [F128],
}

impl LateInputs<'_> {
    /// `PortPoints::r_3`: `r_3`, present exactly when `links` has an Xbigint
    /// class, whose late link reads the router's cycle point.
    pub fn class_point(&self, links: &PortLinks) -> Option<Vec<F128>> {
        (!links.classes.is_empty()).then(|| self.r_3.to_vec())
    }

    fn links(
        self,
        families: &[PortGeometry],
        links: &PortLinks,
    ) -> Result<Vec<Option<LateLink>>, VerifierError> {
        let Self {
            draws,
            values,
            keccak_addresses,
            ..
        } = self;
        if draws.flags.len() != links.flags.len()
            || draws.classes.len() != links.classes.len()
            || values.classes.len() != links.classes.len()
            || keccak_addresses.len() != links.flags.len()
            || families
                .iter()
                .filter(|family| !family.is_straddle())
                .count()
                != links.flags.len() + links.classes.len()
        {
            return Err(error("router port links without their families"));
        }
        let mut keccak = keccak_addresses.iter().copied();
        let mut flags = links.flags.iter().zip(&draws.flags).peekable();
        let mut classes = links
            .classes
            .iter()
            .zip(&draws.classes)
            .zip(&values.classes)
            .peekable();
        families
            .iter()
            .map(|geometry| {
                if geometry.is_straddle() {
                    return Ok(None);
                }
                let flag = flags.next_if(|(link, _)| link.family == geometry.id);
                let class = classes.next_if(|((link, _), _)| link.family == geometry.id);
                match (geometry.kind()?, flag, class) {
                    (MemoryFamily::Keccak, Some((_, draw)), None) => Ok(Some(LateLink {
                        link: late_link(&geometry.family, draw)?,
                        target: keccak
                            .next()
                            .ok_or_else(|| error("a Keccak family without its address share"))?,
                        weight: None,
                    })),
                    (MemoryFamily::Bigint, None, Some(((link, draw), value))) => {
                        Ok(Some(LateLink {
                            link: PortLink::class(link, draw)?,
                            target: value.z_link,
                            weight: Some(value.weight),
                        }))
                    }
                    _ => Err(error("a port family without its router link")),
                }
            })
            .collect()
    }
}

/// The selectors and port indices fixed by the router's admitted links.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LinkShape {
    pub(super) terms: Vec<(usize, LinkSelector)>,
    pub(super) weights: bool,
}

pub(super) fn schedule_links(
    families: &[PortGeometry],
    links: &PortLinks,
) -> Result<Vec<Option<LinkShape>>, PortError> {
    if links.is_empty() {
        return Ok((0..families.len()).map(|_| None).collect());
    }
    let mismatch = || PortError::Geometry("the admitted port links disagree with their families");
    if families
        .iter()
        .filter(|family| !family.is_straddle())
        .count()
        != links.flags.len() + links.classes.len()
    {
        return Err(mismatch());
    }
    let mut flags = links.flags.iter().peekable();
    let mut classes = links.classes.iter().peekable();
    families
        .iter()
        .map(|geometry| {
            if geometry.is_straddle() {
                return Ok(None);
            }
            let flag = flags.next_if(|link| link.family == geometry.id);
            let class = classes.next_if(|link| link.family == geometry.id);
            link_shape(geometry, flag, class).map(Some)
        })
        .collect()
}

#[cfg(feature = "test-utils")]
pub(super) fn schedule_link(
    geometry: &PortGeometry,
    links: &PortLinks,
) -> Result<Option<LinkShape>, PortError> {
    if geometry.is_straddle() || links.is_empty() {
        return Ok(None);
    }
    let flag = links
        .flags
        .binary_search_by_key(&geometry.id, |link| link.family)
        .ok()
        .and_then(|index| links.flags.get(index));
    let class = links
        .classes
        .binary_search_by_key(&geometry.id, |link| link.family)
        .ok()
        .and_then(|index| links.classes.get(index));
    link_shape(geometry, flag, class).map(Some)
}

fn link_shape(
    geometry: &PortGeometry,
    flag: Option<&FlagLink>,
    class: Option<&ClassLink>,
) -> Result<LinkShape, PortError> {
    let mismatch = || PortError::Geometry("the admitted port links disagree with their families");
    let family = &geometry.family;
    let shape = match (geometry.kind()?, flag, class) {
        (MemoryFamily::Keccak, Some(link), None) if link.record_bits == family.records => {
            let terms = family
                .lowering
                .active()
                .map(|(flag, port, _)| {
                    (port < link.ports.len())
                        .then_some((port, LinkSelector::Flag(flag)))
                        .ok_or_else(mismatch)
                })
                .collect::<Result<_, _>>()?;
            LinkShape {
                terms,
                weights: false,
            }
        }
        (MemoryFamily::Bigint, None, Some(link)) if link.record_bits == family.records => {
            LinkShape {
                terms: (0..link.registers.len())
                    .map(|port| (port, LinkSelector::Live))
                    .collect(),
                weights: true,
            }
        }
        _ => return Err(mismatch()),
    };
    Ok(shape)
}

fn error(reason: &str) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.ports".to_owned(),
        reason: reason.to_owned(),
    }
}

/// The late links of the occupied advice families in key order, with no
/// late link for a straddle family. Each advice family matches the
/// router's link of the same family id: Keccak's `LinkAddr_P` from its flag
/// draw, targeting the early proof's bound share from `keccak_addresses`, and class
/// `c`'s targeting its sent `z_{link,c}` with `w_c` as `LinkWeights`'s
/// target. Rejects a router link without its family.
pub fn late_links(
    ports: &PortFamilies,
    links: &PortLinks,
    late: LateInputs<'_>,
) -> Result<Vec<Option<LateLink>>, VerifierError> {
    late.links(ports.families(), links)
}
