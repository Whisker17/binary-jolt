//! Trace-side port links of batch `router.cycles`: one `LinkCycle_P` per
//! occupied advice port flag family and one `LinkCycle_{B,c}` per occupied
//! Xbigint class, hosted after the native links.
//!
//! An empty plan has no link, draws nothing, sends nothing and leaves
//! `Advice(r_3)`, the increment owner and advice coverage as they are without
//! ports.

mod coverage;
mod members;
mod values;

use crate::error::BinaryJoltVerifierError;
use crate::grinding::{GroupKind, PhaseGroups, PhaseSite, VectorChallenges};
use crate::stages::memory::read::RamPortPlan;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::MemoryFamily;
use binary_jolt_isa::{BigintFlavour, PortCall};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

pub use crate::claims::router_cycle::ports::{
    ClassLink, ClassLinkDraw, FlagLink, FlagLinkDraw, LinkFlavour, PortRegister,
};
pub use coverage::{check_port_advice_coverage, PortClasses};
pub use members::PortLinkMember;
pub use values::{ClassLinkValues, FlagLinkValues, IncOwner, PortLinkValues};

impl ClassLink {
    pub fn new(flavour: BigintFlavour, record_bits: usize) -> Option<Self> {
        let call = PortCall::Bigint(flavour);
        let registers = call
            .ports()
            .map(|port| PortRegister::of_base(port.base_register))
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            family: RamPortPlan::family(call),
            registers,
            record_bits,
        })
    }
}

/// The present port links of a key: flag families in key order, then classes
/// in class order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortLinks {
    pub flags: Vec<FlagLink>,
    pub classes: Vec<ClassLink>,
}

impl PortLinks {
    /// The links of `plan`'s occupied families, with `e_P` from `exponents`
    /// (as given to `CheckedInputs::with_port_plan`) and `2^{e_P - 1}`
    /// records. A flag family lists every flavour its kind admits, so Keccak
    /// has four weights. `None` for a family this version cannot link.
    pub fn new(plan: &RamPortPlan, exponents: &[(usize, u8)]) -> Option<Self> {
        let mut links = Self::default();
        for family in plan.families() {
            let id = family.id;
            let record_bits = exponents
                .iter()
                .find(|&&(family, _)| family == id)
                .and_then(|&(_, e)| usize::from(e).checked_sub(1))?;
            let class = u8::try_from(id % 256).ok()?;
            match u8::try_from(id / 256)
                .ok()
                .and_then(MemoryFamily::from_kind)?
            {
                MemoryFamily::Keccak => {
                    let partition = *KeccakPartition::ALL.get(usize::from(class))?;
                    let calls = partition.flavours().map(PortCall::Keccak);
                    links.flags.push(FlagLink::new(id, &calls, record_bits)?);
                }
                MemoryFamily::Bigint => {
                    let link = ClassLink::new(BigintFlavour::from_index(class)?, record_bits)?;
                    if link.family != id {
                        return None;
                    }
                    links.classes.push(link);
                }
            }
        }
        Some(links)
    }

    pub fn is_empty(&self) -> bool {
        self.flags.is_empty() && self.classes.is_empty()
    }

    /// Whether a port family is occupied, so `router.cycles` sends
    /// `Advice(r_3)`: every port call is an `ADVICE` row, and each class's
    /// count enters the coverage equation through `count_M`.
    pub fn sends_advice(&self) -> bool {
        !self.is_empty()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PortLinkDraws {
    pub flags: Vec<FlagLinkDraw>,
    pub classes: Vec<ClassLinkDraw>,
}

fn draw<T: FieldTranscript<F128>>(
    transcript: &mut T,
    len: usize,
) -> Result<Vec<F128>, VerifierError> {
    transcript
        .challenge_vector(len)
        .map_err(|_| VerifierError::TranscriptRejected)
}

impl PortLinks {
    /// Draws each flag family in key order, as one coefficient message
    /// `α^A_π…, α_keep, α_lane, α_code` and then `r_{link,P}`, and then each
    /// class in class order, as `r_{link,c}` and then `α_{c,π}…, α_{c,inc}`.
    /// The batch calls it after the native link draws and before absorbing
    /// its input claims.
    pub fn draw<T: FieldTranscript<F128>>(
        &self,
        transcript: &mut T,
    ) -> Result<PortLinkDraws, VerifierError> {
        self.draw_groups(&mut |group| draw(transcript, group.len()))
    }

    pub(super) fn draw_groups<E: From<VerifierError>>(
        &self,
        draw: &mut impl FnMut(GroupKind) -> Result<Vec<F128>, E>,
    ) -> Result<PortLinkDraws, E> {
        let flags = self
            .flags
            .iter()
            .map(|link| Self::draw_flag(link, draw))
            .collect::<Result<_, _>>()?;
        let classes = self
            .classes
            .iter()
            .map(|link| Self::draw_class(link, draw))
            .collect::<Result<_, _>>()?;
        Ok(PortLinkDraws { flags, classes })
    }

    pub fn draw_protected<T: FieldTranscript<F128>>(
        &self,
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<PortLinkDraws, BinaryJoltVerifierError> {
        vectors.phase(transcript, PhaseSite::Link, |draws| {
            self.draw_groups(&mut |group| {
                draws.vector(group).map_err(BinaryJoltVerifierError::from)
            })
        })
    }

    /// Appends the groups [`Self::draw`] squeezes to the link phase, in its
    /// order (`docs/book/src/07-soundness.md`): per flag family its
    /// coefficients and `r_{link,P}`, then per class `r_{link,c}` and its
    /// coefficients. Each link client enters a relation of its own.
    pub fn push_groups(&self, phase: &mut PhaseGroups) {
        for link in &self.flags {
            let relation = phase.next_relation();
            phase.push(
                GroupKind::Linear {
                    len: link.ports.len() + 3,
                },
                relation,
            );
            let len = link.record_bits;
            phase.push(GroupKind::Point { len }, relation);
        }
        for link in &self.classes {
            let relation = phase.next_relation();
            phase.push(
                GroupKind::Point {
                    len: link.record_bits,
                },
                relation,
            );
            let len = link.registers.len() + 1;
            phase.push(GroupKind::Linear { len }, relation);
        }
    }

    fn draw_flag<E: From<VerifierError>>(
        link: &FlagLink,
        draw: &mut impl FnMut(GroupKind) -> Result<Vec<F128>, E>,
    ) -> Result<FlagLinkDraw, E> {
        let mut ports = draw(GroupKind::Linear {
            len: link.ports.len() + 3,
        })?;
        let tail = ports.split_off(link.ports.len());
        let &[keep, lane, code] = tail.as_slice() else {
            return Err(VerifierError::TranscriptRejected.into());
        };
        Ok(FlagLinkDraw {
            ports,
            keep,
            lane,
            code,
            r_link: draw(GroupKind::Point {
                len: link.record_bits,
            })?,
        })
    }

    fn draw_class<E: From<VerifierError>>(
        link: &ClassLink,
        draw: &mut impl FnMut(GroupKind) -> Result<Vec<F128>, E>,
    ) -> Result<ClassLinkDraw, E> {
        let r_link = draw(GroupKind::Point {
            len: link.record_bits,
        })?;
        let mut registers = draw(GroupKind::Linear {
            len: link.registers.len() + 1,
        })?;
        let inc = registers.pop().ok_or(VerifierError::TranscriptRejected)?;
        Ok(ClassLinkDraw {
            registers,
            inc,
            r_link,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests;
