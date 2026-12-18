//! A port member as a hosted sum-check member: the verifier evaluates its
//! public columns at the endpoint and takes its committed reads from the proof.

use super::family::{Functional, PortError, Selector};
use super::members::{PortColumn, PortMember};
use crate::bitz::bridge::ports::PortView;
use crate::bitz::bridge::weights::{prefix_mass, Omega};
use crate::points;
use crate::stages::hosted::HostedMember;
use jolt_field::F128;
use jolt_verifier::VerifierError;
use std::cell::OnceCell;

/// The pushed weight `ω_{P,π}` of a virtual view at an endpoint `(ℓ, g)`.
pub trait PushedWeight {
    fn evaluate(&self, port: usize, view: PortView, point: &[F128]) -> Result<F128, PortError>;
}

impl<F: Fn(usize, PortView, &[F128]) -> Result<F128, PortError>> PushedWeight for F {
    fn evaluate(&self, port: usize, view: PortView, point: &[F128]) -> Result<F128, PortError> {
        self(port, view, point)
    }
}

/// A port member with its claimed sum and opened reads.
pub struct PortCheck<'a> {
    member: &'a PortMember,
    degrees: Vec<usize>,
    input: F128,
    outputs: &'a [F128],
    pushed: Box<dyn PushedWeight + 'a>,
}

impl<'a> PortCheck<'a> {
    /// `outputs` are the values of [`PortMember::opened`], in order.
    pub fn new(
        member: &'a PortMember,
        input: F128,
        outputs: &'a [F128],
        pushed: Box<dyn PushedWeight + 'a>,
    ) -> Result<Self, PortError> {
        if outputs.len() != member.opened().count() {
            return Err(PortError::Geometry("one output claim per committed read"));
        }
        Ok(Self {
            degrees: member.check.degrees(),
            member,
            input,
            outputs,
            pushed,
        })
    }

    /// `member`'s terminal at `point` from its opened values `outputs`, in
    /// [`PortMember::opened`] order.
    pub fn terminal(
        member: &PortMember,
        outputs: &[F128],
        pushed: &dyn PushedWeight,
        point: &[F128],
    ) -> Result<F128, PortError> {
        let mut outputs = outputs.iter().copied();
        let read = |_| {
            outputs
                .next()
                .ok_or(PortError::Geometry("missing output claim"))
        };
        Self::terminal_with(member, read, pushed, point)
    }

    pub(super) fn terminal_with(
        member: &PortMember,
        read: impl FnMut(Functional) -> Result<F128, PortError>,
        pushed: &dyn PushedWeight,
        point: &[F128],
    ) -> Result<F128, PortError> {
        let ends = MemberEnds {
            slots: member.check.geometry().slots(),
            selector: &member.selector,
            trace: member
                .trace
                .as_ref()
                .map(|(omega, bits)| (omega, bits.as_slice())),
            member: &member.point,
            point,
        };
        let values = ends.column_values(&member.columns, read, pushed, (&OnceCell::new(), None))?;
        Ok(member.check.evaluate(&values)?)
    }
}

/// Where a member's columns are evaluated: its lane count, its family's
/// selector, the point of its public equality and the batch endpoint.
pub(super) struct MemberEnds<'p> {
    pub(super) slots: usize,
    pub(super) selector: &'p Selector,
    pub(super) trace: Option<(&'p Omega, &'p [F128])>,
    pub(super) member: &'p [F128],
    pub(super) point: &'p [F128],
}

impl MemberEnds<'_> {
    /// Each column's value at the endpoint: public columns evaluated here,
    /// committed reads from `read`.
    pub(super) fn column_values(
        &self,
        columns: &[PortColumn],
        mut read: impl FnMut(Functional) -> Result<F128, PortError>,
        pushed: &dyn PushedWeight,
        (equality, lane_prefixes): (&OnceCell<F128>, Option<&[F128]>),
    ) -> Result<Vec<F128>, PortError> {
        let (lane, record) = self
            .point
            .split_at_checked(self.slots)
            .ok_or(PortError::Geometry(
                "the endpoint must span the member's rounds",
            ))?;
        let rho_record = self.member;
        let window = |_| PortError::Geometry("a prefix outside its cube");
        let tiles = || match self.selector {
            Selector::Tiles(tiles) => Ok(tiles),
            Selector::Flags => Err(PortError::Geometry("a flag family has no tiles")),
        };
        let record_equality = || -> Result<_, PortError> {
            if let Some(&value) = equality.get() {
                return Ok(value);
            }
            let value = points::eq(rho_record, record)?;
            Ok(*equality.get_or_init(|| value))
        };
        let mut out = Vec::with_capacity(columns.len());
        for &column in columns {
            let value = match column {
                PortColumn::Equality => record_equality()?,
                PortColumn::Mask { words } => match lane_prefixes {
                    Some(prefixes) => *prefixes
                        .get(words)
                        .ok_or(PortError::Geometry("a prefix outside its cube"))?,
                    None => prefix_mass(lane, words).map_err(window)?,
                },
                PortColumn::Tile { class } => tiles()?.mass(class, record)?,
                PortColumn::JointTile { class } => {
                    tiles()?.joint_mass(class, rho_record, record)?
                }
                PortColumn::TraceWeight => match self.trace {
                    Some((weight, bits)) => weight
                        .evaluate(record, bits)
                        .map_err(|_| PortError::Geometry("a trace weight outside its cube"))?,
                    None => F128::default(),
                },
                PortColumn::Pushed { port, view } => pushed.evaluate(port, view, self.point)?,
                PortColumn::Read(functional) => read(functional)?,
            };
            out.push(value);
        }
        Ok(out)
    }
}

impl HostedMember for PortCheck<'_> {
    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> &[F128] {
        self.outputs
    }

    fn expected_final_claim(&self, point: &[F128]) -> Result<F128, VerifierError> {
        Ok(Self::terminal(
            self.member,
            self.outputs,
            self.pushed.as_ref(),
            point,
        )?)
    }
}
