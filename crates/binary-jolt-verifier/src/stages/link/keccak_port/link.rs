//! The early Keccak flag and cycle-pointer link.

mod claims;
mod members;

pub use members::{LinkCheck, LinkColumn, LinkMember};

use super::{KeccakPortError, KeccakPortShape, KeccakSegment};
use crate::bitz::bridge::ports::prefix::PortExit;
use crate::error::BinaryJoltVerifierError;
use crate::grinding::{GroupKind, PhaseGroups, PhaseSite, VectorChallenges};
use crate::points::EqualityWindows;
use crate::program::ProgramShape;
use crate::stages::hosted::HostedEndpoint;
use crate::stages::link::keccak::{PartitionGeometry, Proof, Routing};
use crate::stages::link::pointer::{AuxRead, MirrorCertificate, MirrorCoefficients, PointerFactor};
use crate::stages::reduce::cycles::family::TensorClaim;
use crate::stages::reduce::ports::{
    LinkSelector, LinkTerm, PointerSegments, PortFamily, PortGeometry, PortLink,
};
use crate::stages::router::cycles::ports::FlagLinkDraw;
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

pub(crate) fn error(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: STAGE.to_owned(),
        reason: reason.to_string(),
    }
}

/// The stage name of the early record members' errors.
pub const STAGE: &str = "reduce.families:KeccakPortRecord";

pub const LINK_MEMBER_COUNT: usize = 5;

/// Two flag coefficients, one prefix coefficient and two per cycle chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPortLinkDraw {
    pub rho: [F128; 2],
    pub prefix: F128,
    pub certificate: Vec<MirrorCoefficients>,
}

impl KeccakPortLinkDraw {
    /// Linear terms in member order. Pass field values for verification or
    /// source indices to compile the same input claims for a device.
    pub fn input_terms<T>(
        &self,
        [a, b]: [T; 2],
        count: T,
        link: T,
        address: T,
    ) -> [[Option<(F128, T)>; 2]; LINK_MEMBER_COUNT] {
        let one = F128::from_raw(1);
        let [x, y] = self.rho;
        [
            [Some((x, a)), Some((y, b))],
            [Some((one, count)), None],
            [Some((one, link)), Some((one, address))],
            [None, None],
            [None, None],
        ]
    }
}

/// One early output, in wire order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkOutput {
    /// `Fl_f` at `g*`.
    Flag(usize),
    /// The one-slot cycle factor's read of chunk `i` at `r_3`.
    Cycle(usize),
    /// `Ā_i`, chunk `i`'s read at the mirrored slice of `r_3`.
    Mirror(usize),
    /// The piece of `G` on cycle-pointer block `b`.
    Padding(usize),
}

/// A port geometry whose every rectangle spans its allocator exponent for a
/// Keccak shape. [`KeccakPortShape::link_geometry`] is the only constructor,
/// so the early tensor claims and the shard routing never add exponents a
/// caller set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkGeometry(PortGeometry);

impl LinkGeometry {
    pub fn port(&self) -> &PortGeometry {
        &self.0
    }

    pub fn routing(&self, shape: &KeccakPortShape) -> Result<PartitionGeometry, VerifierError> {
        let count = shape.capacity().count_ones() as usize;
        let pieces = |segment, columns: usize| {
            let start = shape.first_segment(segment)?.checked_mul(count)?;
            self.0
                .rects
                .get(start..)?
                .get(..columns * count)
                .map(<[_]>::to_vec)
        };
        let lanes = shape.word_segments(KeccakSegment::S12).collect::<Vec<_>>();
        Ok(PartitionGeometry {
            kind: shape.partition(),
            flags: pieces(KeccakSegment::Flags, 1)
                .ok_or_else(|| error("Keccak flags without a rectangle"))?,
            checkpoint: pieces(KeccakSegment::S12, lanes.len())
                .ok_or_else(|| error("Keccak checkpoint without a rectangle"))?,
            lanes,
            capacity: shape.capacity(),
            cycle_bits: shape.cycle_layout().bits(),
        })
    }
}

impl KeccakPortShape {
    /// Checks `geometry`'s rectangles against this shape's exponents
    /// ([`Self::port_geometry`]) once, before any early claim reads them.
    pub fn link_geometry(&self, geometry: &PortGeometry) -> Result<LinkGeometry, KeccakPortError> {
        let checked = self.port_geometry(geometry.family.clone(), &geometry.rects)?;
        Ok(LinkGeometry(checked))
    }
}

/// The early link's public inputs: the family's flag-link draws, the router's
/// `z_{link,P}`, `W_f(r_3)` and `count_P(r_3)`, and the points `r_bit`, `r_3`.
#[derive(Clone, Copy, Debug)]
pub struct EarlyLink<'a> {
    pub draw: &'a FlagLinkDraw,
    pub z_link: F128,
    /// `W_f(r_3)` in flavour order.
    pub weights: &'a [F128],
    pub count: F128,
    pub r_bit: &'a [F128],
    pub r_3: &'a [F128],
}

/// The early record proof: `z_{addr,P}`, sent with the `LinkTable` input, and
/// the record outputs, which the host batch carries on the wire.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeccakPortRecordProof {
    pub address: F128,
    pub outputs: Vec<F128>,
}

/// A port-era Keccak family's payload: the early record proof, then the
/// native reduction proved after the trace commitment.
#[derive(Clone, Debug)]
pub struct KeccakPortProof {
    /// Encoding context supplied by the enclosing native proof.
    pub program_shape: Option<ProgramShape>,
    pub records: Vec<KeccakPortRecordProof>,
    pub native: Proof,
    /// Shared round fields followed by the round nonces, in tick order.
    pub ticks: Vec<u8>,
    /// The native and port residuals when the bigint bridge does not carry them.
    pub prefix_exit: Option<(F128, PortExit)>,
}

/// The one-slot cycle factor at `r_3` and its mirror certificate.
struct CyclePointer {
    factor: PointerFactor,
    certificate: MirrorCertificate,
}

impl KeccakPortShape {
    /// `d_ptr`, the cycle pointer's chunks.
    fn cycle_chunks(&self) -> usize {
        self.cycle_layout().chunks().len()
    }

    fn link_group_lengths(&self) -> [usize; 3] {
        [2, 1, MirrorCoefficients::draws(self.cycle_layout())]
    }

    pub fn record_phase(&self) -> PhaseGroups {
        let mut phase = PhaseGroups::new(PhaseSite::KeccakRecords);
        for (relation, len) in self.link_group_lengths().into_iter().enumerate() {
            phase.push(GroupKind::Linear { len }, relation);
        }
        phase
    }

    /// The early block draws three scalars, one padding coefficient per cycle
    /// chunk and one mirror coefficient per certified cycle chunk.
    pub fn link_draws(&self) -> Result<usize, VerifierError> {
        Ok(self.link_group_lengths().into_iter().sum())
    }

    /// The early members' degrees in host order.
    pub fn link_degrees(&self) -> Result<Vec<Vec<usize>>, VerifierError> {
        let zero = F128::zero();
        let draw = KeccakPortLinkDraw {
            rho: [zero; 2],
            prefix: zero,
            certificate: MirrorCoefficients::zero(self.cycle_layout()),
        };
        let members = self.link_template(&draw, zero, zero)?;
        Ok(members
            .iter()
            .map(|member| member.check().degrees())
            .collect())
    }

    /// Draws the early parameter block in one challenge vector.
    pub fn parse_link_draws(&self, values: Vec<F128>) -> Result<KeccakPortLinkDraw, VerifierError> {
        let mut next = values.into_iter();
        let mut take = || {
            next.next()
                .ok_or_else(|| error("truncated Keccak link draw"))
        };
        let rho = [take()?, take()?];
        let prefix = take()?;
        let certificate =
            MirrorCoefficients::split(self.cycle_layout(), next.as_slice()).map_err(error)?;
        Ok(KeccakPortLinkDraw {
            rho,
            prefix,
            certificate,
        })
    }

    /// Two flags, direct and mirrored cycle reads, then the padding pieces.
    pub fn link_outputs(&self) -> Vec<LinkOutput> {
        self.link_output_iter().collect()
    }

    pub(crate) fn link_output_iter(&self) -> impl Iterator<Item = LinkOutput> + '_ {
        (0..2)
            .map(LinkOutput::Flag)
            .chain((0..self.cycle_chunks()).map(LinkOutput::Cycle))
            .chain(
                self.cycle_layout()
                    .certified()
                    .map(|(i, _)| LinkOutput::Mirror(i)),
            )
            .chain((0..self.cycle.block_count()).map(LinkOutput::Padding))
    }

    /// The cycle pointer's committed chunks and blocks, widest block first.
    pub fn cycle_segments(&self) -> PointerSegments {
        let first = self.first_segment(KeccakSegment::Cycle).unwrap_or_default();
        self.cycle.segments(first)
    }

    fn cycle_certificate(
        &self,
        draw: &KeccakPortLinkDraw,
        r_3: &[F128],
    ) -> Result<CyclePointer, VerifierError> {
        let layout = self.cycle_layout();
        let mut tables = EqualityWindows::default();
        let factor =
            PointerFactor::one_slot_with_tables(layout, r_3, &mut tables).map_err(error)?;
        if factor.direct_reads().any(|read| read.is_none()) {
            return Err(error("a one-slot cycle read without its direct alias"));
        }
        let certificate = MirrorCertificate::new_with_tables(
            layout,
            &factor,
            r_3,
            draw.certificate.clone(),
            &mut tables,
        )
        .map_err(error)?;
        Ok(CyclePointer {
            factor,
            certificate,
        })
    }

    /// The linear read of each pointer output at `r_3`, its public constant
    /// included, in output order. The flags have no pointer read.
    pub fn link_reads(
        &self,
        draw: &KeccakPortLinkDraw,
        r_3: &[F128],
    ) -> Result<Vec<Option<AuxRead>>, VerifierError> {
        let pointer = self.cycle_certificate(draw, r_3)?;
        let layout = self.cycle_layout();
        let segments = self.cycle_segments();
        self.link_output_iter()
            .map(|output| {
                let missing = || error("Keccak cycle read outside the certificate");
                Ok(match output {
                    LinkOutput::Flag(_) => None,
                    LinkOutput::Cycle(chunk) => {
                        let read = pointer.factor.direct_reads().nth(chunk).flatten();
                        let read = read.and_then(|read| pointer.factor.reads().get(read));
                        Some(read.cloned().ok_or_else(missing)?)
                    }
                    LinkOutput::Mirror(chunk) => Some(
                        pointer
                            .certificate
                            .mirrored_read(chunk)
                            .cloned()
                            .ok_or_else(missing)?,
                    ),
                    LinkOutput::Padding(block) => {
                        let block = segments.blocks.get(block).ok_or_else(missing)?;
                        let holds = |column| {
                            segments
                                .committed_column(layout, column)
                                .is_some_and(|column| block.columns.contains(&column))
                        };
                        Some(
                            pointer
                                .certificate
                                .padding_piece(layout, holds)
                                .map_err(error)?,
                        )
                    }
                })
            })
            .collect()
    }

    /// Protects the record site, draws the parameter block and binds
    /// `z_{addr,P}`: the prover's and the verifier's first early steps, before
    /// any host absorbs its inputs and draws mixing.
    pub fn open_link<T: FieldTranscript<F128>>(
        &self,
        address: F128,
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<KeccakPortLinkDraw, BinaryJoltVerifierError> {
        let draw = self.draw_link(transcript, vectors)?;
        transcript.append(&address);
        Ok(draw)
    }

    pub(crate) fn draw_link<T: FieldTranscript<F128>>(
        &self,
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<KeccakPortLinkDraw, BinaryJoltVerifierError> {
        let groups = self.link_group_lengths();
        let values = vectors.phase(transcript, PhaseSite::KeccakRecords, |draws| {
            draws.linear_block(&groups)
        })?;
        let draw = self.parse_link_draws(values)?;
        Ok(draw)
    }

    /// [`Self::open_link`], then the five early members. The caller's host
    /// absorbs their inputs and draws mixing next.
    pub fn prepare_link<T: FieldTranscript<F128>>(
        &self,
        link: &EarlyLink<'_>,
        proof: &KeccakPortRecordProof,
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<(KeccakPortLinkDraw, Vec<LinkCheck>), BinaryJoltVerifierError> {
        let draw = self.open_link(proof.address, transcript, vectors)?;
        let members = self.early_members(link, proof.address, &draw)?;
        let outputs = &proof.outputs;
        let wire = self.link_outputs();
        if outputs.len() != wire.len() {
            return Err(error("Keccak early link dimensions").into());
        }
        let checks = (members.into_iter())
            .map(|(member, input)| LinkCheck::new(member, input, outputs, &wire))
            .collect::<Result<_, _>>()?;
        Ok((draw, checks))
    }

    pub(crate) fn early_members(
        &self,
        link: &EarlyLink<'_>,
        address: F128,
        draw: &KeccakPortLinkDraw,
    ) -> Result<Vec<(LinkMember, F128)>, BinaryJoltVerifierError> {
        let members = self.link_members(draw, link.draw, link.r_3)?;
        let weights = link
            .weights
            .try_into()
            .map_err(|_| error("Keccak early link dimensions"))?;
        let inputs = draw.input_terms(weights, link.count, link.z_link, address);
        Ok(members
            .into_iter()
            .zip(inputs)
            .map(|(member, terms)| {
                let input = terms.into_iter().flatten().map(|(c, v)| c * v).sum();
                (member, input)
            })
            .collect())
    }

    /// Binds the early outputs at the five members' common record endpoint.
    pub fn finish_link(
        &self,
        geometry: &LinkGeometry,
        r_3: &[F128],
        draw: &KeccakPortLinkDraw,
        endpoints: &[HostedEndpoint],
        outputs: &[F128],
    ) -> Result<Vec<TensorClaim>, VerifierError> {
        let point = &endpoints
            .last()
            .filter(|_| endpoints.len() == LINK_MEMBER_COUNT)
            .ok_or_else(|| error("Keccak early endpoint inventory"))?
            .point;
        if point.len() != self.record_bits() {
            return Err(error("Keccak early endpoint dimensions"));
        }
        if endpoints
            .iter()
            .any(|endpoint| endpoint.point != *point || endpoint.residual.is_some())
        {
            return Err(error("Keccak early endpoints end at one point"));
        }
        self.link_claims(geometry, draw, r_3, point, outputs)
    }

    /// Draws the instance point after the trace root and before the outer batch.
    pub fn native_routing<T: FieldTranscript<F128>>(
        &self,
        geometry: &LinkGeometry,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Routing, BinaryJoltVerifierError> {
        Routing::joint([geometry.routing(self)?], (transcript, vectors))
    }
}

/// A Keccak family's late `LinkAddr_P` from its flag-link draw: `r_call`, the
/// record point `r_{link,P}`, and for each active flavour `f` and port
/// `π ∈ J_f` the coefficient `α^A_π` on `Fl_f`. Its target is the early
/// proof's `z_{addr,P}`.
pub fn late_link(family: &PortFamily, draw: &FlagLinkDraw) -> Result<PortLink, VerifierError> {
    if draw.r_link.len() != family.records {
        return Err(error("Keccak address link needs the record point"));
    }
    let terms = (family.lowering.active())
        .map(|(f, port, _)| {
            let coefficient = *draw
                .ports
                .get(port)
                .ok_or_else(|| error("one α^A per port"))?;
            Ok(LinkTerm {
                port,
                coefficient,
                selector: LinkSelector::Flag(f),
            })
        })
        .collect::<Result<_, VerifierError>>()?;
    Ok(PortLink {
        record: draw.r_link.clone(),
        terms,
    })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests inspect literal valid fixtures and their perturbations"
)]
mod tests;
