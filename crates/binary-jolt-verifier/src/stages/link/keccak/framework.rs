//! Record hosting and the complete native Keccak obligation bundle.

use super::{Proof, RoutedClaims, Routing};
use crate::bitz::bridge::ports::OffsetGather;
use crate::error::BinaryJoltVerifierError;
use crate::grinding::{StreamPhases, VectorChallenges};
use crate::proof::stream::{Source, Stream};
use crate::stages::hosted::{HostInput, HostedEndpoint};
use crate::stages::link::keccak_port::link::{
    EarlyLink, KeccakPortLinkDraw, KeccakPortProof, LinkCheck, LinkGeometry, LinkMember,
};
use crate::stages::link::keccak_port::KeccakPortShape;
use crate::stages::reduce::cycles::family::TensorClaim;
use crate::statement::KeccakPortFamily;
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use jolt_verifier::VerifierError;

pub fn error(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.families:Keccak".to_owned(),
        reason: reason.to_string(),
    }
}

struct PartitionHost<'a> {
    shape: &'a KeccakPortShape,
    geometry: &'a LinkGeometry,
    prepared: Option<(KeccakPortLinkDraw, usize)>,
    endpoint: Option<Vec<TensorClaim>>,
}

pub(crate) struct EarlyMembers {
    pub addresses: Vec<F128>,
    members: Vec<(LinkMember, Vec<usize>, F128)>,
}
impl EarlyMembers {
    pub fn inputs(&self) -> impl Iterator<Item = HostInput<'_>> {
        self.members
            .iter()
            .map(|(_, degrees, claim)| HostInput::derived(degrees, *claim))
    }
}

pub struct KeccakChain<'a> {
    partitions: Vec<PartitionHost<'a>>,
    native: Option<RoutedClaims>,
    component: Option<&'a KeccakPortProof>,
}
impl<'a> KeccakChain<'a> {
    pub fn port<T: FieldTranscript<F128>>(
        tables: &'a [KeccakPortFamily],
        geometries: &'a [LinkGeometry],
        proof: &'a KeccakPortProof,
        channels: (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Self, BinaryJoltVerifierError> {
        let mut chain = Self::new(tables, geometries, proof)?;
        chain.verify_native(channels)?;
        Ok(chain)
    }

    /// `memory.bytecode` hosts each occupied partition's early members.
    pub(crate) fn new(
        tables: &'a [KeccakPortFamily],
        geometries: &'a [LinkGeometry],
        proof: &'a KeccakPortProof,
    ) -> Result<Self, BinaryJoltVerifierError> {
        if tables.len() != proof.records.len() {
            return Err(error("Keccak record proof inventory mismatch").into());
        }
        let mut chain = Self::from_layout(tables, geometries)?;
        chain.component = Some(proof);
        Ok(chain)
    }

    /// The layout alone determines routing and the number of record hosts.
    pub fn from_layout(
        tables: &'a [KeccakPortFamily],
        geometries: &'a [LinkGeometry],
    ) -> Result<Self, BinaryJoltVerifierError> {
        if tables.len() != geometries.len() {
            return Err(error("Keccak record proof inventory mismatch").into());
        }
        let partitions = tables
            .iter()
            .zip(geometries)
            .map(|(table, geometry)| PartitionHost {
                shape: &table.shape,
                geometry,
                prepared: None,
                endpoint: None,
            })
            .collect();
        Ok(Self {
            partitions,
            native: None,
            component: None,
        })
    }

    pub(crate) fn routing<T: FieldTranscript<F128>>(
        &self,
        channels: (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<Routing, BinaryJoltVerifierError> {
        let geometry = self
            .partitions
            .iter()
            .map(|partition| partition.geometry.routing(partition.shape))
            .collect::<Result<Vec<_>, _>>()?;
        Routing::joint(geometry, channels)
    }

    pub(crate) fn input(&self) -> Result<(&'a Proof, &'a [u8]), VerifierError> {
        let proof = self
            .component
            .ok_or_else(|| error("missing Keccak component"))?;
        Ok((&proof.native, &proof.ticks))
    }

    pub(crate) fn set_native(&mut self, native: RoutedClaims) {
        self.native = Some(native);
    }

    pub(crate) fn verify_native<T: FieldTranscript<F128>>(
        &mut self,
        (transcript, vectors): (&mut T, &mut impl VectorChallenges<T>),
    ) -> Result<(), BinaryJoltVerifierError> {
        if self.native.is_none() {
            self.native = Some(
                self.routing((transcript, vectors))?
                    .verify(self.input()?.0, (transcript, vectors))?,
            );
        }
        Ok(())
    }

    pub fn verify_native_stream<'wire, S: Source<'wire>, T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
        phases: &mut StreamPhases,
        stream: &mut Stream<'wire, S>,
    ) -> Result<(), BinaryJoltVerifierError> {
        if self.native.is_none() {
            let routing =
                phases.with(stream, transcript, |t, vectors| self.routing((t, vectors)))?;
            self.native = Some(routing.verify_stream(transcript, phases, stream)?);
        }
        Ok(())
    }

    pub(crate) fn register_ram(
        &mut self,
        transcript: &mut impl FieldTranscript<F128>,
    ) -> Result<[OffsetGather; 2], BinaryJoltVerifierError> {
        self.native
            .as_mut()
            .ok_or_else(|| error("Keccak GKR was not completed"))?
            .register_ram(transcript)
    }

    /// Protects each record draw and binds the address shares before the host inputs.
    pub fn prepare_host<T: FieldTranscript<F128>>(
        &mut self,
        links: &[EarlyLink<'_>],
        r_bit: &[F128],
        r_3: &[F128],
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<Vec<LinkCheck>, BinaryJoltVerifierError> {
        if self.partitions.len() != links.len() {
            return Err(error("Keccak early link inventory").into());
        }
        let mut members = Vec::new();
        let proof = self
            .component
            .ok_or_else(|| error("missing Keccak component"))?;
        for ((partition, link), record) in self.partitions.iter_mut().zip(links).zip(&proof.records)
        {
            if partition.prepared.is_some() {
                return Err(error("Keccak record host prepared twice").into());
            }
            if link.r_bit != r_bit || link.r_3 != r_3 {
                return Err(error("Keccak early link at other points").into());
            }
            let (draw, checks) = partition
                .shape
                .prepare_link(link, record, transcript, vectors)?;
            partition.prepared = Some((draw, checks.len()));
            members.extend(checks);
        }
        Ok(members)
    }

    pub(crate) fn draw_records<T: FieldTranscript<F128>>(
        &mut self,
        links: &[EarlyLink<'_>],
        transcript: &mut T,
        phases: &mut StreamPhases,
        stream: &mut Stream<'_>,
    ) -> Result<EarlyMembers, BinaryJoltVerifierError> {
        if self.partitions.len() != links.len() {
            return Err(error("Keccak early link inventory").into());
        }
        let mut addresses = Vec::new();
        let mut members = Vec::new();
        for (partition, link) in self.partitions.iter_mut().zip(links) {
            let draw = phases.with(stream, transcript, |t, v| partition.shape.draw_link(t, v))?;
            let [address] = stream.values()?;
            transcript.append(&address);
            addresses.push(address);
            let early = partition.shape.early_members(link, address, &draw)?;
            partition.prepared = Some((draw, early.len()));
            members.extend(early.into_iter().map(|(m, c)| {
                let degrees = m.check().degrees();
                (m, degrees, c)
            }));
        }
        Ok(EarlyMembers { addresses, members })
    }

    pub(crate) fn read_records(
        &self,
        early: EarlyMembers,
        stream: &mut Stream<'_>,
    ) -> Result<(Vec<LinkCheck>, Vec<Vec<F128>>), BinaryJoltVerifierError> {
        let mut checks = Vec::new();
        let mut outputs = Vec::new();
        let mut members = early.members.into_iter();
        for partition in &self.partitions {
            let (_, n) = partition
                .prepared
                .as_ref()
                .ok_or_else(|| error("Keccak record host not prepared"))?;
            let wire = partition.shape.link_outputs();
            let values = stream.vector(wire.len())?;
            for (member, _, input) in members.by_ref().take(*n) {
                checks.push(LinkCheck::new(member, input, &values, &wire)?);
            }
            outputs.push(values);
        }
        Ok((checks, outputs))
    }

    pub fn finish_host(
        &mut self,
        r_3: &[F128],
        endpoints: &[HostedEndpoint],
    ) -> Result<(), VerifierError> {
        let proof = self
            .component
            .ok_or_else(|| error("missing Keccak component"))?;
        self.finish_records(
            r_3,
            endpoints,
            proof.records.iter().map(|record| record.outputs.as_slice()),
        )
    }

    pub(crate) fn finish_records<'v>(
        &mut self,
        r_3: &[F128],
        mut endpoints: &[HostedEndpoint],
        outputs: impl ExactSizeIterator<Item = &'v [F128]>,
    ) -> Result<(), VerifierError> {
        if outputs.len() != self.partitions.len() {
            return Err(error("Keccak record output inventory"));
        }
        for (partition, record) in self.partitions.iter_mut().zip(outputs) {
            let (draw, members) = partition
                .prepared
                .as_ref()
                .ok_or_else(|| error("Keccak record host not prepared"))?;
            let records = endpoints
                .split_off(..*members)
                .ok_or_else(|| error("Keccak record host endpoint inventory"))?;
            partition.endpoint = Some(partition.shape.finish_link(
                partition.geometry,
                r_3,
                draw,
                records,
                record,
            )?);
        }
        if !endpoints.is_empty() {
            return Err(error("Keccak record host endpoint inventory"));
        }
        Ok(())
    }

    pub fn finish(self) -> Result<RoutedClaims, BinaryJoltVerifierError> {
        let mut claims = Vec::new();
        for partition in self.partitions {
            let endpoint = partition
                .endpoint
                .ok_or_else(|| error("Keccak record endpoint not completed"))?;
            claims.extend(endpoint);
        }
        let mut native = self
            .native
            .ok_or_else(|| error("Keccak GKR was not completed"))?;
        native.prepend_record_claims(claims);
        Ok(native)
    }
}
