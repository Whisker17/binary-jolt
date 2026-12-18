//! The late link: `reduce.ports` with each linked family's `LinkAddr_P`
//! after its port members.

use super::{prove_ports, PortFamilyWitness};
use crate::error::BinaryJoltProverError;
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::proof::StandalonePortProof;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::{
    FamilyLinks, PortClaims, PortFamilies, PortPoints,
};
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, ProverTranscript};

impl PortFamilyWitness<'_> {
    /// Proves `reduce.ports` with `links`, one per family in key order: a
    /// linked family's `LinkAddr_P` follows its port members, claims the target
    /// its early proof bound and sends nothing; the batch
    /// `verify_linked_batch` checks.
    pub fn prove_linked<T: FieldTranscript<F128> + ProverTranscript>(
        ports: &PortFamilies,
        witnesses: &[PortFamilyWitness<'_>],
        links: &FamilyLinks<'_>,
        points: &PortPoints,
        fields: RamPortFields,
        transcript: &mut T,
        vectors: &mut impl VectorChallenges<T>,
    ) -> Result<Option<(StandalonePortProof, PortClaims)>, BinaryJoltProverError> {
        prove_ports(
            ports,
            witnesses,
            links,
            (points, fields),
            transcript,
            vectors,
        )
    }
}
