//! Batch `reduce.ports` on a checked statement with a port plan: the prover's
//! `prove_reduce_ports` against the verifier's shared draws and `verify_linked_batch`,
//! with the RAM batches' bound values from RAM semantics.

use crate::key::{calls, family, port_code, Key, KECCAK, MULMOD};
use crate::records::{self, points, After, Bound, Earlier};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::stages::link::ports::{prove_reduce_ports, PortFamilyWitness, PortRecord};
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{
    PhaseNonces, PhaseTable, PlannedPhase, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::points::eq;
use binary_jolt_verifier::proof::StandalonePortProof;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::{
    draw_parameters, parameter_groups, verify_linked_batch, FamilyBound, FamilyInput, PortClaims,
    PortEndpoint, PortFamily, PortGeometry, PortPoints, PushedWeight,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::RecordedTranscript;
use jolt_field::F128;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use std::sync::Arc;

/// An occupied family of a fixture statement.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// The sponge flavours, one record each, over `2^records` records.
    Keccak { records: usize },
    /// One Keccak flavour alone, one record over `2^records` records.
    Single { flavour: usize, records: usize },
    /// `live` `MULMOD` records of `2^records`.
    Mulmod { records: usize, live: usize },
}

impl Kind {
    fn words(self) -> Vec<u32> {
        match self {
            Self::Keccak { .. } => KECCAK[..2].to_vec(),
            Self::Single { flavour, .. } => vec![KECCAK[flavour]],
            Self::Mulmod { .. } => vec![MULMOD],
        }
    }

    fn shape(self) -> (usize, usize) {
        match self {
            Self::Keccak { records } | Self::Single { records, .. } => (records, 0),
            Self::Mulmod { records, live } => (records, live),
        }
    }

    fn records(self) -> (Vec<PortRecord>, After) {
        match self {
            Self::Keccak { .. } => records::keccak(),
            Self::Single { flavour, .. } => records::single(flavour),
            Self::Mulmod { live, .. } => records::mulmod(live),
        }
    }
}

/// One family's records, earlier draws and bound values.
pub struct Case {
    pub records: Arc<Vec<PortRecord>>,
    pub earlier: Earlier,
    pub bound: Bound,
}

impl Case {
    /// `bound` as the members read it, with `pushed` as the view's weights.
    pub fn family_bound<'a>(
        &'a self,
        bound: &Bound,
        pushed: &'a dyn PushedWeight,
    ) -> FamilyBound<'a> {
        FamilyBound {
            link: None,
            access: Some(bound.access),
            written: bound.written,
            protected: bound.protected,
            residual: bound.residual,
            virtual_view: Some(self.earlier.view(pushed)),
        }
    }

    /// `ω_{P,π}` at a point: `eq(pushed[π], ·)`.
    pub fn pushed(&self) -> Box<dyn PushedWeight> {
        let points = self.earlier.pushed.clone();
        Box::new(move |port: usize, _: PortView, x: &[F128]| {
            eq(&points[port], x).map_err(Into::into)
        })
    }
}

/// A statement with admitted port families and each family's case, under
/// any commitment scheme.
pub struct Ported<'k, S: BitsCommitmentScheme = TransparentBits> {
    pub checked: CheckedInputs<'k, S>,
    pub points: PortPoints,
    pub cases: Vec<Case>,
    pub protected: bool,
}

/// `key`'s statement with `kinds` occupied, in key order, each family's
/// segments on the rectangles `rects` gives for the families.
pub fn ported<'k>(
    key: &'k Key,
    kinds: &[Kind],
    protected: bool,
    rects: impl FnOnce(&[PortFamily]) -> Vec<Vec<Rect>>,
) -> Ported<'k> {
    let checked = key.checked();
    let exponents = (checked.log_T(), checked.log_K_ram());
    let words: Vec<_> = kinds.iter().flat_map(|kind| kind.words()).collect();
    let groups = calls(&words);
    assert_eq!(groups.len(), kinds.len(), "one family per kind");
    let (ids, families): (Vec<_>, Vec<_>) = (kinds.iter().zip(groups))
        .map(|(kind, (id, calls))| {
            let (bits, live) = kind.shape();
            (id, family(&calls, bits, live, exponents))
        })
        .unzip();
    let plan: Vec<_> = (kinds.iter().zip(&ids))
        .map(|(kind, &id)| (id, kind.shape().0 as u8 + 1))
        .collect();
    let checked = checked.with_port_plan(&port_code(&words), &plan).unwrap();
    let points = points(exponents, 0x5be0_cd19);
    let rects = rects(&families);
    let mut geometries = Vec::new();
    let mut cases = Vec::new();
    for (index, ((kind, id), (family, rects))) in (kinds.iter().zip(ids))
        .zip(families.into_iter().zip(rects))
        .enumerate()
    {
        let (records, after) = kind.records();
        let seed = 0x6a09_e667 + index as u128;
        let earlier = Earlier::new(&family, points.clone(), seed);
        let bound = earlier.bind(&family, &records, after, protected);
        geometries.push(PortGeometry { id, family, rects });
        cases.push(Case {
            records: records.into(),
            earlier,
            bound,
        });
    }
    let checked = checked.with_port_families(geometries, protected).unwrap();
    Ported {
        checked,
        points,
        cases,
        protected,
    }
}

#[derive(Clone)]
pub struct RecordedPortBatch {
    pub proof: StandalonePortProof,
    pub nonces: PhaseNonces,
}

impl<S: BitsCommitmentScheme> Ported<'_, S> {
    pub fn fields(&self) -> RamPortFields {
        self.checked.port_plan().fields(self.protected)
    }

    pub fn port_phases(&self) -> Result<Vec<PlannedPhase>, BinaryJoltVerifierError> {
        let ports = self.checked.port_families().families();
        let phase = (!ports.is_empty())
            .then(|| parameter_groups(ports.iter().map(|g| &g.family), self.fields()));
        Ok(PhaseTable::for_phases(phase)?.planned_phases())
    }

    pub fn prove<T: FieldTranscript<F128> + ProverTranscript>(
        &self,
        transcript: &mut T,
    ) -> Option<(RecordedPortBatch, PortClaims)> {
        let tables: Vec<_> = self
            .cases
            .iter()
            .map(|case| case.earlier.pushed_tables())
            .collect();
        let pushed: Vec<_> = (tables.iter())
            .map(|tables| move |port: usize, _: PortView, row: usize| tables[port][row])
            .collect();
        let weights: Vec<_> = self.cases.iter().map(Case::pushed).collect();
        let witnesses: Vec<_> = (self.cases.iter().zip(&pushed).zip(&weights))
            .map(|((case, pushed), weights)| PortFamilyWitness {
                records: Arc::clone(&case.records),
                bound: case.family_bound(&case.bound, weights.as_ref()),
                pushed,
            })
            .collect();
        let mut vectors = VectorProver::for_statement(self.port_phases().unwrap());
        let ports = self.checked.port_families();
        let (proof, claims) = prove_reduce_ports(
            ports,
            &witnesses,
            &self.points,
            self.fields(),
            transcript,
            &mut vectors,
        )
        .unwrap()?;
        let nonces = vectors.finish().unwrap();
        Some((RecordedPortBatch { proof, nonces }, claims))
    }
    /// The verifier's late draws and batch, with `bound` in place of each
    /// family's bound values; each family's endpoint.
    pub fn endpoints(
        &self,
        batch: &RecordedPortBatch,
        bound: &[Bound],
        transcript: &mut RecordedTranscript,
    ) -> Result<Vec<PortEndpoint>, BinaryJoltVerifierError> {
        let ports = self.checked.port_families();
        let families = ports.families();
        let mut vectors = VectorVerifier::planned(batch.nonces.clone(), self.port_phases()?);
        let draws = draw_parameters(
            families.iter().map(|geometry| &geometry.family),
            self.fields(),
            transcript,
            &mut vectors,
        )?;
        vectors.finish()?;
        let pushed: Vec<_> = self.cases.iter().map(Case::pushed).collect();
        let inputs: Vec<_> = (draws.iter())
            .zip(self.cases.iter().zip(bound).zip(&pushed))
            .map(|(draws, ((case, bound), pushed))| FamilyInput {
                draws,
                bound: case.family_bound(bound, pushed.as_ref()),
            })
            .collect();
        verify_linked_batch(
            ports,
            &inputs,
            &vec![None; inputs.len()],
            &self.points,
            self.fields(),
            &batch.proof,
            transcript,
        )
    }

    pub fn verify_with(
        &self,
        batch: &RecordedPortBatch,
        bound: &[Bound],
        transcript: &mut RecordedTranscript,
    ) -> Result<PortClaims, BinaryJoltVerifierError> {
        let endpoints = self.endpoints(batch, bound, transcript)?;
        Ok(PortClaims::new(
            self.checked.port_families().families(),
            endpoints,
        )?)
    }

    pub fn verify(
        &self,
        batch: &RecordedPortBatch,
        transcript: &mut RecordedTranscript,
    ) -> Result<PortClaims, BinaryJoltVerifierError> {
        let bound: Vec<_> = self.cases.iter().map(|case| case.bound).collect();
        self.verify_with(batch, &bound, transcript)
    }
}
