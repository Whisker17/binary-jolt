//! Counts are derived from the admitted placement; no group marker or record count is sent.

use super::CoverageProof;
use crate::bitz::bridge::certificate::PointerCertificate;
use crate::bitz::bridge::claims::SourceComposition;
use crate::bitz::bridge::reads::ReadPlan;
use crate::bitz::prepared::PreparedInteger;
use crate::bitz::proof::wire::{write_values, Reader, WireBound};
use crate::error::ProofDecodeError;
use crate::statement::FamilyDescriptor;
use binary_jolt_arith::integer::placement::RecordPlacement;
use jolt_field::F128;

#[derive(Clone, Debug)]
pub(crate) struct CoverageShape {
    weights: usize,
    reads: usize,
    outputs: usize,
}

impl CoverageShape {
    pub(crate) fn new(
        placement: &RecordPlacement,
        composition: &SourceComposition,
        read_plan: &ReadPlan,
    ) -> Self {
        let weights = composition.sources().len();
        let reads = read_plan.len();
        let outputs = PointerCertificate::planned_read_count(placement);
        Self {
            weights,
            reads,
            outputs,
        }
    }

    pub(crate) fn wire_bound(
        &self,
        placement: &RecordPlacement,
        owns_exit: bool,
    ) -> Result<u64, ProofDecodeError> {
        let mut bound = WireBound::default();
        bound.fields(usize::from(owns_exit && placement.pointer().is_some()))?;
        bound.fields(self.weights)?;
        bound.fields(self.reads)?;
        bound.fields(usize::from(placement.pointer().is_some()))?;
        bound.fields(self.outputs)?;
        Ok(bound.bytes())
    }

    fn validate(
        &self,
        placement: &RecordPlacement,
        proof: &CoverageProof,
    ) -> Result<(), ProofDecodeError> {
        if proof.counts != *placement.counts()
            || proof.weights.len() != self.weights
            || proof.reads.len() != self.reads
            || proof.coverage.len() != usize::from(placement.pointer().is_some())
            || proof.outputs.len() != usize::from(self.outputs != 0)
            || proof
                .outputs
                .iter()
                .any(|values| values.len() != self.outputs)
            || placement.pointer().is_none() && proof.exit != F128::default()
        {
            return Err(ProofDecodeError::ProofShape);
        }
        Ok(())
    }
}

impl CoverageProof {
    pub(crate) fn read_prepared(
        reader: &mut Reader<'_>,
        families: &FamilyDescriptor,
        prepared: &PreparedInteger,
    ) -> Result<Self, ProofDecodeError> {
        let placement = families
            .integer_placement()
            .ok_or(ProofDecodeError::ProofShape)?;
        let shape = prepared.coverage();
        let exit = if placement.pointer().is_none() {
            F128::default()
        } else {
            reader
                .values(1)?
                .first()
                .copied()
                .ok_or(ProofDecodeError::Truncated)?
        };
        let weights = reader.values(shape.weights)?;
        let reads = reader.values(shape.reads)?;
        let coverage = reader.values(usize::from(placement.pointer().is_some()))?;
        let outputs = if shape.outputs == 0 {
            Vec::new()
        } else {
            vec![reader.values(shape.outputs)?]
        };
        Ok(Self {
            counts: *placement.counts(),
            exit,
            weights,
            reads,
            coverage,
            outputs,
        })
    }

    pub(crate) fn encode_prepared(
        &self,
        families: &FamilyDescriptor,
        prepared: &PreparedInteger,
    ) -> Result<Vec<u8>, ProofDecodeError> {
        let placement = families
            .integer_placement()
            .ok_or(ProofDecodeError::ProofShape)?;
        let shape = prepared.coverage();
        shape.validate(placement, self)?;
        let mut out = Vec::new();
        if placement.pointer().is_some() {
            write_values(&mut out, &[self.exit]);
        }
        for values in [&self.weights, &self.reads, &self.coverage] {
            write_values(&mut out, values);
        }
        for values in &self.outputs {
            write_values(&mut out, values);
        }
        Ok(out)
    }
}

// keep: (e) an extra mirror before G leaves a field after the admitted M certificate.
#[test]
#[expect(
    clippy::unwrap_used,
    reason = "the compact placement and its wire size are fixed"
)]
fn compact_m_rejects_an_exempt_mirror() {
    use crate::key::FamilyEntry;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::{Addon, Configuration, Layout};

    let config = Configuration::RV64I.with(Addon::M);
    let layout = Layout::new_with_configuration(22, 28, 0, config).unwrap();
    let entries = FamilyEntry::of(config);
    let counts = MOpcode::ALL.map(|op| if op == MOpcode::MUL { 31 } else { 0 });
    let families = FamilyDescriptor::new(&layout, 5, &entries, &vec![0; entries.len()])
        .unwrap()
        .with_integer_counts(&counts)
        .unwrap();
    let prepared = PreparedInteger::new(&families).unwrap();
    let shape = prepared.coverage();
    assert_eq!(shape.outputs, 6);
    let decode = |bytes: &[u8]| {
        let mut reader = Reader::new(bytes);
        let proof = CoverageProof::read_prepared(&mut reader, &families, &prepared)?;
        assert_eq!(proof.outputs.iter().map(Vec::len).sum::<usize>(), 6);
        reader.finish()
    };
    let mut bytes = vec![0; 16 * (2 + shape.weights + shape.reads + 6)];
    decode(&bytes).unwrap();
    let _ = bytes.splice(bytes.len() - 16..bytes.len() - 16, [1; 16]);
    assert!(matches!(
        decode(&bytes),
        Err(ProofDecodeError::TrailingBytes)
    ));
}
