//! Packed-key and packed-advice members of the Spartan outer sumcheck.

pub mod comparison;
pub mod decoder;
#[cfg(test)]
mod tests;

use crate::stages::hosted::{device::HostedDeviceSpec, HostedProver};
use binary_jolt_arith::integer::Record;
use binary_jolt_verifier::bitz::leaves::BoundPiece;
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::sparse::{
    MemberKind, SparseError, SparseGeometry, SparseMember, SparsePrologue, PROLOGUE_TAG,
};
use jolt_field::F128;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_transcript::{FieldTranscript, ProverTranscript};
use std::sync::Arc;

#[cfg(feature = "test-utils")]
use super::piop::Witness;
use super::witness::source::{RecordReader, RecordSource};
use comparison::ComparisonKernel;
use decoder::DecoderKernel;

pub fn prologue<T: FieldTranscript<F128> + ProverTranscript>(
    layout: &IntegerLayout,
    geometry: &SparseGeometry,
    decoder: &[BoundPiece],
    transcript: &mut T,
) -> Result<(Option<u64>, SparsePrologue), SparseError> {
    let nonce = if geometry.prologue_loss() > 0 {
        transcript.append_bytes(PROLOGUE_TAG);
        let bits = geometry
            .prologue_bits()
            .map_err(|_| SparseError::Transcript)?;
        transcript
            .public_grind(bits)
            .map_err(|_| SparseError::Transcript)?
    } else {
        None
    };
    let prologue = SparsePrologue::draw(layout, geometry, decoder.iter(), transcript)?;
    Ok((nonce, prologue))
}

pub(super) fn members(
    prologue: &SparsePrologue,
    records: Option<&Arc<dyn RecordSource + Send>>,
) -> Result<Vec<Box<dyn HostedProver>>, SparseError> {
    prologue
        .members()
        .iter()
        .map(|member| {
            let source = records.ok_or(SparseError::Shape)?;
            if source.counts()[member.opcode() as usize] != member.block().records {
                return Err(SparseError::Shape);
            }
            Ok(Box::new(Pending {
                member: member.clone(),
                source: Arc::clone(source),
                cpu: None,
            }) as Box<dyn HostedProver>)
        })
        .collect()
}

/// The checked member and its original records before either backend binds a variable.
pub struct SparseSpec<'a> {
    pub member: &'a SparseMember,
    source: &'a (dyn RecordSource + Send),
}

impl SparseSpec<'_> {
    pub fn records(&self, start: usize, out: &mut [Record]) -> Result<(), SparseError> {
        if start
            .checked_add(out.len())
            .is_none_or(|end| end > self.member.block().records as usize)
        {
            return Err(SparseError::Shape);
        }
        self.source
            .fill_records(self.member.opcode(), start, out)
            .map_err(|_| SparseError::Shape)
    }
}

// Defer the CPU histogram and packed decoder until the first CPU round.
struct Pending {
    member: SparseMember,
    source: Arc<dyn RecordSource + Send>,
    cpu: Option<Box<dyn HostedProver>>,
}

impl Pending {
    fn start(&self) -> Result<Box<dyn HostedProver>, SparseError> {
        let member = &self.member;
        let records = RecordReader::owned(member.opcode(), Arc::clone(&self.source));
        Ok(match member.kind() {
            MemberKind::Comparison(relation) => Box::new(ComparisonKernel::from_reader(
                member.block(),
                records,
                relation.clone(),
                member.degrees().to_vec(),
            )?),
            MemberKind::Decoder(weights) => Box::new(DecoderKernel::from_reader(
                member.block(),
                records,
                weights,
                member.degrees().to_vec(),
                member.input_claim(),
            )?),
        })
    }
}

impl ProveRounds<F128> for Pending {
    fn num_rounds(&self) -> usize {
        self.degrees().len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F128>,
        round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        if self.cpu.is_none() {
            self.cpu = Some(self.start().map_err(SumcheckError::backend)?);
        }
        self.cpu
            .as_mut()
            .ok_or_else(|| SumcheckError::backend(SparseError::Shape))?
            .prove_round(bind, round, previous_claim)
    }

    fn finish_rounds(&mut self, point: F128) -> Result<(), SumcheckError<F128>> {
        self.cpu
            .as_mut()
            .ok_or_else(|| SumcheckError::backend(SparseError::Shape))?
            .finish_rounds(point)
    }
}

impl HostedProver for Pending {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        self.cpu
            .is_none()
            .then_some(HostedDeviceSpec::Sparse(SparseSpec {
                member: &self.member,
                source: self.source.as_ref(),
            }))
    }
    fn degrees(&self) -> &[usize] {
        self.member.degrees()
    }
    fn input_claim(&self) -> F128 {
        self.member.input_claim()
    }
    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        self.cpu
            .as_ref()
            .ok_or_else(|| SumcheckError::backend(SparseError::Shape))?
            .output_claims()
    }
}

#[cfg(feature = "test-utils")]
pub fn fixture_members(
    prologue: &SparsePrologue,
    witness: &Witness,
) -> Result<Vec<Box<dyn HostedProver>>, SparseError> {
    let records: Arc<dyn RecordSource + Send> = Arc::new(witness.clone());
    members(prologue, Some(&records))
}
