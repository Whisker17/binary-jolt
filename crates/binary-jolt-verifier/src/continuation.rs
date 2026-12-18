//! Public chunk endpoints. Absence of this block is the original single proof.

use binary_jolt_arith::{Configuration, Grid, TraceExponent};

use crate::{
    commitment::BitsCommitmentScheme,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    proof::SnapshotValues,
    snapshot::{SnapshotIdentity, SnapshotRequest},
    stages::memory::value::verify::SnapshotEvaluations,
    statement::CheckedInputs,
    transcript::{absorb, Fields128},
};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

pub const CHUNK_LOG_RAM_MAX: u8 = 31;

#[cfg(not(target_os = "zkvm"))]
use {crate::commitment::StaticGeometry, binary_jolt_arith::Bytecode};

/// Returns the exclusive end of the padded static image region of an ordered fixture image.
#[cfg(not(target_os = "zkvm"))]
pub fn fixture_image_end(
    bytecode: &Bytecode,
    image: &[(u64, u64)],
    image_base: u64,
) -> Option<u64> {
    let start = image.first().map_or(image_base, |word| word.0);
    let words = match image.last() {
        Some(&(last, _)) => u128::from(last.checked_sub(start)?) + 1,
        None => 0,
    };
    let geometry =
        StaticGeometry::for_image_words(bytecode.configuration(), bytecode.log_K(), words).ok()?;
    start.checked_add(1_u64 << geometry.log_image_words())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Single,
    First,
    Middle,
    Last,
}
impl Role {
    pub(crate) fn wire_code(self) -> u8 {
        match self {
            Self::Single => 0,
            Self::First => 1,
            Self::Middle => 2,
            Self::Last => 3,
        }
    }

    pub fn has_input(self) -> bool {
        matches!(self, Self::Middle | Self::Last)
    }
    pub fn has_output(self) -> bool {
        matches!(self, Self::First | Self::Middle)
    }
}

/// Correlated endpoint fields are present by construction; register widths and
/// snapshot dimensions are checked before the preamble.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Continuation {
    First {
        pc_in: u64,
        t_c: u64,
        pc_out: u64,
        r_out: Vec<u64>,
        snapshot_out: SnapshotIdentity,
    },
    Middle {
        pc_in: u64,
        c: u32,
        t_c: u64,
        pc_out: u64,
        r_in: Vec<u64>,
        r_out: Vec<u64>,
        snapshot_in: SnapshotIdentity,
        snapshot_out: SnapshotIdentity,
    },
    Last {
        pc_in: u64,
        c: u32,
        r_in: Vec<u64>,
        snapshot_in: SnapshotIdentity,
    },
}
impl Continuation {
    pub(crate) fn supports_configuration(configuration: Configuration) -> bool {
        !configuration.zbc() || configuration.m()
    }

    pub fn role(&self) -> Role {
        match self {
            Self::First { .. } => Role::First,
            Self::Middle { .. } => Role::Middle,
            Self::Last { .. } => Role::Last,
        }
    }
    pub fn index(&self) -> u32 {
        match self {
            Self::First { .. } => 0,
            Self::Middle { c, .. } | Self::Last { c, .. } => *c,
        }
    }
    pub fn has_input(&self) -> bool {
        self.role().has_input()
    }
    pub fn has_output(&self) -> bool {
        self.role().has_output()
    }
    pub fn t_c(&self) -> Option<u64> {
        match self {
            Self::First { t_c, .. } | Self::Middle { t_c, .. } => Some(*t_c),
            Self::Last { .. } => None,
        }
    }
    pub fn pc_in(&self) -> u64 {
        match self {
            Self::First { pc_in, .. } | Self::Middle { pc_in, .. } | Self::Last { pc_in, .. } => {
                *pc_in
            }
        }
    }
    pub fn pc_out(&self) -> Option<u64> {
        match self {
            Self::First { pc_out, .. } | Self::Middle { pc_out, .. } => Some(*pc_out),
            Self::Last { .. } => None,
        }
    }
    pub fn r_in(&self) -> Option<&[u64]> {
        match self {
            Self::Middle { r_in, .. } | Self::Last { r_in, .. } => Some(r_in),
            Self::First { .. } => None,
        }
    }
    pub fn r_out(&self) -> Option<&[u64]> {
        match self {
            Self::First { r_out, .. } | Self::Middle { r_out, .. } => Some(r_out),
            Self::Last { .. } => None,
        }
    }
    pub fn snapshot_in(&self) -> Option<&SnapshotIdentity> {
        match self {
            Self::Middle { snapshot_in, .. } | Self::Last { snapshot_in, .. } => Some(snapshot_in),
            Self::First { .. } => None,
        }
    }
    pub fn snapshot_out(&self) -> Option<&SnapshotIdentity> {
        match self {
            Self::First { snapshot_out, .. } | Self::Middle { snapshot_out, .. } => {
                Some(snapshot_out)
            }
            Self::Last { .. } => None,
        }
    }
    pub(crate) fn check_shape(&self, register_count: usize) -> Result<(), BinaryJoltVerifierError> {
        if (self.has_input() && self.index() == 0)
            || self
                .r_in()
                .into_iter()
                .chain(self.r_out())
                .any(|r| r.len() != register_count)
        {
            return Err(BinaryJoltVerifierError::ContinuationShape);
        }
        Ok(())
    }
    /// Every admitted instruction, a fused straddle included, is one cycle.
    pub(crate) const fn min_log_trace(_: Configuration) -> u8 {
        1
    }

    /// Checks C0 for a non-Single chunk. Certified-profile admission remains a
    /// separate check on the verifier preprocessing.
    pub fn check_admission(
        configuration: Configuration,
        has_pad: bool,
        log_T: u8,
        log_K_ram: u8,
    ) -> Result<(), BinaryJoltVerifierError> {
        let _admitted = TraceExponent::try_from(u64::from(log_T))?;
        if !Self::supports_configuration(configuration)
            || configuration.ap() && !has_pad
            || log_T < Self::min_log_trace(configuration)
            || log_K_ram > CHUNK_LOG_RAM_MAX
        {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 0 });
        }
        Ok(())
    }
    /// The real cycle count must be positive and fit the padded domain.
    pub fn check_cycles(&self, log_T: TraceExponent) -> Result<(), BinaryJoltVerifierError> {
        if self
            .t_c()
            .is_some_and(|t| t == 0 || usize::try_from(t).map_or(true, |t| t > log_T.cycles()))
        {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 });
        }
        Ok(())
    }
    pub fn check_entry(&self, entry_pc: u64) -> Result<(), BinaryJoltVerifierError> {
        if self.role() == Role::First && self.pc_in() != entry_pc {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 });
        }
        Ok(())
    }
    pub(crate) fn check_boundaries(
        &self,
        log_T: TraceExponent,
        log_K_ram: u8,
        entry_pc: u64,
        grid: &Grid,
    ) -> Result<(), BinaryJoltVerifierError> {
        let has_pad = grid.pad_index().is_some();
        self.check_cycles(log_T)?;
        if self
            .t_c()
            .is_some_and(|t| t < (1_u64 << log_T.get()) && !has_pad)
        {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 2 });
        }
        if self
            .snapshot_in()
            .into_iter()
            .chain(self.snapshot_out())
            .any(|s| !(5..=log_K_ram).contains(&s.n()))
        {
            return Err(BinaryJoltVerifierError::ContinuationSnapshotSize);
        }
        self.check_entry(entry_pc)?;
        if (self.has_input() && !grid.is_text_pc(self.pc_in()))
            || self.pc_out().is_some_and(|p| !grid.is_text_pc(p))
        {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 4 });
        }
        Ok(())
    }
    /// C5: `x0` is zero and no word above `x31` is set.
    pub(crate) fn check_final_state(
        &self,
        final_pc: u64,
        log_T: u8,
        pad_pc: Option<u64>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let expected = if self.t_c().is_some_and(|t| t < (1_u64 << log_T)) {
            pad_pc
        } else {
            self.pc_out()
        };
        if self.has_output() && expected != Some(final_pc) {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 });
        }
        if (self.r_in().into_iter().chain(self.r_out()))
            .any(|r| r.first() != Some(&0) || r.iter().skip(32).any(|&v| v != 0))
        {
            return Err(BinaryJoltVerifierError::ContinuationStatement { check: 5 });
        }
        Ok(())
    }
}

/// Verifier-created exports, authenticated only when their certificates pass.
pub struct Requests {
    pub input: Option<SnapshotRequest>,
    pub output: Option<SnapshotRequest>,
    pub evaluations: SnapshotEvaluations,
}

/// Absorbs complete column vectors before drawing either column challenge.
pub fn requests<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    values: &SnapshotValues,
    address: &[F128],
    bit: &[F128],
    transcript: &mut T,
) -> Result<Requests, BinaryJoltVerifierError> {
    if values.c_in.is_some() != checked.role().has_input()
        || values.c_out.is_some() != checked.role().has_output()
    {
        return Err(BinaryJoltVerifierError::ProofShape(
            ProofDecodeError::ProofShape,
        ));
    }
    requests_with(checked, address, bit, transcript, |input| {
        if input {
            values.c_in.clone()
        } else {
            values.c_out.clone()
        }
        .ok_or_else(|| ProofDecodeError::ProofShape.into())
    })
}

/// Exchange each role-selected vector at its absorb, before drawing its column point.
pub fn requests_with<S: BitsCommitmentScheme, T: FieldTranscript<F128>>(
    checked: &CheckedInputs<'_, S>,
    address: &[F128],
    bit: &[F128],
    transcript: &mut T,
    mut exchange: impl FnMut(bool) -> Result<Box<[F128; 256]>, BinaryJoltVerifierError>,
) -> Result<Requests, BinaryJoltVerifierError> {
    let mut result = Requests {
        input: None,
        output: None,
        evaluations: SnapshotEvaluations::default(),
    };
    let Some(block) = checked.continuation() else {
        return Ok(result);
    };
    for (snapshot, is_input) in [(block.snapshot_in(), true), (block.snapshot_out(), false)] {
        if let Some(snapshot) = snapshot {
            let n = usize::from(snapshot.n());
            let row = address
                .get(2..n)
                .ok_or(BinaryJoltVerifierError::ProofShape(
                    ProofDecodeError::ProofShape,
                ))?;
            let columns = exchange(is_input)?;
            absorb(transcript, &Fields128::new(columns.as_ref(), 256)?);
            let column_point = transcript
                .challenge_vector(8)?
                .try_into()
                .map_err(|_| BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape))?;
            let request = SnapshotRequest {
                chunk: block.index(),
                snapshot: *snapshot,
                row_point: row.to_vec(),
                column_point,
                columns,
            };
            let value = request
                .ram_value(address, bit)
                .map_err(|e| BinaryJoltVerifierError::Opening(Box::new(e)))?;
            if is_input {
                result.input = Some(request);
                result.evaluations.input = Some(value);
            } else {
                result.output = Some(request);
                result.evaluations.output = Some(value);
            }
        }
    }
    Ok(result)
}

pub(crate) const CHUNK_SEAL_FIELDS: usize = 2;

/// Two uniform F128 fields expose the 32-byte post-terminal seal window.
pub fn seal<T: FieldTranscript<F128>>(
    transcript: &mut T,
) -> Result<[u8; 32], BinaryJoltVerifierError> {
    let values = transcript.challenge_vector(CHUNK_SEAL_FIELDS)?;
    let bytes: Vec<_> = values
        .iter()
        .flat_map(|x| x.to_raw().to_le_bytes())
        .collect();
    bytes
        .try_into()
        .map_err(|_| BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape))
}

#[cfg(test)]
mod tests;

#[cfg(all(test, feature = "test-utils"))]
#[path = "continuation/staged_tests.rs"]
mod staged_tests;
