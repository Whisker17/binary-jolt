//! Routed native payloads and the Keccak GKR reduction share one proof cursor.

use super::{failure, BoundaryTargets, RoutedClaims, Routing, SplitTargets};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use crate::proof::stream::{ProofReads, ReadSection};
use crate::{
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::{GrindBits, StreamPhases},
    proof::stream::{Source, Stream},
};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_keccak::{Claims, Error, PermutationStatement, StreamReader};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;
use std::cell::RefCell;

// The challenger stays alive across the BitZ portions of a shared tick. Only the
// active relation borrows the cursor, and a whole round takes a single borrow.
pub(crate) struct NativeReader<'a, 'b, 'wire, S> {
    stream: &'a RefCell<&'b mut Stream<'wire, S>>,
    round_nonce: Option<u32>,
    failure: Option<BinaryJoltVerifierError>,
}

impl<'a, 'b, 'wire, S: Source<'wire>> NativeReader<'a, 'b, 'wire, S> {
    pub(crate) fn new(stream: &'a RefCell<&'b mut Stream<'wire, S>>) -> Self {
        Self {
            stream,
            round_nonce: None,
            failure: None,
        }
    }

    pub(crate) fn finish(self) -> Result<(), BinaryJoltVerifierError> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        if self.round_nonce.is_some() {
            let stream = self
                .stream
                .try_borrow()
                .map_err(|_| ProofDecodeError::ProofShape)?;
            return Err(stream.error(ProofDecodeError::ProofShape));
        }
        Ok(())
    }
}

impl<'wire, S: Source<'wire>> StreamReader for NativeReader<'_, '_, 'wire, S> {
    fn fields(&mut self, values: &mut [F128], round: Option<GrindBits>) -> Result<(), Error> {
        if self.round_nonce.is_some() {
            return Err(Error::ExtraNonces);
        }
        let mut stream = self.stream.try_borrow_mut().map_err(|_| Error::Shape)?;
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        let _section = ProofReads::enter(ReadSection::Keccak);
        let (fields, nonce) = stream.round(values.len(), round).map_err(|error| {
            self.failure = Some(error);
            Error::Transcript
        })?;
        self.round_nonce = nonce;
        for (slot, value) in values.iter_mut().zip(fields.lanes()) {
            *slot = F128::from_raw(value);
        }
        Ok(())
    }

    fn nonce(&mut self, bits: GrindBits) -> Result<u64, Error> {
        if let Some(word) = self.round_nonce.take() {
            return Ok(u64::from(word));
        }
        #[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
        let _section = ProofReads::enter(ReadSection::Keccak);
        self.stream
            .try_borrow_mut()
            .map_err(|_| Error::Shape)?
            .nonce(Some(bits))
            .map_err(|error| {
                self.failure = Some(error);
                Error::MissingNonce
            })?
            .map(u64::from)
            .ok_or(Error::MissingNonce)
    }

    #[cfg(feature = "test-utils")]
    fn with_trial(
        &self,
        run: &mut dyn FnMut(&mut dyn StreamReader) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let mut copy = Stream::clone(*self.stream.try_borrow().map_err(|_| Error::Shape)?);
        let cursor = RefCell::new(&mut copy);
        let mut trial = NativeReader::new(&cursor);
        trial.round_nonce = self.round_nonce;
        run(&mut trial)
    }
}

/// Check the native layers and tail without consuming the following routing split.
pub fn verify_reduction_stream<'wire, S: Source<'wire>, T: FieldTranscript<F128>>(
    transcript: &mut T,
    statement: &PermutationStatement,
    stream: &mut Stream<'wire, S>,
) -> Result<Claims, BinaryJoltVerifierError> {
    let cursor = RefCell::new(stream);
    let mut reader = NativeReader::new(&cursor);
    let result = binary_jolt_keccak::verify_stream(transcript, statement, &mut reader);
    reader.finish()?;
    result.map_err(failure)
}

pub(crate) struct NativeStatement {
    routing: Routing,
    lanes: Vec<[F128; 25]>,
    flags: Vec<[F128; 2]>,
    pub(crate) statement: PermutationStatement,
}

impl Routing {
    /// Verify the unsplit GKR after the low instance coordinates have been drawn.
    pub fn verify_stream<'wire, S: Source<'wire>, T: FieldTranscript<F128>>(
        self,
        transcript: &mut T,
        phases: &mut StreamPhases,
        stream: &mut Stream<'wire, S>,
    ) -> Result<RoutedClaims, BinaryJoltVerifierError> {
        let native = self.read_statement(transcript, phases, stream)?;
        let claims = verify_reduction_stream(transcript, &native.statement, stream)?;
        native.finish(&claims, transcript, stream)
    }

    pub(crate) fn read_statement<'wire, S: Source<'wire>, T: FieldTranscript<F128>>(
        mut self,
        transcript: &mut T,
        phases: &mut StreamPhases,
        stream: &mut Stream<'wire, S>,
    ) -> Result<NativeStatement, BinaryJoltVerifierError> {
        let partitions = self.partitions.len();
        let mut lanes = vec![[F128::default(); 25]; partitions];
        let mut flags = Vec::with_capacity(partitions);
        for lane in &mut lanes {
            stream.values_into(lane)?;
            flags.push(stream.values::<2>()?);
        }
        let statement = phases.with(stream, transcript, |t, vectors| {
            self.native_statement(&lanes, &flags, (t, vectors))
        })?;
        Ok(NativeStatement {
            routing: self,
            lanes,
            flags,
            statement,
        })
    }
}

impl NativeStatement {
    pub(crate) fn finish<'wire, S: Source<'wire>, T: FieldTranscript<F128>>(
        self,
        claims: &Claims,
        transcript: &mut T,
        stream: &mut Stream<'wire, S>,
    ) -> Result<RoutedClaims, BinaryJoltVerifierError> {
        let partitions = self.routing.partitions.len();
        let mut boundary = || {
            let [input] = stream.values()?;
            Ok::<_, BinaryJoltVerifierError>(BoundaryTargets {
                input,
                checkpoints: stream.vector(partitions)?,
            })
        };
        let split = SplitTargets {
            middle: boundary()?,
            inputs: boundary()?,
            input_short_flags: self
                .routing
                .partitions
                .iter()
                .any(|partition| partition.geometry.kind == KeccakPartition::Short)
                .then(|| stream.values())
                .transpose()?,
        };
        self.routing
            .finish(claims, &self.lanes, &self.flags, &split, transcript)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // keep: (d) Shared ticks must resume at the Keccak terminal after the BitZ children.
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "fixed widths and valid grinding difficulty"
    )]
    fn shared_cursor_resumes_after_bitz_children() {
        let bits = GrindBits::new(2).unwrap();
        let mut bytes = 11_u128.to_le_bytes().to_vec();
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&12_u128.to_le_bytes());
        bytes.extend_from_slice(&13_u128.to_le_bytes());
        bytes.extend_from_slice(&bits.nonce_bound().to_le_bytes());
        let mut stream = Stream::new(&bytes, 72);
        let cursor = RefCell::new(&mut stream);
        let mut reader = NativeReader::new(&cursor);
        let mut fields = [F128::from_raw(0)];
        reader.fields(&mut fields, Some(bits)).unwrap();
        assert_eq!(fields, [F128::from_raw(11)]);
        assert_eq!(reader.nonce(bits).unwrap(), 1);
        assert_eq!(
            cursor.borrow_mut().values::<1>().unwrap(),
            [F128::from_raw(12)]
        );
        #[cfg(feature = "test-utils")]
        reader
            .with_trial(&mut |trial| {
                trial.fields(&mut fields, None)?;
                assert_eq!(fields, [F128::from_raw(13)]);
                Ok(())
            })
            .unwrap();
        reader.fields(&mut fields, None).unwrap();
        assert_eq!(fields, [F128::from_raw(13)]);
        assert!(reader.nonce(bits).is_err());
        assert!(matches!(
            reader.finish(),
            Err(BinaryJoltVerifierError::Wire {
                at: 128,
                error: ProofDecodeError::ProofShape
            })
        ));
    }
}
