//! Profiling input, not a proof wire format. Both tools use the production verifier.

use binary_jolt_keccak::{Claims, Opening, OutputClaim, PermutationStatement, Proof, Shape};
use binary_jolt_verifier::{
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::FormatError,
};
use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_field::F128;
use jolt_transcript::PROTOCOL_ID;

pub const INPUT_LIMIT: usize = 4 * 1024 * 1024;
pub use crate::memory::{
    input_address, input_address_with_output, LENGTH_WORD_BYTES, OUTPUT_BYTES,
};
pub const INPUT_ADDRESS: usize = input_address(INPUT_LIMIT);
pub const OUTPUT_ADDRESS: usize = INPUT_ADDRESS + INPUT_LIMIT;
pub const PHASE_WORD: usize = 14;
pub const SESSION: [u8; 32] = [0x79; 32];
pub const MAGIC: &[u8; 8] = b"KRVN0001";
pub const SUCCESS: u64 = 0x4b52_564e_5041_5353;

#[derive(Debug, PartialEq, Eq)]
pub enum FrameError {
    Wire(u64),
    Format {
        status: u64,
        error: FormatError,
    },
    Proof {
        status: u64,
        error: ProofDecodeError,
    },
}

impl FrameError {
    // Also keeps `Self::Proof` live, which only this function constructs.
    #[cfg_attr(
        target_os = "zkvm",
        allow(
            dead_code,
            reason = "the single-proof zkVM entry point maps decode errors directly to \
                      status codes and never constructs FrameError::proof"
        )
    )]
    pub fn proof(status: u64, error: BinaryJoltVerifierError) -> Self {
        match error {
            BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Format(error)) => {
                Self::Format { status, error }
            }
            BinaryJoltVerifierError::ProofDecode(error) => Self::Proof { status, error },
            _ => Self::Wire(status),
        }
    }

    pub fn status(self) -> u64 {
        match self {
            Self::Wire(status) | Self::Format { status, .. } | Self::Proof { status, .. } => status,
        }
    }
}

impl From<u64> for FrameError {
    fn from(status: u64) -> Self {
        Self::Wire(status)
    }
}

pub struct DeviceRef<'a> {
    pub inputs: &'a [u8],
    pub outputs: &'a [u8],
    pub panic: bool,
    pub layout: MemoryLayout,
}

impl DeviceRef<'_> {
    pub fn to_device(&self) -> JoltDevice {
        JoltDevice {
            inputs: self.inputs.to_vec(),
            outputs: self.outputs.to_vec(),
            trusted_advice: Vec::new(),
            untrusted_advice: Vec::new(),
            panic: self.panic,
            memory_layout: self.layout.clone(),
        }
    }
}

pub struct Input {
    pub k: usize,
    pub seed: u64,
    pub statement: PermutationStatement,
    pub proof: Proof,
    pub claims: Claims,
}

pub struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    pub fn empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn remaining(&self) -> usize {
        self.bytes.len()
    }

    pub fn take(&mut self, len: usize) -> Result<&'a [u8], u64> {
        let (head, tail) = self.bytes.split_at_checked(len).ok_or(11u64)?;
        self.bytes = tail;
        Ok(head)
    }
    pub fn word(&mut self) -> Result<u64, u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?.try_into().map_err(|_| 12u64)?,
        ))
    }
    pub fn blob(&mut self) -> Result<&'a [u8], u64> {
        let len = usize::try_from(self.word()?).map_err(|_| 23u64)?;
        self.take(len)
    }
    fn field(&mut self) -> Result<F128, u64> {
        Ok(F128::from_raw(u128::from_le_bytes(
            self.take(16)?.try_into().map_err(|_| 13u64)?,
        )))
    }
    fn opening(&mut self, dimension: usize) -> Result<Opening, u64> {
        if self.word()? != dimension as u64 {
            return Err(14);
        }
        let point = (0..dimension)
            .map(|_| self.field())
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Opening {
            point,
            value: self.field()?,
        })
    }
}

impl Input {
    pub fn parse(bytes: &[u8]) -> Result<Self, u64> {
        if !(LENGTH_WORD_BYTES..=INPUT_LIMIT).contains(&bytes.len()) {
            return Err(10);
        }
        let mut reader = Reader::new(bytes);
        if reader.word()? as usize != bytes.len()
            || reader.take(8)? != MAGIC
            || reader.take(PROTOCOL_ID.len())? != PROTOCOL_ID
        {
            return Err(15);
        }
        let k = usize::try_from(reader.word()?).map_err(|_| 16u64)?;
        if ![9, 14, 18].contains(&k) {
            return Err(16);
        }
        let seed = reader.word()?;
        let messages = usize::try_from(reader.word()?).map_err(|_| 17u64)?;
        let nonces = usize::try_from(reader.word()?).map_err(|_| 18u64)?;
        let shape = Shape::new(k, 12).map_err(|_| 19u64)?;
        if messages != shape.proof_len() || nonces > INPUT_LIMIT {
            return Err(20);
        }
        let instance = (0..k)
            .map(|_| reader.field())
            .collect::<Result<Vec<_>, _>>()?;
        let mut lanes = [F128::from_raw(0); 25];
        for lane in &mut lanes {
            *lane = reader.field()?;
        }
        let messages = (0..messages)
            .map(|_| reader.field())
            .collect::<Result<Vec<_>, _>>()?;
        let nonces = reader.take(nonces)?.to_vec();
        let claims = Claims {
            middle: Some(reader.opening(k + 12)?),
            inputs: reader.opening(k + 12)?,
            output: reader.opening(k + 11)?,
        };
        if !reader.bytes.is_empty() {
            return Err(21);
        }
        let statement =
            PermutationStatement::new(shape, OutputClaim { instance, lanes }).map_err(|_| 22u64)?;
        Ok(Self {
            k,
            seed,
            statement,
            proof: Proof { messages, nonces },
            claims,
        })
    }
}

pub fn byte_checksum(bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(0u64, |sum, &byte| sum.rotate_left(7) ^ u64::from(byte))
}

pub fn checksum(claims: &Claims) -> u64 {
    let mut value = 0u64;
    for opening in claims.middle.iter().chain([&claims.inputs, &claims.output]) {
        for field in opening.point.iter().chain([&opening.value]) {
            let raw = field.to_raw();
            value = value.rotate_left(7) ^ raw as u64 ^ (raw >> 64) as u64;
        }
    }
    value
}
