//! The union's public context and the exact length of its private stream.

use super::{RecursiveKeys, NODE_OUTPUT_BYTES};
use crate::join::JoinError;

const WORD_BYTES: usize = size_of::<u64>();
const HEADER_BYTES: usize = 3 * WORD_BYTES;
pub const MAX_NODE_PUBLIC_INPUT_BYTES: usize = HEADER_BYTES + NODE_OUTPUT_BYTES;

/// Public statement of a group guest with a private stream of chunk requests.
#[derive(Clone, Copy)]
pub struct GroupInput {
    pub keys: RecursiveKeys,
    pub advice_bytes: u64,
}

impl GroupInput {
    pub const BYTES: usize = 2 * WORD_BYTES + 64;

    pub fn parse(bytes: &[u8]) -> Result<Self, JoinError> {
        let (length, bytes) = bytes
            .split_first_chunk::<8>()
            .ok_or(JoinError::NodeStatement)?;
        let (advice, bytes) = bytes
            .split_first_chunk::<8>()
            .ok_or(JoinError::NodeStatement)?;
        let (group, upper) = bytes
            .split_first_chunk::<32>()
            .ok_or(JoinError::NodeStatement)?;
        let advice_bytes = u64::from_le_bytes(*advice);
        if u64::from_le_bytes(*length) != Self::BYTES as u64 || advice_bytes == 0 {
            return Err(JoinError::NodeStatement);
        }
        Ok(Self {
            keys: RecursiveKeys {
                group: *group,
                upper: upper.try_into().map_err(|_| JoinError::NodeStatement)?,
            },
            advice_bytes,
        })
    }

    pub fn to_bytes(self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(Self::BYTES);
        bytes.extend_from_slice(&(Self::BYTES as u64).to_le_bytes());
        bytes.extend_from_slice(&self.advice_bytes.to_le_bytes());
        bytes.extend_from_slice(&self.keys.group);
        bytes.extend_from_slice(&self.keys.upper);
        bytes
    }
}

#[derive(Clone, Copy)]
pub struct NodePublicInput<'a> {
    pub context: &'a [u8],
    pub advice_bytes: u64,
}

impl<'a> NodePublicInput<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self, JoinError> {
        if bytes.len() > MAX_NODE_PUBLIC_INPUT_BYTES {
            return Err(JoinError::NodeStatement);
        }
        let (length, rest) = bytes
            .split_first_chunk::<8>()
            .ok_or(JoinError::NodeStatement)?;
        let (advice_bytes, rest) = rest
            .split_first_chunk::<8>()
            .ok_or(JoinError::NodeStatement)?;
        let (context_len, context) = rest
            .split_first_chunk::<8>()
            .ok_or(JoinError::NodeStatement)?;
        let input = Self {
            context,
            advice_bytes: u64::from_le_bytes(*advice_bytes),
        };
        if u64::from_le_bytes(*length) != bytes.len() as u64
            || u64::from_le_bytes(*context_len) != context.len() as u64
        {
            return Err(JoinError::NodeStatement);
        }
        input.check()?;
        Ok(input)
    }

    pub fn to_bytes(self) -> Result<Vec<u8>, JoinError> {
        self.check()?;
        let len = HEADER_BYTES + self.context.len();
        let mut bytes = Vec::with_capacity(len);
        bytes.extend_from_slice(&(len as u64).to_le_bytes());
        bytes.extend_from_slice(&self.advice_bytes.to_le_bytes());
        bytes.extend_from_slice(&(self.context.len() as u64).to_le_bytes());
        bytes.extend_from_slice(self.context);
        Ok(bytes)
    }

    fn check(self) -> Result<(), JoinError> {
        if self.context.is_empty()
            || self.context.len() > NODE_OUTPUT_BYTES
            || self.advice_bytes == 0
        {
            return Err(JoinError::NodeStatement);
        }
        Ok(())
    }
}
