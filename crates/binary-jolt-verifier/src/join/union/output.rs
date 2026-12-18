//! The public output frame shared by group and union programs.

use crate::join::{group::IntervalReceipt, JoinError};

pub const NODE_OUTPUT_BYTES: usize = 1 << 15;
pub const NODE_SUCCESS: u64 = 0x4b52_564f_5041_5353;
pub const NODE_FINISHED: u64 = 6;
pub const NODE_PHASE_WORD: usize = 1;
pub const NODE_RECEIPT_LENGTH_WORD: usize = 2;
pub const NODE_RECEIPT_WORD: usize = NODE_RECEIPT_LENGTH_WORD + 1;
const WORD_BYTES: usize = size_of::<u64>();
const HEADER_BYTES: usize = NODE_RECEIPT_WORD * WORD_BYTES;

/// Frames the receipt in output words, padding only the last word.
pub fn encode_output(receipt: &IntervalReceipt) -> Result<Vec<u8>, JoinError> {
    let receipt_len = receipt.checked_encoded_len()?;
    let length = output_size(receipt_len).ok_or(JoinError::NodeOutput)?;
    let mut output = Vec::with_capacity(length);
    output.extend_from_slice(&NODE_SUCCESS.to_le_bytes());
    output.extend_from_slice(&NODE_FINISHED.to_le_bytes());
    output.extend_from_slice(&(receipt_len as u64).to_le_bytes());
    receipt.write_body_into(&mut output)?;
    output.resize(length, 0);
    Ok(output)
}

/// Decodes the exact public output frame. The caller must verify the proof
/// before treating the decoded fields as an authenticated receipt.
pub fn decode_output(output: &[u8]) -> Result<IntervalReceipt, JoinError> {
    let bytes = receipt_frame(output)?;
    IntervalReceipt::from_bytes(bytes).map_err(|_| JoinError::NodeOutput)
}

/// Decodes the frame for verification, checking the borrowed context before
/// allocating receipt ports or copying the context.
pub fn decode_output_for_verification(output: &[u8]) -> Result<IntervalReceipt, JoinError> {
    let bytes = receipt_frame(output)?;
    IntervalReceipt::from_bytes_for_verification(bytes).map_err(|error| {
        if matches!(error, JoinError::Format(_)) {
            error
        } else {
            JoinError::NodeOutput
        }
    })
}

fn receipt_frame(output: &[u8]) -> Result<&[u8], JoinError> {
    let (status, rest) = output
        .split_first_chunk::<8>()
        .ok_or(JoinError::NodeOutput)?;
    let (phase, rest) = rest.split_first_chunk::<8>().ok_or(JoinError::NodeOutput)?;
    let (length, body) = rest.split_first_chunk::<8>().ok_or(JoinError::NodeOutput)?;
    let length = usize::try_from(u64::from_le_bytes(*length)).map_err(|_| JoinError::NodeOutput)?;
    if u64::from_le_bytes(*status) != NODE_SUCCESS
        || u64::from_le_bytes(*phase) != NODE_FINISHED
        || output_size(length) != Some(output.len())
    {
        return Err(JoinError::NodeOutput);
    }
    let (receipt, padding) = body.split_at_checked(length).ok_or(JoinError::NodeOutput)?;
    if padding.iter().any(|byte| *byte != 0) {
        return Err(JoinError::NodeOutput);
    }
    Ok(receipt)
}

fn output_size(receipt_length: usize) -> Option<usize> {
    HEADER_BYTES
        .checked_add(receipt_length.checked_next_multiple_of(WORD_BYTES)?)
        .filter(|&length| length <= NODE_OUTPUT_BYTES)
}
