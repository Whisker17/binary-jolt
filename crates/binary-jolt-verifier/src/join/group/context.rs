use super::{ContextKeys, GroupContext, JoinError};
use crate::format::{read_epoch, FORMAT_EPOCH};
use crate::join::census::{check_advice_policy, chunk_error, package_row};
use crate::{
    admission::descriptor::RegistrationDescriptor,
    advice::{execution::payload_registration, AdviceError, AdvicePolicy, CheckedAdvisedExecution},
    commitment::BitsCommitmentScheme,
    transcript::memory_layout_words,
};
use binary_jolt_arith::TraceExponent;
use jolt_transcript::PROTOCOL_ID;

const LEGACY_CONTEXT_TAG: &[u8] = b"binary-jolt/continuation-recursion-context";
const NODE_CONTEXT_TAG: &[u8] = b"binary-jolt/node-context";
const EXECUTION_HEADER_BYTES: usize = 5;

impl<S: BitsCommitmentScheme> GroupContext<'_, S> {
    fn canonical_base(&self) -> Result<Vec<u8>, JoinError> {
        let statement = &self.execution.statement;
        // A recursion root admits one whole execution, as the join census does.
        if statement.continuation.is_some() {
            return Err(JoinError::Shape);
        }
        let mut bytes = Vec::new();
        let tag = match self.keys {
            ContextKeys::Legacy(_) => LEGACY_CONTEXT_TAG,
            ContextKeys::Node(_) => NODE_CONTEXT_TAG,
        };
        frame(&mut bytes, tag)?;
        frame(&mut bytes, &PROTOCOL_ID)?;
        bytes.extend(FORMAT_EPOCH.to_le_bytes());
        let preprocessing = self.preprocessing;
        let program = preprocessing.program();
        bytes.extend([
            u8::try_from(program.metadata().profile.configuration().mask())
                .map_err(|_| JoinError::Shape)?,
            program.mode() as u8,
            preprocessing.hash_suite().context_byte(),
            self.genesis_log_T.get(),
            self.genesis_log_ram,
        ]);
        match self.keys {
            ContextKeys::Legacy(_) => bytes.extend(preprocessing.snapshot_key_digest()),
            ContextKeys::Node(node) => {
                let base = preprocessing.key().ok_or(JoinError::NodeKey)?.digest();
                frame(&mut bytes, [*base, *node].as_flattened())?;
            }
        }
        match preprocessing
            .registration()
            .map_err(JoinError::Registration)?
        {
            Some(row) => {
                bytes.push(1);
                bytes.extend(row.digest().0);
            }
            None => bytes.push(0),
        }
        bytes.extend(self.chunk_count.to_le_bytes());
        bytes.extend(self.execution.n_max.to_le_bytes());
        bytes.extend(program.metadata().entry_pc.to_le_bytes());
        let device = &self.execution.statement.device;
        for word in memory_layout_words(&device.memory_layout) {
            bytes.extend(word.to_le_bytes());
        }
        frame(&mut bytes, &device.inputs)?;
        frame(&mut bytes, &device.outputs)?;
        // Advice bytes are not public execution inputs. Reject them rather than
        // encoding a second interpretation of the native advice statement.
        if !device.trusted_advice.is_empty() || !device.untrusted_advice.is_empty() {
            return Err(JoinError::Shape);
        }
        bytes.push(u8::from(device.panic));
        bytes.push(match self.policy {
            AdvicePolicy::Forbid => 0,
            AdvicePolicy::Require => 1,
            AdvicePolicy::Permit => 2,
        });
        if let Some(halt) = self.expected_halt_pc {
            bytes.push(1);
            bytes.extend(halt.to_le_bytes());
        } else {
            bytes.push(0);
        }
        if let ContextKeys::Legacy(keys) = self.keys {
            bytes.extend(
                u32::try_from(keys.len())
                    .map_err(|_| JoinError::Shape)?
                    .to_le_bytes(),
            );
            for key in keys {
                bytes.extend(key);
            }
        }
        Ok(bytes)
    }

    /// Encodes the execution policy, including the recursive program keys.
    /// A root verifier derives these bytes from its trusted application inputs.
    pub fn canonical_context(
        &self,
        parameter_set: u8,
        common: Option<&CheckedAdvisedExecution>,
    ) -> Result<Vec<u8>, JoinError> {
        let mut bytes = Vec::new();
        frame(&mut bytes, &self.canonical_base()?)?;
        bytes.push(parameter_set);
        match common {
            None => bytes.push(0),
            Some(common) => {
                bytes.push(1);
                frame(&mut bytes, common.canonical_bytes())?;
            }
        }
        Ok(bytes)
    }

    /// Compares the base frame with this application's canonical base and returns
    /// the tail that follows it.
    pub(super) fn check_root_base<'b>(&self, bytes: &'b [u8]) -> Result<&'b [u8], JoinError> {
        let (base, tail) = split_frame(bytes).ok_or(JoinError::Shape)?;
        if base != self.canonical_base()? {
            return Err(JoinError::Shape);
        }
        Ok(tail)
    }

    /// The application's advice policy admits the advice presence, and a
    /// multi-chunk execution has an admitted continuation profile at its genesis
    /// dimensions and horizon. Returns the package row this application selects.
    pub(crate) fn admit_root_package(
        &self,
        advised: bool,
    ) -> Result<Option<RegistrationDescriptor>, JoinError> {
        check_advice_policy(self.preprocessing, self.policy, advised)?;
        let row = package_row(
            self.preprocessing,
            &self.execution.statement,
            advised,
            Some(self.genesis_log_T),
            self.execution.n_max,
            0,
        )?;
        crate::proof::check_trace_exponent(self.genesis_log_T, row.as_ref())
            .map_err(|_| JoinError::Shape)?;
        if let Some(row) = &row {
            row.validate_statement_caps(&self.execution.statement, None, None)
                .map_err(|_| JoinError::Shape)?;
        }
        if self.chunk_count > 1
            || row
                .as_ref()
                .is_some_and(RegistrationDescriptor::uses_joint_continuation_budget)
        {
            self.preprocessing
                .admit_continuation_with_registration(
                    self.genesis_log_T.get(),
                    self.genesis_log_ram,
                    self.execution.n_max,
                    row.as_ref(),
                )
                .map_err(|_| JoinError::UncertifiedProfile)?;
        }
        Ok(row)
    }

    /// Accepts a recursive root's context tail. Its only authenticated record of
    /// the package row is the advised payload, which must name the row this
    /// application selects.
    pub(in crate::join) fn check_node_context(&self, tail: &[u8]) -> Result<(), JoinError> {
        let advised = match tail {
            [_, 0] => None,
            [_, 1, advice @ ..] => match split_frame(advice) {
                Some((payload, [])) => Some(payload),
                _ => return Err(JoinError::Shape),
            },
            _ => return Err(JoinError::Shape),
        };
        let row = self.admit_root_package(advised.is_some())?;
        if advised.is_some_and(|payload| {
            payload_registration(payload) != row.as_ref().map(RegistrationDescriptor::digest)
        }) {
            return Err(chunk_error(0, AdviceError::Admission));
        }
        Ok(())
    }
}

/// Reads the two key slots at the end of the base frame. The root compares the
/// complete context with the canonical bytes of its trusted execution.
pub(in crate::join) fn recursive_keys(bytes: &[u8]) -> Result<[[u8; 32]; 2], JoinError> {
    let (_, fields) = checked_context_fields(bytes, Some(LEGACY_CONTEXT_TAG))?;
    legacy_keys(fields)
}

pub(in crate::join) fn node_keys(bytes: &[u8]) -> Result<[[u8; 32]; 2], JoinError> {
    let (_, fields) = checked_context_fields(bytes, Some(NODE_CONTEXT_TAG))?;
    read_node_keys(fields)
}

pub(in crate::join) fn check_context(bytes: &[u8]) -> Result<(), JoinError> {
    let (tag, fields) = checked_context_fields(bytes, None)?;
    if tag == NODE_CONTEXT_TAG {
        let _ = read_node_keys(fields)?;
    } else {
        let _ = legacy_keys(fields)?;
    }
    Ok(())
}

fn checked_context_fields<'a>(
    bytes: &'a [u8],
    expected_tag: Option<&[u8]>,
) -> Result<(&'a [u8], &'a [u8]), JoinError> {
    let (base, tail) = split_frame(bytes).ok_or(JoinError::NodeContext)?;
    let (tag, rest) = split_frame(base).ok_or(JoinError::NodeContext)?;
    let (protocol, fields) = split_frame(rest).ok_or(JoinError::NodeContext)?;
    if protocol != PROTOCOL_ID
        || (tag != LEGACY_CONTEXT_TAG && tag != NODE_CONTEXT_TAG)
        || expected_tag.is_some_and(|expected| tag != expected)
    {
        return Err(JoinError::NodeContext);
    }
    // The epoch follows the recognized protocol prefix, so a foreign receipt is
    // refused as such before its tail is parsed.
    let fields = read_epoch(fields)?;
    match tail {
        [_, 0] => {}
        [_, 1, advice @ ..]
            if split_frame(advice)
                .is_some_and(|(body, rest)| !body.is_empty() && rest.is_empty()) => {}
        _ => return Err(JoinError::NodeContext),
    }
    // The execution exponent follows the configuration, mode and digest bytes.
    let log_T = *fields.get(3).ok_or(JoinError::NodeContext)?;
    let _admitted = TraceExponent::try_from(u64::from(log_T))?;
    Ok((tag, fields))
}

fn read_node_keys(fields: &[u8]) -> Result<[[u8; 32]; 2], JoinError> {
    let (_, fields) = fields
        .split_at_checked(EXECUTION_HEADER_BYTES)
        .ok_or(JoinError::NodeContext)?;
    let (keys, _) = split_frame(fields).ok_or(JoinError::NodeContext)?;
    let (base, node) = keys
        .split_first_chunk::<32>()
        .ok_or(JoinError::NodeContext)?;
    let node = node.try_into().map_err(|_| JoinError::NodeContext)?;
    Ok([*base, node])
}

fn legacy_keys(fields: &[u8]) -> Result<[[u8; 32]; 2], JoinError> {
    let (fields, upper) = fields
        .split_last_chunk::<32>()
        .ok_or(JoinError::NodeContext)?;
    let (fields, group) = fields
        .split_last_chunk::<32>()
        .ok_or(JoinError::NodeContext)?;
    let (_, count) = fields
        .split_last_chunk::<4>()
        .ok_or(JoinError::NodeContext)?;
    if u32::from_le_bytes(*count) != 2 {
        return Err(JoinError::NodeContext);
    }
    Ok([*group, *upper])
}

fn split_frame(bytes: &[u8]) -> Option<(&[u8], &[u8])> {
    let (length, body) = bytes.split_first_chunk::<4>()?;
    let length = usize::try_from(u32::from_le_bytes(*length)).ok()?;
    body.split_at_checked(length)
}

fn frame(bytes: &mut Vec<u8>, value: &[u8]) -> Result<(), JoinError> {
    bytes.extend(
        u32::try_from(value.len())
            .map_err(|_| JoinError::Shape)?
            .to_le_bytes(),
    );
    bytes.extend(value);
    Ok(())
}
