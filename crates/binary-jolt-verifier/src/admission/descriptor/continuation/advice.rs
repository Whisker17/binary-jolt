//! Exact scoped domain and companion predicate for protected advised executions.

#[cfg(feature = "test-utils")]
use super::super::SHA3_HASH_SUITE;
use super::super::{
    exponent_mask,
    rows::{self, BENCHMARK_TRACE_MAX},
    versions::RecordPolicy,
    ContinuationScope, DescriptorFields, DomainError, SizeMasks,
};
#[cfg(feature = "test-utils")]
use super::super::{
    production::{COMMITTED_ROWS_MAX, TRACE_MAX},
    rows::Named,
    RegistrationDescriptor,
};
#[cfg(all(test, feature = "test-utils"))]
use super::super::{INTEGER_SLOT, KECCAK_SLOT};
#[cfg(feature = "test-utils")]
use crate::continuation::CHUNK_LOG_RAM_MAX;
use crate::{commitment::StaticGeometry, continuation::Continuation, hash_suite::HashSuite};
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_arith::Addon;
use binary_jolt_arith::Configuration;
#[cfg(all(test, feature = "test-utils"))]
use rows::RV64IM_ZICCLSM_XKECCAK;

#[cfg(all(test, feature = "test-utils"))]
const MIXED_CONFIGURATION: Configuration = RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);

/// The scoped advised row governed by the joint continuation budget. The named table is
/// the only configuration policy.
#[cfg(feature = "test-utils")]
pub fn continuation_advice_benchmark(
    configuration: Configuration,
) -> Result<RegistrationDescriptor, DomainError> {
    Named::ContinuationAdvice.row(configuration, 2, SHA3_HASH_SUITE)
}

#[cfg(feature = "test-utils")]
pub(in crate::admission::descriptor) fn benchmark_fields(
    configuration: Configuration,
) -> Result<DescriptorFields, DomainError> {
    let static_max = StaticGeometry::MAX_SCHEDULED_LOG_ROWS;
    let bytecode_max = configuration.max_log_bytecode().min(static_max - 1);
    let sizes = SizeMasks {
        trace_bits: trace_mask(configuration),
        ram_bits: exponent_mask(configuration.min_log_ram() as u8, CHUNK_LOG_RAM_MAX),
        bytecode_bits: exponent_mask(1, bytecode_max as u8),
        image_bits: exponent_mask(2, StaticGeometry::MAX_LOG_IMAGE_WORDS as u8),
        static_row_bits: exponent_mask(2, static_max as u8),
        committed_row_bits: exponent_mask(1, COMMITTED_ROWS_MAX),
    };
    let mut fields = rows::fields(
        configuration,
        sizes,
        SHA3_HASH_SUITE,
        RecordPolicy::Advised {
            trace_max: TRACE_MAX,
        },
    )?;
    fields.program_modes = 2;
    fields.continuation_scope = ContinuationScope::Advised;
    Ok(fields)
}

#[cfg(feature = "test-utils")]
fn trace_mask(configuration: Configuration) -> u64 {
    exponent_mask(Continuation::min_log_trace(configuration), TRACE_MAX)
}

pub(in crate::admission::descriptor) enum ScopedEthRole {
    Block,
    Node,
}

pub(in crate::admission::descriptor) fn scoped_eth_fields(
    configuration: Configuration,
    role: ScopedEthRole,
    suite: HashSuite,
) -> Result<DescriptorFields, DomainError> {
    let trace_max = BENCHMARK_TRACE_MAX;
    // 2^28 RAM words cover the preliminary block layout, including its 1536 MiB heap.
    let (scope, trace_min, ram_max, image_max) = match role {
        ScopedEthRole::Block => (
            ContinuationScope::Advised,
            Continuation::min_log_trace(configuration),
            28,
            26,
        ),
        ScopedEthRole::Node => (ContinuationScope::SingleAdvised, 1, 24, 22),
    };
    let static_max = StaticGeometry::MAX_SCHEDULED_LOG_ROWS as u8;
    let sizes = SizeMasks {
        trace_bits: exponent_mask(trace_min, trace_max),
        ram_bits: exponent_mask(configuration.min_log_ram() as u8, ram_max),
        bytecode_bits: exponent_mask(1, static_max - 1),
        image_bits: exponent_mask(2, image_max),
        static_row_bits: exponent_mask(2, static_max),
        committed_row_bits: exponent_mask(1, trace_max + 1),
    };
    let mut fields = rows::fields(
        configuration,
        sizes,
        suite.id(),
        RecordPolicy::Advised { trace_max },
    )?;
    fields.program_modes = 2;
    fields.continuation_scope = scope;
    Ok(fields)
}

#[cfg(all(test, feature = "test-utils"))]
mod tests;
