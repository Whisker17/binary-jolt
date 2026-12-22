//! The canonical registration rows. Every configuration's rows follow one size law and one
//! record law, and differ only in program mode and continuation scope. The recursion node's
//! row is the exception: it bounds the node program's own sizes.

pub use super::production::{RV64IM_ALL_XBIGINT, RV64IM_ZICCLSM_XKECCAK};
use super::versions::ADDONS;
#[cfg(any(test, feature = "test-utils"))]
use super::SHA3_HASH_SUITE;
use super::{
    exponent_mask, record_key_slice, ContinuationScope, DescriptorFields, DomainError,
    NativePolicy, RecordDomain, RecordKey, RegistrationDescriptor, ResourceCaps, SizeMasks,
    StatementCaps, REGISTERED_SET,
};
use crate::admission::bounds::{
    MAX_COMPILATION_COEFFICIENT_ENTRIES, MAX_COMPILATION_TILES, MAX_POINTER_READ_ENTRIES,
};
use crate::commitment::StaticGeometry;
use crate::continuation::{Continuation, CHUNK_LOG_RAM_MAX};
use crate::format::FORMAT_EPOCH;
use crate::hash_suite::HashSuite;
use crate::join::union::NODE_TRACE_MAX_LOG;
#[cfg(feature = "test-utils")]
use crate::program::ProgramMode;
use binary_jolt_arith::{family::segments::MAX_LOG_ROWS, Configuration};
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use std::error::Error;
use std::sync::LazyLock;

#[cfg(feature = "test-utils")]
pub use super::continuation::advice::continuation_advice_benchmark;

const MODES: [u8; 2] = [1, 2];

/// The largest trace exponent, log T, of every row except the node's.
pub(crate) const TRACE_MAX: u8 = 28;

/// The size law of every row except the node's. The trace exponent reaches [`TRACE_MAX`],
/// the RAM exponent reaches the continuation chunk bound so that Single proofs and chunks
/// share it, committed rows reach the placement ceiling because record segments can double
/// the committed sheets more than once, and every other exponent reaches the structural
/// bound that descriptor validation enforces.
pub(super) fn general_sizes(configuration: Configuration) -> SizeMasks {
    let static_max = StaticGeometry::MAX_SCHEDULED_LOG_ROWS as u8;
    // The face coordinate takes one static row variable.
    let bytecode_max = (static_max - 1).min(configuration.max_log_bytecode() as u8);
    SizeMasks {
        trace_bits: exponent_mask(1, TRACE_MAX),
        ram_bits: exponent_mask(configuration.min_log_ram() as u8, CHUNK_LOG_RAM_MAX),
        bytecode_bits: exponent_mask(1, bytecode_max),
        image_bits: exponent_mask(2, StaticGeometry::MAX_LOG_IMAGE_WORDS as u8),
        static_row_bits: exponent_mask(2, static_max),
        committed_row_bits: exponent_mask(1, MAX_LOG_ROWS as u8),
    }
}

/// The production block of each suite, in [`HashSuite::ALL`] order.
static PRODUCTION_BLOCKS: LazyLock<[Result<RegistrationDescriptor, DomainError>; 2]> =
    LazyLock::new(|| {
        HashSuite::ALL.map(|suite| {
            advised_fields(RV64IM_ALL_XBIGINT, suite.id()).and_then(RegistrationDescriptor::new)
        })
    });

/// The production block whose digests use `suite`.
pub(super) fn production_block(
    suite: HashSuite,
) -> &'static Result<RegistrationDescriptor, DomainError> {
    let [sha3, keccak] = &*PRODUCTION_BLOCKS;
    match suite {
        HashSuite::Sha3_256 => sha3,
        HashSuite::Keccak256 => keccak,
    }
}

/// The advised continuation row of a committed Zicclsm program, whose chunks share the
/// joint continuation budget. Its traces start at the continuation chunk minimum.
pub(super) fn advised_fields(
    configuration: Configuration,
    hash_suite: u16,
) -> Result<DescriptorFields, DomainError> {
    let sizes = SizeMasks {
        trace_bits: exponent_mask(Continuation::min_log_trace(configuration), TRACE_MAX),
        ..general_sizes(configuration)
    };
    let mut fields = fields(configuration, sizes, hash_suite)?;
    fields.program_modes = 2;
    fields.continuation_scope = ContinuationScope::Advised;
    Ok(fields)
}

#[cfg(test)]
pub(super) fn test_fixtures() -> Result<Vec<RegistrationDescriptor>, DomainError> {
    test_fixtures_for_suite(SHA3_HASH_SUITE)
}

/// Every configuration, in mask order.
#[cfg(any(test, feature = "test-utils"))]
fn configurations() -> impl Iterator<Item = Configuration> {
    (0..=u16::MAX).map_while(Configuration::from_mask)
}

#[cfg(any(test, feature = "test-utils"))]
pub(super) fn test_fixtures_for_suite(
    hash_suite: u16,
) -> Result<Vec<RegistrationDescriptor>, DomainError> {
    configurations()
        .flat_map(|configuration| MODES.map(|mode| (configuration, mode)))
        .map(|(configuration, mode)| {
            fixture_fields(configuration, mode, hash_suite).and_then(RegistrationDescriptor::new)
        })
        .collect()
}

/// Builds the canonical SHA3-256 fixture for a configuration and program mode.
pub fn fixture(
    configuration: Configuration,
    mode: u8,
) -> Result<RegistrationDescriptor, DomainError> {
    fixture_for(configuration, mode, HashSuite::Sha3_256)
}

/// Builds the canonical fixture of `suite` for a configuration and program mode.
pub fn fixture_for(
    configuration: Configuration,
    mode: u8,
    suite: HashSuite,
) -> Result<RegistrationDescriptor, DomainError> {
    fixture_fields(configuration, mode, suite.id()).and_then(RegistrationDescriptor::new)
}

/// The Single row of a configuration: program mode 1 (public) or 2 (committed).
pub(super) fn fixture_fields(
    configuration: Configuration,
    mode: u8,
    hash_suite: u16,
) -> Result<DescriptorFields, DomainError> {
    if !MODES.contains(&mode) {
        return Err(DomainError::Context("fixture program mode"));
    }
    let mut fields = fields(configuration, general_sizes(configuration), hash_suite)?;
    fields.program_modes = mode;
    Ok(fields)
}

/// The fixture of `configuration` and `mode` under continuation scope `scope`, for
/// measurements and tests outside the catalogue.
#[cfg(feature = "test-utils")]
pub fn fixture_for_scope(
    configuration: Configuration,
    mode: ProgramMode,
    scope: ContinuationScope,
) -> Result<RegistrationDescriptor, DomainError> {
    let mut fields = fixture_fields(configuration, 1 << mode as u8, SHA3_HASH_SUITE)?;
    fields.continuation_scope = scope;
    RegistrationDescriptor::new(fields)
}

/// Caller-scoped committed-program row with untrusted advice.
#[cfg(feature = "test-utils")]
pub fn advice_fixture(configuration: Configuration) -> Result<RegistrationDescriptor, DomainError> {
    Named::Advice.row(configuration, 2, SHA3_HASH_SUITE)
}

fn node_fields() -> Result<DescriptorFields, DomainError> {
    // The recursion program pins its static geometry independently of the catalogue.
    let static_max = 25;
    let sizes = SizeMasks {
        trace_bits: exponent_mask(1, NODE_TRACE_MAX_LOG),
        ram_bits: exponent_mask(RV64IM_ALL_XBIGINT.min_log_ram() as u8, 24),
        bytecode_bits: exponent_mask(1, static_max - 1),
        image_bits: exponent_mask(2, 22),
        static_row_bits: exponent_mask(2, static_max),
        committed_row_bits: exponent_mask(1, NODE_TRACE_MAX_LOG + 1),
    };
    let mut fields = fields(RV64IM_ALL_XBIGINT, sizes, HashSuite::Sha3_256.id())?;
    fields.program_modes = 2;
    fields.continuation_scope = ContinuationScope::SingleAdvised;
    fields.statement_caps = StatementCaps::NODE;
    Ok(fields)
}

/// Registration for the block-independent recursion program.
pub fn node() -> Result<RegistrationDescriptor, DomainError> {
    RegistrationDescriptor::new(node_fields()?)
}

#[cfg(feature = "test-utils")]
pub fn is_node(row: &RegistrationDescriptor) -> bool {
    node().is_ok_and(|node| node.digest() == row.digest())
}

pub fn scoped_eth_block(
    configuration: Configuration,
) -> Result<RegistrationDescriptor, DomainError> {
    scoped_eth_block_for(configuration, HashSuite::Sha3_256)
}

/// The production scope of `suite` for committed Ethereum block proofs.
pub fn scoped_eth_block_for(
    configuration: Configuration,
    suite: HashSuite,
) -> Result<RegistrationDescriptor, DomainError> {
    if configuration != RV64IM_ALL_XBIGINT {
        return Err(DomainError::NotAdmitted);
    }
    production_block(suite)
        .as_ref()
        .cloned()
        .map_err(Clone::clone)
}

#[cfg(feature = "test-utils")]
mod test_utils;
#[cfg(feature = "test-utils")]
pub(super) use test_utils::Named;
#[cfg(all(test, feature = "test-utils"))]
pub(super) use test_utils::NAMED;
#[cfg(feature = "test-utils")]
pub use test_utils::{
    catalogue, catalogue_for_suite, named, named_constructors, registration_vectors,
};

fn record_domains(
    configuration: Configuration,
    trace_bits: u64,
) -> Result<Vec<RecordDomain>, DomainError> {
    let trace_max = trace_bits
        .checked_ilog2()
        .ok_or(DomainError::RecordDomains)? as u8;
    record_key_slice(configuration)?
        .iter()
        .map(|&key| record_domain(key, trace_max))
        .collect()
}

pub(super) fn record_domain(key: RecordKey, trace_max: u8) -> Result<RecordDomain, DomainError> {
    ADDONS
        .iter()
        .find(|component| {
            component.record_slot == key.component_slot
                && (component.first_class..component.first_class + component.class_count)
                    .contains(&key.class_id)
        })
        .ok_or(DomainError::RecordDomains)?
        .record_domain(key, trace_max)
}

pub(super) fn fields(
    configuration: Configuration,
    sizes: SizeMasks,
    hash_suite: u16,
) -> Result<DescriptorFields, DomainError> {
    Ok(DescriptorFields {
        format_epoch: FORMAT_EPOCH,
        hash_suite,
        commitment_backend: 1,
        parameter_set: REGISTERED_SET,
        configuration,
        program_modes: 3,
        sizes,
        record_domains: record_domains(configuration, sizes.trace_bits)?,
        native_policy: NativePolicy::implementation_limit(configuration, sizes)?,
        caps: ResourceCaps {
            tiles: MAX_COMPILATION_TILES,
            expanded_coefficients: MAX_COMPILATION_COEFFICIENT_ENTRIES,
            pointer_read_entries: MAX_POINTER_READ_ENTRIES,
        },
        statement_caps: StatementCaps::MAX,
        continuation_scope: ContinuationScope::SingleOnly,
    })
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(clippy::unwrap_used, reason = "fixture construction must succeed")]
mod tests {
    use super::*;

    use super::super::route::{RecordForm, Route};
    use super::super::{tests::metadata, DomainContext, KECCAK_SLOT};
    use crate::admission::{AdmissionError, DescriptorPolicy, Dimensions};
    use crate::continuation::Role;
    use crate::program::ProgramMode;
    use crate::stages::link::binary::descriptor::KeccakRecordShape;
    use crate::whir::WhirBits;
    use binary_jolt_arith::Addon;
    use ContinuationScope::{Advised, SingleAdvised, SingleOnly};
    use Route::{AdvisedChunks, AdvisedSingle, Single, SingleAdvice};

    // keep: (a) descriptor admission preserves the catalogue routes and the specified role changes
    #[test]
    fn field_routes_match_catalogue_routes() {
        let rows = HashSuite::ALL
            .into_iter()
            .flat_map(|suite| catalogue_for_suite(suite.id()).unwrap());
        for (name, row) in rows {
            let fields = row.fields();
            let configuration = fields.configuration;
            let mode = match fields.program_modes {
                1 => ProgramMode::Public,
                _ => ProgramMode::Committed,
            };
            let (route, chunks) = match name {
                "scoped-eth-block" | "continuation-advice-benchmark" => (AdvisedChunks, true),
                "node" => (AdvisedSingle, false),
                "advice-fixture" if configuration.xbigint() => (AdvisedSingle, false),
                "advice-fixture" => (SingleAdvice, false),
                "fixture" => (Single, configuration.m() || configuration.xbigint()),
                _ => unreachable!("unexpected catalogue row {name}"),
            };
            let fixture_advice =
                name == "fixture" && fields.program_modes == 2 && configuration.xbigint();
            assert_eq!(row.route, Some(route), "{name}, {configuration}");
            assert_eq!(row.uses_joint_continuation_budget(), route == AdvisedChunks);
            assert_eq!(row.is_advised_single(), route == AdvisedSingle);
            let expected_advice = route != Single || fixture_advice;
            assert_eq!(row.supports_single_advice(), expected_advice);
            let mut metadata = metadata(configuration, 6, 2, 2);
            metadata.pad_index = Some(1);
            let pad = row.validate_metadata::<WhirBits>(&metadata, mode);
            metadata.pad_index = (chunks && configuration.ap()).then_some(1);
            let dimensions = Dimensions {
                trace_bits: 10,
                ram_bits: 6,
                bytecode_bits: 6,
            };
            let first = row.validate_context::<WhirBits>(&DomainContext {
                dimensions,
                mode,
                role: Role::First,
                parameter_set: REGISTERED_SET,
                metadata: &metadata,
            });
            let refusal = Err(DomainError::Context("continuation scope"));
            let expected = if chunks { Ok(()) } else { refusal };
            assert_eq!(pad, expected, "{name}, {configuration}, pad_index");
            assert_eq!(first, expected, "{name}, {configuration}, First");
        }
    }

    // keep: (c) each scope classifies the specified forms of decoded record domains
    #[test]
    fn scope_routes_by_decoded_record_form() {
        let configuration = RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);
        let exact = Named::ContinuationAdvice
            .fields(configuration, 2, SHA3_HASH_SUITE)
            .unwrap();
        let [mut tightened, mut mixed] = [exact.clone(), exact.clone()];
        for domain in &mut tightened.record_domains {
            domain.max_real_records -= 1;
        }
        mixed.record_domains.first_mut().unwrap().max_real_records -= 1;
        let empty = fixture_fields(Configuration::RV64I, 2, SHA3_HASH_SUITE).unwrap();
        let experimental = DescriptorPolicy::experimental();
        for (mut fields, single, advised_chunks, single_advice) in [
            (exact, Single, Some(AdvisedChunks), AdvisedSingle),
            (tightened, Single, None, SingleAdvice),
            (mixed, Single, None, SingleAdvice),
            (empty, Single, None, SingleAdvice),
        ] {
            for (scope, expected) in [
                (SingleOnly, Some(single)),
                (Advised, advised_chunks),
                (SingleAdvised, Some(single_advice)),
            ] {
                fields.continuation_scope = scope;
                assert_eq!(fields.classify_route(), expected);
                if expected.is_none() {
                    for policy in [experimental, DescriptorPolicy::release()] {
                        assert_eq!(
                            policy.admit(&fields.encode()),
                            Err(AdmissionError::RouteUndefined)
                        );
                    }
                }
            }
        }
    }

    // keep: (c) every class holds at most one record per cycle, so each committed Zicclsm row can take the advised route
    #[test]
    fn records_follow_the_cycle_law() {
        for configuration in configurations() {
            let mut fields = fixture_fields(configuration, 2, SHA3_HASH_SUITE).unwrap();
            for domain in &fields.record_domains {
                let cycles = 1_u64 << TRACE_MAX;
                let cap = if domain.key.component_slot == KECCAK_SLOT {
                    cycles.min(1 << KeccakRecordShape::MAX_RECORDS)
                } else {
                    cycles
                };
                assert_eq!(domain.max_real_records, cap, "{configuration}");
            }
            let expected = if fields.record_domains.is_empty() {
                RecordForm::Empty
            } else {
                RecordForm::Exact
            };
            assert_eq!(fields.record_form(), expected);
            fields.continuation_scope = Advised;
            assert_eq!(
                fields.classify_route(),
                configuration.zicclsm().then_some(AdvisedChunks),
                "{configuration}"
            );
        }
    }

    // keep: (a) the production block is the advised row of the full configuration
    #[test]
    fn production_block_is_the_general_advised_row() {
        for suite in HashSuite::ALL {
            let block = scoped_eth_block_for(RV64IM_ALL_XBIGINT, suite).unwrap();
            assert_eq!(
                block.fields(),
                &advised_fields(RV64IM_ALL_XBIGINT, suite.id()).unwrap()
            );
        }
    }
}

#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
pub fn mul_schedule_source() -> Result<String, Box<dyn Error>> {
    use crate::bitz::prepared::PinnedArithmetic;
    use binary_jolt_arith::{integer::MOpcode, Addon};

    let row = advice_fixture(Configuration::RV64I.with(Addon::M))?;
    let counts = MOpcode::ALL.map(|opcode| u64::from(opcode == MOpcode::MUL));
    let source = PinnedArithmetic::integer_image_source(&row, 12, &counts)?;
    Ok(format!("// Generated by `PinnedArithmetic::integer_image_source` for one MUL at exponent 12 in the RV64IM advice fixture.\n{source}\n"))
}
