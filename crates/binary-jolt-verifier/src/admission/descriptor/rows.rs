//! The canonical production, fixture, and named benchmark registrations.

use super::continuation::advice::{self, ScopedEthRole};
pub use super::production::{RV64IM_ALL_XBIGINT, RV64IM_ZICCLSM_XKECCAK};
use super::versions::{fixture_trace_max, RecordPolicy, ADDONS};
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
#[cfg(feature = "test-utils")]
use crate::advice::MAX_TRACE_BITS;
#[cfg(feature = "test-utils")]
use crate::continuation::{Continuation, CHUNK_LOG_RAM_MAX};
use crate::format::FORMAT_EPOCH;
use crate::hash_suite::HashSuite;
#[cfg(feature = "test-utils")]
use crate::program::ProgramMode;
#[cfg(feature = "test-utils")]
use binary_jolt_arith::Addon;
use binary_jolt_arith::Configuration;
#[cfg(all(feature = "test-utils", not(target_os = "zkvm")))]
use std::error::Error;
use std::sync::LazyLock;

#[cfg(feature = "test-utils")]
pub use super::continuation::advice::continuation_advice_benchmark;

const MODES: [u8; 2] = [1, 2];
const XBIGINT_TEST_MASKS: [u16; 7] = [32, 33, 48, 49, 51, 57, 63];

/// The production block of each suite, in [`HashSuite::ALL`] order.
static PRODUCTION_BLOCKS: LazyLock<[Result<RegistrationDescriptor, DomainError>; 2]> =
    LazyLock::new(|| {
        HashSuite::ALL.map(|suite| {
            advice::scoped_eth_fields(RV64IM_ALL_XBIGINT, ScopedEthRole::Block, suite)
                .and_then(RegistrationDescriptor::new)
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

#[cfg(test)]
pub(super) fn test_fixtures() -> Result<Vec<RegistrationDescriptor>, DomainError> {
    test_fixtures_for_suite(SHA3_HASH_SUITE)
}

#[cfg(any(test, feature = "test-utils"))]
fn fixture_configurations() -> impl Iterator<Item = Configuration> {
    Configuration::ALL.into_iter().chain(
        XBIGINT_TEST_MASKS
            .into_iter()
            .filter_map(Configuration::from_mask),
    )
}

#[cfg(any(test, feature = "test-utils"))]
fn fixture_pairs() -> impl Iterator<Item = (Configuration, u8)> {
    fixture_configurations().flat_map(|configuration| MODES.map(|mode| (configuration, mode)))
}

#[cfg(any(test, feature = "test-utils"))]
pub(super) fn test_fixtures_for_suite(
    hash_suite: u16,
) -> Result<Vec<RegistrationDescriptor>, DomainError> {
    fixture_pairs()
        .map(|(configuration, mode)| {
            fixture_fields(configuration, mode, hash_suite).and_then(RegistrationDescriptor::new)
        })
        .collect()
}

/// Builds the canonical SHA3-256 fixture for a supported configuration and program mode.
pub fn fixture(
    configuration: Configuration,
    mode: u8,
) -> Result<RegistrationDescriptor, DomainError> {
    fixture_for(configuration, mode, HashSuite::Sha3_256)
}

/// Builds the canonical fixture of `suite` for a supported configuration and program mode.
pub fn fixture_for(
    configuration: Configuration,
    mode: u8,
    suite: HashSuite,
) -> Result<RegistrationDescriptor, DomainError> {
    fixture_fields(configuration, mode, suite.id()).and_then(RegistrationDescriptor::new)
}

pub(super) fn fixture_fields(
    configuration: Configuration,
    mode: u8,
    hash_suite: u16,
) -> Result<DescriptorFields, DomainError> {
    if !MODES.contains(&mode)
        || (configuration.xbigint() && !XBIGINT_TEST_MASKS.contains(&configuration.mask()))
    {
        return Err(DomainError::Context(
            "fixture configuration or program mode",
        ));
    }
    let sizes = SizeMasks {
        trace_bits: exponent_mask(1, fixture_trace_max(configuration)),
        ram_bits: exponent_mask(configuration.min_log_ram() as u8, 20),
        bytecode_bits: exponent_mask(1, 20),
        image_bits: exponent_mask(2, 20),
        static_row_bits: exponent_mask(2, 25),
        committed_row_bits: exponent_mask(1, 25),
    };
    let mut fields = fields(
        configuration,
        sizes,
        hash_suite,
        RecordPolicy::Standard { regular_max: 20 },
    )?;
    fields.program_modes = mode;
    Ok(fields)
}

pub(super) const BENCHMARK_TRACE_MAX: u8 = 26;

#[cfg(feature = "test-utils")]
pub(super) fn benchmark_record_max(configuration: Configuration) -> u8 {
    if configuration == RV64IM_ZICCLSM_XKECCAK
        || configuration == RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint)
    {
        26
    } else {
        24
    }
}

/// A provisional domain for measurements through log T 26. RV64IM +
/// Zicclsm + Keccak additionally permits a 2^26-word RAM domain and 2^22-word image.
/// Actual resource use is computed and checked by `CompilationBound::staged`,
/// under the same implementation caps as the fixture rows. M-free Xkeccak has no
/// named benchmark row.
#[cfg(feature = "test-utils")]
pub fn benchmark(
    configuration: Configuration,
    mode: u8,
) -> Result<RegistrationDescriptor, DomainError> {
    if configuration.xkeccak() && !configuration.m() {
        return Err(DomainError::NotAdmitted);
    }
    Named::Benchmark.row(configuration, mode, SHA3_HASH_SUITE)
}

/// Experimental measurements outside the named catalogue use the same benchmark limits.
/// The native chunk benchmarks may use the full snapshot address range.
#[cfg(feature = "test-utils")]
pub fn benchmark_for_configuration(
    configuration: Configuration,
    mode: ProgramMode,
    scope: ContinuationScope,
) -> Result<RegistrationDescriptor, DomainError> {
    let mut sizes = benchmark_sizes(configuration);
    if scope == ContinuationScope::TestChunks {
        sizes.ram_bits = exponent_mask(configuration.min_log_ram() as u8, CHUNK_LOG_RAM_MAX);
    }
    let mut fields =
        exact_benchmark_fields(configuration, 1 << mode as u8, SHA3_HASH_SUITE, sizes)?;
    fields.continuation_scope = scope;
    RegistrationDescriptor::new(fields)
}

#[cfg(feature = "test-utils")]
fn benchmark_sizes(configuration: Configuration) -> SizeMasks {
    let extended = configuration == RV64IM_ZICCLSM_XKECCAK;
    SizeMasks {
        trace_bits: exponent_mask(1, BENCHMARK_TRACE_MAX),
        ram_bits: exponent_mask(
            configuration.min_log_ram() as u8,
            if extended { 26 } else { 20 },
        ),
        bytecode_bits: exponent_mask(1, 20),
        image_bits: exponent_mask(2, if extended { 22 } else { 20 }),
        static_row_bits: exponent_mask(2, 25),
        committed_row_bits: exponent_mask(1, 32),
    }
}

#[cfg(feature = "test-utils")]
fn exact_benchmark_fields(
    configuration: Configuration,
    mode: u8,
    suite: u16,
    sizes: SizeMasks,
) -> Result<DescriptorFields, DomainError> {
    let mut fields = fields(
        configuration,
        sizes,
        suite,
        RecordPolicy::Standard {
            regular_max: benchmark_record_max(configuration),
        },
    )?;
    fields.program_modes = mode;
    Ok(fields)
}

/// The legacy Group node's RAM exponent. Its bump heap peaks at
/// about 6.0 MiB on a T26 Xbigint chunk with 4.2M M records; a 2^20-word domain
/// leaves about 3.4 MiB of heap once the block's nine requests are pinned.
#[cfg(feature = "test-utils")]
const GROUP_RAM_LOG: u8 = 21;

/// Caller-scoped committed-program row for legacy Group nodes: the
/// benchmark row with its RAM domain extended to `GROUP_RAM_LOG`.
#[cfg(feature = "test-utils")]
pub fn group_benchmark(
    configuration: Configuration,
) -> Result<RegistrationDescriptor, DomainError> {
    Named::Group.row(configuration, 2, SHA3_HASH_SUITE)
}

/// Caller-scoped committed-program row for the CPU untrusted-advice extension.
#[cfg(feature = "test-utils")]
pub fn advice_fixture(configuration: Configuration) -> Result<RegistrationDescriptor, DomainError> {
    Named::Advice.row(configuration, 2, SHA3_HASH_SUITE)
}

/// The configuration of the committed integer continuation row. Its trace domain starts at
/// the continuation minimum.
#[cfg(feature = "test-utils")]
const INTEGER_CONTINUATION_CONFIGURATION: Configuration =
    Configuration::RV64I.with(Addon::M).with(Addon::Zicclsm);

#[cfg(feature = "test-utils")]
const UNION_CONFIGURATION: Configuration = Configuration::RV64I
    .with(Addon::M)
    .with(Addon::Xgf128)
    .with(Addon::Xkeccak);

/// Caller-scoped committed-program row for the recursive union benchmark.
#[cfg(feature = "test-utils")]
pub fn union_benchmark() -> Result<RegistrationDescriptor, DomainError> {
    Named::Union.row(UNION_CONFIGURATION, 2, SHA3_HASH_SUITE)
}

fn node_fields() -> Result<DescriptorFields, DomainError> {
    let mut fields =
        advice::scoped_eth_fields(RV64IM_ALL_XBIGINT, ScopedEthRole::Node, HashSuite::Sha3_256)?;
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
fn advice_fixture_fields(
    configuration: Configuration,
    suite: u16,
    trace_max: u8,
) -> Result<DescriptorFields, DomainError> {
    use crate::advice::MAX_RAM_BITS;

    let sizes = SizeMasks {
        trace_bits: exponent_mask(1, trace_max),
        ram_bits: exponent_mask(
            configuration.min_log_ram() as u8,
            MAX_RAM_BITS.min(benchmark_record_max(configuration)),
        ),
        bytecode_bits: exponent_mask(1, 20),
        image_bits: exponent_mask(2, 20),
        static_row_bits: exponent_mask(2, 25),
        committed_row_bits: exponent_mask(1, 27),
    };
    exact_benchmark_fields(configuration, 2, suite, sizes)
}

#[cfg(feature = "test-utils")]
mod test_utils;
#[cfg(feature = "test-utils")]
pub(super) use test_utils::Named;
#[cfg(all(test, feature = "test-utils"))]
pub(super) use test_utils::NAMED;
#[cfg(feature = "test-utils")]
pub use test_utils::{catalogue, catalogue_for_suite, named, named_constructors};

fn record_domains(
    configuration: Configuration,
    policy: &RecordPolicy,
    trace_bits: u64,
) -> Result<Vec<RecordDomain>, DomainError> {
    let trace_max = trace_bits
        .checked_ilog2()
        .ok_or(DomainError::RecordDomains)? as u8;
    record_key_slice(configuration)?
        .iter()
        .map(|&key| record_domain(key, policy, trace_max))
        .collect()
}

pub(super) fn record_domain(
    key: RecordKey,
    policy: &RecordPolicy,
    trace_max: u8,
) -> Result<RecordDomain, DomainError> {
    ADDONS
        .iter()
        .find(|component| {
            component.record_slot == key.component_slot
                && (component.first_class..component.first_class + component.class_count)
                    .contains(&key.class_id)
        })
        .ok_or(DomainError::RecordDomains)?
        .record_domain(key, policy, trace_max)
}

pub(super) fn fields(
    configuration: Configuration,
    sizes: SizeMasks,
    hash_suite: u16,
    record_policy: RecordPolicy,
) -> Result<DescriptorFields, DomainError> {
    Ok(DescriptorFields {
        format_epoch: FORMAT_EPOCH,
        hash_suite,
        commitment_backend: 1,
        parameter_set: REGISTERED_SET,
        configuration,
        program_modes: 3,
        sizes,
        record_domains: record_domains(configuration, &record_policy, sizes.trace_bits)?,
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
    use super::super::{tests::metadata, DomainContext};
    use crate::admission::{AdmissionError, DescriptorPolicy, Dimensions};
    use crate::continuation::Role;
    use crate::program::ProgramMode;
    use crate::whir::WhirBits;
    use ContinuationScope::{Advised, SingleAdvised, SingleOnly};
    use Route::{AdvisedChunks, AdvisedSingle, Single, SingleAdvice};

    // keep: (a) descriptor admission preserves the catalogue routes and the specified role changes
    #[test]
    fn field_routes_match_legacy_catalogue_routes() {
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
                "advice-fixture" | "group-benchmark" | "union-benchmark" => (SingleAdvice, false),
                "integer-continuation-benchmark" => (Single, true),
                "benchmark" => (Single, !matches!(configuration.mask(), 0 | 12)),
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

    // keep: (c) equal domain vectors select the same route independently of how they were constructed
    #[test]
    fn standard_and_advised_domains_match_at_twenty() {
        let configuration = RV64IM_ZICCLSM_XKECCAK;
        let mut standard = fixture_fields(configuration, 2, SHA3_HASH_SUITE).unwrap();
        let mut advised = standard.clone();
        let policy = RecordPolicy::Advised { trace_max: 20 };
        advised.record_domains =
            record_domains(configuration, &policy, standard.sizes.trace_bits).unwrap();
        let scopes = [SingleOnly, Advised, SingleAdvised];
        let routes = [Some(Single), Some(AdvisedChunks), Some(SingleAdvice)];
        for (scope, route) in scopes.into_iter().zip(routes) {
            standard.continuation_scope = scope;
            advised.continuation_scope = scope;
            assert_eq!(standard.encode(), advised.encode());
            for fields in [&standard, &advised] {
                assert_eq!(fields.record_form(), RecordForm::Exact);
                assert_eq!(fields.classify_route(), route);
            }
        }
    }

    // keep: (e) M-free Xkeccak has no benchmark row, and M rows keep their digest
    #[test]
    fn mfree_xkeccak_has_no_benchmark_row() {
        for mask in 0..=RV64IM_ALL_XBIGINT.mask() {
            let configuration = Configuration::from_mask(mask).unwrap();
            if configuration.xkeccak() && !configuration.m() {
                for mode in MODES {
                    let row = benchmark(configuration, mode);
                    assert!(
                        matches!(row, Err(DomainError::NotAdmitted)),
                        "{configuration}"
                    );
                    if mask <= 30 {
                        assert!(matches!(
                            named("benchmark", configuration, mode),
                            Err(DomainError::Context(_))
                        ));
                        let sizes = benchmark_sizes(configuration);
                        let fields =
                            exact_benchmark_fields(configuration, mode, SHA3_HASH_SUITE, sizes)
                                .unwrap();
                        let bytes = fields.encode();
                        let canonical = DescriptorPolicy::release().admit(&bytes);
                        assert_eq!(canonical, Err(AdmissionError::RouteUndefined));
                        assert!(DescriptorPolicy::experimental().admit(&bytes).is_ok());
                    }
                }
            }
        }
        // benchmark_20_committed in scripts/fixtures/registration_descriptor.json
        for (suite, expected) in [
            (
                HashSuite::Sha3_256,
                "fa91962c1bbcd3b5aeef24df0cd213654c16f72c1affe22565ccfe55b7a98ab1",
            ),
            (
                HashSuite::Keccak256,
                "919b80531f2a215a45d5dfcf02600e2b21cb457eea30d47403a9805941460674",
            ),
        ] {
            assert_eq!(
                Named::Benchmark
                    .row(RV64IM_ZICCLSM_XKECCAK, 2, suite.id())
                    .unwrap()
                    .digest()
                    .0
                    .to_vec(),
                super::super::tests::unhex(expected)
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
