use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::admission::descriptor) enum Named {
    Benchmark,
    Group,
    Advice,
    Union,
    ContinuationAdvice,
    IntegerContinuation,
    Node,
}

type NamedRow = (Named, &'static str, &'static [u16], &'static [u8], bool);

/// Every named instance: each shape's test name, configuration masks and program modes,
/// and whether only the SHA3 suite carries it. Constructors admit exactly these, and the
/// catalogue iterates them.
pub(in crate::admission::descriptor) const NAMED: &[NamedRow] = &[
    (
        Named::Benchmark,
        "benchmark",
        &[0, 1, 3, 12, 13, 17, 19, 25, 31],
        &MODES,
        false,
    ),
    (
        Named::Group,
        "group-benchmark",
        &[UNION_CONFIGURATION.mask()],
        &[2],
        false,
    ),
    (
        Named::Advice,
        "advice-fixture",
        &[0, 1, 2, 16, 18, 19, 25, 51],
        &[2],
        false,
    ),
    (
        Named::Union,
        "union-benchmark",
        &[UNION_CONFIGURATION.mask()],
        &[2],
        false,
    ),
    (
        Named::ContinuationAdvice,
        "continuation-advice-benchmark",
        &[19, 51],
        &[2],
        true,
    ),
    (
        Named::IntegerContinuation,
        "integer-continuation-benchmark",
        &[INTEGER_CONTINUATION_CONFIGURATION.mask()],
        &[2],
        false,
    ),
    (
        Named::Node,
        "node",
        &[RV64IM_ALL_XBIGINT.mask()],
        &[2],
        true,
    ),
];

impl Named {
    fn uses_single_advised_scope(self) -> bool {
        match self {
            Self::Node | Self::Group | Self::Advice | Self::Union => true,
            Self::Benchmark | Self::ContinuationAdvice | Self::IntegerContinuation => false,
        }
    }

    /// The table's instances for one hash suite, in configuration, mode and shape order.
    fn instances(suite: u16) -> impl Iterator<Item = (Self, &'static str, Configuration, u8)> {
        (0..=u16::MAX)
            .map_while(Configuration::from_mask)
            .flat_map(move |configuration| {
                MODES.into_iter().flat_map(move |mode| {
                    NAMED
                        .iter()
                        .filter(move |(_, _, masks, modes, sha3_only)| {
                            masks.contains(&configuration.mask())
                                && modes.contains(&mode)
                                && (!sha3_only || suite == SHA3_HASH_SUITE)
                        })
                        .map(move |&(shape, name, ..)| (shape, name, configuration, mode))
                })
            })
    }

    pub(super) fn fields(
        self,
        configuration: Configuration,
        mode: u8,
        suite: u16,
    ) -> Result<DescriptorFields, DomainError> {
        if !NAMED.iter().any(|&(shape, _, masks, modes, sha3_only)| {
            shape == self
                && masks.contains(&configuration.mask())
                && modes.contains(&mode)
                && (!sha3_only || suite == SHA3_HASH_SUITE)
        }) {
            return Err(DomainError::Context(
                "named registration configuration or program mode",
            ));
        }
        let sizes = benchmark_sizes(configuration);
        let mut fields = match self {
            Self::Benchmark => exact_benchmark_fields(configuration, mode, suite, sizes)?,
            Self::Group => {
                let min_log_ram = configuration.min_log_ram() as u8;
                let ram_bits = exponent_mask(min_log_ram, GROUP_RAM_LOG);
                exact_benchmark_fields(configuration, 2, suite, SizeMasks { ram_bits, ..sizes })?
            }
            Self::Advice => advice_fixture_fields(configuration, suite, MAX_TRACE_BITS)?,
            Self::Union => advice_fixture_fields(configuration, suite, BENCHMARK_TRACE_MAX)?,
            Self::Node => return node_fields(),
            Self::ContinuationAdvice => advice::benchmark_fields(configuration)?,
            Self::IntegerContinuation => {
                let trace_bits = exponent_mask(
                    Continuation::min_log_trace(configuration),
                    BENCHMARK_TRACE_MAX,
                );
                exact_benchmark_fields(
                    configuration,
                    mode,
                    suite,
                    SizeMasks {
                        trace_bits,
                        ..sizes
                    },
                )?
            }
        };
        if self.uses_single_advised_scope() {
            fields.continuation_scope = ContinuationScope::SingleAdvised;
        }
        Ok(fields)
    }

    pub(in crate::admission::descriptor) fn row(
        self,
        configuration: Configuration,
        mode: u8,
        suite: u16,
    ) -> Result<RegistrationDescriptor, DomainError> {
        self.fields(configuration, mode, suite)
            .and_then(RegistrationDescriptor::new)
    }
}

/// The named shapes' constructor names, in table order.
pub fn named_constructors() -> impl Iterator<Item = &'static str> {
    NAMED
        .iter()
        .map(|(_, name, ..)| *name)
        .chain([SCOPED_ETH_BLOCK_NAME])
}

const SCOPED_ETH_BLOCK_NAME: &str = "scoped-eth-block";

/// Builds the named shape whose constructor name is `name`.
pub fn named(
    name: &str,
    configuration: Configuration,
    mode: u8,
) -> Result<RegistrationDescriptor, DomainError> {
    if name == SCOPED_ETH_BLOCK_NAME {
        if mode != 2 {
            return Err(DomainError::NotAdmitted);
        }
        return scoped_eth_block(configuration);
    }
    let (shape, ..) = NAMED
        .iter()
        .find(|(_, candidate, ..)| *candidate == name)
        .ok_or(DomainError::Context("named registration"))?;
    shape.row(configuration, mode, SHA3_HASH_SUITE)
}

/// Enumerates the constructors used by the planner.
pub fn catalogue() -> Result<Vec<(&'static str, RegistrationDescriptor)>, DomainError> {
    catalogue_for_suite(SHA3_HASH_SUITE)
}

pub fn catalogue_for_suite(
    suite: u16,
) -> Result<Vec<(&'static str, RegistrationDescriptor)>, DomainError> {
    let block = HashSuite::from_id(suite).ok_or(DomainError::Unknown("hash suite"))?;
    let mut rows = vec![(
        SCOPED_ETH_BLOCK_NAME,
        scoped_eth_block_for(RV64IM_ALL_XBIGINT, block)?,
    )];
    rows.extend(
        test_fixtures_for_suite(suite)?
            .into_iter()
            .map(|row| ("fixture", row)),
    );
    for (shape, name, configuration, mode) in Named::instances(suite) {
        rows.push((name, shape.row(configuration, mode, suite)?));
    }
    Ok(rows)
}
