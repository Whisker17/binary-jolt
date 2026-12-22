use super::*;
use std::fmt::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::admission::descriptor) enum Named {
    Advice,
    ContinuationAdvice,
    Node,
}

type NamedRow = (
    Named,
    &'static str,
    fn(Configuration) -> bool,
    &'static [u8],
    bool,
);

/// Every named shape: its test name, the configurations and program modes it covers, and
/// whether only the SHA3 suite carries it. Constructors admit exactly these, and the
/// catalogue iterates them. The production block is the advised continuation row of the
/// full configuration, so that configuration appears only under its production name.
pub(in crate::admission::descriptor) const NAMED: &[NamedRow] = &[
    (Named::Advice, "advice-fixture", |_| true, &[2], false),
    (
        Named::ContinuationAdvice,
        "continuation-advice-benchmark",
        |configuration| configuration.zicclsm() && configuration != RV64IM_ALL_XBIGINT,
        &[2],
        false,
    ),
    (
        Named::Node,
        "node",
        |configuration| configuration == RV64IM_ALL_XBIGINT,
        &[2],
        true,
    ),
];

impl Named {
    fn covers(
        &(_, _, configurations, modes, sha3_only): &NamedRow,
        configuration: Configuration,
        mode: u8,
        suite: u16,
    ) -> bool {
        configurations(configuration)
            && modes.contains(&mode)
            && (!sha3_only || suite == SHA3_HASH_SUITE)
    }

    /// The table's instances for one hash suite, in configuration, mode and shape order.
    fn instances(suite: u16) -> impl Iterator<Item = (Self, &'static str, Configuration, u8)> {
        configurations().flat_map(move |configuration| {
            MODES.into_iter().flat_map(move |mode| {
                NAMED
                    .iter()
                    .filter(move |row| Self::covers(row, configuration, mode, suite))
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
        if !NAMED
            .iter()
            .any(|row| row.0 == self && Self::covers(row, configuration, mode, suite))
        {
            return Err(DomainError::Context(
                "named registration configuration or program mode",
            ));
        }
        match self {
            Self::Advice => {
                let mut fields = fixture_fields(configuration, 2, suite)?;
                fields.continuation_scope = ContinuationScope::SingleAdvised;
                Ok(fields)
            }
            Self::ContinuationAdvice => advised_fields(configuration, suite),
            Self::Node => node_fields(),
        }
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

/// The catalogue under both hash suites as JSON that names each row and gives its canonical
/// bytes. `python3 -B -m scripts.binary_jolt_registration_descriptor --expand-vectors`
/// decodes the bytes with the independent codec and adds each row's fields and digest.
pub fn registration_vectors() -> Result<String, DomainError> {
    let mut entries = Vec::new();
    for suite in HashSuite::ALL {
        let suffix = match suite {
            HashSuite::Sha3_256 => "",
            HashSuite::Keccak256 => "_keccak",
        };
        for (name, row) in catalogue_for_suite(suite.id())? {
            let fields = row.fields();
            let mode = if fields.program_modes == 1 {
                "public"
            } else {
                "committed"
            };
            let id = u32::from(fields.configuration.mask()) + 1;
            let mut hex = String::new();
            for byte in row.encode() {
                write!(hex, "{byte:02x}").map_err(|_| DomainError::Context("vector hex"))?;
            }
            entries.push(format!(
                "    {{\"name\": \"{name}_{id}_{mode}{suffix}\", \"canonical_hex\": \"{hex}\"}}"
            ));
        }
    }
    Ok(format!(
        "{{\n  \"schema\": 1,\n  \"vectors\": [\n{}\n  ]\n}}\n",
        entries.join(",\n")
    ))
}
