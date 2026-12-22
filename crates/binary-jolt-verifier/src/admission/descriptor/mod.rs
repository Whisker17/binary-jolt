//! Canonical registration domains and exact-digest admission.

pub mod admission;
mod capacity;
mod codec;
pub(crate) mod continuation;
mod domain;
pub mod envelope;
mod joint;
mod policy;
mod production;
mod route;
mod soundness;
pub use soundness::{Certificate, RecordBound, SOUNDNESS_CERTIFICATE};
pub mod rows;
mod versions;

use crate::bitz::piop::BIGINT_CLASSES;
pub use route::Route;

pub use codec::DescriptorDigest;
use continuation::profile::ContinuationProfile;
pub use domain::{Declaration, DomainContext, PresentRecords, RecordLimits};
pub use joint::{JointAdmission, JointCut};
#[cfg(test)]
pub(crate) use policy::TEST_CONTINUATIONS;
pub use policy::{AdmittedDescriptor, CataloguePolicy, ContinuationPolicy, DescriptorPolicy};
#[cfg(feature = "test-utils")]
pub use production::minimum_cycles;
pub use production::StatementCaps;
pub use versions::check_integer_record_law;
#[cfg(test)]
pub(crate) use versions::xbigint_union_branches;
use versions::ADDONS;

use super::bounds::{
    MAX_COMPILATION_COEFFICIENT_ENTRIES, MAX_COMPILATION_TILES, MAX_POINTER_READ_ENTRIES,
};
#[cfg(any(test, feature = "test-utils"))]
use crate::bitz::plan::IntegerClass;
use crate::commitment::StaticGeometry;
use crate::format::{FormatError, FORMAT_EPOCH};
use crate::hash_suite::HashSuite;
use crate::statement::LOG_T_MAX;
use crate::whir::params::DEFAULT_SET_ID;
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::integer::bigint::BigintClass;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{Configuration, MAX_CHUNKS, MAX_EXECUTION_CHUNK_BITS};
use std::sync::Arc;
use thiserror::Error;

#[cfg(any(test, feature = "test-utils"))]
const SHA3_HASH_SUITE: u16 = HashSuite::Sha3_256.id();
#[cfg(test)]
const KECCAK_HASH_SUITE: u16 = HashSuite::Keccak256.id();

pub const SCHEMA_VERSION: u16 = 1;
pub const ENVELOPE_VERSION: u8 = 1;
pub const MAX_DESCRIPTOR_BYTES: usize = 8_192;
pub const MAX_RECORD_DOMAINS: usize = RecordType::COUNT - 1;

/// Record-domain slots.
pub const INTEGER_SLOT: u8 = 3;
pub const KECCAK_SLOT: u8 = 4;
pub const ZICCLSM_SLOT: u8 = 5;
pub const GF128_SLOT: u8 = 6;
pub const ZBC_SLOT: u8 = 7;

/// Permitted continuation shapes, independent of production readiness.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContinuationScope {
    SingleOnly,
    Advised,
    SingleAdvised,
    #[cfg(any(test, feature = "test-utils"))]
    TestChunks,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct RecordKey {
    pub component_slot: u8,
    /// Component-local ordinal. Zicclsm lists load pairs before store pairs.
    pub class_id: u16,
}

#[cfg(any(test, feature = "test-utils"))]
pub(crate) fn bigint_keys() -> impl Iterator<Item = RecordKey> {
    (0..BIGINT_CLASSES)
        .filter_map(IntegerClass::bigint_arithmetic)
        .map(RecordKey::bigint)
}

impl RecordKey {
    /// The cutter's partition tally under the shared registered Keccak domain.
    pub fn keccak(partition: KeccakPartition) -> Self {
        Self {
            component_slot: KECCAK_SLOT,
            class_id: partition as u16,
        }
    }

    fn straddle_family(self) -> Option<Family> {
        match self.record_type()? {
            RecordType::StraddleLoad(_) => Some(Family::StraddleLoad),
            RecordType::StraddleStore(_) => Some(Family::StraddleStore),
            RecordType::M(_)
            | RecordType::Bigint(_)
            | RecordType::Keccak(_)
            | RecordType::GfMultiply(_)
            | RecordType::CarrylessMultiply(_) => None,
        }
    }

    pub(crate) fn bigint(class: &BigintClass) -> Self {
        Self {
            component_slot: INTEGER_SLOT,
            class_id: class.class_id() as u16,
        }
    }

    /// Whether this arithmetic record key selects an Xbigint class.
    pub fn is_bigint(self) -> bool {
        self.bigint_ordinal().is_some()
    }

    fn bigint_ordinal(self) -> Option<usize> {
        (self.component_slot == INTEGER_SLOT)
            .then_some(usize::from(self.class_id))
            .and_then(|class| class.checked_sub(MOpcode::ALL.len()))
            .filter(|&ordinal| ordinal < BIGINT_CLASSES)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordDomain {
    pub key: RecordKey,
    pub present_log_rows: u64,
    pub key_log_rows_max: u8,
    pub max_real_records: u64,
    pub allow_absent: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SizeMasks {
    pub trace_bits: u64,
    pub ram_bits: u64,
    pub bytecode_bits: u64,
    pub image_bits: u64,
    pub static_row_bits: u64,
    pub committed_row_bits: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativePolicy {
    pub digit_width_max: u8,
    pub digit_count_max: u8,
    pub native_sheets_max: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceCaps {
    pub tiles: u128,
    pub expanded_coefficients: u128,
    pub pointer_read_entries: u128,
}

impl NativePolicy {
    pub(crate) fn implementation_limit(
        configuration: Configuration,
        sizes: SizeMasks,
    ) -> Result<Self, DomainError> {
        let native_sheets_max = if configuration.m() {
            1
        } else {
            let committed = sizes
                .committed_row_bits
                .checked_ilog2()
                .ok_or(DomainError::Restriction("native policy"))?;
            let trace = sizes.trace_bits.trailing_zeros();
            1_u64
                .checked_shl(
                    committed
                        .checked_sub(trace)
                        .ok_or(DomainError::Restriction("native policy"))?,
                )
                .ok_or(DomainError::Restriction("native policy"))?
        };
        Ok(Self {
            digit_width_max: if configuration.m() {
                5
            } else {
                MAX_EXECUTION_CHUNK_BITS as u8
            },
            digit_count_max: MAX_CHUNKS as u8,
            native_sheets_max,
        })
    }
}

/// Editable input to offline descriptor construction. `RegistrationDescriptor::new` validates
/// every field before encoding, hashing or request validation can use it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptorFields {
    pub format_epoch: u32,
    pub hash_suite: u16,
    pub commitment_backend: u16,
    pub parameter_set: u16,
    pub configuration: Configuration,
    /// Exactly one mode: Public=1 or Committed=2. The former combined mask 3 is rejected.
    pub program_modes: u8,
    pub sizes: SizeMasks,
    pub record_domains: Vec<RecordDomain>,
    pub native_policy: NativePolicy,
    pub caps: ResourceCaps,
    pub statement_caps: StatementCaps,
    pub continuation_scope: ContinuationScope,
}

#[derive(Clone, Debug, Eq)]
pub struct RegistrationDescriptor {
    fields: Arc<DescriptorFields>,
    digest: DescriptorDigest,
    route: Option<Route>,
    // Only the execution's owned row carries a selection. It is not part of
    // the canonical descriptor or its identity.
    execution_profile: Option<&'static ContinuationProfile>,
}

impl PartialEq for RegistrationDescriptor {
    fn eq(&self, other: &Self) -> bool {
        self.digest == other.digest && self.route == other.route && self.fields == other.fields
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DomainError {
    #[error(transparent)]
    Format(#[from] FormatError),

    /// No scope admits this exact row or the production row is not ready.
    #[error("registration descriptor is not admitted in this scope")]
    NotAdmitted,
    #[error("descriptor exceeds the 8192-byte limit")]
    DescriptorLength,
    #[error("descriptor is truncated")]
    Truncated,
    #[error("descriptor contains trailing bytes")]
    TrailingBytes,
    #[error("unsupported descriptor schema version")]
    SchemaVersion,
    #[error("unknown descriptor {0} tag, bits or version")]
    Unknown(&'static str),
    #[error("descriptor record domains are unknown, duplicated, missing or out of order")]
    RecordDomains,
    #[error("descriptor {0} restriction exceeds the implementation limits")]
    Restriction(&'static str),
    #[error("request {0} differs from the descriptor")]
    Context(&'static str),
    #[error("trace exponent {log_T} exceeds {LOG_T_MAX}")]
    TraceExponentTooLarge { log_T: u8 },
    #[error("request {0} exponent is outside the descriptor mask")]
    Dimension(&'static str),
    #[error("request declarations disagree with the descriptor or their key/trace bounds")]
    Declarations,
    #[error("request native geometry violates the descriptor policy")]
    NativeGeometry,
    #[error("request exceeds the descriptor {0} cap")]
    Resource(&'static str),
    #[error("request has invalid Keccak geometry")]
    KeccakGeometry,
    #[error("request resource arithmetic overflow or invalid plan")]
    Geometry,
}

/// Inclusive exponent range as a mask. Invalid endpoints produce the empty mask.
pub const fn exponent_mask(minimum: u8, maximum: u8) -> u64 {
    if minimum > maximum || maximum >= 64 {
        return 0;
    }
    (u64::MAX >> (63 - maximum)) & (u64::MAX << minimum)
}

pub(crate) fn contains(mask: u64, bits: usize) -> bool {
    u32::try_from(bits)
        .ok()
        .and_then(|shift| 1_u64.checked_shl(shift))
        .is_some_and(|bit| mask & bit != 0)
}

#[derive(Clone, Copy)]
struct RecordKeys {
    keys: [RecordKey; MAX_RECORD_DOMAINS],
    len: usize,
}

impl RecordKeys {
    const EMPTY: Self = Self {
        keys: [RecordKey {
            component_slot: 0,
            class_id: 0,
        }; MAX_RECORD_DOMAINS],
        len: 0,
    };

    #[expect(
        clippy::indexing_slicing,
        reason = "constant evaluation checks catalogue bounds"
    )]
    const fn for_configuration(configuration: Configuration) -> Self {
        let mut result = Self::EMPTY;
        let mut index = 0;
        while index < ADDONS.len() {
            let component = &ADDONS[index];
            if configuration.contains(component.addon) {
                let mut offset = 0;
                while offset < component.class_count {
                    result.keys[result.len] = RecordKey {
                        component_slot: component.record_slot,
                        class_id: component.first_class + offset,
                    };
                    result.len += 1;
                    offset += 1;
                }
            }
            index += 1;
        }
        result
    }
}

#[expect(
    clippy::indexing_slicing,
    reason = "constant evaluation checks every configuration index"
)]
static RECORD_KEYS: [RecordKeys; 64] = {
    let mut result = [RecordKeys::EMPTY; 64];
    let mut index = 0;
    while let Some(configuration) = Configuration::from_mask(index) {
        result[index as usize] = RecordKeys::for_configuration(configuration);
        index += 1;
    }
    result
};

pub(super) fn record_key_slice(
    configuration: Configuration,
) -> Result<&'static [RecordKey], DomainError> {
    RECORD_KEYS
        .get(usize::from(configuration.mask()))
        .and_then(|row| row.keys.get(..row.len))
        .ok_or(DomainError::RecordDomains)
}

/// The sole configuration-to-record catalogue used by row construction and membership.
pub fn record_keys(configuration: Configuration) -> Result<Vec<RecordKey>, DomainError> {
    record_key_slice(configuration).map(<[RecordKey]>::to_vec)
}

const REGISTERED_SET: u16 = DEFAULT_SET_ID as u16;

fn supported_set(fields: &DescriptorFields) -> bool {
    fields.parameter_set == 1
        || (fields.commitment_backend == 1 && fields.parameter_set == REGISTERED_SET)
}

impl RegistrationDescriptor {
    /// Checks the fields and classifies the route. Admission also requires policy checks.
    pub fn new(fields: DescriptorFields) -> Result<Self, DomainError> {
        Self::check_parameters(&fields)?;
        let route = fields
            .classify_route()
            .ok_or(FormatError::UnsupportedPolicy)?;
        let digest = fields.digest();
        Ok(Self::with_route(fields, Some(route), digest))
    }

    fn with_route(
        fields: DescriptorFields,
        route: Option<Route>,
        digest: DescriptorDigest,
    ) -> Self {
        Self {
            fields: Arc::new(fields),
            digest,
            route,
            execution_profile: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn from_fields_unchecked(fields: DescriptorFields) -> Self {
        let route = fields.classify_route();
        let digest = fields.digest();
        Self::with_route(fields, route, digest)
    }

    pub fn fields(&self) -> &DescriptorFields {
        &self.fields
    }

    /// The digest hash this registration selects for every digest its proofs bind.
    /// Construction checks the field, so an unknown identifier cannot reach here.
    pub fn hash_suite(&self) -> HashSuite {
        HashSuite::from_id(self.fields.hash_suite).unwrap_or_default()
    }

    /// The parameter limits every admitted descriptor satisfies.
    fn check_parameters(fields: &DescriptorFields) -> Result<(), DomainError> {
        if fields.format_epoch != FORMAT_EPOCH {
            return Err(FormatError::WrongEpoch {
                expected: FORMAT_EPOCH,
                received: fields.format_epoch,
            }
            .into());
        }
        if HashSuite::from_id(fields.hash_suite).is_none() {
            return Err(DomainError::Unknown("hash suite"));
        }
        match fields.commitment_backend {
            1 => {}
            #[cfg(any(test, feature = "test-utils"))]
            2 => {}
            _ => return Err(DomainError::Unknown("commitment backend")),
        }
        if !supported_set(fields) {
            return Err(DomainError::Unknown("parameter set"));
        }
        if !matches!(fields.program_modes, 1 | 2) {
            return Err(DomainError::Unknown("program modes"));
        }
        fields.statement_caps.check(fields.continuation_scope)?;
        let trace_max = LOG_T_MAX;
        let sizes = fields.sizes;
        let static_max = StaticGeometry::MAX_SCHEDULED_LOG_ROWS.min(32) as u8;
        // The face coordinate takes one static row variable.
        let bytecode_max = static_max
            .saturating_sub(1)
            .min(fields.configuration.max_log_bytecode() as u8);
        for (name, mask, allowed) in [
            ("trace", sizes.trace_bits, exponent_mask(1, trace_max)),
            (
                "RAM",
                sizes.ram_bits,
                exponent_mask(fields.configuration.min_log_ram() as u8, 32),
            ),
            (
                "bytecode",
                sizes.bytecode_bits,
                exponent_mask(1, bytecode_max),
            ),
            (
                "image",
                sizes.image_bits,
                exponent_mask(2, 32.min(StaticGeometry::MAX_LOG_IMAGE_WORDS as u8)),
            ),
            (
                "static rows",
                sizes.static_row_bits,
                exponent_mask(2, static_max),
            ),
            (
                "committed rows",
                sizes.committed_row_bits,
                exponent_mask(1, 32),
            ),
        ] {
            if mask == 0 || mask & !allowed != 0 {
                return Err(DomainError::Restriction(name));
            }
        }
        let record_keys = record_key_slice(fields.configuration)?;
        if fields.record_domains.len() > MAX_RECORD_DOMAINS
            || !fields
                .record_domains
                .iter()
                .map(|entry| entry.key)
                .eq(record_keys.iter().copied())
        {
            return Err(DomainError::RecordDomains);
        }
        for entry in &fields.record_domains {
            let maximum = if entry.key.straddle_family().is_some() {
                trace_max
            } else {
                32
            };
            if entry.key_log_rows_max > maximum
                || entry.present_log_rows != exponent_mask(0, entry.key_log_rows_max)
                || (fields.permits_chunk_roles() && !entry.allow_absent)
                || entry.max_real_records == 0
                || entry.max_real_records > 1_u64 << entry.key_log_rows_max
            {
                return Err(DomainError::Restriction("record domain"));
            }
        }
        let policy = fields.native_policy;
        let limit = NativePolicy::implementation_limit(fields.configuration, sizes)?;
        if !(1..=limit.digit_width_max).contains(&policy.digit_width_max)
            || !(1..=limit.digit_count_max).contains(&policy.digit_count_max)
            || !policy.native_sheets_max.is_power_of_two()
            || policy.native_sheets_max > limit.native_sheets_max
        {
            return Err(DomainError::Restriction("native policy"));
        }
        for (name, cap, hard_limit) in [
            ("tiles", fields.caps.tiles, MAX_COMPILATION_TILES),
            (
                "expanded coefficients",
                fields.caps.expanded_coefficients,
                MAX_COMPILATION_COEFFICIENT_ENTRIES,
            ),
            (
                "pointer reads",
                fields.caps.pointer_read_entries,
                MAX_POINTER_READ_ENTRIES,
            ),
        ] {
            if cap > hard_limit {
                return Err(DomainError::Restriction(name));
            }
        }
        Ok(())
    }

    /// Human-readable configuration and size masks. This label is never an identity or key.
    pub fn display_label(&self) -> String {
        let sizes = self.fields.sizes;
        format!(
            "{} trace={:#x} ram={:#x} bytecode={:#x} image={:#x} static={:#x} committed={:#x}",
            self.fields.configuration,
            sizes.trace_bits,
            sizes.ram_bits,
            sizes.bytecode_bits,
            sizes.image_bits,
            sizes.static_row_bits,
            sizes.committed_row_bits,
        )
    }
}

#[cfg(test)]
mod tests;
#[cfg(all(test, feature = "test-utils"))]
pub(crate) use tests::{catalogue_preprocessing, listed_domains};
#[cfg(test)]
mod zicclsm_tests;
