//! Resident M advice derivation, M coverage registration, and ordered M -> X -> Hash
//! prefix gather registration without host `HashGathers`, `HostMembers`, or
//! `Vec<F128>` gather tables. Calls verifier owners directly.

use std::collections::BTreeSet;

use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::Layout;
use binary_jolt_verifier::bitz::bridge::coverage::RegisteredCoverage;
use binary_jolt_verifier::bitz::bridge::ports::{PortGeometry, PortProvider};
use binary_jolt_verifier::bitz::bridge::weights::WORD_BITS;
use binary_jolt_verifier::bitz::front::advice_claims;
use binary_jolt_verifier::bitz::leaves::{NormalizedLeaves, PrimitiveEndpoint};
use binary_jolt_verifier::grinding::VectorChallenges;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortShape;
use binary_jolt_verifier::stages::reduce::cycles::family::{TensorClaim, TensorRead};
use jolt_field::F128;
use jolt_transcript::FieldTranscript;

use super::registration::MRegistrationPlan;
use super::setup::{FrontError, ProviderCheck, ZHistoryExpectation};

/// Resident M advice descriptor retaining every rectangle, window, omitted
/// mask, and value lowered directly from the verifier's [`advice_claims`]
/// without building host `HostMembers`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResidentAdviceDescriptor {
    pub claim: TensorClaim,
}

impl ResidentAdviceDescriptor {
    fn from_claim(claim: TensorClaim) -> Result<Self, FrontError> {
        if claim.reads.is_empty()
            || claim
                .reads
                .iter()
                .any(|read| read.windows.is_empty() || read.variables() == 0)
        {
            return Err(FrontError::FrontMismatch);
        }
        Ok(Self { claim })
    }

    pub(crate) fn reads(&self) -> &[TensorRead] {
        &self.claim.reads
    }

    pub(crate) fn value(&self) -> F128 {
        self.claim.value
    }
}

/// Derives resident M advice claims directly through the verifier owner
/// [`advice_claims`], preserving every rectangle and window. Never duplicates
/// `UpperCells::InWord` or span math.
pub(crate) fn derive_resident_m_advice(
    placement: &RecordPlacement,
    normalized: &NormalizedLeaves,
) -> Result<Vec<ResidentAdviceDescriptor>, FrontError> {
    let claims = advice_claims(placement, normalized).map_err(|_| FrontError::FrontMismatch)?;
    claims
        .into_iter()
        .map(ResidentAdviceDescriptor::from_claim)
        .collect()
}

/// Resident M coverage registration output pairing the verifier's
/// [`RegisteredCoverage`] with its `[344, 408)` MiB device registration plan.
pub(crate) struct ResidentMCoverage {
    pub registered: RegisteredCoverage,
    pub plan: Option<MRegistrationPlan>,
}

/// Registers M coverage via [`RegisteredCoverage::register`] and lowers the
/// resulting gathers straight into the `[344, 408)` MiB staging plan without
/// constructing host `Pointers`, `NativeColumns`, `HostMembers`, or `Vec<F128>`
/// gather tables.
pub(crate) fn register_resident_m_coverage<T: FieldTranscript<F128>>(
    placement: &RecordPlacement,
    endpoints: &[PrimitiveEndpoint],
    generation: u64,
    remaining_staging_bytes: u64,
    transcript: (&mut T, &mut impl VectorChallenges<T>),
) -> Result<ResidentMCoverage, FrontError> {
    let registered = RegisteredCoverage::register(placement, endpoints, transcript)
        .map_err(|_| FrontError::RegistrationOrder)?;
    let plan = MRegistrationPlan::build(
        placement,
        registered.gathers(),
        generation,
        remaining_staging_bytes,
    )?;
    Ok(ResidentMCoverage { registered, plan })
}

/// Device descriptor for one X prefix gather family (interface-first for the Xbigint bridge).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResidentXGather {
    pub generation: u64,
    pub placement: [u8; 32],
    pub gather_count: usize,
    pub ported_delta_slots: usize,
    pub completion_id: u64,
}

/// Device descriptor for the two Keccak RAM prefix gathers (interface-first for Keccak records).
#[derive(Clone)]
pub(crate) struct ResidentHashGather {
    pub generation: u64,
    pub geometries: Vec<PortGeometry>,
    pub providers: Vec<ProviderCheck>,
    pub bigint_ported: usize,
    pub trace_len: u64,
    pub completion_id: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum GatherOrder {
    Empty = 0,
    AfterM = 1,
    AfterX = 2,
    AfterHash = 3,
}

/// Ordered M -> X -> Hash prefix gather registry for its downstream consumers.
/// Preserves the verifier's memory-first, X-delta-next, K-delta-last slot layout
/// (with zero memory slots when zero providers exist) and requires exits at
/// `r_bit` (6 coordinates).
pub(crate) struct PrefixGatherRegistry {
    generation: u64,
    order: GatherOrder,
    m_plan: Option<MRegistrationPlan>,
    x_gather: Option<ResidentXGather>,
    hash_gather: Option<ResidentHashGather>,
    r_bit: Option<[F128; WORD_BITS]>,
}

impl PrefixGatherRegistry {
    pub(crate) fn new(generation: u64) -> Result<Self, FrontError> {
        if generation == 0 {
            return Err(FrontError::StaleGeneration);
        }
        Ok(Self {
            generation,
            order: GatherOrder::Empty,
            m_plan: None,
            x_gather: None,
            hash_gather: None,
            r_bit: None,
        })
    }

    pub(crate) fn register_m(&mut self, plan: Option<MRegistrationPlan>) -> Result<(), FrontError> {
        if self.r_bit.is_some() || self.order >= GatherOrder::AfterM {
            return Err(FrontError::RegistrationOrder);
        }
        if let Some(plan) = &plan {
            if plan.generation != self.generation || !plan.cursors_sealed {
                return Err(FrontError::StaleGeneration);
            }
        }
        self.m_plan = plan;
        self.order = GatherOrder::AfterM;
        Ok(())
    }

    pub(crate) fn register_x(&mut self, x: ResidentXGather) -> Result<(), FrontError> {
        if self.r_bit.is_some() || self.order >= GatherOrder::AfterX {
            return Err(FrontError::RegistrationOrder);
        }
        if x.generation != self.generation || x.completion_id == 0 {
            return Err(FrontError::StaleGeneration);
        }
        self.x_gather = Some(x);
        self.order = GatherOrder::AfterX;
        Ok(())
    }

    pub(crate) fn register_hash(
        &mut self,
        hash: ResidentHashGather,
        z_history: &ZHistoryExpectation,
    ) -> Result<(), FrontError> {
        if self.r_bit.is_some() || self.order >= GatherOrder::AfterHash {
            return Err(FrontError::RegistrationOrder);
        }
        if hash.generation != self.generation || hash.completion_id == 0 {
            return Err(FrontError::StaleGeneration);
        }
        if let Some(x) = &self.x_gather {
            if hash.bigint_ported != x.ported_delta_slots {
                return Err(FrontError::ProviderMismatch);
            }
        } else if hash.bigint_ported != 0 {
            return Err(FrontError::ProviderMismatch);
        }
        if hash.geometries.len() != hash.providers.len() || hash.trace_len != z_history.trace_len {
            return Err(FrontError::ProviderMismatch);
        }
        validate_providers_against_history(&hash.providers, z_history)?;
        let mut seen_partitions = BTreeSet::new();
        for (geometry, provider) in hash.geometries.iter().zip(&hash.providers) {
            let PortProvider::Keccak(partition) = geometry.provider else {
                return Err(FrontError::ProviderMismatch);
            };
            if !seen_partitions.insert(partition) {
                return Err(FrontError::ProviderMismatch);
            }
            let expected = keccak_gather_geometry(partition, usize::from(provider.log_records))?;
            if geometry.provider != expected.provider
                || provider.provider != expected.provider
                || geometry.ports != expected.ports
                || geometry.words != expected.words
                || provider.words != expected.words
                || geometry.lane_bits != expected.lane_bits
                || geometry.records != expected.records
            {
                return Err(FrontError::ProviderMismatch);
            }
        }
        self.hash_gather = Some(hash);
        self.order = GatherOrder::AfterHash;
        Ok(())
    }

    /// Binds the shared word-bit exit point `r_bit` (`WORD_BITS` coordinates)
    /// and seals the registry against any further M/X/Hash registrations.
    pub(crate) fn seal_exits(&mut self, r_bit: &[F128]) -> Result<(), FrontError> {
        let coords: [F128; WORD_BITS] =
            r_bit.try_into().map_err(|_| FrontError::OuterPointShape)?;
        if self.r_bit.is_some() {
            return Err(FrontError::RegistrationOrder);
        }
        self.r_bit = Some(coords);
        Ok(())
    }

    /// Returns `(common_mem_slots, x_delta_slots, k_delta_slots)` matching
    /// `PortExit::field_count`: 0 memory slots when zero providers exist, and
    /// 1 common memory slot followed by X deltas and K deltas otherwise.
    pub(crate) fn port_slot_layout(&self) -> (usize, usize, usize) {
        let x_slots = self.x_gather.as_ref().map_or(0, |x| x.ported_delta_slots);
        let k_slots = self
            .hash_gather
            .as_ref()
            .map_or(0, |hash| hash.providers.len());
        let mem_slots = usize::from(x_slots + k_slots > 0);
        (mem_slots, x_slots, k_slots)
    }

    pub(crate) fn m_plan(&self) -> Option<&MRegistrationPlan> {
        self.m_plan.as_ref()
    }

    pub(crate) fn r_bit(&self) -> Option<&[F128; WORD_BITS]> {
        self.r_bit.as_ref()
    }
}

/// Canonical Keccak gather geometry derived directly from the verifier owner
/// [`KeccakPortShape::gather_geometry`].
pub(crate) fn keccak_gather_geometry(
    partition: KeccakPartition,
    records: usize,
) -> Result<PortGeometry, FrontError> {
    let layout = Layout::new(4, 5, 0).map_err(|_| FrontError::ProviderMismatch)?;
    Ok(
        KeccakPortShape::with_records(partition, records, 1, &layout)
            .map_err(|_| FrontError::ProviderMismatch)?
            .gather_geometry(),
    )
}

/// Validates provider IDs, word widths, record exponents, live counts, sparse
/// ranks, and trace bounds against Z's immutable history expectation.
pub(crate) fn validate_providers_against_history(
    actual: &[ProviderCheck],
    expected: &ZHistoryExpectation,
) -> Result<(), FrontError> {
    if actual.len() != expected.providers.len() {
        return Err(FrontError::ProviderMismatch);
    }
    let mut seen_partitions = BTreeSet::new();
    for (got, want) in actual.iter().zip(&expected.providers) {
        let PortProvider::Keccak(partition) = got.provider else {
            return Err(FrontError::ProviderMismatch);
        };
        if !seen_partitions.insert(partition) {
            return Err(FrontError::ProviderMismatch);
        }
        let geometry = keccak_gather_geometry(partition, usize::from(got.log_records))?;
        let domain = 1u64
            .checked_shl(u32::from(got.log_records))
            .ok_or(FrontError::ProviderMismatch)?;
        if got != want
            || got.words != geometry.words
            || got.live > domain
            || got.max_cycle >= expected.trace_len
        {
            return Err(FrontError::ProviderMismatch);
        }
    }
    Ok(())
}
