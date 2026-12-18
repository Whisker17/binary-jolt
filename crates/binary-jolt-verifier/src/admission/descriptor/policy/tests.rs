use super::*;
use crate::admission::descriptor::{
    rows::{self, RV64IM_ZICCLSM_XKECCAK},
    ContinuationScope,
};
use crate::admission::{bounds::MAX_COMPILATION_TILES, descriptor::admission::Admission};
use crate::hash_suite::HashSuite;
use crate::join::MAX_EXECUTION_CHUNKS;
use binary_jolt_arith::{Addon, Configuration};

const RELEASE: DescriptorPolicy = DescriptorPolicy::release();
const UNLISTED: DescriptorPolicy = DescriptorPolicy {
    catalogue: CataloguePolicy::TestUnlisted,
    ..RELEASE
};
fn fixture(mode: u8) -> RegistrationDescriptor {
    rows::fixture(Configuration::RV64I.with(Addon::M), mode).unwrap()
}

fn admit(policy: DescriptorPolicy, bytes: &[u8]) -> Result<DescriptorDigest, AdmissionError> {
    policy.admit(bytes).map(|admitted| *admitted.digest())
}

// keep: (e) admission refuses over-length bytes before decoding, and non-canonical and unknown-suite bytes
#[test]
fn admit_refuses_malformed_descriptor_bytes() {
    let bytes = fixture(1).encode();
    // A valid schema with a wrong epoch: the decoder alone would report the epoch first.
    let mut oversized = bytes.clone();
    oversized[2] ^= 1;
    oversized.resize(MAX_DESCRIPTOR_BYTES + 1, 0);
    let trailing = [bytes.as_slice(), &[0]].concat();
    let mut scope = bytes.clone();
    *scope.last_mut().unwrap() = 1;
    let mut suite = bytes;
    suite[6] ^= 2;
    for (bytes, error) in [
        (oversized, DomainError::DescriptorLength),
        (trailing, DomainError::TrailingBytes),
        (scope, DomainError::Unknown("continuation scope")),
    ] {
        let expected = Err(AdmissionError::DescriptorBytes(error));
        assert_eq!(admit(RELEASE, &bytes), expected);
    }
    assert_eq!(
        admit(RELEASE, &suite),
        Err(AdmissionError::Descriptor(DomainError::Unknown(
            "hash suite"
        )))
    );
}

// keep: (e) a retired tag cannot prefix the epoch
#[test]
fn retired_tags_are_not_descriptor_fields() {
    let row = fixture(2);
    for tag in [0, 1, 2, 3, 12, 13, 14, 15] {
        let mut bytes = row.encode();
        bytes.insert(2, tag);
        assert!(matches!(
            admit(RELEASE, &bytes),
            Err(AdmissionError::DescriptorBytes(_))
        ));
    }
}

// keep: (e) only test tooling can bypass coverage and it still checks parameters
#[test]
fn certificate_checks_the_whole_domain() {
    let mut fields = fixture(1).fields().clone();
    fields.caps.tiles -= 1;
    assert_eq!(admit(RELEASE, &fields.encode()), Ok(fields.digest()));
    fields.sizes.ram_bits |= 1 << 31;
    assert_eq!(
        admit(RELEASE, &fields.encode()),
        Err(AdmissionError::RouteUndefined)
    );
    assert_eq!(admit(UNLISTED, &fields.encode()), Ok(fields.digest()));
    fields.caps.tiles = MAX_COMPILATION_TILES + 1;
    for policy in [RELEASE, UNLISTED] {
        assert_eq!(
            admit(policy, &fields.encode()),
            Err(AdmissionError::Descriptor(DomainError::Restriction(
                "tiles"
            )))
        );
    }
}

// keep: (e) Advised descriptors need a certified profile or an experimental cap within the hard limit
#[test]
fn admit_requires_certified_or_capped_continuation() {
    let advised = rows::continuation_advice_benchmark(RV64IM_ZICCLSM_XKECCAK).unwrap();
    let block = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
    let experimental = |chunk_cap| DescriptorPolicy {
        continuation: ContinuationPolicy::Experimental { chunk_cap },
        ..UNLISTED
    };
    let (cap, limit) = (MAX_EXECUTION_CHUNKS + 1, MAX_EXECUTION_CHUNKS);
    let exceeded = AdmissionError::ChunkCapExceeded { cap, limit };
    assert_eq!(
        RELEASE.admit_row(&advised.encode(), &[]),
        Err(AdmissionError::ContinuationNotCertified)
    );
    for (policy, row, expected) in [
        (experimental(limit), &advised, Ok(advised.digest())),
        (experimental(cap), &advised, Err(exceeded)),
        (RELEASE, &block, Ok(block.digest())),
        (TEST_CONTINUATIONS, &block, Ok(block.digest())),
    ] {
        assert_eq!(admit(policy, &row.encode()), expected, "{policy:?}");
    }
}

// keep: (e) a scope change requires its own covered route, including on the opt-in path
#[test]
fn single_advised_requires_its_own_cell() {
    for suite in HashSuite::ALL {
        for (name, row) in rows::catalogue_for_suite(suite.id()).unwrap() {
            let mut fields = row.fields().clone();
            if fields.continuation_scope == ContinuationScope::SingleAdvised {
                fields.continuation_scope = ContinuationScope::SingleOnly;
            } else {
                fields.continuation_scope = ContinuationScope::SingleAdvised;
            }
            // Only these committed domains fit a cell after the scope flip.
            let covered = fields.program_modes == 2
                && matches!(
                    (name, fields.configuration.mask()),
                    ("fixture", 1 | 2 | 16 | 18 | 19 | 25 | 51)
                        | ("benchmark", 25)
                        | ("advice-fixture", 19)
                );
            let expected = covered
                .then(|| fields.digest())
                .ok_or(AdmissionError::RouteUndefined);
            for policy in [RELEASE, TEST_CONTINUATIONS] {
                assert_eq!(
                    admit(policy, &fields.encode()),
                    expected,
                    "{name} {suite:?}"
                );
            }
        }
    }
}

// keep: (e) changing a scope cannot confer chunk roles on a SingleAdvised descriptor
#[test]
fn single_advice_has_no_chunk_roles() {
    let mut fields = fixture(2).fields().clone();
    fields.continuation_scope = ContinuationScope::SingleAdvised;
    assert!(!UNLISTED
        .admit(&fields.encode())
        .unwrap()
        .descriptor()
        .permits_chunk_roles());
}

// keep: (e) an admission resolves only the digest recomputed from its descriptor bytes
#[test]
fn descriptor_admission_refuses_a_wrong_sidecar_digest() {
    let row = fixture(1);
    let admission = Admission::admit(RELEASE, &row.encode()).unwrap();
    assert_eq!(admission.resolve_row(&row.digest()), Ok(&row));
    let refusal = Err(DomainError::NotAdmitted);
    assert_eq!(admission.resolve_row(&fixture(2).digest()), refusal);
}
