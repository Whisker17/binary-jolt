use super::{
    read_prefix, write_prefix, DescriptorDigest, DomainError, ProofDecodeError, ProofKind,
};
use crate::format::FormatError;

// keep: (d) a proof kind fixes whether the registration digest must follow its prefix
#[test]
fn registration_prefix_rejects_contradictory_kind_and_digest() {
    let digest = DescriptorDigest([0; 32]);
    for (kind, registration) in [
        (ProofKind::RegisteredNative, None),
        (ProofKind::Integer, None),
        (ProofKind::Bigint, None),
        (ProofKind::Advised, Some(digest)),
    ] {
        let mut bytes = Vec::new();
        assert_eq!(
            write_prefix(&mut bytes, registration, kind),
            Err(FormatError::UnsupportedPolicy.into())
        );
        assert_eq!(bytes.as_slice(), b"");
        kind.write(&mut bytes);
        if registration.is_some() {
            bytes.extend(digest.0);
        }
        assert_eq!(
            read_prefix(&bytes, registration, kind),
            Err(FormatError::UnsupportedPolicy.into())
        );
    }
}

// keep: (e) rejects an integer header whose registration digest differs from the expected digest
#[test]
fn integer_prefix_rejects_a_different_registration_digest() {
    let digest = DescriptorDigest([1; 32]);
    let mut other = Vec::new();
    ProofKind::Integer.write(&mut other);
    other.extend([0; 32]);
    assert_eq!(
        read_prefix(&other, Some(digest), ProofKind::Integer),
        Err(ProofDecodeError::Descriptor(DomainError::Context(
            "header registration"
        )))
    );
}
