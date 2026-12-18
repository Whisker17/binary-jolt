//! Admission of a proof header, its pinned recipe, and the body it authenticates.
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_verifier::{
    admission::descriptor::{envelope::REGISTERED_PREFIX_BYTES, DomainError},
    advice::AdvicePolicy,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::PREFIX_BYTES,
    program::ProgramMode,
    proof::{admit_integer, write_header},
    statement::{CheckedInputs, PinnedIntegerRecipe, PinnedIntegerShape},
    verifier::{verify, ByteAdmission},
};

use super::support::{guest::single_mul, integer, request, roundtrip};
use crate::record_block::RecordBlock;

// keep: (e) the pinned recipe binds the integer counts and descriptor
#[test]
fn prepared_integer_context_rejects_foreign_counts_and_typed_mutations() {
    let prepared = single_mul(ProgramMode::Committed);
    let (wire, log) = roundtrip(&prepared);
    let preprocessing = prepared.preprocessing.verifier();
    let statement = &prepared.statement;
    let decoded =
        admit_integer(&wire, preprocessing, statement, AdvicePolicy::Forbid, None).unwrap();
    let header = decoded.header();
    let empty = CheckedInputs::of_integer_header(
        preprocessing,
        statement,
        header.log_T(),
        header.log_K_ram(),
        header.exponents(),
        header.final_pc(),
        &[0; 13],
    )
    .unwrap();
    assert!(empty.integer_context().unwrap().prepared().plan().is_none());
    let mut counts = *header.counts().unwrap();
    counts.integer_counts = [0; 13];
    let mut foreign = Vec::new();
    write_header(&empty, None, &counts, |_, _, bytes| {
        foreign.extend_from_slice(bytes);
    })
    .unwrap();
    foreign.extend_from_slice(&wire[header.body_offset()..]);
    assert!(integer(&prepared, &foreign).is_err());
    let mut began_verification = false;
    verify(
        request(&prepared, &wire, ByteAdmission::Integer).on_decoded(|| began_verification = true),
    )
    .unwrap();
    assert!(began_verification);

    let mut began_verification = false;
    verify(
        request(
            &prepared,
            &wire,
            ByteAdmission::PinnedInteger(decoded.pinned_recipe().unwrap()),
        )
        .on_decoded(|| began_verification = true),
    )
    .unwrap();
    assert!(began_verification);

    let recipe = decoded.pinned_recipe().unwrap();
    let shape = recipe.shape();
    assert!(shape.matches_single_envelope(preprocessing.admission(), &wire, statement));
    let mut unknown = shape.descriptor;
    unknown[0] ^= 1;
    let retired_advice =
        hex::decode("3e1aee2a425115a6228b5af853bf15dd4cfafb72dd431fdf9153ecf2806e6436")
            .unwrap()
            .try_into()
            .unwrap();
    for (changed, registration) in [
        (
            PinnedIntegerShape {
                descriptor: unknown,
                ..shape
            },
            true,
        ),
        (
            PinnedIntegerShape {
                descriptor: retired_advice,
                ..shape
            },
            true,
        ),
        (
            PinnedIntegerShape {
                version: 4,
                ..shape
            },
            false,
        ),
        (
            PinnedIntegerShape {
                version: 5,
                ..shape
            },
            false,
        ),
    ] {
        assert!(!changed.matches_envelope(preprocessing.admission(), &wire, statement));
        let error = verify(
            request(
                &prepared,
                &wire[..=REGISTERED_PREFIX_BYTES],
                ByteAdmission::PinnedInteger(
                    PinnedIntegerRecipe::from_image(changed, None, None).unwrap(),
                ),
            )
            .on_decoded(|| panic!("an unadmitted recipe reached verification")),
        )
        .unwrap_err();
        let expected = if registration {
            DomainError::Context("pinned registration")
        } else {
            DomainError::NotAdmitted
        };
        assert!(matches!(
            error,
            BinaryJoltVerifierError::ProofDecode(ProofDecodeError::Descriptor(actual))
                if actual == expected
        ));
    }

    let mut foreign_population = wire.clone();
    let block = RecordBlock::read(&wire, REGISTERED_PREFIX_BYTES + 2, header.records());
    let id = 6 + MOpcode::MUL as u8;
    let field = block.count(id).unwrap();
    foreign_population[block.capacity(id).unwrap()].copy_from_slice(&3_u32.to_le_bytes());
    assert_eq!(&wire[field.clone()], &1_u32.to_le_bytes());
    foreign_population[field].copy_from_slice(&3_u32.to_le_bytes());
    let mut began_verification = false;
    assert!(matches!(
        verify(
            request(
                &prepared,
                &foreign_population,
                ByteAdmission::PinnedInteger(decoded.pinned_recipe().unwrap())
            )
            .on_decoded(|| began_verification = true)
        ),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::ProofShape
        ))
    ));
    assert!(!began_verification);

    let body = header.body_offset();
    // The verifier must admit the header before reading any opening.
    for (cut, admitted) in [(body - 1, false), (wire.len() - 1, true)] {
        let mut began_verification = false;
        let truncated = verify(
            request(&prepared, &wire[..cut], ByteAdmission::Integer)
                .on_decoded(|| began_verification = true),
        );
        assert!(matches!(
            truncated,
            Err(BinaryJoltVerifierError::Wire { at, error: ProofDecodeError::Truncated })
                if at <= cut && (at >= body) == admitted
        ));
        assert_eq!(began_verification, admitted);
    }

    let mut foreign_wire = wire.clone();
    foreign_wire[PREFIX_BYTES..REGISTERED_PREFIX_BYTES].fill(0xff);
    assert!(matches!(
        integer(&prepared, &foreign_wire),
        Err(BinaryJoltVerifierError::ProofDecode(
            ProofDecodeError::Descriptor(DomainError::Context("header registration"))
        ))
    ));

    assert!(integer(&prepared, &foreign_population).is_err());
    for entry in [
        log.iter()
            .find(|item| item.label == "integer.piop.claims")
            .unwrap(),
        log.iter()
            .find(|item| item.label == "router.slots" && item.kind == "exit")
            .unwrap(),
    ] {
        let mut mutated_wire = wire.clone();
        mutated_wire[entry.range.start] ^= 1;
        let mut began_verification = false;
        assert!(verify(
            request(&prepared, &mutated_wire, ByteAdmission::Integer)
                .on_decoded(|| began_verification = true)
        )
        .is_err());
        assert!(began_verification);
    }
}
