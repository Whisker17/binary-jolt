use std::fmt::Write;

use binary_jolt_isa::BigintFlavour;
use num_bigint::BigUint;

use super::super::literal;

#[expect(clippy::unwrap_used, reason = "writing into a String cannot fail")]
pub(super) fn write_segment_bigint(output: &mut String) {
    output
        .push_str("static const struct { uint64_t value[4], reciprocal[5]; } segment_moduli[]={\n");
    let radix_squared = BigUint::from(1_u8) << (2 * BigintFlavour::WORDS * u64::BITS as usize);
    for flavour in BigintFlavour::all().filter(|flavour| !flavour.is_inverse()) {
        let modulus = flavour.modulus();
        let bytes: Vec<_> = modulus.into_iter().flat_map(u64::to_le_bytes).collect();
        let mut reciprocal = (&radix_squared / BigUint::from_bytes_le(&bytes)).to_u64_digits();
        reciprocal.resize(BigintFlavour::WORDS + 1, 0);
        let literal_words = |words: &[u64]| {
            words
                .iter()
                .copied()
                .map(literal)
                .collect::<Vec<_>>()
                .join(",")
        };
        writeln!(
            output,
            "[{}]={{{{{}}},{{{}}}}},",
            flavour.prime_slot(),
            literal_words(&modulus),
            literal_words(&reciprocal),
        )
        .unwrap();
    }
    output.push_str("};\n");
    output.push_str(include_str!("bigint.h"));
}
