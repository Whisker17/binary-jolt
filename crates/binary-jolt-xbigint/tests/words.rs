//! The source words against the Xbigint call encoding in
//! `docs/book/src/guide/guests.md`, "Precompile calls".
#![expect(clippy::unwrap_used, reason = "assigned words")]

use binary_jolt_xbigint::BigintFlavour;

const WORDS: [u32; 10] = [
    0xc400_000b,
    0xc400_100b,
    0xc400_200b,
    0xc400_300b,
    0xc400_400b,
    0xc400_500b,
    0xc400_600b,
    0xc400_700b,
    0xc600_000b,
    0xc600_100b,
];

#[test]
fn words_follow_the_assignment_table() {
    assert!(BigintFlavour::all().map(BigintFlavour::word).eq(WORDS));
    for (index, word) in WORDS.into_iter().enumerate() {
        let flavour = BigintFlavour::from_word(word).unwrap();
        assert_eq!(usize::from(flavour.index()), index);
        assert_eq!(flavour.prime_slot(), index / 2);
        assert_eq!(flavour.is_inverse(), index % 2 == 1);
    }
}
