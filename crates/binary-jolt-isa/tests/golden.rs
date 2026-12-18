//! Regenerate the committed decoder digests from the repository root with
//! `BINARY_JOLT_WRITE_DECODE_DIGESTS=1 cargo nextest run -p binary-jolt-isa --test golden -E 'test(=committed_elf_decode_digests)'`.

#![cfg(feature = "image")]
#![expect(clippy::unwrap_used, reason = "fixture failures must fail the test")]

#[path = "support/decode.rs"]
mod decode;

use binary_jolt_isa::decode_instruction;
use decode::support::{elf_paths, profile, repository, BITS};
use jolt_riscv::SourceInstructionKind;
use std::fs;

// keep: (b) an Inline kind and dense index exist whenever the profile admits a vendor word.
#[test]
fn inline_kind_query_agrees_with_word_admission() {
    let vendor_words = [
        0x0a00_1033, // clmul
        0xc000_000b, // fmul128
        0xc200_000b, // KeccakF
        0xc400_000b, // Xbigint
    ];
    let inline = SourceInstructionKind::Inline;
    for bits in BITS {
        let profile = profile(bits);
        let admits_inline = vendor_words.into_iter().any(|word| {
            decode_instruction(word, 0x100, false, &profile)
                .is_ok_and(|instruction| instruction.kind() == inline)
        });
        assert_eq!(
            profile.supports_source(inline),
            admits_inline,
            "{profile:?}"
        );
        assert_eq!(
            profile.source_dense_index(inline).is_some(),
            admits_inline,
            "{profile:?}"
        );
    }
}

// keep: (d) freeze every committed ELF's decoded rows, memory, metadata and errors.
#[test]
#[expect(
    clippy::print_stdout,
    reason = "report parity case counts to the refactor harness"
)]
fn committed_elf_decode_digests() {
    let root = repository();
    let write = std::env::var("BINARY_JOLT_WRITE_DECODE_DIGESTS").as_deref() == Ok("1");
    let paths = match std::env::var("BINARY_JOLT_DECODE_ELF_PATHS") {
        Ok(inventory) if write => inventory.lines().map(str::to_owned).collect(),
        _ => elf_paths(),
    };
    let actual: String = paths
        .iter()
        .map(|path| decode::digest(&root, path))
        .collect();

    if write {
        let output = root.join("crates/binary-jolt-isa/tests/fixtures/decode_digests.txt");
        fs::write(output, actual).unwrap();
        return;
    }

    let expected = include_str!("fixtures/decode_digests.txt");
    assert_eq!(actual.lines().count(), expected.lines().count());
    for (line, frozen) in actual.lines().zip(expected.lines()) {
        assert_eq!(line, frozen);
    }
    println!(
        "{} ELF/profile/mode digests matched",
        actual.lines().count()
    );
}
