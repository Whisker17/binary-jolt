//! Binary Jolt's source instruction profiles and ELF decoding.
//!
//! With the `image` feature, `decode_instruction` emits `Inline` rows for
//! `clmul`, `clmulr`, and `clmulh` (funct7 5, funct3 1–3) under Zbc. The
//! upstream decoder rejects these encodings. Every Binary Jolt profile admits
//! the exact `jolt.success` word (`0x0000305B`) and rejects all other
//! `JoltCustom` words.
//!
//! For custom-0, `decode_instruction` requires exact Keccak and Xbigint words
//! and reserves funct7 values `0x62..=0x6f` outside the assigned Xbigint slots.
//! It rejects unknown custom-0 words when Xkeccak is enabled without
//! `JoltInline`. Binary Jolt profiles exclude `JoltInline`. Upstream classifies
//! custom-0 and custom-1 words as `Inline` before checking the profile.
//!
//! `decode_elf_with_mode` ignores ELF mapping symbols. `DecodeMode::DataHoles`
//! omits aligned words that fail instruction decoding and retains their `.text`
//! bytes in `memory_init`. The upstream ELF decoder reads mapping symbols and
//! uses a strict sweep. For a compressed profile, `DataHoles` returns
//! `ProgramError::MalformedImage("decode mode unsupported by profile")`
//! before parsing the ELF.
//!
//! `decode_elf_with_mode` rejects writable sections that share a doubleword with
//! a decoded instruction. Upstream checks the entire code interval.
//! `admit_advice_elf` checks writable sections against the advised execution's
//! protected RAM mask, including holes in the code interval. Upstream has no
//! advice-ELF admission.

#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

#[cfg(feature = "image")]
mod advice;
mod binary_multiply;
#[cfg(feature = "image")]
mod decode;
#[cfg(feature = "image")]
mod elf;
mod grid;
pub mod keccak;
#[cfg(feature = "image")]
mod layout;
mod legacy_binary_jolt;
mod profile;
mod source_error;
mod source_row;

use jolt_riscv::SourceInlineKey;

#[cfg(feature = "image")]
pub use advice::{admit_advice_elf, AdmittedAdviceElf};
/// Binary Jolt's Xbigint encodings; `binary-jolt-xbigint` is the dependency-free catalogue guests share.
pub use binary_jolt_xbigint::{BigintFlavour, BigintOperation, BigintPort};
pub use binary_multiply::{carryless_product, gf128_product, BinaryMultiply};
#[cfg(feature = "image")]
pub use decode::decode_instruction;
#[cfg(feature = "image")]
pub use elf::{
    decode_elf, decode_elf_instructions_with_mode, decode_elf_with_mode,
    decode_elf_words_with_mode, DecodeMode, ImageWords,
};
pub use grid::{Stride, INSTRUCTION_BYTES};
#[cfg(feature = "image")]
pub use jolt_program::ProgramError;
pub use keccak::KeccakCall;
#[cfg(feature = "image")]
pub use layout::{
    DeviceWithLayout, LayoutReserveError, LayoutWithReserve, IO_GAP_RESERVE_BYTES,
    SYSTEM_PAGE_BYTES,
};
pub use legacy_binary_jolt::LegacyBinaryJoltProfile;
pub use profile::{BinaryJoltExtension, Profile};
#[cfg(feature = "image")]
pub use source_error::SourceExecutionError;
pub use source_error::SourceTraceError;
pub use source_row::{SecondWord, SourceTraceRow};

/// The Xbigint flavour whose word has these fields and zero registers.
#[inline]
pub const fn bigint_from_key(key: SourceInlineKey) -> Option<BigintFlavour> {
    if key.opcode > 0x7f || key.funct3 > 0x7 || key.funct7 > 0x7f {
        return None;
    }
    BigintFlavour::from_word(
        key.opcode as u32 | ((key.funct3 as u32) << 12) | ((key.funct7 as u32) << 25),
    )
}

mod ports;
pub use ports::{
    CallPort, GfPairWords, PortAccess, PortCall, PortCounts, PortCycle, PortWords, RecordWords,
};
mod port_fixture;
pub use port_fixture::PortFixture;
