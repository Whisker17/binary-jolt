//! Bit-level constraint system for RV64I over the binary field, one cycle per
//! executed instruction.

// Layouts, bytecode rows and constraint rows are verifier inputs: the crate
// carries the lint set of the verifier's runtime crates.
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]
#![warn(
    clippy::match_same_arms,
    clippy::fn_params_excessive_bools,
    clippy::struct_excessive_bools,
    clippy::unnecessary_wraps
)]

pub mod bytecode;
pub mod codec;
pub mod configuration;
pub mod cycle;
pub mod decode;
pub mod device_trace;
pub mod family;
pub mod integer;
pub mod keccak;
pub mod lanes;
pub mod layout;
pub mod lift;
pub mod mirror;
pub mod recipe;
pub mod records;
mod route;
pub mod rows;
pub mod straddle;
pub mod trace_exponent;
pub mod variant;
pub mod word_mask;
pub mod words;

/// The largest exponent of a Binary Jolt execution trace.
pub const LOG_T_MAX: u8 = 31;

pub use binary_jolt_isa::KeccakCall;
pub use bytecode::PortBytecode;
pub use bytecode::{
    Bytecode, BytecodeColumn, BytecodeError, BytecodeRow, BytecodeRowError, Grid, LaneTag,
    LoweringError, LoweringInstruction, MemoryCall, MemoryFamily, Mode, Stride, BYTECODE_ROW_BITS,
    INSTRUCTION_BYTES,
};
pub use codec::PortCodec;
pub use codec::{Codec, CodecError, STATIC_LANES};
pub use configuration::PortFixture;
pub use configuration::{Addon, Configuration};
pub use cycle::{padded_len, BitsBuilder, CycleError, CycleFacts, WitnessError};
pub use decode::{
    eval, load_form, load_form_for, shift_form, store_form, store_form_for, straddle_form, Form,
    FormError, Line, Rails, ShortForm, Source, Sources, Term, TermError, Wire, BRANCH_FORM,
};
pub use family::catalogue::{FamilyKind, FamilySpec, RecordDeclaration, FAMILIES};
pub use keccak::{
    KeccakCallExt, KeccakDirection, KeccakInputForm, KeccakPort, KeccakPortDescriptor,
};
pub use layout::{
    balanced_widths, chunk_counts, width_columns, BitsRow, Chunk, ChunkError, DirectColumns,
    Layout, LayoutError, FIXED_COLUMNS, LOG_ROW_WORDS, LOG_SHEET_COLUMNS, MAX_CHUNKS,
    MAX_CHUNK_BITS, MAX_EXECUTION_CHUNK_BITS, MAX_LOG_K_BYTECODE, MAX_LOG_K_RAM, MAX_LOG_SHEETS,
    MIN_LOG_K_RAM, ROW_WORDS, SHEET_COLUMNS, WORD_BYTES,
};
pub use lift::{
    fill_interleaved_subset_sums, fill_subset_sums, fill_subset_sums_with, subset_sum_table,
    BitLinearMap, NibbleLinearMap,
};
pub use mirror::{mirror_pair, mirror_residual, mirror_target, DigitZero, MirrorError};
pub use route::RouteEntry;
pub use rows::{
    lane_entry, routed_columns, theta_power, LaneEntry, LaneFailure, LaneForm, LaneValues,
    LANE_COMPONENTS, LANE_RESIDUAL_COMPONENTS, LANE_ROWS, LANE_ROW_VARIABLES,
};
pub use trace_exponent::{TraceExponent, TraceExponentError};
pub use variant::{
    Access, AccessKind, BranchCondition, KeyKind, KindSelector, Shift, ShiftKind, Variant,
};
pub use words::{column, BaseWords, LaneBlock, LaneWitness, Words};
