import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Run.State
import BinaryJoltQed.Verifier.Decode
import BinaryJoltQed.Verifier.Program.Digest

/-!
# The statement, the trusted program and the verifier's errors

Rust's `verify` takes trusted preprocessing beside its `Statement`
(`crates/binary-jolt-verifier/src/verifier/entry.rs::verify`). Lean's `Statement` holds both: the
trusted public program and the public device (memory layout, inputs, outputs and panic bit).
The entry PC belongs to the trusted program. The program is a `TrustedProgram`: the bytecode rows as
arrays, the sparse image, the digest, and proofs of the checks of `TrustedProgram.ofRows`, among
them `RowsEncoded`, `Run.SourceRows`, a valid row 0 and `PcRangeFits`. `VerifierError` is a
`DecodeError`, an `AdmissionError` (the public native header errors, in Rust's order, and Lean's
additional admission checks) or a `PayloadError`, and `ProgramError` holds the rejections of `ofRows`.
Paths are under `crates/binary-jolt-verifier/src/` unless they say otherwise.

- `TrustedProgram`: the public program's bytecode rows as field arrays (`BytecodeRows`), its
  metadata words and digest, and its sparse canonical image, with proofs that the rows satisfy
  the spec's packed-row identities (`Protocol.RowsEncoded`), that every valid row is the row of
  a source instruction (`Run.SourceRows`), that row 0 is valid, and that the PC range fits
  (`Tables.PublicRows.PcRangeFits`). `Verifier/Admit.lean` builds it with
  `TrustedProgram.ofRows`, which checks all four.
- `Statement`: the program, the memory layout, the inputs, the outputs and the panic bit.
  The proof header carries `log_T`, `log_K_ram` and the final PC.
- `VerifierError`: a decoding error (`DecodeError`), an admission error (`AdmissionError`,
  including Rust's native `BinaryJoltVerifierError` variants),
  or a message-builder error (`PayloadError`). Later stages add their own cases.
  `ProgramError` holds the rejections of `TrustedProgram.ofRows`.
-/

namespace BinaryJoltQed.Verifier

open Exec Protocol Tables Transcript Decode

/-! ## Errors -/

/-- Rust `MemoryLayoutError` (`common/src/jolt_device.rs::MemoryLayoutError`), without payloads.
Lean's memory layout always has a program size, so `MissingProgramSize` does not occur. -/
inductive MemoryLayoutError where
  /-- `ZeroAddress`: a remapped address is zero. -/
  | zeroAddress
  /-- `AddressBelowLowest`: a remapped address lies below the lowest address. -/
  | addressBelowLowest
  /-- `SizeOverflow`: a size or end overflows `u64`. -/
  | sizeOverflow
  /-- `InvalidTrustedAdviceSize`: neither zero nor a power of two. -/
  | invalidTrustedAdviceSize
  /-- `InvalidUntrustedAdviceSize`: neither zero nor a power of two. -/
  | invalidUntrustedAdviceSize
  /-- `IoRegionTooLarge`: the padded I/O region reaches the zero address. -/
  | ioRegionTooLarge
  /-- `HeapEndTooHigh`: `heap_end > u64::MAX - 7`. -/
  | heapEndTooHigh
  /-- `HeapBelowLowest`: `heap_end` lies below the lowest address. -/
  | heapBelowLowest
  /-- `RamDomainTooLarge`: the RAM word count has no power of two in `usize`. -/
  | ramDomainTooLarge
  /-- `RamAddressSpaceOverflow`: the maximum RAM domain passes $2^{64}$. -/
  | ramAddressSpaceOverflow
  /-- `HeapEndUnaligned`: `heap_end` is not doubleword aligned. -/
  | heapEndUnaligned
  /-- `IoTooLong`: inputs or outputs exceed their segment. -/
  | ioTooLong
  /-- `IoSegmentMisplaced`: the I/O segments are not contiguous, aligned and sized. -/
  | ioSegmentMisplaced
  deriving DecidableEq, Repr

/-- Rust `LayoutError` (`crates/binary-jolt-arith/src/layout.rs::LayoutError`) as admission reaches
it, without payloads. `RamRangeOverflow` is reported as `AdmissionError.ramRangeOverflow`, as
`check_layout` maps it (`crates/binary-jolt-verifier/src/statement.rs::check_layout`).
`chunk_counts` keeps only chunk counts whose indicators fit one sheet after the fixed columns
(`layout.rs::chunk_count_candidates`), so `from_widths` (`layout.rs::from_widths`) accepts its
widths and `BitsRowOverflow` and the other `from_widths` errors do not occur on this path. -/
inductive LayoutError where
  /-- `LogSizeOutOfRange`: `log_K_bytecode` outside `1..=28`. -/
  | logSizeOutOfRange
  /-- `RamExponentTooLarge`: `log_K_ram > 32`. -/
  | ramExponentTooLarge
  /-- `LowestAddressNotAligned`: the lowest address is not a multiple of 8. -/
  | lowestAddressNotAligned
  /-- `NoChunkLayout`: no chunk counts fit one sheet. -/
  | noChunkLayout
  deriving DecidableEq, Repr

/-- On the public native path, `CheckedInputs::of_header_with_registration` checks the
header geometry and public memory before packing the public I/O. Lean reports the corresponding
`BinaryJoltVerifierError` variants in the same order, drops their payloads and adds `layoutFacts`
(`crates/binary-jolt-verifier/src/statement/registration/native.rs::of_header_with_registration`,
`crates/binary-jolt-verifier/src/statement.rs::check_header_geometry`,
`crates/binary-jolt-verifier/src/statement.rs::check_finish`,
`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError`).
`RowExponentTooLarge` (`check_row_exponent`, `statement.rs::check_row_exponent`) does not occur: the
layout has one sheet. The row exponent is then `log_T`, already at most `LOG_T_MAX` $=31$
(`statement.rs::LOG_T_MAX`). Rust also rejects, in `memory.read`, a layout whose advice regions or
protected words `RamProtection::draw` rejects
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`); Lean
rejects those statements at admission (`protectionLayout`, `adviceRegion`). -/
inductive AdmissionError where
  /-- `TraceExponentZero`. -/
  | traceExponentZero
  /-- `TraceExponentTooLarge`: `log_T > LOG_T_MAX = 31`. Rust's proof holds `log_T` as a
  `TraceExponent` (`crates/binary-jolt-arith/src/trace_exponent.rs::TraceExponent`), which rejects
  it on construction. -/
  | traceExponentTooLarge
  /-- The trace exponent lies outside the registered RV64I fixture's trace mask.
  `crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent` -/
  | traceOutsideRegistration
  /-- `RamExponentTooSmall`: `log_K_ram < 5`. -/
  | ramExponentTooSmall
  /-- `Layout`. -/
  | layout (e : LayoutError)
  /-- `RamRangeOverflow`: the RAM range passes $2^{64}$. -/
  | ramRangeOverflow
  /-- Not Rust's: the chunk widths fail a property that `EvalContext` and `Exec` assume
  (`LayoutFacts`, `Verifier/Admit.lean`). `Tests/Verifier/Admit.lean` checks that no exponent
  pair of the domain reaches it. -/
  | layoutFacts
  /-- `MemoryLayout`: the canonical layout of the statement's sizes does not exist. -/
  | memoryLayout (e : MemoryLayoutError)
  /-- `NonCanonicalMemoryLayout`: the statement's layout is not the canonical one. -/
  | nonCanonicalMemoryLayout
  /-- `LowestAddressMismatch`: the layout's lowest address is not the program's. -/
  | lowestAddressMismatch
  /-- `RamBound`: `compute_max_ram_k` fails (`RamDomainError`, which renames three of the
  layout errors). -/
  | ramBound (e : MemoryLayoutError)
  /-- `RamTooLarge`: `log_K_ram` exceeds the layout's maximum RAM exponent. -/
  | ramTooLarge
  /-- `InputsTooLong`. -/
  | inputsTooLong
  /-- `OutputsTooLong`. -/
  | outputsTooLong
  /-- `PublicIo`: the RAM start or the I/O segments do not remap. -/
  | publicIo (e : MemoryLayoutError)
  /-- `IoRangeTooLarge`: the I/O mask ends past $2^{\mathrm{log\_K\_ram}}$. -/
  | ioRangeTooLarge
  /-- `ImageInsideIo`: the image starts below the RAM start's word. -/
  | imageInsideIo
  /-- `ImageOutsideRam`: the image region ends past $2^{\mathrm{log\_K\_ram}}$. -/
  | imageOutsideRam
  /-- `CodeOutsideRam`: the code's words end past $2^{\mathrm{log\_K\_ram}}$, or the PC base
  lies below the lowest address
  (`crates/binary-jolt-verifier/src/statement/code_end.rs::code_ram_end`). -/
  | codeOutsideRam
  /-- `FinalPcMisaligned`. -/
  | finalPcMisaligned
  /-- `FinalPcBelowBase`. -/
  | finalPcBelowBase
  /-- `FinalPcPastRange`. -/
  | finalPcPastRange
  /-- `MemoryLayout`, raised in `memory.read` by `RamProtection::draw`: an advice start does not
  remap, or `ProtectedWords::new` (`common/src/protected_words.rs::ProtectedWords::new`) rejects
  the layout. Lean checks it at admission. -/
  | protectionLayout (e : MemoryLayoutError)
  /-- `Advice(AdviceError::Region)`, raised in `memory.read` by `RamProtection::draw`: an advice
  region with a nonzero capacity is not aligned to its capacity
  (`crates/binary-jolt-verifier/src/advice/mod.rs::aligned_capacity_words`) or ends past the
  $2^{\mathrm{log\_K\_ram}}$ words. Lean checks it at admission. -/
  | adviceRegion
  deriving DecidableEq, Repr

/-- The verifier's errors so far: decoding, admission and message building. -/
inductive VerifierError where
  /-- `ProofDecode`: the proof bytes do not decode. -/
  | decode (e : DecodeError)
  /-- A statement or header that admission rejects. -/
  | admission (e : AdmissionError)
  /-- `Transcript`: a message builder rejects a value. -/
  | payload (e : PayloadError)
  deriving Repr

/-- The rejections of `TrustedProgram.ofRows`: Rust's `BytecodeError` variants of lowering a
public program (`PublicProgram::lower`, `crates/binary-jolt-verifier/src/program.rs::lower`) and
its `ProgramError` and `KeyError` variants of `describe` (`program.rs::image_bounds`,
`program.rs::describe`, `crates/binary-jolt-verifier/src/error.rs::KeyError`,
`crates/binary-jolt-verifier/src/error.rs::ProgramError`) that a public `RV64I` program can reach,
and the Lean-only `rowCount`, `firstRowInvalid` and `encoding`. Paths of lowering are under
`crates/binary-jolt-arith/src/bytecode/`. -/
inductive ProgramError where
  /-- `LayoutError::LogSizeOutOfRange` for `log_K_bytecode`
  (`crates/binary-jolt-arith/src/layout.rs::check_domain`): the bytecode exponent lies outside
  `1..=28`, the bound `max_log_bytecode`
  (`crates/binary-jolt-arith/src/configuration.rs::max_log_bytecode`). Rust checks it when it builds
  the `Layout` that lowering takes, and again in `Bytecode::capacity`
  (`crates/binary-jolt-arith/src/bytecode/table.rs::capacity`). -/
  | bytecodeExponent
  /-- Not Rust's: a row array does not have `2^logKBytecode` entries. -/
  | rowCount
  /-- `BytecodeError::Row` (`crates/binary-jolt-arith/src/bytecode/table.rs::Row`), the errors of
  `BytecodeRow::from_source` (`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`): the
  valid row `row` is not the row of any source instruction with an even offset (`Run.SourceRows`).
  Rust's three row errors, a register out of range, a missing operand and an immediate out of range
  (which includes an odd branch or jump offset), all give this one: a row does not say which source
  operand was wrong. -/
  | sourceRow (row : Nat)
  /-- `BytecodeError::EmptyProgram` (`crates/binary-jolt-arith/src/bytecode/table.rs::EmptyProgram`,
  raised at `crates/binary-jolt-arith/src/bytecode/lower.rs::place`): no row is valid. -/
  | emptyProgram
  /-- Not Rust's: row 0 is invalid while a later row is valid. Rust sorts the valid rows by PC,
  takes `pc_base` as the lowest valid PC and places that row at index 0
  (`crates/binary-jolt-arith/src/bytecode/lower.rs::place`), so its row 0 is always valid. -/
  | firstRowInvalid
  /-- `ImageOrder`: image indices not strictly increasing. -/
  | imageOrder
  /-- `ImageZero`: an image word is zero. -/
  | imageZero
  /-- `ImageAddressOverflow`: an image word's byte address reaches $2^{64}$. -/
  | imageAddressOverflow
  /-- `ImageStart`: the image is empty and the lowest address lies above the RAM start. -/
  | imageStart
  /-- `KeyError::BytecodeDimension`: `log_K_bytecode` outside `1..=28`. -/
  | bytecodeDimension
  /-- `KeyError::ImageDimension`: the image region exponent exceeds 26. -/
  | imageDimension
  /-- `BytecodeError::PcNotMultipleOfFour`
  (`crates/binary-jolt-arith/src/bytecode/lower.rs::lower`): a valid row's PC, so the PC base, is
  not 4-aligned. The same error covers an unaligned entry PC (`KeyError::PcAlignment`,
  `crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::validate_words`). -/
  | pcAlignment
  /-- `ApertureError::BaseOverflow`
  (`crates/binary-jolt-arith/src/bytecode/table.rs::check_aperture`, from `Bytecode::check_aperture`
  during placement, `crates/binary-jolt-arith/src/bytecode/lower.rs::place`): the $2^b$ rows pass
  $2^{64}$. -/
  | baseOverflow
  /-- Not Rust's: the rows fail `RowsEncoded` (`rowsEncodedCheck`). -/
  | encoding
  deriving DecidableEq, Repr

/-! ## The trusted program -/

/-- The public bytecode rows as field arrays, the bytecode part of `Exec.PublicData`: plain
words and selector masks by row. -/
structure BytecodeRows where
  /-- `Imm` by row. -/
  imm : Array UInt64
  /-- `PCImm` by row. -/
  pcImm : Array UInt64
  /-- The `Variant` mask (64 bits) by row. -/
  variant : Array UInt64
  /-- The `ShiftKind` mask (8 bits) by row. -/
  shiftKind : Array UInt64
  /-- The `AccessKind` mask (16 bits) by row. -/
  accessKind : Array UInt64
  /-- The `KeyKind` mask (8 bits) by row. -/
  keyKind : Array UInt64
  /-- The `Rs1Ra` mask (32 bits) by row. -/
  rs1Ra : Array UInt64
  /-- The `Rs2Ra` mask (32 bits) by row. -/
  rs2Ra : Array UInt64
  /-- The `RdWa` mask (32 bits) by row. -/
  rdWa : Array UInt64
  /-- Bit 0 `Branch`, bit 1 `Store`, bit 2 `Valid`, by row. -/
  flags : Array UInt8

/-- Every array has `2^b` rows. -/
def BytecodeRows.Sized (r : BytecodeRows) (b : Nat) : Prop :=
  r.imm.size = 2 ^ b ∧ r.pcImm.size = 2 ^ b ∧ r.variant.size = 2 ^ b ∧
    r.shiftKind.size = 2 ^ b ∧ r.accessKind.size = 2 ^ b ∧ r.keyKind.size = 2 ^ b ∧
    r.rs1Ra.size = 2 ^ b ∧ r.rs2Ra.size = 2 ^ b ∧ r.rdWa.size = 2 ^ b ∧ r.flags.size = 2 ^ b

instance (r : BytecodeRows) (b : Nat) : Decidable (r.Sized b) := by
  unfold BytecodeRows.Sized; infer_instance

/-- The extent of Rust's metadata (`crates/binary-jolt-arith/src/bytecode/table.rs::extent`): one
past the highest row whose `Valid` flag is set. Lowering sets it to
$(\mathrm{pc}_{\rm last}-\mathrm{pc}_{\rm base})/4+1$ for the highest source PC
(`crates/binary-jolt-arith/src/bytecode/lower.rs::place`); every valid `RV64I` row is a source row
at that index (`TrustedProgram.source`). Cost: one pass over the $2^b$ flags. -/
def BytecodeRows.extent (r : BytecodeRows) : Nat :=
  (List.range r.flags.size).foldl
    (fun acc k => if (r.flags.getD k 0).toBitVec.getLsbD 2 then k + 1 else acc) 0

/-- The rows with RAM data: the runtime `PublicData`. Cost: $O(1)$; it shares the arrays. -/
def BytecodeRows.withRam (r : BytecodeRows) (pcBase : UInt64) (initialRam : Array UInt64)
    (io : IoMemory) (entry final : UInt64) : PublicData :=
  { pcBase, imm := r.imm, pcImm := r.pcImm, variant := r.variant, shiftKind := r.shiftKind,
    accessKind := r.accessKind, keyKind := r.keyKind, rs1Ra := r.rs1Ra, rs2Ra := r.rs2Ra,
    rdWa := r.rdWa, flags := r.flags, initialRam, io, entry, final }

/-- The rows as the spec's `PublicRows 0 b`, with no RAM: the form the program's proofs take.
The packed-row identities and the PC range read only the bytecode fields, so they transfer to
the admitted rows (`Admitted.encoded`, `Admitted.pcRange`). Cost: building it is $O(1)$, and its
reads cost what `PublicData.toRows` states, with no I/O segments. -/
def BytecodeRows.toRows (r : BytecodeRows) (pcBase : UInt64) (b : Nat) : PublicRows 0 b :=
  (r.withRam pcBase #[] default 0 0).toRows 0 b

/-- `RAM_START_ADDRESS` (`common/src/constants.rs::RAM_START_ADDRESS`). -/
def ramStart : Nat := 0x8000_0000

/-- The bit width of `n`, Rust `u128::bit_width`. -/
def bitWidth (n : Nat) : Nat := if n = 0 then 0 else Nat.log2 n + 1

/-- `image_start` of `image_bounds!` (`crates/binary-jolt-verifier/src/program.rs::image_bounds`):
the first image index, or the RAM start's word without an image. -/
def imageStartOf (lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) : Nat :=
  match image[0]? with
  | some (first, _) => first.toNat
  | none => (ramStart - lowestAddress.toNat) / 8

/-- `log_image_words` of `StaticGeometry::for_image_words`
(`crates/binary-jolt-verifier/src/commitment.rs::for_image_words`): the bit width of the image span
minus one, at least `MIN_LOG_IMAGE_WORDS` (`commitment.rs::MIN_LOG_IMAGE_WORDS`). That minimum is
`LOG_ROW_WORDS`, which is 2 because a sheet row of 256 columns holds four 64-bit words
(`crates/binary-jolt-arith/src/layout.rs::SHEET_COLUMNS`,
`crates/binary-jolt-arith/src/layout.rs::LOG_SHEET_COLUMNS`,
`crates/binary-jolt-arith/src/layout.rs::ROW_WORDS`,
`crates/binary-jolt-arith/src/layout.rs::LOG_ROW_WORDS`). -/
def logImageWordsOf (image : Array (UInt64 × UInt64)) : Nat :=
  let words := match image[0]?, image.back? with
    | some (first, _), some (last, _) => last.toNat - first.toNat + 1
    | _, _ => 0
  max (bitWidth (words - 1)) 2

/-- The image checks of `describe` (`crates/binary-jolt-verifier/src/program.rs::image_bounds`,
`crates/binary-jolt-verifier/src/program.rs::describe`): indices strictly increasing (`ImageOrder`),
words nonzero (`ImageZero`), byte addresses below $2^{64}$ (`ImageAddressOverflow`), an empty image
only at or below the RAM start (`ImageStart`), and an image region exponent of at most 26
(`ImageDimension`). `StaticGeometry::configured` maps a failed image-exponent check to
`ImageDimension`, and the check rejects an exponent above `MAX_LOG_IMAGE_WORDS = 26`
(`crates/binary-jolt-verifier/src/commitment.rs::MAX_LOG_IMAGE_WORDS`,
`crates/binary-jolt-verifier/src/commitment.rs::configured`,
`crates/binary-jolt-verifier/src/commitment.rs::check_image_words`). -/
def ImageOk (lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) : Prop :=
  image.toList.Pairwise (fun x y => x.1 < y.1) ∧ image.all (·.2 != 0) ∧
    image.all (fun e => lowestAddress.toNat + 8 * e.1.toNat < 2 ^ 64) ∧
    (image.size = 0 → lowestAddress.toNat ≤ ramStart) ∧ logImageWordsOf image ≤ 26

/-- `ImageOk` with the index order stated on adjacent entries, the form Rust's loop checks
(`crates/binary-jolt-verifier/src/program.rs::image_bounds`). Deciding it takes linear time: one
pass for the adjacent order and one for each `Array.all`. -/
def ImageScan (lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) : Prop :=
  image.toList.IsChain (fun x y => x.1 < y.1) ∧ image.all (·.2 != 0) ∧
    image.all (fun e => lowestAddress.toNat + 8 * e.1.toNat < 2 ^ 64) ∧
    (image.size = 0 → lowestAddress.toNat ≤ ramStart) ∧ logImageWordsOf image ≤ 26

instance (lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) :
    Decidable (ImageScan lowestAddress image) := by
  unfold ImageScan; infer_instance

/-- Index order on adjacent entries is index order on all pairs, since `<` is transitive. -/
theorem imageScan_iff {lowestAddress : UInt64} {image : Array (UInt64 × UInt64)} :
    ImageScan lowestAddress image ↔ ImageOk lowestAddress image := by
  have : Trans (fun x y : UInt64 × UInt64 => x.1 < y.1) (fun x y : UInt64 × UInt64 => x.1 < y.1)
      (fun x y : UInt64 × UInt64 => x.1 < y.1) := ⟨fun h₁ h₂ => UInt64.lt_trans h₁ h₂⟩
  unfold ImageScan ImageOk
  rw [List.isChain_iff_pairwise]

/-- `ImageOk` is decided by the linear-time `ImageScan`, not by comparing all pairs. -/
instance (lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) :
    Decidable (ImageOk lowestAddress image) :=
  decidable_of_iff _ imageScan_iff

-- CHECK: crates/binary-jolt-verifier/src/program.rs::PublicProgram::new derives the digest
-- from the text, image and metadata. The entry PC is the last metadata word.
/-- The digest of an unpadded public RV64I program. Preprocessing reads back the source
rows from the checked encoding and hashes them in address order. The image indices are
word offsets from the lowest RAM address.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def BytecodeRows.publicDigest (rows : BytecodeRows) (logKBytecode : Nat)
    (pcBase entryPc lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) : Vector UInt8 32 :=
  let text := ProgramDigest.nativeRows lowestAddress (rows.toRows pcBase logKBytecode)
  let program := ProgramDigest.programPreimage .rv64i lowestAddress text image
  let bytes := ProgramDigest.publicPreimage .rv64i program pcBase logKBytecode rows.extent
    lowestAddress (imageStartOf lowestAddress image) (logImageWordsOf image) entryPc
  ⟨(VCVio.Algorithms.Keccak.sha3Digest256 bytes).data,
    VCVio.Algorithms.Keccak.sha3Digest256_size bytes⟩

-- CHECK: crates/binary-jolt-verifier/src/program.rs::describe includes the entry PC in
-- the metadata hashed by crates/binary-jolt-verifier/src/program.rs::PublicProgram::new.
/-- `PublicProgram` (`crates/binary-jolt-verifier/src/program.rs::PublicProgram`) with the
`ProgramMetadata` words the verifier reads
(`crates/binary-jolt-verifier/src/key.rs::ProgramMetadata`). Its proof fields hold what
`TrustedProgram.ofRows` checks, so every value of this type passes those checks. Rust also records
the extent, the number of rows from the PC base through the highest valid PC, interior holes
included (`crates/binary-jolt-arith/src/bytecode/lower.rs::place`), and on every configuration
checks that it is at most $2^b$
(`Bytecode::check_aperture`, `crates/binary-jolt-arith/src/bytecode/table.rs::check_aperture`). The
rejection of a final PC past the extent depends on `ap()`
(`crates/binary-jolt-verifier/src/statement.rs::check_final_pc`), which is false for `RV64I`; the
`CodeOutsideRam` check and the protected words read the extent. Lean computes it once, when
`TrustedProgram.ofRows` builds the program (`BytecodeRows.extent`), and admission reads the stored
value, as Rust reads the preprocessed metadata (`statement/code_end.rs::code_ram_end`,
`stages/memory/read/verify.rs::RamProtection::draw`). -/
structure TrustedProgram where
  /-- `log_K_bytecode`, the bytecode row exponent $b$. -/
  logKBytecode : Nat
  /-- `pc_base`, the PC of row 0. -/
  pcBase : UInt64
  /-- The entry PC bound by the program digest. -/
  entryPc : UInt64
  /-- `lowest_address`, the lowest RAM byte address. -/
  lowestAddress : UInt64
  /-- The rows, `2^logKBytecode` of each field. -/
  rows : BytecodeRows
  /-- `PublicProgram::image`: the nonzero image words as `(word index, word)`, indices
  increasing, counted in RAM words above the lowest address. -/
  image : Array (UInt64 × UInt64)
  /-- The program digest cached by preprocessing for the transcript. -/
  digest : Vector UInt8 32
  /-- The cached digest hashes these rows, image and metadata, including the entry PC.
  `crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
  digest_eq : digest = rows.publicDigest logKBytecode pcBase entryPc lowestAddress image
  /-- `StaticGeometry::configured` for `RV64I`
  (`crates/binary-jolt-verifier/src/commitment.rs::configured`): $1\le b\le28$. -/
  dimension : 1 ≤ logKBytecode ∧ logKBytecode ≤ 28
  /-- Every row array has `2^logKBytecode` entries. -/
  sized : rows.Sized logKBytecode
  /-- The image checks of `describe`. -/
  imageOk : ImageOk lowestAddress image
  /-- The PC range's alignment and no-wrap bound (`Bytecode::check_aperture`, called by
  `ProgramMetadata::validate_words`, `crates/binary-jolt-verifier/src/key.rs::validate_words`). The
  check rejects a PC base that is not a multiple of 4 and a table of $2^b$ rows whose end
  $\mathrm{pc}_{\rm base}+4\cdot2^b$ exceeds $2^{64}$
  (`crates/binary-jolt-arith/src/bytecode/table.rs::capacity`,
  `crates/binary-jolt-arith/src/bytecode/table.rs::check_aperture`). -/
  pcRange : (rows.toRows pcBase logKBytecode).PcRangeFits
  /-- The entry PC is on the RV64I text grid.
  `crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::validate_words` -/
  entryAligned : entryPc.toNat % 4 = 0
  /-- The packed-row identities (`TrustedProgram.ofRows` checks them with
  `rowsEncodedCheck`). -/
  encoded : RowsEncoded lowestAddress.toBitVec (rows.toRows pcBase logKBytecode)
  /-- Every valid row is the row of a source instruction with an even offset, as Rust's
  lowering produces it (`BytecodeRow::from_source`,
  `crates/binary-jolt-arith/src/bytecode/row.rs::from_source`). -/
  source : Run.SourceRows lowestAddress.toBitVec (rows.toRows pcBase logKBytecode)
  /-- Row 0, the row of `pcBase`, is valid. Lowering keeps only rows with a variant
  (`crates/binary-jolt-arith/src/bytecode/lower.rs::lower`). `place` sets `pcBase` to the
  smallest of their PCs (`lower.rs::place`) and puts the row of PC `pc` at index
  $(\mathrm{pc}-\mathrm{pc}_{\rm base})/4$ (`lower.rs::place`), so that row is at index 0. -/
  first : (rows.toRows pcBase logKBytecode).valid ⟨0, Nat.two_pow_pos _⟩ = true
  /-- The extent, one past the highest valid row (`ProgramMetadata`'s extent,
  `crates/binary-jolt-arith/src/bytecode/table.rs::extent`). -/
  extent : Nat
  /-- The stored extent is the one the rows give. -/
  extent_eq : extent = rows.extent

/-- `image_start`, the first word of the image region. -/
def TrustedProgram.imageStart (p : TrustedProgram) : Nat := imageStartOf p.lowestAddress p.image

/-- `log_image_words`, the image region exponent. -/
def TrustedProgram.logImageWords (p : TrustedProgram) : Nat := logImageWordsOf p.image

/-! ## The statement -/

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::Statement supplies the device
-- for a single execution. Its program comes from trusted preprocessing.
/-- The statement Lean's `verify` takes: the trusted program, the memory layout and the public
statement (`Statement`, `crates/binary-jolt-verifier/src/statement.rs::Statement`, with no
continuation and no advice). -/
structure Statement where
  /-- The trusted public program. -/
  program : TrustedProgram
  /-- `device.memory_layout`, the 18 words the instance absorbs. -/
  memoryLayout : MemoryLayout
  /-- `device.inputs`. -/
  inputs : ByteArray
  /-- `device.outputs`. -/
  outputs : ByteArray
  /-- `device.panic`. -/
  panic : Bool

end BinaryJoltQed.Verifier
