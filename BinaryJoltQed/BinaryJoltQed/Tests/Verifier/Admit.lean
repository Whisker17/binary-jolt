import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Tests.Protocol.Samples
import BinaryJoltQed.Tests.Verifier.LayoutWidths

/-!
# Admission tests

`#guard` tests of admission: `layoutOf` against the generated sample layouts and over every
exponent pair of the domain; Rust's literal `compute_max_ram_k` cases; Rust's admitted statement
of `input_words_contains_only_public_inputs_with_advice_capacity` with its I/O mask and input
words; one change per reachable admission and program error, among them an odd jump offset that
satisfies `RowsEncoded`, no valid row and an invalid row 0; and `rowsEncodedCheck` and
`sourceRowsCheck` on a `JAL_X0` row. Paths are under `crates/` unless they say otherwise. In
detail:

- Chunk layouts: on every exponent pair of the layout domain ($1\le b\le24$, $5\le a\le32$),
  `layoutOf` returns the ordered width lists from `crates/binary-jolt-arith/src/layout.rs::Layout::new`
  and satisfies `LayoutFacts` and the exponent range. The guard visits each pair once and
  evaluates at most 144 candidates of at most 24 widths each. The sample guards also check the
  layouts used in `Tests/Protocol/Samples.lean`.
- `maxRamK`: Rust's literal cases of `compute_max_ram_k`
  (`jolt-program/src/preprocess/ram.rs::compute_max_ram_k_checks_the_padded_address_extent`,
  `jolt-program/src/preprocess/ram.rs::compute_max_ram_k_rechecks_deserialized_heap_headroom`,
  `jolt-program/src/preprocess/ram.rs::compute_max_ram_k_rejects_heap_end_below_lowest_address`,
  `jolt-program/src/preprocess/ram.rs::compute_max_ram_k_rejects_an_unaligned_heap_end`,
  `jolt-program/src/preprocess/ram.rs::compute_max_ram_k_accepts_heap_end_equal_to_lowest_address`).
- Admission: the statement of Rust's
  `input_words_contains_only_public_inputs_with_advice_capacity`
  (`binary-jolt-verifier/src/statement/tests/admission.rs::input_words_contains_only_public_inputs_with_advice_capacity`),
  with the statement and proof helpers of `binary-jolt-verifier/src/statement/tests.rs::statement`,
  `binary-jolt-verifier/src/statement/tests.rs::preprocess`,
  `binary-jolt-verifier/src/statement/tests.rs::fixture_bytes`: its I/O mask is $[2,5)$ and its
  input words are Rust's literal ones. Each admission error that a `Statement` and `Header` can
  reach is then produced by one change to it; the layout errors that a `TrustedProgram` excludes are
  produced through `admitLayout`. Rust's test program is committed; admission does not read the
  rows, so the program here is one `JAL_X0` row (Rust's `0x6f` at the RAM start) and one invalid
  row.
- Programs: each `ProgramError` that `TrustedProgram.ofRows` can reach, from one change to that
  program, including the lowering errors: an odd jump offset, which satisfies `RowsEncoded` but
  is the row of no source instruction, no valid row, and an invalid row 0.
- `rowsEncodedCheck` runs on the zero rows and on the `JAL_X0` row, and rejects that row with a
  second variant bit.

Each test names its keep clause of the test policy (`AGENTS.md`, "Tests").
-/

namespace BinaryJoltQed.Tests.Verifier.Admission

open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Decode
open BinaryJoltQed.Protocol BinaryJoltQed.Tests.Protocol.Samples
open BinaryJoltQed.Tests.Verifier.LayoutWidths

/-! ## Chunk layouts -/

-- keep: (c) the layouts of Rust's `Layout::new`, generated from Rust
#guard layoutOf 7 7 = some layout1
#guard layoutOf 20 20 = some layout2
#guard layoutOf 1 5 = some layout3
#guard layoutOf 24 32 = some layout4
#guard layoutOf 4 30 = some layout8
#guard layoutOf 24 6 = some layout9

-- keep: (c) the Rust fixture covers all 672 exponent pairs in order
#guard expectedLayouts.map (fun (b, a, _) => (b, a)) =
  (List.range' 1 24).flatMap fun b => (List.range' 5 28).map fun a => (b, a)

-- keep: (c) every layout matches Rust's ordered widths and satisfies the admission premises
#guard expectedLayouts.all fun (b, a, expected) =>
  match layoutOf b a with
  | some w => decide (w = expected ∧ ExponentRange 1 w ∧ LayoutFacts b a w)
  | none => false

/-! ## The statement -/

/-- `MemoryConfig` of the Rust test: input 16, trusted advice 16, output 8, stack 8, heap 8,
program 8 bytes. -/
def sizes : MemoryLayout :=
  { (default : MemoryLayout) with
    maxInputSize := 16
    maxTrustedAdviceSize := 16
    maxOutputSize := 8
    stackSize := 8
    heapSize := 8
    programSize := 8 }

/-- The canonical layout of `sizes` (`JoltDevice::new`). -/
def layout : MemoryLayout := match sizes.canonical with
  | .ok m => m
  | .error _ => default

/-- `get_lowest_address` of `layout`. -/
def lowestAddress : UInt64 := layout.lowestAddress.toUInt64

/-- Two rows of zeros. -/
def zeroRows : BytecodeRows :=
  ⟨#[0, 0], #[0, 0], #[0, 0], #[0, 0], #[0, 0], #[0, 0], #[0, 0], #[0, 0], #[0, 0], #[0, 0]⟩

/-- `JAL_X0`'s selector bit, index 38 of `Configuration.rv64i.variants`. -/
def jal : UInt64 := (1 : UInt64) <<< 38

/-- Row 0 is `JAL_X0` (registers 0) with immediate `imm` and target $\mathrm{pc}_0 +
\mathrm{imm}$, for $\mathrm{pc}_0$ = `pc0`; row 1 is invalid. `variantBits` sets the variant
selector of row 0. -/
def jalRows (variantBits : UInt64) (imm : UInt64 := 0) (pc0 : UInt64 := 0x8000_0000) :
    BytecodeRows :=
  ⟨#[imm, 0], #[pc0 + imm, 0], #[variantBits, 0], #[0, 0], #[0, 0], #[0, 0], #[1, 0],
    #[1, 0], #[1, 0], #[4, 0]⟩

/-- A one-bit-exponent program at the RAM start, `JAL x0, 0` then an invalid row, image
`[(8, 0x6f)]` as in `preprocess`. -/
def programAt (lowestAddress : UInt64) (image : Array (UInt64 × UInt64)) :
    Except ProgramError TrustedProgram :=
  TrustedProgram.ofRows 1 0x8000_0000 0x8000_0000 lowestAddress (jalRows jal) image

-- keep: (a) the program of Rust's admission test builds
#guard (programAt lowestAddress #[(8, 0x6f)]).isOk

/-- The test's device with the program built at the RAM start. -/
def statement (p : TrustedProgram) (inputs : List UInt8) : Statement :=
  ⟨p, layout, ⟨inputs.toArray⟩, ⟨#[9]⟩, false⟩

/-- The header of `fixture_proof` has `log_T = 1`, `log_K_ram = 5` and `final_pc` at the RAM start. -/
def header : Header := ⟨1, 5, 0x8000_0000, ByteArray.empty⟩

/-- The inputs of the test. -/
def seven : List UInt8 := [7, 0, 0, 0, 0, 0, 0, 0, 0]

/-- Admission of the test's statement after `change`, with the program of `programAt`; `none`
if the program does not build. -/
def run (lowestAddress : UInt64 := lowestAddress) (image : Array (UInt64 × UInt64) := #[(8, 0x6f)])
    (inputs : List UInt8 := seven) (change : Statement → Statement := id)
    (h : Header := header) : Option (Except VerifierError Admitted) :=
  (programAt lowestAddress image).toOption.map fun p => admit (change (statement p inputs)) h

/-- The admission error of a run. -/
def admissionError : Option (Except VerifierError Admitted) → Option AdmissionError
  | some (.error (.admission e)) => some e
  | _ => none

/-- The admitted context of a run. -/
def admitted (r : Option (Except VerifierError Admitted)) : Option Admitted :=
  r.bind (·.toOption)

/-- The input words of the admitted statement on the I/O region, as Rust's `input_words` lists
them: the nonzero ones with their indices. -/
def inputWords (inputs : List UInt8) : Option (List (Nat × UInt64)) :=
  (admitted (run (inputs := inputs))).map fun adm =>
    ((List.range 8).map fun k => (k, adm.inputWord k)).filter (·.2 != 0)

-- keep: (c) Rust's I/O mask and exponents of the admission test
#guard match admitted (run) with
  | some adm => adm.io.maskStart = 2 ∧ adm.io.maskEnd = 5 ∧ adm.logKRam = 5 ∧
      adm.logKBytecode = 1 ∧ adm.preamble.toBool
  | none => false
-- keep: (d) the same statement accepts two different proof exponents.
-- CHECK: crates/binary-jolt-verifier/src/transcript.rs::statement_instance absorbs
-- the exponent read from each proof.
#guard match admitted (run), admitted (run (h := { header with logT := 2 })) with
  | some first, some second => first.logT = 1 ∧ second.logT = 2 ∧
      first.instance.logT = 1 ∧ second.instance.logT = 2
  | _, _ => false
-- keep: (c) changing only the entry PC changes the digest and the transcript's entry word.
#guard
  let pcBase := (0x8000_0000 : UInt64)
  let rows : BytecodeRows :=
    ⟨#[0, 0], #[pcBase, pcBase + 4], #[jal, jal], #[0, 0], #[0, 0], #[0, 0],
      #[1, 1], #[1, 1], #[1, 1], #[4, 4]⟩
  match TrustedProgram.ofRows 1 pcBase pcBase lowestAddress rows #[(8, 0x6f)],
      TrustedProgram.ofRows 1 pcBase (pcBase + 4) lowestAddress rows #[(8, 0x6f)] with
  | .ok original, .ok program =>
    match admitChecks (statement program seven) header with
    | .ok adm => adm.instance.entryPc == pcBase + 4 && adm.pub.entry == (pcBase + 4).toBitVec &&
        adm.instance.programDigest == program.digest && program.digest != original.digest
    | .error _ => false
  | _, _ => false
-- keep: (c) Rust's literal input words of the admission test
#guard inputWords seven = some [(2, 7)]
-- keep: (a) zero input words are not listed
#guard inputWords [] = some []
#guard inputWords (List.replicate 9 0) = some []
-- keep: (a) a partial last word is zero-padded at its index
#guard inputWords [0, 0, 0, 0, 0, 0, 0, 0, 5] = some [(3, 5)]
#guard inputWords [1, 2] = some [(2, 0x0201)]

/-! ## `max_ram_k` -/

/-- `maxRamK` of `layout` with heap end `heapEnd`. -/
def maxRamKAt (heapEnd : Nat) : Except MemoryLayoutError Nat :=
  { layout with heapEnd := heapEnd.toUInt64 }.maxRamK

-- keep: (c) Rust's literal cases of `compute_max_ram_k`
#guard maxRamKAt (lowestAddress.toNat + 8 * 1024) = .ok 1024
#guard maxRamKAt (lowestAddress.toNat + 8 * 1024 + 4) = .error .heapEndUnaligned
#guard maxRamKAt lowestAddress.toNat = .ok 1
#guard maxRamKAt (lowestAddress.toNat - 8) = .error .heapBelowLowest
#guard maxRamKAt (lowestAddress.toNat + 2 ^ 63) = .ok (2 ^ 60)
#guard maxRamKAt (lowestAddress.toNat + 2 ^ 63 + 8) = .error .ramAddressSpaceOverflow
#guard ({ layout with heapEnd := 0xffff_ffff_ffff_fff9 } : MemoryLayout).maxRamK =
  .error .heapEndTooHigh

/-! ## Rejections -/

-- keep: (e) one admission rejection per reachable error, each from one change
#guard admissionError (run (h := { header with logT := 0 })) = some .traceExponentZero
#guard admissionError (run (h := { header with logT := 33 })) = some .traceExponentTooLarge
-- keep: (e) the descriptor rejects an excessive trace before the RAM layout check.
#guard admissionError (run (h := { header with logT := 21, logKRam := 4 })) =
  some .traceOutsideRegistration
#guard admissionError (run (h := { header with logKRam := 4 })) = some .ramExponentTooSmall
#guard admissionError (run (h := { header with logKRam := 33 })) =
  some (.layout .ramExponentTooLarge)
#guard admissionError (run (lowestAddress := lowestAddress + 4)) =
  some (.layout .lowestAddressNotAligned)
#guard admissionError (run (change := ({ · with
  memoryLayout := { layout with maxTrustedAdviceSize := 24 } }))) =
  some (.memoryLayout .invalidTrustedAdviceSize)
#guard admissionError (run (change := ({ · with
  memoryLayout := { layout with heapEnd := layout.heapEnd + 8 } }))) =
  some .nonCanonicalMemoryLayout
#guard admissionError (run (change := ({ · with
  memoryLayout := { layout with maxUntrustedAdviceSize := 24 } }))) =
  some (.memoryLayout .invalidUntrustedAdviceSize)
#guard admissionError (run (change := ({ · with
  memoryLayout := { layout with maxInputSize := 2 ^ 64 - 1 } }))) =
  some (.memoryLayout .sizeOverflow)
#guard admissionError (run (change := ({ · with
  memoryLayout := { layout with maxInputSize := 2 ^ 31 } }))) =
  some (.memoryLayout .ioRegionTooLarge)
#guard admissionError (run (change := ({ · with
  memoryLayout := { layout with heapSize := 2 ^ 63 } }))) =
  some (.memoryLayout .ramAddressSpaceOverflow)
#guard admissionError (run (lowestAddress := lowestAddress - 8)) = some .lowestAddressMismatch
#guard admissionError (run (h := { header with logKRam := 6 })) = some .ramTooLarge
#guard admissionError (run (inputs := List.replicate 17 1)) = some .inputsTooLong
#guard admissionError (run (change := ({ · with outputs := ⟨.replicate 9 1⟩ }))) =
  some .outputsTooLong
#guard admissionError (run (image := #[(7, 0x6f)])) = some .imageInsideIo
#guard admissionError (run (image := #[(30, 0x6f)])) = some .imageOutsideRam
#guard admissionError (run (h := { header with finalPc := 0x8000_0002 })) =
  some .finalPcMisaligned
#guard admissionError (run (h := { header with finalPc := 0x7fff_fffc })) =
  some .finalPcBelowBase
#guard admissionError (run (h := { header with finalPc := 0x8000_0008 })) =
  some .finalPcPastRange
-- keep: (a) the last row of the range is a valid final PC
#guard (admitted (run (h := { header with finalPc := 0x8000_0004 }))).isSome

-- keep: (e) the last code row crosses the end of the RAM domain
-- Rust checks this boundary in `crates/binary-jolt-verifier/src/statement/tests/admission.rs::pc_range_outside_the_ram_domain_is_rejected`.
#guard
  let pcBase := lowestAddress + 8 * 32 - 4
  let rows : BytecodeRows :=
    ⟨#[0, 0], #[pcBase, pcBase + 4], #[jal, jal], #[0, 0], #[0, 0], #[0, 0],
      #[1, 1], #[1, 1], #[1, 1], #[4, 4]⟩
  match TrustedProgram.ofRows 1 pcBase pcBase lowestAddress rows #[(8, 0x6f)] with
  | .ok p =>
    match admitChecks (statement p seven) { header with finalPc := pcBase } with
    | .error .codeOutsideRam => true
    | _ => false
  | .error _ => false

-- keep: (e) the RAM range of a program at the top of the address space wraps
#guard admissionError (run (lowestAddress := 2 ^ 64 - 8) (image := #[(0, 1)])) =
  some .ramRangeOverflow

/-- A layout with 256 input bytes: its I/O mask ends at word 35, past $2^5$. -/
def wideLayout : MemoryLayout :=
  match ({ sizes with maxInputSize := 256 } : MemoryLayout).canonical with
  | .ok m => m
  | .error _ => default

-- keep: (e) an I/O mask past the RAM is rejected
#guard admissionError (run (lowestAddress := wideLayout.lowestAddress.toUInt64)
  (image := #[(64, 0x6f)])
  (change := ({ · with memoryLayout := wideLayout }))) = some .ioRangeTooLarge

-- keep: (e) the bytecode exponents that a `TrustedProgram` excludes
#guard match admitLayout 1 0 5 0 with
  | .error e => e = .layout .logSizeOutOfRange
  | .ok _ => false
#guard match admitLayout 1 25 5 0 with
  | .error e => e = .layout .logSizeOutOfRange
  | .ok _ => false

/-! ## Program rejections -/

/-- The error of a failed program build. -/
def programError : Except ProgramError TrustedProgram → Option ProgramError
  | .error e => some e
  | .ok _ => none

/-- One row: `JAL x0, 0`, for exponent zero. -/
def oneRow : BytecodeRows :=
  ⟨#[0], #[0x8000_0000], #[jal], #[0], #[0], #[0], #[1], #[1], #[1], #[4]⟩

/-- Row 0 invalid, row 1 `JAL x0, 0` at $\mathrm{pc}_0 + 4$. -/
def lateRows : BytecodeRows :=
  ⟨#[0, 0], #[0, 0x8000_0004], #[0, jal], #[0, 0], #[0, 0], #[0, 0], #[0, 1], #[0, 1], #[0, 1],
    #[0, 4]⟩

/-- `jalRows jal` with a nonzero immediate on the invalid row 1. -/
def dirtyRows : BytecodeRows := { jalRows jal with imm := #[0, 1] }

-- keep: (e) one program rejection per reachable error, each from one change
#guard programError (programAt lowestAddress #[(9, 1), (8, 1)]) = some .imageOrder
#guard programError (programAt lowestAddress #[(8, 0), (7, 1)]) = some .imageZero
#guard programError (programAt lowestAddress #[(2 ^ 61, 1)]) = some .imageAddressOverflow
#guard programError (programAt (0x8000_0000 + 8) #[]) = some .imageStart
#guard programError (programAt lowestAddress #[(8, 1), (8 + 2 ^ 26, 1)]) = some .imageDimension
#guard programError (TrustedProgram.ofRows 1 2 0 lowestAddress (jalRows jal 0 2) #[]) =
  some .pcAlignment
#guard programError (TrustedProgram.ofRows 1 (0 - 4) 0 lowestAddress (jalRows jal 0 (0 - 4)) #[]) =
  some .baseOverflow
#guard programError (TrustedProgram.ofRows 24 0 0 lowestAddress zeroRows #[]) = some .rowCount
#guard programError (TrustedProgram.ofRows 0 0x8000_0000 0x8000_0000 lowestAddress oneRow #[]) =
  some .bytecodeExponent
#guard programError (TrustedProgram.ofRows 25 0x8000_0000 0x8000_0000 lowestAddress zeroRows #[]) =
  some .bytecodeExponent
#guard programError (TrustedProgram.ofRows 1 0x8000_0000 0x8000_0000 lowestAddress zeroRows #[]) =
  some .emptyProgram
#guard programError (TrustedProgram.ofRows 1 0x8000_0000 0x8000_0000 lowestAddress lateRows #[]) =
  some .firstRowInvalid
#guard programError (TrustedProgram.ofRows 1 0x8000_0000 0x8000_0000 lowestAddress dirtyRows #[]) =
  some .encoding

-- keep: (e) the entry PC must be aligned even when the base PC is aligned.
-- CHECK: crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::validate_words checks
-- the entry PC on the text grid before the verifier can use the program.
#guard programError (TrustedProgram.ofRows 1 0x8000_0000 0x8000_0002 lowestAddress
  (jalRows jal) #[]) = some .pcAlignment

-- keep: (e) Rust reports the PC errors of lowering before the image errors of `describe`
-- (`binary-jolt-arith/src/bytecode/lower.rs::lower`,
-- `binary-jolt-arith/src/bytecode/lower.rs::place`,
-- `binary-jolt-verifier/src/program.rs::image_bounds`): each case has both defects
#guard programError (TrustedProgram.ofRows 1 0x8000_0002 0x8000_0000 lowestAddress (jalRows jal 0 0x8000_0002)
  #[(0, 0)]) = some .pcAlignment
#guard programError (TrustedProgram.ofRows 1 (0 - 4) 0 lowestAddress (jalRows jal 0 (0 - 4))
  #[(0, 0)]) = some .baseOverflow
-- keep: (e) lowering checks an instruction's row before its PC, and a table with no valid row
-- is empty whatever its PC base
#guard programError (TrustedProgram.ofRows 1 2 0 lowestAddress (jalRows jal 1 2) #[]) =
  some (.sourceRow 0)
#guard programError (TrustedProgram.ofRows 1 2 0 lowestAddress zeroRows #[]) = some .emptyProgram

-- keep: (e) the bytecode exponent bound of `StaticGeometry::configured`
-- (`binary-jolt-verifier/src/commitment.rs::configured`) at its boundary
#guard bytecodeGeometryOk 24
#guard !bytecodeGeometryOk 25
#guard !bytecodeGeometryOk 0

/-! ## The row checkers -/

-- keep: (a) the zero rows and Rust's `JAL x0, 0` row satisfy the packed-row identities
#guard rowsEncodedCheck 0 (zeroRows.toRows 0x8000_0000 1)
#guard rowsEncodedCheck lowestAddress.toBitVec ((jalRows jal).toRows 0x8000_0000 1)
-- keep: (e) a second variant bit breaks the one-hot selector
#guard !rowsEncodedCheck lowestAddress.toBitVec ((jalRows (jal ||| 1)).toRows 0x8000_0000 1)
#guard programError (TrustedProgram.ofRows 1 0x8000_0000 0x8000_0000 lowestAddress (jalRows (jal ||| 1))
  #[(8, 0x6f)]) = some (.sourceRow 0)
-- keep: (e) an odd jump offset satisfies `RowsEncoded` but has no source instruction, as Rust's
-- `from_source` rejects it (`crates/binary-jolt-arith/src/bytecode/row.rs::from_source`)
#guard rowsEncodedCheck lowestAddress.toBitVec ((jalRows jal 1).toRows 0x8000_0000 1)
#guard !sourceRowsCheck lowestAddress.toBitVec ((jalRows jal 1).toRows 0x8000_0000 1)
#guard programError
  (TrustedProgram.ofRows 1 0x8000_0000 0x8000_0000 lowestAddress (jalRows jal 1) #[(8, 0x6f)]) =
  some (.sourceRow 0)
-- keep: (a) an even jump offset is a source row
#guard sourceRowsCheck lowestAddress.toBitVec ((jalRows jal 8).toRows 0x8000_0000 1)

end BinaryJoltQed.Tests.Verifier.Admission
