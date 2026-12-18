import BinaryJoltQed.Constraints.Run.Defs.Rows
import BinaryJoltQed.Spec.Defs.Program.Metadata
import VCVio.Algorithms.Keccak

/-!
# The configured program, the configured statement and their base admission

`Verifier.TrustedProgram` and `Verifier.Statement` describe an RV64I program: their rows are
encoded against the RV64I variant list, whose selector has no `ADVICE` position, and every valid
row is the row of an instruction outside M (`Run.SourceRows`). A program for a configuration with
M, such as RV64IM_Zicclsm, stores `ADVICE` rows for its multiplications and divisions, so it is
not a `TrustedProgram`.

This file defines the same objects for any configuration: the packed rows are encoded against
the configuration's variant and access-kind lists (`Protocol.Configured.RowsEncoded`), and every
valid row is the configured lowering of a source instruction (`ConfiguredSourceRows`). It then
transcribes the statement checks of `Verifier.admitChecks` for these statements
(`admitBase`), and the RAM and public-row data that the relation reads from the result.

## Main definitions

* `ConfiguredSourceRows`: every valid row is a lowered source row.
* `ConfiguredProgram.DigestMatches`: the program digest binds the source, image and metadata.
* `ConfiguredProgram`, `ConfiguredStatement`: the trusted program and the statement.
* `BaseAdmitted`, `admitBase`: the statement checks of admission and their result.
* `BaseAdmitted.initialRam`, `BaseAdmitted.ioMask`, `BaseAdmitted.valIo`, `BaseAdmitted.pub`,
  `BaseAdmitted.window`: the data the relation reads.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier Protocol Tables Transcript Rv64i Run
open Layout (ChunkWidths)

section Rows

variable {a b : ℕ}

/-- Every valid public row is the configured lowering of a source instruction with an even
offset (`Rv64i.Configured.lower`), as Rust's lowering produces it. Unlike `Run.SourceRows`,
the instruction may be in M when the configuration has M.
`crates/binary-jolt-arith/src/bytecode/lower.rs::family_row` -/
def ConfiguredSourceRows (configuration : Configuration) (lowestAddress : Word)
    (pub : PublicRows a b) : Prop :=
  ∀ k, pub.valid k = true →
    ∃ instruction row, evenOffset instruction = true ∧
      Rv64i.Configured.lower configuration lowestAddress (pub.pc k) instruction = some row ∧
      Constraints.Run.StoresRow configuration pub k row

end Rows

-- CHECK: crates/binary-jolt-verifier/src/program.rs::describe takes the entry PC with
-- the other metadata of the public program.
/-- `Verifier.TrustedProgram` for configuration `configuration`: the same fields and checks,
with the packed rows encoded against the configuration's tables and every valid row a configured
source row.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram` -/
structure ConfiguredProgram (configuration : Configuration) extends ProgramMetadata where
  /-- The packed rows, `2^logKBytecode` of each field. -/
  rows : BytecodeRows
  /-- The nonzero image words as `(word index, word)`, indices increasing. -/
  image : Array (UInt64 × UInt64)
  /-- The program digest that the statement instance absorbs. -/
  digest : Vector UInt8 32
  /-- Every row array has `2^logKBytecode` entries. -/
  sized : rows.Sized logKBytecode
  /-- The image checks of `describe`. -/
  imageOk : ImageOk lowestAddress image
  /-- The PC range is aligned and does not wrap. -/
  pcRange : (rows.toRows pcBase logKBytecode).PcRangeFits
  /-- The packed-row identities under the configuration. -/
  encoded : Configured.RowsEncoded configuration lowestAddress.toBitVec
    (rows.toRows pcBase logKBytecode)
  /-- Every valid row is a configured source row. -/
  source : ConfiguredSourceRows configuration lowestAddress.toBitVec
    (rows.toRows pcBase logKBytecode)
  /-- Row 0, the row of `pcBase`, is valid. -/
  first : (rows.toRows pcBase logKBytecode).valid ⟨0, Nat.two_pow_pos _⟩ = true

namespace ConfiguredProgram

variable {configuration : Configuration} (program : ConfiguredProgram configuration)

/-- `image_start`, the first image word index. -/
def imageStart : ℕ := imageStartOf program.lowestAddress program.image

/-- `log_image_words`, the image region exponent. -/
def logImageWords : ℕ := logImageWordsOf program.image

/-- The extent: one past the highest valid row. -/
def extent : ℕ := program.rows.extent

/-- The digest opcode of a source instruction. M instructions keep their family opcode even
when the destination is zero and the row becomes a no-op. The ordinary variants use their wire
discriminants, with slots 47 through 49 reserved before `SUCCESS`.
`crates/binary-jolt-arith/src/bytecode/rv64m.rs::Mode::opcode`,
`crates/binary-jolt-arith/src/variant.rs::Variant::index` -/
def digestOpcode (instruction : Instr) (variant : Variant) : UInt8 :=
  match instruction with
  | .mulDiv operation .. => (64 + operation.code.toNat).toUInt8
  | .mulDivW operation .. => (64 + operation.code.toNat).toUInt8
  | _ => ProgramDigest.opcode variant

/-- The digest bytes at one text address. A gap contributes nothing. The three register bytes
use the lowered operands, and accesses add the RAM base back to their immediate.
`crates/binary-jolt-arith/src/bytecode/row.rs::BytecodeRow::source_imm`,
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def digestRow (source : Program) (index : ℕ) : Option ByteArray := do
  let pc := program.pcBase.toBitVec + BitVec.ofNat 64 (4 * index)
  let instruction ← source pc
  let row ← Rv64i.Configured.lower configuration program.lowestAddress.toBitVec pc instruction
  let variant ← row.variant
  return ProgramDigest.rowBytes program.lowestAddress pc row variant
    (digestOpcode instruction variant)

/-- The inner SHA3-256 input for the configurations in scope. The domain tag precedes the
counted list of valid rows in PC order and the counted list of nonzero image words with their
absolute byte addresses. The source-program premise identifies exactly those valid rows.
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def programPreimage (source : Program) : ByteArray :=
  let rows := (List.range program.extent).filterMap (program.digestRow source)
  ProgramDigest.programPreimage configuration program.lowestAddress rows program.image

-- CHECK: crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::words binds the entry PC
-- as the eighth word in crates/binary-jolt-verifier/src/program.rs::PublicProgram::new.
/-- The outer SHA3-256 input for an unpadded public program. After the domain tag and inner
digest come the eight metadata words and the enabled families in key order. Each entry is a
two-byte family number followed by the maximum exponent 32. There is no family count byte.
`crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::words`,
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def publicPreimage (source : Program) : ByteArray :=
  ProgramDigest.publicPreimage configuration (program.programPreimage source)
    program.pcBase program.logKBytecode program.extent program.lowestAddress program.imageStart
    program.logImageWords program.entryPc

/-- Trusted preprocessing supplies the digest the verifier absorbs. The equality fixes the
bytes of the digest without assuming collision resistance.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def DigestMatches (source : Program) : Prop :=
  program.digest.toArray = (VCVio.Algorithms.Keccak.sha3Digest256 (program.publicPreimage source)).data

end ConfiguredProgram

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::Statement supplies the device.
-- This single-execution model pairs it with the public program from preprocessing.
/-- The public program and device for one execution under `configuration`.
`crates/binary-jolt-verifier/src/statement.rs::Statement` -/
structure ConfiguredStatement (configuration : Configuration) where
  /-- The trusted public program. -/
  program : ConfiguredProgram configuration
  /-- `device.memory_layout`. -/
  memoryLayout : MemoryLayout
  /-- `device.inputs`. -/
  inputs : ByteArray
  /-- `device.outputs`. -/
  outputs : ByteArray
  /-- `device.panic`. -/
  panic : Bool

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::log_T retains the
-- proof exponent used for the layout.
/-- The result of the statement checks of admission (`Verifier.Admitted` for a configured
statement): the statement, the trace exponent and final PC of the header, the chunk widths,
the I/O word indices and the protected words, with the facts the relation uses. -/
structure BaseAdmitted (configuration : Configuration) where
  /-- The admitted statement. -/
  statement : ConfiguredStatement configuration
  /-- The trace exponent read from the proof before checking the layout. -/
  traceExponent : ℕ
  /-- The header's final PC. -/
  finalPc : UInt64
  /-- The initial chunk widths of `admitLayout`, used for their sum $a$; configured admission
  takes the widths of its placement (`Admitted.widths`), which have the same sum. -/
  widths : ChunkWidths
  /-- The exponents lie in Rust's ranges and the widths pass the layout checks. -/
  layout : ExponentRange traceExponent widths ∧
    LayoutFacts statement.program.logKBytecode (Tables.logKRam widths) widths
  /-- The I/O mask and segment word indices. -/
  io : PublicIo
  /-- `io` is the record `PublicIoMemory::new` builds from the statement. -/
  ioOf : PublicIo.of statement.memoryLayout statement.inputs statement.outputs = .ok io
  /-- The lowest address is a multiple of 8. -/
  ramAligned : statement.program.lowestAddress.toNat % 8 = 0
  /-- The $2^a$ RAM words end by $2^{64}$. -/
  ramFits : statement.program.lowestAddress.toNat + 8 * 2 ^ Tables.logKRam widths ≤ 2 ^ 64
  /-- `check_final_pc` passed. -/
  finalChecked : FinalPcChecked statement.program.pcBase statement.program.logKBytecode finalPc
  /-- The protected RAM word intervals $[s,e)$ above the lowest address. -/
  protectedWords : List (ℕ × ℕ)
  /-- `protectedWords` is `ProtectedWords::new` on the statement. -/
  protectedOf : protectedWordsOf statement.memoryLayout statement.program.pcBase.toNat
    statement.program.extent (2 ^ Tables.logKRam widths) = .ok protectedWords

/-- `check_public_memory_bounds` for a configured statement: `Verifier.checkMemoryBounds` with
the configured program's lowest address. -/
def checkMemoryBounds {configuration : Configuration} (statement : ConfiguredStatement configuration)
    (logKRam : ℕ) : Except AdmissionError Unit := do
  let m := statement.memoryLayout
  let canonical ← m.canonical.mapError .memoryLayout
  if canonical.words ≠ m.words then throw .nonCanonicalMemoryLayout
  if statement.program.lowestAddress.toNat ≠ m.lowestAddress then throw .lowestAddressMismatch
  let maxRamK ← m.maxRamK.mapError .ramBound
  if Nat.log2 maxRamK < logKRam then throw .ramTooLarge
  if m.maxInputSize.toNat < statement.inputs.size then throw .inputsTooLong
  if m.maxOutputSize.toNat < statement.outputs.size then throw .outputsTooLong

/-- Check public memory, the image and code bounds, then the final PC. Arithmetic headers
run these checks before the descriptor domains. The continuation receives the validated I/O
and PC so that the later layout checks need no second copy of the rules.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::check_finish` -/
def checkFinish {configuration : Configuration} {α : Type}
    (statement : ConfiguredStatement configuration) (logKRam : ℕ) (finalPc : UInt64)
    (next : ∀ io, PublicIo.of statement.memoryLayout statement.inputs statement.outputs = .ok io →
      FinalPcChecked statement.program.pcBase statement.program.logKBytecode finalPc →
      Except AdmissionError α) : Except AdmissionError α := do
  let program := statement.program
  checkMemoryBounds statement logKRam
  let floor ← (statement.memoryLayout.remapped ramStart).mapError .publicIo
  match hio : PublicIo.of statement.memoryLayout statement.inputs statement.outputs with
  | .error e => throw (.publicIo e)
  | .ok io =>
  if 2 ^ logKRam < io.maskEnd then throw .ioRangeTooLarge
  else if program.imageStart < floor then throw .imageInsideIo
  else if 2 ^ logKRam < program.imageStart + 2 ^ program.logImageWords then
    throw .imageOutsideRam
  else if program.pcBase.toNat < statement.memoryLayout.lowestAddress ∨
      2 ^ logKRam <
        (program.pcBase.toNat - statement.memoryLayout.lowestAddress + 4 * program.extent + 7) / 8
    then throw .codeOutsideRam
  else
    let ⟨finalChecked⟩ ← checkFinalPc program.pcBase program.logKBytecode finalPc
    next io hio finalChecked

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent checks the trace
-- byte before any layout computation.
/-- Check the proof's trace and RAM exponents and final PC against a configured statement.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header`,
`crates/binary-jolt-verifier/src/statement.rs::check_header_geometry` -/
def admitBase {configuration : Configuration} (statement : ConfiguredStatement configuration)
    (logT logKRam : ℕ) (finalPc : UInt64) : Except AdmissionError (BaseAdmitted configuration) := do
  let program := statement.program
  if logT = 0 then throw .traceExponentZero
  if 31 < logT then throw .traceExponentTooLarge
  let ⟨widths, facts⟩ ← admitLayout logT program.logKBytecode logKRam
    program.lowestAddress.toNat
  checkFinish statement logKRam finalPc fun io hio finalChecked => do
    match adviceRegionsCheck statement.memoryLayout (2 ^ logKRam) with
    | some (some e) => throw (.protectionLayout e)
    | some none => throw .adviceRegion
    | none =>
    match hpw : protectedWordsOf statement.memoryLayout program.pcBase.toNat program.extent
        (2 ^ logKRam) with
    | .error e => throw (.protectionLayout e)
    | .ok protectedWords =>
    pure ⟨statement, logT, finalPc, widths, ⟨facts.1, facts.2.1.2.2.1 ▸ facts.2.1⟩, io, hio, facts.2.2.1,
      facts.2.1.2.2.1 ▸ facts.2.2.2, finalChecked, protectedWords, facts.2.1.2.2.1 ▸ hpw⟩

namespace BaseAdmitted

variable {configuration : Configuration} (admitted : BaseAdmitted configuration)

/-- The RAM exponent $a$, the sum of the RAM widths. -/
abbrev logKRam : ℕ := Tables.logKRam admitted.widths

/-- The program-table exponent $b$. -/
abbrev logKBytecode : ℕ := admitted.statement.program.logKBytecode

/-- The lowest RAM byte address. -/
abbrev lowestAddress : UInt64 := admitted.statement.program.lowestAddress

/-- The image word at RAM word `k`, zero off the image. -/
def imageWord (k : ℕ) : UInt64 :=
  match admitted.statement.program.image.find? (·.1.toNat = k) with
  | some (_, v) => v
  | none => 0

/-- The input word at RAM word `k`, zero outside the input segment. -/
def inputWord (k : ℕ) : UInt64 :=
  if admitted.io.inputIndex ≤ k ∧ k < admitted.io.inputIndex + wordCount admitted.statement.inputs
  then wordLE admitted.statement.inputs (k - admitted.io.inputIndex) else 0

/-- The output word at RAM word `k`, zero outside the output segment. -/
def outputWord (k : ℕ) : UInt64 :=
  if admitted.io.outputIndex ≤ k ∧
      k < admitted.io.outputIndex + wordCount admitted.statement.outputs
  then wordLE admitted.statement.outputs (k - admitted.io.outputIndex) else 0

/-- $M_0$: the image words XOR the input words, at their RAM word indices
(`Verifier.Admitted.initialRam`). -/
def initialRam (k : Fin (2 ^ admitted.logKRam)) : BitVec 64 :=
  (admitted.imageWord k.val).toBitVec ^^^ (admitted.inputWord k.val).toBitVec

/-- $\mathrm{IoMask}[k] = [\mathrm{maskStart} \le k < \mathrm{maskEnd}]$. -/
def ioMask (k : Fin (2 ^ admitted.logKRam)) : Bool :=
  decide (admitted.io.maskStart ≤ k.val ∧ k.val < admitted.io.maskEnd)

/-- $\mathrm{ValIo}[k]$: the input and output words at their indices, zero elsewhere. -/
def valIo (k : Fin (2 ^ admitted.logKRam)) : BitVec 64 :=
  (if admitted.io.inputIndex ≤ k.val ∧
      k.val < admitted.io.inputIndex + wordCount admitted.statement.inputs
    then admitted.inputWord k.val else admitted.outputWord k.val).toBitVec

-- CHECK: crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::entry_pc reads
-- the program metadata when the verifier forms the public rows.
/-- The admitted public rows: the program's rows and the RAM data
(`Verifier.Admitted.pub`). -/
def pub : PublicRows admitted.logKRam admitted.logKBytecode :=
  { (admitted.statement.program.rows.withRam admitted.statement.program.pcBase #[] default
      admitted.statement.program.entryPc admitted.finalPc).toRows admitted.logKRam admitted.logKBytecode with
    initialRam := admitted.initialRam, ioMask := admitted.ioMask, valIo := admitted.valIo }

/-- The RAM window at the lowest address (`Verifier.Admitted.window`), without Zicclsm. -/
def window : Rv64i.Window (2 ^ admitted.logKRam) :=
  Run.windowOf _ admitted.lowestAddress.toBitVec admitted.ramAligned admitted.ramFits

end BaseAdmitted

end BinaryJoltQed.Spec
