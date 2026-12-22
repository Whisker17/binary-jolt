import BinaryJoltQed.Run.State
import BinaryJoltQed.Verifier.Transcript.Session
import VCVio.Algorithms.Keccak

/-!
# The public program digest

The inner hash covers valid instructions in PC order and the sparse image. The outer hash
binds this digest to the metadata and the families of the unpadded public program.

## Main definitions

* `ProgramDigest.rowBytes` encodes one lowered instruction.
* `ProgramDigest.programPreimage` and `ProgramDigest.publicPreimage` give the two SHA3-256 inputs.
* `ProgramDigest.nativeRows` recovers the RV64I text from the checked public rows.
* `ProgramDigest.Epoch1.programPreimage` gives the epoch-1 inner input, with three domains.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.ProgramDigest

open Bytecode Protocol.Tables Transcript
open VCVio.Algorithms.Keccak

/-- The wire opcode of an ordinary instruction. Three retired slots precede `SUCCESS`.
`crates/binary-jolt-arith/src/variant.rs::Variant::index` -/
def opcode (variant : Variant) : UInt8 :=
  if variant = .SUCCESS then 50 else variant.ctorIdx.toUInt8

/-- The PC, opcode, three registers and source immediate of a valid row. The caller supplies
the opcode because a family instruction can lower to an ordinary no-op. For memory accesses,
adding back the RAM base recovers the original immediate, including for loads to register zero.
`crates/binary-jolt-arith/src/bytecode/row.rs::BytecodeRow::source_imm`,
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def rowBytes (lowestAddress : UInt64) (pc : BitVec 64) (row : BytecodeRow)
    (variant : Variant) (operation : UInt8) : ByteArray :=
  let immediate := if variant.line.access.isSome then row.imm + lowestAddress.toBitVec
    else row.imm
  let operands : ByteArray := ⟨#[operation, row.rs1.toNat.toUInt8, row.rs2.toNat.toUInt8,
    row.rd.toNat.toUInt8]⟩
  le64 (UInt64.ofBitVec pc) ++ operands ++ le64 (UInt64.ofBitVec immediate)

/-- The valid RV64I rows in PC order. `Run.storedRow` inverts the register and variant
selectors checked by preprocessing. An invalid row contributes no bytes or count.
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def nativeRows {logKBytecode : Nat} (lowestAddress : UInt64)
    (rows : PublicRows 0 logKBytecode) : List ByteArray :=
  (List.finRange (2 ^ logKBytecode)).filterMap fun index => do
    guard (rows.valid index)
    let row := Run.storedRow rows index
    let variant ← row.variant
    return rowBytes lowestAddress row.pc row variant (opcode variant)

/-- The inner hash input for the configurations in scope. The tag separates RV64I, the
configurations with `Xgf128` and the other configured profiles. Both the valid rows and the
nonzero image words have a count prefix.
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def programPreimage (configuration : Configuration) (lowestAddress : UInt64)
    (rows : List ByteArray) (image : Array (UInt64 × UInt64)) : ByteArray :=
  let domain := if configuration = Configuration.rv64i then "binary-jolt-program-v1"
    else if configuration.xgf128 then "binary-jolt-program-v1-pair"
    else "binary-jolt-program-v1-configured"
  let text := rows.foldl (· ++ ·) (domain.toUTF8 ++ le64 rows.length.toUInt64)
  image.foldl (fun bytes entry =>
    bytes ++ le64 (lowestAddress + 8 * entry.1) ++ le64 entry.2)
    (text ++ le64 image.size.toUInt64)

-- CHECK: crates/binary-jolt-verifier/src/key.rs::ProgramMetadata::words puts the entry PC
-- last. crates/binary-jolt-verifier/src/program.rs::PublicProgram::new hashes all eight words.
/-- The outer hash input for an unpadded public program. The enabled families follow the
eight metadata words in key order, with no count byte.
`crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
def publicPreimage (configuration : Configuration) (program : ByteArray)
    (pcBase : UInt64) (logKBytecode extent : Nat) (lowestAddress : UInt64)
    (imageStart logImageWords : Nat) (entryPc : UInt64) : ByteArray :=
  let metadata := [configuration.profileWord, pcBase, logKBytecode.toUInt64, extent.toUInt64,
    lowestAddress, imageStart.toUInt64, logImageWords.toUInt64, entryPc]
  let words := metadata.foldl (fun bytes word => bytes ++ le64 word)
    ("binary-jolt-public-program-f128-ud-v1".toUTF8 ++ sha3Digest256 program)
  let integer : ByteArray := if configuration.m then ⟨#[3, 0, 32]⟩ else ByteArray.empty
  let straddle : ByteArray :=
    if configuration.zicclsm then ⟨#[9, 0, 32, 10, 0, 32]⟩ else ByteArray.empty
  words ++ integer ++ straddle

end BinaryJoltQed.Verifier.ProgramDigest

/-! ### The epoch-1 inner digest -/

namespace BinaryJoltQed.Verifier.ProgramDigest.Epoch1

open Bytecode Transcript

/-- The epoch-1 domain of the inner hash: one for RV64I, one for configurations with Xgf128
and one for the other configurations.
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def programDomain (configuration : Configuration) : String :=
  if configuration = Configuration.rv64i then "binary-jolt-program-v1"
  else if configuration.xgf128 then "binary-jolt-program-v1-pair"
  else "binary-jolt-program-v1-configured"

/-- The epoch-1 inner hash input. Only the domain differs from the epoch-5 input.
`crates/binary-jolt-verifier/src/program.rs::program_digest` -/
def programPreimage (configuration : Configuration) (lowestAddress : UInt64)
    (rows : List ByteArray) (image : Array (UInt64 × UInt64)) : ByteArray :=
  let text := rows.foldl (· ++ ·)
    ((programDomain configuration).toUTF8 ++ le64 rows.length.toUInt64)
  image.foldl (fun bytes entry =>
    bytes ++ le64 (lowestAddress + 8 * entry.1) ++ le64 entry.2)
    (text ++ le64 image.size.toUInt64)

end BinaryJoltQed.Verifier.ProgramDigest.Epoch1
