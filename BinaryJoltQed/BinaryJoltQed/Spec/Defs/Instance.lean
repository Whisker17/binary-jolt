import BinaryJoltQed.Spec.Defs.Admission
import BinaryJoltQed.Run.State
import BinaryJoltQed.Refinement.Relation

/-!
# The public input and the shape of a proof

The verifier checks the header before the first challenge.
The shape fixes the type of each message, as public parameters do in Spartan.
The final PC can vary between instances of the same shape.

## Main definitions

* `Shape` specifies the table sizes and the protocol schedule.
* `Shape.header` combines the shape with the final PC.
* `ramImage` specifies the initial byte at each address.
* `SourceProgram` relates the instructions to the program table and RAM.
* `Instance` specifies the public input and the conditions for admission.

## Main results

`Spec/Statements/Machine.lean` states which machine checks follow from admission and the source program.
-/

namespace BinaryJoltQed.Spec

open Bytecode Verifier Protocol Rv64i Run

-- CHECK: crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent supplies the trace
-- exponent that indexes the messages and bounds the record capacities.
/-- The shape specifies the message types for one proof.
The verifier checks the declared table sizes against the registration.
The prover and verifier use the same placement and BitZ plan for those sizes.
`crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
structure Shape where
  /-- The registration specifies which configurations and sizes the verifier accepts for this
  proof. -/
  registration : Registration
  /-- The verifier reads the trace exponent `t` from the header. The padded trace has `2^t` cycles.
  `crates/binary-jolt-verifier/src/proof.rs::read_trace_exponent` -/
  logT : ℕ
  /-- The header encodes the RAM exponent `a` in one byte. The RAM window contains `2^a` words. -/
  logKRam : UInt8
  /-- The program table has `2^b` rows, where `b` is the program table exponent. -/
  logKBytecode : ℕ
  /-- The header declares one entry per present record type: its capacity, and for an M or
  Xbigint class also its live record count. The placement and the BitZ plan depend only on the
  capacities. `crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries` -/
  records : Full.RecordEntries
  /-- The placement specifies which cells in the committed sheets contain each family's records. -/
  placement : Placement
  /-- The BitZ plan specifies how the verifier checks M records. The plan is absent when there are
  no M records. -/
  bitzPlan : Option BitzPlan

/-- The registration determines which instruction extensions the verifier accepts. -/
abbrev Shape.configuration (shape : Shape) : Configuration := shape.registration.configuration

/-- The proof header combines the shape's size fields with the final PC.
The trace exponent is part of the header's type.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::RegisteredHeaderLayout::read` -/
def Shape.header (shape : Shape) (finalPc : UInt64) : Header shape.configuration shape.logT :=
  ⟨shape.logKRam, finalPc, shape.records⟩

/-- This is the address of byte `b` in RAM word `w`.
Word indices start at zero at the lowest address of the RAM window.
Each word occupies eight consecutive addresses. -/
def ramByteAddress {configuration : Configuration} (admitted : BaseAdmitted configuration)
    (word byte : ℕ) : ℕ :=
  admitted.lowestAddress.toNat + 8 * word + byte

/-- The byte at index `b` comes from bits `8b` through `8b + 7` of a 64-bit word.
Byte zero contains the eight least significant bits. -/
def wordByte (value : Word) (byte : ℕ) : BitVec 8 :=
  (value >>> (8 * byte)).setWidth 8

/-- The RAM image specifies the initial byte at each address in the RAM window.
Address `lowestAddress + 8 * w + b` holds byte `b` of initial RAM word `w`.
The initial words combine the program image and public inputs by XOR. Addresses outside the window
have no byte. -/
def ramImage {configuration : Configuration} (admitted : BaseAdmitted configuration)
    (address : ℕ) : Option (BitVec 8) :=
  let start := ramByteAddress admitted 0 0
  let offset := address - start
  let word := offset / 8
  let byte := offset % 8
  if inside : start ≤ address ∧ word < 2 ^ admitted.logKRam then
    some (wordByte (admitted.initialRam ⟨word, inside.2⟩) byte)
  else none

/-- The source program must agree with both the program table and the initial RAM image.
Trusted preprocessing establishes this condition. Configured admission does not establish it.
The fields of `ConfiguredProgram` constrain the table and the image separately.
No check relates the bytes at a listed PC to the instruction that produced its row.
The proof needs the source instructions because `FENCE` and `LUI x0, 0` both produce the same
no-op row.
Only the code bytes distinguish them.
`crates/binary-jolt-arith/src/bytecode/lower.rs::Bytecode::source_row` -/
structure SourceProgram (configuration : Configuration) (admitted : BaseAdmitted configuration)
    (source : Program) : Prop where
  /-- Each listed instruction must produce the valid row at its PC under the selected
  configuration.
  An M instruction with a nonzero destination produces an `ADVICE` row. The prover uses this
  row for the M record. -/
  lowers : ∀ pc instruction, source pc = some instruction →
    ∃ k row, rowIndex admitted.pub pc = some k ∧
      Rv64i.Configured.lower configuration admitted.lowestAddress.toBitVec pc instruction =
        some row ∧ Constraints.Run.StoresRow configuration admitted.pub k row
  /-- Each valid row must correspond to a listed instruction. The extractor needs this instruction
  to replay the cycle. -/
  listed : ∀ pc k, rowIndex admitted.pub pc = some k → admitted.pub.valid k = true →
    (source pc).isSome = true
  /-- The four bytes at each listed PC must satisfy `SourceDecodes`. For the private
  success marker this checks the word directly. No Sail fetch at the halt is required. -/
  decodes : ∀ pc instruction, source pc = some instruction →
    CodeAt (ramImage admitted) pc instruction

/-- An instance is the public input for a proof of a given shape.
The verifier checks the statement and the header at the declared trace exponent.
Trusted preprocessing supplies the source program and the public program digest.
Completeness uses the final PC of the run. Soundness requires the extracted run to halt at
that PC.
`crates/binary-jolt-verifier/src/proof.rs::check_trace_exponent` -/
structure Instance (shape : Shape) where
  /-- The public statement specifies the program and memory layout. It also specifies the public
  inputs and outputs and the panic flag. -/
  statement : ConfiguredStatement shape.configuration
  /-- The source program gives the instruction at each listed PC. -/
  source : Program
  /-- The final PC is the address of the halt that the prover reports in the header. -/
  finalPc : UInt64
  /-- The verifier uses the result of admission to select the public tables and the protocol
  schedule. -/
  admitted : Admitted shape.registration shape.logT
  /-- The verifier must accept the statement and header with this placement and BitZ plan.
  This check fixes the parameters for every batch.
  `crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
  accepted : admitHeader shape.registration statement (shape.header finalPc)
    shape.placement shape.bitzPlan = .ok admitted
  /-- The program table must have the size that the shape specifies. The verifier uses this size
  for program queries. -/
  bytecodeExponent : statement.program.logKBytecode = shape.logKBytecode
  /-- The source instructions must match the table and the RAM image. This condition justifies
  replay from the committed rows. -/
  sourceProgram : SourceProgram shape.configuration admitted.base source
  /-- Trusted preprocessing must compute the public program digest from this program and source.
  The digest binds the entry PC.
  `crates/binary-jolt-verifier/src/program.rs::PublicProgram::new` -/
  digestMatches : statement.program.DigestMatches source

/-- This header contains the size fields of the shape and the final PC of the instance. -/
abbrev Instance.header {shape : Shape} (inst : Instance shape) :
    Header shape.configuration shape.logT :=
  shape.header inst.finalPc

/-- The base admission result contains the public data that the verifier checked before it
selected the placement. -/
abbrev Instance.base {shape : Shape} (inst : Instance shape) :
    BaseAdmitted shape.configuration :=
  inst.admitted.base

end BinaryJoltQed.Spec
