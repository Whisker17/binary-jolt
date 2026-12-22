import Mathlib.Data.Fin.Basic

/-!
# Sources of virtual-operand claims

A virtual-operand claim weights the bits of native sources: register words, router lanes,
RAM words and the reflected high registers of a pair. Each source has a stable code, which
orders the gathers, and a shape. A word source has one value per word bit of a cycle, a scalar
source one value per cycle.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

/-- How a source depends on the word-bit coordinates.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceShape` -/
inductive Shape
  /-- A 64-bit word, one bit per word-bit vertex. -/
  | word
  /-- One value per cycle, constant in the bit coordinates. -/
  | scalar
  deriving DecidableEq, Repr

/-- The number of bit positions of a shape: 64 for a word and 1 for a scalar.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::TableBits` -/
def Shape.width : Shape → ℕ
  | .word => 64
  | .scalar => 1

/-- The native and primitive sources of the bridge.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId` -/
inductive SourceId
  /-- The first source-register word. -/
  | rs1Value
  /-- The second source-register word. -/
  | rs2Value
  /-- The destination-register word before the cycle. -/
  | rdPreValue
  /-- The branch opcode-lane bit. -/
  | branch
  /-- The destination-register word after the cycle. -/
  | rdOut
  /-- The committed `ShouldBranch` bit. -/
  | shouldBranch
  /-- The committed `JalrLowBit` bit. -/
  | jalrLowBit
  /-- The committed `KeysDiffer` bit. -/
  | keysDiffer
  /-- A shift-position digit as a word. -/
  | position (digit : Fin 2)
  /-- The `ADVICE` selector lane. -/
  | advice
  /-- The immediate word. -/
  | imm
  /-- A shift-position digit's one-hot indicators as a word. -/
  | positionOneHot (digit : Fin 2)
  /-- The RAM word before the cycle. -/
  | ramPre
  /-- The RAM word after the cycle. -/
  | ramPost
  /-- The global tag lane. -/
  | globalTag
  /-- The Xbigint lane. -/
  | bigintLane
  /-- The pair-gated read of the first source register with address bit zero flipped. -/
  | rs1Hi
  /-- The pair-gated read of the second source register with address bit zero flipped. -/
  | rs2Hi
  /-- The pair-gated read of the destination register with address bit zero flipped. -/
  | rdPreHi
  deriving DecidableEq, Repr

/-- The stable code of a source in the bridge statement. Gathers are sorted by it.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::code` -/
def SourceId.code : SourceId → ℕ
  | .rs1Value => 0
  | .rs2Value => 1
  | .rdPreValue => 2
  | .branch => 3
  | .rdOut => 4
  | .shouldBranch => 5
  | .jalrLowBit => 6
  | .keysDiffer => 7
  | .position digit => 8 + digit.val
  | .advice => 10
  | .imm => 11
  | .positionOneHot digit => 12 + digit.val
  | .ramPre => 14
  | .ramPost => 15
  | .globalTag => 16
  | .bigintLane => 17
  | .rs1Hi => 18
  | .rs2Hi => 19
  | .rdPreHi => 20

/-- The shape of a source.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceId::shape` -/
def SourceId.shape : SourceId → Shape
  | .rs1Value | .rs2Value | .rdPreValue | .rs1Hi | .rs2Hi | .rdPreHi | .rdOut | .imm
  | .position _ | .positionOneHot _ | .ramPre | .ramPost => .word
  | .branch | .shouldBranch | .jalrLowBit | .keysDiffer | .advice | .globalTag
  | .bigintLane => .scalar

/-- Every source in code order. -/
def SourceId.all : List SourceId :=
  [.rs1Value, .rs2Value, .rdPreValue, .branch, .rdOut, .shouldBranch, .jalrLowBit, .keysDiffer,
    .position 0, .position 1, .advice, .imm, .positionOneHot 0, .positionOneHot 1, .ramPre,
    .ramPost, .globalTag, .bigintLane, .rs1Hi, .rs2Hi, .rdPreHi]

end BinaryJoltQed.Piop.VirtualOperands
