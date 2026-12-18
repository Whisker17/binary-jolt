import BinaryJoltQed.Piop.Composition.Defs.Rounds

/-!
# Windows of the sparse outer members

The opcode selects the comparison or decoder window of a block. A sign-extension
claim alone adds no member. The optional auxiliary member follows the blocks.

## Main definitions

* `blockWindows` gives the round degrees and report sizes of one block.
* `sparseWindows` lists the members in outer host order.
* `windowKey` forgets only a member's degree positivity proof.

## Main results

`LivePlan.member_windows` connects these public windows to the actual host.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Hosted Integer Integer.Records

/-- The comparison binds the bit and position before the record. A decoder binds
the bits of its opcode and the position before the record.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparsePrologue::draw` -/
def blockWindows (block : Block) : List MemberShape :=
  let comparison : MemberShape :=
    ⟨12 + block.logCapacity, fun round =>
      if round.val < 6 then 3 else if round.val < 12 then 2 else 5,
      fun _ => by split_ifs <;> decide, (comparisonOf block.opcode).target.endpointCount, false⟩
  let decoderPrefix := decoderBitVariables block.opcode + 6
  let decoder : MemberShape :=
    ⟨decoderPrefix + block.logCapacity, fun round => if round.val < decoderPrefix then 2 else 4,
      fun _ => by split <;> decide, 3, false⟩
  (if SparseShape.hasComparison block.opcode then [comparison] else []) ++
    (if SparseShape.hasDecoder block.opcode then [decoder] else [])

/-- The auxiliary report, when present, supplies all 128 partials.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def sparseWindows (shape : SparseShape) : List MemberShape :=
  shape.blocks.flatMap blockWindows ++
    shape.auxiliary.toList.map fun auxiliary =>
      ⟨auxiliary.variableCount, fun _ => 2, fun _ => by decide, 2 ^ auxiliaryPartialBits, false⟩

/-- The fields which determine the rounds, terminal message and deferral of a member. -/
def windowKey (member : MemberShape) : Σ rounds : ℕ, (Fin rounds → ℕ) × ℕ × Bool :=
  ⟨member.windowLength, member.degrees, member.outputCount, member.defers⟩

/-- The sparse prologue closes each member on its own report. -/
def reportKey (member : HostedMemberData) : Σ rounds : ℕ, (Fin rounds → ℕ) × ℕ × Bool :=
  ⟨member.variableCount, member.degrees, member.endpointCount, false⟩

end BinaryJoltQed.Piop.Composition
