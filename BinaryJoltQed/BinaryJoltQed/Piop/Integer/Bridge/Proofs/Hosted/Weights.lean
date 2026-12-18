import BinaryJoltQed.Piop.Integer.Bridge.Defs.Hosted.Openings
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Endpoint

/-!
# Matching the weights of the sparse reports

The record point determines the full native weight tensor. The reported value
loses the public contribution of the dummy suffix before registration.

## Main definitions

* `primitive` routes a native endpoint and retains the original weight and value.

## Main results

* `comparison_keys` accounts for both reads of a complemented divisor.
* `position_digit` accounts for the position of a dummy record.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge.HostedProofs

open Records Verifier.Transcript
open private dummy_fields from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Endpoint

/-- Only the native endpoints go to the bridge. The other endpoints remain
on the advice commitment.
`crates/binary-jolt-verifier/src/bitz/leaves.rs::NormalizedLeaves::append_sparse` -/
def primitive (claim : MEndpoint) : Option PrimitiveEndpoint :=
  claim.source.router.map fun source =>
    ⟨claim.opcode, source.sourceId, claim.weight, claim.value⟩

variable (block : Block) (record : Fin block.logCapacity → F128)

/-- The two registrations use the same mass of the public suffix. -/
private theorem native_weight (source : MSource) (router : CycleSource)
    (native : source.router = some router)
    (weights : Fin 64 → F128) (value dummy : F128)
    (padding : (∑ bit, weights bit * source.read (dummyRecord block.opcode) bit) = dummy) :
    primitive (liveEndpoint block source record weights value) =
      some (sparseEndpoint block router.sourceId record weights value dummy) := by
  simp only [primitive, liveEndpoint, native, Option.isSome_some, ↓reduceIte,
    Option.map_some, sparseEndpoint, liveMass]
  subst dummy
  rfl

/-- The dummy right word is zero, including when the weight reads its sign. -/
theorem right_word (weights : Fin (2 ^ wordBits) → F128) (value : F128) :
    primitive (liveEndpoint block (.word .rs2) record weights value) =
      some (sparseEndpoint block .rs2 record weights value 0) := by
  apply native_weight block record _ .rs2 rfl
  simp [MSource.read, MRecord.word, (dummy_fields block.opcode).2.1, boolField]

/-- The left key is the destination for unsigned remainder and advice otherwise. -/
theorem left_word (point : Fin 6 → F128) (value : F128)
    (active : SparseShape.hasComparison block.opcode) :
    primitive (keyEndpoint block record point (comparisonOf block.opcode).left value) =
      if block.opcode.shape = .remu then
        some (sparseEndpoint block .rdOut record (divisorWeights block.opcode point) value 0)
      else none := by
  by_cases remainder : block.opcode.shape = .remu
  · have keys : (comparisonOf block.opcode).left = .word .rd ∧
        (comparisonOf block.opcode).target = .divisor := by
      generalize block.opcode = opcode at *
      rcases opcode with op | op <;> cases op <;> first | exact ⟨rfl, rfl⟩ | contradiction
    rw [ite_eq_left remainder, keys.1, keyEndpoint]
    have low : divisorWeights block.opcode point = fun bit : Fin 64 =>
        if bit.val < block.opcode.width then cubeWeight point bit else 0 := by
      funext bit
      simp [divisorWeights, keys.2]
    rw [low]
    apply native_weight block record _ .rdOut rfl
    simp [MSource.read, MRecord.word, (dummy_fields block.opcode).2.2.2.2 remainder, boolField]
  · rw [ite_eq_right remainder]
    have advice : (comparisonOf block.opcode).left = .word .advice := by
      generalize block.opcode = opcode at *
      rcases opcode with op | op <;> cases op <;> first | rfl | contradiction
    rw [advice]
    rfl

/-- A complemented right key adds the entire low-word mass to its sign bit. -/
theorem comparison_keys (point : Fin 6 → F128) (value : F128)
    (active : SparseShape.hasComparison block.opcode) :
    primitive (keyEndpoint block record point (comparisonOf block.opcode).right value) =
      some (sparseEndpoint block .rs2 record (divisorWeights block.opcode point) value 0) := by
  have kind : (comparisonOf block.opcode).right =
      if (comparisonOf block.opcode).target = .signedDivisor then .complement .rs2 .rs2
      else .word .rs2 := by
    generalize block.opcode = opcode at *
    rcases opcode with op | op <;> cases op <;> first | rfl | contradiction
  have width : block.opcode.width ≤ 64 := by cases block.opcode <;> simp [MOpcode.width]
  have mass := liveMass_eq_sum point width
  rw [kind]
  split <;> rename_i target <;> rw [keyEndpoint, right_word]
  all_goals
    apply congrArg (fun weights : Fin 64 → F128 => some (sparseEndpoint block .rs2 record weights value 0))
    funext bit
    simp [divisorWeights, target]
  unfold liveMass at mass
  rw [mass]

/-- The keys-differ flag is zero on a dummy record. -/
theorem keys_differ (value : F128) :
    primitive (liveEndpoint block (.flag .keysDiffer) record
      (fun bit => if bit.val = 0 then 1 else 0) value) =
      some (sparseEndpoint block .keysDiffer record (fun bit => if bit = 0 then 1 else 0)
        value 0) := by
  simp only [Fin.val_eq_zero_iff]
  apply native_weight block record _ .keysDiffer rfl
  simp [MSource.read, MRecord.flag, (dummy_fields block.opcode).2.2.1, boolField]

/-- Every dummy divisor is zero, so its flag contributes one. -/
theorem zero_divisor (value : F128) (active : SparseShape.hasComparison block.opcode) :
    primitive (liveEndpoint block (.flag .zeroDivisor) record
      (fun bit => if bit.val = 0 then 1 else 0) value) =
      some (sparseEndpoint block .shouldBranch record (fun bit => if bit = 0 then 1 else 0)
        value 1) := by
  simp only [Fin.val_eq_zero_iff]
  apply native_weight block record _ .shouldBranch rfl
  simp [MSource.read, MRecord.flag, (dummy_fields block.opcode).2.2.2.1 active, boolField]

/-- Each dummy digit selects the equality weight at zero. -/
theorem position_digit (digit : Fin 2) (point : Fin 3 → F128) (value : F128) :
    primitive (liveEndpoint block (.digit digit) record
      (fun bit => if bit.val < 8 then cubeWeight point bit else 0) value) =
      some (sparseEndpoint block (.positionOneHot digit) record
        (fun bit => if bit.val < 8 then cubeWeight point bit else 0) value
        (cubeWeight point 0)) := by
  apply native_weight block record _ (.positionOneHot digit) rfl
  rw [Finset.sum_eq_single (0 : Fin 64)]
  · simp [MSource.read, (dummy_fields block.opcode).1]
  · intro bit _ nonzero
    have ne : 0 ≠ bit.val := fun eq => nonzero (Fin.ext eq.symm)
    simp [MSource.read, (dummy_fields block.opcode).1, ne]
  · simp

end BinaryJoltQed.Piop.Integer.Bridge.HostedProofs
