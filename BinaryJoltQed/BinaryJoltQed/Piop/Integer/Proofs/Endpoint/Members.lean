import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Values

/-!
# Hosted member reports in wire order

The decoder and comparison reports agree with the hosted outputs in wire order, including the
final sign for signed comparisons.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript

namespace Endpoints

variable {rounds : ℕ} (point : Fin rounds → F128)

/-- Read the member's actual output vector at its own tail window. -/
noncomputable def expected (member : HostedMemberData) : List F128 :=
  List.ofFn (member.endpoints (tailPoint member.variableCount point))

/-- Equality of lists of the prescribed length checks exactly the sent coordinates. -/
private theorem report_iff (member : HostedMemberData) (values : List F128)
    (len : values.length = member.endpointCount) :
    values = expected point member ↔ ∀ i : Fin member.endpointCount,
      values.getD i.val 0 = member.endpoints (tailPoint member.variableCount point) i := by
  constructor
  · rintro rfl i
    simp [expected, List.getD_eq_getElem?_getD, i.isLt]
  · intro h
    apply List.ext_getElem (by simp [len, expected])
    intro i hi _
    simpa [expected, List.getD_eq_getElem?_getD, hi] using h ⟨i, len ▸ hi⟩

variable (plan : ConfiguredLayout) (records : MOpcode → ℕ → MRecord)

/-- The first list contains words and flags, the second the two position digits. -/
def MemberValid (pair : List MEndpoint × List MEndpoint) : Prop :=
  (∀ c ∈ pair.1, Valid plan records c) ∧ ∀ c ∈ pair.2, Valid plan records c

variable (block : Block) (mem : block ∈ plan.layout.classBlocks)
  (values : List F128)

include mem

-- CHECK: bitz/sparse/endpoints.rs::live_weight uses the block's live count for decoder advice.
/-- The three decoder values are the advice word and both position digits. -/
theorem decoderReport (present : SparseShape.hasDecoder block.opcode = true)
    (pieces : List (DecoderPiece × SparseField × SparseField)) (len : values.length = 3) :
    MemberValid plan records (memberEndpoints point block values) ↔
    values = expected point (decoderMember block.opcode block.logCapacity
      (recordAt plan.layout.counts records block.opcode) pieces block.records) := by
  rw [report_iff _ _ _ len]
  unfold memberEndpoints
  rw [present]
  change _ ↔ ∀ i : Fin 3, _
  simp only [MemberValid, ↓reduceIte, List.ofFn_succ, List.ofFn_zero,
    List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true,
    Fin.forall_fin_succ, Fin.forall_fin_zero]
  rw [decoder_iff plan records block mem, digit_iff plan records block mem,
    digit_iff plan records block mem]
  rfl

omit mem in
/-- Reorder the word, flag and digit tests to recover all seven unsigned values. -/
private theorem unsignedOrder (a b c d e f g : Prop) :
    ((a ∧ b ∧ c ∧ f ∧ g) ∧ d ∧ e) ↔ (a ∧ b ∧ c ∧ d ∧ e ∧ f ∧ g) := by tauto

omit mem in
/-- The signed wire includes the sign after the other seven values. -/
private theorem signedOrder (a b c d e f g h : Prop) :
    (((a ∧ b ∧ c ∧ f ∧ g) ∧ h) ∧ d ∧ e) ↔ (a ∧ b ∧ c ∧ d ∧ e ∧ f ∧ g ∧ h) := by tauto

-- CHECK: `crates/binary-jolt-verifier/src/bitz/sparse.rs::EndpointValues::comparison`
-- selects seven or eight values before registration.
/-- The comparison wire omits the last sign exactly for the unsigned target. -/
theorem comparisonReport (absent : SparseShape.hasDecoder block.opcode = false)
    (tau : Fin block.logCapacity → F128) (xi : Fin 6 → F128) (alpha beta : F128)
    (len : values.length = (comparisonOf block.opcode).target.endpointCount) :
    MemberValid plan records (memberEndpoints point block values) ↔
    values = expected point (wireMember ((comparisonOf block.opcode).target != .signedDivisor)
      (comparisonMember block.opcode block.logCapacity
        (recordAt plan.layout.counts records block.opcode) tau xi alpha beta block.records)) := by
  let k := subPoint (tailPoint (12 + block.logCapacity) point) 6 6
  have keys := comparisonKeys block.opcode
  unfold memberEndpoints
  rw [absent]
  simp only [MemberValid, Bool.false_eq_true, ↓reduceIte,
    List.ofFn_succ, List.ofFn_zero, List.forall_mem_append, List.forall_mem_cons,
    List.not_mem_nil, false_implies, implies_true, and_true]
  rw [key_iff plan records block mem _ _ _ keys.1, key_iff plan records block mem _ _ _ keys.2,
    key_iff plan records block mem _ _ _ keys.2, digit_iff plan records block mem,
    digit_iff plan records block mem, scalar_iff plan records block mem _ (subPoint k 0 0) _
      0 (by decide), scalar_iff plan records block mem _ (subPoint k 0 0) _ 0 (by decide)]
  rw [report_iff _ _ _ len]
  dsimp only [wireMember, comparisonMember]
  cases target : (comparisonOf block.opcode).target with
  | signedDivisor =>
    simp only [↓reduceIte, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
      and_true, LessThanTarget.endpointCount, Fin.forall_fin_succ, Fin.forall_fin_zero]
    rw [scalar_iff plan records block mem _ (subPoint k 0 0) _ _ (signBound block.opcode)]
    apply signedOrder
  | divisor =>
    simp only [LessThanTarget.endpointCount, reduceCtorEq, ↓reduceIte, List.not_mem_nil,
      false_implies, implies_true, Fin.forall_fin_succ, Fin.forall_fin_zero, and_true]
    apply unsignedOrder

end Endpoints

end BinaryJoltQed.Piop.Integer
