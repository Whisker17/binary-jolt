import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Bounds
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse.Columns

/-!
# Recovering the member reports from registered claims

The registered claims recover the decoder, comparison and auxiliary reports, including the
optional sign of a signed comparison.
-/

namespace BinaryJoltQed.Piop.Integer.Records.SparseProof

variable {o : SparseOracle} {b : Block} {r : ℕ → MRecord}

/-- Registration of a member accepts precisely its honest endpoint vector. -/
def HonestReport (o : SparseOracle) (m : HostedMemberData) : Prop :=
  ∀ x v, (∀ c ∈ m.register x v, c.Holds o) ↔ v = m.endpoints x

/-- Three separate decoder checks are equality of its three-entry report. -/
private theorem decoder_report (read : BlockRead o b r)
    (ps : List (DecoderPiece × SparseField × SparseField)) :
    HonestReport o (decoderMember b.opcode b.logCapacity r ps b.records) := by
  intro x v
  dsimp only [decoderMember, registerDecoder]
  rw [List.forall_mem_cons, advice_claim read, positions read]
  constructor
  · rintro ⟨a, l, h⟩
    funext j
    change Fin 3 at j
    fin_cases j
    · exact a
    · exact l
    · exact h
  · rintro rfl
    exact ⟨rfl, rfl, rfl⟩

/-- The optional sign accounts for the difference between seven- and eight-entry vectors. -/
private theorem comparison_vector (t : LessThanTarget) (s : Fin 8 → SparseField)
    (v : Fin t.endpointCount → SparseField) :
    (((drawAt v 0 = s 0 ∧ drawAt v 1 = s 1 ∧ drawAt v 2 = s 2 ∧
        drawAt v 5 = s 5 ∧ drawAt v 6 = s 6) ∧
      (if t = .signedDivisor then drawAt v 7 = s 7 else True)) ∧
      drawAt v 3 = s 3 ∧ drawAt v 4 = s 4) ↔
      v = fun i => s (Fin.ofNat 8 i.val) := by
  cases t <;> simp only [reduceCtorEq, ↓reduceIte] <;> constructor
  · rintro ⟨⟨⟨a, b, c, f, g⟩, _⟩, d, e⟩
    funext i
    change Fin 7 at i
    fin_cases i <;> assumption
  · rintro rfl
    exact ⟨⟨⟨rfl, rfl, rfl, rfl, rfl⟩, trivial⟩, rfl, rfl⟩
  · rintro ⟨⟨⟨a, b, c, f, g⟩, h⟩, d, e⟩
    funext i
    change Fin 8 at i
    fin_cases i <;> assumption
  · rintro rfl
    exact ⟨⟨⟨rfl, rfl, rfl, rfl, rfl⟩, rfl⟩, rfl, rfl⟩

/-- Only the signed target registers a divisor sign. -/
private theorem optional_sign (read : BlockRead o b r) (x : Fin b.logCapacity → SparseField)
    (y : Fin 0 → SparseField) (t : LessThanTarget) (v : SparseField) :
    (∀ c : SparsePending, c ∈ (match t with
      | .divisor => ([] : List SparsePending)
      | .signedDivisor => [registerColumn b.opcode b.records x (.word .rs2)
        (fun bit => if bit.val = b.opcode.width - 1 then 1 else 0) v]) → c.Holds o) ↔
    if t = .signedDivisor then v = jointAt x y (comparisonSource b.opcode r 7) else True := by
  cases t
  · simp
  · rw [List.forall_mem_singleton]
    exact scalar_claim read x y (.word .rs2) (sign_fits b.opcode) v

/-- The three key evaluations, flags and digits give the comparison report in wire order. -/
private theorem comparison_report (read : BlockRead o b r) (tau : Fin b.logCapacity → SparseField)
    (xi : Fin 6 → SparseField) (a c : SparseField) :
    HonestReport o (comparisonMember b.opcode b.logCapacity r tau xi a c b.records) := by
  intro x v
  change Fin (12 + b.logCapacity) → SparseField at x
  change Fin (comparisonOf b.opcode).target.endpointCount → SparseField at v
  let k := subPoint x 6 6
  let scalar := subPoint k 0 0
  let target := (comparisonOf b.opcode).target
  have keys := catalog_keys b.opcode
  dsimp only [comparisonMember, registerComparison]
  rw [List.forall_mem_append, List.forall_mem_append, positions read,
    List.forall_mem_cons, List.forall_mem_cons, List.forall_mem_cons, List.forall_mem_cons,
    List.forall_mem_singleton, key_claim read _ _ _ keys.1, key_claim read _ _ _ keys.2,
    key_claim read _ _ _ keys.2, scalar_claim read _ scalar (.flag .keysDiffer) (by decide : 0 < 64),
    scalar_claim read _ scalar (.flag .zeroDivisor) (by decide : 0 < 64)]
  have sign := optional_sign read (subPoint x 12 b.logCapacity) scalar target (drawAt v 7)
  exact (and_congr (and_congr Iff.rfl sign) Iff.rfl).trans
    (comparison_vector target (comparisonValues b.opcode b.logCapacity r x) v)

/-- Joining the high column bit and row coordinates reproduces the partial's point. -/
private theorem upper_point {n : ℕ} (x : Fin n → SparseField) (fit : 8 ≤ n) (t : ℕ → SparseField) :
    let y := fun j : Fin (1 + (n - 8)) =>
      if j.val = 0 then subPoint x 0 8 7 else drawAt (subPoint x 8 (n - 8)) (j.val - 1)
    multilinearAt y (fun k => t k) =
      multilinearAt (subPoint x auxiliaryPartialBits (n - auxiliaryPartialBits)) (fun k => t k) := by
  intro y
  have len : n - auxiliaryPartialBits = 1 + (n - 8) := by unfold auxiliaryPartialBits; omega
  rw [len]
  suffices y = subPoint x auxiliaryPartialBits (1 + (n - 8)) by rw [this]
  funext j
  by_cases zero : j.val = 0
  · have hz : j = 0 := Fin.ext zero
    simp [y, hz, subPoint, auxiliaryPartialBits, show 7 < n by omega]
  · simp only [y, ite_eq_right zero, drawAt, dite_eq_left (show j.val - 1 < n - 8 by omega),
      subPoint, dite_eq_left (show 8 + (j.val - 1) < n by omega),
      dite_eq_left (show auxiliaryPartialBits + j.val < n by unfold auxiliaryPartialBits; omega)]
    apply congrArg x
    exact Fin.ext (show 8 + (j.val - 1) = 7 + j.val by omega)

/-- The auxiliary opening authenticates all partials, including the high column bit. -/
private theorem auxiliary_report (a : AuxiliaryShape) (fit : 8 ≤ a.variableCount)
    (t : ℕ → SparseField) (agree : ∀ i, t i = boolField (o.auxiliary i))
    (gamma values : Fin a.claimCount → SparseField) :
    HonestReport o (auxiliaryMember a t gamma values) := by
  intro x v
  change Fin a.variableCount → SparseField at x
  change Fin (2 ^ auxiliaryPartialBits) → SparseField at v
  dsimp only [auxiliaryMember, registerAuxiliary]
  rw [List.forall_mem_singleton, funext_iff]
  simp only [SparsePending.Holds]
  apply forall_congr'
  intro j
  simp only [agree]
  exact iff_of_eq (congrArg (v j = ·) (upper_point x fit
    (fun k => boolField (o.auxiliary (j.val + 2 ^ auxiliaryPartialBits * k)))))

/-- All entries of the sparse list inherit their block's agreement or the auxiliary agreement. -/
theorem reports {s : SparseShape} {src : SparseSources s}
    (fits : ∀ b ∈ s.blocks, b.records ≤ 2 ^ b.logCapacity)
    (aux : ∀ a ∈ s.auxiliary, 8 ≤ a.variableCount) (agree : o.Agrees s src)
    (u : PrologueInput s) (x : Fin s.drawCount → SparseField) :
    ∀ m ∈ s.sparseMembers u src x, HonestReport o m := by
  rw [SparseShape.sparseMembers, List.forall_mem_append]
  constructor
  · intro m hm
    obtain ⟨idx, _, found⟩ := List.mem_flatMap.mp hm
    split at found
    · contradiction
    · rename_i b lookup
      have read := read_block agree lookup (fits b (List.mem_of_getElem? lookup))
      rw [SparseShape.blockMembers, List.mem_append] at found
      rcases found with cmp | dec
      · split at cmp
        · rw [List.mem_singleton] at cmp
          subst m
          exact comparison_report read _ _ _ _
        · contradiction
      · split at dec
        · rw [List.mem_singleton] at dec
          subst m
          exact decoder_report read _
        · contradiction
  · split
    · simp
    · next a h =>
      rw [List.forall_mem_singleton]
      apply auxiliary_report _ (aux a h) _ agree.2

end BinaryJoltQed.Piop.Integer.Records.SparseProof
