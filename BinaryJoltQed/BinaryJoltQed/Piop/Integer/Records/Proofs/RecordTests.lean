import BinaryJoltQed.Piop.Integer.Records.Proofs.DrawTests
import BinaryJoltQed.Piop.Integer.Records.Proofs.Sparse

/-!
# Comparison and sign-extension checks as polynomials in the verifier's draws

For a block with $2^m$ records, the comparison and sign-extension checks have total degree at
most $m+7$ and $m+6$, respectively.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Integer.Records.DrawProof

variable {n d start m : ℕ}

/-- Prescribe both points in a block, and the two extra scalars when present. -/
private theorem prescribe (fit : start + m + 6 ≤ n) (tau : Fin m → SparseField)
    (xi : Fin 6 → SparseField) (a b : SparseField) :
    ∃ x : Fin n → SparseField, drawRange x start m = tau ∧ drawRange x (start + m) 6 = xi ∧
      (start + m + 8 ≤ n → drawAt x (start + m + 6) = a ∧ drawAt x (start + m + 7) = b) := by
  let x := fun i : Fin n =>
    if h : i.val - start < m then tau ⟨i.val - start, h⟩
    else if h : i.val < start + m + 6 then xi ⟨i.val - (start + m), by omega⟩
    else if i.val = start + m + 6 then a else b
  refine ⟨x, ?_, ?_, ?_⟩
  · funext j
    simp [drawRange, drawAt, x, show start + j.val < n by omega, j.isLt]
  · funext j
    simp [drawRange, drawAt, x, show start + m + j.val < n by omega, j.isLt,
      show ¬ start + m + j.val - start < m by omega]
  · intro h
    simp [drawAt, x, show start + m + 6 < n by omega, show start + m + 7 < n by omega,
      show ¬ start + m + 6 - start < m by omega, show ¬ start + m + 7 - start < m by omega]

/-- Equality to a fixed point is affine in each coordinate of the challenge. -/
private theorem point_degree (offset : ℕ) (y : Fin m → SparseField) :
    Low m (fun x : Fin n → SparseField => pointEq (drawRange x offset m) y) := by
  unfold pointEq drawRange
  apply Low.product
  intro i
  have h := Low.draw (n := n) (offset + i.val)
  exact (h.scale _).add (((Low.const _).sub h).scale _)

/-- A Boolean vertex weight uses one affine factor per draw. -/
private theorem vertex_degree (offset j : ℕ) :
    Low m (fun x : Fin n → SparseField => cubeWeight (drawRange x offset m) j) := by
  unfold cubeWeight drawRange
  apply Low.product
  intro i
  by_cases h : j.testBit i.val
  · simp only [h, ↓reduceIte]
    exact Low.draw _
  · simp only [h, Bool.false_eq_true, ↓reduceIte]
    exact (Low.const _).sub (Low.draw _)

/-- Only the equality weights and the two mixing scalars vary in the comparison sum. -/
private theorem comparison_degree (op : MOpcode) (r : ℕ → MRecord) (offset m live : ℕ) :
    Low (m + 7) (fun x : Fin n → SparseField => cubeSum (comparisonMember op m r
      (drawRange x offset m) (drawRange x (offset + m) 6) (drawAt x (offset + m + 6))
      (drawAt x (offset + m + 7)) live).summand) := by
  dsimp only [cubeSum, comparisonMember]
  apply Low.sum
  intro i
  refine (point_degree offset _).mul (Low.add ?_ ?_)
  · exact (((Low.draw _).mul (point_degree (m := 6) _ _)).scale _).scale _
  · exact (((Low.draw _).scale _).scale _).mono (by decide)

/-- The comparison member tests all rows with degree at most the row dimension plus seven. -/
theorem comparison_test {op : MOpcode} {c : Comparison} (hc : op.integerClass.comparison = some c)
    (fit : start + m + 8 ≤ n) (degree : m + 7 ≤ d) (r : ℕ → MRecord) (live : ℕ) :
    Test d (∀ i < 2 ^ m, c.Holds op.width (r i)) (fun x : Fin n → SparseField =>
      MemberClaimHolds (comparisonMember op m r (drawRange x start m)
        (drawRange x (start + m) 6) (drawAt x (start + m + 6)) (drawAt x (start + m + 7)) live)) := by
  refine Test.eq ((comparison_degree op r start m live).mono degree) (Low.const 0)
    (fun _ => Iff.rfl) ?_
  rw [comparisonMember_claim_iff op c hc]
  constructor
  · exact fun h x => h _ _ _ _
  · intro h tau xi a b
    obtain ⟨x, ht, hx, extra⟩ := prescribe (n := n) (start := start) (by omega) tau xi a b
    obtain ⟨ha, hb⟩ := extra fit
    rw [← ht, ← hx, ← ha, ← hb]
    exact h x

/-- Sign extension tests the record and bit axes with a multilinear weight. -/
theorem sign_test {bit : ℕ} (small : bit < 64) (fit : start + m + 6 ≤ n)
    (degree : m + 6 ≤ d) (r : ℕ → MRecord) :
    Test d (∀ i < 2 ^ m, SignExtended bit (r i).rd) (fun x : Fin n → SparseField =>
      signExtensionClaim bit m r (drawRange x start m) (drawRange x (start + m) 6) = 0) := by
  refine Test.eq (f := fun x => signExtensionClaim bit m r (drawRange x start m)
    (drawRange x (start + m) 6)) (Low.mono ?_ degree) (Low.const 0) (fun _ => Iff.rfl) ?_
  · unfold signExtensionClaim
    apply Low.sum
    intro i
    refine (vertex_degree start _).mul ?_
    apply Low.sum
    intro j
    exact (vertex_degree _ _).scale _
  · rw [signExtensionClaim_iff bit small]
    constructor
    · exact fun h x => h _ _
    · intro h tau xi
      obtain ⟨x, ht, hx, _⟩ := prescribe fit tau xi 0 0
      rw [← ht, ← hx]
      exact h x

end BinaryJoltQed.Piop.Integer.Records.DrawProof
