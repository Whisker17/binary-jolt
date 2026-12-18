import BinaryJoltQed.Verifier.Commitment.Whir.Defs.WHat

/-!
# Normalization of the subspace polynomials

Each normalized subspace polynomial takes the value one at the raw basis vector of its index:
$\hat W_l(\beta_l) = 1$ for $l \le 32$. This is what makes the generated constants `steps`
correct. The kernel checks all 33 cases by evaluation. It computes the recurrence on natural
numbers, using CompPoly's proved reduction of carry-less products.

## Main results

* `wHat_basis`: $\hat W_l(\beta_l) = 1$ for every $l < 33$.
-/

namespace BinaryJoltQed.Verifier.Whir

open BF128Ghash BinaryField

private def product (a b : Nat) : Nat :=
  Fast.ghashReduceNat (carryLessMulNat a b 128)

private def coordinate : Nat → Nat → Nat
  | 0, x => x
  | l + 1, x =>
    let previous := coordinate l x
    product (steps[l]!).toBitVec.toNat (product previous previous ^^^ previous)

private theorem toNat_wHat (l : Nat) (z : Transcript.F128) :
    (wHat l z).toBitVec.toNat = coordinate l z.toBitVec.toNat := by
  induction l with
  | zero => rfl
  | succ l ih =>
    simp only [wHat, coordinate, toBitVec_mul, toBitVec_add, toNat_reduce_clMul, toNat_clMul,
      BitVec.toNat_xor, ih, product]

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 20000 in
private theorem normalized_basis : ∀ l : Fin 33,
    coordinate l.val (rawBasis l.val).toBitVec.toNat = 1 := by
  decide +kernel

/-- Each normalized subspace polynomial $\hat W_l$ equals one at its raw basis vector
$\beta_l$, for every $l < 33$. The bound covers the 32 generated constants and $l = 0$. -/
theorem wHat_basis : ∀ l < 33, wHat l (rawBasis l) = 1 := by
  intro l hBound
  apply toBitVec_injective
  apply BitVec.eq_of_toNat_eq
  rw [toNat_wHat]
  exact normalized_basis ⟨l, hBound⟩

end BinaryJoltQed.Verifier.Whir
