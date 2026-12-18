import BinaryJoltQed.Piop.Integer.Proofs.Tape
import BinaryJoltQed.Piop.Integer.Proofs.Sieve

/-!
# The mean cost of a candidate

The sieve bounds the number of candidates requiring strong tests. The prime count
gives a lower bound on the number of candidates that can end the search.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

open Finset
open scoped Classical

/-- The factor on search risk for one candidate, including the allowance for rare composites. -/
noncomputable def weight (n : ℕ) : ℝ :=
  1 + 0.06 * (if ¬ HasSmallPrimeFactor n then 1 else 0) -
    1.04 * (if n.Prime then 1 else 0) + 5 * (if Rare n then 1 else 0)

/-- Every prime in the interval occurs at its unique odd offset. -/
private theorem prime_offsets (i : SamplingInterval) :
    i.primeCountLower ≤ ((range i.oddCount).filter fun v => (cand i v).Prime).card := by
  have hoffset (p : ℕ) (hp : p ∈ (Ico i.low i.high).filter Nat.Prime) :
      (p - i.low) / 2 < i.oddCount ∧ cand i ((p - i.low) / 2) = p := by
    obtain ⟨hmem, hprime⟩ := mem_filter.mp hp
    obtain ⟨hl, hu⟩ := mem_Ico.mp hmem
    have := i.low_ge
    obtain ⟨x, hx⟩ := hprime.odd_of_ne_two (by omega)
    obtain ⟨y, hy⟩ := i.low_even
    obtain ⟨z, hz⟩ := i.high_even
    unfold SamplingInterval.oddCount cand
    omega
  refine i.prime_count_lower_le.trans (card_le_card_of_injOn (fun p => (p - i.low) / 2) ?_ ?_)
  · intro p hp
    obtain ⟨hbound, hval⟩ := hoffset p hp
    exact mem_filter.mpr ⟨mem_range.mpr hbound, hval.symm ▸ (mem_filter.mp hp).2⟩
  · intro p hp q hq heq
    exact (hoffset p hp).2.symm.trans ((congrArg (cand i) heq).trans (hoffset q hq).2)

/-- Average the candidate factors using the sieve, prime and exceptional-set bounds. -/
theorem weight_le (hCount : PublishedPrimeCountBound) (rank : Fin 12) (choice : Fin 5) :
    let i := publishedInterval hCount rank choice
    i.oddCount ≤ 45 * i.primeCountLower →
    mean i.oddCount (fun v => if Rare (cand i v) then 1 else 0) ≤ 0.00001 →
    mean i.oddCount (fun v => weight (cand i v)) ≤ 0.992 := by
  intro i hdense hrare
  have hpos : (0 : ℝ) < i.oddCount := by
    have h := i.low_lt_high
    obtain ⟨y, hy⟩ := i.low_even
    obtain ⟨z, hz⟩ := i.high_even
    exact_mod_cast (show 0 < i.oddCount by unfold SamplingInterval.oddCount; omega)
  have hsieve : (100 : ℝ) * ((range i.oddCount).filter fun v =>
      ¬ HasSmallPrimeFactor (cand i v)).card ≤ 25 * i.oddCount := by
    exact_mod_cast sieve_survivors_le hCount rank choice
  have hprime : (i.oddCount : ℝ) ≤ 45 * ((range i.oddCount).filter fun v =>
      (cand i v).Prime).card := by
    exact_mod_cast hdense.trans (Nat.mul_le_mul_left 45 (prime_offsets i))
  unfold mean at hrare ⊢
  rw [div_le_iff₀ hpos] at hrare ⊢
  simp only [weight, sum_add_distrib, sum_sub_distrib, ← mul_sum, sum_const,
    card_range, nsmul_eq_mul, mul_one, sum_boole] at hrare ⊢
  linarith only [hrare, hsieve, hprime]

end BinaryJoltQed.Piop.Integer.Risk
