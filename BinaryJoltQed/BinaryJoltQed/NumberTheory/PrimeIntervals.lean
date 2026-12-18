import BinaryJoltQed.NumberTheory.ChebyshevExplicit
import BinaryJoltQed.Piop.Integer.Defs.PrimePlan

/-!
# Unconditional prime counts for the sampling intervals

For each of the 60 intervals we divide a lower bound on the sum of prime
logarithms by an upper bound on the logarithm of any prime in the interval.
The resulting floors are smaller than the published ones.
-/

namespace BinaryJoltQed.Piop.Integer

open Finset Real Chebyshev BinaryJoltQed.NumberTheory

/-- For `U = 2^m` and lower endpoint `L`, the floor of
`(0.92 U - 1.11 L) / (0.6931471808 m)` after clearing decimals.
The endpoints come from `crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose`. -/
def chebyshevPrimeCountFloor (rank : Fin 12) (choice : Fin 5) : ℕ :=
  (92 * modulusHighAt rank - 111 * modulusLowAt rank choice) * 100000000 /
    ((128 - (rank.val + 1)) * 6931471808)

private theorem theta_sub_le_card {L U : ℕ} (h : L ≤ U) (hu : ¬ U.Prime) :
    θ U - θ L ≤ ((Ico L U).filter Nat.Prime).card * log U := by
  rw [theta_sub_eq (by exact_mod_cast h : (L : ℝ) ≤ U), Nat.floor_natCast, Nat.floor_natCast]
  have hs : (Ioc L U).filter Nat.Prime ⊆ (Ico L U).filter Nat.Prime := by
    intro p hp
    obtain ⟨hm, hprime⟩ := mem_filter.mp hp
    obtain ⟨hl, hr⟩ := mem_Ioc.mp hm
    exact mem_filter.mpr ⟨mem_Ico.mpr ⟨hl.le, hr.lt_of_ne (by rintro rfl; contradiction)⟩,
      hprime⟩
  calc
    _ ≤ ∑ _p ∈ (Ioc L U).filter Nat.Prime, log U := by
      refine sum_le_sum fun p hp ↦ ?_
      obtain ⟨hm, hprime⟩ := mem_filter.mp hp
      exact log_le_log (by exact_mod_cast hprime.pos) (by exact_mod_cast (mem_Ioc.mp hm).2)
    _ ≤ _ := by
      rw [sum_const, nsmul_eq_mul]
      exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (card_le_card hs)) (by positivity)

private theorem count_of_log_bound {L U m M : ℕ} (hm : 0 < m)
    (h : 0.92 * (U : ℝ) - 1.11 * L ≤ M * ((m : ℝ) * 0.6931471808)) :
    (92 * U - 111 * L) * 100000000 / (m * 6931471808) ≤ M := by
  have hi : 92 * U * 100000000 ≤ M * (m * 6931471808) + 111 * L * 100000000 := by
    have hr : 92 * (U : ℝ) * 100000000 ≤
        M * ((m : ℝ) * 6931471808) + 111 * L * 100000000 := by linarith
    exact_mod_cast hr
  apply le_of_mul_le_mul_right _ (show 0 < m * 6931471808 by positivity)
  apply (Nat.div_mul_le_self _ _).trans
  rw [Nat.sub_mul, Nat.sub_le_iff_le_add]
  exact hi

/-- Every sampling interval contains at least the Chebyshev floor of distinct primes.
This bound uses no prime-count hypothesis. -/
theorem provedPrimeCountFloor (rank : Fin 12) (choice : Fin 5) :
    chebyshevPrimeCountFloor rank choice ≤
      ((Finset.Ico (modulusLowAt rank choice) (modulusHighAt rank)).filter Nat.Prime).card := by
  have bounds : 2 ^ 114 ≤ modulusLowAt rank choice ∧
      modulusLowAt rank choice ≤ modulusHighAt rank ∧ modulusHighAt rank ≤ 2 ^ 127 := by
    revert rank choice
    decide
  obtain ⟨hl, hlu, hu⟩ := bounds
  have hu' : ¬ (modulusHighAt rank).Prime :=
    Nat.Prime.not_prime_pow (x := 2) (n := 128 - (rank.val + 1)) (by omega)
  have hlog : log (modulusHighAt rank) ≤ (↑(128 - (rank.val + 1) : ℕ) : ℝ) * 0.6931471808 := by
    rw [modulusHighAt, Nat.cast_pow, Nat.cast_ofNat, log_pow]
    exact mul_le_mul_of_nonneg_left log_two_lt_d9.le (Nat.cast_nonneg _)
  apply count_of_log_bound (by omega)
  refine (sub_le_sub (theta_lower ?_ ?_) (theta_upper ?_ ?_)).trans
    ((theta_sub_le_card hlu hu').trans (mul_le_mul_of_nonneg_left hlog (Nat.cast_nonneg _)))
  · exact_mod_cast hl.trans hlu
  · exact_mod_cast hu
  · exact_mod_cast hl
  · exact_mod_cast hlu.trans hu

/-- Rank 11 and choice 4 attain the smallest of the 60 proved floors. -/
theorem chebyshevPrimeCountFloor_min :
    chebyshevPrimeCountFloor 11 4 = 90407424969415059658123617195262 ∧
    ∀ r c, chebyshevPrimeCountFloor 11 4 ≤ chebyshevPrimeCountFloor r c := by decide

/-- Lower endpoints in basis points for the ratio of proved to published floors,
in order of increasing lower endpoint. -/
def primeCountBasisPoints : Fin 5 → ℕ := ![8568, 8062, 7303, 6037, 3503]

/-- Each ratio lies between the tabulated value and one basis point above it.
We cross-multiply against `crates/binary-jolt-verifier/src/bitz/plan/tables.rs::INTERVALS`. -/
theorem primeCountRatio (rank : Fin 12) (choice : Fin 5) :
    primeCountBasisPoints choice * publishedPrimeCountFloor rank choice ≤
      10000 * chebyshevPrimeCountFloor rank choice ∧
    10000 * chebyshevPrimeCountFloor rank choice <
      (primeCountBasisPoints choice + 1) * publishedPrimeCountFloor rank choice := by
  revert rank choice
  decide

end BinaryJoltQed.Piop.Integer
