import BinaryJoltQed.Piop.Integer.Defs.PrimePlan
import Mathlib.Data.Nat.GCD.BigOperators
import Mathlib.Data.Nat.Totient
import Mathlib.FieldTheory.Finite.Basic

/-!
# Trial division and strong tests on the published intervals

At most a quarter of the odd candidates survive trial division. Every genuine prime in
the interval survives both trial division and all strong tests.
-/

namespace BinaryJoltQed.Piop.Integer

/-- The totient of a product of distinct primes counts the nonzero choices at each prime. -/
private theorem totient_prime_list (ps : List ℕ) (hd : ps.Nodup)
    (hp : ∀ p ∈ ps, Nat.Prime p) :
    Nat.totient ps.prod = (ps.map (· - 1)).prod := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨hFresh, hNodup⟩ := List.nodup_cons.mp hd
    have hPrime := hp p List.mem_cons_self
    have hTail : ∀ q ∈ ps, Nat.Prime q := fun q hq => hp q (List.mem_cons_of_mem _ hq)
    have hCoprime : p.Coprime ps.prod := by
      apply Nat.coprime_list_prod_right_iff.mpr
      intro q hq
      exact (Nat.coprime_primes hPrime (hTail q hq)).mpr fun heq => hFresh (heq.symm ▸ hq)
    rw [List.map_cons, List.prod_cons, List.prod_cons, Nat.totient_mul hCoprime,
      Nat.totient_prime hPrime, ih hNodup hTail]

/-- Primes through 79 suffice to bound the fraction of surviving candidates. -/
private def sievePrimes : List ℕ :=
  [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79]

/-- Every survivor is coprime to the product of the selected trial divisors. -/
private theorem survivor_coprime {n : ℕ} (h : ¬ HasSmallPrimeFactor n) :
    sievePrimes.prod.Coprime n := by
  have hPrimes : ∀ p ∈ sievePrimes, Nat.Prime p ∧ p < trialDivisionBound + 1 := by decide
  apply Nat.coprime_list_prod_left_iff.mpr
  intro p hp
  obtain ⟨hPrime, hBound⟩ := hPrimes p hp
  exact hPrime.coprime_iff_not_dvd.mpr fun hd => h ⟨p, Finset.mem_range.mpr hBound, hPrime, hd⟩

/-- Count the surviving odd candidates by including the last partial period in full. -/
private theorem survivors_le_periods (low count : ℕ) :
    ((Finset.range count).filter fun v => ¬ HasSmallPrimeFactor (low + 2 * v + 1)).card ≤
      Nat.totient sievePrimes.prod * (2 * count / sievePrimes.prod + 1) := by
  refine le_trans ?_ (Nat.Ico_filter_coprime_le low (2 * count)
    (by decide : sievePrimes.prod ≠ 0))
  apply Finset.card_le_card_of_injOn (fun v => low + 2 * v + 1)
  · intro v hv
    obtain ⟨hRange, hPass⟩ := Finset.mem_filter.mp hv
    have hBound := Finset.mem_range.mp hRange
    exact Finset.mem_filter.mpr ⟨Finset.mem_Ico.mpr (by dsimp only; omega), survivor_coprime hPass⟩
  · intro v _ w _ heq
    dsimp only at heq
    omega

/-- On every published interval at most one quarter of the odd values pass trial division. -/
theorem sieve_survivors_le (hCount : PublishedPrimeCountBound) (rank : Fin 12) (choice : Fin 5) :
    let i := publishedInterval hCount rank choice
    100 * ((Finset.range i.oddCount).filter fun v =>
      ¬ HasSmallPrimeFactor (i.low + 2 * v + 1)).card ≤ 25 * i.oddCount := by
  let i := publishedInterval hCount rank choice
  have hPeriods := survivors_le_periods i.low i.oddCount
  rw [totient_prime_list sievePrimes (by decide) (by decide)] at hPeriods
  have hDensity : ∀ r c,
      let count := (modulusHighAt r - modulusLowAt r c) / 2
      100 * ((sievePrimes.map (· - 1)).prod * (2 * count / sievePrimes.prod + 1)) ≤
        25 * count := by decide +kernel
  exact (Nat.mul_le_mul_left 100 hPeriods).trans (hDensity rank choice)

/-- A prime above the trial division bound has no small prime factor. -/
theorem prime_unsieved {n : ℕ} (hn : n.Prime) (hlarge : 2 ^ 64 < n) :
    ¬ HasSmallPrimeFactor n := by
  rintro ⟨p, hRange, hPrime, hDiv⟩
  obtain rfl := (Nat.prime_dvd_prime_iff_eq hPrime hn).mp hDiv
  have hSmall := Finset.mem_range.mp hRange
  unfold trialDivisionBound at hSmall
  omega

/-- Repeated squaring in a field can first reach one only from minus one. -/
private theorem strong_test_of_pow_eq_one {F : Type*} [Field F] (a : F) (d s : ℕ)
    (h : a ^ (d * 2 ^ s) = 1) :
    a ^ d = 1 ∨ ∃ j < s, a ^ (d * 2 ^ j) = -1 := by
  induction s with
  | zero => exact Or.inl (by simpa using h)
  | succ s ih =>
    rw [pow_succ, ← mul_assoc, pow_mul, sq_eq_one_iff] at h
    rcases h with hOne | hNeg
    · rcases ih hOne with hStart | ⟨j, hj, hStep⟩
      · exact Or.inl hStart
      · exact Or.inr ⟨j, Nat.lt_succ_of_lt hj, hStep⟩
    · exact Or.inr ⟨s, Nat.lt_succ_self s, hNeg⟩

/-- Fermat's little theorem guarantees that a prime passes every sampled strong test. -/
theorem prime_passes {n v : ℕ} (hn : n.Prime) (hlarge : 2 ^ 64 < n) (hv : v < n - 3) :
    StrongProbablePrime n (2 + v) := by
  let : Fact n.Prime := ⟨hn⟩
  have hBase : ((2 + v : ℕ) : ZMod n) ≠ 0 := by
    intro hZero
    have := Nat.le_of_dvd (by omega : 0 < 2 + v) ((ZMod.natCast_eq_zero_iff _ _).mp hZero)
    omega
  have hDiv : 2 ^ (n - 1).factorization 2 ∣ n - 1 :=
    (Nat.prime_two.pow_dvd_iff_le_factorization (by omega : n - 1 ≠ 0)).mpr le_rfl
  unfold StrongProbablePrime
  apply strong_test_of_pow_eq_one
  rw [Nat.div_mul_cancel hDiv]
  exact ZMod.pow_card_sub_one_eq_one hBase

end BinaryJoltQed.Piop.Integer
