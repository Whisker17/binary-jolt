module

public import Mathlib.NumberTheory.Chebyshev
import Mathlib.Algebra.Order.Floor.Semifield
public import Mathlib.Analysis.SpecialFunctions.Log.Sum
public import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Chebyshev's factorial combination and explicit bounds for the prime sums

We count multiples of each prime power in five factorials. The resulting weights
repeat every 30 integers and equal one on the first five positive integers.
-/

@[expose] public section

namespace BinaryJoltQed.NumberTheory

open Finset Real Chebyshev
open ArithmeticFunction hiding log

noncomputable section

/-- The weight of a prime power with exactly `j` positive multiples up to the cutoff. -/
def weight (j : ℕ) : ℤ :=
  (j : ℤ) - ↑(j / 2) - ↑(j / 3) - ↑(j / 5) + ↑(j / 30)

/-- Every prime power contributes at most once. -/
theorem weight_zero_or_one (j : ℕ) : weight j = 0 ∨ weight j = 1 := by
  have period : weight j = weight (j % 30) := by unfold weight; omega
  have residues : ∀ r : Fin 30, weight r = 0 ∨ weight r = 1 := by decide
  rw [period]
  exact residues ⟨j % 30, Nat.mod_lt _ (by decide)⟩

/-- Prime powers in (x/6, x] have weight one. -/
theorem weight_first_five {j : ℕ} (hj : 1 ≤ j) (hk : j < 6) : weight j = 1 := by
  unfold weight
  omega

/-- Logarithm of the factorial of the integer part. -/
def H (x : ℝ) := log (Nat.factorial ⌊x⌋₊)

/-- Chebyshev's combination cancels the terms in `x log x` and `x` from Stirling's formula. -/
def S (x : ℝ) := H x - H (x / 2) - H (x / 3) - H (x / 5) + H (x / 30)

private theorem factorial_sum {N M : ℕ} (h : N ≤ M) :
    log (Nat.factorial N) = ∑ d ∈ Ioc 0 M, (↑(N / d) : ℝ) * Λ d := by
  rw [← sum_log_add_one_eq_log_factorial]
  calc
    _ = ∑ i ∈ range N, ∑ d ∈ Ioc 0 M, if d ∣ i + 1 then Λ d else 0 := by
      refine sum_congr rfl fun i hi ↦ ?_
      have he : {d ∈ Ioc 0 M | d ∣ i + 1} = (i + 1).divisors := by
        ext d
        simp only [mem_filter, mem_Ioc, Nat.mem_divisors]
        exact ⟨fun hd ↦ ⟨hd.2, by omega⟩, fun hd ↦
          ⟨⟨Nat.pos_of_dvd_of_pos hd.1 (by omega),
            (Nat.le_of_dvd (by omega) hd.1).trans ((mem_range.mp hi).trans_le h)⟩, hd.1⟩⟩
      rw [← sum_filter, he, vonMangoldt_sum, Nat.cast_add, Nat.cast_one]
    _ = _ := by
      rw [sum_comm]
      refine sum_congr rfl fun d _ ↦ ?_
      rw [← sum_filter, sum_const, nsmul_eq_mul, Nat.card_multiples]

private theorem scaled_sum (x : ℝ) (k : ℕ) :
    H (x / k) = ∑ d ∈ Ioc 0 ⌊x⌋₊, (↑(⌊x⌋₊ / d / k) : ℝ) * Λ d := by
  rw [H, Nat.floor_div_natCast, factorial_sum (Nat.div_le_self ⌊x⌋₊ k)]
  simp_rw [Nat.div_div_eq_div_mul, Nat.mul_comm k]

/-- Expanding each logarithm as a sum over divisors gives one weight per prime power. -/
theorem factorial_identity (x : ℝ) :
    S x = ∑ d ∈ Ioc 0 ⌊x⌋₊, (weight (⌊x⌋₊ / d) : ℝ) * Λ d := by
  unfold S
  rw [show H x = _ from factorial_sum (le_refl ⌊x⌋₊)]
  have h2 := scaled_sum x 2
  have h3 := scaled_sum x 3
  have h5 := scaled_sum x 5
  have h30 := scaled_sum x 30
  norm_num only [Nat.cast_ofNat] at h2 h3 h5 h30
  rw [h2, h3, h5, h30, ← sum_sub_distrib, ← sum_sub_distrib, ← sum_sub_distrib,
    ← sum_add_distrib]
  refine sum_congr rfl fun d _ ↦ ?_
  simp only [weight, Int.cast_add, Int.cast_sub, Int.cast_natCast, sub_mul, add_mul]

/-- The factorial combination is bounded by the sum over all prime powers. -/
theorem S_le_psi (x : ℝ) : S x ≤ ψ x := by
  rw [factorial_identity, psi]
  refine sum_le_sum fun d _ ↦ ?_
  rcases weight_zero_or_one (⌊x⌋₊ / d) with h | h <;> simp [h]

/-- Subtracting two prime sums leaves the primes in the left-open interval. -/
theorem theta_sub_eq {x y : ℝ} (h : y ≤ x) :
    θ x - θ y = ∑ p ∈ Ioc ⌊y⌋₊ ⌊x⌋₊ with p.Prime, log p := by
  have hs : {p ∈ Ioc 0 ⌊y⌋₊ | p.Prime} ⊆ {p ∈ Ioc 0 ⌊x⌋₊ | p.Prime} :=
    filter_subset_filter _ (Ioc_subset_Ioc le_rfl (Nat.floor_mono h))
  rw [theta, theta, ← sum_sdiff_eq_sub hs]
  refine sum_congr ?_ fun _ _ ↦ rfl
  ext p
  by_cases hp : p.Prime <;> simp [hp]
  omega

/-- All primes in the upper five sixths contribute to the factorial combination. -/
theorem theta_le_S_add {x : ℝ} (hx : 0 ≤ x) : θ x ≤ S x + θ (x / 6) := by
  rw [← sub_le_iff_le_add, theta_sub_eq (by linarith : x / 6 ≤ x), factorial_identity,
    Nat.floor_div_ofNat]
  let t := {p ∈ Ioc (⌊x⌋₊ / 6) ⌊x⌋₊ | p.Prime}
  have hs : t ⊆ Ioc 0 ⌊x⌋₊ :=
    (filter_subset _ _).trans (Ioc_subset_Ioc (Nat.zero_le _) le_rfl)
  refine le_trans (b := ∑ d ∈ t, (weight (⌊x⌋₊ / d) : ℝ) * Λ d) ?_
    (sum_le_sum_of_subset_of_nonneg hs ?_)
  · refine sum_le_sum fun d hd ↦ ?_
    obtain ⟨hd', hp⟩ := mem_filter.mp hd
    obtain ⟨hl, hu⟩ := mem_Ioc.mp hd'
    have h1 : 1 ≤ ⌊x⌋₊ / d := (Nat.le_div_iff_mul_le hp.pos).mpr (by simpa)
    have h6 : ⌊x⌋₊ / d < 6 := (Nat.div_lt_iff_lt_mul hp.pos).mpr (by
      rw [mul_comm]
      exact (Nat.div_lt_iff_lt_mul (by decide : 0 < 6)).mp hl)
    simp [weight_first_five h1 h6, vonMangoldt_apply_prime hp]
  · intro d _ _
    rcases weight_zero_or_one (⌊x⌋₊ / d) with h | h <;> simp [h]

private theorem log_le_ninety {x : ℝ} (hx : 0 < x) (hu : x ≤ 2 ^ 127) :
    log x ≤ 90 := by
  apply (log_le_log hx hu).trans
  rw [log_pow]
  norm_num
  linarith [log_two_lt_d9]

private theorem factorial_bounds {y : ℝ} (hy : 1 ≤ y) (hu : y ≤ 2 ^ 127) :
    y * log y - y - 91 ≤ H y ∧ H y ≤ y * log y - y + 91 := by
  have hl := log_le_ninety (by linarith : 0 < y) hu
  unfold H
  constructor
  · -- Apply Stirling at the next integer, then remove its last factor.
    let n := ⌊y⌋₊
    have hn : y ≤ (n : ℝ) + 1 := (Nat.lt_floor_add_one y).le
    have hf : (n : ℝ) ≤ y := Nat.floor_le (by linarith)
    have hs := Stirling.le_log_factorial_stirling (Nat.succ_ne_zero n)
    rw [Nat.factorial_succ, Nat.cast_mul, Nat.cast_succ,
      log_mul (x := (n : ℝ) + 1) (by positivity) (by positivity)] at hs
    have hlog := log_le_log (by linarith : 0 < y) hn
    have hm := mul_le_mul_of_nonneg_left hlog (Nat.cast_nonneg (α := ℝ) n)
    have he := mul_le_mul_of_nonneg_right hn (log_nonneg hy)
    have hp : 0 ≤ log (2 * Real.pi) := log_nonneg (by linarith [Real.two_le_pi])
    change _ ≤ log (Nat.factorial n)
    linarith [log_nonneg hy]
  · have hs := Real.sum_log_le hy
    rw [sum_log_eq_log_factorial] at hs
    linarith

private def coefficient : ℝ := log 2 / 2 + log 3 / 3 + log 5 / 5 - log 30 / 30

private theorem coefficient_bounds : 0.9212 ≤ coefficient ∧ coefficient ≤ 0.9214 := by
  unfold coefficient
  rw [show (30 : ℝ) = 2 * 3 * 5 by norm_num, log_mul (by norm_num) (by norm_num),
    log_mul (by norm_num) (by norm_num)]
  constructor <;> linarith [log_two_gt_d9, log_two_lt_d9, log_three_gt_d9,
    log_three_lt_d9, log_five_gt_d9, log_five_lt_d9]

/-- The five factorial errors total at most 455 throughout the required range. -/
theorem S_error {x : ℝ} (hx : 2 ^ 114 / 36 ≤ x) (hu : x ≤ 2 ^ 127) :
    |S x - x * (log 2 / 2 + log 3 / 3 + log 5 / 5 - log 30 / 30)| ≤ 455 := by
  have hx' : 0 < x := by linarith
  have h := factorial_bounds (by linarith : 1 ≤ x) hu
  have h2 := factorial_bounds (by linarith : 1 ≤ x / 2) (by linarith)
  have h3 := factorial_bounds (by linarith : 1 ≤ x / 3) (by linarith)
  have h5 := factorial_bounds (by linarith : 1 ≤ x / 5) (by linarith)
  have h30 := factorial_bounds (by linarith : 1 ≤ x / 30) (by linarith)
  simp only [log_div hx'.ne' (by norm_num : (2 : ℝ) ≠ 0),
    log_div hx'.ne' (by norm_num : (3 : ℝ) ≠ 0), log_div hx'.ne' (by norm_num : (5 : ℝ) ≠ 0),
    log_div hx'.ne' (by norm_num : (30 : ℝ) ≠ 0)] at h2 h3 h5 h30
  unfold S
  rw [abs_le]
  constructor <;> linarith only [h, h2, h3, h5, h30]

/-- Uniform two-sided estimate, including both rescalings needed at the low endpoint. -/
theorem S_bounds {x : ℝ} (hx : 2 ^ 114 / 36 ≤ x) (hu : x ≤ 2 ^ 127) :
    0.921 * x ≤ S x ∧ S x ≤ 0.922 * x := by
  have he : |S x - x * coefficient| ≤ 455 := S_error hx hu
  have h0 : 0 ≤ x := by linarith
  obtain ⟨hl, hr⟩ := abs_le.mp he
  constructor
  · linarith [mul_le_mul_of_nonneg_left coefficient_bounds.1 h0]
  · linarith [mul_le_mul_of_nonneg_left coefficient_bounds.2 h0]

/-- Removing the higher prime powers costs at most one thousandth of the cutoff. -/
theorem theta_lower {x : ℝ} (hx : 2 ^ 114 ≤ x) (hu : x ≤ 2 ^ 127) :
    0.92 * x ≤ θ x := by
  have hs := (S_bounds (by linarith : 2 ^ 114 / 36 ≤ x) hu).1.trans (S_le_psi x)
  have hp := psi_sub_theta_le (by linarith : 1 ≤ x)
  have hr : √x ≤ 2 ^ 64 := (sqrt_le_iff.mpr ⟨by positivity, by linarith⟩)
  have hl := log_le_ninety (by linarith : 0 < x) hu
  linarith [mul_le_mul_of_nonneg_left hl (sqrt_nonneg x)]

/-- Three applications of the factorial inequality leave a tail at `x / 216`. -/
theorem theta_upper {x : ℝ} (hx : 2 ^ 114 ≤ x) (hu : x ≤ 2 ^ 127) :
    θ x ≤ 1.11 * x := by
  have step (y : ℝ) (hy : 2 ^ 114 / 36 ≤ y) (hy' : y ≤ 2 ^ 127) :
      θ y ≤ 0.922 * y + θ (y / 6) :=
    (theta_le_S_add (by linarith : 0 ≤ y)).trans (add_le_add (S_bounds hy hy').2 le_rfl)
  have h4 : log 4 ≤ 1.4 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]
    norm_num
    linarith [log_two_lt_d9]
  have ht : 0 ≤ x / 6 / 6 / 6 := by linarith
  have tail := (theta_le_log4_mul_x ht).trans (mul_le_mul_of_nonneg_right h4 ht)
  linarith [step x (by linarith) hu, step (x / 6) (by linarith) (by linarith),
    step (x / 6 / 6) (by linarith) (by linarith)]

end
end BinaryJoltQed.NumberTheory
