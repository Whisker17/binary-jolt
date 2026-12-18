import BinaryJoltQed.Piop.Integer.Defs.PrimePlan
import Mathlib.Tactic.NormNum

/-!
# Exponential bounds for the remaining sampler work

One unit of `t` covers four weight units. The first bound measures the risk during the
candidate search. The second measures the risk of exceeding the meter during the last
`k` tests of a genuine prime.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

-- Comparing the decimal power expressions exceeds the default elaborator recursion depth.
set_option maxRecDepth 150000

/-- Failure bound for a search with `t` units left. -/
noncomputable def risk (t : ℕ) : ℝ := (1.00042 : ℝ) ^ 5220 / (1.00042 : ℝ) ^ t

/-- Failure bound for the last `k` tests on a genuine prime with `t` units left. -/
noncomputable def primeRisk (k t : ℕ) : ℝ := (1.05 : ℝ) ^ (72 * k + 16) / (1.05 : ℝ) ^ t

/-- A debit of `d` increases the exponential bound by at most the factor `a ^ d`. -/
private theorem debit_ratio {a : ℝ} (ha : 1 ≤ a) (k t d : ℕ) :
    a ^ k / a ^ (t - d) ≤ a ^ d * (a ^ k / a ^ t) := by
  have hpos : 0 < a := zero_lt_one.trans_le ha
  calc
    _ = a ^ d * (a ^ k / a ^ (t - d + d)) := by
      rw [pow_add, div_mul_eq_div_div, mul_div_cancel₀ _ (by positivity)]
    _ ≤ _ := mul_le_mul_of_nonneg_left
      (div_le_div_of_nonneg_left (by positivity) (by positivity)
        (pow_le_pow_right₀ ha (by omega))) (by positivity)

/-- A uniform upper bound on the debit factor also bounds the change in risk. -/
private theorem debit_upper {a b : ℝ} (ha : 1 ≤ a) (k t d : ℕ) (h : a ^ d ≤ b) :
    a ^ k / a ^ (t - d) ≤ b * (a ^ k / a ^ t) := by
  have hpos : 0 < a := zero_lt_one.trans_le ha
  exact (debit_ratio ha k t d).trans (mul_le_mul_of_nonneg_right h (by positivity))

/-- The search bound is positive for every allowance. -/
theorem risk_pos (t : ℕ) : 0 < risk t := by
  unfold risk
  positivity

/-- Below the search threshold the trivial probability bound suffices. -/
theorem risk_small {t : ℕ} (h : t ≤ 5220) : 1 ≤ risk t :=
  (one_le_div (by positivity)).mpr (pow_le_pow_right₀ (by norm_num) h)

/-- The initial allowance exceeds the search threshold by 3,433 units. -/
private theorem risk_at_allowance : risk 8653 = 1 / (1.00042 : ℝ) ^ 3433 := by
  unfold risk
  rw [show 8653 = 5220 + 3433 from rfl, pow_add, div_mul_eq_div_div, div_self (by positivity)]

/-- One strong test increases the bound by a factor of at most 1.03. -/
private theorem test_factor : (1.00042 : ℝ) ^ 69 ≤ 1.03 := by norm_num

/-- At the initial allowance the search bound is below one quarter. -/
theorem risk_init : risk 8653 < 0.25 := by
  have hblock : (1.0336 : ℝ) ≤ 1.00042 ^ 80 := by
    simpa only [show (1 + 80 * (1.00042 - 1) : ℝ) = 1.0336 by norm_num, Nat.cast_ofNat] using
      one_add_mul_sub_le_pow (show (-1 : ℝ) ≤ 1.00042 by norm_num) 80
  have lower (block exponent : ℕ) (enough : block * 42 ≤ exponent)
      (size : (1.0336 : ℝ) ≤ 1.00042 ^ block) : 1 / (1.00042 : ℝ) ^ exponent < 0.25 := by
    have blocks := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1.0336) size 42
    rw [← pow_mul] at blocks
    have large := (show (4 : ℝ) < 1.0336 ^ 42 by norm_num).trans_le
      (blocks.trans (pow_le_pow_right₀ (by norm_num) enough))
    rw [div_lt_iff₀ (by positivity), ← show (0.25 : ℝ) * 4 = 1 by norm_num]
    exact mul_lt_mul_of_pos_left large (by norm_num)
  rw [risk_at_allowance]
  exact lower 80 3433 (by decide) hblock

/-- On the reachable allowances the search bound is at least one fifth. -/
theorem risk_min {t : ℕ} (h : t ≤ 8653) : 0.2 ≤ risk t := by
  have hupper : (1.00042 : ℝ) ^ 3433 ≤ 5 := calc
    _ ≤ ((1.00042 : ℝ) ^ 69) ^ 50 := by
      rw [← pow_mul]
      exact pow_le_pow_right₀ (by norm_num) (by decide)
    _ ≤ (1.03 : ℝ) ^ 50 := pow_le_pow_left₀ (by positivity) test_factor _
    _ ≤ _ := by norm_num
  calc
    _ ≤ 1 / (1.00042 : ℝ) ^ 3433 := by
      rw [le_div_iff₀ (by positivity)]
      exact (mul_le_mul_of_nonneg_left hupper (by norm_num : (0 : ℝ) ≤ 0.2)).trans (by norm_num)
    _ = risk 8653 := risk_at_allowance.symm
    _ ≤ risk t := div_le_div_of_nonneg_left (by positivity) (by positivity)
      (pow_le_pow_right₀ (by norm_num) h)

/-- The search bound after charging one draw. -/
theorem risk_draw (t : ℕ) : risk (t - 1) ≤ 1.00042 * risk t := by
  simpa only [risk, pow_one] using
    debit_ratio (show (1 : ℝ) ≤ 1.00042 by norm_num) 5220 t 1

/-- The search bound after charging the sieve. -/
theorem risk_sieve (t : ℕ) : risk (t - 14) ≤ 1.006 * risk t :=
  debit_upper (a := 1.00042) (b := 1.006) (by norm_num) 5220 t 14 (by norm_num)

/-- The search bound after charging one strong test. -/
theorem risk_test (t : ℕ) : risk (t - 69) ≤ 1.03 * risk t :=
  debit_upper (a := 1.00042) (b := 1.03) (by norm_num) 5220 t 69 test_factor

/-- The prime bound is positive for every test count and allowance. -/
theorem primeRisk_pos (k t : ℕ) : 0 < primeRisk k t := by
  unfold primeRisk
  positivity

/-- Below the prime threshold the trivial probability bound suffices. -/
theorem primeRisk_small {k t : ℕ} (h : t ≤ 72 * k + 16) : 1 ≤ primeRisk k t :=
  (one_le_div (by positivity)).mpr (pow_le_pow_right₀ (by norm_num) h)

/-- The prime bound after charging one draw. -/
theorem primeRisk_draw (k t : ℕ) : primeRisk k (t - 1) ≤ 1.05 * primeRisk k t := by
  simpa only [primeRisk, pow_one] using
    debit_ratio (show (1 : ℝ) ≤ 1.05 by norm_num) (72 * k + 16) t 1

/-- Each prime test reserves three units beyond its 69-unit debit for the range draw. -/
theorem primeRisk_test (k t : ℕ) : 1.11 * primeRisk k (t - 69) ≤ primeRisk (k + 1) t := by
  calc
    _ ≤ (1.05 : ℝ) ^ 3 * (1.05 ^ 69 * primeRisk k t) :=
      mul_le_mul (by norm_num) (debit_ratio (by norm_num) _ _ _)
        (primeRisk_pos _ _).le (by positivity)
    _ = _ := by
      unfold primeRisk
      rw [← mul_assoc, ← pow_add, ← mul_div_assoc, ← pow_add,
        show 3 + 69 + (72 * k + 16) = 72 * (k + 1) + 16 by omega]

/-- With at least 5,200 units left the prime bound costs at most one percent of the search bound. -/
theorem primeRisk_bound {t : ℕ} (h : 5200 ≤ t) : primeRisk 70 t ≤ 0.01 * risk t := by
  have margin (n : ℕ) : (1.05 : ℝ) ^ n / 1.05 ^ (n + 144) ≤ 0.01 := by
    rw [pow_add, div_mul_eq_div_div, div_self (by positivity), div_le_iff₀ (by positivity)]
    have block : (1.5 : ℝ) ≤ 1.05 ^ 12 := by norm_num
    have power := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1.5) block 12
    rw [← pow_mul] at power
    exact (show (1 : ℝ) ≤ 0.01 * 1.5 ^ 12 by norm_num).trans
      (mul_le_mul_of_nonneg_left power (by norm_num))
  have hprime : primeRisk 70 5200 ≤ 0.01 := margin (72 * 70 + 16)
  have extend (start extra : ℕ) (initial : primeRisk 70 start ≤ 0.01 * risk start) :
      primeRisk 70 (start + extra) ≤ 0.01 * risk (start + extra) := by
    have powers := pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 1.00042)
      (by norm_num : (1.00042 : ℝ) ≤ 1.05) extra
    have bound := div_le_div₀ (mul_nonneg (by norm_num : (0 : ℝ) ≤ 0.01) (risk_pos start).le)
      initial (by positivity) powers
    simpa only [primeRisk, risk, pow_add _ start, div_mul_eq_div_div, mul_div_assoc] using bound
  obtain ⟨extra, rfl⟩ := Nat.exists_eq_add_of_le h
  exact extend 5200 extra (hprime.trans (le_mul_of_one_le_right (by norm_num) (risk_small (by decide))))

end BinaryJoltQed.Piop.Integer.Risk
