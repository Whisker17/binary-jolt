import BinaryJoltQed.Piop.Integer.Proofs.WorkRange
import BinaryJoltQed.Piop.Integer.Proofs.Sieve
import BinaryJoltQed.Piop.Integer.Proofs.Risk

/-! # Work spent testing a single candidate

For a prime all the remaining tests run. For a composite with at most 40 percent
passing bases, the next test either continues with the same bound or immediately
starts a new candidate search.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

open Finset

-- Compare the bounds symbolically without expanding the exponential functions.
attribute [local irreducible] risk primeRisk

/-- Averaging a constant over a nonempty range preserves it. -/
private theorem mean_const {n : ℕ} (hn : 0 < n) (c : ℝ) : mean n (fun _ => c) = c := by
  simp only [mean, sum_const, card_range, nsmul_eq_mul]
  exact mul_div_cancel_left₀ c (by positivity)

/-- A common multiplier can be taken outside the average. -/
theorem mean_mul (n : ℕ) (f : ℕ → ℝ) (c : ℝ) :
    mean n (fun v => f v * c) = mean n f * c := by
  rw [mean, mean, ← sum_mul, div_mul_eq_mul_div]

/-- A failing base costs one search bound and a passing one costs 1.06 search bounds. -/
private theorem mean_test {n : ℕ} (hn : 3 < n) (c : ℝ) :
    mean (n-3) (fun v => (1 + 0.06 * (if StrongProbablePrime n (2+v) then 1 else 0)) * c) =
      (1 + 0.06 * pass n) * c := by
  rw [mean_mul, mean, sum_add_distrib, ← mul_sum, add_div, mul_div_assoc,
    show ((∑ _v ∈ range (n-3), (1:ℝ)) / ↑(n-3) : ℝ) = 1 from
      mean_const (n := n-3) (by omega) 1]
  rfl

variable {s : PrimeSchedule} {n : ℕ} (hl : 2^64 < n) (hu : n < 2^127)
  (K : Bool → SamplerState → RawDraws → ℝ) (hK : ∀ a w r, K a w r ≤ 1)

/-- A successful test sequence has zero continuation loss whenever at least sixteen
credits remain in the induction.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
def FinishBound (s : PrimeSchedule) (K : Bool → SamplerState → RawDraws → ℝ) : Prop :=
  ∀ t, 16 ≤ t → ∀ w d, Fits s w t → avg d w.drawsUsed (K true w) ≤ 0

include hl hu hK in
/-- The work failure bound during the remaining tests of a prime. -/
theorem prime_loss (hp : n.Prime) (hfin : FinishBound s K)
    (k t : ℕ) (ht : t ≤ 8653) (w : SamplerState) (d : RawDraws) (hw : Fits s w t) :
    avg d w.drawsUsed (loss (fun r => testBases s.samplerWork r n k) K w) ≤ primeRisk k t := by
  induction k generalizing t w d with
  | zero =>
    by_cases h : 16 ≤ t
    · simp only [testBases]
      exact (hfin t h w d hw).trans (primeRisk_pos 0 t).le
    · exact (avg_le (loss_le _ hK _)).trans (primeRisk_small (by omega))
  | succ k ih =>
    simp only [testBases]
    rw [loss_bind]
    refine range_loss s (n-3) (by omega) (by omega) _ (fun _ => loss_le _ hK)
      (primeRisk (k+1)) (fun _ => (primeRisk_pos _ _).le) ?_ t ht w d hw
    intro u hu' hsmall
    have hcredit : 72 * (k+1) + 16 < u := lt_of_not_ge fun h =>
      hsmall.not_ge (primeRisk_small h)
    refine ⟨by omega, fun _ => primeRisk k (u-1-69), ?_, ?_, ?_⟩
    · rw [mean_const (by omega)]
      linarith only [primeRisk_test k (u-1), primeRisk_draw (k+1) u, primeRisk_pos (k+1) u]
    · rw [mean_const (by omega)]
      linarith only [primeRisk_test k (u-1), primeRisk_draw (k+1) u, primeRisk_pos (k+1) u]
    · intro v hv w' d' hw'
      obtain ⟨hc,hw''⟩ := fits_pay hw' (by omega : 69+8 ≤ u-1) (test_cost s hu)
      simp only [prime_passes hp hl hv, ite_true]
      rw [loss_pay _ _ _ _ hc]
      exact ih _ (by omega) _ _ hw''

/-- The two endpoint inequalities for a fresh base, including its draw and test debit. -/
private theorem test_bounds {n u : ℕ} (hp : pass n ≤ 0.4) :
    (1 + 0.06 * pass n) * risk (u-1-69) ≤ 1.06 * risk u ∧
    (1 + 0.06 * pass n) * risk (u-1-69) + 1.06 * risk (u-1) ≤ 2 * (1.06 * risk u) := by
  have h := mul_le_mul_of_nonneg_right hp (risk_pos (u-1-69)).le
  constructor <;> linarith only [h, risk_test (u-1), risk_draw u, risk_pos u]

include hl hu hK in
/-- A composite with few passing bases spends at most six percent extra in the search bound. -/
theorem composite_loss (hp : pass n ≤ 0.4) (hfin : FinishBound s K)
    (hmore : ∀ t, t ≤ 8653 → ∀ w d, Fits s w t → avg d w.drawsUsed (K false w) ≤ risk t)
    (k t : ℕ) (ht : t ≤ 8653) (w : SamplerState) (d : RawDraws) (hw : Fits s w t) :
    avg d w.drawsUsed (loss (fun r => testBases s.samplerWork r n k) K w) ≤ 1.06 * risk t := by
  induction k generalizing t w d with
  | zero =>
    by_cases h : 16 ≤ t
    · simp only [testBases]
      exact (hfin t h w d hw).trans (mul_nonneg (by norm_num) (risk_pos t).le)
    · exact (avg_le (loss_le _ hK _)).trans (by linarith [risk_small (t := t) (by omega)])
  | succ k ih =>
    simp only [testBases]
    rw [loss_bind]
    refine range_loss s (n-3) (by omega) (by omega) _ (fun _ => loss_le _ hK)
      (fun u => 1.06 * risk u) (fun u => mul_nonneg (by norm_num) (risk_pos u).le) ?_
      t ht w d hw
    intro u hu' hsmall
    have hcredit : 5220 < u := lt_of_not_ge fun h => by linarith only [risk_small h,hsmall]
    refine ⟨by omega, fun v =>
      (1 + 0.06 * (if StrongProbablePrime n (2+v) then 1 else 0)) * risk (u-1-69), ?_, ?_, ?_⟩
    · rw [mean_test (by omega)]
      exact (test_bounds (u := u) hp).1
    · rw [mean_test (by omega)]
      exact (test_bounds (u := u) hp).2
    · intro v _ w' d' hw'
      obtain ⟨hc,hw''⟩ := fits_pay hw' (by omega : 69+8 ≤ u-1) (test_cost s hu)
      rw [loss_pay _ _ _ _ hc]
      by_cases h : StrongProbablePrime n (2+v)
      · simp only [h, ite_true, mul_one, show (1 + 0.06 : ℝ) = 1.06 by norm_num]
        exact ih _ (by omega) _ _ hw''
      · simp only [h, ite_false, mul_zero, add_zero, one_mul]
        exact hmore _ (by omega) _ _ hw''

end BinaryJoltQed.Piop.Integer.Risk
