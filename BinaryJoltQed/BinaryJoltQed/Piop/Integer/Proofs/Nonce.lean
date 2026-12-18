import BinaryJoltQed.Piop.Integer.Statements
import ArkLib.Data.Probability.Instances
import Mathlib.Analysis.Complex.ExponentialBounds

/-!
# Failure of the honest nonce search

Pair each nonce's check with its raw draws. The probability of missing every nonce is
the single-trial failure probability raised to the number of nonces.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open OracleComp

/-- Two independently sampled tables give independent pairs at the matching indices. -/
private theorem uniform_pair_trials {α β : Type} [Fintype α] [Fintype β]
    [SampleableType α] [SampleableType β] (n : ℕ) (p : α × β → Prop) :
    Pr{let xs ← $ᵗ (Fin n → α); let ys ← $ᵗ (Fin n → β)}[∀ i, p (xs i, ys i)] =
      Pr{let z ← $ᵗ (α × β)}[p z] ^ n := by
  classical
  have hzip := SampleableType.prEvent_uniformSample_pair_of_bijective
    (g := fun (xs : Fin n → α) (ys : Fin n → β) i => (xs i, ys i))
    (Equiv.arrowProdEquivProdArrow (Fin n) (fun _ => α) (fun _ => β)).symm.bijective
    (fun zs => ∀ i, p (zs i))
  refine hzip.trans ?_
  rw [SampleableType.prEvent_uniformSample p]
  simpa only [Finset.mem_filter, Finset.mem_univ, true_and] using
    Probability.prob_uniform_pi_mem_finset_eq (Finset.univ.filter p) n

/-- A trial succeeds when its check has the specified value and its independent draw succeeds. -/
private theorem uniform_checked_success {α β : Type} [Fintype β]
    [SampleableType α] [SampleableType β] (p : α → Prop) (b : β) :
    Pr{let z ← $ᵗ (α × β)}[z.2 = b ∧ p z.1] =
      (Fintype.card β : ℝ≥0∞)⁻¹ * Pr{let x ← $ᵗ α}[p x] := by
  rw [← SampleableType.prEvent_uniformSample_pair_of_bijective
    (g := fun y x => (x, y)) (Equiv.prodComm β α).bijective
    (fun z => z.2 = b ∧ p z.1)]
  exact (prEvent_bind_bind_and ($ᵗ β) ($ᵗ α) (fun y => y = b) p).trans
    (congrArg (· * Pr{let x ← $ᵗ α}[p x]) (SampleableType.prEvent_uniformSample_eq_singleton b))

/-- The number of nonces cancels the grind factor and leaves at least 128 times the return rate. -/
private theorem nonce_failure_pow_lt (g : ℕ) (p : ℝ)
    (hp : 7445 / 10000 < p) (hchance : (2 ^ g : ℝ)⁻¹ * p ≤ 1) :
    (1 - (2 ^ g : ℝ)⁻¹ * p) ^ (2 ^ (g + 7) : ℕ) < ((2 : ℝ) ^ 137)⁻¹ := by
  have hscale : ((2 ^ (g + 7) : ℕ) : ℝ) * ((2 ^ g : ℝ)⁻¹ * p) = 128 * p := by
    push_cast
    rw [pow_add]
    field_simp
    ring
  calc
    _ ≤ Real.exp (-((2 ^ g : ℝ)⁻¹ * p)) ^ (2 ^ (g + 7) : ℕ) :=
      pow_le_pow_left₀ (sub_nonneg.mpr hchance) (Real.one_sub_le_exp_neg _) _
    _ = Real.exp (-(128 * p)) := by rw [← Real.exp_nat_mul, mul_neg, hscale]
    _ < _ := by
      rw [Real.exp_neg, inv_lt_inv₀ (Real.exp_pos _) (by positivity),
        ← Real.log_lt_iff_lt_exp (by positivity), Real.log_pow]
      norm_num
      linarith only [Real.log_two_lt_d9, hp]

-- Elaborating uniform tables unfolds the nested sampler instances for both coordinates.
set_option maxRecDepth 4096 in
/-- Independent trials with a uniform grind check amplify the one-draw success lower bound. -/
private theorem checked_trials_failure_lt {α : Type} [Fintype α] [SampleableType α]
    (g : ℕ) (good : α → Prop)
    (hprob : 7445 / 10000 < Pr{let d ← $ᵗ α}[good d]) :
    Pr{let draws ← $ᵗ (Fin (2 ^ (g + 7)) → α)
        let checks ← $ᵗ (Fin (2 ^ (g + 7)) → Fin (2 ^ g))}[∀ i,
          ¬ (checks i = 0 ∧ good (draws i))] < ((2 : ℝ≥0∞) ^ 137)⁻¹ := by
  let hit := fun z : α × Fin (2 ^ g) => z.2 = 0 ∧ good z.1
  have hreturn : 7445 / 10000 < (Pr{let d ← $ᵗ α}[good d]).toReal := by
    have hfinite : Pr{let d ← $ᵗ α}[good d] ≠ ⊤ := prEvent_ne_top _
    have hreal := (ENNReal.toReal_lt_toReal (ne_top_of_lt hprob) hfinite).mpr hprob
    simpa only [ENNReal.toReal_div, ENNReal.toReal_ofNat] using hreal
  have hhit : Pr{let z ← $ᵗ (α × Fin (2 ^ g))}[hit z] ≤ 1 := prEvent_le_one _
  have hchance := ENNReal.toReal_mono ENNReal.one_ne_top hhit
  apply (ENNReal.toReal_lt_toReal (prEvent_ne_top _) (by simp)).mp
  rw [uniform_pair_trials (2 ^ (g + 7)) (fun z => ¬ hit z), ENNReal.toReal_pow,
    prEvent_not_eq_one_sub _ hit, ENNReal.toReal_sub_of_le hhit ENNReal.one_ne_top]
  have hfactor : Pr{let z ← $ᵗ (α × Fin (2 ^ g))}[hit z] =
      ((2 : ℝ≥0∞) ^ g)⁻¹ * Pr{let d ← $ᵗ α}[good d] := by
    simpa only [Fintype.card_fin, Nat.cast_pow, Nat.cast_ofNat] using
      uniform_checked_success good (0 : Fin (2 ^ g))
  simp only [hfactor, ENNReal.toReal_one, ENNReal.toReal_mul, ENNReal.toReal_inv,
    ENNReal.toReal_pow, ENNReal.toReal_ofNat] at hchance ⊢
  exact nonce_failure_pow_lt g _ hreturn hchance

/-- A genuine return rate above 0.7445 puts the full nonce search below the failure target. -/
theorem honestNonceSearch_of_affordable (h : PrimeScheduleAffordableReturnGt) :
    HonestNonceSearchFailureLt := by
  intro schedule hCount _ hwork
  exact checked_trials_failure_lt schedule.projectionGrindBits
    (AffordableGenuineReturn (publishedInterval hCount schedule.rank schedule.choice)
      schedule.samplerWork) (h schedule hCount hwork)

end BinaryJoltQed.Piop.Integer
