import BinaryJoltQed.Piop.Integer.Proofs.Tape
import BinaryJoltQed.Piop.Integer.Proofs.Credit

/-! # Bounding work failure across a rejection draw

Give the continuation a bound for each accepted offset. A retry costs one draw and
returns to the same problem. The acceptance probability lies between one half and one,
so checking the two endpoints suffices.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

open Finset
open scoped BigOperators

variable {α β : Type}

/-- Count work failures only. The sampler's separate cap estimate covers other errors. -/
noncomputable def loss (x : RawDraws → SamplerStep α) (K : α → SamplerState → RawDraws → ℝ)
    (w : SamplerState) (r : RawDraws) : ℝ :=
  match (x r).run.run w with
  | (.error e,_) => if e = .work then 1 else 0
  | (.ok a,w') => K a w' r

/-- Continue from the state left by the first step. -/
theorem loss_bind (x : RawDraws → SamplerStep α) (f : RawDraws → α → SamplerStep β)
    (K : β → SamplerState → RawDraws → ℝ) (w : SamplerState) :
    loss (fun r => x r >>= f r) K w =
      loss x (fun a => loss (fun r => f r a) K) w := by
  funext r
  unfold loss
  rw [step_bind]
  cases (x r).run.run w with | mk a s => cases a <;> rfl

/-- A funded debit reduces the balance before evaluating its continuation. -/
theorem loss_pay (c : ℕ) (x : RawDraws → SamplerStep α)
    (K : α → SamplerState → RawDraws → ℝ) (w : SamplerState) (hc : c ≤ w.workLeft) :
    loss (fun r => do debitWork c; x r) K w =
      loss x K ⟨w.drawsUsed,w.workLeft-c⟩ := by
  rw [loss_bind (fun _ => debitWork c) (fun r _ => x r)]
  funext r
  unfold loss
  rw [step_debit _ _ hc]

/-- A continuation bounded by one gives a loss bounded by one on every tape. -/
theorem loss_le (x : RawDraws → SamplerStep α) {K : α → SamplerState → RawDraws → ℝ}
    (h : ∀ a w r, K a w r ≤ 1) (w : SamplerState) (r : RawDraws) : loss x K w r ≤ 1 := by
  unfold loss
  split
  · split <;> norm_num
  · apply h

/-- The loss is zero when the raw-draw cap has already been reached. -/
private theorem loss_raw_cap (work : SamplerWork) (n k : ℕ) (w : SamplerState)
    (h : ¬ w.drawsUsed < rawDrawCap) (K : ℕ → SamplerState → RawDraws → ℝ)
    (r : RawDraws) : loss (fun r => sampleBelowWithin work r n (k+1)) K w r = 0 := by
  have hread : (readRawDraw work r (n-1).size).run.run w = (.error .rawDraws,w) := by
    unfold readRawDraw
    rw [step_bind]
    change ((if h : w.drawsUsed < rawDrawCap then _ else _ : SamplerStep ℕ).run.run w) = _
    rw [dite_eq_right h]
    rfl
  simp only [loss, sampleBelowWithin, step_bind, hread]
  rfl

/-- Interpolate between certain acceptance and acceptance on half the attempts. -/
private theorem mixture_le {n : ℕ} (hn : 0 < n) (hu : n < 2^128)
    (f : ℕ → ℝ) (retry total : ℝ) (ha : mean n f ≤ total)
    (hr : mean n f + retry ≤ 2 * total) :
    (𝔼 a : Fin (2^128), if a.val % 2^(n-1).size < n then f (a.val % 2^(n-1).size)
      else retry) ≤ total := by
  rw [low_bits n hn hu f retry]
  let m := 2^(n-1).size
  obtain ⟨hl,hh⟩ := low_bits_size hn
  have h₁ : (n : ℝ) ≤ m := by exact_mod_cast hl
  have h₂ : (m : ℝ) ≤ 2*n := by exact_mod_cast hh
  apply (div_le_iff₀ (show (0:ℝ) < m by positivity)).mpr
  linarith only [mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr h₂),
    mul_le_mul_of_nonneg_left hr (sub_nonneg.mpr h₁)]

/-- Bound the expected work failure through all retries using a potential on remaining credits. -/
theorem range_loss (s : PrimeSchedule) (n : ℕ) (hn : 0 < n) (hu : n < 2^128)
    (K : ℕ → SamplerState → RawDraws → ℝ) (hK : ∀ a w r, K a w r ≤ 1)
    (B : ℕ → ℝ) (hB : ∀ t, 0 ≤ B t)
    (step : ∀ t, t ≤ 8653 → B t < 1 → 16 ≤ t ∧
      ∃ f : ℕ → ℝ, mean n f ≤ B t ∧ mean n f + B (t-1) ≤ 2 * B t ∧
        ∀ v, v < n → ∀ w d, Fits s w (t-1) → avg d w.drawsUsed (K v w) ≤ f v)
    (t : ℕ) (ht : t ≤ 8653) (w : SamplerState) (d : RawDraws) (hw : Fits s w t) :
    avg d w.drawsUsed (loss (fun r => sampleBelow s.samplerWork r n) K w) ≤ B t := by
  unfold sampleBelow
  generalize attemptCap = k
  induction k generalizing t w d with
  | zero =>
    apply le_trans (b := 0) _ (hB t)
    apply avg_le
    intro r
    simp only [loss, sampleBelowWithin]
    exact le_refl 0
  | succ k ih =>
    by_cases hsmall : 1 ≤ B t
    · exact le_trans (avg_le (loss_le _ hK _)) hsmall
    by_cases hj : w.drawsUsed < rawDrawCap
    · obtain ⟨ht',f,ha,hr,hf⟩ := step t ht (lt_of_not_ge hsmall)
      obtain ⟨hc,hw'⟩ := fits_draw hw ht'
      let w' : SamplerState := ⟨w.drawsUsed+1, w.workLeft-s.samplerWork.rawDraw w.drawsUsed⟩
      let next := fun (a : Fin (2^128)) =>
        let v := a.val % 2^(n-1).size
        if v < n then K v w' else loss (fun r => sampleBelowWithin s.samplerWork r n k) K w'
      have eq : loss (fun r => sampleBelowWithin s.samplerWork r n (k+1)) K w =
          fun r => next (r ⟨w.drawsUsed,hj⟩) r := by
        funext r
        unfold loss
        rw [attempt_step _ _ _ _ hj hc]
        dsimp only [next]
        by_cases hv : (r ⟨w.drawsUsed,hj⟩).val % 2^(n-1).size < n <;>
          simp only [hv,ite_true,ite_false] <;> rfl
      rw [eq, avg_read _ _ hj next]
      refine le_trans ?_ (mixture_le hn hu f _ _ ha hr)
      refine expect_le_expect fun a _ => ?_
      dsimp only [next]
      split
      · exact hf _ (by assumption) w' _ hw'
      · exact ih (t-1) (by omega) w' _ hw'
    · exact le_trans (avg_le fun r => le_of_eq (loss_raw_cap _ _ _ _ hj _ r)) (hB t)

end BinaryJoltQed.Piop.Integer.Risk
