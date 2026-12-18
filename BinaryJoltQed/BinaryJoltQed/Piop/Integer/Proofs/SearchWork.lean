import BinaryJoltQed.Piop.Integer.Proofs.TestWork
import BinaryJoltQed.Piop.Integer.Proofs.Weights
import BinaryJoltQed.Piop.Integer.Proofs.Rare

/-!
# Work failure for the published prime sampler

The average candidate factor is at most 0.992. This leaves room for the sieve and
the retries of the range draw. The resulting exponential bound applies inductively
to the entire search, starting with 8,653 credits of four weight units each.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

open OracleComp
open scoped Classical ENNReal

-- Compare the bounds symbolically without expanding the exponential functions.
attribute [local irreducible] risk primeRisk

/-- Returning an accepted candidate cannot cause a work failure.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime` -/
private noncomputable def finish (_ : ℕ) (_ : SamplerState) (_ : RawDraws) : ℝ := 0

/-- The terminal work loss is bounded by one.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private theorem finish_le (n : ℕ) (w : SamplerState) (r : RawDraws) :
    finish n w r ≤ 1 := zero_le_one

/-- A sieve rejection resumes immediately. For a survivor use the prime or composite estimate.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private theorem candidate_loss (s : PrimeSchedule) (n : ℕ) (hl : 2^64 < n) (hu : n < 2^127)
    (more : RawDraws → SamplerStep ℕ)
    (ih : ∀ t, t ≤ 8653 → ∀ w d, Fits s w t →
      avg d w.drawsUsed (loss more finish w) ≤ risk t)
    (t : ℕ) (hlo : 5200 ≤ t) (ht : t ≤ 8653) (w : SamplerState) (d : RawDraws)
    (hw : Fits s w t) :
    avg d w.drawsUsed (loss (fun r => do
      if HasSmallPrimeFactor n then more r
      else if ← testBases s.samplerWork r n strongTestCount then pure n else more r)
      finish w) ≤ weight n * risk t := by
  by_cases sieve : HasSmallPrimeFactor n
  · have hnp : ¬ n.Prime := fun hp => prime_unsieved hp hl sieve
    have hr : ¬ Rare n := fun h => h.1 sieve
    simp only [sieve, ite_true, weight, not_true_eq_false, hnp, hr, ite_false, mul_zero,
      add_zero, sub_zero, one_mul]
    exact ih t ht w d hw
  simp only [sieve, ite_false]
  rw [loss_bind]
  let K := fun b : Bool => loss (fun r => if b then pure n else more r) finish
  have hK : ∀ a w r, K a w r ≤ 1 := fun _ => loss_le _ finish_le
  have hfin : FinishBound s K := by
    intro t ht w d hw
    exact avg_le fun _ => le_refl 0
  by_cases hp : n.Prime
  · have hr : ¬ Rare n := fun h => h.2.1 hp
    have bound := prime_loss hl hu K hK hp hfin strongTestCount t ht w d hw
    refine bound.trans ((primeRisk_bound hlo).trans ?_)
    apply mul_le_mul_of_nonneg_right _ (risk_pos t).le
    norm_num [weight, sieve, hp, hr]
  by_cases hr : Rare n
  · refine (avg_le (loss_le _ hK _)).trans ?_
    norm_num [weight, sieve, hp, hr]
    linarith only [risk_min ht]
  · have hpass : pass n ≤ 0.4 := le_of_not_gt fun h => hr ⟨sieve,hp,h⟩
    refine (composite_loss hl hu K hK hpass hfin ih strongTestCount t ht w d hw).trans ?_
    apply mul_le_mul_of_nonneg_right _ (risk_pos t).le
    norm_num [weight, sieve, hp, hr]

/-- After charging one draw and the sieve, both endpoint inequalities still hold. -/
private theorem candidate_bounds {i : SamplingInterval} (u : ℕ)
    (h : mean i.oddCount (fun v => weight (cand i v)) ≤ 0.992) :
    let a := mean i.oddCount (fun v => weight (cand i v) * risk (u-1-14))
    a ≤ risk u ∧ a + risk (u-1) ≤ 2 * risk u := by
  dsimp only
  rw [mean_mul]
  have hm := mul_le_mul_of_nonneg_right h (risk_pos (u-1-14)).le
  constructor <;> linarith only [hm, risk_sieve (u-1), risk_draw u, risk_pos u]

/-- Induct over candidates, charging each rejection draw before evaluating its offset.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private theorem search_loss (s : PrimeSchedule) (i : SamplingInterval) (hhigh : i.high ≤ 2^127)
    (hm : mean i.oddCount (fun v => weight (cand i v)) ≤ 0.992)
    (k t : ℕ) (ht : t ≤ 8653) (w : SamplerState) (d : RawDraws) (hw : Fits s w t) :
    avg d w.drawsUsed (loss (fun r => searchCandidates i s.samplerWork r k) finish w)
      ≤ risk t := by
  have hpos : 0 < i.oddCount := by
    obtain ⟨a,ha⟩ := i.low_even
    obtain ⟨b,hb⟩ := i.high_even
    have := i.low_lt_high
    unfold SamplingInterval.oddCount
    omega
  induction k generalizing t w d with
  | zero =>
    refine le_trans (b := 0) (avg_le ?_) (risk_pos t).le
    intro r
    simp only [loss, searchCandidates]
    exact le_refl 0
  | succ k ih =>
    simp only [searchCandidates]
    rw [loss_bind]
    refine range_loss s i.oddCount hpos (by unfold SamplingInterval.oddCount; omega)
      _ (fun _ => loss_le _ finish_le) risk (fun _ => (risk_pos _).le) ?_ t ht w d hw
    intro u hu hsmall
    have hcredit : 5220 < u := lt_of_not_ge fun h => hsmall.not_ge (risk_small h)
    obtain ⟨ha,hr⟩ := candidate_bounds u hm
    refine ⟨by omega, fun v => weight (cand i v) * risk (u-1-14), ha, hr, ?_⟩
    intro v hv w' d' hw'
    have hlo : 2^64 < cand i v := by have := i.low_ge; unfold cand; omega
    have hhi : cand i v < 2^127 := by
      unfold SamplingInterval.oddCount at hv
      unfold cand
      omega
    obtain ⟨hpay,hleft⟩ := fits_pay hw' (by omega : 14+8 ≤ u-1)
      (show s.samplerWork.sieve ≤ 500*14 from (by decide : sieveCharge ≤ 500*14))
    rw [loss_pay _ _ _ _ hpay]
    have bound := candidate_loss s (cand i v) hlo hhi (fun r => searchCandidates i s.samplerWork r k)
      ih (u-1-14) (by omega) (by omega) _ d' hleft
    unfold cand at bound ⊢
    exact bound

/-- The search loss counts exactly the work failures.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private theorem work_indicator (s : PrimeSchedule) (i : SamplingInterval) (r : RawDraws) :
    loss (fun r => searchCandidates i s.samplerWork r candidateCap) finish
      ⟨0,s.samplerWork.allowance⟩ r = hit (drawPrime i s.samplerWork r = .error .work) := by
  unfold drawPrime runSampler loss
  cases (searchCandidates i s.samplerWork r candidateCap).run.run ⟨0,s.samplerWork.allowance⟩ with
  | mk res w =>
    cases res with
    | error e => cases e <;> simp [hit]
    | ok n => simp [finish, hit]

/-- With the empty prefix, expected loss is exactly the probability of work exhaustion.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private theorem initial_loss (s : PrimeSchedule) (i : SamplingInterval) (d : RawDraws) :
    avg d 0 (loss (fun r => searchCandidates i s.samplerWork r candidateCap) finish
      ⟨0,s.samplerWork.allowance⟩) = (workAbortProbability i s.samplerWork).toReal := by
  have heq : loss (fun r => searchCandidates i s.samplerWork r candidateCap) finish
      ⟨0,s.samplerWork.allowance⟩ = fun r => hit (drawPrime i s.samplerWork r = .error .work) :=
    funext (work_indicator s i)
  rw [heq, avg_empty]
  rfl

/-- Integrate the conditional estimate at the initial meter state. -/
private theorem work_le_risk (s : PrimeSchedule) (i : SamplingInterval)
    (high : i.high ≤ 2^127) (hm : mean i.oddCount (fun v => weight (cand i v)) ≤ 0.992)
    (t : ℕ) (ht : t ≤ 8653) (hw : Fits s ⟨0,s.samplerWork.allowance⟩ t) :
    (workAbortProbability i s.samplerWork).toReal ≤ risk t := by
  rw [← initial_loss s i (fun _ => 0)]
  exact search_loss s i high hm candidateCap t ht ⟨0,s.samplerWork.allowance⟩ (fun _ => 0) hw

/-- The entry balance alone supplies all 8,653 credits, even for a full squeeze block. -/
private theorem initial_fits (s : PrimeSchedule)
    (hwork : 34612 * meterScale ≤ s.samplerWork.allowance) :
    Fits s ⟨0,s.samplerWork.allowance⟩ 8653 := by
  unfold Fits
  dsimp only
  exact (show 500 * 8653 ≤ 34612 * meterScale by decide).trans
    (hwork.trans (Nat.le_add_right _ _))

/-- At the published allowance the meter failure probability is at most `risk 8653`. -/
theorem work_le (s : PrimeSchedule) (hCount : PublishedPrimeCountBound)
    (hdense : PublishedPrimeCountFloorsDense)
    (hwork : 34612 * meterScale ≤ s.samplerWork.allowance) :
    (workAbortProbability (publishedInterval hCount s.rank s.choice) s.samplerWork).toReal
      ≤ risk 8653 := by
  let i := publishedInterval hCount s.rank s.choice
  have high : i.high ≤ 2^127 := by
    have hh : ∀ rank, modulusHighAt rank ≤ 2^127 := by decide
    exact hh s.rank
  have hm := weight_le hCount s.rank s.choice (hdense _ _) (rare_le i)
  have hw := initial_fits s hwork
  exact work_le_risk s i high hm 8653 le_rfl hw

end BinaryJoltQed.Piop.Integer.Risk
