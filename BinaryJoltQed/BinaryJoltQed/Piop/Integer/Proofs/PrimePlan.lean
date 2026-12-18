import BinaryJoltQed.Piop.Integer.Proofs.Nonce
import BinaryJoltQed.Piop.Integer.Proofs.PlannedFront
import BinaryJoltQed.Piop.Integer.Proofs.Proth
import BinaryJoltQed.Piop.Integer.Proofs.SearchWork
import BinaryJoltQed.Piop.Integer.Statements

/-!
# Proofs of the statements about the admitted prime schedule

The proofs connect the published constants to the schedule and compose the modular
prefix with the exponent checks. The work estimate uses two exponential bounds.
`SearchWork` bounds the chance of exhausting the sampler's work allowance, and
`TestWork` treats the remaining tests of a prime separately. The `Rare` argument
uses the sampler's composite-return bound to control candidates that pass more
than 40 percent of bases.

## Main statements

* `prothPrimes_prime`: `ProthPrimesPrime`.
* `publishedPrimeCountFloors_dense`: `PublishedPrimeCountFloorsDense`.
* `primeSchedule_modulus_fits`: `PrimeScheduleModulusFits`.
* `primeSchedule_fixed_lifts`: `PrimeScheduleFixedLifts`.
* `primeSchedule_sampled_dense`: `PrimeScheduleSampledDense`.
* `primeSchedule_charges_le`: `PrimeScheduleChargesLe`.
* `primeSchedule_cap_abort_le`: `PrimeScheduleCapAbortLe`.
* `primeSchedule_affordable_return_gt`: `PrimeScheduleAffordableReturnGt`.
* `primeSchedule_abort_le`: `PrimeScheduleAbortLe`.
* `honestNonceSearch_failure_lt`: `HonestNonceSearchFailureLt`.
* `primeScheduleFront_complete`: `PrimeScheduleFrontComplete`.
* `primeScheduleFront_round_by_round_sound`: `PrimeScheduleFrontRoundByRoundSound`.
* `primeScheduleFront_knowledge_sound`: `PrimeScheduleFrontKnowledgeSound`.
-/

namespace BinaryJoltQed.Piop.Integer

open OracleComp
open scoped ENNReal

/-- The published fixed primes are prime. -/
theorem prothPrimes_prime : ProthPrimesPrime := by
  exact publishedFixedPrime_prime

/-- The published intervals have at most 45 odd values per counted prime. -/
theorem publishedPrimeCountFloors_dense : PublishedPrimeCountFloorsDense := by
  unfold PublishedPrimeCountFloorsDense
  decide

/-- The prime of an admitted schedule is odd, above $2^{64}$ and below $2^{128 - r_{\max}}$. -/
theorem primeSchedule_modulus_fits : PrimeScheduleModulusFits := by
  intro s hProth hCount q hq
  cases source : s.source hProth hCount with
  | fixed p hp hl _ =>
    rw [source] at hq
    change q = p at hq
    subst q
    refine ⟨hp.odd_of_ne_two (by omega), hl, ?_⟩
    unfold PrimeSchedule.source at source
    split at source <;> cases source
    have upper : ∀ r, fixedPrimeAt r < modulusHighAt r := by decide
    exact upper s.rank
  | sampled interval work =>
    rw [source] at hq
    obtain ⟨draws,hdraw⟩ := hq
    obtain ⟨hl,hu,odd⟩ := drawPrime_mem_interval interval work draws q hdraw
    refine ⟨odd, ?_, ?_⟩
    · have hlow := interval.low_ge
      obtain ⟨x,hx⟩ := odd
      omega
    · have high : interval.high = modulusHighAt s.rank := by
        unfold PrimeSchedule.source at source
        split at source <;> cases source
        rfl
      exact hu.trans_eq high

/-- The fixed prime of an admitted schedule exceeds $2^D$. -/
theorem primeSchedule_fixed_lifts : PrimeScheduleFixedLifts := by
  intro s hProth hCount q hp hl hu eq
  unfold PrimeSchedule.source at eq
  split at eq
  · rename_i hfixed
    cases eq
    have hpow := Nat.pow_lt_pow_right (by decide : 1 < 2) hfixed
    exact hpow.trans_le (Nat.pow_log_le_self _ (by omega))
  · cases eq

/-- The sampled interval of an admitted schedule is dense and uses the schedule's meter. -/
theorem primeSchedule_sampled_dense : PrimeScheduleSampledDense := by
  intro s hProth hCount interval work eq
  unfold PrimeSchedule.source at eq
  split at eq <;> cases eq
  exact ⟨publishedPrimeCountFloors_dense _ _, rfl⟩

/-- Each raw draw charges at most one permutation.
`crates/binary-jolt-verifier/src/bitz/prime/meter.rs::Meter::raw_draw` -/
theorem primeSchedule_charges_le : PrimeScheduleChargesLe := by
  exact Risk.schedule_charges

/-- The caps of an admitted schedule's sampler abort with probability at most $2^{-128}$. -/
theorem primeSchedule_cap_abort_le : PrimeScheduleCapAbortLe := by
  intro s hCount
  exact drawPrime_capAbort_le (publishedInterval hCount s.rank s.choice) s.samplerWork
    (publishedPrimeCountFloors_dense s.rank s.choice)

/-- The two tail errors and the work bound leave more than the required success mass. -/
private theorem return_arithmetic {good bad cap work comp b : ℝ}
    (hbad : bad ≤ cap + work + comp) (total : good + bad = 1)
    (hcap : cap ≤ (2^128 : ℝ)⁻¹) (hcomp : comp ≤ (2^128 : ℝ)⁻¹)
    (hw : work ≤ b) (hb : b < 0.25) : 7445 / 10000 < good := by
  linarith

-- Avoid unfolding the uniform measure when comparing its real-valued probabilities.
attribute [local irreducible] ENNReal.toReal

/-- A run without a genuine return must abort or return a composite. -/
private theorem genuine_return_gt (i : SamplingInterval) (w : SamplerWork)
    (b : ℝ) (hb : b < 0.25)
    (hc : capAbortProbability i w ≤ ((2 : ℝ≥0∞)^128)⁻¹)
    (hw : (workAbortProbability i w).toReal ≤ b) :
    (7445 / 10000 : ℝ≥0∞) < Pr{let r ← $ᵗ RawDraws}[AffordableGenuineReturn i w r] := by
  let good := AffordableGenuineReturn i w
  let composite := fun r => ∃ q : ℕ, ¬ q.Prime ∧ drawPrime i w r = .ok q
  have bad : Pr{let r ← $ᵗ RawDraws}[¬ good r] ≤
      primeAbortProbability (.sampled i w) + Pr{let r ← $ᵗ RawDraws}[composite r] := by
    unfold primeAbortProbability
    apply prEvent_le_prEvent_add_prEvent_of_imp
    intro r hbad hcomp
    cases hd : drawPrime i w r with
    | error => rfl
    | ok q => exact False.elim (hbad ⟨q, by_contra fun hn => hcomp ⟨q,hn,hd⟩,hd⟩)
  rw [primeAbortProbability_split i w] at bad
  have hcap := ENNReal.toReal_mono (by simp) hc
  have hcomp := ENNReal.toReal_mono (by simp) (drawPrime_composite_le i w)
  have capFin : capAbortProbability i w ≠ ⊤ := prEvent_ne_top _
  have workFin : workAbortProbability i w ≠ ⊤ := prEvent_ne_top _
  have compFin : Pr{let r ← $ᵗ RawDraws}[composite r] ≠ ⊤ := prEvent_ne_top _
  have hbad := ENNReal.toReal_mono (ENNReal.add_ne_top.mpr
    ⟨ENNReal.add_ne_top.mpr ⟨capFin,workFin⟩,compFin⟩) bad
  rw [ENNReal.toReal_add (ENNReal.add_ne_top.mpr ⟨capFin,workFin⟩) compFin,
    ENNReal.toReal_add capFin workFin] at hbad
  have total := congrArg ENNReal.toReal (prEvent_add_prEvent_not_eq_prEvent_true ($ᵗ RawDraws) good)
  rw [prEvent_true_eq_one, ENNReal.toReal_one,
    ENNReal.toReal_add (prEvent_ne_top _) (prEvent_ne_top _)] at total
  apply (ENNReal.toReal_lt_toReal (ENNReal.div_ne_top (by simp) (by norm_num)) (prEvent_ne_top _)).mp
  simp only [ENNReal.toReal_div, ENNReal.toReal_ofNat, ENNReal.toReal_pow,
    ENNReal.toReal_inv] at hcap hcomp ⊢
  change (Pr{let r ← $ᵗ RawDraws}[composite r]).toReal ≤ _ at hcomp
  change (7445 / 10000 : ℝ) < (Pr{let r ← $ᵗ RawDraws}[good r]).toReal
  refine return_arithmetic hbad total ?_ ?_ hw hb
  · exact hcap
  · exact hcomp

-- Keep the exponential bound abstract when specializing it at the initial allowance.
attribute [local irreducible] Risk.risk

/-- With 34,612 weight units left, one run returns a genuine prime with probability above $0.7445$. -/
theorem primeSchedule_affordable_return_gt : PrimeScheduleAffordableReturnGt := by
  intro s hCount hwork
  exact genuine_return_gt (publishedInterval hCount s.rank s.choice) s.samplerWork
    (Risk.risk 8653) Risk.risk_init
    (primeSchedule_cap_abort_le s hCount)
    (Risk.work_le s hCount publishedPrimeCountFloors_dense hwork)

/-- An abort is disjoint from the event of returning a genuine prime. -/
private theorem abort_of_return (i : SamplingInterval) (w : SamplerWork)
    (h : (7445 / 10000 : ℝ≥0∞) < Pr{let r ← $ᵗ RawDraws}[AffordableGenuineReturn i w r]) :
    primeAbortProbability (.sampled i w) ≤ 2555 / 10000 := by
  let good := AffordableGenuineReturn i w
  have disjoint : primeAbortProbability (.sampled i w) ≤ Pr{let r ← $ᵗ RawDraws}[¬ good r] := by
    unfold primeAbortProbability
    apply prEvent_mono
    rintro r herr ⟨q,_,hq⟩
    rw [hq] at herr
    contradiction
  rw [prEvent_not_eq_one_sub] at disjoint
  refine disjoint.trans ((tsub_le_tsub_left h.le 1).trans ?_)
  rw [tsub_le_iff_right, ← ENNReal.add_div]
  norm_num
  rw [ENNReal.div_self (by norm_num) (by simp)]

/-- With 34,612 weight units left for sampling, the prime source aborts with probability at most $0.2555$. -/
theorem primeSchedule_abort_le : PrimeScheduleAbortLe := by
  intro s hProth hCount hwork
  unfold PrimeSchedule.source
  split
  · exact zero_le
  · exact abort_of_return _ _ (primeSchedule_affordable_return_gt s hCount hwork)

/-- With a positive grind and 34,612 weight units left, nonce search fails with probability below $2^{-137}$. -/
theorem honestNonceSearch_failure_lt : HonestNonceSearchFailureLt := by
  exact honestNonceSearch_of_affordable primeSchedule_affordable_return_gt

/-- The front of an admitted schedule is complete. -/
theorem primeScheduleFront_complete : PrimeScheduleFrontComplete := by
  exact plannedFront_complete primeSchedule_modulus_fits

/-- The front of an admitted schedule is round-by-round sound. -/
theorem primeScheduleFront_round_by_round_sound : PrimeScheduleFrontRoundByRoundSound := by
  exact plannedFront_round_by_round_sound primeSchedule_fixed_lifts

/-- The front of an admitted schedule is round-by-round knowledge sound. -/
theorem primeScheduleFront_knowledge_sound : PrimeScheduleFrontKnowledgeSound := by
  exact plannedFront_knowledge_sound primeSchedule_fixed_lifts

end BinaryJoltQed.Piop.Integer
