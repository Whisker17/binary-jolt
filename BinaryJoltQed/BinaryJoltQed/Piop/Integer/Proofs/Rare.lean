import BinaryJoltQed.Piop.Integer.Proofs.Tape
import BinaryJoltQed.Piop.Integer.Proofs.Sampler
import VCVio.OracleComp.Constructions.SampleableType.Measure

/-!
# Bounding the density of composites that often pass a strong test

Run the sampler with zero charges. A composite that passes more than 40% of bases has
a definite chance of being returned on the first candidate. The bound on composite
returns therefore limits the fraction of such candidates.
-/

namespace BinaryJoltQed.Piop.Integer.Risk

open Finset OracleComp
open scoped Classical ENNReal

/-- Ignore work debits but keep the draw, attempt and candidate caps.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private def free : SamplerWork := ⟨0, fun _ => 0, 0, 0⟩

/-- The indicator of an event in a real-valued expectation. -/
noncomputable def hit (p : Prop) : ℝ := if p then 1 else 0

/-- An indicator is nonnegative even when the event is undecidable computationally. -/
private theorem hit_nonneg (p : Prop) : 0 ≤ hit p := by
  unfold hit
  split <;> norm_num

/-- Pointwise implication preserves the probability after conditioning on a fixed prefix. -/
private theorem hit_mono {p q : RawDraws → Prop} (d : RawDraws) (j : ℕ)
    (h : ∀ r, p r → q r) :
    avg d j (fun r => hit (p r)) ≤ avg d j (fun r => hit (q r)) := by
  apply expect_le_expect
  intro r _
  dsimp only [hit]
  split
  · rename_i hp
    rw [ite_eq_left (h _ hp)]
  · split <;> norm_num

/-- A retry with rejection probability at most one half halves the possible shortfall. -/
private theorem retry_bound (n m : ℕ) (hn : 0 < m) (hm : m ≤ 2 * n)
    (x : ℝ) (hx : 0 ≤ x) (b : ℕ) :
    (1 - (1 / 2 : ℝ) ^ (b+1)) * x ≤
      (n * x + (m - (n : ℝ)) * ((1 - (1 / 2 : ℝ) ^ b) * x)) / m := by
  have hsize : (m : ℝ) ≤ 2 * (n : ℝ) := by exact_mod_cast hm
  rw [le_div_iff₀ (by positivity), pow_succ]
  linarith only [mul_nonneg (sub_nonneg.mpr hsize)
    (mul_nonneg (show (0 : ℝ) ≤ (1 / 2 : ℝ) ^ b by positivity) hx)]

/-- Count only the first `b` attempts and use the continuation bound after a successful draw. -/
private theorem attempts_lower {n : ℕ} (hn : 0 < n) (hu : n < 2^128) (f : ℕ → ℝ)
    (hf : 0 ≤ mean n f)
    (event : (Except SamplerAbort ℕ × SamplerState) → RawDraws → Prop)
    (b k : ℕ) (hb : b ≤ k) (w : SamplerState) (hc : w.drawsUsed + b ≤ rawDrawCap)
    (hNext : ∀ v < n, ∀ y : SamplerState, y.drawsUsed ≤ w.drawsUsed + b → ∀ d,
      f v ≤ avg d y.drawsUsed (fun r => hit (event (.ok v, y) r))) (d : RawDraws) :
    (1 - (1 / 2 : ℝ)^b) * mean n f ≤ avg d w.drawsUsed (fun r =>
      hit (event ((sampleBelowWithin free r n k).run.run w) r)) := by
  induction b generalizing k w d with
  | zero =>
    rw [pow_zero, sub_self, zero_mul]
    exact le_expect univ_nonempty fun _ _ => hit_nonneg _
  | succ b ih =>
    cases k with
    | zero => omega
    | succ k =>
      let m := 2 ^ (n-1).size
      have hj : w.drawsUsed < rawDrawCap := by omega
      let y : SamplerState := ⟨w.drawsUsed + 1, w.workLeft⟩
      let score := fun (a : Fin (2^128)) (r : RawDraws) =>
        hit (event (if a.val % m < n then (.ok (a.val % m), y)
          else (sampleBelowWithin free r n k).run.run y) r)
      have hStep : ∀ r, hit (event ((sampleBelowWithin free r n (k+1)).run.run w) r) =
          score (r ⟨w.drawsUsed,hj⟩) r := by
        intro r
        rw [attempt_step _ _ _ _ hj (Nat.zero_le _)]
        rfl
      simp only [hStep]
      rw [avg_read d _ hj score]
      obtain ⟨hmin, hmax⟩ := low_bits_size hn
      refine le_trans (retry_bound n m (hn.trans_le hmin) hmax _ hf b) ?_
      rw [← low_bits n hn hu f]
      refine expect_le_expect fun a _ => ?_
      dsimp only [score, m]
      split
      · rename_i hv
        exact hNext _ hv y (by dsimp [y]; omega) _
      · refine ih k (by omega) y (by dsimp [y]; omega) ?_ _
        intro v hv z hz
        exact hNext v hv z (by dsimp [y] at hz; omega)

/-- Ten attempts retain at least 99% of the uniform mass of any marked set of offsets. -/
private theorem sample_lower {n : ℕ} (hn : 0 < n) (hu : n < 2^128)
    (marked : ℕ → Prop) [DecidablePred marked] (p : ℝ) (hp : 0 ≤ p)
    (w : SamplerState) (hc : w.drawsUsed + 10 ≤ rawDrawCap)
    (goal : RawDraws → Prop)
    (hNext : ∀ v < n, marked v → ∀ y : SamplerState, y.drawsUsed ≤ w.drawsUsed + 10 →
      ∀ d, p ≤ avg d y.drawsUsed (fun r =>
        hit ((sampleBelow free r n).run.run w = (.ok v, y) → goal r))) (d : RawDraws) :
    0.99 * mean n (fun v => if marked v then 1 else 0) * p ≤
      avg d w.drawsUsed (fun r => hit (goal r)) := by
  let f := fun v => if marked v then (1 : ℝ) else 0
  have hNonneg : 0 ≤ mean n f := by
    apply div_nonneg _ (Nat.cast_nonneg _)
    exact sum_nonneg fun v _ => by dsimp [f]; split <;> norm_num
  let event := fun z (r : RawDraws) => (sampleBelow free r n).run.run w = z → goal r
  have hMean : mean n (fun v => f v * p) = mean n f * p := by
    rw [mean, mean, ← sum_mul, div_mul_eq_mul_div]
  have h := attempts_lower hn hu (fun v => f v * p) (by rw [hMean]; exact mul_nonneg hNonneg hp)
    event 10 attemptCap (by decide) w hc (by
      intro v hv y hy r
      dsimp only [f]
      split
      · rename_i hm
        rw [one_mul]
        exact hNext v hv hm y hy r
      · rw [zero_mul]
        exact le_expect univ_nonempty fun _ _ => hit_nonneg _) d
  rw [hMean] at h
  refine le_trans ?_ (h.trans (hit_mono d w.drawsUsed (fun _ h => h rfl)))
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_right (by norm_num) (mul_nonneg hNonneg hp)

/-- A successful base draw and a passing test leave the remaining tests unchanged. -/
private theorem test_step {n v k : ℕ} (r : RawDraws) (w y : SamplerState)
    (hSample : (sampleBelow free r (n-3)).run.run w = (.ok v, y))
    (hPass : StrongProbablePrime n (2+v)) :
    (testBases free r n (k+1)).run.run w = (testBases free r n k).run.run y := by
  rw [testBases, step_bind, hSample]
  dsimp only
  rw [step_bind, step_debit _ _ (by simp [free, SamplerWork.strongTest])]
  dsimp only
  rw [ite_eq_left hPass]
  simp [free, SamplerWork.strongTest]

/-- Each further test on a marked composite passes with conditional probability at least 0.396. -/
private theorem tests_lower {n : ℕ} (hlo : 3 < n) (hu : n < 2^128) (hr : Rare n)
    (k : ℕ) (w : SamplerState) (hc : w.drawsUsed + 10 * k ≤ rawDrawCap) (d : RawDraws) :
    (0.396 : ℝ)^k ≤ avg d w.drawsUsed (fun r =>
      hit (((testBases free r n k).run.run w).1 = .ok true)) := by
  induction k generalizing w d with
  | zero =>
    rw [pow_zero]
    apply le_expect univ_nonempty
    intro r _
    change (1 : ℝ) ≤ hit ((Except.ok true : Except SamplerAbort Bool) = .ok true)
    rw [hit, ite_eq_left rfl]
  | succ k ih =>
    rw [pow_succ']
    refine le_trans ?_ (sample_lower (n := n-3) (by omega) (by omega)
      (fun v => StrongProbablePrime n (2+v)) (0.396^k) (by positivity) w (by omega)
      (fun r => ((testBases free r n (k+1)).run.run w).1 = .ok true) ?_ d)
    · apply mul_le_mul_of_nonneg_right _ (by positivity)
      change (0.396 : ℝ) ≤ 0.99 * pass n
      linarith only [hr.2.2]
    · intro v _ hPass y hy d'
      refine (ih y (by omega) d').trans (hit_mono d' y.drawsUsed ?_)
      intro r hRest hSample
      rw [test_step r w y hSample hPass]
      exact hRest

/-- The sampler returns its first candidate when it passes trial division and all strong tests.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private theorem first_candidate (i : SamplingInterval) (v : ℕ) (r : RawDraws) (y : SamplerState)
    (hSample : (sampleBelow free r i.oddCount).run.run ⟨0,0⟩ = (.ok v, y))
    (hs : ¬ HasSmallPrimeFactor (cand i v))
    (hPass : ((testBases free r (cand i v) strongTestCount).run.run y).1 = .ok true) :
    drawPrime i free r = .ok (cand i v) := by
  obtain ⟨z, hz⟩ : ∃ z, (testBases free r (cand i v) strongTestCount).run.run y = (.ok true, z) :=
    ⟨_, Prod.ext hPass rfl⟩
  have hSearch : (searchCandidates i free r candidateCap).run.run ⟨0,0⟩ =
      (.ok (cand i v), z) := by
    rw [show candidateCap = 4095 + 1 by rfl, searchCandidates, step_bind, hSample]
    dsimp only
    rw [step_bind, show free.sieve = 0 by rfl, step_debit _ _ (Nat.zero_le _)]
    dsimp only
    unfold cand at hs hz
    rw [ite_eq_right hs, step_bind]
    rw [show (⟨y.drawsUsed, y.workLeft - 0⟩ : SamplerState) = y by rfl, hz]
    rfl
  exact congrArg Prod.fst hSearch

/-- With no prefix fixed, the indicator average is the uniform event probability. -/
theorem avg_empty (d : RawDraws) (p : RawDraws → Prop) :
    avg d 0 (fun r => hit (p r)) = (Pr{let r ← $ᵗ RawDraws}[p r]).toReal := by
  rw [SampleableType.prEvent_uniformSample p, ENNReal.toReal_div, ENNReal.toReal_natCast,
    ENNReal.toReal_natCast, avg, Fintype.expect_eq_sum_div_card]
  simp only [Nat.not_lt_zero, ite_false, hit, sum_boole]

/-- Comparing first-candidate success with the composite error bounds the exceptional fraction. -/
theorem rare_le (i : SamplingInterval) :
    mean i.oddCount (fun v => if Rare (cand i v) then 1 else 0) ≤ 0.00001 := by
  have hPos : 0 < i.oddCount := by
    obtain ⟨u, hu⟩ := i.low_even
    obtain ⟨v, hv⟩ := i.high_even
    have := i.low_lt_high
    unfold SamplingInterval.oddCount
    omega
  have hHigh : i.oddCount < 2^128 := by
    have := i.high_lt
    unfold SamplingInterval.oddCount
    omega
  let composite := fun r => ∃ n : ℕ, ¬ n.Prime ∧ drawPrime i free r = .ok n
  let d : RawDraws := fun _ => 0
  have hLower := sample_lower hPos hHigh (fun v => Rare (cand i v)) (0.396^strongTestCount)
    (by positivity) ⟨0,0⟩ (by decide) composite (by
      intro v hv hr y hy d'
      have hLo : 3 < cand i v := by
        have := i.low_ge
        unfold cand
        omega
      have hUp : cand i v < 2^128 := by
        have := i.high_lt
        unfold SamplingInterval.oddCount at hv
        unfold cand
        omega
      have hCap : y.drawsUsed + 10 * strongTestCount ≤ rawDrawCap := by
        simp only [strongTestCount, rawDrawCap] at *
        omega
      refine (tests_lower hLo hUp hr strongTestCount y hCap d').trans
        (hit_mono d' y.drawsUsed ?_)
      intro r hPass hSample
      exact ⟨_, hr.2.1, first_candidate i v r y hSample hr.1 hPass⟩) d
  rw [avg_empty] at hLower
  have hUpper := ENNReal.toReal_mono (by simp) (drawPrime_composite_le i free)
  have h := hLower.trans hUpper
  rw [ENNReal.toReal_inv, ENNReal.toReal_pow, ENNReal.toReal_ofNat] at h
  unfold strongTestCount at h
  linarith only [h]

end BinaryJoltQed.Piop.Integer.Risk
