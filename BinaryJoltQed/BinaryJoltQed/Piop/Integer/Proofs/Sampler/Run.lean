import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Bounds
import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Prefix

/-! # Pathwise guarantees for the sampler

The work invariant reserves the remaining raw debits and a separate amount for
the current continuation. Every successful step respects the counter cap even
if the initial allowance was smaller than the worst case.
-/

namespace BinaryJoltQed.Piop.Integer.Sampling

open Finset Risk

variable {α β : Type} {work : SamplerWork}

/-- Upper bound on the charge of one 128-bit test. -/
private def testCost (work : SamplerWork) := work.strongTest (2^128 - 1)

/-- Reserve for one full candidate, including trial division. -/
private def trial (work : SamplerWork) := work.sieve + strongTestCount * testCost work

/-- A funded run reserves all unread raw debits and the remaining fixed charges. -/
private def Ready (work : SamplerWork) (c : ℕ) (w : SamplerState) : Prop :=
  w.drawsUsed ≤ rawDrawCap ∧ (work.worstCase ≤ work.allowance →
    (∑ j ∈ range rawDrawCap, work.rawDraw j) + c ≤
      (∑ j ∈ range w.drawsUsed, work.rawDraw j) + w.workLeft)

/-- A successful return meets its postcondition. Only an underfunded run can fail on work. -/
private def Valid (work : SamplerWork) (P : α → SamplerState → Prop)
    (res : Except SamplerAbort α × SamplerState) : Prop :=
  match res with
  | (.ok a, w) => P a w
  | (.error e, _) => work.worstCase ≤ work.allowance → e ≠ .work

/-- Bind propagates errors and checks the next step only on success. -/
private lemma bind {x : SamplerStep α} {f : α → SamplerStep β} {w : SamplerState}
    {P : α → SamplerState → Prop} {Q : β → SamplerState → Prop}
    (first : Valid work P (x.run.run w))
    (next : ∀ a y, P a y → Valid work Q ((f a).run.run y)) :
    Valid work Q ((x >>= f).run.run w) := by
  rw [step_bind]
  generalize x.run.run w = res at *
  obtain ⟨a, y⟩ := res
  cases a with
  | error => exact first
  | ok a => exact next a y first

/-- A smaller reserve is always available. -/
private lemma Ready.weaken {w : SamplerState} {a b : ℕ} (h : Ready work a w) (le : b ≤ a) :
    Ready work b w :=
  ⟨h.1, fun hw => (Nat.add_le_add_left le _).trans (h.2 hw)⟩

/-- The prefix sum cannot exceed the total raw allocation. -/
private lemma Ready.afford {w : SamplerState} {a : ℕ} (h : Ready work a w)
    (hw : work.worstCase ≤ work.allowance) : a ≤ w.workLeft := by
  have hs := sum_le_sum_of_subset (f := work.rawDraw) (range_mono h.1)
  have := h.2 hw
  omega

/-- Pay a fixed charge from the reserve. -/
private lemma debit {w : SamplerState} {c a : ℕ} (h : Ready work (c+a) w) :
    Valid work (fun _ => Ready work a) ((debitWork c).run.run w) := by
  by_cases hc : c ≤ w.workLeft
  · rw [step_debit _ _ hc]
    refine ⟨h.1, fun hw => ?_⟩
    have := h.2 hw
    dsimp only
    omega
  · rw [debit_error _ _ hc]
    exact fun hw => (hc ((Nat.le_add_right c a).trans (h.afford hw))).elim

/-- The remaining raw budget includes the next draw, and paying it extends the prefix. -/
private lemma range_run (work : SamplerWork) (r : RawDraws) (n k a : ℕ)
    (w : SamplerState) (h : Ready work a w) :
    Valid work (fun v y => v < n ∧ Ready work a y)
      ((sampleBelowWithin work r n k).run.run w) := by
  induction k generalizing w with
  | zero => exact fun _ => SamplerAbort.noConfusion
  | succ k ih =>
    by_cases ok : w.drawsUsed < rawDrawCap ∧ work.rawDraw w.drawsUsed ≤ w.workLeft
    · obtain ⟨hj, hc⟩ := ok
      have next : Ready work a ⟨w.drawsUsed+1, w.workLeft-work.rawDraw w.drawsUsed⟩ := by
        refine ⟨hj, fun hw => ?_⟩
        dsimp only
        rw [sum_range_succ]
        have := h.2 hw
        omega
      rw [attempt_step _ _ _ _ hj hc]
      dsimp only
      split
      · exact ⟨by assumption, next⟩
      · exact ih _ next
    · rw [attempt_error _ _ _ _ _ ok]
      by_cases hj : w.drawsUsed < rawDrawCap
      · rw [ite_eq_left hj]
        intro hw
        have hs := sum_le_sum_of_subset (f := work.rawDraw) (range_mono hj)
        rw [sum_range_succ] at hs
        have := h.2 hw
        exact (ok ⟨hj, by omega⟩).elim
      · rw [ite_eq_right hj]
        exact fun _ => SamplerAbort.noConfusion

/-- Every test fits the 128-bit charge, and an early failure only saves work. -/
private lemma tests_run (work : SamplerWork) (r : RawDraws) (n : ℕ) (hu : n < 2^128)
    (k a : ℕ) (w : SamplerState) (h : Ready work (k * testCost work + a) w) :
    Valid work (fun _ => Ready work a) ((testBases work r n k).run.run w) := by
  have hc : work.strongTest n ≤ testCost work := by
    have hsize := Nat.size_le_size (show n ≤ 2^128-1 by omega)
    unfold testCost SamplerWork.strongTest
    exact Nat.mul_le_mul_left _ (by omega)
  induction k generalizing w with
  | zero =>
    rw [zero_mul, zero_add] at h
    exact h
  | succ k ih =>
    rw [testBases]
    refine bind (range_run work r _ attemptCap _ w h) fun v y hy => ?_
    refine bind (debit (c := work.strongTest n) (a := k * testCost work + a)
      (hy.2.weaken (by rw [Nat.succ_mul]; omega))) fun _ z hz => ?_
    split
    · exact ih z hz
    · exact hz.weaken (Nat.le_add_left _ _)

/-- A successful search returns a tested candidate within the raw draw cap. With the
worst-case allowance, the meter can still pay for all unread raw draws.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
private lemma search_run (i : SamplingInterval) (work : SamplerWork) (r : RawDraws)
    (k : ℕ) (w : SamplerState) (h : Ready work (k * trial work) w) :
    Valid work (fun n y => (i.low ≤ n ∧ n < i.high ∧ Odd n) ∧ Ready work 0 y)
      ((searchCandidates i work r k).run.run w) := by
  induction k generalizing w with
  | zero => exact fun _ => SamplerAbort.noConfusion
  | succ k ih =>
    rw [searchCandidates]
    refine bind (range_run work r i.oddCount attemptCap _ w h) fun v y hy => ?_
    obtain ⟨_, hl, hu, ho⟩ := candidate hy.1
    let a := k * trial work
    have eq : (k+1)*trial work =
        work.sieve + (strongTestCount * testCost work + a) := by
      rw [Nat.succ_mul]
      unfold a trial
      omega
    rw [eq] at hy
    refine bind (debit hy.2) fun _ z hz => ?_
    split
    · exact ih z (hz.weaken (Nat.le_add_left _ _))
    · refine bind (tests_run work r _ (hu.trans i.high_lt) _ a z hz) fun passed u hu' => ?_
      cases passed
      · exact ih u hu'
      · exact ⟨⟨hl, hu, ho⟩, hu'.weaken (Nat.zero_le _)⟩

/-- Every path respects the interval, draw cap and initial work guarantee.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
lemma run_spec (i : SamplingInterval) (work : SamplerWork) (r : RawDraws) :
    match runSampler i work r with
    | (.ok n, w) => (i.low ≤ n ∧ n < i.high ∧ Odd n) ∧ w.drawsUsed ≤ rawDrawCap
    | (.error e, _) => work.worstCase ≤ work.allowance → e ≠ .work := by
  have start : Ready work (candidateCap * trial work) ⟨0, work.allowance⟩ := by
    refine ⟨Nat.zero_le _, fun h => ?_⟩
    simpa [SamplerWork.worstCase, trial, testCost] using h
  have spec : Valid work (fun n w => (i.low ≤ n ∧ n < i.high ∧ Odd n) ∧ Ready work 0 w)
      (runSampler i work r) :=
    search_run i work r candidateCap _ start
  generalize runSampler i work r = z at spec ⊢
  obtain ⟨res, w⟩ := z
  cases res with
  | error => exact spec
  | ok n =>
    change (i.low ≤ n ∧ n < i.high ∧ Odd n) ∧ Ready work 0 w at spec
    exact ⟨spec.1, spec.2.1⟩

end BinaryJoltQed.Piop.Integer.Sampling
