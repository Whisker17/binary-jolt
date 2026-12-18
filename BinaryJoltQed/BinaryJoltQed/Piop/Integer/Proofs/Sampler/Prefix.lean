import BinaryJoltQed.Piop.Integer.Proofs.Tape

/-! # The prime sampler depends only on the draws it reads

The draw counter never decreases. At each bind, agreement through the final
counter therefore covers both the first step and the continuation, even on failure.
-/

namespace BinaryJoltQed.Piop.Integer

namespace SamplerPrefix

variable {α β : Type} {raw other : RawDraws}

/-- The counter never decreases and agreement on the consumed prefix preserves the run. -/
private def Stable (raw other : RawDraws) (x y : SamplerStep α) : Prop :=
  ∀ s : SamplerState, s.drawsUsed ≤ (x.run.run s).2.drawsUsed ∧
    ((∀ i : Fin rawDrawCap, i.val < (x.run.run s).2.drawsUsed → raw i = other i) →
      y.run.run s = x.run.run s)

/-- A stable continuation extends the prefix needed for its first step. -/
private theorem stable_bind {x y : SamplerStep α} {f g : α → SamplerStep β}
    (first : Stable raw other x y) (next : ∀ a, Stable raw other (f a) (g a)) :
    Stable raw other (x >>= f) (y >>= g) := by
  intro s
  obtain ⟨mono, same⟩ := first s
  simp only [Risk.step_bind]
  generalize x.run.run s = result at mono same ⊢
  obtain ⟨result, t⟩ := result
  cases result with
  | error _ =>
    refine ⟨mono, fun agree => ?_⟩
    rw [same agree]
  | ok a =>
    obtain ⟨later, finish⟩ := next a t
    refine ⟨mono.trans later, fun agree => ?_⟩
    rw [same (fun i hi => agree i (hi.trans_le later))]
    exact finish agree

/-- Returning a value leaves the draw counter unchanged. -/
private theorem stable_pure (a : α) : Stable raw other (pure a) (pure a) :=
  fun _ => ⟨le_rfl, fun _ => rfl⟩

/-- Raising an error leaves the draw counter unchanged. -/
private theorem stable_throw (err : SamplerAbort) :
    Stable (α := α) raw other (throw err) (throw err) :=
  fun _ => ⟨le_rfl, fun _ => rfl⟩

/-- An unaffordable debit aborts before changing the sampler state. -/
private theorem debit_failed (s : SamplerState) (cost : ℕ) (short : ¬ cost ≤ s.workLeft) :
    (debitWork cost).run.run s = (.error .work, s) := by
  unfold debitWork
  rw [Risk.step_bind]
  change ((if cost ≤ s.workLeft then _ else _ : SamplerStep Unit).run.run s) = _
  rw [ite_eq_right short]
  rfl

/-- The work meter consumes no draws, even when the debit fails. -/
private theorem stable_debit (cost : ℕ) : Stable raw other (debitWork cost) (debitWork cost) := by
  intro s
  refine ⟨?_, fun _ => rfl⟩
  by_cases funded : cost ≤ s.workLeft
  · rw [Risk.step_debit _ _ funded]
  · rw [debit_failed _ _ funded]

/-- Only a funded read within the cap accesses a draw and increments the counter. -/
private theorem read_step (work : SamplerWork) (tape : RawDraws) (bits : ℕ) (s : SamplerState) :
    (readRawDraw work tape bits).run.run s =
      if live : s.drawsUsed < rawDrawCap then
        if work.rawDraw s.drawsUsed ≤ s.workLeft then
          (.ok ((tape ⟨s.drawsUsed, live⟩).val % 2 ^ bits),
            ⟨s.drawsUsed + 1, s.workLeft - work.rawDraw s.drawsUsed⟩)
        else (.error .work, s)
      else (.error .rawDraws, s) := by
  unfold readRawDraw
  rw [Risk.step_bind]
  change ((if h : s.drawsUsed < rawDrawCap then _ else _ : SamplerStep ℕ).run.run s) = _
  by_cases live : s.drawsUsed < rawDrawCap
  · rw [dite_eq_left live, dite_eq_left live, Risk.step_bind]
    by_cases funded : work.rawDraw s.drawsUsed ≤ s.workLeft
    · rw [Risk.step_debit _ _ funded, ite_eq_left funded]
      rfl
    · rw [debit_failed _ _ funded, ite_eq_right funded]
  · rw [dite_eq_right live, dite_eq_right live]
    rfl

/-- The incremented counter covers exactly the index accessed by a successful read. -/
private theorem stable_read (work : SamplerWork) (bits : ℕ) :
    Stable raw other (readRawDraw work raw bits) (readRawDraw work other bits) := by
  intro s
  by_cases live : s.drawsUsed < rawDrawCap
  · by_cases funded : work.rawDraw s.drawsUsed ≤ s.workLeft
    · simp only [read_step, live, dite_true, funded, ite_true]
      refine ⟨Nat.le_succ _, fun agree => ?_⟩
      rw [agree ⟨_, live⟩ (Nat.lt_succ_self _)]
    · simp only [read_step, live, dite_true, funded, ite_false]
      exact ⟨le_rfl, fun _ => trivial⟩
  · simp only [read_step, live, dite_false]
    exact ⟨le_rfl, fun _ => trivial⟩

/-- Each rejected offset extends the prefix by the draws of the next attempt. -/
private theorem stable_range (work : SamplerWork) (bound attempts : ℕ) :
    Stable raw other (sampleBelowWithin work raw bound attempts)
      (sampleBelowWithin work other bound attempts) := by
  induction attempts with
  | zero => exact stable_throw .rangeAttempts
  | succ attempts ih =>
    simp only [sampleBelowWithin]
    refine stable_bind (stable_read _ _) fun value => ?_
    by_cases small : value < bound
    · simp only [small, ite_true]
      exact stable_pure _
    · simp only [small, ite_false]
      exact ih

/-- The same offsets yield the same strong tests and the same stopping point. -/
private theorem stable_tests (work : SamplerWork) (candidate tests : ℕ) :
    Stable raw other (testBases work raw candidate tests) (testBases work other candidate tests) := by
  induction tests with
  | zero => exact stable_pure true
  | succ tests ih =>
    simp only [testBases]
    refine stable_bind (stable_range work (candidate - 3) attemptCap) fun offset => ?_
    refine stable_bind (stable_debit _) fun _ => ?_
    by_cases passes : StrongProbablePrime candidate (2 + offset)
    · simp only [passes, ite_true]
      exact ih
    · simp only [passes, ite_false]
      exact stable_pure false

/-- The sieve and base tests select the same continuation on both tapes. -/
private theorem stable_search (interval : SamplingInterval) (work : SamplerWork) (count : ℕ) :
    Stable raw other (searchCandidates interval work raw count)
      (searchCandidates interval work other count) := by
  induction count with
  | zero => exact stable_throw .candidates
  | succ count ih =>
    simp only [searchCandidates]
    refine stable_bind (stable_range work interval.oddCount attemptCap) fun offset => ?_
    refine stable_bind (stable_debit _) fun _ => ?_
    by_cases small : HasSmallPrimeFactor (interval.low + 2 * offset + 1)
    · simp only [small, ite_true]
      exact ih
    · simp only [small, ite_false]
      refine stable_bind (stable_tests _ _ _) fun passed => ?_
      cases passed
      · exact ih
      · exact stable_pure _

end SamplerPrefix

open SamplerPrefix

/-- Replacing unread draws preserves the sampler's result, draw count and work balance.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::sample` -/
theorem runSampler_eq_of_prefix (interval : SamplingInterval) (work : SamplerWork)
    (raw other : RawDraws)
    (h : ∀ i : Fin rawDrawCap, i.val < (runSampler interval work raw).2.drawsUsed →
      raw i = other i) :
    runSampler interval work other = runSampler interval work raw := by
  exact (stable_search (raw := raw) (other := other) interval work candidateCap
    ⟨0, work.allowance⟩).2 h

end BinaryJoltQed.Piop.Integer
