import BinaryJoltQed.Piop.Integer.Proofs.StrongTest
import VCVio.OracleComp.Constructions.SampleableType.Measure

/-! # Conditional upper bounds for the sampler

The continuation after each successful range draw sees an independent suffix.
The same induction treats ordinary probabilities and the exponential moment for
the raw cap. Work failure has zero cost for all these events.
-/

namespace BinaryJoltQed.Piop.Integer.Sampling

open Risk Finset OracleComp
open scoped Classical ENNReal BigOperators

/-- Indicator of a terminal event. -/
noncomputable def mark (p : Prop) : ℝ := if p then 1 else 0

/-- An event on the final result of the sampler. -/
abbrev Event := Except SamplerAbort ℕ → Prop

/-- After j raw draws, one logical draw costs at most A times the continuation in units of `scale j`, plus range failure. -/
structure Model (p : Event) where
  scale : ℕ → ℝ
  A : ℝ
  floor : ℝ
  pos : ∀ j, 0 < scale j
  nonneg : 0 ≤ floor
  amp : 1 ≤ A
  certain : ∀ j, scale (j+1) ≤ A * scale j
  half : ∀ j, (1 + A) * scale (j+1) ≤ 2 * A * scale j
  raw : ∀ j, rawDrawCap ≤ j → mark (p (.error .rawDraws)) ≤ A * floor * scale j
  range_scale : p (.error .rangeAttempts) → ∀ j, scale j = 1
  work : ¬p (.error .work)

/-- Worst-case probability of k consecutive retries counted by the event. -/
noncomputable def retries (p : Event) (k : ℕ) :=
  mark (p (.error .rangeAttempts)) * (1/2 : ℝ)^k

/-- A continuation consumes only the remaining suffix of the tape. -/
noncomputable def cost {α : Type} (p : Event) (x : RawDraws → SamplerStep α)
    (K : α → SamplerState → RawDraws → ℝ) (w : SamplerState) (r : RawDraws) : ℝ :=
  match (x r).run.run w with
  | (.error e, _) => mark (p (.error e))
  | (.ok a, y) => K a y r

variable {p : Event} (m : Model p) {α β : Type}

/-- A conditional estimate holds after every prefix, uniformly in remaining work. -/
def Bounded (m : Model p) (K : SamplerState → RawDraws → ℝ) (x : ℝ) : Prop :=
  ∀ w d, avg d w.drawsUsed (K w) ≤ x * m.scale w.drawsUsed

/-- Bounds can be increased because the scale is positive. -/
lemma Bounded.mono {m : Model p} {K : SamplerState → RawDraws → ℝ} {x y : ℝ}
    (h : Bounded m K x) (le : x ≤ y) : Bounded m K y :=
  fun w d => (h w d).trans (mul_le_mul_of_nonneg_right le (m.pos _).le)

/-- Factor the first step out of a compound continuation. -/
lemma cost_bind (x : RawDraws → SamplerStep α) (f : RawDraws → α → SamplerStep β)
    (K : β → SamplerState → RawDraws → ℝ) :
    cost p (fun r => x r >>= f r) K =
      cost p x (fun a => cost p (fun r => f r a) K) := by
  funext w r
  unfold cost
  rw [step_bind]
  cases (x r).run.run w with | mk a s => cases a <;> rfl

/-- An unfunded debit stops before the next draw. -/
lemma debit_error (w : SamplerState) (c : ℕ) (h : ¬c ≤ w.workLeft) :
    (debitWork c).run.run w = (.error .work, w) := by
  unfold debitWork
  rw [step_bind]
  change ((if c ≤ w.workLeft then _ else _ : SamplerStep Unit).run.run w) = _
  rw [ite_eq_right h]
  rfl

/-- A debit preserves a nonnegative bound since a work abort contributes zero. -/
lemma pay (c : ℕ) (x : RawDraws → SamplerStep α) (K : α → SamplerState → RawDraws → ℝ)
    {b : ℝ} (hb : 0 ≤ b) (h : Bounded m (cost p x K) b) :
    Bounded m (cost p (fun r => do debitWork c; x r) K) b := by
  intro w d
  rw [cost_bind (fun _ => debitWork c) (fun r _ => x r)]
  by_cases hc : c ≤ w.workLeft
  · refine le_trans (le_of_eq ?_) (h ⟨w.drawsUsed, w.workLeft-c⟩ d)
    apply congrArg (avg d w.drawsUsed)
    funext r
    simp only [cost, step_debit _ _ hc]
  · apply avg_le
    intro r
    simp only [cost, debit_error _ _ hc, mark, m.work, ite_false]
    exact mul_nonneg hb (m.pos _).le

/-- A half-success mixture suffices since acceptance is between half and one. -/
private lemma mixture {n : ℕ} (hn : 0 < n) (hu : n < 2^128)
    (f : ℕ → ℝ) (retry total : ℝ) (ha : mean n f ≤ total)
    (hr : mean n f + retry ≤ 2 * total) :
    (𝔼 a : Fin (2^128), if a.val % 2^(n-1).size < n then f (a.val % 2^(n-1).size)
      else retry) ≤ total := by
  rw [low_bits n hn hu f retry]
  let width := 2^(n-1).size
  obtain ⟨hl, hh⟩ := low_bits_size hn
  have h₁ : (n : ℝ) ≤ width := by exact_mod_cast hl
  have h₂ : (width : ℝ) ≤ 2*n := by exact_mod_cast hh
  apply (div_le_iff₀ (show (0 : ℝ) < width by positivity)).mpr
  linarith only [mul_le_mul_of_nonneg_left ha (sub_nonneg.mpr h₂),
    mul_le_mul_of_nonneg_left hr (sub_nonneg.mpr h₁)]

/-- Account for a raw read and one fewer available retry. -/
private lemma endpoints {n : ℕ} {f : ℕ → ℝ} {x : ℝ}
    (hx : m.floor ≤ x) (hm : mean n f ≤ x) (j k : ℕ) :
    let a := mean n fun v => f v * m.scale (j+1)
    let total := m.A * x * m.scale j + retries p (k+1)
    a ≤ total ∧ a + (m.A * x * m.scale (j+1) + retries p k) ≤ 2 * total := by
  dsimp only
  rw [show mean n (fun v => f v * m.scale (j+1)) = mean n f * m.scale (j+1) by
    rw [mean, mean, ← sum_mul, div_mul_eq_mul_div]]
  have h := mul_le_mul_of_nonneg_right hm (m.pos (j+1)).le
  have h0 := m.nonneg.trans hx
  have hr : 0 ≤ retries p k := by unfold retries mark; split <;> positivity
  rw [show retries p (k+1) = retries p k * (1/2) by rw [retries, retries, pow_succ, mul_assoc]]
  constructor
  · linarith only [h, hr, mul_le_mul_of_nonneg_left (m.certain j) h0]
  · linarith only [h, mul_le_mul_of_nonneg_left (m.half j) h0]

/-- The raw cap and unaffordable reads leave the state unchanged. -/
lemma attempt_error (work : SamplerWork) (n k : ℕ) (w : SamplerState) (r : RawDraws)
    (h : ¬(w.drawsUsed < rawDrawCap ∧ work.rawDraw w.drawsUsed ≤ w.workLeft)) :
    (sampleBelowWithin work r n (k+1)).run.run w =
      (if w.drawsUsed < rawDrawCap then .error .work else .error .rawDraws, w) := by
  rw [sampleBelowWithin, step_bind]
  have read : (readRawDraw work r (n-1).size).run.run w =
      (if w.drawsUsed < rawDrawCap then .error .work else .error .rawDraws, w) := by
    unfold readRawDraw
    rw [step_bind]
    change ((if h : w.drawsUsed < rawDrawCap then _ else _ : SamplerStep ℕ).run.run w) = _
    split
    · rename_i hj
      rw [step_bind, debit_error _ _ (fun hc => h ⟨hj, hc⟩)]
    · rfl
  rw [read]
  by_cases hj : w.drawsUsed < rawDrawCap <;> simp only [hj, ite_true, ite_false]

/-- Average each accepted offset against its continuation, retrying on the rejected tail. -/
lemma draw (work : SamplerWork) {n : ℕ} (hn : 0 < n) (hu : n < 2^128)
    (K : ℕ → SamplerState → RawDraws → ℝ) (f : ℕ → ℝ) {x : ℝ}
    (hx : m.floor ≤ x) (hm : mean n f ≤ x) (hf : ∀ v < n, Bounded m (K v) (f v))
    (k : ℕ) (w : SamplerState) (d : RawDraws) :
    avg d w.drawsUsed (cost p (fun r => sampleBelowWithin work r n k) K w) ≤
      m.A * x * m.scale w.drawsUsed + retries p k := by
  have nonneg := mul_nonneg (zero_le_one.trans m.amp) (m.nonneg.trans hx)
  induction k generalizing w d with
  | zero =>
    apply avg_le
    intro r
    simp only [cost, sampleBelowWithin, retries, pow_zero, mul_one]
    exact le_add_of_nonneg_left (mul_nonneg nonneg (m.pos _).le)
  | succ k ih =>
    by_cases funded : w.drawsUsed < rawDrawCap ∧ work.rawDraw w.drawsUsed ≤ w.workLeft
    · obtain ⟨hj, hc⟩ := funded
      let y : SamplerState := ⟨w.drawsUsed+1, w.workLeft-work.rawDraw w.drawsUsed⟩
      let next := fun (a : Fin (2^128)) =>
        let v := a.val % 2^(n-1).size
        if v < n then K v y else cost p (fun r => sampleBelowWithin work r n k) K y
      have eq : cost p (fun r => sampleBelowWithin work r n (k+1)) K w =
          fun r => next (r ⟨w.drawsUsed, hj⟩) r := by
        funext r
        unfold cost
        rw [attempt_step _ _ _ _ hj hc]
        dsimp only [next]
        by_cases hv : (r ⟨w.drawsUsed, hj⟩).val % 2^(n-1).size < n <;>
          simp only [hv, ite_true, ite_false] <;> rfl
      rw [eq, avg_read _ _ hj next]
      obtain ⟨ha, hr⟩ := endpoints m hx hm w.drawsUsed k
      refine le_trans ?_ (mixture hn hu _ _ _ ha hr)
      refine expect_le_expect fun a _ => ?_
      dsimp only [next]
      split
      · exact hf _ (by assumption) y _
      · exact ih y _
    · apply avg_le
      intro r
      have hr : 0 ≤ retries p (k+1) := by unfold retries mark; split <;> positivity
      refine le_trans ?_ (le_add_of_nonneg_right hr)
      simp only [cost, attempt_error _ _ _ _ _ funded]
      by_cases hj : w.drawsUsed < rawDrawCap
      · simp only [mark, m.work, ite_false, hj, ite_true]
        exact mul_nonneg nonneg (m.pos _).le
      · rw [ite_eq_right hj]
        exact (m.raw _ (le_of_not_gt hj)).trans (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hx (zero_le_one.trans m.amp)) (m.pos _).le)

/-- One logical draw, including its possible range failure. -/
lemma logical (work : SamplerWork) {n : ℕ} (hn : 0 < n) (hu : n < 2^128)
    (K : ℕ → SamplerState → RawDraws → ℝ) (f : ℕ → ℝ) {x y : ℝ}
    (hx : m.floor ≤ x) (hm : mean n f ≤ x)
    (hy : m.A * x + retries p attemptCap ≤ y)
    (hf : ∀ v < n, Bounded m (K v) (f v)) :
    Bounded m (cost p (fun r => sampleBelow work r n) K) y := by
  intro w d
  refine (draw m work hn hu K f hx hm hf attemptCap w d).trans ?_
  refine le_trans ?_ (mul_le_mul_of_nonneg_right hy (m.pos _).le)
  rw [add_mul]
  by_cases h : p (.error .rangeAttempts)
  · rw [m.range_scale h, mul_one, mul_one]
  · simp [retries, mark, h]

/-- Constant costs average to their common value. -/
lemma mean_constant {n : ℕ} (hn : 0 < n) (x : ℝ) : mean n (fun _ => x) = x := by
  simp only [mean, sum_const, card_range, nsmul_eq_mul]
  exact mul_div_cancel_left₀ x (by positivity)

/-- Interpolate between the two continuations using the exact number of hits. -/
lemma binary_mean {n : ℕ} (hn : 0 < n) (P : ℕ → Prop) [DecidablePred P] (x y : ℝ) :
    mean n (fun v => if P v then x else y) =
      y + ((range n).filter P).card / (n : ℝ) * (x-y) := by
  have he (v : ℕ) : (if P v then x else y) = y + (if P v then (1 : ℝ) else 0) * (x-y) := by
    split <;> ring
  simp only [he, mean, sum_add_distrib, ← sum_mul, sum_boole, add_div]
  rw [show (∑ _v ∈ range n, y) / (n : ℝ) = y from mean_constant hn y]
  ring

/-- The expected cost of one more test, with a fallback search of cost h. -/
noncomputable def testMean (n : ℕ) (t h : ℝ) : ℝ :=
  if n.Prime then t else (t + 3*h)/4

/-- Primes always pass. A composite continues at most a quarter of the time. -/
private lemma test_mean_le {n : ℕ} (hl : 2^64 < n) (ho : Odd n)
    (hs : ¬ HasSmallPrimeFactor n) {t h : ℝ} (ht : ¬n.Prime → h ≤ t) :
    mean (n-3) (fun v => if StrongProbablePrime n (2+v) then t else h) ≤ testMean n t h := by
  have pos : 0 < n-3 := by omega
  unfold testMean
  split
  · rename_i hp
    refine le_of_eq (Eq.trans ?_ (mean_constant pos t))
    unfold mean
    congr 1
    exact sum_congr rfl fun v hv => ite_eq_left (prime_passes hp hl (mem_range.mp hv))
  · rename_i hp
    rw [binary_mean pos]
    have hq : (((range (n-3)).filter fun v => StrongProbablePrime n (2+v)).card : ℝ) /
        ((n-3 : ℕ) : ℝ) ≤ 1/4 := by
      rw [div_le_div_iff₀ (by positivity) (by norm_num), one_mul, mul_comm]
      exact_mod_cast StrongTest.quarter (by omega) hp ho hs
    linarith only [mul_le_mul_of_nonneg_right hq (sub_nonneg.mpr (ht hp))]

/-- The test sequence stops on the first failed base, or returns after k passes. -/
private lemma tests (work : SamplerWork) {n : ℕ} (hl : 2^64 < n) (hu : n < 2^128)
    (ho : Odd n) (hs : ¬ HasSmallPrimeFactor n)
    (K : Bool → SamplerState → RawDraws → ℝ) (t : ℕ → ℝ) (h : ℝ)
    (ht : ∀ k, 0 ≤ t k) (hh : 0 ≤ h) (more : Bounded m (K false) h)
    (finish : Bounded m (K true) (t 0)) (dom : ∀ k, ¬n.Prime → h ≤ t k)
    (step : ∀ k, m.floor ≤ testMean n (t k) h ∧
      m.A * testMean n (t k) h + retries p attemptCap ≤ t (k+1)) (k : ℕ) :
    Bounded m (cost p (fun r => testBases work r n k) K) (t k) := by
  induction k with
  | zero => exact finish
  | succ k ih =>
    simp only [testBases]
    rw [cost_bind]
    refine logical m work (by omega) (by omega) _ _ (step k).1
      (test_mean_le hl ho hs (dom k)) (step k).2 ?_
    intro v hv
    by_cases pass : StrongProbablePrime n (2+v)
    · simp only [pass, ite_true]
      exact pay m _ _ _ (ht k) ih
    · simp only [pass, ite_false]
      exact pay m _ _ _ hh more

/-- The odd offsets form a nonempty range fitting in one raw draw. -/
lemma offsets (i : SamplingInterval) : 0 < i.oddCount ∧ i.oddCount < 2^128 := by
  obtain ⟨a, ha⟩ := i.low_even
  obtain ⟨b, hb⟩ := i.high_even
  have := i.low_lt_high
  have := i.high_lt
  unfold SamplingInterval.oddCount
  omega

/-- Each valid offset gives a large odd in the interval. -/
lemma candidate {i : SamplingInterval} {v : ℕ} (hv : v < i.oddCount) :
    2^64 < cand i v ∧ i.low ≤ cand i v ∧ cand i v < i.high ∧ Odd (cand i v) := by
  have := i.low_ge
  obtain ⟨a, ha⟩ := i.low_even
  unfold SamplingInterval.oddCount at hv
  unfold cand
  rw [Nat.odd_iff]
  omega

/-- The inequalities needed at each candidate count k and each remaining test count j. -/
structure Budget {p : Event} (m : Model p) (i : SamplingInterval) where
  search : ℕ → ℝ
  test : ℕ → ℕ → ℕ → ℝ
  search_nonneg : ∀ k, 0 ≤ search k
  test_nonneg : ∀ k n j, 0 ≤ test k n j
  exhausted : ∀ l, mark (p (.error .candidates)) ≤ search 0 * m.scale l
  accepted : ∀ k n l, mark (p (.ok n)) ≤ test k n 0 * m.scale l
  fallback : ∀ k n j, ¬n.Prime → search k ≤ test k n j
  next_test : ∀ k n j, m.floor ≤ testMean n (test k n j) (search k) ∧
    m.A * testMean n (test k n j) (search k) + retries p attemptCap ≤ test k n (j+1)
  next_candidate : ∀ k, ∃ x, m.floor ≤ x ∧
    mean i.oddCount (fun v => test k (cand i v) strongTestCount) ≤ x ∧
    m.A * x + retries p attemptCap ≤ search (k+1)

variable {i : SamplingInterval} {m : Model p}

/-- The search resumes with one fewer candidate on a sieve hit or a failed test. -/
private lemma search_bound (b : Budget m i) (work : SamplerWork)
    (K : ℕ → SamplerState → RawDraws → ℝ)
    (finish : ∀ k n, Bounded m (K n) (b.test k n 0)) (k : ℕ) :
    Bounded m (cost p (fun r => searchCandidates i work r k) K) (b.search k) := by
  induction k with
  | zero => exact fun w _ => avg_le fun _ => b.exhausted w.drawsUsed
  | succ k ih =>
    simp only [searchCandidates]
    rw [cost_bind]
    obtain ⟨x, hx, hm, hy⟩ := b.next_candidate k
    refine logical m work (offsets i).1 (offsets i).2 _ _ hx hm hy ?_
    intro v hv
    obtain ⟨hl, _, hu, ho⟩ := candidate hv
    let n := cand i v
    refine pay m _ _ _ (b.test_nonneg k n strongTestCount) ?_
    by_cases sieve : HasSmallPrimeFactor (i.low + 2*v + 1)
    · simp only [sieve, ite_true]
      exact ih.mono (b.fallback k n _ (fun hp => prime_unsieved hp hl sieve))
    simp only [sieve, ite_false]
    rw [cost_bind]
    exact tests m work hl (hu.trans i.high_lt) ho sieve
      (fun pass => cost p (fun r => if pass then pure n else searchCandidates i work r k) K)
      (b.test k n) (b.search k) (b.test_nonneg k n)
      (b.search_nonneg k) ih (finish k n) (b.fallback k n) (b.next_test k n) strongTestCount

/-- With an empty prefix the conditional mean equals the uniform probability. -/
lemma initial (d : RawDraws) (q : RawDraws → Prop) :
    avg d 0 (fun r => mark (q r)) = (Pr{let r ← $ᵗ RawDraws}[q r]).toReal := by
  rw [SampleableType.prEvent_uniformSample q, ENNReal.toReal_div, ENNReal.toReal_natCast,
    ENNReal.toReal_natCast, avg, Fintype.expect_eq_sum_div_card]
  simp only [Nat.not_lt_zero, ite_false, mark, sum_boole]

/-- The candidate search returns the sampled integer directly, so each successful path
contributes the indicator of its return value.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::bind_prime` -/
lemma Budget.bound (b : Budget m i) (work : SamplerWork) :
    (Pr{let r ← $ᵗ RawDraws}[p (drawPrime i work r)]).toReal ≤
      b.search candidateCap * m.scale 0 := by
  let K := fun (n : ℕ) (_ : SamplerState) (_ : RawDraws) => mark (p (.ok n))
  have hf (k n : ℕ) : Bounded m (K n) (b.test k n 0) :=
    fun w _ => avg_le fun _ => b.accepted k n w.drawsUsed
  let d : RawDraws := fun _ => 0
  rw [← initial d]
  refine le_trans (le_of_eq ?_) (search_bound b work K hf candidateCap ⟨0, work.allowance⟩ d)
  apply congrArg (avg d 0)
  funext r
  unfold drawPrime runSampler cost
  cases (searchCandidates i work r candidateCap).run.run ⟨0, work.allowance⟩ with
  | mk res w => cases res <;> rfl

end BinaryJoltQed.Piop.Integer.Sampling
