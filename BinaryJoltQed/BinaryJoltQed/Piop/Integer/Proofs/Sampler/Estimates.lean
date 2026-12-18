import BinaryJoltQed.Piop.Integer.Proofs.Sampler.Bounds

/-! # Sampler event estimates

Each budget specifies bounds for a search with k candidates and for a candidate
with j tests remaining. Prime hits use the true density, while exhaustion bounds
use the published lower bound.
-/

namespace BinaryJoltQed.Piop.Integer.Sampling

open Risk Finset OracleComp
open scoped Classical ENNReal

/-- Uniform sampling without an exponential weight. -/
private noncomputable def ordinary (p : Event) (hr : ¬p (.error .rawDraws))
    (hw : ¬p (.error .work)) : Model p where
  scale _ := 1
  A := 1
  floor := 0
  pos _ := one_pos
  nonneg := le_rfl
  amp := le_rfl
  certain _ := by norm_num
  half _ := by norm_num
  raw _ _ := by simp [mark, hr]
  range_scale _ _ := rfl
  work := hw

/-- Every interval prime has one odd offset. -/
private lemma offset (i : SamplingInterval) (q : AllowedPrime i) :
    (q.val - i.low)/2 < i.oddCount ∧ cand i ((q.val - i.low)/2) = q.val := by
  obtain ⟨hp, hl, hu⟩ := q.property
  have := i.low_ge
  obtain ⟨x, hx⟩ := hp.odd_of_ne_two (by omega)
  obtain ⟨y, hy⟩ := i.low_even
  obtain ⟨z, hz⟩ := i.high_even
  unfold SamplingInterval.oddCount cand
  omega

/-- The ideal denominator is the interval's actual prime count. -/
lemma allowed_card (i : SamplingInterval) :
    Fintype.card (AllowedPrime i) = ((Ico i.low i.high).filter Nat.Prime).card := by
  refine card_univ.symm.trans (card_bij (fun q _ => q.val) ?_ ?_ ?_)
  · exact fun q _ => mem_filter.mpr ⟨mem_Ico.mpr q.property.2, q.property.1⟩
  · exact fun _ _ _ _ => Subtype.ext
  · intro n hn
    obtain ⟨h, hp⟩ := mem_filter.mp hn
    exact ⟨⟨n, hp, mem_Ico.mp h⟩, mem_univ _, rfl⟩

/-- Count the offsets representing any specified set of primes. -/
private lemma count_offsets (i : SamplingInterval) (P : ℕ → Prop) [DecidablePred P] :
    ((range i.oddCount).filter fun v => (cand i v).Prime ∧ P (cand i v)).card =
      (univ.filter fun q : AllowedPrime i => P q.val).card := by
  symm
  refine card_bij (fun q _ => (q.val - i.low)/2) ?_ ?_ ?_
  · intro q hq
    exact mem_filter.mpr ⟨mem_range.mpr (offset i q).1, by
      rw [(offset i q).2]
      exact ⟨q.property.1, (mem_filter.mp hq).2⟩⟩
  · intro a _ b _ he
    exact Subtype.ext ((offset i a).2.symm.trans ((congrArg (cand i) he).trans (offset i b).2))
  · intro v hv
    obtain ⟨hr, hp, hP⟩ := mem_filter.mp hv
    obtain ⟨_, hl, hu, _⟩ := candidate (mem_range.mp hr)
    refine ⟨⟨cand i v, hp, hl, hu⟩, mem_filter.mpr ⟨mem_univ _, hP⟩, ?_⟩
    dsimp [cand]
    omega

/-- Prime density among odd candidates. -/
private noncomputable def density (i : SamplingInterval) : ℝ :=
  Fintype.card (AllowedPrime i) / (i.oddCount : ℝ)

/-- Count primes by their offsets. -/
private lemma prime_count (i : SamplingInterval) :
    ((range i.oddCount).filter fun v => (cand i v).Prime).card = Fintype.card (AllowedPrime i) := by
  simpa using count_offsets i (fun _ => True)

/-- Under the density condition a prime branch of cost a replaces a more expensive branch. -/
private lemma dense_mean {i : SamplingInterval} (hd : i.oddCount ≤ 45 * i.primeCountLower)
    {a b : ℝ} (hab : a ≤ b) :
    mean i.oddCount (fun v => if (cand i v).Prime then a else b) ≤ (a + 44*b)/45 := by
  have hcount := hd.trans (Nat.mul_le_mul_left 45 (i.prime_count_lower_le.trans_eq
    (allowed_card i).symm))
  have hden : 1/45 ≤ density i := by
    rw [density, div_le_div_iff₀ (by norm_num) (Nat.cast_pos.mpr (offsets i).1), one_mul, mul_comm]
    exact_mod_cast hcount
  rw [binary_mean (offsets i).1, prime_count]
  unfold density at hden
  linarith only [mul_le_mul_of_nonneg_right hden (sub_nonneg.mpr hab)]

/-- On primes use the indicator of the event, on composites restart at the ideal mass. -/
private lemma ideal_mean (i : SamplingInterval) (s : Set ℕ)
    (x : ℝ) (hx : x = (Pr{let q ← $ᵗ AllowedPrime i}[q.val ∈ s]).toReal) :
    mean i.oddCount (fun v => if (cand i v).Prime then mark (cand i v ∈ s) else x) = x := by
  have he (n : ℕ) : (if n.Prime then mark (n ∈ s) else x) =
      (if n.Prime ∧ n ∈ s then (1 : ℝ) else 0) + x - (if n.Prime then 1 else 0) * x := by
    by_cases hp : n.Prime <;> simp [hp, mark]
  rw [SampleableType.prEvent_uniformSample, ENNReal.toReal_div, ENNReal.toReal_natCast,
    ENNReal.toReal_natCast] at hx
  have hc := Fintype.card_pos (α := AllowedPrime i)
  have eq := (eq_div_iff (by positivity)).mp hx
  rw [mean, div_eq_iff (ne_of_gt (Nat.cast_pos.mpr (offsets i).1))]
  simp only [he, sum_sub_distrib, sum_add_distrib, ← sum_mul, sum_boole, sum_const,
    nsmul_eq_mul, card_range, prime_count, count_offsets i (· ∈ s)]
  linarith only [eq]

/-- Genuine-prime hits have at most the mass of a uniform interval prime. -/
lemma ideal_bound (i : SamplingInterval) (w : SamplerWork) (s : Set ℕ) :
    (Pr{let r ← $ᵗ RawDraws}[∃ q ∈ s, q.Prime ∧ drawPrime i w r = .ok q]).toReal ≤
      (Pr{let q ← $ᵗ AllowedPrime i}[q.val ∈ s]).toReal := by
  let p : Event := fun a => ∃ q ∈ s, q.Prime ∧ a = .ok q
  let m := ordinary p (by simp [p]) (by simp [p])
  let x := (Pr{let q ← $ᵗ AllowedPrime i}[q.val ∈ s]).toReal
  have hx : 0 ≤ x := ENNReal.toReal_nonneg
  let t := fun n : ℕ => if n.Prime then mark (n ∈ s) else x
  have ht (n : ℕ) : 0 ≤ t n := by unfold t mark; split_ifs <;> first | assumption | norm_num
  let b : Budget m i := {
    search := fun _ => x
    test := fun _ n _ => t n
    search_nonneg := fun _ => hx
    test_nonneg := fun _ n _ => ht n
    exhausted := by simp [p, m, ordinary, mark, hx]
    accepted := by
      intro k n l
      by_cases hp : n.Prime <;> simp [t, p, m, ordinary, mark, hp, hx]
    fallback := by intro k n j hp; simp [t, hp]
    next_test := by
      intro k n j
      have h : testMean n (t n) x = t n := by
        by_cases hp : n.Prime <;> simp [testMean, hp, t]; ring
      rw [h]
      simp [m, ordinary, retries, show mark (p (.error .rangeAttempts)) = 0 by simp [p, mark], ht]
    next_candidate := fun _ => ⟨x, hx, (ideal_mean i s x rfl).le, by simp [m, ordinary, retries, mark, p]⟩
  }
  exact (b.bound w).trans (by simp [b, m, ordinary, x])

/-- Each new candidate contributes at most one further all-pass composite probability. -/
lemma composite_bound (i : SamplingInterval) (w : SamplerWork) :
    (Pr{let r ← $ᵗ RawDraws}[∃ n, ¬n.Prime ∧ drawPrime i w r = .ok n]).toReal ≤
      4096 * (1/4 : ℝ)^70 := by
  let p : Event := fun a => ∃ n, ¬n.Prime ∧ a = .ok n
  let m := ordinary p (by simp [p]) (by simp [p])
  let h := fun k : ℕ => k * (1/4 : ℝ)^strongTestCount
  let t := fun (k n j : ℕ) => if n.Prime then h k else h k + (1/4 : ℝ)^j
  have hh (k) : 0 ≤ h k := by unfold h; positivity
  let b : Budget m i := {
    search := h
    test := t
    search_nonneg := hh
    test_nonneg := by intro k n j; unfold t h; split <;> positivity
    exhausted := by simp [p, m, ordinary, mark, h]
    accepted := by
      intro k n l
      by_cases hp : n.Prime <;> simp [t, p, m, ordinary, mark, hp, hh]
    fallback := by intro k n j hp; simp [t, hp]
    next_test := by
      intro k n j
      have := hh k
      have hz : retries p attemptCap = 0 := by simp [retries, mark, p]
      change 0 ≤ _ ∧ 1 * _ + retries p attemptCap ≤ _
      rw [hz, one_mul, add_zero]
      by_cases hp : n.Prime
      · simp [testMean, t, hp, this]
      · simp only [testMean, t, hp, ite_false, pow_succ]
        constructor
        · positivity
        · ring_nf; exact le_rfl
    next_candidate := by
      intro k
      refine ⟨h (k+1), hh _, ?_, by simp [m, ordinary, retries, mark, p]⟩
      refine le_trans ?_ (mean_constant (offsets i).1 (h (k+1))).le
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      apply sum_le_sum
      intro v _
      simp only [t, h, Nat.cast_add, Nat.cast_one, add_mul, one_mul]
      split
      · exact le_add_of_nonneg_right (by positivity)
      · exact le_rfl
  }
  exact (b.bound w).trans (by simp [b, m, ordinary, h, candidateCap, strongTestCount])

/-- Each candidate makes at most one candidate draw and seventy base draws. -/
lemma range_bound (i : SamplingInterval) (w : SamplerWork) :
    (Pr{let r ← $ᵗ RawDraws}[drawPrime i w r = .error .rangeAttempts]).toReal ≤
      4096 * 71 * (1/2 : ℝ)^256 := by
  let p : Event := fun a => a = .error .rangeAttempts
  let m := ordinary p (by simp [p]) (by simp [p])
  let δ := (1/2 : ℝ)^attemptCap
  let h := fun k : ℕ => k * 71 * δ
  have hd : 0 ≤ δ := by unfold δ; positivity
  have hh (k) : 0 ≤ h k := by unfold h; positivity
  let b : Budget m i := {
    search := h
    test := fun k _ j => h k + j * δ
    search_nonneg := hh
    test_nonneg := by intro k n j; have := hh k; positivity
    exhausted := by simp [p, m, ordinary, mark, h]
    accepted := by simp [p, m, ordinary, mark, hh]
    fallback := by intro k n j _; exact le_add_of_nonneg_right (by positivity)
    next_test := by
      intro k n j
      have := hh k
      have hpos := mul_nonneg (Nat.cast_nonneg (α := ℝ) j) hd
      change 0 ≤ _ ∧ 1 * _ + retries p attemptCap ≤ _
      rw [show retries p attemptCap = δ by simp [retries, mark, p, δ], Nat.cast_succ]
      unfold testMean
      split <;> constructor <;> linarith
    next_candidate := by
      intro k
      refine ⟨_, add_nonneg (hh k) (mul_nonneg (Nat.cast_nonneg _) hd),
        (mean_constant (offsets i).1 _).le, ?_⟩
      change 1 * _ + retries p attemptCap ≤ _
      rw [show retries p attemptCap = δ by simp [retries, mark, p, δ]]
      norm_num [h, strongTestCount]
      linarith
  }
  exact (b.bound w).trans (by simp [b, m, ordinary, h, candidateCap, δ, attemptCap])

/-- Candidate exhaustion requires every candidate to be composite. -/
lemma candidate_bound (i : SamplingInterval) (w : SamplerWork)
    (hd : i.oddCount ≤ 45 * i.primeCountLower) :
    (Pr{let r ← $ᵗ RawDraws}[drawPrime i w r = .error .candidates]).toReal ≤
      (44/45 : ℝ)^4096 := by
  let p : Event := fun a => a = .error .candidates
  let m := ordinary p (by simp [p]) (by simp [p])
  let h := fun k : ℕ => (44/45 : ℝ)^k
  have hh (k) : 0 ≤ h k := by unfold h; positivity
  let b : Budget m i := {
    search := h
    test := fun k n _ => if n.Prime then 0 else h k
    search_nonneg := hh
    test_nonneg := by intro k n j; split <;> simp [hh]
    exhausted := by simp [m, ordinary, p, mark, h]
    accepted := by intro k n l; split <;> simp [m, ordinary, p, mark, hh]
    fallback := by intro k n j hp; simp [hp]
    next_test := by
      intro k n j
      by_cases hp : n.Prime <;> simp [testMean, hp, m, ordinary, retries, mark, p]
      constructor <;> linarith [hh k]
    next_candidate := by
      intro k
      refine ⟨_, ?_, dense_mean hd (hh k), ?_⟩
      · change 0 ≤ _
        have := hh k
        positivity
      · simp [m, ordinary, retries, mark, p, h, pow_succ]
        linarith
  }
  exact (b.bound w).trans (by simp [b, m, ordinary, h, candidateCap])

/-- The exponential tilt and a rational upper bound on its geometric amplification. -/
private noncomputable def tilted : Model (fun a => a = .error .rawDraws) where
  scale j := (1.00476 : ℝ)^j / 1.00476^(rawDrawCap+1)
  A := 1.00956554
  floor := 1
  pos _ := by positivity
  nonneg := zero_le_one
  amp := by norm_num
  certain j := by
    rw [pow_succ, ← mul_div_assoc]
    exact div_le_div_of_nonneg_right (by rw [mul_comm]; gcongr; norm_num) (by positivity)
  half j := by
    rw [pow_succ, ← mul_div_assoc, ← mul_div_assoc]
    apply div_le_div_of_nonneg_right _ (by positivity)
    linarith only [show (0 : ℝ) ≤ 1.00476^j by positivity]
  raw j hj := by
    simp only [mark, ite_true, mul_one, ← mul_div_assoc]
    rw [one_le_div (by positivity), pow_succ, mul_comm]
    exact mul_le_mul (by norm_num) (pow_le_pow_right₀ (by norm_num) hj)
      (by positivity) (by positivity)
  range_scale h := by contradiction
  work := by simp

/-- Round the moment recurrence outwards at z = 1.00476, stopping at the first failed test. -/
private lemma raw_bound (i : SamplingInterval) (w : SamplerWork)
    (hd : i.oddCount ≤ 45 * i.primeCountLower) :
    (Pr{let r ← $ᵗ RawDraws}[drawPrime i w r = .error .rawDraws]).toReal ≤
      183 / (1.00476 : ℝ)^19789 := by
  -- For a composite, B = 185.34148 covers A (B + 3 · 183) / 4, including a restart.
  let t := fun (n j : ℕ) => if n.Prime then (1.00956554 : ℝ)^j else 185.34148
  have ht : (1.00956554 : ℝ)^strongTestCount ≤ 1.948 := by
    unfold strongTestCount
    norm_num
  let b : Budget tilted i := {
    search := fun _ => 183
    test := fun _ => t
    search_nonneg := by intros; norm_num
    test_nonneg := by intro k n j; unfold t; split <;> positivity
    exhausted := by
      intro l
      rw [mark, ite_eq_right (by simp)]
      simp only [tilted]
      positivity
    accepted := by
      intro k n l
      rw [mark, ite_eq_right (by simp)]
      simp only [tilted]
      unfold t
      split <;> positivity
    fallback := by intro k n j hp; norm_num [t, hp]
    next_test := by
      intro k n j
      by_cases hp : n.Prime
      · simp [testMean, t, hp, tilted, retries, mark]
        exact ⟨one_le_pow₀ (by norm_num), (pow_succ' _ _).symm.le⟩
      · norm_num [testMean, t, hp, tilted, retries, mark]
    next_candidate := by
      intro k
      refine ⟨(1.948 + 44 * 185.34148)/45, by norm_num [tilted], ?_, ?_⟩
      · exact (dense_mean hd (ht.trans (by norm_num : (1.948:ℝ) ≤ 185.34148))).trans
          (by linarith only [ht])
      · norm_num [tilted, retries, mark]
  }
  refine (b.bound w).trans ?_
  change 183 * ((1.00476 : ℝ)^0 / 1.00476^19789) ≤ _
  rw [pow_zero, ← mul_div_assoc, mul_one]

/-- Blocks of one hundred powers certify the raw denominator without expanding the full power. -/
private lemma raw_denominator : 190 * (2 : ℝ)^128 ≤ 1.00476^19789 := by
  have block : (1.607806 : ℝ) ≤ 1.00476^100 := by norm_num
  have tail : (1.52597 : ℝ) ≤ 1.00476^89 := by norm_num
  rw [show 19789 = 100*197+89 by decide, pow_add, pow_mul]
  exact le_trans (by norm_num : 190 * (2 : ℝ)^128 ≤ 1.607806^197 * 1.52597)
    (mul_le_mul (pow_le_pow_left₀ (by norm_num) block _) tail (by norm_num) (by positivity))

/-- A block of sixty-four rejections gives a short certificate for the candidate tail. -/
private lemma candidate_tail : (44/45 : ℝ)^4096 ≤ 0.036 / 2^128 := by
  have block : (44/45 : ℝ)^64 ≤ 0.23734 := by norm_num
  rw [show 4096 = 64*64 by decide, pow_mul]
  exact (pow_le_pow_left₀ (by norm_num) block 64).trans (by norm_num)

/-- Combine the three stopping events before rounding to the advertised budget. -/
lemma caps (i : SamplingInterval) (w : SamplerWork)
    (hd : i.oddCount ≤ 45 * i.primeCountLower) :
    capAbortProbability i w ≤ ((2 : ℝ≥0∞)^128)⁻¹ := by
  have raw := (raw_bound i w hd).trans
    (div_le_div_of_nonneg_left (by norm_num) (by positivity) raw_denominator)
  have cand := (candidate_bound i w hd).trans candidate_tail
  unfold capAbortProbability
  refine (prEvent_or_le _ _ _).trans ((add_le_add le_rfl (prEvent_or_le _ _ _)).trans ?_)
  apply (ENNReal.toReal_le_toReal (ENNReal.add_ne_top.mpr ⟨prEvent_ne_top _,
    ENNReal.add_ne_top.mpr ⟨prEvent_ne_top _, prEvent_ne_top _⟩⟩) (by simp)).mp
  rw [ENNReal.toReal_add (prEvent_ne_top _) (ENNReal.add_ne_top.mpr
      ⟨prEvent_ne_top _, prEvent_ne_top _⟩),
    ENNReal.toReal_add (prEvent_ne_top _) (prEvent_ne_top _)]
  simp only [ENNReal.toReal_inv, ENNReal.toReal_pow, ENNReal.toReal_ofNat]
  exact (add_le_add (range_bound i w) (add_le_add raw cand)).trans (by norm_num)

end BinaryJoltQed.Piop.Integer.Sampling
