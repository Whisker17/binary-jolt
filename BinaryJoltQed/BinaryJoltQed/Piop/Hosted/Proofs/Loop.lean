import BinaryJoltQed.Piop.Hosted.Proofs.Composition

/-!
# Sum-check with a degree schedule

The loop invariant describes the remaining polynomial after any prefix of challenges.
Its first variable has the degree of the current round. This lets us use the scheduled
codec for completeness and charge only the current degree for soundness.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped ENNReal NNReal
open CPoly Interactive Interaction OracleComp Sumcheck Verifier.Transcript
open Sumcheck.Impl.Representation (Message evaluate toMessage evaluate_eq)

attribute [local instance] fieldComparison lawfulFieldComparison

variable {O : OracleBundle} {rounds bound : ℕ}

/-- The symbolic summand records the challenges in draw order. -/
private abbrev recorded (O : OracleBundle) (bound : ℕ) :=
  (symbolicSummand O bound).recordChallenges

/-- The remaining polynomial respects the remaining schedule and agrees at every
completion of the recorded prefix with the original polynomial. -/
private def remaining (bound : ℕ) (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (k : ℕ)
    (x : (recorded O bound).Stmt k) (data : O.Data) : Prop :=
  (∀ j : Fin k, (x.1 data).val.degreeOf j ≤ degreeLeftOf schedule (k - 1 - j.val)) ∧
    ∀ tail : Fin k → F128, (x.1 data).val.eval tail =
      MvPolynomial.eval (pointOfChallenges rounds (x.2 ++ List.ofFn tail)) (P data)

/-- The empty prefix leaves the polynomial and schedule unchanged. -/
private theorem remaining_initial (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128)
    (hbound : ∀ j, schedule j ≤ bound) (hdeg : ∀ data j, (P data).degreeOf j ≤ schedule j)
    (data : O.Data) :
    remaining bound schedule P rounds ((fun o => boundedInput bound (P o)), []) data := by
  have hfits : ∀ j, (P data).degreeOf j ≤ bound := fun j => (hdeg data j).trans (hbound j)
  unfold remaining
  dsimp only
  rw [boundedInput, dite_eq_left hfits]
  constructor
  · intro j
    rw [degreeLeftOf, dite_eq_left (by omega)]
    have index : (⟨rounds - 1 - (rounds - 1 - j.val), by omega⟩ : Fin rounds) = j :=
      Fin.ext (by dsimp; omega)
    rw [index, congrFun (CPoly.degreeOf_equiv (S := F128)) j]
    simp only [inputOfBounded, ← CPoly.coe_polyRingEquiv, RingEquiv.apply_symm_apply]
    exact hdeg data j
  · intro tail
    have point : pointOfChallenges rounds (List.ofFn tail) = tail := by
      funext j
      simp [pointOfChallenges, List.getD, j.isLt]
    rw [List.nil_append, point]
    simp only [inputOfBounded, CPoly.eval_equiv, ← CPoly.coe_polyRingEquiv,
      RingEquiv.apply_symm_apply]

/-- Fixing a challenge drops the first coordinate of the schedule. -/
private theorem remaining_fix {schedule : Fin rounds → ℕ}
    {P : O.Data → MvPolynomial (Fin rounds) F128} {k : ℕ}
    {x : (recorded O bound).Stmt (k + 1)} {data : O.Data}
    (h : remaining bound schedule P (k + 1) x data) (r : F128) :
    remaining bound schedule P k ((recorded O bound).fixStmt r x) data := by
  constructor
  · intro j
    refine (CMvPolynomial.degreeOf_partialEvalFirst_le r j (x.1 data).val).trans ?_
    simpa only [Fin.val_succ, Nat.add_sub_cancel, Nat.sub_sub, Nat.add_comm] using h.1 j.succ
  · intro tail
    change (CMvPolynomial.partialEvalFirst r (x.1 data).val).eval tail =
      MvPolynomial.eval (pointOfChallenges rounds (x.2 ++ [r] ++ List.ofFn tail)) (P data)
    rw [CMvPolynomial.partialEvalFirst_eval, h.2, List.ofFn_succ]
    simp only [Fin.cons_zero, Fin.cons_succ, List.append_assoc, List.singleton_append]

/-- The first remaining variable bounds the honest message of this round. -/
private theorem honest_degree {schedule : Fin rounds → ℕ}
    {P : O.Data → MvPolynomial (Fin rounds) F128} {k : ℕ}
    {x : (recorded O bound).Stmt (k + 1)} {data : O.Data}
    (h : remaining bound schedule P (k + 1) x data) :
    (roundMessage bound ![0, 1] (x.1 data)).val.degree ≤
      (degreeLeftOf schedule k : WithBot ℕ) :=
  roundPolynomial_degree_le _ _ _ (by simpa using h.1 0)

/-- Evaluating the constant remaining polynomial gives the terminal claim. -/
private theorem remaining_final {schedule : Fin rounds → ℕ}
    {P : O.Data → MvPolynomial (Fin rounds) F128}
    {x : (recorded O bound).Stmt 0} {data : O.Data} {t : F128}
    (h : remaining bound schedule P 0 x data) :
    (t, x.1 data) ∈ sumcheckLang bound ![0, 1] 0 ↔
      t = MvPolynomial.eval (pointOfChallenges rounds x.2) (P data) := by
  rw [mem_sumcheckLang_zero]
  rw [h.2, List.ofFn_zero, List.append_nil, eq_comm]

/-- At the start, the symbolic target is precisely the sum over the Boolean cube. -/
private theorem initial_sum {schedule : Fin rounds → ℕ}
    {P : O.Data → MvPolynomial (Fin rounds) F128}
    {x : (recorded O bound).Stmt rounds} {data : O.Data} {t : F128}
    (h : remaining bound schedule P rounds x data) (hprefix : x.2 = []) :
    (t, x.1 data) ∈ sumcheckLang bound ![0, 1] rounds ↔ t = cubeSum (P data) := by
  change (∑ v : Fin rounds → Fin 2, (x.1 data).val.eval (![0, 1] ∘ v)) = t ↔ _
  have heval (tail : Fin rounds → F128) :
      (x.1 data).val.eval tail = MvPolynomial.eval tail (P data) := by
    have point : pointOfChallenges rounds (List.ofFn tail) = tail := by
      funext j
      simp [pointOfChallenges, List.getD, j.isLt]
    rw [h.2, hprefix, List.nil_append, point]
  simp only [heval, cubeSum, eq_comm]

/-- The honest prover maintains the remaining polynomial, the auxiliary predicate and the
sum claim. -/
private def roundRelation (bound : ℕ) (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (A : O.Data → Prop) (k : ℕ) :
    Set (((F128 × (recorded O bound).Stmt k) × O.Data) × Unit) :=
  {q | remaining bound schedule P k q.1.1.2 q.1.2 ∧ A q.1.2 ∧
    (q.1.1.1, q.1.1.2.1 q.1.2) ∈ sumcheckLang bound ![0, 1] k}

/-- A true claim recovers the honest polynomial of this round's degree. -/
private theorem scheduledRoundComplete (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (A : O.Data → Prop)
    (hpos : ∀ j, 1 ≤ schedule j) (hbound : ∀ j, schedule j ≤ bound)
    (hcodec : ScheduledCodecRecovers) (k : Fin rounds) :
    Choreo.PerfectlyComplete
      ((recorded O bound).roundWith ![0, 1] (scheduledCodec bound (degreeLeftOf schedule k)) k)
      (roundRelation bound schedule P A (k + 1)) (roundRelation bound schedule P A k) := by
  rintro ⟨⟨t, x⟩, data⟩ w ⟨hinv, hA, hsum⟩ obs hobs
  let D : Fin 2 → F128 := ![0, 1]
  let C := scheduledCodec bound (degreeLeftOf schedule k)
  let f := (recorded O bound).poly x data
  have htotal : ∑ i, evaluate F128 bound (roundMessage bound D f) (D i) = t :=
    (sum_evaluate_roundMessage bound D f).trans hsum
  have hdec : C.decode (Rule.grid D) t (C.encode (roundMessage bound D f)) =
      roundMessage bound D f := by
    have law := hcodec.1 bound (degreeLeftOf schedule k)
      (by rw [degreeLeftOf, dite_eq_left k.isLt]; apply hpos)
      (by rw [degreeLeftOf, dite_eq_left k.isLt]; apply hbound)
      (roundMessage bound D f) (honest_degree hinv)
    rw [Rule.apply_grid, htotal] at law
    exact law
  simp only [Choreo.jointRun, Summand.roundWith, Choreo.withInputOracles] at hobs
  rw [Choreo.jointRunAux_send, Choreo.liftUnif_pure, pure_bind] at hobs
  dsimp only at hobs
  rw [Choreo.jointRunAux_check, Choreo.jointRunAux_challenge] at hobs
  simp only [Choreo.jointRunAux_finish, simulateQ_bind, simulateQ_pure, support_bind,
    support_pure, Set.mem_iUnion, Set.mem_singleton_iff, exists_prop, exists_eq_left,
    Choreo.VerifierComp.eval_monadPure] at hobs
  obtain ⟨_, ⟨r, -, rfl⟩, rfl⟩ := hobs
  dsimp only [OracleMap.weaken, Choreo.PrefixOf.map, OracleMap.comp, OracleMap.id,
    Function.comp_apply]
  dsimp only [D, C, f] at hdec htotal
  simp only [hdec, htotal, decide_true, List.all_nil, Bool.and_true, ite_true]
  refine ⟨trivial, remaining_fix hinv r, hA, ?_⟩
  exact (evaluate_roundMessage_eq_sum_fixFirstVar bound D f r).symm

/-- Perfect completeness of the scheduled loop, carrying any predicate on the oracle data. -/
theorem scheduledPerfectlyComplete (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (A : O.Data → Prop)
    (hpos : ∀ j, 1 ≤ schedule j) (hbound : ∀ j, schedule j ≤ bound)
    (hdeg : ∀ data j, (P data).degreeOf j ≤ schedule j)
    (hcodec : ScheduledCodecRecovers) :
    Choreo.PerfectlyComplete
      (fun t : F128 => scheduledSumcheck (symbolicSummand O bound).recordChallenges
        (degreeLeftOf schedule) rounds Unit (t, (fun o => boundedInput bound (P o), [])))
      {q | A q.1.2 ∧ q.1.1 = cubeSum (P q.1.2)}
      {q | A q.1.2 ∧ q.1.1.1 = MvPolynomial.eval (pointOfChallenges rounds q.1.1.2.2)
        (P q.1.2)} := by
  have loop : Choreo.PerfectlyComplete
      (scheduledSumcheck (recorded O bound) (degreeLeftOf schedule) rounds)
      (roundRelation bound schedule P A rounds) (roundRelation bound schedule P A 0) :=
    Choreo.PerfectlyComplete.repeatDown (T := fun k => F128 × (recorded O bound).Stmt k)
      (B := fun _ => O) (W := fun _ => Unit)
      (p := fun k => (scheduledCodec bound (degreeLeftOf schedule k)).roundProtocolSpec)
      (body := fun k => (recorded O bound).roundWith ![0, 1]
        (scheduledCodec bound (degreeLeftOf schedule k)) k)
      (tail := (recorded O bound).sumcheckWith ![0, 1] (scheduledCodec bound 0) 0)
      rounds (roundRelation bound schedule P A)
      (scheduledRoundComplete schedule P A hpos hbound hcodec)
      ((recorded O bound).sumcheckWith_zero_perfectlyComplete ![0, 1] (scheduledCodec bound 0) _)
  rintro ⟨t, data⟩ w ⟨hA, hsum⟩ obs hobs
  have hi := remaining_initial schedule P hbound hdeg data
  obtain ⟨hacc, hfinal, hA', ht⟩ :=
    loop ((t, (fun o => boundedInput bound (P o), [])), data) w
      ⟨hi, hA, (initial_sum hi rfl).mpr hsum⟩ obs hobs
  exact ⟨hacc, hA', (remaining_final hfinal).mp ht⟩

/-- Outside the invariant, soundness need not constrain the sum claim. Inside it, the
auxiliary predicate and the sum claim must both hold. -/
private def roundLanguage (bound : ℕ) (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (A : O.Data → Prop) (k : ℕ) :
    Set ((F128 × (recorded O bound).Stmt k) × O.Data) :=
  {q | remaining bound schedule P k q.1.2 q.2 → A q.2 ∧
    (q.1.1, q.1.2.1 q.2) ∈ sumcheckLang bound ![0, 1] k}

/-- Two polynomials that disagree somewhere agree at a uniform challenge with probability
at most their shared degree bound divided by the field size. -/
private theorem agreement_le {d : ℕ} (f g : Message F128 bound)
    (hf : f.val.degree ≤ (d : WithBot ℕ)) (hg : g.val.degree ≤ (d : WithBot ℕ))
    (a : F128) (ha : evaluate F128 bound f a ≠ evaluate F128 bound g a) :
    Pr{let r ← $ᵗ F128}[evaluate F128 bound f r = evaluate F128 bound g r] ≤
      (((d : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  let u : Message F128 d := ⟨f.val, hf⟩
  let v : Message F128 d := ⟨g.val, hg⟩
  change evaluate F128 d u a ≠ evaluate F128 d v a at ha
  change Pr{let r ← $ᵗ F128}[evaluate F128 d u r = evaluate F128 d v r] ≤ _
  simpa only [← evaluate_eq] using Probability.prob_agreement_of_sum_ne {a}
    (toMessage F128 d u) (toMessage F128 d v) (by simpa only [Finset.sum_singleton,
      ← evaluate_eq] using ha)

/-- A failed sum check cannot produce a valid output. Otherwise a false input needs the
decoded and honest polynomials to agree at the challenge. -/
private theorem scheduledRoundSound (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (A : O.Data → Prop)
    (hpos : ∀ j, 1 ≤ schedule j) (hbound : ∀ j, schedule j ≤ bound)
    (hDecode : ∀ (b d : ℕ), 1 ≤ d → d ≤ b → ∀ (t : F128) (msg : Fin d → F128),
      ((scheduledCodec b d).decode (Rule.grid (![0, 1] : Fin 2 → F128)) t msg).val.degree ≤
        (d : WithBot ℕ))
    (k : Fin rounds) :
    (Choreo.oracleVerifier
      ((recorded O bound).roundWith ![0, 1] (scheduledCodec bound (degreeLeftOf schedule k)) k)
      ).rbrSoundnessUsing (roundLanguage bound schedule P A (k + 1))
        (roundLanguage bound schedule P A k)
        ⟨Choreo.uniformDraw (scheduledCodec bound (degreeLeftOf schedule k)).roundProtocolSpec⟩
        (fun _ => (((degreeLeftOf schedule k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨t, x⟩, data⟩ hfalse => ?_
  have hinv : remaining bound schedule P (k + 1) x data := by
    by_contra h
    exact hfalse fun h' => False.elim (h h')
  refine .messageKeep fun msg => ?_
  let D : Fin 2 → F128 := ![0, 1]
  let d := degreeLeftOf schedule k
  let g := (scheduledCodec bound d).decode (Rule.grid D) t msg
  let f := x.1 data
  let good (r : F128) : Prop :=
    (∑ i, evaluate F128 bound g (D i) = t) ∧ A data ∧
      (evaluate F128 bound g r, (fixFirstVar r).f f) ∈ sumcheckLang bound D k
  refine .oracleChallenge good (fun _ => ?_) fun r => .done fun hbad hacc => hbad ?_
  · change Pr{let r ← $ᵗ F128}[good r] ≤ (((d : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)
    by_cases hsum : (∑ i, evaluate F128 bound g (D i) = t) ∧ A data
    · obtain ⟨a, ha⟩ : ∃ a, evaluate F128 bound (roundMessage bound D f) (D a) ≠
          evaluate F128 bound g (D a) := by
        by_contra! h
        exact hfalse fun _ => ⟨hsum.2, (sum_evaluate_roundMessage bound D f).symm.trans
          ((Finset.sum_congr rfl fun a _ => h a).trans hsum.1)⟩
      have hg : g.val.degree ≤ (d : WithBot ℕ) :=
        hDecode bound d (by unfold d; rw [degreeLeftOf, dite_eq_left k.isLt]; apply hpos)
          (by unfold d; rw [degreeLeftOf, dite_eq_left k.isLt]; apply hbound) t msg
      refine (prEvent_mono _ _ _ fun r hr => ?_).trans
        (agreement_le _ g (honest_degree hinv) hg (D a) ha)
      rw [evaluate_roundMessage_eq_sum_fixFirstVar]
      exact hr.2.2
    · exact (prEvent_eq_zero_of_forall_not _ _ fun _ hr => hsum ⟨hr.1, hr.2.1⟩).trans_le bot_le
  · erw [Choreo.oracleVerifier_validAcceptance_iff, Summand.eval_roundWith, Summand.eval_round]
      at hacc
    simp only [List.mem_singleton, forall_eq] at hacc
    exact ⟨of_decide_eq_true hacc.1, hacc.2 (remaining_fix hinv r)⟩

/-- Round-by-round soundness with the cost of the current degree at each challenge. -/
theorem scheduledSound (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (A : O.Data → Prop)
    (hpos : ∀ j, 1 ≤ schedule j) (hbound : ∀ j, schedule j ≤ bound)
    (hdeg : ∀ data j, (P data).degreeOf j ≤ schedule j)
    (hDecode : ∀ (b d : ℕ), 1 ≤ d → d ≤ b → ∀ (t : F128) (msg : Fin d → F128),
      ((scheduledCodec b d).decode (Rule.grid (![0, 1] : Fin 2 → F128)) t msg).val.degree ≤
        (d : WithBot ℕ)) :
    (Choreo.oracleVerifier
      (fun t : F128 => scheduledSumcheck (symbolicSummand O bound).recordChallenges
        (degreeLeftOf schedule) rounds Unit (t, (fun o => boundedInput bound (P o), [])))
      ).rbrSoundnessUsing
      {q | A q.2 ∧ q.1 = cubeSum (P q.2)}
      {q | A q.2 ∧ q.1.1 = MvPolynomial.eval (pointOfChallenges rounds q.1.2.2) (P q.2)}
      ⟨Choreo.uniformDraw (scheduledSumcheckProtocolSpec bound (degreeLeftOf schedule) rounds)⟩
      (scheduledRbrError bound (degreeLeftOf schedule) rounds) := by
  refine specializeSound
    (s := fun _ : F128 => scheduledSumcheck (recorded O bound) (degreeLeftOf schedule) rounds)
    (mid := fun _ => roundLanguage bound schedule P A rounds)
    (fun t => (t, (fun o => boundedInput bound (P o), []))) ?_ (fun _ => ?_)
  · intro t data h
    have hi := remaining_initial schedule P hbound hdeg data
    exact ⟨(h hi).1, (initial_sum hi rfl).mp (h hi).2⟩
  · refine Choreo.rbrSoundness_repeatDown
      (T := fun k => F128 × (recorded O bound).Stmt k) (B := fun _ => O)
      (W := fun _ => Unit)
      (p := fun k => (scheduledCodec bound (degreeLeftOf schedule k)).roundProtocolSpec)
      rounds
      (fun k => (recorded O bound).roundWith ![0, 1]
        (scheduledCodec bound (degreeLeftOf schedule k)) k)
      ((recorded O bound).sumcheckWith ![0, 1] (scheduledCodec bound 0) 0)
      (roundLanguage bound schedule P A) _
      (scheduledRoundSound schedule P A hpos hbound hDecode) ?_
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨t, x⟩, data⟩ hx => ?_
    refine .done fun _ hacc => hx fun hinv => ?_
    have ht := ((Choreo.oracleVerifier_validAcceptance_iff _ (t, x) data _ _).mp hacc).2
    exact ⟨ht.1, (remaining_final hinv).mpr ht.2⟩

end BinaryJoltQed.Piop.Hosted
