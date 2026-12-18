import BinaryJoltQed.Piop.Integer.Proofs.Front.Complete

/-! # Round-by-round soundness of the modular front

ArkLib composes the two loops at a fixed prime. Pulling back the state functions along
the sampled modulus lets the same proof handle every prime above the stated lower bound.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Front

open Interactive Interaction OracleComp PFunctor FreeM
open scoped ENNReal Interactive.Choreo.ProtocolNotation

set_option exponentiation.threshold 320

variable {s : IntegerSystem} {q low : ℕ}

/-- A pair of words can repair a false record claim only at a cofactor collision. -/
private theorem record_sound [Fact q.Prime] (lo : low ≤ q) (i : Fin s.logRecords) :
    (Choreo.oracleVerifier (recordRound s q i)).rbrSoundnessUsing
      (recordLang s q i) (recordLang s q (i.val + 1))
      ⟨Choreo.uniformDraw outerRoundProtocolSpec⟩ (fun _ => 2 * wideDrawAtom low) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, b⟩ wrong =>
    .messageKeep fun l => .messageKeep fun h =>
    .oracleChallenge (fun d => (nextRecordState s i x l h d).claim =
      recordSum b (nextRecordState s i x l h d)) (fun _ => record_loss lo b i x wrong l h)
      fun d => .done fun stillWrong accepted => stillWrong ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
  exact accepted.2

/-- A pair of words can repair a false bit claim only at a product-sum collision. -/
private theorem bit_sound [Fact q.Prime] (lo : low ≤ q) (i : Fin s.logBits) :
    (Choreo.oracleVerifier (bitRound s q i)).rbrSoundnessUsing
      (bitLang s q i) (bitLang s q (i.val + 1))
      ⟨Choreo.uniformDraw innerRoundProtocolSpec⟩ (fun _ => 2 * wideDrawAtom low) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, b⟩ wrong =>
    .messageKeep fun l => .messageKeep fun h =>
    .oracleChallenge (fun d => (nextBitState s i x l h d).claim =
      bitSum b (nextBitState s i x l h d)) (fun _ => bit_loss lo b i x wrong l h)
      fun d => .done fun stillWrong accepted => stillWrong ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
  exact accepted.2

/-- A valid bit opening and the inner check imply the terminal product claim. -/
private theorem report_sound (s : IntegerSystem) (q : ℕ) :
    (Choreo.oracleVerifier (report s q)).rbrSoundnessUsing
      (bitLang s q s.logBits) (bitQueryLanguage s)
      ⟨Choreo.uniformDraw bitValueProtocolSpec⟩ (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, b⟩ wrong =>
    .messageKeep fun v => .done fun _ accepted => wrong ?_
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
  have check : x.claim = queryWeightAt s x x.challenges * decodeWordOrZero q v :=
    of_decide_eq_true (accepted.1 _ (List.mem_cons_of_mem _ (List.mem_singleton_self _)))
  have value : decodeWordOrZero q v = multilinearAt x.challenges (s.bitTable q b) := accepted.2
  change x.claim = bitSum b x
  rw [bit_finish, check, value]

/-- The ledger after the claim weights, including the zero-cost value message. -/
def bitError (s : IntegerSystem) (low : ℕ) :=
  Choreo.repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles)
    (p := fun _ => innerRoundProtocolSpec) s.logBits bitValueProtocolSpec
    (fun _ _ => 2 * wideDrawAtom low) fun _ => 0

/-- Iterating the inner invariant charges exactly two atoms at each bit round. -/
private theorem bits_sound [Fact q.Prime] (lo : low ≤ q) (s : IntegerSystem) :
    (Choreo.oracleVerifier (bits s q)).rbrSoundnessUsing (bitLang s q 0) (bitQueryLanguage s)
      ⟨Choreo.uniformDraw _⟩ (bitError s low) :=
  Choreo.rbrSoundness_repeatUp (T := BitRoundState s q) (B := fun _ => integerBitsOracle s)
    (W := fun _ => Unit) (p := fun _ => innerRoundProtocolSpec) s.logBits
    (bitRound s q) (report s q) (bitLang s q) _ (bit_sound lo) (report_sound s q)

/-- Expose the intermediate statement after the claim weights for composition.
Only the outer check is needed for soundness. -/
private def batch (s : IntegerSystem) (q : ℕ) :
    Choreo.OracleScript (RecordRoundState s q s.logRecords) (integerBitsOracle s)
      (BitRoundState s q 0) (integerBitsOracle s)
      (OracleProtocolSpec.message (Fin s.equationCount → FormSide → Word) fun _ =>
        claimWeightsProtocolSpec s) :=
  protocol
    input x, oracles tables
    prover sends claims : Fin s.equationCount → FormSide → Word :=
      fun e l => encodeResidue q (s.formAt q tables e l x.challenges)
    verifier checks "canonical claim words" :
      ∀ e l, (decodeWord q (claims e l)).isSome
    verifier checks "outer check" :
      x.claim = ∑ e, x.equationWeight e *
        (decodeWordOrZero q (claims e .left) * decodeWordOrZero q (claims e .right) -
          decodeWordOrZero q (claims e .output))
    verifier sends challenge weights : Fin (3 * s.equationCount) → WideDraw
    output initialBitState s x.challenges (fun e l => decodeWordOrZero q (claims e l)) weights,
      oracles tables

/-- If the outer check passes on a false claim, some reported value must be wrong. -/
private theorem batch_sound [Fact q.Prime] (lo : low ≤ q) (s : IntegerSystem) :
    (Choreo.oracleVerifier (batch s q)).rbrSoundnessUsing (recordLang s q s.logRecords)
      (bitLang s q 0) ⟨Choreo.uniformDraw _⟩ (fun _ => wideDrawAtom low) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨x, b⟩ wrong =>
    .messageKeep fun claims => ?_
  let v := fun e l => decodeWordOrZero q (claims e l)
  let check := x.claim = ∑ e, x.equationWeight e * (v e .left * v e .right - v e .output)
  let y := initialBitState s x.challenges v
  refine .oracleChallenge (fun g => check ∧ (y g).claim = bitSum b (y g)) (fun _ => ?_)
    fun g => .done fun bad accepted => bad ?_
  · by_cases ok : check
    · have ne : ¬ ∀ e l, v e l = s.formAt q b e l x.challenges := by
        intro equal
        apply wrong
        change x.claim = recordSum b x
        rw [record_finish, IntegerSystem.constraintAt]
        unfold check at ok
        simpa only [equal] using ok
      exact (prEvent_mono _ _ _ fun _ h => h.2).trans (batch_loss lo b x.challenges v ne)
    exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => ok h.1).trans_le zero_le
  · rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    exact ⟨of_decide_eq_true (accepted.1 _ (List.mem_cons_of_mem _ (List.mem_singleton_self _))),
      accepted.2⟩

/-- The ledger from the claim words to the final value word. -/
def queryError (s : IntegerSystem) (low : ℕ) : ChallengeNode oracleRoles (queryProtocolSpec s) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (claimValuesProtocolSpec s)
    (fun _ => FreeM.append (claimWeightsProtocolSpec s) fun _ =>
      Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) s.logBits bitValueProtocolSpec)
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (claimWeightsProtocolSpec s)
    (fun _ => Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) s.logBits
      bitValueProtocolSpec)
    (fun _ => wideDrawAtom low) fun _ => bitError s low

/-- Splitting the script after the weights changes neither checks nor output. -/
private theorem query_agrees (x : RecordRoundState s q s.logRecords) (b : s.Bits)
    (tr : OracleTranscript (queryProtocolSpec s)) :
    (query s q x).eval b tr = ((batch s q x).bind (bits s q)).eval b tr := by
  obtain ⟨v, g, rest⟩ := tr
  exact (Choreo.eval_bind (batch s q x) (bits s q) b ⟨v, g, ⟨⟩⟩ rest).symm

/-- Compose the one-atom batching step with the inner proof. -/
private theorem query_sound [Fact q.Prime] (lo : low ≤ q) (s : IntegerSystem) :
    (Choreo.oracleVerifier (query s q)).rbrSoundnessUsing (recordLang s q s.logRecords)
      (bitQueryLanguage s) ⟨Choreo.uniformDraw _⟩ (queryError s low) := by
  have h := Choreo.rbrSoundnessUsing_bind (batch s q) (bits s q) (batch_sound lo s) (bits_sound lo s)
  rw [OracleVerifier.rbrSoundnessUsing_iff] at h ⊢
  have accept : (fun x tr => (Choreo.oracleVerifier (query s q)).validAcceptance
      x tr (bitQueryLanguage s)) = (fun x tr => (Choreo.oracleVerifier
        (fun y => (batch s q y).bind (bits s q))).validAcceptance x tr (bitQueryLanguage s)) := by
    funext ⟨x, b⟩ tr
    rw [Choreo.oracleVerifier_validAcceptance_iff, Choreo.oracleVerifier_validAcceptance_iff,
      query_agrees]
  rw [accept]
  refine (congrArg₂ (rbrSoundnessUsing oracleRoles (queryProtocolSpec s)
    (recordLang s q s.logRecords) _) ?_ ?_).mp h
  · congr 1
    funext c
    rcases c with ⟨_ | ⟨v, _ | ⟨⟨⟩, c⟩⟩, hc⟩
    · contradiction
    · rfl
    · rfl
  · funext c
    rcases c with ⟨_ | ⟨v, _ | ⟨⟨⟩, c⟩⟩, hc⟩
    · contradiction
    · rfl
    · rfl

/-- The ledger for both loops after the joint draw. -/
def recordsError (s : IntegerSystem) (low : ℕ) :=
  Choreo.repeatNodes (M := fun _ => ℝ≥0∞) (roles := oracleRoles)
    (p := fun _ => outerRoundProtocolSpec) s.logRecords (queryProtocolSpec s)
    (fun _ _ => 2 * wideDrawAtom low) (queryError s low)

/-- Record rounds charge two atoms each and end at the unweighted outer check. -/
private theorem records_sound [Fact q.Prime] (lo : low ≤ q) (s : IntegerSystem) :
    (Choreo.oracleVerifier (records s q)).rbrSoundnessUsing (recordLang s q 0)
      (bitQueryLanguage s) ⟨Choreo.uniformDraw _⟩ (recordsError s low) :=
  Choreo.rbrSoundness_repeatUp (T := RecordRoundState s q)
    (B := fun _ => integerBitsOracle s) (W := fun _ => Unit) (p := fun _ => outerRoundProtocolSpec)
    s.logRecords (recordRound s q) (query s q) (recordLang s q) _ (record_sound lo) (query_sound lo s)

/-- Pull back state functions along an input-dependent choice of statement type and verifier.
Only inputs outside the new language need a sound instance. -/
private theorem sound_param {p : OracleProtocolSpec} {X I : Type} (Y : I → Type)
    (lang : Set X) (accept : X → OracleTranscript p → Prop)
    (inner : ∀ i, Set (Y i)) (leaf : ∀ i, Y i → OracleTranscript p → Prop)
    (draw : QueryImpl (challengeSpec oracleRoles p) ProbComp)
    (err : ChallengeNode oracleRoles p → ℝ≥0∞)
    (param : X → I) (project : (x : X) → Y (param x))
    (outside : ∀ x ∉ lang, project x ∉ inner (param x))
    (agrees : ∀ x tr, accept x tr → leaf (param x) (project x) tr)
    (sound : ∀ x ∉ lang, rbrSoundnessUsing oracleRoles p (inner (param x)) (leaf (param x)) draw err) :
    rbrSoundnessUsing oracleRoles p lang accept draw err := by
  classical
  choose state bound using sound
  refine ⟨{
    toFun := fun path hist x => ∀ h : x ∉ lang, (state x h).toFun path hist (project x)
    emptyTranscript := ?_
    proverMove := ?_
    fullTranscript := ?_ }, ?_⟩
  · intro x h
    by_contra bad
    exact outside x bad ((state x bad).emptyTranscript _ (h bad))
  · intro a next path hist x sender before msg after
    apply before
    intro bad
    by_contra h
    exact (state x bad).proverMove path hist _ sender h msg (after bad)
  · intro path hist x before accepted
    apply before
    intro bad
    by_contra h
    exact (state x bad).fullTranscript path hist _ h (agrees x _ accepted)
  · intro x bad a next path receiver hist
    exact (prEvent_mono _ _ _ fun _ h => ⟨fun hb => h.1 (fun _ => hb), h.2 bad⟩).trans
      (bound x bad _ (outside x bad) a next path receiver hist)

/-- The joint draw has either no move or one uniform vector challenge. -/
private theorem draw_sound (s : IntegerSystem) (n : ℕ) (lang : Set (ℕ × s.Bits))
    (post : ℕ → s.Bits → (Fin n → WideDraw) → Prop) (err : ℝ≥0∞)
    (empty : n = 0 → ∀ q b, (q, b) ∉ lang → ∀ g, ¬post q b g)
    (loss : ∀ q b, (q, b) ∉ lang → Pr{let g ← $ᵗ (Fin n → WideDraw)}[post q b g] ≤ err) :
    (Choreo.oracleVerifier (drawJointOn (integerBitsOracle s) n)).rbrSoundnessUsing
      lang {x | post x.1.1 x.2 x.1.2} ⟨Choreo.uniformDraw _⟩ (fun _ => err) := by
  cases n with
  | zero =>
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨q, b⟩ wrong =>
      .done fun _ accepted => empty rfl q b wrong Fin.elim0 ?_
    erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    exact accepted.2
  | succ n =>
    refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨q, b⟩ wrong =>
      .oracleChallenge (post q b) (fun _ => loss q b wrong) fun g => .done fun bad accepted => bad ?_
    erw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    exact accepted.2

/-- Outside the prime range the obligation is vacuous, just as at the modular input. -/
def jointLang (s : IntegerSystem) (low : ℕ) :
    Set ((ℕ × (Fin s.jointDrawCount → WideDraw)) × s.Bits) :=
  {x | ¬ (x.1.1.Prime ∧ low ≤ x.1.1) ∨ 0 = recordSum x.2 (initialRecordState s x.1.1 x.1.2)}

/-- A false modular system starts a true record sum only within the joint loss. -/
private theorem joint_sound (s : IntegerSystem) (low : ℕ) :
    (Choreo.oracleVerifier (drawJointOn (integerBitsOracle s) s.jointDrawCount)).rbrSoundnessUsing
      (soundModularLanguage s low) (jointLang s low) ⟨Choreo.uniformDraw _⟩
      (fun _ => ((s.logRecords + if 1 < s.equationCount then 1 else 0 : ℕ) : ℝ≥0∞) *
        wideDrawAtom low) := by
  refine draw_sound s _ _ (fun p b g =>
    ¬ (p.Prime ∧ low ≤ p) ∨ 0 = recordSum b (initialRecordState s p g)) _ ?_ ?_
  · rintro empty p b wrong g (invalid | eq)
    · exact wrong (.inl invalid)
    exact wrong (.inr (no_joint b empty g eq))
  · intro p b wrong
    have good : p.Prime ∧ low ≤ p := Classical.byContradiction fun h => wrong (.inl h)
    have : Fact p.Prime := ⟨good.1⟩
    exact (prEvent_mono _ _ _ fun _ h => h.resolve_left (fun hn => hn good)).trans
      (joint_loss good.2 b fun h => wrong (.inr h))

/-- Read the modulus from the statement before invoking the loop proof. -/
private theorem after_sound (s : IntegerSystem) (low : ℕ) :
    (Choreo.oracleVerifier (afterJoint s)).rbrSoundnessUsing (jointLang s low) (bitQueryLanguage s)
      ⟨Choreo.uniformDraw _⟩ (recordsError s low) := by
  rw [OracleVerifier.rbrSoundnessUsing_iff]
  refine sound_param (fun p => RecordRoundState s p 0 × s.Bits) _ _
    (fun p => recordLang s p 0)
    (fun p x tr => (Choreo.oracleVerifier (records s p)).validAcceptance x tr (bitQueryLanguage s))
    _ _ (fun x => x.1.1) (fun x => (initialRecordState s x.1.1 x.1.2, x.2))
    (fun _ wrong valid => wrong (.inr valid)) ?_ ?_
  · rintro ⟨⟨p, g⟩, b⟩ tr accepted
    rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted ⊢
    exact accepted
  · rintro ⟨⟨p, g⟩, b⟩ wrong
    have good : p.Prime ∧ low ≤ p := Classical.byContradiction fun h => wrong (.inl h)
    have : Fact p.Prime := ⟨good.1⟩
    exact (OracleVerifier.rbrSoundnessUsing_iff ..).mp (records_sound good.2 s)

/-- The joint node and both loops have precisely the modular ledger. -/
theorem modular_sound (s : IntegerSystem) (low : ℕ) :
    (Choreo.oracleVerifier (modularFront s)).rbrSoundnessUsing
      (soundModularLanguage s low) (bitQueryLanguage s)
      ⟨Choreo.uniformDraw (modularFrontProtocolSpec s)⟩ (modularFrontRoundError s low) := by
  have sound := Choreo.rbrSoundnessUsing_bind _ _ (joint_sound s low) (after_sound s low)
  unfold modularFrontProtocolSpec
  rw [Choreo.uniformDraw_append]
  exact sound

end BinaryJoltQed.Piop.Integer.Front
