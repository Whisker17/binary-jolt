import BinaryJoltQed.Piop.Integer.Proofs.Security

/-!
# Proofs of the stage composition statements of the integer front

The two fronts preserve the earlier stage claims and inherit the security bounds of the
standalone fronts in `Proofs/Security.lean`. The auxiliary send preserves these claims for
every table and sends the computed table on the honest run.

## Main statements

* `frontContext_bitzFront_preserves`: `FrontContextBitzFrontPreserves`.
* `frontContext_idealBitzFront_preserves`: `FrontContextIdealBitzFrontPreserves`.
* `frontContext_bitzFront_complete`: `FrontContextBitzFrontComplete`.
* `frontContext_bitzFront_round_by_round_sound`: `FrontContextBitzFrontRoundByRoundSound`.
* `frontContext_bitzFront_knowledge_sound`: `FrontContextBitzFrontKnowledgeSound`.
* `frontContext_idealBitzFront_perfectly_complete`: `FrontContextIdealBitzFrontPerfectlyComplete`.
* `frontContext_idealBitzFront_round_by_round_sound`: `FrontContextIdealBitzFrontRoundByRoundSound`.
* `frontContext_idealBitzFront_knowledge_sound`: `FrontContextIdealBitzFrontKnowledgeSound`.
* `auxiliarySend_preserves`: `AuxiliarySendPreserves`.
* `auxiliarySend_perfectly_complete`: `AuxiliarySendPerfectlyComplete`.
* `auxiliarySend_round_by_round_sound`: `AuxiliarySendRoundByRoundSound`.
* `auxiliarySend_knowledge_sound`: `AuxiliarySendKnowledgeSound`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Interaction.TwoParty.Lens
open scoped ENNReal

/-! ### Changing the input oracles

The configured bundle need only project to the bits as a function on data. It need not
supply an oracle map. Compare the two scripts at fixed data, keeping every transcript
for soundness and the whole joint computation for the sampler's completeness error. -/

/-- A script with no private state that returns the same bundle type. -/
private abbrev Block (B : OracleBundle) (T : Type) (p : OracleProtocolSpec) :=
  Choreo .oracle (.base B) B Unit Unit T p

/-- Both scripts return their input data and agree on checks, statements and honest play. -/
private structure SameRun {A B : OracleBundle} {T : Type} {p : OracleProtocolSpec}
    (a : A.Data) (b : B.Data) (s : Block A T p) (t : Block B T p) : Prop where
  eval : ∀ tr : OracleTranscript p,
    s.eval a tr = ((t.eval b tr).1, (t.eval b tr).2.1, a) ∧ (t.eval b tr).2.2 = b
  run : ∀ ok, s.jointRunAux () a ok =
    (fun o => ⟨o.1, ((o.2.1.1.1, a), ()), o.2.2.map fun r => (r.1, a)⟩) <$>
      t.jointRunAux () b ok

namespace SameRun

variable {A B : OracleBundle} {a : A.Data} {b : B.Data} {T X : Type} {p : OracleProtocolSpec}

/-- At a leaf the two decisions have the same checks and output statement. -/
private theorem finish {f : OracleMap A A} {g : OracleMap B B}
    {u : Choreo.VerifierComp (.base A) T} {v : Choreo.VerifierComp (.base B) T}
    (leftData : f.f a = a) (rightData : g.f b = b)
    (decisions : Choreo.VerifierComp.eval (c := .base A) a u =
      Choreo.VerifierComp.eval (c := .base B) b v) :
    SameRun a b (.finish f u) (.finish g v) where
  eval tr := by simp only [Choreo.eval, decisions, leftData, rightData, and_self]
  run ok := by
    simp only [Choreo.jointRunAux_finish, LawfulApplicative.map_pure, decisions, leftData, rightData]
    split <;> rfl

/-- A verifier step updates the running verdict identically in both scripts. -/
private theorem verifier {u : Choreo.VerifierComp (.base A) X} {v : Choreo.VerifierComp (.base B) X}
    {s : X → Block A T p} {t : X → Block B T p}
    (decisions : Choreo.VerifierComp.eval (c := .base A) a u =
      Choreo.VerifierComp.eval (c := .base B) b v)
    (next : ∀ x, SameRun a b (s x) (t x)) :
    SameRun a b (.verifierRun u s) (.verifierRun v t) where
  eval tr := by
    have tail := (next (Choreo.VerifierComp.eval (c := .base B) b v).2).eval tr
    simp only [Choreo.eval, decisions, tail.1, tail.2, and_self]
  run ok := by
    rw [Choreo.jointRunAux_verifierRun, Choreo.jointRunAux_verifierRun, decisions]
    exact (next _).run _

/-- A public message agrees on honest data, with matching continuations for every message. -/
private theorem send {q : X → OracleProtocolSpec}
    {u : Unit → A.Data → ProbComp ((_ : X) × Unit)}
    {v : Unit → B.Data → ProbComp ((_ : X) × Unit)}
    {s : (x : X) → Block A T (q x)} {t : (x : X) → Block B T (q x)}
    (messages : u () a = v () b) (next : ∀ x, SameRun a b (s x) (t x)) :
    SameRun a b (.send X u s) (.send X v t) where
  eval := by rintro ⟨x, tr⟩; exact (next x).eval tr
  run ok := by
    simp only [Choreo.jointRunAux_send, messages, _root_.map_bind]
    refine bind_congr fun ⟨x, ()⟩ => ?_
    simp only [(next x).run, simulateQ_map, bind_map_left, LawfulApplicative.map_pure]

/-- Matching every challenge branch preserves the common challenge computation. -/
private theorem challenge {s : X → Block A T p} {t : X → Block B T p}
    (next : ∀ x, SameRun a b (s x) (t x)) :
    SameRun a b (.challenge X s) (.challenge X t) where
  eval := by rintro ⟨x, tr⟩; exact (next x).eval tr
  run ok := by
    simp only [Choreo.jointRunAux_challenge, _root_.map_bind]
    refine bind_congr fun x => ?_
    simp only [(next x).run, simulateQ_map, bind_map_left, LawfulApplicative.map_pure]

/-- At a bind boundary each output map routes the original data into the continuation. -/
private theorem route {f : OracleMap A A} {g : OracleMap B B}
    {s : Block A T p} {t : Block B T p} (leftData : f.f a = a) (rightData : g.f b = b)
    (next : SameRun a b s t) :
    SameRun a b (s.mapBundle f) (t.mapBundle g) where
  eval tr := by
    rw [Choreo.eval_mapBundle, Choreo.eval_mapBundle, leftData, rightData]
    exact next.eval tr
  run ok := by
    rw [Choreo.jointRunAux_mapBundle, Choreo.jointRunAux_mapBundle, leftData, rightData]
    exact next.run ok

/-- A round can be followed by any pair of matching continuations. -/
private def Before {Y : Type} (a : A.Data) (b : B.Data) (s : Block A X p) (t : Block B X p) :=
  ∀ {q : OracleProtocolSpec} (left : X → Block A Y q) (right : X → Block B Y q),
    (∀ x, SameRun a b (left x) (right x)) → SameRun a b (s.bind left) (t.bind right)

/-- Peel the last round into the tail, so that dependent round states stay aligned. -/
private theorem loop {S : ℕ → Type} {round : ℕ → OracleProtocolSpec} {n : ℕ}
    {left : (i : Fin n) → S i → Block A (S (i + 1)) (round i)}
    {right : (i : Fin n) → S i → Block B (S (i + 1)) (round i)}
    {tail : S n → Block A T p} {tail' : S n → Block B T p}
    (body : ∀ i x, Before (Y := T) a b (left i x) (right i x))
    (next : ∀ x, SameRun a b (tail x) (tail' x)) (x : S 0) :
    SameRun a b
      (Choreo.repeatUp (T := S) (B := fun _ => A) (W := fun _ => Unit) (p := round)
        n left tail x)
      (Choreo.repeatUp (T := S) (B := fun _ => B) (W := fun _ => Unit) (p := round)
        n right tail' x) := by
  induction n generalizing p with
  | zero => exact next x
  | succ n ih =>
    rw [Choreo.repeatUp_succ, Choreo.repeatUp_succ]
    exact ih (left := fun i => left i.castSucc) (right := fun i => right i.castSucc)
      (fun i => body i.castSucc) (fun y => body (Fin.last n) y tail tail' next)

end SameRun

section Projection

variable {system : IntegerSystem} (context : FrontContext system) (data : context.bundle.Data)

/-- The joint draw uses the same vector, including when there is no challenge. -/
private theorem joint_before {T : Type} (count prime : ℕ) :
    SameRun.Before (Y := T) data (context.bitsOf data)
      (drawJointOn context.bundle count prime)
      (drawJointOn (integerBitsOracle system) count prime) := by
  intro q left right next
  cases count with
  | zero =>
    refine SameRun.verifier rfl fun x => ?_
    exact SameRun.route rfl rfl (next x)
  | succ n =>
    refine SameRun.challenge fun draw => ?_
    refine SameRun.verifier rfl fun x => ?_
    exact SameRun.route rfl rfl (next x)

/-- The record rounds read the same bits for their two honest coefficients. -/
private theorem record_before {T : Type} (prime : ℕ) (i : Fin system.logRecords)
    (state : RecordRoundState system prime i) :
    SameRun.Before (Y := T) data (context.bitsOf data)
      (recordRoundOn system context.bundle context.bitsOf prime i state)
      (recordRound system prime i state) := by
  intro q left right next
  refine SameRun.send rfl fun linear => ?_
  refine SameRun.send rfl fun quadratic => ?_
  refine SameRun.verifier rfl fun _ => ?_
  refine SameRun.challenge fun draw => ?_
  refine SameRun.verifier rfl fun x => ?_
  exact SameRun.route rfl rfl (next x)

/-- The bit rounds read the same bits for their two honest coefficients. -/
private theorem bit_before {T : Type} (prime : ℕ) (i : Fin system.logBits)
    (state : BitRoundState system prime i) :
    SameRun.Before (Y := T) data (context.bitsOf data)
      (bitRoundOn system context.bundle context.bitsOf prime i state)
      (bitRound system prime i state) := by
  intro q left right next
  refine SameRun.send rfl fun constant => ?_
  refine SameRun.send rfl fun quadratic => ?_
  refine SameRun.verifier rfl fun _ => ?_
  refine SameRun.challenge fun draw => ?_
  refine SameRun.verifier rfl fun x => ?_
  exact SameRun.route rfl rfl (next x)

/-- The two loops and the intermediate claims agree after projecting to the bits. -/
private theorem modular_sameRun (prime : ℕ) :
    SameRun data (context.bitsOf data)
      (modularFrontOn system context.bundle context.bitsOf prime)
      (modularFront system prime) := by
  apply joint_before context data system.jointDrawCount prime
  rintro ⟨q, joint⟩
  apply SameRun.loop (S := RecordRoundState system q) (round := fun _ => outerRoundProtocolSpec)
  · exact record_before context data q
  intro recordState
  refine SameRun.send rfl fun claims => ?_
  refine SameRun.verifier rfl fun _ => ?_
  refine SameRun.verifier rfl fun _ => ?_
  refine SameRun.challenge fun weights => ?_
  apply SameRun.loop (S := BitRoundState system q) (round := fun _ => innerRoundProtocolSpec)
  · exact bit_before context data q
  intro bitState
  refine SameRun.send rfl fun value => ?_
  apply SameRun.finish <;> rfl

/-- Choosing a fixed or sampled prime does not inspect the bundle. -/
private theorem bitz_sameRun (source : PrimeSource) :
    SameRun data (context.bitsOf data)
      (bitzFrontOn system context.bundle context.bitsOf source ())
      (bitzFront system source ()) := by
  cases source with
  | fixed =>
    refine SameRun.verifier rfl fun prime => ?_
    exact SameRun.route rfl rfl (modular_sameRun context data prime)
  | sampled =>
    refine SameRun.challenge fun draws => ?_
    refine SameRun.verifier rfl fun prime => ?_
    exact SameRun.route rfl rfl (modular_sameRun context data prime)

/-- The ideal draw selects the same modular script in both bundles. -/
private theorem ideal_sameRun (interval : SamplingInterval) :
    SameRun data (context.bitsOf data)
      (idealBitzFrontOn system context.bundle context.bitsOf interval ())
      (idealBitzFront system interval ()) := by
  refine SameRun.challenge fun draw => ?_
  refine SameRun.verifier rfl fun prime => ?_
  exact SameRun.route rfl rfl (modular_sameRun context data prime)

end Projection

/-! ### Transport through the stage context -/

/-- Pull back a state function along a projection, keeping it false if a carried claim fails. -/
private theorem carry_rbrSoundness {p : OracleProtocolSpec} {Outer Inner : Type}
    {language : Set Inner} {accept : Inner → OracleTranscript p → Prop}
    {outerAccept : Outer → OracleTranscript p → Prop}
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {error : ChallengeNode oracleRoles p → ℝ≥0∞}
    (proj : Outer → Inner) (carried : Set Outer)
    (preserves : ∀ x tr, outerAccept x tr → x ∈ carried ∧ accept (proj x) tr)
    (sound : rbrSoundnessUsing oracleRoles p language accept draw error) :
    rbrSoundnessUsing oracleRoles p {x | x ∈ carried ∧ proj x ∈ language} outerAccept draw error := by
  obtain ⟨state, bound⟩ := sound
  refine ⟨{
    toFun := fun path history x => x ∈ carried ∧ state.toFun path history (proj x)
    emptyTranscript := fun x h => ⟨h.1, state.emptyTranscript _ h.2⟩
    proverMove := ?_
    fullTranscript := ?_ }, ?_⟩
  · rintro _ _ path history x sender hfalse msg ⟨hc, hafter⟩
    exact state.proverMove path history (proj x) sender (fun h => hfalse ⟨hc, h⟩) msg hafter
  · intro path history x hfalse haccept
    obtain ⟨hc, hinner⟩ := preserves x _ haccept
    exact state.fullTranscript path history (proj x) (fun h => hfalse ⟨hc, h⟩) hinner
  · intro x hbad move next path receiver history
    by_cases hc : x ∈ carried
    · have hinner : proj x ∉ language := fun h => hbad ⟨hc, h⟩
      exact le_trans (prEvent_mono _ _ _ fun _ h => ⟨fun hbefore => h.1 ⟨hc, hbefore⟩, h.2.2⟩)
        (bound (proj x) hinner move next path receiver history)
    · exact le_of_eq_of_le (prEvent_eq_zero_of_forall_not _ _ fun _ h => hc h.2.1) zero_le

section Transfer

variable {system : IntegerSystem} {context : FrontContext system} {p : OracleProtocolSpec}
  {configured : Choreo.OracleScript Unit context.bundle (BitQuery system) context.bundle p}
  {bare : Choreo.OracleScript Unit (integerBitsOracle system) (BitQuery system)
    (integerBitsOracle system) p}

/-- Stage evaluation keeps all checks and adds just the reported query to the original stage. -/
private theorem lifted_eval {data : context.bundle.Data}
    (same : SameRun data (context.bitsOf data) (configured ()) (bare ()))
    (stage : context.Stage) (tr : OracleTranscript p) :
    (Choreo.liftContext configured context.lift stage).eval data tr =
      let result := (bare ()).eval (context.bitsOf data) tr
      (result.1, context.updateOutput stage result.2.1, data) := by
  rw [Choreo.eval_liftContext]
  dsimp only [FrontContext.lift, OracleMap.id]
  rw [(same.eval tr).1]

/-- The inverse projections recover both parts of a lifted output claim. -/
private theorem lifted_output (stage : context.Stage) (data : context.bundle.Data)
    (query : BitQuery system) :
    (context.updateOutput stage query, data) ∈ context.outputLanguage ↔
      (stage, data) ∈ context.carried ∧ (query, context.bitsOf data) ∈ bitQueryLanguage system := by
  simp only [FrontContext.outputLanguage, Set.mem_ofPred_eq, context.restOf_updateOutput,
    context.pendingQuery_updateOutput]

/-- The lifted run maps both the honest claim and the verdict, leaving rejection unchanged. -/
private theorem lifted_jointRun {data : context.bundle.Data}
    (same : SameRun data (context.bitsOf data) (configured ()) (bare ()))
    (stage : context.Stage) :
    Choreo.jointRun (Choreo.liftContext configured context.lift) stage data () =
      (fun o => ⟨o.1, ((context.updateOutput stage o.2.1.1.1, data), ()),
        o.2.2.map fun r => (context.updateOutput stage r.1, data)⟩) <$>
        Choreo.jointRun bare () (context.bitsOf data) () := by
  rw [Choreo.jointRun_liftContext]
  dsimp only [FrontContext.lift, OracleMap.id, Choreo.jointRun]
  rw [same.run, Functor.map_map]
  simp only [Option.map_map, Function.comp_def]

/-- The honest bit claim refers to the input bits, since the bare front returns them. -/
private theorem lifted_claim {data : context.bundle.Data} {stage : context.Stage}
    (same : SameRun data (context.bitsOf data) (configured ()) (bare ()))
    (carried : (stage, data) ∈ context.carried)
    (o : Outcome oracleRoles p (fun _ => (BitQuery system × system.Bits) × Unit)
      (BitQuery system × system.Bits))
    (possible : o ∈ support (Choreo.jointRun bare () (context.bitsOf data) ()))
    (valid : o.2.1.1 ∈ bitQueryLanguage system) :
    (context.updateOutput stage o.2.1.1.1, data) ∈ context.outputLanguage := by
  have claim := Choreo.jointRunAux_claim_eq_evalClaim (bare ()) () (context.bitsOf data)
    true o possible
  have bits : o.2.1.1.2 = context.bitsOf data :=
    (congrArg Prod.snd claim).trans (same.eval o.1).2
  refine (lifted_output (context := context) stage data _).mpr ⟨carried, ?_⟩
  rw [← bits]
  exact valid

/-- Valid acceptance recovers the carried claims and valid acceptance of the bare front. -/
private theorem lifted_accept {data : context.bundle.Data} {stage : context.Stage}
    (same : SameRun data (context.bitsOf data) (configured ()) (bare ()))
    (tr : OracleTranscript p)
    (accepted : (Choreo.oracleVerifier (Choreo.liftContext configured context.lift)).validAcceptance
      (stage, data) tr context.outputLanguage) :
    (stage, data) ∈ context.carried ∧ (Choreo.oracleVerifier bare).validAcceptance
      ((), context.bitsOf data) tr (bitQueryLanguage system) := by
  have evaluation := (Choreo.oracleVerifier_validAcceptance_iff _ _ _ _ _).mp accepted
  rw [lifted_eval same] at evaluation
  obtain ⟨checks, output⟩ := evaluation
  obtain ⟨carried, valid⟩ := (lifted_output (context := context) stage data _).mp output
  refine ⟨carried, (Choreo.oracleVerifier_validAcceptance_iff bare () (context.bitsOf data)
    tr _).mpr ⟨checks, ?_⟩⟩
  rw [(same.eval tr).2]
  exact valid

/-- The stage uses the bare front's state function while its carried claims hold. -/
private theorem lifted_sound
    (same : ∀ data, SameRun data (context.bitsOf data) (configured ()) (bare ()))
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {error : ChallengeNode oracleRoles p → ℝ≥0∞}
    (sound : (Choreo.oracleVerifier bare).rbrSoundnessUsing
      (integerLanguage system) (bitQueryLanguage system) draw error) :
    (Choreo.oracleVerifier (Choreo.liftContext configured context.lift)).rbrSoundnessUsing
      context.inputLanguage context.outputLanguage draw error := by
  apply (OracleVerifier.rbrSoundnessUsing_iff _ _ _ _ _).mpr
  have inner := (OracleVerifier.rbrSoundnessUsing_iff _ _ _ _ _).mp sound
  refine carry_rbrSoundness (language := integerLanguage system)
    (fun input : context.Stage × context.bundle.Data => ((), context.bitsOf input.2))
    context.carried ?_ inner
  rintro ⟨stage, data⟩ tr
  exact lifted_accept (stage := stage) (same data) tr

end Transfer

/-- The front in the stage context passes the oracles and the earlier stage data through. -/
theorem frontContext_bitzFront_preserves : FrontContextBitzFrontPreserves := by
  intro system context source stage data tr
  have evaluation := lifted_eval (bitz_sameRun context data source) stage tr
  dsimp only [FrontContext.bitzFront]
  rw [evaluation]
  exact ⟨rfl, context.restOf_updateOutput _ _⟩

/-- The ideal front in the stage context passes the oracles and the earlier stage data through. -/
theorem frontContext_idealBitzFront_preserves : FrontContextIdealBitzFrontPreserves := by
  intro system context interval stage data tr
  have evaluation := lifted_eval (ideal_sameRun context data interval) stage tr
  dsimp only [FrontContext.idealBitzFront]
  rw [evaluation]
  exact ⟨rfl, context.restOf_updateOutput _ _⟩

/-- The front in the stage context is complete. -/
theorem frontContext_bitzFront_complete : FrontContextBitzFrontComplete := by
  rintro system context source ⟨stage, data⟩ ⟨⟩ ⟨carried, equations⟩
  let : MeasurableSpace (Outcome oracleRoles (bitzFrontProtocolSpec source system)
    (fun _ => (BitQuery system × system.Bits) × Unit) (BitQuery system × system.Bits)) := ⊤
  let : MeasurableSpace (Outcome oracleRoles (bitzFrontProtocolSpec source system)
    (fun _ => (context.StageOut × context.bundle.Data) × Unit)
    (context.StageOut × context.bundle.Data)) := ⊤
  have same := bitz_sameRun context data source
  have complete := bitzFront_complete system source ((), context.bitsOf data) () equations
  dsimp only [FrontContext.bitzFront] at complete ⊢
  rw [Choreo.oracleReduction_runOutcome_eq_jointRun, lifted_jointRun same,
    StatefulOracle.experiment_map]
  rw [Choreo.oracleReduction_runOutcome_eq_jointRun] at complete
  rw [← prEvent_eq_evalDist_of_discrete] at complete ⊢
  refine le_trans complete (prEvent_le_map_of_support _ _ _ _ fun o possible honest => ?_)
  obtain ⟨_, verdict, rfl, valid⟩ := OutputJudgement.ofPair_honest_iff.mp honest
  have claim := lifted_claim same carried o (StatefulOracle.support_experiment_subset _ _ possible)
    valid
  refine OutputJudgement.ofPair_honest_iff.mpr ⟨_, ?_, rfl, claim⟩
  simp only [verdict, Option.map_some]

/-- The front in the stage context is round-by-round sound. -/
theorem frontContext_bitzFront_round_by_round_sound : FrontContextBitzFrontRoundByRoundSound := by
  intro system context source large
  exact lifted_sound (fun data => bitz_sameRun context data source)
    (bitzFront_round_by_round_sound system source large)

/-- The front in the stage context is round-by-round knowledge sound. -/
theorem frontContext_bitzFront_knowledge_sound : FrontContextBitzFrontKnowledgeSound := by
  intro system context source large
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (frontContext_bitzFront_round_by_round_sound system context source large)

/-- The ideal front in the stage context is perfectly complete. -/
theorem frontContext_idealBitzFront_perfectly_complete : FrontContextIdealBitzFrontPerfectlyComplete := by
  rintro system context interval ⟨stage, data⟩ ⟨⟩ ⟨carried, equations⟩ obs possible
  have same := ideal_sameRun context data interval
  dsimp only [FrontContext.idealBitzFront] at possible
  rw [lifted_jointRun same, _root_.support_map] at possible
  obtain ⟨o, ho, rfl⟩ := possible
  obtain ⟨verdict, valid⟩ := idealBitzFront_perfectly_complete system interval
    ((), context.bitsOf data) () equations o ho
  refine ⟨?_, lifted_claim same carried o ho valid⟩
  simp only [verdict, Option.map_some]

/-- The ideal front in the stage context is round-by-round sound. -/
theorem frontContext_idealBitzFront_round_by_round_sound : FrontContextIdealBitzFrontRoundByRoundSound := by
  intro system context interval
  exact lifted_sound (fun data => ideal_sameRun context data interval)
    (idealBitzFront_round_by_round_sound system interval)

/-- The ideal front in the stage context is round-by-round knowledge sound. -/
theorem frontContext_idealBitzFront_knowledge_sound : FrontContextIdealBitzFrontKnowledgeSound := by
  intro system context interval
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (frontContext_idealBitzFront_round_by_round_sound system context interval)

/-- The auxiliary table passes the statement and the earlier oracles through. -/
theorem auxiliarySend_preserves : AuxiliarySendPreserves := by
  rintro Stmt bundle Table interface table statement data ⟨auxiliary, tr⟩
  exact ⟨rfl, rfl, rfl⟩

/-- The auxiliary table is perfectly complete. -/
theorem auxiliarySend_perfectly_complete : AuxiliarySendPerfectlyComplete := by
  rintro Stmt bundle Table interface table language ⟨statement, data⟩ ⟨⟩ valid obs possible
  simp only [Choreo.jointRun, auxiliarySend, Choreo.withInputOracles, Choreo.jointRunAux,
    mem_support_bind_iff, Choreo.support_liftUnif, Choreo.support_simulateQ_liftChalOracle,
    mem_support_pure_iff] at possible
  obtain ⟨_, rfl, _, rfl, rfl⟩ := possible
  exact ⟨rfl, valid, rfl⟩

/-- The auxiliary table is round-by-round sound with error zero. -/
theorem auxiliarySend_round_by_round_sound : AuxiliarySendRoundByRoundSound := by
  intro Stmt bundle Table interface table language
  rw [Choreo.rbrSoundness_iff_uniformDraw, OracleVerifier.rbrSoundnessUsing_iff]
  refine ⟨{
    toFun := fun _ _ input => input ∈ language
    emptyTranscript := fun _ h => h
    proverMove := fun _ _ _ _ h _ => h
    fullTranscript := ?_ }, ?_⟩
  · rintro path history ⟨statement, data⟩ outside accepted
    rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted
    obtain ⟨_, hstmt, hdata⟩ := auxiliarySend_preserves Stmt bundle Table interface table
      statement data (PartialTranscriptAt.complete oracleRoles path history)
    apply outside
    exact (hstmt ▸ hdata ▸ accepted.2)
  · intro input outside move next path receiver history
    exact le_of_eq (prEvent_eq_zero_of_forall_not _ _ fun _ h => outside h.2)

/-- The auxiliary table is round-by-round knowledge sound with error zero. -/
theorem auxiliarySend_knowledge_sound : AuxiliarySendKnowledgeSound := by
  intro Stmt bundle Table interface table language
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (s := auxiliarySend Stmt bundle Table interface table)
    (inputLanguage := language)
    (outputLanguage := {output | (output.1, output.2.1) ∈ language})
    (ε := fun _ => 0)
    (auxiliarySend_round_by_round_sound Stmt bundle Table interface table language)

end BinaryJoltQed.Piop.Integer
