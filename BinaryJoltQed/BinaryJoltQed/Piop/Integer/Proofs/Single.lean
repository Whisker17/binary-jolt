import BinaryJoltQed.Piop.Integer.SingleStatements
import BinaryJoltQed.Piop.Integer.Proofs.Composition
import BinaryJoltQed.Piop.Integer.Proofs.PlannedFront
import BinaryJoltQed.Piop.Integer.Proofs.Refinement
import BinaryJoltQed.Piop.Integer.Proofs.Sampler
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Replay
import BinaryJoltQed.Verifier.Stages.Batch

/-!
# Proofs for erasing the empty commitment from a one-level front

## Main definitions

The propositions are in `Piop/Integer/SingleStatements.lean`.

## Main results

* `exponent_prefix_agrees`: `ExponentPrefixAgrees`.
* `single_checks_erase`: `SingleChecksErase`.
* `single_language_exact`: `SingleLanguageExact`.
* `single_replay_refines`: `SingleReplayRefines`.
* `single_front_complete`: `SingleFrontComplete`.
* `single_front_round_by_round_sound`: `SingleFrontRoundByRoundSound`.
* `single_front_knowledge_sound`: `SingleFrontKnowledgeSound`.
* `ideal_single_front_complete`: `IdealSingleFrontComplete`.
* `ideal_single_front_round_by_round_sound`: `IdealSingleFrontRoundByRoundSound`.
* `ideal_single_front_knowledge_sound`: `IdealSingleFrontKnowledgeSound`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Verifier.Transcript
open Choreo (VerifierCheck)
open PFunctor

open private complete_bind_perfect sound_bind_uniform from BinaryJoltQed.Piop.Integer.Proofs.PlannedFront
open private lifted_eval bitz_sameRun from BinaryJoltQed.Piop.Integer.Proofs.Composition
open private evalFront from BinaryJoltQed.Piop.Integer.Proofs.Refinement

/-- The rounds determine the checks, state, data and remaining transcript independently of the tail. -/
private theorem repeat_tail {T : ℕ → Type} {B : OracleBundle} {p : ℕ → OracleProtocolSpec}
    {n : ℕ} {q : OracleProtocolSpec}
    (body : (i : Fin n) → Choreo.OracleScript (T i) B (T (i + 1)) B (p i))
    (start : T 0) (data : B.Data) (tr : OracleTranscript (Choreo.repeatProtocolSpec p n q)) :
    ∃ (checks : List VerifierCheck) (state : T n) (tables : B.Data) (rest : OracleTranscript q),
      ∀ {O : Type} (tail : Choreo.OracleScript (T n) B O B q),
      (Choreo.repeatUp (T := T) (B := fun _ => B) (W := fun _ => Unit) (p := p)
        n body tail start).eval data tr =
        (checks ++ ((tail state).eval tables rest).1, ((tail state).eval tables rest).2) := by
  induction n generalizing q with
  | zero => exact ⟨[], start, data, tr, fun _ => rfl⟩
  | succ n ih =>
    obtain ⟨checks, state, tables, rest, run⟩ :=
      ih (q := PFunctor.FreeM.append (p n) fun _ => q) (fun i => body i.castSucc) tr
    let parts := Generic.Transcript.split (p n) (fun _ => q) rest
    let last := (body (Fin.last n) state).eval tables parts.1
    refine ⟨checks ++ last.1, last.2.1, last.2.2, parts.2, fun tail => ?_⟩
    erw [Choreo.repeatUp_succ, run, ← Generic.Transcript.append_split (p n) (fun _ => q) rest]
    erw [Choreo.eval_bind, List.append_assoc]

/-- A point draw consumes no challenge when its dimension is zero. -/
private theorem point_prefix (n : ℕ) (tail : OracleProtocolSpec)
    (tr : OracleTranscript (FreeM.append (pointProtocolSpec n) fun _ => tail)) :
    ∃ (point : Fin n → F128) (rest : OracleTranscript tail),
      tr = Generic.Transcript.append (pointProtocolSpec n) (fun _ => tail)
        (pointTranscript n point) rest := by
  cases n with
  | zero => exact ⟨Fin.elim0, tr, rfl⟩
  | succ n => exact ⟨tr.1, tr.2, rfl⟩

/-- An empty vector needs no message in the transcript. -/
private theorem values_prefix (n : ℕ) (tail : OracleProtocolSpec)
    (tr : OracleTranscript (FreeM.append (fieldValuesProtocolSpec n) fun _ => tail)) :
    ∃ (values : Fin n → F128) (rest : OracleTranscript tail),
      tr = Generic.Transcript.append (fieldValuesProtocolSpec n) (fun _ => tail)
        (fieldValuesTranscript n values) rest := by
  cases n with
  | zero => exact ⟨Fin.elim0, tr, rfl⟩
  | succ n => exact ⟨tr.1, tr.2, rfl⟩

/-- Only the last check can depend on the source binding. -/
theorem exponent_prefix_agrees : ExponentPrefixAgrees := by
  rintro system levels sources binding query data ⟨partials, rest⟩
  let layers := Choreo.repeatProtocolSpec (layerProtocolSpec levels) levels.layerCount
    (logicalLeafProtocolSpec levels sources)
  let afterRoots := FreeM.append (slotPointProtocolSpec levels) fun _ => layers
  let afterColumns := FreeM.append (assertedRootsProtocolSpec levels) fun _ => afterRoots
  obtain ⟨columns, rest, rfl⟩ := point_prefix levels.maxColumnLog afterColumns rest
  obtain ⟨roots, rest, rfl⟩ := values_prefix levels.nonterminalCount afterRoots rest
  obtain ⟨slots, tr, rfl⟩ := point_prefix levels.slotLog layers rest
  let root : LayerState levels 0 :=
    ⟨levels.rootPoint columns slots, levels.rootClaim columns slots roots partials⟩
  obtain ⟨checks, state, tables, ⟨leaves, coefficients, last⟩, run⟩ :=
    repeat_tail (T := LayerState levels) (B := logicalOracles system levels)
      (p := layerProtocolSpec levels) (q := logicalLeafProtocolSpec levels sources)
      (n := levels.layerCount) (fun i => IntegerStage.logicalLayer system levels query.point i)
      root data tr
  obtain ⟨sent, ⟨⟩, rfl⟩ :=
    values_prefix (logicalSplitArity levels sources) OracleProtocolSpec.done last
  let remaining : OracleTranscript (FreeM.append (columnPointProtocolSpec levels)
      fun _ => afterColumns) :=
    Generic.Transcript.append (pointProtocolSpec levels.maxColumnLog)
      (fun _ => afterColumns) (pointTranscript _ columns) <|
      Generic.Transcript.append (fieldValuesProtocolSpec levels.nonterminalCount)
        (fun _ => afterRoots) (fieldValuesTranscript _ roots) <|
      Generic.Transcript.append (pointProtocolSpec levels.slotLog) (fun _ => layers)
        (pointTranscript _ slots) tr
  let transcript : OracleTranscript (logicalArgumentProtocolSpec levels sources) :=
    ⟨partials, remaining⟩
  let initial : List VerifierCheck :=
    [⟨"modulus admitted", decide (levels.AdmitsModulus query.prime)⟩,
      ⟨"terminal target", decide (levels.terminalTarget query.point partials = query.value)⟩]
  have terminal : (IntegerStage.logicalTerminalCheck system levels query).eval data
      ⟨partials, ⟨⟩⟩ = (initial, partials, data) := rfl
  let common := initial ++ checks ++
    [⟨"leaf claim", decide (levels.leafClaim state.point leaves = state.claim)⟩]
  let target := levels.combinedValue state.point coefficients leaves partials
  let adjusted (b : LeafBinding sources) := b.target levels query.point state.point coefficients target
  let split (b : LeafBinding sources) : BoundSplit system levels sources :=
    ⟨query, state.point, coefficients, valuesOfVector levels sources (adjusted b) sent⟩
  let splitCheck (b : LeafBinding sources) : VerifierCheck :=
    ⟨"split sum", decide ((∑ piece, (split b).values.1 piece) +
      ∑ level, (split b).values.2 level = adjusted b)⟩
  have configured (b : LeafBinding sources) :
      (IntegerStage.bindRecordLeaves system levels b query).eval data transcript =
        (common ++ [splitCheck b], split b, tables) := by
    dsimp only [IntegerStage.bindRecordLeaves, transcript]
    erw [Choreo.eval_bind (IntegerStage.logicalTerminalCheck system levels query)
      _ data ⟨partials, ⟨⟩⟩ remaining, terminal]
    dsimp only [remaining]
    erw [Choreo.eval_bind, eval_pointTranscript]
    dsimp only
    erw [Choreo.eval_bind, eval_fieldValuesTranscript]
    dsimp only
    erw [Choreo.eval_bind, eval_pointTranscript]
    dsimp only
    erw [run]
    dsimp only [Choreo.withInputOracles, IntegerStage.recordSplits, Choreo.eval, Choreo.eval_check]
    erw [Choreo.eval_bind, eval_fieldValuesTranscript]
    simp only [common, List.cons_append, List.append_assoc, List.nil_append, Choreo.eval,
      Choreo.VerifierComp.eval_monadBind, Choreo.VerifierComp.eval_check,
      Choreo.VerifierComp.eval_monadPure]
    rfl
  dsimp only [transcript, remaining] at configured
  simp only [logicalArgument, Choreo.eval_mapStmt, configured]
  refine ⟨by simp, trivial, trivial, trivial, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · have positive := (sources.pieceOf ⟨0, Nat.two_pow_pos _⟩).isLt
    by_cases one : sources.pieceCount + levels.nonterminalCount = 1
    · simp [split, valuesOfVector, one, adjusted, LeafBinding.target, logicalBinding]
    · have many : 1 < sources.pieceCount + levels.nonterminalCount := by omega
      simp [split, valuesOfVector, one, many]
  · simp only [split, LeafBinding.claims, logicalBinding, ExponentSchedule.logicalClaims,
      boundPieces, List.ofFn_eq_map]

/-- Retaining earlier oracles changes only the output data of an evaluation. -/
private theorem eval_keep {B : OracleBundle} :
    {m : Choreo.Mode} → {c : Choreo.OracleScope} → {out : OracleBundle} →
    {P Q O : Type} → {p : m.Tree} → (s : Choreo m c out P Q O p) →
    (route : OracleMap c.bundle B) → (d : c.bundle.Data) →
    (tr : Generic.Transcript m.roles p) →
    (keepOracles s route).eval d tr = ((s.eval d tr).1, (s.eval d tr).2.1, route.f d)
  | _, _, _, _, _, _, _, .finish _ _, _, _, ⟨⟩ => rfl
  | .plain, _, _, _, _, _, _, .send _ _ k, r, d, ⟨x, tr⟩ => eval_keep (k x) r d tr
  | .oracle, _, _, _, _, _, _, .send _ _ k, r, d, ⟨x, tr⟩ => eval_keep (k x) r d tr
  | .oracle, c, _, _, _, _, _, .sendOracle X I _ k, r, d, ⟨x, tr⟩ =>
    eval_keep (k (OracleMap.snd c.bundle (OracleBundle.of X I)))
      (r.comp (OracleMap.fst c.bundle (OracleBundle.of X I))) (d, x) tr
  | .plain, _, _, _, _, _, _, .challenge _ k, r, d, ⟨x, tr⟩ => eval_keep (k x) r d tr
  | .oracle, _, _, _, _, _, _, .challenge _ k, r, d, ⟨x, tr⟩ => eval_keep (k x) r d tr
  | _, _, _, _, _, _, _, .proverUpdate _ k, r, d, tr => eval_keep k r d tr
  | _, _, _, _, _, _, _, .verifierRun _ k, r, d, tr => by
    simp only [keepOracles, Choreo.eval, eval_keep (k _) r d tr]

/-- Both routes supply the same bits and the unique empty table family. -/
private theorem route_eq (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0)
    (data : stage.bundle.Data) (payload : stage.levels.Payload) :
    (stage.projection.par stage.levels.tableProjection).f (data, payload) =
      ((stage.terminalProjection single).comp stage.projection).f data := by
  refine Prod.ext rfl ?_
  funext level
  exact Fin.elim0 (Fin.cast single level)

/-- Sending the auxiliary oracle keeps the statement and appends the payload to the data. -/
private theorem eval_send_bind {S T Table : Type} {B C : OracleBundle} {p : OracleProtocolSpec}
    (interface : OracleInterface Table) (table : B.Data → Table)
    (next : Choreo.OracleScript S (B.sum (OracleBundle.of Table interface)) T C p)
    (input : S) (data : B.Data) (payload : Table) (tr : OracleTranscript p) :
    ((auxiliarySend S B Table interface table input).bind next).eval data ⟨payload, tr⟩ =
      (next input).eval (data, payload) tr := by
  have run := Choreo.eval_bind (auxiliarySend S B Table interface table input) next data
    ⟨payload, ⟨⟩⟩ tr
  exact run

/-- The auxiliary send passes the supplied payload to the opening without adding checks. -/
private theorem finish_eval (stage : IntegerStage)
    (input : stage.Stage × BitQuery stage.plan.system) (data : stage.bundle.Data)
    (payload : stage.levels.Payload)
    (tr : OracleTranscript (logicalArgumentProtocolSpec stage.levels stage.sources)) :
    (stage.finishFront input).eval data ⟨payload, tr⟩ =
      (stage.openPartials input).eval (data, payload) tr := by
  exact eval_send_bind stage.levels.payloadInterface
    (fun tables => stage.levels.packTables
      (stage.levels.honestAuxiliaryTables input.2.point (stage.bits tables)))
    stage.openPartials input data payload tr

/-- Removing the empty oracle changes neither checks nor claims. -/
theorem single_checks_erase : SingleChecksErase := by
  intro stage single input data payload tr
  have send := finish_eval stage input data payload tr
  simp only [send, IntegerStage.openPartials, IntegerStage.singleChecks, Choreo.eval_check,
    eval_keep, Choreo.eval_mapStmt, Choreo.eval_mapBundle, route_eq stage single, OracleMap.id,
    and_self]

/-- The one-level output language needs only the original data. -/
theorem single_language_exact : SingleLanguageExact := by
  intro stage single output data payload
  constructor
  · rintro ⟨carried, decoder, native, advice, _⟩
    exact ⟨carried, decoder, native, advice⟩
  · rintro ⟨carried, decoder, native, advice⟩
    exact ⟨carried, decoder, native, advice, fun level => Fin.elim0 (Fin.cast single level)⟩

/-- The stage keeps the earlier statement alongside the pending modular query. -/
private noncomputable abbrev frontContext (stage : IntegerStage) : FrontContext stage.plan.system where
  Stage := stage.Stage
  StageOut := stage.Stage × BitQuery stage.plan.system
  bundle := stage.bundle
  bitsOf := stage.bits
  updateOutput := Prod.mk
  restOf := Prod.fst
  pendingQuery := Prod.snd
  restOf_updateOutput _ _ := rfl
  pendingQuery_updateOutput _ _ := rfl
  carried := stage.carried

section Replay

variable {system : IntegerSystem}

/-- A successful sampler returns a positive modulus, including on a composite draw. -/
private theorem replay_positive (source : PrimeSource) (messages : FrontMessages system)
    (raw : RawDraws) (draws : FrontDraws system) (bits : system.Bits)
    (valid : ∀ check ∈ ((bitzFront system source ()).eval bits
      (bitzFrontTranscript system source raw messages draws)).1, check.holds = true) :
    0 < ((bitzFront system source ()).eval bits
      (bitzFrontTranscript system source raw messages draws)).2.1.prime := by
  obtain ⟨checks, output⟩ := evalFront system source raw messages draws bits
  obtain ⟨prime, selected, _⟩ := checks.mp valid
  rw [output prime selected]
  change 0 < prime
  cases source with
  | fixed q hPrime =>
    cases selected
    exact hPrime.pos
  | sampled interval work =>
    have lower := (drawPrime_mem_interval interval work raw prime selected).1
    exact lt_of_lt_of_le (by decide : 0 < 2 ^ 64) (interval.low_ge.trans lower)

end Replay

/-- Accepted one-level replay returns the original data. -/
theorem single_replay_refines : SingleReplayRefines := by
  intro stage single source front messages bytes challenges unused result earlier data padding accepted
  simp only [runBoundFront] at accepted
  split at accepted <;> [rename_i record present; cases accepted]
  split at accepted <;> [rename_i flag; cases accepted]
  split at accepted <;> [cases accepted; rename_i pair replay]
  obtain ⟨modular, rest⟩ := pair
  refine ⟨?_, ?_⟩
  · rw [present, Option.map_some, flag, single]
    rfl
  let route := (stage.terminalProjection single).comp stage.projection
  obtain ⟨same, _, _, _, checked, split, _, claims⟩ :=
    replay_bound_exponent stage.catalogue.binding messages modular rest
      (route.f data).1 (route.f data).2 accepted
  subst modular
  let context := frontContext stage
  let raw := padRawDraws result.modular.primeDraws padding
  let tr := bitzFrontTranscript stage.plan.system source raw messages.modular result.modular.draws
  obtain ⟨_, valid, query, _⟩ := bitzFront_replay_refines stage.plan.system source messages.modular
    bytes rest result.modular padding (stage.bits data) replay
  have positive := replay_positive source messages.modular raw result.modular.draws
    (stage.bits data) valid
  have lifted := lifted_eval (context := context) (data := data)
    (configured := bitzFrontOn stage.plan.system stage.bundle stage.bits source)
    (bare := bitzFront stage.plan.system source) (bitz_sameRun context data source) earlier tr
  change (stage.modularPrefix source earlier).eval data tr =
    (((bitzFront stage.plan.system source ()).eval (stage.bits data) tr).1,
      (earlier, ((bitzFront stage.plan.system source ()).eval (stage.bits data) tr).2.1), data) at lifted
  dsimp only [tr, raw] at lifted
  dsimp only [raw] at positive
  rw [query] at lifted positive
  dsimp only [IntegerStage.singleFront, IntegerStage.singleTranscript]
  erw [Choreo.eval_bind, lifted]
  simp only [IntegerStage.singleChecks, Choreo.eval_check, eval_keep, Choreo.eval_mapStmt,
    Choreo.eval_mapBundle, List.forall_mem_append, List.forall_mem_cons, decide_eq_true_eq]
  refine ⟨⟨valid, positive, checked⟩, ?_, claims⟩
  exact Prod.ext (Prod.ext rfl split) rfl

/-- Keeping a bundle replaces the data in both copies of the honest output, preserving rejection. -/
private theorem run_keep {B : OracleBundle} :
    {m : Choreo.Mode} → {c : Choreo.OracleScope} → {out : OracleBundle} →
    {P Q O : Type} → {p : m.Tree} → (s : Choreo m c out P Q O p) →
    (route : OracleMap c.bundle B) → (w : P) → (d : c.bundle.Data) → (ok : Bool) →
    (keepOracles s route).jointRunAux w d ok =
      (fun o => ⟨o.1, ((o.2.1.1.1, route.f d), o.2.1.2),
        o.2.2.map fun r => (r.1, route.f d)⟩) <$> s.jointRunAux w d ok
  | _, _, _, _, _, _, _, .finish _ _, _, _, _, _ => by
    simp only [keepOracles, Choreo.jointRunAux, LawfulApplicative.map_pure]
    split <;> rfl
  | .plain, _, _, _, _, _, _, .send _ _ k, r, w, d, ok
  | .oracle, _, _, _, _, _, _, .send _ _ k, r, w, d, ok => by
    simp only [keepOracles, Choreo.jointRunAux, _root_.map_bind]
    refine bind_congr fun ⟨x, w'⟩ => ?_
    simp only [run_keep (k x) r w' d ok, simulateQ_map, bind_map_left, LawfulApplicative.map_pure]
  | .oracle, c, _, _, _, _, _, .sendOracle X I _ k, r, w, d, ok => by
    simp only [keepOracles, Choreo.jointRunAux, _root_.map_bind]
    refine bind_congr fun ⟨x, w'⟩ => ?_
    rw [run_keep, simulateQ_map, bind_map_left]
    simp only [LawfulApplicative.map_pure]
    rfl
  | .plain, _, _, _, _, _, _, .challenge _ k, r, w, d, ok
  | .oracle, _, _, _, _, _, _, .challenge _ k, r, w, d, ok => by
    simp only [keepOracles, Choreo.jointRunAux, _root_.map_bind]
    refine bind_congr fun x => ?_
    simp only [run_keep (k x) r w d ok, simulateQ_map, bind_map_left, LawfulApplicative.map_pure]
  | _, _, _, _, _, _, _, .proverUpdate _ k, r, w, d, ok => by
    simp only [keepOracles, Choreo.jointRunAux, _root_.map_bind]
    exact bind_congr fun w' => run_keep k r w' d ok
  | _, _, _, _, _, _, _, .verifierRun _ k, r, w, d, ok => by
    simp only [keepOracles, Choreo.jointRunAux]
    exact run_keep (k _) r w d _

/-- A possible honest terminal run extends to the same run on the honest empty payload. -/
private theorem terminal_complete (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) :
    Choreo.PerfectlyComplete (stage.singleChecks single)
      {x | x.1 ∈ stage.queryLanguage} {x | x.1 ∈ stage.singleLanguage} := by
  rintro ⟨input, data⟩ w valid obs possible
  let payload := stage.levels.packTables
    (stage.levels.honestAuxiliaryTables input.2.point (stage.bits data))
  have full := exponentChecks_complete stage (input, data, payload) w ⟨valid, rfl⟩
  simp only [Choreo.jointRun, IntegerStage.singleChecks, IntegerStage.openPartials,
    Choreo.jointRunAux_check, run_keep, Choreo.jointRunAux_mapStmt, Choreo.jointRunAux_mapBundle,
    route_eq stage single, _root_.support_map] at possible full
  obtain ⟨_, ⟨o, support, rfl⟩, rfl⟩ := possible
  obtain ⟨verdict, claims⟩ := full _ ⟨_, ⟨o, support, rfl⟩, rfl⟩
  refine ⟨?_, (single_language_exact stage single _ data payload).mp claims⟩
  cases h : o.2.2 <;> simp [h] at verdict ⊢
  exact verdict

/-- Pull back the state function when acceptance implies acceptance on the projected input. -/
private theorem sound_project {A B : Type} {p : OracleProtocolSpec}
    {L : Set A} {K : Set B} {f : A → OracleTranscript p → Prop} {g : B → OracleTranscript p → Prop}
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp}
    {cost : ChallengeNode oracleRoles p → ENNReal}
    (project : A → B) (valid : ∀ x, project x ∈ K → x ∈ L)
    (accept : ∀ x tr, f x tr → g (project x) tr)
    (sound : rbrSoundnessUsing oracleRoles p K g draw cost) :
    rbrSoundnessUsing oracleRoles p L f draw cost := by
  obtain ⟨state, bound⟩ := sound
  refine ⟨{
    toFun := fun path history x => state.toFun path history (project x)
    emptyTranscript := fun x h => valid x (state.emptyTranscript _ h)
    proverMove := fun path history x => state.proverMove path history (project x)
    fullTranscript := fun path history x bad h =>
      state.fullTranscript path history (project x) bad (accept x _ h) },
    fun x bad => bound (project x) (fun h => bad (valid x h))⟩

/-- Adding the empty payload to a false query gives a false input to the configured checks. -/
private theorem terminal_sound (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) :
    (Choreo.oracleVerifier (stage.singleChecks single)).rbrSoundnessUsing
      stage.queryLanguage stage.singleLanguage
      ⟨Choreo.uniformDraw (logicalArgumentProtocolSpec stage.levels stage.sources)⟩
      stage.openingError := by
  let payload : stage.levels.Payload := fun _ => false
  have sound := exponentChecks_round_by_round_sound stage
  rw [Choreo.rbrSoundness_iff_uniformDraw] at sound
  erw [OracleVerifier.rbrSoundnessUsing_iff] at sound ⊢
  refine sound_project (fun x => (x.1, x.2, payload)) (fun _ h => h) ?_ sound
  rintro ⟨input, data⟩ tr accepted
  rw [Choreo.oracleVerifier_validAcceptance_iff] at accepted ⊢
  have erased := single_checks_erase stage single input data payload tr
  dsimp only at erased
  rw [finish_eval stage input data payload tr] at erased
  rw [erased.1, erased.2.1]
  refine ⟨accepted.1, (single_language_exact stage single _ data payload).mpr ?_⟩
  simpa only [erased.2.2] using accepted.2

/-- The sampled one-level front is complete when the modulus fits. -/
theorem single_front_complete : SingleFrontComplete := by
  intro stage single source fits
  exact complete_bind_perfect (prefix_complete stage source fits) (terminal_complete stage single)

/-- Round-by-round soundness of the sampled one-level front. -/
theorem single_front_round_by_round_sound : SingleFrontRoundByRoundSound := by
  intro stage single source large
  exact sound_bind_uniform (stage.modularPrefix source) (stage.singleChecks single)
    (prefix_round_by_round_sound stage source large) (terminal_sound stage single)

/-- Knowledge soundness of the sampled one-level front. -/
theorem single_front_knowledge_sound : SingleFrontKnowledgeSound := by
  intro stage single source large
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (single_front_round_by_round_sound stage single source large)

/-- A fitting interval strengthens the honest prefix claim to an admissible query. -/
private theorem ideal_prefix_complete (stage : IntegerStage) (interval : SamplingInterval)
    (fits : stage.levels.AdmitsInterval interval) :
    Choreo.PerfectlyComplete ((frontContext stage).idealBitzFront interval)
      {x | x.1 ∈ stage.inputLanguage} {x | x.1 ∈ stage.queryLanguage} := by
  exact StageProof.ideal_complete stage interval fits

/-- For soundness the stronger query language only restricts valid acceptance. -/
private theorem ideal_prefix_sound (stage : IntegerStage) (interval : SamplingInterval) :
    (Choreo.oracleVerifier ((frontContext stage).idealBitzFront interval)).rbrSoundnessUsing
      stage.inputLanguage stage.queryLanguage
      ⟨Choreo.uniformDraw (idealBitzFrontProtocolSpec interval stage.plan.system)⟩
      (idealBitzFrontRoundError interval stage.plan.system) := by
  exact StageProof.restrict_output _
    (frontContext_idealBitzFront_round_by_round_sound _ (StageProof.context stage) interval)
    (StageProof.query_sub stage)

/-- The ideal one-level front is complete when the modulus fits. -/
theorem ideal_single_front_complete : IdealSingleFrontComplete := by
  intro stage single interval fits
  exact ((ideal_prefix_complete stage interval fits).bind
    (terminal_complete stage single)).completeness _

/-- Round-by-round soundness of the ideal one-level front. -/
theorem ideal_single_front_round_by_round_sound : IdealSingleFrontRoundByRoundSound := by
  intro stage single interval
  exact sound_bind_uniform ((frontContext stage).idealBitzFront interval) (stage.singleChecks single)
    (ideal_prefix_sound stage interval) (terminal_sound stage single)

/-- Knowledge soundness of the ideal one-level front. -/
theorem ideal_single_front_knowledge_sound : IdealSingleFrontKnowledgeSound := by
  intro stage single interval
  exact Choreo.rbrKnowledgeSoundnessUsing_of_rbrSoundnessUsing
    (ideal_single_front_round_by_round_sound stage single interval)

end BinaryJoltQed.Piop.Integer
