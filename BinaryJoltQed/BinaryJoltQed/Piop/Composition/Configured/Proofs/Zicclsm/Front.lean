import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Prefix
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Transport

/-!
# Transport through the configured integer front

Every arithmetic transcript keeps the original sheets and may supply an
arbitrary payload. Soundness of a statement about those sheets can therefore
start at the outer batch. The last opening authenticates the pending partials
of that same payload whenever the plan has more than one level.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Interactive Interaction Integer Integer.Records Integer.Bridge Verifier.Transcript
open Hosted Openings Reduce.Cycles
open private original_table from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.Completion
open private members_represent from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Sources

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {P : Prop} {bundle : OracleBundle} {p : OracleProtocolSpec}

/-- A preceding script can add checks while the continuation proves the same predicate. -/
private theorem through {X : Type} {D : OracleBundle} [Choreo.HasUniformChallenges p]
    (front : Choreo .oracle (.base bundle) D Unit Unit X p)
    (phase : PhaseMap p) (rest : X → Batches D) (d : bundle.Data)
    (next : ∀ tr, let r := (front.eval d tr).2
      (rest r.1).Proves shape r.2 P) :
    (Batches.step front phase rest).Proves shape d P :=
  Batches.proves_step (M := fun _ => P)
    (Memory.Bytecode.HostComposition.SoundAt.direct fun _ h => h.2) next

private theorem sparse_run (d : bundle.Data) (count : ℕ) (u : Unit)
    (rest : SparseOutput Unit count → Batches bundle)
    (next : ∀ out, (rest out).Proves shape d P) :
    (Batches.applyBatch (sparseDraw Unit bundle count) u
      (fun _ => some (Ledger.bridgeId .sparsePrologue)) rest).Proves shape d P := by
  apply through
  intro tr
  cases count <;> exact next _

section Prefix

variable (s : IntegerStage) (earlier : s.Stage) (d : s.bundle.Data)

private theorem retained (source : PrimeSource)
    (tr : OracleTranscript (bitzFrontProtocolSpec source s.plan.system)) :
    ((s.modularPrefix source earlier).eval d tr).2.2 = d :=
  (frontContext_bitzFront_preserves _ (StageProof.context s) source earlier d tr).1

private theorem retained_ideal (interval : SamplingInterval)
    (tr : OracleTranscript (idealBitzFrontProtocolSpec interval s.plan.system)) :
    ((Choreo.liftContext (idealBitzFrontOn s.plan.system s.bundle s.bits interval)
      s.prefixLift earlier).eval d tr).2.2 = d :=
  (frontContext_idealBitzFront_preserves _ (StageProof.context s) interval earlier d tr).1

private theorem single_keeps (single : s.levels.nonterminalCount = 0)
    (input : s.Stage × BitQuery s.plan.system)
    (tr : OracleTranscript (logicalArgumentProtocolSpec s.levels s.sources)) :
    ((s.singleChecks single input).eval d tr).2.2 = d := by
  dsimp only [IntegerStage.singleChecks]
  rw [Choreo.eval_check, StageProof.keep_eval]
  rfl

private theorem multiple_keeps (input : s.Stage × BitQuery s.plan.system)
    (tr : OracleTranscript (configuredPayloadProtocolSpec s.levels s.sources)) :
    ((s.finishFront input).eval d tr).2.2.1 = d := by
  rw [← Generic.Transcript.append_split
    (auxiliaryProtocolSpec s.levels.Payload s.levels.payloadInterface)
    (fun _ => logicalArgumentProtocolSpec s.levels s.sources) tr]
  generalize Generic.Transcript.split _ _ tr = parts
  rcases parts with ⟨⟨payload, ⟨⟩⟩, rest⟩
  dsimp only [IntegerStage.finishFront]
  erw [Choreo.eval_bind]
  dsimp only [IntegerStage.openPartials]
  erw [Choreo.eval_check, StageProof.keep_eval]
  rfl

variable (pre : Choreo.OracleScript s.Stage s.bundle (s.Stage × BitQuery s.plan.system) s.bundle p)
  (keeps : ∀ tr, ((pre earlier).eval d tr).2.2 = d)

include keeps

private theorem single_run [Choreo.HasUniformChallenges p]
    (single : s.levels.nonterminalCount = 0)
    (phase : PhaseMap (s.singleProtocolSpec p))
    (next : s.Stage × s.Split → Batches s.bundle)
    (tail : ∀ out, (next out).Proves shape d P) :
    (Batches.step ((pre earlier).bind (s.singleChecks single)) phase next).Proves shape d P := by
  apply through
  intro tr
  rw [← Generic.Transcript.append_split p (fun _ => logicalArgumentProtocolSpec s.levels s.sources) tr]
  erw [Choreo.eval_bind]
  dsimp only
  erw [keeps]
  generalize input : ((pre earlier).eval d _).2.1 = arg
  have eq := single_keeps s d single arg
    (Generic.Transcript.split p (fun _ => logicalArgumentProtocolSpec s.levels s.sources) tr).2
  exact eq.symm ▸ tail _

private theorem multiple_run [Choreo.HasUniformChallenges p]
    (phase : PhaseMap (Integer.configuredProtocolSpec s.levels s.sources p))
    (next : s.Stage × s.Split → Batches s.extended)
    (tail : ∀ out payload, (next out).Proves shape (d, payload) P) :
    (Batches.step ((pre earlier).bind s.finishFront) phase next).Proves shape d P := by
  apply through
  intro tr
  rw [← Generic.Transcript.append_split p
    (fun _ => configuredPayloadProtocolSpec s.levels s.sources) tr]
  erw [Choreo.eval_bind]
  dsimp only
  erw [keeps]
  generalize input : ((pre earlier).eval d _).2.1 = arg
  let tr₂ := (Generic.Transcript.split p
    (fun _ => configuredPayloadProtocolSpec s.levels s.sources) tr).2
  have eq := multiple_keeps s d arg tr₂
  generalize hout : (s.finishFront arg).eval d tr₂ = out at eq ⊢
  rcases out with ⟨_, o, y, payload⟩
  change y = d at eq
  subst y
  exact tail _ _

end Prefix


variable (live : LivePlan inst)

set_option maxHeartbeats 650000 in
private theorem arithmetic_proves
    (single : live.front.levels.nonterminalCount = 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount → Batches (original shape))
    (multiple : live.front.levels.nonterminalCount ≠ 0 → (split : live.front.stage.Split) →
      SparseOutput Unit (live.front.stage.sparseShape split).drawCount →
        Batches live.front.stage.extended)
    (d : Witness shape)
    (one : ∀ h split prologue, (single h split prologue).Proves shape d P)
    (many : ∀ h split prologue payload, (multiple h split prologue).Proves shape (d, payload) P) :
    (live.arithmetic single multiple).Proves shape d P := by
  let s := live.front.stage
  have fixed := retained s () d (fixedSource live.plan.rank)
  have sampled := fun choice => retained_ideal s () d (idealInterval live.plan.rank choice)
  unfold arithmetic
  dsimp only
  split
  · rename_i terminal
    cases live.plan.prime with
    | fixed =>
      refine single_run s () d _ fixed terminal _ _ fun out => ?_
      exact sparse_run (bundle := s.bundle) d _ out.1 _ (one terminal out.2)
    | sampled choice =>
      refine single_run s () d _ (sampled choice) terminal _ _ fun out => ?_
      exact sparse_run (bundle := s.bundle) d _ out.1 _ (one terminal out.2)
  · rename_i nonterminal
    cases live.plan.prime with
    | fixed =>
      refine multiple_run s () d _ fixed _ _ fun out payload => ?_
      exact sparse_run (bundle := s.extended) (d, payload) _ out.1 _
        (fun prologue => many nonterminal out.2 prologue payload)
    | sampled choice =>
      refine multiple_run s () d _ (sampled choice) _ _ fun out payload => ?_
      exact sparse_run (bundle := s.extended) (d, payload) _ out.1 _
        (fun prologue => many nonterminal out.2 prologue payload)

/-- The high coordinates in the opening are exactly the point used for the pending partials. -/
private theorem pending_of_answers {logBits : ℕ} {levels : ExponentSchedule logBits}
    {payload : levels.Payload} {pending : PendingAuxiliary levels}
    (answers : let coordinates := List.ofFn pending.columns ++ List.ofFn pending.rows
      ∀ low, (partialSlot levels).I.answer (partialTable levels payload)
        (low, fun index => coordinates.getD (7 + index.val) 0) = pending.partials low) :
    pending.Holds payload := by
  let point : Fin levels.payloadVariables → F128 := fun index =>
    if hColumn : index.val < 8 then pending.columns ⟨index.val, hColumn⟩
    else if hRow : index.val - 8 < levels.payloadVariables - 8 then
      pending.rows ⟨index.val - 8, hRow⟩ else 0
  let actual := {pending with partials := levels.openingPartials payload point}
  have h : actual.Holds payload := rfl
  exact funext fun low => (answers low).symm.trans (partial_answers h low)

set_option maxHeartbeats 750000 in
/-- Soundness transfers through both prime samplers and both auxiliary payload schedules. -/
theorem front_proves (d : Witness shape)
    (outer : ∀ {bundle : OracleBundle} (read : bundle.Data → Witness shape)
      (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
      (prologue : SparseOutput Unit (live.front.stage.sparseShape split).drawCount)
      (opening : ∀ view : BridgeView bundle,
        HostOutput (outerShape view.logT) (live.members split prologue).shapes →
          LastOpening (committedTable view)) (x : bundle.Data),
      let view := live.bridge read
      read x = d → (extend x).1 = read x →
      (∀ result, AccessCorrect (opening view result)) →
      (∀ result, (opening view result).Holds x →
        ∀ pending, live.front.stage.pendingOpening (nativeShape := outerShape view.logT)
          split (live.members split prologue) result = some pending → pending.Holds (extend x).2) →
      (live.afterPrologue read extend split prologue opening).Proves shape x P) :
    live.batches.Proves shape d P := by
  unfold batches
  dsimp only
  refine live.arithmetic_proves _ _ d ?_ ?_
  · intro single split prologue
    refine outer (bundle := original shape) id (fun w => (w, fun _ => false))
      split prologue _ d rfl rfl ?_ ?_
    · intro _
      let view := live.bridge (bundle := original shape) id
      have matched := live.bridge_matches (bundle := original shape) id
      change (originalAccess (committedTable view)).Agrees
      have same := original_table (shape := shape) (committedTable view) rfl matched.sheets
        (fun data j z => congrArg boolField (matched.cells data j z))
      rw [same]
      exact original_agrees view.bytecode matched.native
    · intro result _ pending found
      let view := live.bridge (bundle := original shape) id
      have eq := auxiliary_host_endpoint live.front.stage split (d, fun _ => false)
        _ (live.members split prologue) (outerShape view.logT) result
        (members_represent live split prologue)
      cases found.symm.trans (eq.1.mpr single)
  · intro multiple split prologue payload
    refine outer (bundle := live.front.stage.extended) Prod.fst id split prologue _
      (d, payload) rfl rfl ?_ ?_
    · intro _
      exact extended_agrees live _
        (live.bridge_matches (bundle := live.front.stage.extended) Prod.fst)
    · intro result check pending found
      let view := live.bridge (bundle := live.front.stage.extended) Prod.fst
      have present := live.auxiliary_present multiple split prologue
        (nativeShape := outerShape view.logT) result
      have same := Option.some.inj (found.symm.trans
        (Option.some_get (Option.isSome_iff_exists.mpr present)).symm)
      subst pending
      exact pending_of_answers check.2

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
