import BinaryJoltQed.Piop.Composition.Defs.Script

/-!
# The script is the composed protocol

`binaryJolt` runs the batches of `afterCommit` through `Batches.run`, and `binaryJoltScript`
writes the same batches as `protocol` blocks. `Batches.Realizes` relates a list of batches to
a script that runs them in order, each possibly read in an equal window. Every realizing
script is the result of `Batches.run`, so the two protocols are the same term.

## Main definitions

* `Batches.Realizes` relates batches to a script that runs them in order.

## Main results

* `Batches.Realizes.run_eq`: a realizing script is `Batches.run` for every proof of `Follows`.
* `binaryJoltScript_eq`: `binaryJoltScript` is `binaryJolt`.
* `oracleReduction_binaryJoltScript`: both give the same honest prover and verifier.
* `oracleVerifier_binaryJoltScript_agrees`: the two oracle verifiers agree.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor

variable {shape : Spec.Shape}

namespace Batches

/-- A script runs the batches in order, read in windows fixed in advance. Each window
must equal the specification of the batches it replaces. -/
inductive Realizes : {bundle : OracleBundle} → {schedule : OracleProtocolSpec} →
    Batches bundle → Choreo .oracle (.base bundle) .empty Unit Unit Unit schedule → Prop where
  /-- The last batch is followed by discarding the oracle handles. -/
  | finish {bundle : OracleBundle} : Realizes (.finish (bundle := bundle)) (discard bundle ())
  /-- The script runs the batch, then a script for the remaining batches. -/
  | step {bundle next : OracleBundle} {Output : Type} {spec tail : OracleProtocolSpec}
      (batch : Choreo .oracle (.base bundle) next Unit Unit Output spec)
      (phases : PhaseMap spec) {rest : Output → Batches next}
      {script : Output → Choreo .oracle (.base next) .empty Unit Unit Unit tail}
      (later : ∀ output, Realizes (rest output) (script output)) :
      Realizes (.step batch phases rest) (batch.bind script)
  /-- The script may be read in an equal window. -/
  | recast {bundle : OracleBundle} {schedule schedule' : OracleProtocolSpec}
      {batches : Batches bundle}
      {script : Choreo .oracle (.base bundle) .empty Unit Unit Unit schedule}
      (same : schedule = schedule') (realizes : Realizes batches script) :
      Realizes batches (script.recast same)

namespace Realizes

/-- A batch read in its window realizes the step that runs the batch. -/
theorem stepRecast {bundle next : OracleBundle} {Output : Type}
    {spec spec' tail : OracleProtocolSpec}
    (batch : Choreo .oracle (.base bundle) next Unit Unit Output spec)
    (phases : PhaseMap spec) (same : spec = spec') {rest : Output → Batches next}
    {script : Output → Choreo .oracle (.base next) .empty Unit Unit Unit tail}
    (later : ∀ output, Realizes (rest output) (script output)) :
    Realizes (.step batch phases rest) ((batch.recast same).bind script) := by
  rw [Choreo.bind_recast]
  exact .recast _ (.step batch phases later)

/-- `Batches.run` chooses the tail windows by `Classical.choose`. The script it realizes
does not depend on that choice. -/
private theorem run_heq {bundle : OracleBundle} {batches : Batches bundle}
    {tail tail' : OracleProtocolSpec}
    {script : Choreo .oracle (.base bundle) .empty Unit Unit Unit tail'} (same : tail = tail')
    (agree : ∀ follows, batches.run tail' follows = script) (follows : batches.Follows tail) :
    HEq (batches.run tail follows) script := by
  subst same
  exact heq_of_eq (agree follows)

/-- A cast along an equation of specifications changes only the type. -/
private theorem cast_heq {bundle : OracleBundle} {schedule schedule' : OracleProtocolSpec}
    (same : schedule = schedule')
    (script : Choreo .oracle (.base bundle) .empty Unit Unit Unit schedule) :
    HEq (same ▸ script : Choreo .oracle (.base bundle) .empty Unit Unit Unit schedule') script := by
  subst same
  rfl

/-- A realizing script is the result of `Batches.run`, for every proof of `Follows`. -/
theorem run_eq {bundle : OracleBundle} {schedule : OracleProtocolSpec} {batches : Batches bundle}
    {script : Choreo .oracle (.base bundle) .empty Unit Unit Unit schedule}
    (realizes : Realizes batches script) (follows : batches.Follows schedule) :
    batches.run schedule follows = script := by
  induction realizes with
  | finish => rfl
  | step batch phases later agree =>
    apply eq_of_heq
    simp only [Batches.run]
    refine (cast_heq _ _).trans ?_
    exact Choreo.bind_heq batch _ _ follows.choose_spec.1.symm fun same output =>
      run_heq same (agree output) _
  | recast same realizes agree =>
    subst same
    exact agree follows

end Realizes

end Batches

/-- The last opening checks the claims of the cycle reduction, then discards the handles. -/
theorem LastOpening.script_realizes {admitted : Verifier.Admitted} {bundle : OracleBundle}
    {view : Reduce.Cycles.TableView admitted bundle} (shape : Reduce.Cycles.BatchShape admitted)
    (output : Reduce.Cycles.CyclesOutput view shape) (opening : LastOpening view) :
    (opening.run shape output).Realizes (opening.script shape output) := by
  cases opening <;> exact .step _ _ fun _ => .finish

/-- The empty-census script runs the batches of `emptyBatches`. -/
theorem NoRecords.script_realizes (inst : Spec.Instance shape)
    (mask : shape.configuration.mask = 3) :
    (emptyBatches inst mask).Realizes (NoRecords.script inst mask ()) :=
  .step _ _ fun _ => .step _ _ fun _ => .step _ _ fun _ => .step _ _ fun _ =>
    .step _ _ fun _ => .step _ _ fun _ => .step _ _ fun _ => .step _ _ fun _ =>
      .stepRecast _ _ _ fun _ => .stepRecast _ _ _ fun _ =>
        .recast _ (LastOpening.script_realizes _ _ _)

/-- The registered batches run as `Registration.script`. -/
theorem Registration.script_realizes {inst : Spec.Instance shape} {bundle : OracleBundle}
    (live : LivePlan inst) (reg : Registration inst bundle) :
    (live.registered reg.view reg.placement reg.certificate reg.reads reg.endpoints reg.input
      reg.opening).Realizes (reg.script live ()) :=
  .step _ _ fun _ => .step _ _ fun _ => .step _ _ fun _ => .stepRecast _ _ _ fun _ =>
    .step _ _ fun _ => .step _ _ fun _ => .stepRecast _ _ _ fun _ => .stepRecast _ _ _ fun _ =>
      .recast _ (LastOpening.script_realizes _ _ _)

namespace LivePlan

variable {inst : Spec.Instance shape} (live : LivePlan inst)

/-- The batches after the sparse draw run as `LivePlan.outerAndRegistered`. -/
theorem outerAndRegistered_realizes {bundle : OracleBundle} (read : bundle.Data → Witness shape)
    (extend : bundle.Data → live.front.stage.extended.Data) (split : live.front.stage.Split)
    (opening : ∀ prologue : Integer.Records.SparseOutput Unit
        (live.front.stage.sparseShape split).drawCount,
      ∀ view : Integer.Bridge.BridgeView bundle,
        Hosted.HostOutput (outerShape view.logT) (live.members split prologue).shapes →
          LastOpening (Integer.Bridge.committedTable view))
    (auxiliary : Bool)
    (branch : ∀ prologue view result, (opening prologue view result).hasAuxiliary = auxiliary)
    (prologue : Integer.Records.SparseOutput Unit (live.front.stage.sparseShape split).drawCount) :
    (live.afterPrologue read extend split prologue (opening prologue)).Realizes
      (live.outerAndRegistered read extend split opening auxiliary branch prologue) := by
  refine .stepRecast _ _ _ fun result => ?_
  dsimp only [registeredScript]
  refine .recast _ ?_
  have realizes := Registration.script_realizes live (live.registration (live.bridge read)
    (live.bridge_matches read) (live.bridgeCertificate read) split prologue (opening prologue)
    result)
  dsimp only [LivePlan.registration, LivePlan.bridgeCertificate] at realizes ⊢
  exact realizes

/-- The live batches run as `LivePlan.script`, for both level counts and both prime
sources. -/
theorem script_realizes : live.batches.Realizes live.script := by
  unfold batches arithmetic script
  by_cases single : live.front.levels.nonterminalCount = 0
  · simp only [dite_eq_left single]
    refine .recast _ ?_
    unfold singleLevel singleLevelFront
    dsimp only
    split <;> split
    · refine .stepRecast _ _ _ fun front => .stepRecast _ _ _ fun prologue => ?_
      have realizes := live.outerAndRegistered_realizes id
        (fun sheets => (sheets, fun _ => false)) front.2
        (live.originalOpening front.2) false (fun _ _ _ => rfl) prologue
      exact realizes
    · rename_i fixed _ sampled
      cases fixed.symm.trans sampled
    · rename_i sampled fixed
      cases fixed.symm.trans sampled
    · rename_i first _ second
      cases first.symm.trans second
      refine .stepRecast _ _ _ fun front => .stepRecast _ _ _ fun prologue => ?_
      have realizes := live.outerAndRegistered_realizes id
        (fun sheets => (sheets, fun _ => false)) front.2
        (live.originalOpening front.2) false (fun _ _ _ => rfl) prologue
      exact realizes
  · simp only [dite_eq_right single]
    refine .recast _ ?_
    unfold multipleLevels multilevelFront
    dsimp only
    split <;> split
    · refine .stepRecast _ _ _ fun front => .stepRecast _ _ _ fun prologue => ?_
      have realizes := live.outerAndRegistered_realizes Prod.fst id front.2
        (live.auxiliaryOpening single front.2) true (fun _ _ _ => rfl) prologue
      exact realizes
    · rename_i fixed _ sampled
      cases fixed.symm.trans sampled
    · rename_i sampled fixed
      cases fixed.symm.trans sampled
    · rename_i first _ second
      cases first.symm.trans second
      refine .stepRecast _ _ _ fun front => .stepRecast _ _ _ fun prologue => ?_
      have realizes := live.outerAndRegistered_realizes Prod.fst id front.2
        (live.auxiliaryOpening single front.2) true (fun _ _ _ => rfl) prologue
      exact realizes

end LivePlan

/-- The batches after the commitment run as `afterCommitScript`. -/
theorem afterCommitScript_realizes (inst : Spec.Instance shape)
    (mask : shape.configuration.mask = 3) :
    (afterCommit inst mask).Realizes (afterCommitScript inst mask) := by
  unfold afterCommit afterCommitScript
  split <;> split
  · exact .recast _ (NoRecords.script_realizes inst mask)
  · rename_i absent _ present
    cases absent.symm.trans present
  · rename_i _ present absent
    cases absent.symm.trans present
  · rename_i plan selected other present
    obtain rfl := Option.some.inj (selected.symm.trans present)
    exact .recast _ (livePlan inst mask plan selected).script_realizes

/-- **The script is the composed protocol.** `binaryJoltScript` and `binaryJolt` are the same
term, so they have the same honest prover and the same oracle verifier. -/
theorem binaryJoltScript_eq (mask : shape.configuration.mask = 3) :
    binaryJoltScript shape mask = binaryJolt shape mask := by
  funext inst
  unfold binaryJoltScript binaryJolt remaining
  congr 1
  funext inst
  rw [(afterCommitScript_realizes inst mask).run_eq (afterCommit_follows inst mask)]

/-- The oracle reduction of the script is `binaryJoltReduction`, with the same honest prover
and the same verifier. -/
theorem oracleReduction_binaryJoltScript (mask : shape.configuration.mask = 3) :
    Choreo.oracleReduction (binaryJoltScript shape mask) = binaryJoltReduction shape mask := by
  rw [binaryJoltScript_eq]
  rfl

/-- **The verifier of the script agrees with the verifier of `binaryJolt`.** On every input,
witness and transcript, both reject, or both accept with the same output. Soundness
statements for `binaryJolt` therefore hold for the script
(`OracleVerifier.Agrees.rbrSoundnessUsing_iff`). -/
theorem oracleVerifier_binaryJoltScript_agrees (mask : shape.configuration.mask = 3) :
    (Choreo.oracleVerifier (binaryJoltScript shape mask)).Agrees
      (Choreo.oracleVerifier (binaryJolt shape mask)) := by
  rw [binaryJoltScript_eq]
  intro statement data transcript
  rfl

end BinaryJoltQed.Piop.Composition
