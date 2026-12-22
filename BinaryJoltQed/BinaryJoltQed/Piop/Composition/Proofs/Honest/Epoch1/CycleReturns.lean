import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.CycleSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.MachineTail
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.ReadSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.ValueSupport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.DecisionTransfer

/-!
# Honest returns from the checked cycle batch

The transcript splits at the checked opening and again at the crossing draw.
The memory continuation uses the returned cells and the same original sheets.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CycleReturns

open Interactive Interaction OracleComp PFunctor Verifier Verifier.Transcript
open Router.Cycles Integer.Bridge CrossingRegistration
open Reduce.Cycles (TableView)
open Spec.Epoch1 (Shape Instance)
open Commitment (reader Bundle Committed)
open private PublicTransfer.verdict from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.DecisionTransfer
open private Native.coverage Native.counted_split from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
open private CrossingRegistration.RunSlots.cast_counted from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots

section Paths

variable {B : OracleBundle} {X Y : Type} {r t : OracleProtocolSpec}

/-- A segment of the transcript with its own supported claim and verdict. -/
def Seen (script : Script B B X r) (d : B.Data) (tr : OracleTranscript r) (x : X) : Prop :=
  ∃ obs ∈ support (script.jointRunAux () d true),
    obs.1 = tr ∧ obs.2.1.1 = (x, d) ∧ obs.2.2 = some obs.2.1.1

private def Pass (script : Script B B X r) (d : B.Data)
    (P : OracleTranscript r → X → Prop) : Prop :=
  ∀ obs ∈ support (script.jointRunAux () d true),
    obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1.2 = d ∧ P obs.1 obs.2.1.1.1

private theorem pass_eval {script : Script B B X r} {d : B.Data}
    {P : OracleTranscript r → X → Prop}
    (evals : ∀ tr, (∀ c ∈ (script.eval d tr).1, c.holds = true) ∧
      (script.eval d tr).2.2 = d ∧ P tr (script.eval d tr).2.1) :
    Pass script d P := by
  intro obs h
  obtain ⟨checks, kept, facts⟩ := evals obs.1
  have reported : obs.2.1.1 = (script.eval d obs.1).2 :=
    Choreo.jointRunAux_claim_eq_evalClaim script () d true obs h
  refine ⟨(PublicTransfer.verdict script () d obs h).mp checks, ?_⟩
  rw [reported]
  exact ⟨kept, facts⟩

private theorem pass_bind {first : Script B B X r} {next : X → Script B B Y t}
    {d : B.Data} {P : OracleTranscript r → X → Prop} {Q : OracleTranscript
      (FreeM.append r fun _ => t) → Y → Prop}
    (head : Pass first d P)
    (tail : ∀ tr x, Seen first d tr x → P tr x →
      Pass (next x) d (fun u y => Q (Generic.Transcript.append r (fun _ => t) tr u) y)) :
    Pass (first.bind next) d Q := by
  intro obs h
  obtain ⟨mid, hm, last, hl, rfl⟩ := (Choreo.mem_support_jointRunAux_bindPath_iff
    (p₂ := fun _ => t) first (fun _ => next) () d true obs).mp h
  obtain ⟨ok, kept, facts⟩ := head mid hm
  have unit : mid.2.1.2 = () := Subsingleton.elim _ _
  rw [unit, kept, ok, Option.isSome_some] at hl
  exact tail mid.1 mid.2.1.1.1 ⟨mid, hm, rfl, Prod.ext rfl kept, ok⟩ facts last hl

/-- A zero-width vector consumes no challenge. Otherwise the single challenge
is the whole vector, including the coefficients of idle reservations. -/
def coefficients : (n : ℕ) → OracleTranscript (drawSpec n) → Fin n → F128
  | 0, _ => Fin.elim0
  | _ + 1, tr => tr.1

private theorem vector_pass (B : OracleBundle) (n : ℕ) (d : B.Data) :
    Pass (drawVector B n ()) d (fun tr x => x = coefficients n tr) := by
  apply pass_eval
  cases n with
  | zero =>
    rintro ⟨⟩
    exact ⟨fun _ h => False.elim (List.not_mem_nil h), rfl, rfl⟩
  | succ n =>
    rintro ⟨_, ⟨⟩⟩
    exact ⟨fun _ h => False.elim (List.not_mem_nil h), rfl, rfl⟩

private theorem prepare_pass {T : Type} (B : OracleBundle)
    (prepare : List F128 → F128 → Option T) (n : Option ℕ) (empty : n = none) (d : B.Data) :
    Pass (bigintPrepare B prepare n ()) d (fun _ x => x = none) := by
  subst n
  apply pass_eval
  rintro ⟨⟩
  exact ⟨fun _ h => False.elim (List.not_mem_nil h), rfl, rfl⟩

private theorem products_pass (B : OracleBundle) (present : Bool)
    (count : ℕ → B.Data → F128) (ns : List ℕ) (empty : ns = []) (d : B.Data) :
    Pass (productRounds B present count 0 ns ()) d (fun _ x => ProductOutcome.counts x = []) := by
  subst ns
  apply pass_eval
  rintro ⟨⟩
  exact ⟨fun _ h => False.elim (List.not_mem_nil h), rfl, rfl⟩

end Paths

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {p : Placement v} {host : JoinHost a o}

/-- The actual draw after the cycle messages, followed by the unreserved
advice check. No product counts or bigint preparation intervene.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def After (output : host.Output) (tr : OracleTranscript host.afterBatchSpec)
    (post : host.AfterBatch) : Prop :=
  let n := host.families.crossingCount
  let tail : OracleProtocolSpec := FreeM.append (bigintSpec host.registered.bigintDrawCount) fun _ =>
    FreeM.append (productRoundsSpec host.productShape) fun _ => OracleProtocolSpec.done
  post.output = output ∧
    post.betas = coefficients n (Generic.Transcript.split (drawSpec n) (fun _ => tail) tr).1 ∧
    post.bigint = none ∧ ProductOutcome.counts post.outcome = [] ∧
    host.otherCounts output post.outcome = host.advice output

private theorem after_pass (plan : Native o p) (output : plan.host.Output) (d : o.bundle.Data) :
    Pass (plan.host.afterBatch output) d (After (host := plan.host) output) := by
  obtain ⟨products, big⟩ := plan.source.afterBatch_shape
  unfold JoinHost.afterBatch
  refine pass_bind (vector_pass o.bundle plan.host.families.crossingCount d) ?_
  intro draw betas _ picked
  refine pass_bind (prepare_pass o.bundle (plan.host.prepareBigint output) _ big d) ?_
  intro _ bigint _ empty
  refine pass_bind (products_pass o.bundle plan.host.advicePresent
    (fun index data => (plan.host.honestCounts output data).getD index 0) _ products d) ?_
  intro _ outcome _ counts
  apply pass_eval
  rintro ⟨⟩
  have covered := Native.coverage plan output outcome
  have pass : plan.host.registered.integer.isSome = true ∨
      plan.host.otherCounts output outcome = plan.host.advice output := Or.inr covered
  refine ⟨?_, rfl, rfl, ?_, empty, counts, covered⟩
  · intro c hc
    change c ∈ [(⟨"router.cycles: advice coverage without M", decide
      (plan.host.registered.integer.isSome = true ∨
        plan.host.otherCounts output outcome = plan.host.advice output)⟩ : Choreo.VerifierCheck)] at hc
    rw [List.mem_singleton.mp hc]
    exact decide_eq_true pass
  · erw [Generic.Transcript.split_append]
    exact picked

/-- Both supported segments belong to this transcript. The return carries
the very opening checked in the first segment and the vector from the second. -/
def Returned (plan : Native o p) (stmt : plan.host.Statement) (d : o.bundle.Data)
    (tr : OracleTranscript plan.source.checkedSpec)
    (y : CycleResult plan.host plan.source.links p) : Prop :=
  let first := plan.host.runSpec plan.source.checkedBatch
  let post := plan.host.afterBatchSpec
  ∃ (t : OracleTranscript first) (u : OracleTranscript post)
      (z : OracleTranscript OracleProtocolSpec.done),
    tr = Generic.Transcript.append first (fun _ => FreeM.append post fun _ => OracleProtocolSpec.done)
      t (Generic.Transcript.append post (fun _ => OracleProtocolSpec.done) u z) ∧
    Seen (plan.host.runWith plan.source.checkedBatch stmt) d t y.result ∧
    CycleSupport.Fields plan.source stmt d t y.result ∧
    Seen (plan.host.afterBatch y.after.output) d u y.after ∧
    After (host := plan.host) y.after.output u y.after

private theorem restore (output : host.Output) (post : host.AfterBatch)
    (same : post.output = output) : { post with output := output } = post := by
  subst output
  rfl

set_option maxHeartbeats 800000 in
private theorem run_pass (plan : Native o p) (stmt : plan.host.Statement) (d : o.bundle.Data)
    (checked : Pass (plan.host.runWith plan.source.checkedBatch stmt) d
      (CycleSupport.Fields plan.source stmt d)) :
    Pass (plan.source.run stmt) d (Returned plan stmt d) := by
  unfold CycleSource.run
  refine pass_bind checked ?_
  intro t result seen fields
  let output := (keyBatch plan.host plan.source.links).toBatch.result result
  refine pass_bind (after_pass plan output d) ?_
  intro u post drawn after
  apply pass_eval
  intro z
  refine ⟨fun _ h => False.elim (List.not_mem_nil h), rfl, t, u, z, rfl, seen, fields, ?_⟩
  change Seen (plan.host.afterBatch output) d u { post with output := output } ∧
    After (host := plan.host) output u { post with output := output }
  rw [restore (host := plan.host) output post after.1]
  exact ⟨drawn, after⟩

/-- The cycle coordinate, slot point and native opening used by the reads
all come from the checked result. With only a store registered, it receives
the first coefficient. -/
theorem openings (plan : Native o p) (stmt : plan.host.Statement) (d : o.bundle.Data)
    (tr : OracleTranscript plan.source.checkedSpec)
    (y : CycleResult plan.host plan.source.links p) (h : Returned plan stmt d tr y) :
    let out := y.after.output
    let inputs := plan.host.crossingInputs out y.after.betas
    out.linked.statement = stmt ∧
    plan.host.native.batch.outputSlotPoint (plan.host.nativeOut out) =
      (plan.host.native.view stmt).slotPoint ∧
    plan.host.cyclePoint out = out.point ∧
    out.nativeOpening = plan.host.native.batch.openingAt out.linked out.point d ∧
    inputs.map (fun c => c.crossing.family) = Reduce.Ports.occupiedFamilies (portGeometry p.frame) ∧
    inputs.map (fun c => (c.traceScale, c.pushedTrace)) =
      (List.ofFn y.after.betas).zip (plan.host.registered.crossingWeights (List.ofFn out.values)) ∧
    MachineTail.FourOpenings plan y d := by
  obtain ⟨_, _, _, _, _, fields, _⟩ := h
  obtain ⟨link, _, _, _, _, _, _, claims, _⟩ := fields
  have original : y.after.output.linked.statement = stmt := by
    rw [y.same]
    exact link
  have native : y.after.output.nativeOpening =
      plan.host.native.batch.openingAt y.after.output.linked y.after.output.point d := by
    rw [y.same]
    exact claims.1
  obtain ⟨slot, cycle, _⟩ := plan.source.output_points y.after.output
  rw [original] at slot
  exact ⟨original, slot, cycle, native, y.layout.1,
    (plan.host.crossingInputs_order y.after).2.1, MachineTail.four_of_native plan y d native⟩

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)
    (out : ResumeCycles.Result off i route xs)

/-- The hypotheses concern the slot return and the input before the link draws. -/
def Ready (d : i.frame.Sheets) : Prop :=
  let plan := ResumeCycles.plan off i route xs
  Native.Counted (domain := ⟨(reader i).admitted.logT⟩)
    (exit := (families i.frame).exitShape) (ResumeCycles.gathers off i route xs) out ∧
  (ResumeCycles.statement off i route xs out, d) ∈
    configuredInputLanguage plan.host.phase plan.source.checkedBatch.toNativeConfiguration none

set_option maxHeartbeats 800000 in
/-- For every crossing mask the pending split uses the counted, transported
slot return. The full checked script keeps its own evaluated claim and sheets.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::check_gathers` -/
theorem run_support (d : i.frame.Sheets) (ready : Ready off i route xs out d) :
    let plan := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    let script := plan.source.run stmt
    plan.host.registered.splits (plan.host.slots stmt) = true ∧
    ∀ obs ∈ support (script.jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 = (script.eval d obs.1).2 ∧
      obs.2.1.1.2 = d ∧ (∀ c ∈ (script.eval d obs.1).1, c.holds = true) ∧
      Returned plan stmt d obs.1 obs.2.1.1.1 := by
  intro plan stmt script
  have counted := CrossingRegistration.RunSlots.cast_counted (domain := ⟨(reader i).admitted.logT⟩)
    (ResumeCycles.exit_eq off i route xs).symm (ResumeCycles.gathers_eq off i route xs).symm
    (ResumeCycles.result_eq off i route xs) out ready.1
  refine ⟨Native.counted_split plan (cast (ResumeCycles.result_eq off i route xs) out) counted, ?_⟩
  have checked : Pass (plan.host.runWith plan.source.checkedBatch stmt) d
      (CycleSupport.Fields plan.source stmt d) := by
    intro obs h
    obtain ⟨ok, _, kept, _, fields⟩ :=
      CycleSupport.runWith_support off i route xs out d ready.1 ready.2 obs h
    exact ⟨ok, kept, fields⟩
  intro obs h
  obtain ⟨ok, kept, returned⟩ := run_pass plan stmt d checked obs h
  exact ⟨ok, Choreo.jointRunAux_claim_eq_evalClaim script () d true obs h, kept,
    Integer.StageProof.accepted_checks script d obs h ok, returned⟩

/-- The original sheets suffice for the configured read once both physical
capacities vanish. The four claims are projections of the supported opening.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
theorem read_of_committed (d : (Bundle s).Data) (absent : ∀ f, i.frame.ranks f = 0)
    (committed : Committed i d) (ready : Ready off i route xs out d.2) :
    let plan := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    let script := plan.source.run stmt
    ∀ obs ∈ support (script.jointRunAux () d.2 true),
      let y := obs.2.1.1.1
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 = (script.eval d.2 obs.1).2 ∧
      obs.2.1.1.2 = d.2 ∧ Returned plan stmt d.2 obs.1 y ∧
      MachineTail.FourOpenings plan y d.2 ∧ MachineTail.InputAt plan y d.2 := by
  intro plan stmt script obs possible y
  obtain ⟨ok, claim, kept, _, returned⟩ := (run_support off i route xs out d.2 ready).2 obs possible
  obtain ⟨_, _, _, _, _, _, four⟩ := openings plan stmt d.2 obs.1 y returned
  have input := (MachineTail.of_committed i d off absent committed route xs y).2.mpr four
  exact ⟨ok, claim, kept, returned, four, input⟩

/-- With either or both crossings reserved, the remaining work starts at
memory on this exact supported cycle result. -/
theorem complete_at (d : i.frame.Sheets) (ready : Ready off i route xs out d)
    (next :
      let plan := ResumeCycles.plan off i route xs
      let stmt := ResumeCycles.statement off i route xs out
      ∀ obs ∈ support ((plan.source.run stmt).jointRunAux () d true),
        let y := obs.2.1.1.1
        Returned plan stmt d obs.1 y → MachineTail.FourOpenings plan y d →
        (withoutInteger plan.source plan.absent
          (Original.access i.frame (reader i).admitted) y).CompleteAt d) :
    (ResumeCycles.batches off i route xs out).CompleteAt d := by
  unfold ResumeCycles.batches CycleSource.noIntegerScript CycleSource.staged Batches.applyBatch
  refine Batches.complete_step fun obs possible => ?_
  obtain ⟨ok, _, kept, _, returned⟩ := (run_support off i route xs out d ready).2 obs possible
  obtain ⟨_, _, _, _, _, _, four⟩ := openings (ResumeCycles.plan off i route xs)
    (ResumeCycles.statement off i route xs out) d obs.1 obs.2.1.1.1 returned
  refine ⟨ok, ?_⟩
  rw [kept]
  exact next obs possible returned four

/-- The joint bytecode host and its finish, on the reports of these memory
batches and the original column access. -/
def FromReports (d : i.frame.Sheets)
    (y : CycleResult (ResumeCycles.plan off i route xs).host
      (ResumeCycles.plan off i route xs).source.links (ResumeCycles.placement i)) : Prop :=
  let plan := ResumeCycles.plan off i route xs
  let source := plan.source
  ∀ m, ValueSupport.Reports source y d m →
    (source.withBytecode y m [] fun result =>
      source.finish y m result.address
        (fun present => False.elim (Bool.false_ne_true (plan.absent.symm.trans present)))
        result.ports.draws result.ports.point result.ports.fields
        (.original (Original.access i.frame (reader i).admitted))).CompleteAt d

set_option maxHeartbeats 800000 in
/-- For every mask the configured read input discharges both memory
steps. The remaining reports still carry every occupied port. -/
theorem complete_from_input (d : i.frame.Sheets) (ready : Ready off i route xs out d)
    (next :
      let plan := ResumeCycles.plan off i route xs
      let stmt := ResumeCycles.statement off i route xs out
      ∀ obs ∈ support ((plan.source.run stmt).jointRunAux () d true),
        let y := obs.2.1.1.1
        Returned plan stmt d obs.1 y → MachineTail.FourOpenings plan y d →
        MachineTail.InputAt plan y d ∧ FromReports off i route xs d y) :
    (ResumeCycles.batches off i route xs out).CompleteAt d := by
  refine complete_at off i route xs out d ready ?_
  intro plan _ obs possible y returned four
  obtain ⟨input, reports⟩ := next obs possible returned four
  let g := portGeometry i.frame
  have valid := (ReadSupport.configured_iff (readConfig plan.program) (Original.bundle i.frame)
    plan.source.trace (y.reads plan.program).toInput (slotTarget g y.fields)
    (readPlan g).toPortPlan (MachineTail.hooksAt plan y) d).mp input
  exact ValueSupport.complete_withoutInteger plan.source y d plan.absent
    (ReadSupport.cycle_read_honest plan.source y d valid) reports

/-- When both capacities are zero, discharge the read and value batches as
well. The residual obligation only concerns the joint host and final reduction
for reports on the same supported cycle path. -/
theorem complete_of_committed (d : (Bundle s).Data) (absent : ∀ f, i.frame.ranks f = 0)
    (committed : Committed i d) (ready : Ready off i route xs out d.2)
    (next :
      let plan := ResumeCycles.plan off i route xs
      let stmt := ResumeCycles.statement off i route xs out
      ∀ obs ∈ support ((plan.source.run stmt).jointRunAux () d.2 true),
        let y := obs.2.1.1.1
        Returned plan stmt d.2 obs.1 y → MachineTail.FourOpenings plan y d.2 →
        MachineTail.InputAt plan y d.2 → FromReports off i route xs d.2 y) :
    (ResumeCycles.batches off i route xs out).CompleteAt d.2 := by
  refine complete_from_input off i route xs out d.2 ready ?_
  intro _ _ obs possible y returned four
  have input := (MachineTail.of_committed i d off absent committed route xs y).2.mpr four
  exact ⟨input, next obs possible returned four input⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CycleReturns
