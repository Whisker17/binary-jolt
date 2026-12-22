import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchResult
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ChosenKeys
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots
import BinaryJoltQed.Piop.Integer.Proofs.Stage.Prefix

/-!
# Honest support through the checked cycle terminal

The selected slot output supplies the statement before any link draw. On each
supported transcript the link targets use that transcript's vector and the
original sheets. The core returns one point for the routers, the optional join
and the crossing keys. The crossing coefficients are drawn later.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CycleSupport

open Interactive Interaction OracleComp Verifier Verifier.Transcript
open Router.Cycles Integer.Bridge CrossingRegistration
open Reduce.Cycles (TableView)
open Spec.Epoch1 (Shape Instance)
open Commitment (reader)
open private key_fields from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BatchResult
open private Native.counted_split from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
open private CrossingRegistration.RunSlots.cast_counted from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.RunSlots

variable {a : Admitted} {o : ConfiguredOracles a} {v : TableView a o.bundle}
    {p : Placement v} {S : Type} {phase : Option LinkPhase}

private theorem attach_honest {load store : Bool} (base : NativeBatch a o S phase)
    (links : KeyLinks a o.bundle (LinkedStatement S phase) load store)
    (honest : base.toMemberBatch.HonestOpenings) :
    (attachKeyLinks base links).toMemberBatch.HonestOpenings := by
  intro linked point data
  exact ⟨honest linked point data, rfl⟩

/-- Each honest message satisfies the opening equations at every point.
The port vector is empty. The join, when present, uses the native slot and
cycle coordinates, and each key supplies its own cells and weights. -/
theorem honestOpenings (plan : Native o p) :
    (plan.source.checkedBatch.batch.withHosted a none).HonestOpenings := by
  have pair : plan.host.portPair.HonestOpenings := fun _ _ _ => ⟨rfl, rfl⟩
  change (keyBatch plan.host plan.source.links).batch.toMemberBatch.HonestOpenings
  unfold keyBatch
  split
  · exact attach_honest plan.host.gatherBatch plan.source.links
      (plan.host.gatherBatch_honestOpenings plan.source.contract pair)
  · exact attach_honest plan.host.portBatch plan.source.links
      (fun _ _ _ => ⟨rfl, rfl, rfl, rfl⟩)

section Checks

variable {A B C : OracleBundle} {X Y : Type} {r t : OracleProtocolSpec}

/-- Inclusion keeps the entire observation, including the incoming verdict's
effect on the verifier result. -/
private def Included (first second : Choreo .oracle (.base A) B Unit Unit X r) : Prop :=
  ∀ d ok obs, obs ∈ support (first.jointRunAux () d ok) →
    obs ∈ support (second.jointRunAux () d ok)

private theorem bind_included {first : Choreo .oracle (.base A) B Unit Unit X r}
    {left right : Choreo.OracleScript X B Y C t}
    (next : ∀ x, Included (left x) (right x)) :
    Included (first.bind left) (first.bind right) := by
  intro d ok obs h
  obtain ⟨mid, hm, last, hl, same⟩ := (Choreo.mem_support_jointRunAux_bindPath_iff
    (p₂ := fun _ => t) first (fun _ => left) () d ok obs).mp h
  apply (Choreo.mem_support_jointRunAux_bindPath_iff (p₂ := fun _ => t)
    first (fun _ => right) () d ok obs).mpr
  exact ⟨mid, hm, last, next mid.2.1.1.1 _ _ last hl, same⟩

private theorem core_included (batch : MemberBatch a B S) (lead : Fin batch.count) (x : S) :
    Included (checkedCore a batch lead true true x) (configuredCore a batch lead x) := by
  unfold checkedCore configuredCore
  apply bind_included
  intro claim
  apply bind_included
  rintro ⟨sum, weights, fixed⟩ d ok obs h
  simp only [Choreo.withInputOracles, Choreo.jointRunAux_send, Choreo.liftUnif_pure,
    pure_bind, decide_true] at h ⊢
  exact h

end Checks

/-- The actual draw and sent targets at the head of the transcript. With
no link phase there is no such challenge or message.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read` -/
def AtDraw {D : Type} (stmt : S) (d : D) (time count : ℕ) (opening : Type) :
    (ph : Option LinkPhase) → HonestLinkClaims S D ph →
      OracleTranscript (configuredProtocolSpec time ph count opening) → LinkData ph → Prop
  | none, _, _, _ => True
  | some ph, targets, tr, links =>
    let first := (Generic.Transcript.split (linkPhaseSpec ph)
      (fun _ => configuredCoreSpec time count opening) tr).1
    links = (first.1, first.2.1) ∧ first.2.1 = targets stmt first.1 d

/-- The linked input, including every initial sum and pending record target,
belongs to this statement and this transcript. -/
def Report (n : NativeConfiguration a o S phase) (stmt : S) (d : o.bundle.Data)
    (tr : OracleTranscript (configuredProtocolSpec a.logT phase n.batch.count n.batch.Opening))
    (result : n.batch.Out) : Prop :=
  (result, d) ∈ n.batch.outputClaims ∧
    ∃ (linked : LinkedStatement S phase) (point : Fin a.logT → F128) (opening : n.batch.Opening),
      linked.statement = stmt ∧
      AtDraw stmt d a.logT n.batch.count n.batch.Opening phase n.linkClaimsAt tr linked.links ∧
      (linked, d) ∈ configuredCoreInputLanguage n none ∧
      result = n.batch.output linked point opening

private theorem core_support (batch : MemberBatch a o.bundle S)
    (lead : Fin batch.count) (agree : batch.TerminalAgrees) (honest : batch.HonestOpenings)
    (x : S) (d : o.bundle.Data) (truth : (x, d) ∈ batch.inputLanguage) :
    ∀ obs ∈ support ((checkedCore a batch lead true true x).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1.2 = d ∧ (obs.2.1.1.1, d) ∈ batch.outputClaims ∧
        ∃ point opening, obs.2.1.1.1 = batch.output x point opening := by
  intro obs h
  let out : Set (batch.Out × o.bundle.Data) :=
    {q | q.2 = d ∧ (q.1, d) ∈ batch.outputClaims ∧
      ∃ point opening, q.1 = batch.output x point opening}
  have complete := Router.Cycles.Core.complete batch lead (fun y data => y = x ∧ data = d)
    agree honest out (by
      rintro y point opening data valid ⟨rfl, rfl⟩
      exact ⟨rfl, valid, point, opening, rfl⟩)
  exact complete (x, d) () ⟨truth, rfl, rfl⟩ obs (core_included batch lead x d true obs h)

/-- Both checks between the opening and the terminal are present. When the
link phase runs, split support before using the true input at its exact draw. -/
theorem checked_support (n : NativeConfiguration a o S phase)
    (agree : n.batch.toMemberBatch.TerminalAgrees)
    (honest : n.batch.toMemberBatch.HonestOpenings) (stmt : S) (d : o.bundle.Data)
    (truth : (stmt, d) ∈ configuredInputLanguage phase n none) :
    ∀ obs ∈ support ((checkedProtocol a true true phase n none stmt).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1.2 = d ∧ Report n stmt d obs.1 obs.2.1.1.1 := by
  cases phase with
  | none =>
    intro obs h
    obtain ⟨ok, kept, claims, point, opening, eq⟩ := core_support (o := o)
      n.batch.toMemberBatch (n.batch.firstRouter a none) agree honest stmt d truth.1 obs h
    exact ⟨ok, kept, claims, stmt, point, opening, rfl, trivial, truth, eq⟩
  | some ph =>
    intro obs h
    let core := checkedCore a n.batch.toMemberBatch (n.batch.firstRouter a none) true true
    obtain ⟨first, hf, last, hl, same⟩ := (Choreo.mem_support_jointRunAux_bindPath_iff
      (p₂ := fun _ => configuredCoreSpec a.logT n.batch.count n.batch.Opening)
      (Router.Cycles.linkPhase a ph n stmt) (fun _ => core) () d true obs).mp h
    simp only [Router.Cycles.linkPhase, Choreo.withInputOracles, Choreo.jointRunAux_challenge,
      Choreo.jointRunAux_send, Choreo.liftUnif_pure, Choreo.jointRunAux_finish,
      simulateQ_pure] at hf
    erw [support_bind] at hf
    obtain ⟨draws, _, sent⟩ := Set.mem_iUnion₂.mp hf
    erw [support_pure, Set.mem_singleton_iff] at sent
    subst first
    let linked : LinkedStatement S (some ph) := LinkedInput.mk stmt draws (n.linkClaimsAt stmt draws d)
    have input : (linked, d) ∈ configuredCoreInputLanguage n none := truth.2 draws
    obtain ⟨ok, kept, claims, point, opening, eq⟩ := core_support (o := o)
      n.batch.toMemberBatch (n.batch.firstRouter a none) agree honest linked d input.1 last hl
    subst obs
    refine ⟨ok, kept, claims, linked, point, opening, rfl, ?_, input, eq⟩
    simp only [AtDraw]
    erw [Generic.Transcript.split_append]
    exact ⟨rfl, rfl⟩

variable {host : JoinHost a o}

/-- The final return of `runWith` takes no further draw. -/
def bodyTranscript (b : host.Batch) (tr : OracleTranscript (host.runSpec b)) :=
  (Generic.Transcript.split
    (configuredProtocolSpec a.logT host.phase b.batch.count b.batch.Opening)
    (fun _ => OracleProtocolSpec.done) tr).1

private theorem batch_support (b : host.Batch) (stmt : host.Statement) (d : o.bundle.Data)
    (split : host.registered.splits (host.slots stmt) = true)
    (guards : host.registered.bigintFits = true ∧ host.membersOpen = true)
    (agree : b.batch.toMemberBatch.TerminalAgrees)
    (honest : b.batch.toMemberBatch.HonestOpenings)
    (truth : (stmt, d) ∈ configuredInputLanguage host.phase b.toNativeConfiguration none) :
    ∀ obs ∈ support ((host.runWith b stmt).jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1.2 = d ∧
      Report b.toNativeConfiguration stmt d (bodyTranscript b obs.1) obs.2.1.1.1 := by
  intro obs h
  simp only [JoinHost.runWith, Choreo.jointRunAux_check, split, decide_true,
    Bool.and_true, guards.1, guards.2] at h
  let body := checkedProtocol a true true host.phase b.toNativeConfiguration none stmt
  let finish : Choreo.OracleScript b.batch.Out o.bundle b.batch.Out o.bundle OracleProtocolSpec.done :=
    fun r => Choreo.done r (OracleMap.id o.bundle)
  obtain ⟨mid, hm, last, hl, same⟩ := (Choreo.mem_support_jointRunAux_bindPath_iff
    (p₂ := fun _ => OracleProtocolSpec.done) body (fun _ => finish) () d true obs).mp h
  obtain ⟨ok, kept, report⟩ :=
    checked_support b.toNativeConfiguration agree honest stmt d truth mid hm
  rw [ok, Option.isSome_some] at hl
  simp only [finish, Choreo.done, Choreo.jointRunAux_finish, mem_support_pure_iff] at hl
  subst last
  subst obs
  refine ⟨rfl, kept, ?_⟩
  unfold bodyTranscript
  erw [Generic.Transcript.split_append]
  exact report

/-- Fields read by the continuation from the returned value. The joined
values and key opening are evaluated at the very same cycle point.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def Fields (source : CycleSource host p) (stmt : host.Statement) (d : o.bundle.Data)
    (tr : OracleTranscript (host.runSpec source.checkedBatch))
    (r : (keyBatch host source.links).batch.Out) : Prop :=
  let k := keyBatch host source.links
  let out := k.joinOutput r
  out.linked.statement = stmt ∧
    AtDraw stmt d a.logT k.batch.count k.batch.Opening host.phase
      (source.honestClaims host.phase) (bodyTranscript source.checkedBatch tr) out.linked.links ∧
    (out.linked, d) ∈ configuredCoreInputLanguage source.checkedBatch.toNativeConfiguration none ∧
    (∃ opening, r = k.batch.output out.linked out.point opening) ∧
    k.batch.outputSlotPoint r = (host.native.view stmt).slotPoint ∧
    k.batch.outputCyclePoint r = out.point ∧ k.batch.outputLinks r = out.linked.links ∧
    (out, d) ∈ host.openingClaims ∧
    (host.registered.joins = true → ∀ j : Fin host.registered.outputCount,
      out.values j =
        (host.registered.honestOutputs d (host.bitPoint out) (host.cyclePoint out)).getD j 0) ∧
    k.crossing r = source.links.openingAt out.linked out.point d ∧
    source.pending (host.native.view stmt).slotPoint out.linked.links d ∧
    (r, d) ∈ configuredOutputLanguage source.checkedBatch.toNativeConfiguration none

private theorem fields_of_report (source : CycleSource host p) (stmt : host.Statement)
    (d : o.bundle.Data) (tr : OracleTranscript (host.runSpec source.checkedBatch))
    (r : (keyBatch host source.links).batch.Out)
    (report : Report source.checkedBatch.toNativeConfiguration stmt d
      (bodyTranscript source.checkedBatch tr) r) :
    Fields source stmt d tr r := by
  obtain ⟨claims, linked, point, opening, original, draw, input, built⟩ := report
  change r = (keyBatch host source.links).batch.output linked point opening at built
  subst r
  unfold Fields
  intro k out
  let result := k.batch.output linked point opening
  obtain ⟨link, cycle, slot, nativePoint, draws, valid⟩ :=
    key_fields (host := host) source.links linked point d opening
  have same : out.linked = linked := link
  obtain ⟨base, joined, keys⟩ := valid.mp claims
  obtain ⟨keepSlot, keepPoint, keepLinks⟩ := source.output_points out
  have held : k.batch.outputSlotPoint result = (host.native.view stmt).slotPoint :=
    slot.trans (keepSlot.trans (congrArg (fun x => (host.native.view x).slotPoint)
      ((congrArg LinkedStatement.statement link).trans original)))
  have fixed : k.batch.outputLinks result = out.linked.links := draws.trans keepLinks
  have pending : source.pending (host.native.view stmt).slotPoint out.linked.links d := by
    rw [same, ← original]
    exact input.2
  refine ⟨(congrArg LinkedStatement.statement link).trans original, ?_, ?_,
    ⟨opening, ?_⟩, held, nativePoint.trans keepPoint, fixed, base, joined, keys, pending,
    claims, ?_⟩
  · rw [same]
    exact draw
  · rw [same]
    exact input
  · exact congrArg₂ (fun l x => k.batch.output l x opening) link.symm cycle.symm
  · change source.pending (k.batch.outputSlotPoint result) (k.batch.outputLinks result) d
    rw [held, fixed]
    exact pending

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Straddle.Family → ℕ → ℕ) (xs : Selections i.frame)

/-- Start with the counted slot return and its true cycle input. The
pending split and both opening checks follow from this placement. Every
supported observation passes all checks and retains its own evaluated
claim and sheets, up to the boundary before the crossing coefficients.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::check_gathers`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem runWith_support (out : ResumeCycles.Result off i route xs) (d : i.frame.Sheets)
    (count : Native.Counted (domain := ⟨(reader i).admitted.logT⟩)
      (exit := (families i.frame).exitShape) (ResumeCycles.gathers off i route xs) out)
    (truth :
      let plan := ResumeCycles.plan off i route xs
      (ResumeCycles.statement off i route xs out, d) ∈
        configuredInputLanguage plan.host.phase plan.source.checkedBatch.toNativeConfiguration none) :
    let plan := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    let script := plan.host.runWith plan.source.checkedBatch stmt
    ∀ obs ∈ support (script.jointRunAux () d true),
      obs.2.2 = some obs.2.1.1 ∧ obs.2.1.1 = (script.eval d obs.1).2 ∧
      obs.2.1.1.2 = d ∧ (∀ c ∈ (script.eval d obs.1).1, c.holds = true) ∧
      Fields plan.source stmt d obs.1 obs.2.1.1.1 := by
  intro plan stmt script obs possible
  have counted := CrossingRegistration.RunSlots.cast_counted (domain := ⟨(reader i).admitted.logT⟩)
    (ResumeCycles.exit_eq off i route xs).symm (ResumeCycles.gathers_eq off i route xs).symm
    (ResumeCycles.result_eq off i route xs) out count
  have split : plan.host.registered.splits (plan.host.slots stmt) = true :=
    Native.counted_split plan (cast (ResumeCycles.result_eq off i route xs) out) counted
  have keys := selected_keys (oracles := ResumeCycles.oracles i) (ResumeCycles.placement i)
    (reader i).program (reader i).config plan.scope plan.absent route xs
  obtain ⟨accepted, kept, report⟩ := batch_support (host := plan.host)
    plan.source.checkedBatch stmt d split plan.opening_checks keys.1 (honestOpenings plan)
    truth obs possible
  exact ⟨accepted, Choreo.jointRunAux_claim_eq_evalClaim script () d true obs possible, kept,
    Integer.StageProof.accepted_checks script d obs possible accepted,
    fields_of_report plan.source stmt d obs.1 obs.2.1.1.1 report⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CycleSupport
