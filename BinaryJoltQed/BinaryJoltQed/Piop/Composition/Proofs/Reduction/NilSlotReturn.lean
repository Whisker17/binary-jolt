import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.OuterSupport
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CompressedBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryCarry
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PaddedCycles
import BinaryJoltQed.Piop.Hosted.Proofs.Statements

/-!
# Native slots through the original opening without reservations

Zero physical capacities remove both registrations. The slot check still runs
and its five folds are the claims of the cycle batch. At the empty read plan
the seven native values suffice for the read output. Value and bytecode recover
those values and the implication from the read input to the cycle openings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Spec.Epoch1 (Shape Instance PlacedHeader)
open Memory Router.Cycles Integer.Bridge
open Router.Slots (Checked Errors)
open Reduce.Ports (occupiedFamilies)
open Memory.Bytecode.HostComposition (errors)
open Commitment (reader)
open AdmittedShape (Auxiliary)
open ResumeCycles (localTail)
open GroupedSlots (absentSelections)
open private MemoryCarry.Finish MemoryCarry.value_step from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryCarry
open private checked_members checked_step carry_checked uniform_tree from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
open private live_cycle from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PaddedCycles
open private Native.reported_folds from BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReverseJoin
open private OuterSupport.projected from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.OuterSupport
open private EpochReadChecked.mapped from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EpochReadChecked
open private Configured.LinkProof.native_keeps from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Link.Slots
open private cycle_data from BinaryJoltQed.Piop.Composition.Proofs.Reduction.CheckedOuter

namespace NativeSlotReturn

section Memory

variable {a : Admitted} {f : PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    (p : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (y : CycleResult p.host p.source.links (Original.placement f a ht hr hw))
    (d : f.Sheets)

/-- The empty plan has no endpoint vector or comparison targets. The
native values must still refer to the bit point of the returned statement. -/
private theorem nil_values (c : Read.ReadConfig) (B : OracleBundle)
    (bits : B.Data → Read.ReadBits c) (ports : Read.PortPlan) (empty : ports = [])
    (hooks : Read.PortHooks c B ports) (u : Read.ConfiguredOutput c ports) (data : B.Data) :
    let r := Read.ConfiguredOutput.native ports u
    r.values = Read.portTrueValues c hooks (bits data) data r.p r.γp r.aRam r.r₄ →
      (u, data) ∈ Read.configuredOutputLanguage c B bits ports hooks := by
  subst ports
  exact fun h => h

private theorem finish : MemoryCarry.Finish p y d True := by
  unfold MemoryCarry.Finish
  intro m tail
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  exact Checked.weaken (BytecodeFinish.checked_bytecode_finish p.source y m p.absent d)
    (fun root => ⟨root, trivial⟩) (fun _ _ h => h)

set_option maxHeartbeats 800000 in
private theorem of_returns (empty : occupiedFamilies (portGeometry f) = [])
    (valid : BadCycle.Valid (Original.placement f a ht hr hw) d)
    (bases : ∀ x, BasePoint f ((Original.placement f a ht hr hw).bit d) x) :
    MemoryCarry.AtReturns p y d True True (LivePost p.source y d) := by
  have entries : p.host.registered.crossings = [] :=
    List.map_eq_nil_iff.mp (p.source.layout.1.trans empty)
  have route : Route p.source d := by
    intro c hc
    rw [entries] at hc
    cases hc
  unfold MemoryCarry.AtReturns
  intro g rp src hooks reads target v trRead trValue rd r values m
    _readOk _stable _point _valueOk _record _same before kept _
  exact ⟨trivial, live_post_of_returns p y d trRead trValue route valid bases before kept⟩

set_option maxHeartbeats 1200000 in
/-- The actual read, value, bytecode and opening tail protects the configured
read input and the cycle claims together. No crossing keys or lane identities
are needed to establish read disjointness for this plan.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem checked_memory (empty : occupiedFamilies (portGeometry f) = []) :
    MemoryCarry.Protects p y d (MemoryCarry.ReadTruth p y d ∧ LivePost p.source y d) := by
  unfold MemoryCarry.Protects
  intro rest h
  let _ : Choreo.HasUniformChallenges (MemoryCarry.moves p).spec :=
    ⟨(MemoryCarry.moves p).uniform⟩
  let tail := BytecodeFinish.schedule p.source
  let _ : Choreo.HasUniformChallenges tail.spec := ⟨tail.uniform⟩
  let g := portGeometry f
  let rp := readPlan g
  let ports := rp.toPortPlan
  let c := readConfig p.program
  let src := (Crossings.fromRouter y.after).sources p.source.records
  let hooks := readHooks (geometry := g) p.program src
  let reads := y.reads p.program
  let target := slotTarget g y.fields
  let read := Read.Epoch1.readProtocol c (Original.bundle f) p.source.trace rp hooks
    (reads.toInput, target)
  let v := valueView (geometry := g) p.program (Original.table f a) src reads
  let attach := fun (u : Read.ConfiguredOutput c ports)
      (values : Value.ValueClaims (valueTables (geometry := g) p.program (Original.table f a)
        src)) =>
    (⟨reads, target, slotTarget_present g y.fields, u, values⟩ :
      MemoryClaims (geometry := g) p.program (Original.table f a) src)
  let value := fun u : Read.ConfiguredOutput c ports =>
    Batches.applyBatch (Value.recordProtocol _ v) (Read.ConfiguredOutput.native ports u)
      (PhaseMap.hosted .memoryValue 2)
      (fun z => BytecodeFinish.batches p.source y (attach u z.2) p.absent)
  let q := FreeM.append (Value.valueEvaluationProtocolSpec a.logT (Read.writerCount ports))
    fun _ => tail.spec
  have runs : ∀ u, (value u).Follows q := fun u =>
    ⟨tail.spec, rfl, fun z => BytecodeFinish.follows p.source y (attach u z.2) p.absent⟩
  have nilPlan : rp = [] := by
    change readPlan (portGeometry f) = []
    rw [readPlan, empty, List.map_nil]
  have nilPorts : ports = [] := congrArg Read.Epoch1.ReadPlan.toPortPlan nilPlan
  have carry : Read.CarriesThroughRounds (fun _ => True) :=
    ⟨fun _ _ _ => trivial, fun _ bad => (bad trivial).elim⟩
  have first := EpochReadChecked.checked_read c (Original.bundle f) p.source.trace rp
    hooks reads.toInput target d carry
  let later := errors (Value.valueEvaluationRoundError a.logT (Read.writerCount ports))
    (BytecodeFinish.combinedErrors p.source)
  let recover := MemoryCarry.ReadTruth p y d → LivePost p.source y d
  refine Checked.weaken (checked_step (q := q) (schedule := (MemoryCarry.moves p).spec)
    read (PhaseMap.hosted .memoryRead 3) value runs h d
    (err := Read.configuredRoundError ports a.logKRam a.logT) later (MemoryCarry.cost p)
    (fun _ => rfl) (carry_checked first recover) ?_) ?_ (fun _ _ ok => ok)
  · intro tr rd passed
    have stable : rd.2.2 = d := EpochReadChecked.read_stable c (Original.bundle f)
      p.source.trace rp hooks reads.toInput target d tr
    have point : (Read.ConfiguredOutput.native ports rd.2.1).p = reads.toInput.p :=
      readProtocol_point c (Original.bundle f) p.source.trace rp hooks (reads.toInput, target) d tr
    have valid : BadCycle.Valid (Original.placement f a ht hr hw) d := by
      intro family hf
      change family ∈ occupiedFamilies (portGeometry f) at hf
      rw [empty] at hf
      cases hf
    have bases : ∀ x, BasePoint f ((Original.placement f a ht hr hw).bit d) x := by
      intro x family hf
      rw [empty] at hf
      cases hf
    refine Checked.weaken (MemoryCarry.value_step p y d valid bases (finish p y d)
      (of_returns p y d empty valid bases) tr passed (runs rd.2.1)) ?_ (fun _ _ ok => ok)
    rintro ⟨values, _, _, fixed⟩
    refine ⟨⟨stable, nil_values c (Original.bundle f) p.source.trace ports nilPorts hooks
      rd.2.1 d ?_, trivial⟩, fixed⟩
    rw [point]
    exact values
  · rintro ⟨⟨input, _⟩, lift⟩
    exact ⟨input, lift input⟩

end Memory

section Cycles

variable {a : Admitted} {f : PlacedHeader}
    {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam} {hw : f.widths = a.widths}
    (p : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))

/-- Read the five sums at the statement that actually entered the batch. -/
private theorem folds (stmt : p.host.Statement) (d : f.Sheets)
    (input : (stmt, d) ∈ configuredInputLanguage p.host.phase
      p.source.checkedBatch.toNativeConfiguration none) :
    (Join.slotOutput (domain := ⟨a.logT⟩) (exit := p.host.exit)
      p.registered.gathers stmt, d) ∈ Router.Slots.outputLanguage p.source.routing := by
  obtain ⟨linked, same, members, _⟩ := checked_members p.source stmt d input
  have reported := Native.reported_folds p linked d members
  rw [same] at reported
  exact reported

set_option maxHeartbeats 1200000 in
private theorem staged (stmt : p.host.Statement) (d : f.Sheets)
    (empty : occupiedFamilies (portGeometry f) = [])
    {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (runs : (p.source.noIntegerScript p.absent (Original.access f a) stmt).Follows q)
    (linkError : ℝ≥0∞) (cost : Errors q)
    (prices : ∀ e : q = FreeM.append p.source.checkedSpec (fun _ => (MemoryCarry.moves p).spec),
      (e ▸ cost : Errors (FreeM.append p.source.checkedSpec fun _ => (MemoryCarry.moves p).spec)) =
        errors (cycleWeightError p.source linkError) (MemoryCarry.cost p))
    (terminal : (p.source.checkedBatch.batch.withHosted a none).TerminalAgrees)
    (links : LinkPhaseSound linkError p.host.phase p.source.checkedBatch.toNativeConfiguration none) :
    Checked ((p.source.noIntegerScript p.absent (Original.access f a) stmt).run q runs) d
      ((stmt, d) ∈ configuredInputLanguage p.host.phase
        p.source.checkedBatch.toNativeConfiguration none ∧
       (Join.slotOutput (domain := ⟨a.logT⟩) (exit := p.host.exit)
         p.registered.gathers stmt, d) ∈ Router.Slots.outputLanguage p.source.routing)
      (fun _ _ => True) cost := by
  let _ : Choreo.HasUniformChallenges (MemoryCarry.moves p).spec :=
    ⟨(MemoryCarry.moves p).uniform⟩
  let rest := withoutInteger p.source p.absent (Original.access f a)
  have cycle := live_cycle p.source stmt d linkError terminal links
  refine Checked.weaken (checked_step (q := (MemoryCarry.moves p).spec) (schedule := q)
    (p.source.run stmt) p.source.checkedPhases rest (MemoryCarry.follows p) runs d
    (mid := LivePost p.source) (err := cycleWeightError p.source linkError)
    (MemoryCarry.cost p) cost prices cycle ?_) (fun input => ⟨input, folds p stmt d input⟩)
      (fun _ _ ok => ok)
  intro tr r _passed
  have kept : r.2.2 = d := cycle_data p.source stmt d tr
  rw [kept]
  exact Checked.weaken (checked_memory p r.2.1 d empty (MemoryCarry.follows p r.2.1))
    And.right (fun _ _ ok => ok)

end Cycles

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Straddle.Family → ℕ → ℕ) (l : i.frame.ranks .load = 0)
    (st : i.frame.ranks .store = 0)

include l st in
private theorem no_families : occupiedFamilies (portGeometry i.frame) = [] := by
  unfold occupiedFamilies
  refine List.filter_eq_nil_iff.mpr fun family _ => ?_
  cases family with
  | load => simp [portGeometry, l]
  | store => simp [portGeometry, st]

set_option maxHeartbeats 1200000 in
/-- Every native return can be used as the cycle statement, even when the
slot checks failed. The checked root retains the full cycle input as well as
all five folds of that exact return. The rate starts at the cycle batch.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem checked_return (aux : Auxiliary) (d : i.frame.Sheets)
    (out : ResumeCycles.Result off i route (absentSelections i.frame l st)) :
    let xs := absentSelections i.frame l st
    let p := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
      (ResumeCycles.run off i route xs out) d
      ((stmt, d) ∈ configuredInputLanguage p.host.phase
        p.source.checkedBatch.toNativeConfiguration none ∧
       (out, d) ∈ Router.Slots.outputLanguage (ResumeCycles.routing i))
      (fun _ _ => True) (CompressedBudget.cycleRate i aux) := by
  intro xs p stmt
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  have keys := selected_keys (oracles := ResumeCycles.oracles i) (ResumeCycles.placement i)
    (reader i).program p.configuration p.scope p.absent route xs
  have links := p.key_link_sound (FitCycles.dimensions i aux p)
    (p.key_matching_bound (shape := AdmittedShape.replay i aux))
  exact staged p stmt d (no_families i l st) (q := (localTail i).spec)
    (ResumeCycles.follows off i route xs out)
    (Ledger.nodeError (Ledger.phaseLoss (AdmittedShape.replay i aux).linkGroups))
    (CompressedBudget.cycleRate i aux) (fun _ => CompressedBudget.staged i aux off route xs)
    keys.1 links

section Exchange

open Router.Slots.Virtual (configuredProtocolSpec configuredRoundError configured_rbr_sound)
open GroupedSlots (Gs slots wire_configured)

private theorem checked_align {B : OracleBundle} {r t : OracleProtocolSpec}
    [u : Choreo.HasUniformChallenges r] [v : Choreo.HasUniformChallenges t]
    (eq : r = t) (script : Script B .empty Unit t) (d : B.Data) (root : Prop)
    (rate : Errors t) (cert : Checked script d root (fun _ _ => True) rate) :
    Checked (GroupedSlots.align eq script) d root (fun _ _ => True)
      (BudgetSlots.along eq rate) := by
  subst t
  exact uniform_tree (u := v) (v := u) cert

private theorem nil_input {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (r : Router.Slots.NativeRouting domain B)
    (gs : List (Router.Slots.Virtual.RoutedGather B)) (empty : gs = []) :
    Router.Slots.Virtual.configuredInputLanguage r gs = Router.Slots.inputLanguage r := by
  subst gs
  rfl

set_option maxHeartbeats 800000 in
private theorem checked_neither {a : Admitted} {B : OracleBundle}
    {v : Reduce.Cycles.TableView a B} {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    (p : Placement v) (n : Memory.Bytecode.NativeConfiguration a) (c : Commitment.Closing p)
    (active : ∀ u ∈ c.first.provider, u.gathers ≠ [])
    (stop : Script B .empty Unit OracleProtocolSpec.done)
    (k : ∀ xs : Selections p.frame, SlotResult a p.frame (Gs p n c xs) → Script B .empty Unit q)
    (lo : p.frame.ranks .load = 0) (store : p.frame.ranks .store = 0)
    (d : B.Data) (later : Errors q)
    (sums : c.routing.SumsToClaim) (terminal : c.routing.FinalValueMatches) :
    let xs := absentSelections p.frame lo store
    let gs := Gs p n c xs
    let e := (families p.frame).exitShape
    gs = [] →
    (∀ out, Checked (k xs out) d
      ((out, d) ∈ Router.Slots.Virtual.configuredOutputLanguage c.routing e gs)
      (fun _ _ => True) later) →
    Checked (GroupedSlots.run p n c active stop k) d
      ((c.input, d) ∈ Router.Slots.inputLanguage c.routing) (fun _ _ => True)
      (BudgetSlots.along (wire_configured (q := q) p n c active lo store)
        (errors (p := configuredProtocolSpec e gs) (configuredRoundError e gs) later)) := by
  intro xs gs e empty next
  have first : Checked (slots p n c xs) d
      ((c.input, d) ∈ Router.Slots.inputLanguage c.routing)
      (fun out data => (out, data) ∈ Router.Slots.Virtual.configuredOutputLanguage c.routing e gs)
      (configuredRoundError e gs) := by
    rw [← nil_input c.routing gs empty]
    exact Checked.of_sound (configured_rbr_sound ⟨a.logT⟩ B c.routing e gs sums terminal)
      id (fun _ h => h)
  rewrite [GroupedSlots.run, dite_eq_left lo, dite_eq_left store]
  refine checked_align (wire_configured (q := q) p n c active lo store)
    ((slots p n c xs).bind (k xs)) d _ _ ?_
  refine Checked.bind_evaluated (k := k xs) (cost := later) first ?_
  intro tr _passed
  rw [(GroupedSlots.slots_eval p n c xs d tr).1]
  exact next _

set_option maxHeartbeats 1200000 in
include l st in
/-- The actual exchange reduces the three outer factors on arbitrary original
sheets. Its only slot call uses the native tree, including the exit guard.
A failing prefix remains in the leaf predicate of the appended tree.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem checked_exchange (aux : Auxiliary) (input : RunSlots.Input i) (d : i.frame.Sheets) :
    @Checked (Original.bundle i.frame) .empty Unit (RunSlots.exchangeWire i)
      (@GroupedSlots.wireUniform i.frame (localTail i).spec ⟨(localTail i).uniform⟩)
      (RunSlots.exchange off i route input) d
      ((input, d) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i))
      (fun _ _ => True) (CompressedBudget.exchangeRate i aux) := by
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  let p := ResumeCycles.placement i
  let c := RunSlots.closing off i route input
  let xs := absentSelections i.frame l st
  let src := (ResumeCycles.plan off i route xs).source
  have empty : Gs p (reader i).program c xs = [] :=
    (GroupedSlots.bare_gathers p (reader i).program c l st).trans rfl
  rw [CompressedBudget.neither i aux off route input l st]
  refine checked_neither (q := (localTail i).spec) p (reader i).program c
    (GroupedSlots.active_of_absent p c (congrArg Option.isSome off)) (ResumeCycles.stop i)
    (ResumeCycles.run off i route) l st d (CompressedBudget.cycleRate i aux)
    (Native.placed_initial src) (Native.placed_terminal src) empty ?_
  intro out
  exact Checked.weaken (checked_return off i route l st aux d out) And.right (fun _ _ h => h)

end Exchange

section Transcript

open Router.Slots (routerSlotsProtocolSpec)
open Router.Slots.Virtual (nilProtocol nilProtocolSpec)

private structure Reports {B : OracleBundle} {X : Type} {q : OracleProtocolSpec}
    (call : Script B B X q) (post : X → Prop) : Prop where
  kept : ∀ (d : B.Data) (t : OracleTranscript q), post (call.eval d t).2.1

-- Eliminate the final identity bind while the native transcript is abstract.
private theorem bind_keeps {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {q : OracleProtocolSpec} (name : String) (flag : Bool)
    (first : Script B B (Router.Slots.Output domain) q)
    (input : Router.Slots.Input domain)
    (kept : ∀ d t, ∃ out : Router.Slots.Output domain, out.input = input ∧
      (first.eval d t).2 = (out, d)) :
    Reports (Choreo.check name flag (first.bind (fun out => Choreo.done out (OracleMap.id B))))
      (fun out => out.input = input) := by
  constructor
  intro d tr
  obtain ⟨body, ⟨⟩, rfl⟩ : ∃ (u : OracleTranscript q)
      (v : OracleTranscript OracleProtocolSpec.done),
      Generic.Transcript.append q (fun _ => OracleProtocolSpec.done)
        u v = tr := ⟨_, _, Generic.Transcript.append_split _ _ tr⟩
  obtain ⟨out, same, result⟩ := kept d body
  have full : first.eval d body = ((first.eval d body).1, out, d) := Prod.ext rfl result
  rw [Choreo.eval_check, Choreo.eval_bind, full]
  exact same

private theorem reports_nil {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (exit : VirtualOperands.ExitShape)
    (input : Router.Slots.Input domain) :
    Reports (nilProtocol domain routing exit input) (fun out => out.input = input) :=
  bind_keeps (q := routerSlotsProtocolSpec) "ProofShape: port exit without gathers"
    (decide (exit.memory = false)) (Router.Slots.nativeProtocol domain routing input)
    input (Configured.LinkProof.native_keeps routing input)

set_option maxRecDepth 32768 in
set_option maxHeartbeats 800000 in
private theorem nil_keeps {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    (routing : Router.Slots.NativeRouting domain B) (exit : VirtualOperands.ExitShape)
    (input : Router.Slots.Input domain) (d : B.Data) (tr : OracleTranscript nilProtocolSpec) :
    ((nilProtocol domain routing exit input).eval d tr).2.1.input = input := by
  exact (reports_nil routing exit input).kept d tr

set_option maxHeartbeats 800000 in
private theorem cycle_facts (aux : Auxiliary) (d : i.frame.Sheets)
    (out : ResumeCycles.Result off i route (absentSelections i.frame l st))
    (t : OracleTranscript (localTail i).spec) :
    let xs := absentSelections i.frame l st
    let plan := ResumeCycles.plan off i route xs
    let stmt := ResumeCycles.statement off i route xs out
    let rest := ResumeCycles.run off i route xs out
    plan.host.native.view stmt = Join.cycleInput (reader i).admitted out ∧
      plan.host.phase = none ∧ plan.host.families.crossingCount = 0 ∧
      (rest.eval d t).1.head? = some ⟨"ProofShape: pending split", true⟩ ∧
      @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
        rest d ((out, d) ∈ Router.Slots.outputLanguage (ResumeCycles.routing i))
        (fun _ _ => True) (CompressedBudget.cycleRate i aux) := by
  intro xs plan stmt rest
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  exact ⟨ResumeCycles.input_eq off i route xs out, rfl, rfl,
    RunSlots.counted_pending off i route xs out (Native.counted_nil out) d t,
    Checked.weaken (checked_return off i route l st aux d out) And.right (fun _ _ ok => ok)⟩

-- Pass the slot result to the continuation before projecting its fields.
private theorem posted {B : OracleBundle} {X : Type} {q : OracleProtocolSpec}
    (call : Script B B X q) (post : X → Prop) (h : Reports call post)
    (d : B.Data) (t : OracleTranscript q) (result : List Choreo.VerifierCheck × X × B.Data)
    (ev : call.eval d t = result) : post result.2.1 := by
  rw [← ev]
  exact h.kept d t

private theorem bind_result {B : OracleBundle} {X : Type} {q r : OracleProtocolSpec}
    (call : Script B B X q) (next : X → Script B .empty Unit r)
    (d : B.Data) (t : OracleTranscript q) (u : OracleTranscript r)
    (tr : OracleTranscript (FreeM.append q fun _ => r))
    (joined : Generic.Transcript.append q (fun _ => r) t u = tr)
    (result : List Choreo.VerifierCheck × X × B.Data) (ev : call.eval d t = result)
    (same : result.2.2 = d) :
    let last := (next result.2.1).eval d u
    (call.bind next).eval d tr = (result.1 ++ last.1, last.2) := by
  intro last
  have bind : (call.bind next).eval d (Generic.Transcript.append q (fun _ => r) t u) =
      ((call.eval d t).1 ++ ((next (call.eval d t).2.1).eval (call.eval d t).2.2 u).1,
        ((next (call.eval d t).2.1).eval (call.eval d t).2.2 u).2) :=
    Choreo.eval_bind call next d t u
  rewrite [joined, ev, same] at bind
  exact bind

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
private theorem evaluated_slot (aux : Auxiliary) (input : RunSlots.Input i) (d : i.frame.Sheets)
    (tr : OracleTranscript (RunSlots.exchangeWire i)) :
    let p := ResumeCycles.placement i
    let c := RunSlots.closing off i route input
    let xs := absentSelections i.frame l st
    let plan := ResumeCycles.plan off i route xs
    let wire := GroupedSlots.wire_configured (q := (localTail i).spec) p (reader i).program c
      (GroupedSlots.active_of_absent p c (congrArg Option.isSome off)) l st
    let parts := Generic.Transcript.split nilProtocolSpec (fun _ => (localTail i).spec)
      (GroupedSlots.pull wire tr)
    ∀ slot : List Choreo.VerifierCheck ×
        SlotResult (reader i).admitted p.frame (GroupedSlots.Gs p (reader i).program c xs) ×
        (Original.bundle i.frame).Data,
      (GroupedSlots.slots p (reader i).program c xs).eval d parts.1 = slot →
    let v : Router.Slots.Output ⟨(reader i).admitted.logT⟩ := slot.2.1
    let stmt := ResumeCycles.statement off i route xs slot.2.1
    let rest := ResumeCycles.run off i route xs slot.2.1
    let last := rest.eval d parts.2
    (RunSlots.exchange off i route input).eval d tr = (slot.1 ++ last.1, last.2) ∧
      slot.2.2 = d ∧ v.input = input ∧
      plan.host.native.view stmt = Join.cycleInput (reader i).admitted v ∧
      plan.host.phase = none ∧ plan.host.families.crossingCount = 0 ∧
      last.1.head? = some ⟨"ProofShape: pending split", true⟩ ∧
      @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
        rest d ((v, d) ∈ Router.Slots.outputLanguage (ResumeCycles.routing i))
        (fun _ _ => True) (CompressedBudget.cycleRate i aux) := by
  intro p c xs plan wire parts slot ev
  have same : slot.2.2 = d := by
    rewrite [← ev]
    exact (GroupedSlots.slots_eval p (reader i).program c xs d parts.1).1
  let call := GroupedSlots.slots p (reader i).program c xs
  intro v stmt rest last
  let post := fun x : Router.Slots.Output ⟨(reader i).admitted.logT⟩ => x.input = input
  have kept : Reports call post :=
    (show Reports (nilProtocol _ c.routing (families i.frame).exitShape input) post from
      ⟨nil_keeps c.routing (families i.frame).exitShape input⟩)
  refine ⟨?_, same, posted call post kept d parts.1 slot ev,
    cycle_facts off i route l st aux d slot.2.1 parts.2⟩
  have joined := Generic.Transcript.append_split nilProtocolSpec (fun _ => (localTail i).spec)
    (GroupedSlots.pull wire tr)
  exact (GroupedSlots.run_eval_neither p (reader i).program c
    (GroupedSlots.active_of_absent p c (congrArg Option.isSome off)) (ResumeCycles.stop i)
    (ResumeCycles.run off i route) l st d tr).trans
      (bind_result call (ResumeCycles.run off i route xs) d parts.1 parts.2
        (GroupedSlots.pull wire tr) joined slot ev same)

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
/-- Split the supplied transcript at the one nil slot call. No check is
assumed to pass. The cycle input retains the outer cycle point, the slot
point and the five folds in catalogue order, with neither link nor weight draw.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem exchange_eval (aux : Auxiliary) (input : RunSlots.Input i) (d : i.frame.Sheets)
    (tr : OracleTranscript (RunSlots.exchangeWire i)) :
    let p := ResumeCycles.placement i
    let c := RunSlots.closing off i route input
    let xs := absentSelections i.frame l st
    let plan := ResumeCycles.plan off i route xs
    let wire := GroupedSlots.wire_configured (q := (localTail i).spec) p (reader i).program c
      (GroupedSlots.active_of_absent p c (congrArg Option.isSome off)) l st
    let parts := Generic.Transcript.split nilProtocolSpec (fun _ => (localTail i).spec)
      (GroupedSlots.pull wire tr)
    let slot := (GroupedSlots.slots p (reader i).program c xs).eval d parts.1
    let v : Router.Slots.Output ⟨(reader i).admitted.logT⟩ := slot.2.1
    let stmt := ResumeCycles.statement off i route xs slot.2.1
    let rest := ResumeCycles.run off i route xs slot.2.1
    let last := rest.eval d parts.2
    (RunSlots.exchange off i route input).eval d tr = (slot.1 ++ last.1, last.2) ∧
      slot.2.2 = d ∧ v.input = input ∧
      plan.host.native.view stmt = Join.cycleInput (reader i).admitted v ∧
      plan.host.phase = none ∧ plan.host.families.crossingCount = 0 ∧
      last.1.head? = some ⟨"ProofShape: pending split", true⟩ ∧
      @Checked (Original.bundle i.frame) .empty Unit (localTail i).spec ⟨(localTail i).uniform⟩
        rest d ((v, d) ∈ Router.Slots.outputLanguage (ResumeCycles.routing i))
        (fun _ _ => True) (CompressedBudget.cycleRate i aux) := by
  exact evaluated_slot off i route l st aux input d tr _ rfl

end Transcript

section Outer

open Hosted Protocol
open Commitment (Bundle)

private theorem factors (d : (Bundle s).Data) (tau : Fin (6 + (reader i).admitted.logT) → F128)
    (result : HostOutput (outerShape (reader i).admitted.logT) [])
    (ok : (slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) result, d.2) ∈
      Router.Slots.inputLanguage (ResumeCycles.routing i)) :
    result.2.2.1 = (IndexedOuter.part i tau).values d
      (tailPoint (6 + (reader i).admitted.logT) result.1) := by
  let t := (reader i).admitted.logT
  let point := tailPoint (6 + t) result.1
  let input := slotInput (domain := ⟨t⟩) (shapes := []) result
  let fixed : Router.Slots.OuterPoint ⟨t⟩ := ⟨List.ofFn point, by simp [point]⟩
  have same : input.outerPoint = fixed := by
    apply Subtype.ext
    change List.ofFn (fun j : Fin 6 => point (Fin.castAdd t j)) ++
      List.ofFn (fun j => point (Fin.natAdd 6 j)) = _
    rewrite [← List.ofFn_fin_append, Fin.append_castAdd_natAdd]
    rfl
  change (result.2.2.1 0, result.2.2.1 1, result.2.2.1 2) =
    (ResumeCycles.routing i).factorTriple input.outerPoint d.2 at ok
  rw [same] at ok
  let values := (IndexedOuter.part i tau).values d point
  have triple : (result.2.2.1 0, result.2.2.1 1, result.2.2.1 2) =
      (values 0, values 1, values 2) := by
    refine ok.trans ?_
    exact congrArg (fun w : Fin 448 → Fin (2 ^ t) → F128 =>
      (Router.Slots.outerFactor fixed (Tables.laneA w),
        Router.Slots.outerFactor fixed (Tables.laneB Encoding.theta w),
        Router.Slots.outerFactor fixed (Tables.laneC Encoding.theta w)))
      (OuterSupport.projected i d).symm
  funext j
  fin_cases j
  · exact congrArg Prod.fst triple
  · exact congrArg (fun v => v.2.1) triple
  · exact congrArg (fun v => v.2.2) triple

set_option maxHeartbeats 800000 in
include l st in
/-- The precise child of the indexed outer bind protects its host output at
the reader's point. This holds on every outer transcript, including rejections.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
theorem checked_callback (aux : Auxiliary) (d : (Bundle s).Data)
    (tr : OracleTranscript (IndexedOuter.spec s)) :
    let out := (IndexedOuter.run off i).eval d tr
    let play := IndexedOuter.readerTranscript i tr
    let native := IndexedOuter.part i play.1
    let host := (hostProtocol native (shapes := []) noMembers ![0]).eval d play.2
    @Checked (Bundle s) .empty Unit (RunSlots.exchangeWire i)
      (@GroupedSlots.wireUniform i.frame (localTail i).spec ⟨(localTail i).uniform⟩)
      (OuterBind.callback i (RunSlots.exchange off i route) out.2.1) out.2.2
      (host.2 ∈ hostOutputLanguage native (shapes := []) noMembers)
      (fun _ _ => True) (CompressedBudget.exchangeRate i aux) := by
  intro out play native host
  let _ : Choreo.HasUniformChallenges (localTail i).spec := ⟨(localTail i).uniform⟩
  let input := slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) host.2.1
  have hand := OuterBind.handoff off i d tr
  have data : out.2.2 = d := hand.2.1
  have forward : OuterBind.forward i out.2.1 = input := hand.2.2
  rw [data, OuterBind.callback, forward]
  refine EpochReadChecked.mapped (Commitment.original s) ?_
  refine Checked.weaken (checked_exchange off i route l st aux input d.2) ?_ (fun _ _ ok => ok)
  intro ok
  have kept : host.2.2 = d := Reduce.Cycles.host_data native (ss := []) noMembers ![0] d play.2
  change (host.2.1, host.2.2) ∈ hostOutputLanguage native (shapes := []) noMembers
  rw [kept]
  exact ⟨factors i d play.1 host.2.1 ok, fun j => j.elim0,
    ((host_without_members_eq native noMembers).2 ![0] d play.2).2.2.1⟩

end Outer

end NativeSlotReturn

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
