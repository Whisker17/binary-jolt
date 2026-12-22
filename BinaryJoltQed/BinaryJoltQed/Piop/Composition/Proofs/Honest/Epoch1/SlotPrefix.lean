import BinaryJoltQed.Piop.Composition.Proofs.Honest.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.AlignedSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.ExchangeSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.MachineRows
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.OuterSupport
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.SlotHandoff
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RoutedProver

/-!
# Honest support through the pending slot split

The outer observation fixes the exchange input. The exchange transcript
retains the registration draws and the slot transcript, including their
shared coordinates. The continuation starts on that slot return and keeps
the entire final outcome, even if a later check fails.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.SlotPrefix

open Interactive Interaction OracleComp PFunctor
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle Committed reader)
open CrossingRegistration
open UnreservedVerifier (Route Live)

variable {s : Shape} (off : s.placement.integer = none) (i : Instance s)
    (route : Route) (d : (Bundle s).Data)

/-- The two machine equations for the live key comparisons. If both live
ranges are empty, even an occupied family needs no such comparison. -/
def KeyFacts (i : Instance s) (d : (Bundle s).Data) : Prop :=
  (∀ f, (i.frame.census f).live = 0) ∨
  (Protocol.BytecodeRowSelected (reader i).admitted.widths (MachineRows.bits i d) ∧
    Constraints.Run.Epoch1.StraddleRecordsHold (reader i).program.configuration
      (reader i).admitted.widths (MachineRows.bits i d) (MachineRows.history i d)
      (reader i).program.pub)

/-- Both the original slot count and the split at the actual checked host.
The cycle input includes the phase for the selected crossing mask. -/
structure Ready (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs) : Prop where
  handoff : SlotHandoff.Handoff off i route xs d.2 out
  counted : Native.Counted (domain := ⟨(reader i).admitted.logT⟩)
    (exit := (families i.frame).exitShape) (ResumeCycles.gathers off i route xs) out
  split :
    let plan := ResumeCycles.plan off i route xs
    plan.host.registered.splits (plan.host.slots (ResumeCycles.statement off i route xs out)) = true
  cycle :
    let plan := ResumeCycles.plan off i route xs
    (ResumeCycles.statement off i route xs out, d.2) ∈ Router.Cycles.configuredInputLanguage
      plan.host.phase plan.source.checkedBatch.toNativeConfiguration none
  pointers : CrossingWeight.Route (ResumeCycles.plan off i route xs).source d.2
  routed : (ResumeCycles.plan off i route xs).source.routed d.2 = IndexedOuter.witness i d

/-- The complete prover return and optional verifier return after opening. -/
abbrev Result := ((Unit × OracleBundle.empty.Data) × Unit) × Option (Unit × OracleBundle.empty.Data)

/-- The witnesses come from the two binds of this play. In an occupied
branch, `Branch` records the shared five-vector, the unread transcript and
the cast of the returned value. In the empty branch it records the append.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def Reached (tr : OracleTranscript (RunSlots.localWire i))
    (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs)
    (rest : OracleTranscript (ResumeCycles.localTail i).spec) (result : Result) : Prop :=
  ∃ mid ∈ support ((IndexedOuter.run off i).jointRunAux () d true),
    let input := OuterBind.forward i ((IndexedOuter.run off i).eval d mid.1).2.1
    mid.2.2 = some mid.2.1.1 ∧ mid.2.1.1.2 = d ∧
    (input, d.2) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i) ∧
    ∃ child ∈ support ((RunSlots.exchange off i route input).jointRunAux () d.2 true),
      tr = Generic.Transcript.append (IndexedOuter.spec s) (fun _ => RunSlots.exchangeWire i)
        mid.1 child.1 ∧ child.2 = result ∧
      ExchangeSupport.Replies (ResumeCycles.placement i) (reader i).program d.2 xs ∧
      ∃ m ∈ support ((GroupedSlots.slots (ResumeCycles.placement i) (reader i).program
          (RunSlots.closing off i route input) xs).jointRunAux () d.2 true),
        m.2.2 = some m.2.1.1 ∧ m.2.1.1.2 = d.2 ∧ m.2.1.1.1 = out ∧
        ExchangeSupport.Branch (q := (ResumeCycles.localTail i).spec)
          (ResumeCycles.placement i) (reader i).program (RunSlots.closing off i route input)
          d.2 true child.1 rest xs m.1 out m.2.2.isSome

/-- Only the actual continuation is left to verify. Its claim and verdict
are those of the original run. -/
def ThroughSlots (tr : OracleTranscript (RunSlots.localWire i)) (result : Result) : Prop :=
  ∃ (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs),
    Ready off i route d xs out ∧
    ∃ tail ∈ support ((ResumeCycles.run off i route xs out).jointRunAux () d.2 true),
      Reached off i route d tr xs out tail.1 tail.2 ∧
      RunSlots.Resumed off i route xs out d.2 tail.1 ∧ result = tail.2

private theorem slot_ready (live : Live i d.2 route) (keys : KeyFacts i d)
    {rs : List Rv64i.StraddleRecord}
    (reads : Commitment.LiveReads (ResumeCycles.placement i) (reader i).program d.2 rs)
    (input : RunSlots.Input i)
    (outer : (input, d.2) ∈ Router.Slots.inputLanguage (ResumeCycles.routing i))
    (xs : Selections i.frame)
    (replies : ExchangeSupport.Replies (ResumeCycles.placement i) (reader i).program d.2 xs) :
    let p := ResumeCycles.placement i
    let n := (reader i).program
    let ctx := RunSlots.closing off i route input
    ∀ m ∈ support ((GroupedSlots.slots p n ctx xs).jointRunAux () d.2 true),
      m.2.2 = some m.2.1.1 ∧ m.2.1.1.2 = d.2 ∧ Ready off i route d xs m.2.1.1.1 := by
  intro p n ctx m hm
  obtain ⟨passed, kept, hand⟩ := SlotHandoff.handoff off i route xs d.2 live
    (fun x hx => (replies.1 x hx).1) (fun x hx => (replies.2.1 x hx).1)
    reads input outer m hm
  refine ⟨passed, kept, hand, ?_, ?_, ?_, ?_, (MachineRows.witness_eq i d).symm⟩
  · have claim : m.2.1.1 = ((GroupedSlots.slots p n ctx xs).eval d.2 m.1).2 :=
      Choreo.jointRunAux_claim_eq_evalClaim (GroupedSlots.slots p n ctx xs) () d.2 true m hm
    rewrite [claim]
    exact (GroupedSlots.slots_eval p n ctx xs d.2 m.1).2
  · intro plan
    rewrite [ResumeCycles.keeps off i route xs m.2.1.1.1]
    exact hand.returned.split
  · rcases keys with idle | ⟨selected, valid⟩
    · exact SlotHandoff.idle_cycle_input off i route xs d.2 _ hand idle
    · exact SlotHandoff.cycle_input off i route xs d.2 _ hand selected valid
  · exact RunSlots.registered_route off i route xs d.2 (fun f _ => live f)

/-- Decompose every supported run on the committed datum. The outer and
slot verdicts are established before simplifying their respective children.
No verdict is required of the cycle-to-opening continuation.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem supported (committed : Committed i d)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (IndexedOuter.witness i d) row cycle = 0)
    (live : Live i d.2 route) (keys : KeyFacts i d) :
    ∀ obs ∈ support ((RunSlots.run off i route).jointRunAux () d true),
      ThroughSlots off i route d obs.1 obs.2 := by
  intro obs run
  obtain ⟨mid, hm, child, hc, rfl⟩ := (RunSlots.run_support_iff off i route d true obs).mp run
  obtain ⟨accepted, unchanged, outer⟩ := OuterSupport.run_support off i d lanes mid hm
  rw [accepted, Option.isSome_some] at hc
  let input := OuterBind.forward i ((IndexedOuter.run off i).eval d mid.1).2.1
  obtain ⟨_, _, reads, _⟩ := RunSlots.committed_routes i d committed
  obtain ⟨xs, replies, m, hs, tail, ht, result, _, branch⟩ :=
    ExchangeSupport.exchange_forward off i route input reads true child hc
  obtain ⟨passed, kept, ready⟩ :=
    slot_ready off i route d live keys reads input outer xs replies m hs
  rw [passed, Option.isSome_some, kept] at ht
  refine ⟨xs, m.2.1.1.1, ready, tail, ht, ?_, ready.handoff.resumed tail.1, result⟩
  exact ⟨mid, hm, accepted, unchanged, outer, child, hc, rfl, result,
    replies, m, hs, passed, kept, rfl, branch⟩

/-- A positive but idle reservation still goes through registration and
slots. Only the live pointer and key comparisons are vacuous. -/
theorem idle (committed : Committed i d)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (IndexedOuter.witness i d) row cycle = 0)
    (empty : ∀ f, (i.frame.census f).live = 0) :
    ∀ obs ∈ support ((RunSlots.run off i route).jointRunAux () d true),
      ThroughSlots off i route d obs.1 obs.2 := by
  refine supported off i route d committed lanes ?_ (.inl empty)
  intro f g hg
  exact (Nat.not_lt_zero g (lt_of_lt_of_eq hg (empty f))).elim

/-- With zero crossing capacities the commitment supplies the lane equation
and both live ranges are empty. The fixed route is arbitrary. -/
theorem noRanks (load : i.frame.ranks .load = 0) (store : i.frame.ranks .store = 0)
    (committed : Committed i d) :
    ∀ obs ∈ support ((RunSlots.run off i route).jointRunAux () d true),
      ThroughSlots off i route d obs.1 obs.2 := by
  have absent : ∀ f, i.frame.ranks f = 0 := by
    intro f
    cases f
    · exact load
    · exact store
  have facts := MachineRows.of_committed i d off absent committed
  exact supported off i route d committed facts.lanes
    (UnreservedVerifier.live_of_no_ranks i d.2 route load store)
    (.inr ⟨facts.bytecodeRow, facts.straddleRecords⟩)

/-- The remaining obligation ranges only over resumes reached by the
supported outer and exchange. It includes the actual slot claim, branch
transcript and original sheets, even for the branch with no gathers. -/
def ResumeSuccess : Prop :=
  ∀ (tr : OracleTranscript (RunSlots.localWire i)) (xs : Selections i.frame)
    (out : ResumeCycles.Result off i route xs), Ready off i route d xs out →
    ∀ tail ∈ support ((ResumeCycles.run off i route xs out).jointRunAux () d.2 true),
      Reached off i route d tr xs out tail.1 tail.2 → tail.2.2 = some tail.2.1.1

/-- A completeness proof for the remaining batches can be specialized to
the schedule and observation supplied by the exchange. -/
theorem resume_of_batches
    (complete : ∀ (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs),
      Ready off i route d xs out → (ResumeCycles.batches off i route xs out).CompleteAt d.2) :
    ResumeSuccess off i route d := by
  intro _ xs out ready tail ht _
  exact complete xs out ready (ResumeCycles.localTail i).spec
    (ResumeCycles.follows off i route xs out) tail ht

/-- The two verdicts compare the verifier return against the same prover
claim. A supported continuation is obtained before invoking success. -/
theorem finish (success : ResumeSuccess off i route d)
    {tr : OracleTranscript (RunSlots.localWire i)} {result : Result}
    (path : ThroughSlots off i route d tr result) :
    result.2 = some result.1.1 := by
  obtain ⟨xs, out, ready, tail, ht, reached, _, same⟩ := path
  rw [same]
  exact success tr xs out ready tail ht reached

/-- This is the local premise for the fixed-route aligned verifier on
shapes with no crossing reservations. -/
theorem localComplete
    (empty : ∀ j : Instance s, j.frame.ranks .load = 0 ∧ j.frame.ranks .store = 0)
    (success : ∀ (j : Instance s) (data : (Bundle s).Data), Committed j data →
      ResumeSuccess off j route data) :
    UnreservedVerifier.LocalComplete off route := by
  intro j data committed _ obs run
  exact finish off j route data (success j data committed)
    (noRanks off j route data (empty j).1 (empty j).2 committed obs run)

/-- With occupied families the witness-routed prover supplies live agreement
by construction. Its verifier comparison requires no change to this play.
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::Run::cycles` -/
theorem routedSuccess (committed : Committed i d)
    (lanes : ∀ row cycle, Protocol.Tables.laneResidual Protocol.Encoding.theta
      (IndexedOuter.witness i d) row cycle = 0)
    (keys : KeyFacts i d)
    (success : ResumeSuccess off i (RunSlots.routeAt i d.2) d) :
    RoutedProver.LocalSuccess off i d.1 d.2 := by
  intro obs run
  exact finish off i (RunSlots.routeAt i d.2) d success
    (supported off i (RunSlots.routeAt i d.2) d committed lanes (fun _ _ _ => rfl)
      keys obs run)

end BinaryJoltQed.Piop.Composition.Epoch1.SlotPrefix
