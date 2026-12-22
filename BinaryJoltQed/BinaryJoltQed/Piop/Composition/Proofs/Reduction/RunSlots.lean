import BinaryJoltQed.Piop.Composition.Proofs.Reduction.BindOuter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Exchange
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PhysicalWeights
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ResumeCycles
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RouteTransport

/-!
# The original-sheet script without an M reservation

The outer report supplies the input of one grouped slot exchange. Registration
failure discards the handles. On a decoded path the selections index the
slot result passed to cycles, including when an earlier check failed.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.RunSlots

open Interactive Interaction OracleComp PFunctor Hosted Verifier.Transcript
open Spec.Epoch1 (Shape Instance)
open Commitment (Bundle reader Closing)
open Choreo (VerifierCheck)
open Straddle (Family)
open Router.Slots.Virtual (ConfiguredOutput RoutedGather configuredProtocolSpec)
open private Native.counted_split from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CycleCharges

variable {s : Shape}

abbrev exchangeWire (i : Instance s) :=
  GroupedSlots.wire i.frame (ResumeCycles.localTail i).spec

/-- This instance's wire from the first outer point through opening. -/
abbrev localWire (i : Instance s) : OracleProtocolSpec :=
  FreeM.append (IndexedOuter.spec s) fun _ => exchangeWire i

@[reducible] def uniform (i : Instance s) : Choreo.HasUniformChallenges (localWire i) :=
  @Choreo.HasUniformChallenges.append (IndexedOuter.spec s) (fun _ => exchangeWire i)
    (IndexedOuter.specUniform s) (fun _ =>
      @GroupedSlots.wireUniform i.frame (ResumeCycles.localTail i).spec
        ⟨(ResumeCycles.localTail i).uniform⟩)

variable (off : s.placement.integer = none) (i : Instance s) (route : Family → ℕ → ℕ)

abbrev Input (i : Instance s) := Router.Slots.Input ⟨(reader i).admitted.logT⟩

/-- Fix registration pointers before the value draws. The native routing
already reads the selected program and placement and is independent of replies. -/
def closing (input : Input i) : Closing (ResumeCycles.placement i) where
  first := ResumeCycles.first off i
  route := route
  routing := ResumeCycles.routing i
  input := input

theorem alignment (input : Input i) (xs : Selections i.frame) :
    let c := closing off i route input
    let plan := ResumeCycles.plan off i route xs
    plan.source.routing = c.routing ∧
    plan.host.exit = (families i.frame).exitShape ∧
    plan.host.registered.gathers =
      GroupedSlots.Gs (ResumeCycles.placement i) (reader i).program c xs :=
  ⟨ResumeCycles.routing_eq off i route xs, ResumeCycles.exit_eq off i route xs,
    ResumeCycles.gathers_eq off i route xs⟩

/-- The child owns the only slot call. The successful continuation starts
at the pending split. Invalid value messages terminate inside the exchange.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def exchange : OuterBind.Child i .empty Unit (exchangeWire i) :=
  fun input =>
    let c := closing off i route input
    GroupedSlots.run (ResumeCycles.placement i) (reader i).program c
      (GroupedSlots.active_of_absent (ResumeCycles.placement i) c (congrArg Option.isSome off))
      (ResumeCycles.stop i) (ResumeCycles.run off i route)

/-- The no-pointer guard for enabled empty M precedes the outer challenge.
The projection to original sheets encloses the whole exchange. -/
def run : Script (Bundle s) .empty Unit (localWire i) :=
  OuterBind.run off i (exchange off i route)

/-- The exact split on any transcript, before simplifying the returned oracle
datum. The front and outer checks precede every check made by the exchange. -/
theorem run_eval (d : (Bundle s).Data) (tr : OracleTranscript (localWire i)) :
    let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => exchangeWire i) tr
    let out := (IndexedOuter.run off i).eval d parts.1
    let last := (exchange off i route (OuterBind.forward i out.2.1)).eval
      ((Commitment.original s).f out.2.2) parts.2
    (run off i route).eval d tr = (OuterBind.frontChecks i ++ (out.1 ++ last.1), last.2) :=
  OuterBind.run_eval off i (exchange off i route) d tr

/-- The terminal point and three lane values of the actual reader feed
the exchange on the entire original commitment, including growth sheets.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream_with_routes` -/
theorem reader_eval (d : (Bundle s).Data) (tr : OracleTranscript (localWire i)) :
    let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => exchangeWire i) tr
    let play := IndexedOuter.readerTranscript i parts.1
    let host := (hostProtocol (IndexedOuter.part i play.1) (shapes := []) noMembers ![0]).eval
      d play.2
    let input := slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) host.2.1
    let last := (exchange off i route input).eval d.2 parts.2
    (run off i route).eval d tr = (OuterBind.frontChecks i ++ (host.1 ++ last.1), last.2) :=
  OuterBind.reader_eval off i (exchange off i route) d tr

theorem checks_iff (d : (Bundle s).Data) (tr : OracleTranscript (localWire i)) :
    let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => exchangeWire i) tr
    let out := (IndexedOuter.run off i).eval d parts.1
    let last := (exchange off i route (OuterBind.forward i out.2.1)).eval d.2 parts.2
    ((run off i route).eval d tr).1.all VerifierCheck.holds = true ↔
      out.1.all VerifierCheck.holds = true ∧ last.1.all VerifierCheck.holds = true :=
  OuterBind.checks_iff off i (exchange off i route) d tr

/-- No decoder premise. A failed identity keeps the false check and discard
result. Otherwise the selected slot output goes directly to cycles. -/
theorem exchange_eval (input : Input i) (d : i.frame.Sheets) (tr : OracleTranscript (exchangeWire i)) :
    GroupedSlots.Evaluated (ResumeCycles.placement i) (reader i).program (closing off i route input)
      (ResumeCycles.stop i) (ResumeCycles.run off i route) d
      ((exchange off i route input).eval d tr) :=
  GroupedSlots.run_eval (ResumeCycles.placement i) (reader i).program (closing off i route input)
    (GroupedSlots.active_of_absent (ResumeCycles.placement i) (closing off i route input)
      (congrArg Option.isSome off)) (ResumeCycles.stop i) (ResumeCycles.run off i route) d tr

private theorem cast_counted {B : OracleBundle} {domain : Router.Slots.TraceDomain}
    {e e' : VirtualOperands.ExitShape} {gs gs' : List (RoutedGather B)}
    (exit : e = e') (entries : gs = gs')
    (same : ConfiguredOutput domain e gs = ConfiguredOutput domain e' gs')
    (out : ConfiguredOutput domain e gs)
    (count : Native.Counted (domain := domain) (exit := e) gs out) :
    Native.Counted (domain := domain) (exit := e') gs' (cast same out) := by
  subst e' gs'
  exact count

/-- A returned prefix carries exactly the registered number of coefficients.
This discharges the first cycle check without assuming a valid slot proof.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split` -/
theorem counted_pending (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs)
    (count : Native.Counted (domain := ⟨(reader i).admitted.logT⟩)
      (exit := (families i.frame).exitShape) (ResumeCycles.gathers off i route xs) out)
    (d : i.frame.Sheets) (tr : OracleTranscript (ResumeCycles.localTail i).spec) :
    ((ResumeCycles.run off i route xs out).eval d tr).1.head? =
      some ⟨"ProofShape: pending split", true⟩ := by
  let plan := ResumeCycles.plan off i route xs
  have counted := cast_counted (domain := ⟨(reader i).admitted.logT⟩)
    (ResumeCycles.exit_eq off i route xs).symm (ResumeCycles.gathers_eq off i route xs).symm
    (ResumeCycles.result_eq off i route xs) out count
  have split := Native.counted_split plan (cast (ResumeCycles.result_eq off i route xs) out) counted
  exact (ResumeCycles.pending_split off i route xs out d tr).trans
    (congrArg (fun b => some (⟨"ProofShape: pending split", b⟩ : VerifierCheck)) split)

abbrev Outcome := List VerifierCheck × Unit × OracleBundle.empty.Data

/-- Retain both earlier groups, even on immediate rejection by the exchange. -/
def prepend (i : Instance s) (outer : List VerifierCheck) (last : Outcome) : Outcome :=
  (OuterBind.frontChecks i ++ (outer ++ last.1), last.2)

/-- The slot statement determines the complete cycle input, including the
five folds. The first cycle check uses the actual pending vector. -/
def Resumed (xs : Selections i.frame) (out : ResumeCycles.Result off i route xs)
    (d : i.frame.Sheets) (tr : OracleTranscript (ResumeCycles.localTail i).spec) : Prop :=
  let plan := ResumeCycles.plan off i route xs
  let stmt := ResumeCycles.statement off i route xs out
  plan.host.slots stmt = cast (ResumeCycles.result_eq off i route xs) out ∧
  plan.host.native.view stmt =
    inputOf (reader i).admitted i.frame (ResumeCycles.gathers off i route xs) out ∧
  ((ResumeCycles.run off i route xs out).eval d tr).1.head? =
    some ⟨"ProofShape: pending split", true⟩

/-- A transcript either terminates at a bad crossing vector, or admits a
split into the configured slots and the actual cycle-to-opening continuation.
The latter case includes transcripts with failed outer or slot checks. -/
def Evaluated (input : Input i) (d : i.frame.Sheets) (outer : List VerifierCheck)
    (result : Outcome) : Prop :=
  (result = prepend i outer
      ((Choreo.check "misaligned value identity" false (ResumeCycles.stop i)).eval d ⟨⟩) ∧
    result.1.all VerifierCheck.holds = false) ∨
  ∃ (xs : Selections i.frame)
      (t : OracleTranscript (configuredProtocolSpec (families i.frame).exitShape
        (ResumeCycles.gathers off i route xs)))
      (rest : OracleTranscript (ResumeCycles.localTail i).spec),
    let slot := (GroupedSlots.slots (ResumeCycles.placement i) (reader i).program
      (closing off i route input) xs).eval d t
    let last := (ResumeCycles.run off i route xs slot.2.1).eval slot.2.2 rest
    result = prepend i outer (slot.1 ++ last.1, last.2) ∧
    slot.2.2 = d ∧ Resumed off i route xs slot.2.1 slot.2.2 rest

private theorem prepend_eval (input : Input i) (d : i.frame.Sheets) (outer : List VerifierCheck)
    (last : Outcome)
    (ev : GroupedSlots.Evaluated (ResumeCycles.placement i) (reader i).program
      (closing off i route input) (ResumeCycles.stop i) (ResumeCycles.run off i route) d last) :
    Evaluated off i route input d outer (prepend i outer last) := by
  rcases ev with ⟨bad, failed⟩ | ⟨xs, t, rest, eq⟩
  · refine Or.inl ⟨congrArg (prepend i outer) bad, ?_⟩
    simp only [prepend, List.all_append, failed, Bool.and_false]
  · have facts := GroupedSlots.slots_eval (ResumeCycles.placement i) (reader i).program
      (closing off i route input) xs d t
    refine Or.inr ⟨xs, t, rest, ?_⟩
    intro slot later
    exact ⟨congrArg (prepend i outer) eq, facts.1, ResumeCycles.keeps off i route xs slot.2.1,
      ResumeCycles.input_eq off i route xs slot.2.1,
      counted_pending off i route xs slot.2.1 facts.2 slot.2.2 rest⟩

/-- Full evaluation from the split outer transcript. No assumed responses,
alternative sheets or caller-supplied continuation occur in either branch. -/
theorem run_cases (d : (Bundle s).Data) (tr : OracleTranscript (localWire i)) :
    let parts := Generic.Transcript.split (IndexedOuter.spec s) (fun _ => exchangeWire i) tr
    let play := IndexedOuter.readerTranscript i parts.1
    let host := (hostProtocol (IndexedOuter.part i play.1) (shapes := []) noMembers ![0]).eval
      d play.2
    let input := slotInput (domain := ⟨(reader i).admitted.logT⟩) (shapes := []) host.2.1
    Evaluated off i route input d.2 host.1 ((run off i route).eval d tr) := by
  intro parts play host input
  refine (congrArg (Evaluated off i route input d.2 host.1) (reader_eval off i route d tr)).mpr ?_
  exact prepend_eval off i route input d.2 host.1 ((exchange off i route input).eval d.2 parts.2)
    (exchange_eval off i route input d.2 parts.2)

/-- The original sheets and the cumulative verdict of this outer run are
the inputs to the supported exchange, including an incoming false verdict. -/
theorem run_support_iff (d : (Bundle s).Data) (ok : Bool) :
    ∀ obs, obs ∈ support ((run off i route).jointRunAux () d ok) ↔
      ∃ mid ∈ support ((IndexedOuter.run off i).jointRunAux () d ok),
        ∃ last ∈ support ((exchange off i route
          (OuterBind.forward i ((IndexedOuter.run off i).eval d mid.1).2.1)).jointRunAux
            () d.2 mid.2.2.isSome),
          obs = ⟨Generic.Transcript.append (IndexedOuter.spec s) (fun _ => exchangeWire i)
            mid.1 last.1, last.2⟩ :=
  OuterBind.run_support_iff off i (exchange off i route) d ok

/-- Only live ranks of occupied families enter the registered weight push. -/
theorem registered_route (xs : Selections i.frame) (d : i.frame.Sheets)
    (agree : ∀ f ∈ Reduce.Ports.occupiedFamilies (portGeometry i.frame),
      ∀ g < (i.frame.census f).live,
        route f g = ((Placed.table (ResumeCycles.placement i) d f).row g).cycle) :
    CrossingWeight.Route (ResumeCycles.plan off i route xs).source d :=
  CrossingWeight.route_of_registration (ResumeCycles.plan off i route xs).source d
    (ResumeCycles.first off i) route xs rfl agree

/-- Specialization at one datum for reasoning about honest routing. The public
script takes a fixed route before it sees any transcript or sheet data. -/
def routeAt (i : Instance s) (d : i.frame.Sheets) (f : Family) (g : ℕ) : ℕ :=
  ((Placed.table (ResumeCycles.placement i) d f).row g).cycle

theorem routeAt_agrees (xs : Selections i.frame) (d : i.frame.Sheets) :
    CrossingWeight.Route (ResumeCycles.plan off i (routeAt i d) xs).source d :=
  registered_route off i (routeAt i d) xs d (fun _ _ _ _ => rfl)

/-- At fixed selections, specializing the pointers to one commitment
preserves the configured slot checks and the projections used by cycles.
This statement compares verifier evaluations on corresponding transcripts. -/
theorem slot_transport (xs : Selections i.frame) (d : i.frame.Sheets) :
    SlotTransport (reader i).admitted i.frame
      (register (ResumeCycles.first off i) (ResumeCycles.sources i route) xs)
      (register (ResumeCycles.first off i) (ResumeCycles.sources i (routeAt i d)) xs)
      (ResumeCycles.routing i) (ResumeCycles.routing i) :=
  register_slot_eval (ResumeCycles.placement i) (reader i).program (ResumeCycles.first off i)
    xs route (routeAt i d) (ResumeCycles.routing i)

/-- On a committed input the same records supply both live readers and
identify the specialized pointers at every rank, including padding. -/
theorem committed_routes (d : (Bundle s).Data) (committed : Commitment.Committed i d) :
    ∃ rs : List Rv64i.StraddleRecord,
      Commitment.LiveReads (IndexedOuter.placement i) (reader i).program d rs ∧
      Commitment.LiveReads (ResumeCycles.placement i) (reader i).program d.2 rs ∧
      ∀ f g, routeAt i d.2 f g = (i.frame.honestRow f rs g).cycle := by
  obtain ⟨rs, initial, original⟩ := OuterBind.original_liveReads i d committed
  exact ⟨rs, initial, original, fun f g => congrArg Straddle.Projected.cycle (original.rows f g)⟩

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration.RunSlots
