import BinaryJoltQed.Piop.Composition.Proofs.Reduction.GatherObservables
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SlotEvaluation

/-!
# Slot evaluation and cycle inputs across crossing routes

The earlier provider (including its M pointer) and the checked samples are fixed.
The two registrations can use different crossing pointers. The verifier reads
one transcript, and the cycle inputs below come from its two evaluations, even
when a check fails. No equality of the honest gather polynomials is required.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript
open Router.Cycles hiding configuredProtocol configuredProtocolSpec
open Router.Slots.Virtual (ConfiguredOutput RoutedGather configuredProtocol configuredProtocolSpec
  configured_eval_of_length_jointValue)
open Spec.Epoch1 (PlacedHeader)
open Straddle (Family)
open Reduce.Cycles (TableView)

variable {admitted : Admitted} {bundle : OracleBundle} {frame : PlacedHeader}
    {oracles : ConfiguredOracles admitted}

section Parts

variable {gs hs : List (RoutedGather oracles.bundle)}

/-- Reindex one builder result. On either common branch both the statement type
and its native input projection reduce to the same definitions. -/
def CycleParts.transport (parts : CycleParts oracles frame gs) (len : gs.length = hs.length) :
    CycleParts oracles frame hs := by
  cases gs <;> cases hs
  · exact parts
  · simp at len
  · simp at len
  · exact ⟨parts.native, parts.contract, parts.wire, parts.ports, parts.straddles⟩

/-- Keep both the supplied native configuration and the one installed by
`cycleHost`, whose view is always `inputOf`. The two link components follow
the same identification of the statement type. -/
theorem CycleParts.transport_keeps (parts : CycleParts oracles frame gs)
    (len : gs.length = hs.length) :
    let moved := parts.transport len
    HEq parts.native moved.native ∧ HEq parts.ports moved.ports ∧
    HEq parts.straddles moved.straddles ∧
    HEq ({ parts.native with view := inputOf admitted frame gs } :
      NativeConfiguration admitted oracles (SlotResult admitted frame gs) (families frame).phase)
      ({ moved.native with view := inputOf admitted frame hs } :
      NativeConfiguration admitted oracles (SlotResult admitted frame hs) (families frame).phase) ∧
    ∃ same : SlotResult admitted frame gs = SlotResult admitted frame hs,
      ∀ x, inputOf admitted frame gs x = inputOf admitted frame hs (cast same x) := by
  cases gs <;> cases hs
  · exact ⟨HEq.rfl, HEq.rfl, HEq.rfl, HEq.rfl, rfl, fun _ => rfl⟩
  · simp at len
  · simp at len
  · exact ⟨HEq.rfl, HEq.rfl, HEq.rfl, HEq.rfl, rfl, fun _ => rfl⟩

end Parts

/-- The projections used by the cycle batch on this pair of statements.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::from_upstream`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::Pending::split`,
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
structure SlotProjections (admitted : Admitted) (frame : PlacedHeader)
    (l r : Join.Registered bundle admitted.logT (families frame))
    (x : ConfiguredOutput ⟨admitted.logT⟩ (families frame).exitShape l.gathers)
    (y : ConfiguredOutput ⟨admitted.logT⟩ (families frame).exitShape r.gathers) : Prop where
  slot : Join.slotOutput l.gathers x = Join.slotOutput r.gathers y
  input : inputOf admitted frame l.gathers x = inputOf admitted frame r.gathers y
  prefix_eq : Join.prefixOf l.gathers x = Join.prefixOf r.gathers y
  splits : l.splits x = r.splits y
  parts : (l.joinedOf x).map Prod.snd = (r.joinedOf y).map Prod.snd
  claim : Join.claimValue (l.joinedOf x) = Join.claimValue (r.joinedOf y)
  count : Join.outputCount (l.joinedOf x) = Join.outputCount (r.joinedOf y)
  terminal : ∀ native outputs, Join.terminalFrom native (l.joinedOf x) outputs =
    Join.terminalFrom native (r.joinedOf y) outputs

/-- Identify the transcript and statement types before choosing any slot input or
oracle data. Preserve the whole ordered list of labelled checks on every path.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs` -/
def SlotTransport (admitted : Admitted) (frame : PlacedHeader)
    (l r : Join.Registered bundle admitted.logT (families frame))
    (u v : Router.Slots.NativeRouting ⟨admitted.logT⟩ bundle) : Prop :=
  let exit := (families frame).exitShape
  ∃ (spec : configuredProtocolSpec exit l.gathers = configuredProtocolSpec exit r.gathers)
    (out : SlotResult admitted frame l.gathers = SlotResult admitted frame r.gathers),
    ∀ (input : Router.Slots.Input ⟨admitted.logT⟩) (data : bundle.Data)
      (tr : OracleTranscript (configuredProtocolSpec exit l.gathers)),
      let a := (configuredProtocol ⟨admitted.logT⟩ u exit l.gathers input).eval data tr
      let b := (configuredProtocol ⟨admitted.logT⟩ v exit r.gathers input).eval data
        (cast (congrArg (fun s => OracleTranscript s) spec) tr)
      a.1 = b.1 ∧ cast out a.2.1 = b.2.1 ∧ a.2.2 = b.2.2 ∧
        SlotProjections admitted frame l r a.2.1 b.2.1

-- Eliminate the tuple equality before specializing the projections to either slot script.
private theorem project_result {X Y C D : Type} (out : X = Y)
    (a : C × X × D) (b : C × Y × D) (same : (a.1, cast out a.2.1, a.2.2) = b)
    (observe : X → Y → Prop) (keep : ∀ x, observe x (cast out x)) :
    a.1 = b.1 ∧ cast out a.2.1 = b.2.1 ∧ a.2.2 = b.2.2 ∧ observe a.2.1 b.2.1 := by
  subst b
  exact ⟨rfl, rfl, rfl, keep a.2.1⟩

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
/-- Common native routing suffices for arbitrary crossing routes. The slot batch
mixes the same registered total with the native claim and repeats one coefficient
for the same number of gathers.
`crates/binary-jolt-verifier/src/bitz/bridge/slots.rs::draw_mix` -/
theorem register_slot_eval {view : TableView admitted bundle}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration admitted)
    (e : Earlier p.frame bundle admitted.logT) (xs : Selections p.frame)
    (ρ σ : Family → ℕ → ℕ) (routing : Router.Slots.NativeRouting ⟨admitted.logT⟩ bundle) :
    let l := register e (Placed.fixed p prog ρ) xs
    let r := register e (Placed.fixed p prog σ) xs
    SlotTransport admitted p.frame l r routing routing := by
  intro l r
  obtain ⟨_, _, _, len, _, value, _, _, _, _, _, _, _, views⟩ :=
    register_observables p prog e xs ρ σ
  let exit := (families p.frame).exitShape
  obtain ⟨_, out, keep⟩ := views ⟨admitted.logT⟩ exit
  obtain ⟨spec, _, run⟩ := configured_eval_of_length_jointValue ⟨admitted.logT⟩ routing exit
    l.gathers r.gathers len value
  refine ⟨spec, out, ?_⟩
  intro input data tr a b
  refine project_result out a b (run input data tr) (SlotProjections admitted p.frame l r) ?_
  intro x
  obtain ⟨slot, pre, splits, parts, claim, count, terminal⟩ := keep x
  exact ⟨slot, congrArg (Join.cycleInput admitted) slot, pre, splits, parts, claim, count, terminal⟩

section Placed

variable {view : TableView admitted oracles.bundle}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration admitted)
    (e : Earlier p.frame oracles.bundle admitted.logT) (xs : Selections p.frame)

/-- Apply pointwise to the common builder at `xs`. With M, use the very same
`fromM front pointer coverage` for both routes. -/
def transportParts (ρ σ : Family → ℕ → ℕ)
    (parts : CycleParts oracles p.frame (register e (Placed.fixed p prog ρ) xs).gathers) :
    CycleParts oracles p.frame (register e (Placed.fixed p prog σ) xs).gathers :=
  parts.transport (register_observables p prog e xs ρ σ).2.2.2.1

set_option maxRecDepth 32768 in
set_option maxHeartbeats 1200000 in
/-- The two hosts use one builder and the same placed rows. Their native slot
routing is identical even though the registered crossing products can differ.
The slot result itself is the statement passed by `binding` to each cycle host. -/
theorem transported_slots
    (ρ σ : Family → ℕ → ℕ)
    (parts : CycleParts oracles p.frame (register e (Placed.fixed p prog ρ) xs).gathers)
    (configuration : prog.configuration = p.frame.registration.configuration) :
    let s := Placed.fixed p prog ρ
    let t := Placed.fixed p prog σ
    let moved := transportParts (oracles := oracles) p prog e xs ρ σ parts
    let left := cycleHost (oracles := oracles) e s xs parts
    let right := cycleHost (oracles := oracles) e t xs moved
    let a : CycleSource left p := ⟨parts.contract, prog, configuration, rfl, layout e s xs⟩
    let b : CycleSource right p := ⟨moved.contract, prog, configuration, rfl, layout e t xs⟩
    HEq parts.native moved.native ∧ HEq left.native right.native ∧
      HEq left.ports right.ports ∧ HEq left.straddles right.straddles ∧
      a.routing = b.routing ∧
      SlotTransport admitted p.frame (register e s xs) (register e t xs) a.routing b.routing := by
  intro s t moved left right a b
  have len : (register e s xs).gathers.length = (register e t xs).gathers.length :=
    (register_observables p prog e xs ρ σ).2.2.2.1
  obtain ⟨native, ports, straddles, installed, _⟩ := parts.transport_keeps len
  have routing : a.routing = b.routing := rfl
  refine ⟨native, installed, ports, straddles, routing, ?_⟩
  rw [← routing]
  exact register_slot_eval p prog e xs ρ σ a.routing

end Placed

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
