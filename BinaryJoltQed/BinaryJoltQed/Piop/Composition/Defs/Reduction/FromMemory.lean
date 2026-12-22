import BinaryJoltQed.Piop.Composition.Defs.Reduction.KeyBatch

/-!
# From the cycle and memory batches to port reduction

The slot prefix supplies the joint RAM target. The cycle batch supplies the key claims,
and the two memory batches supply the address claims at their own evaluation points.

## Main definitions

* `CycleResult` keeps the key openings and the router result together.
* `CycleResult.withMemory` runs both memory checks before forming the reduction input.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports Memory
open Reduce.Ports.Epoch1 (Geometry FamilyInput)
open Ports.Epoch1 (CommittedRecord)
open Reduce.Cycles (TableView)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} {links : CycleKeys host}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

/-- The fields come from the slot prefix. Without a prefix, the field type must be empty. -/
def slotFields (host : JoinHost admitted oracles) (output : host.Output)
    (empty : host.registered.gathers = [] → host.exit.fieldCount = 0) :
    Fin host.exit.fieldCount → F128 :=
  let project : (gs : List (Router.Slots.Virtual.RoutedGather oracles.bundle)) →
      Router.Slots.Virtual.ConfiguredOutput ⟨admitted.logT⟩ host.exit gs →
      (gs = [] → host.exit.fieldCount = 0) → Fin host.exit.fieldCount → F128
    | [], _, h => fun i => Fin.elim0 (Fin.cast (h rfl) i)
    | _ :: _, prefixOut, _ => prefixOut.port
  project host.registered.gathers (host.slots output.linked.statement) empty

/-- The output of the key batch and the post-batch draw for that same output. -/
structure CycleResult (host : JoinHost admitted oracles) (links : CycleKeys host)
    (placement : Placement view) where
  /-- The opened cells, including the key weights. -/
  result : (keyBatch host links).batch.Out
  /-- The crossing coefficients and product outcomes. -/
  after : host.AfterBatch
  /-- The draw follows this cycle batch. -/
  same : after.output = (keyBatch host links).joinOutput result
  /-- The active families agree with the placed header. -/
  families : host.families = cycleFamilies (portGeometry placement.frame)
    placement.frame.placement.integer.isSome
  /-- A native-only slot batch carries no port fields. -/
  empty : host.registered.gathers = [] → host.exit.fieldCount = 0
  /-- The registered crossings use the capacities and census of the placed header. -/
  layout : crossingLayout (.ofPlaced placement.frame) (host.crossingInputs after.output after.betas)

namespace CycleResult

variable (cycle : CycleResult host links placement)

/-- Native read claims at the slot and cycle points from the checked batch. -/
def reads (native : Bytecode.NativeConfiguration admitted) :
    Memory.Read.ReadSources (readConfig native) :=
  let output := cycle.after.output
  let values := (host.cells output).base
  ⟨host.native.batch.outputSlotPoint (host.nativeOut output), host.cyclePoint output,
    values.rs1, values.rs2, values.rdPre, values.ramRead⟩

/-- The slot prefix uses precisely the memory batch's exit shape. -/
def fields : Fin (memoryExitShape (portGeometry placement.frame)).fieldCount → F128 :=
  let shape : host.exit = memoryExitShape (portGeometry placement.frame) :=
    (congrArg Join.Families.exitShape cycle.families).trans (cycleFamilies_exit _ _)
  slotFields host cycle.after.output cycle.empty ∘ Fin.cast (congrArg VirtualOperands.ExitShape.fieldCount shape.symm)

/-- Every reserved family has an entry even when the only crossing is a store. -/
theorem has_crossing (family : StraddleFamily)
    (occupied : (portGeometry placement.frame).occupied family = true) :
    ∃ c, Crossings.fromRouter cycle.after family = some c := by
  have mem : family ∈ occupiedFamilies (portGeometry placement.frame) := by
    apply List.mem_filter.mpr
    exact ⟨by cases family <;> simp, occupied⟩
  change family ∈ occupiedFamilies (Geometry.ofPlaced placement.frame).ports at mem
  rw [← cycle.layout.1] at mem
  obtain ⟨c, hc, heq⟩ := List.mem_map.mp mem
  cases h : Crossings.fromRouter cycle.after family with
  | some x => exact ⟨x, rfl⟩
  | none =>
    unfold Crossings.fromRouter at h
    exact False.elim (List.find?_eq_none.mp h c hc (by simp [heq]))

/-- No reduction member selects a vacant family. -/
private def vacant (geometry : Geometry) (family : StraddleFamily) : FamilyInput geometry family :=
  ⟨⟨0, 0⟩, fun _ => 0, 0, 0, 0, 0, fun _ => 0, 0, fun _ _ _ => 0,
    ⟨0, 0, match family with
    | .load => ()
    | .store => (⟨0, 0⟩ : StoreWriteClaims)⟩⟩

variable (records : StraddleFamily → oracles.bundle.Data → List CommittedRecord)
    {native : Bytecode.NativeConfiguration admitted}

/-- The input at the three consecutive cycle points, with both RAM lanes from the router. -/
def ports (claims : MemoryClaims (geometry := portGeometry placement.frame) native view
    ((Crossings.fromRouter cycle.after).sources records)) :
    Reduce.Ports.Epoch1.Input (.ofPlaced placement.frame) :=
  let read := Memory.Read.ConfiguredOutput.native (readPlan (portGeometry placement.frame)).toPortPlan
    claims.read
  let out := keyOutput host (geometry := .ofPlaced placement.frame)
    (matchesGeometry_of_families host cycle.families) links cycle.result
  { shared := ⟨host.cyclePoint cycle.after.output ∘ Fin.cast placement.trace,
      read.r₄ ∘ Fin.cast placement.trace, claims.value.r₅ ∘ Fin.cast placement.trace,
      read.aRam ∘ Fin.cast placement.ram, read.p⟩
    family := fun family =>
      match Crossings.fromRouter cycle.after family, claims.familyMemory family with
      | some c, some m => out.familyInput family c m
      | _, _ => vacant _ family }

/-- Run memory and pass the resulting openings to reduction with no additional draws. -/
def withMemory (native : Bytecode.NativeConfiguration admitted)
    (trace : oracles.bundle.Data → BitTable admitted)
    (rest : MemoryClaims (geometry := portGeometry placement.frame) native view
      ((Crossings.fromRouter cycle.after).sources records) →
        Reduce.Ports.Epoch1.Input (.ofPlaced placement.frame) → Batches oracles.bundle) :
    Batches oracles.bundle :=
  memory native view ((Crossings.fromRouter cycle.after).sources records) placement trace
    (cycle.reads native) cycle.fields fun claims => rest claims (cycle.ports records claims)

end CycleResult

end BinaryJoltQed.Piop.Composition.Epoch1
