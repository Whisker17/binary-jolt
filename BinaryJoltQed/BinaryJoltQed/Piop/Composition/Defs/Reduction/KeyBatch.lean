import BinaryJoltQed.Piop.Composition.Defs.Reduction.Crossings

/-!
# Cycle batches with crossing key links

Each occupied crossing family gets a two-coefficient key link. With a slot prefix,
the joined member precedes those links. Both variants keep the opening for reduction.

## Main definitions

* `keyBatch` attaches the key members after the native and optional joined members.
* `keyOutput` retains the draw, targets and terminal cells at the admitted dimensions.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Verifier Verifier.Transcript Router.Cycles Integer.Bridge Reduce.Ports
open Reduce.Ports.Epoch1 (Geometry)

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    (host : JoinHost admitted oracles)

/-- The epoch-1 links use the same statement and occupancy as the native cycle batch. -/
abbrev CycleKeys := KeyLinks admitted oracles.bundle (LinkedStatement host.Statement host.phase)
  host.load host.store

/-- Keep the crossing opening alongside the native output of the checked batch. -/
structure KeyBatch extends host.Batch where
  /-- Recover the opening from the batch result. -/
  crossing : batch.Out → StraddleOpening host.load host.store

/-- Attach the kind and address checks after the last cycle member.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def keyBatch (links : CycleKeys host) : KeyBatch host :=
  if host.registered.joins then
    { host.native with
      batch := attachKeyLinks host.gatherBatch links
      joinOutput := fun output => output.1
      crossing := fun output => output.2.2.2 }
  else
    { host.native with
      batch := attachKeyLinks host.portBatch links
      joinOutput := fun output => output.1
      crossing := fun output => output.2.2.2 }

/-- The crossing dimensions for masks 0–3. No other family contributes a port link. -/
def cycleFamilies (geometry : PortGeometry) (integer : Bool) : Join.Families where
  integer := integer
  gf := false
  clmul := false
  flags := []
  classes := []
  load := (crossingLinks geometry).load
  store := (crossingLinks geometry).store
  exit := false

/-- Only the occupied families contribute to the draw. -/
theorem cycleFamilies_phase (geometry : PortGeometry) (integer : Bool) :
    (cycleFamilies geometry integer).phase = keyPhase geometry := rfl

/-- The slot output has the exact port vector the memory batch reads. -/
theorem cycleFamilies_exit (geometry : PortGeometry) (integer : Bool) :
    (cycleFamilies geometry integer).exitShape = memoryExitShape geometry := by
  simp [cycleFamilies, Join.Families.exitShape, crossingLinks, memoryExitShape]
  <;> cases geometry.occupied .load <;> cases geometry.occupied .store <;> rfl

/-- The record geometry determines the draw size and the native cell types. -/
structure MatchesGeometry (geometry : Geometry) : Prop where
  /-- The phase includes all and only the coordinates of the two key links. -/
  phase : host.phase = keyPhase geometry.ports
  /-- Whether the load contributes a count and a link. -/
  load : host.load = geometry.ports.occupied .load
  /-- Whether the store contributes a count and a link. -/
  store : host.store = geometry.ports.occupied .store

/-- The admitted family dimensions suffice even when only a store is occupied. -/
theorem matchesGeometry_of_families {geometry : Geometry} {integer : Bool}
    (h : host.families = cycleFamilies geometry.ports integer) : MatchesGeometry host geometry := by
  constructor
  · rw [JoinHost.phase, h, cycleFamilies_phase]
  · rw [JoinHost.load, h]
    simp [cycleFamilies, crossingLinks] <;> cases geometry.ports.occupied .load <;> rfl
  · rw [JoinHost.store, h]
    simp [cycleFamilies, crossingLinks] <;> cases geometry.ports.occupied .store <;> rfl

/-- Project the actual cycle output to the claims used by the record members. -/
def keyOutput {geometry : Geometry} (fit : MatchesGeometry host geometry)
    (links : CycleKeys host) (result : (keyBatch host links).batch.Out) :
    KeyOutput geometry host.advicePresent :=
  let batch := keyBatch host links
  let output := batch.joinOutput result
  { links := cast (congrArg LinkData fit.phase) output.linked.links
    values := cast (congrArg₂ (CycleValues host.advicePresent) fit.load fit.store)
      (host.cells output)
    cells := cast (congrArg₂ StraddleOpening fit.load fit.store) (batch.crossing result) }

end BinaryJoltQed.Piop.Composition.Epoch1
