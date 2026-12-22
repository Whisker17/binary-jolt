import BinaryJoltQed.Piop.Composition.Defs.Links.Keys
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Statements.Join
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Members

/-!
# Crossing claims shared by memory and port reduction

The cycle output fixes the key openings and each crossing's two RAM lanes. The memory
batches and port reduction must use the same weights. The trace coefficient is separate
from the slot coefficient and the unscaled store increment.

## Main definitions

* `Crossings.fromRouter` reads the occupied families from the output of the cycle batch.
* `Crossings.sources` supplies the two RAM lanes of each occupied family to memory.
* `KeyOutput.familyInput` combines the key openings, the crossing and the memory output.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Ports
open Reduce.Ports.Epoch1 (Geometry FamilyInput)
open JoinHost (CrossingInput)
open Ports.Epoch1 (CommittedRecord)

variable {bundle : OracleBundle} {geometry : Geometry}

/-- A family without a reserved crossing has no endpoints. -/
abbrev Crossings (bundle : OracleBundle) := StraddleFamily → Option (CrossingInput bundle)

/-- Select by the registered family, including when a store is the only crossing. -/
def Crossings.fromRouter {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles} (after : host.AfterBatch) : Crossings oracles.bundle :=
  fun family => (host.crossingInputs after.output after.betas).find?
    (fun input => input.crossing.family == family)

/-- The router and reduction use the same occupied families in the same order and the
same public census and allocation for every crossing. -/
def crossingLayout (geometry : Geometry) (entries : List (CrossingInput bundle)) : Prop :=
  entries.map (fun c => c.crossing.family) = occupiedFamilies geometry.ports ∧
    ∀ c ∈ entries, c.crossing.shape.census = geometry.census c.crossing.family ∧
      c.crossing.shape.ranks = geometry.ports.recordCapacity c.crossing.family ∧
      c.crossing.table.logRecords = geometry.recordBits c.crossing.family

/-- Both old words use the coefficient of the scalar part of the slot split. -/
def Crossings.sources (xs : Crossings bundle)
    (records : StraddleFamily → bundle.Data → List CommittedRecord) : MemorySources bundle where
  records := records
  weights family := match xs family with
    | none => (fun _ => 0, fun _ => 0)
    | some c => (c.lane 0, c.lane 1)

/-- The two pre-state endpoints give exactly the weight sent to port reduction. -/
theorem Crossings.memoryWeight (xs : Crossings bundle)
    (records : StraddleFamily → bundle.Data → List CommittedRecord) (data : bundle.Data)
    {family : StraddleFamily} {c : CrossingInput bundle} (hc : xs family = some c) :
    ((xs.sources records).reads family data).memoryWeight = c.pushed := by
  funext rank port lane
  simp [MemorySources.reads, sources, hc, Memory.Read.Epoch1.FamilyReads.memoryWeight,
    Memory.Read.Epoch1.crossingReads, Memory.Read.Epoch1.atLane, CrossingInput.pushed]

/-- Only stores carry an increment claim. It is the original value from the value check. -/
def Crossings.storeDelta (xs : Crossings bundle) : Option F128 :=
  (xs .store).bind fun c => c.crossing.sent.delta

/-- The cycle openings and the linked statement at the phase of the admitted geometry. -/
structure KeyOutput (geometry : Geometry) (advice : Bool) where
  /-- The draw has exactly the coordinates reserved for the occupied families. -/
  links : LinkData (keyPhase geometry.ports)
  /-- The count of each occupied family. -/
  values : CycleValues advice (geometry.ports.occupied .load) (geometry.ports.occupied .store)
  /-- The shared cells and the weight at the cycle point of each occupied family. -/
  cells : StraddleOpening (geometry.ports.occupied .load) (geometry.ports.occupied .store)

variable {advice : Bool} (out : KeyOutput geometry advice)

/-- Read the count only for a reserved family. -/
def KeyOutput.count : StraddleFamily → F128
  | .load => if h : geometry.ports.occupied .load then out.values.loadCount h else 0
  | .store => if h : geometry.ports.occupied .store then out.values.storeCount h else 0

/-- Assemble the reduction input from one router crossing and its memory claims.
The trace member applies the post-cycle coefficient to both sides of the claim.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def KeyOutput.familyInput (family : StraddleFamily) (c : CrossingInput bundle)
    (memory : FamilyMemory family) : FamilyInput geometry family where
  key := keyCoefficients geometry.ports (List.ofFn out.links.draws) family
  linkPoint := keyPoint geometry.ports (List.ofFn out.links.draws) family
  linkWeight := (List.ofFn out.cells.weights).getD ((occupiedFamilies geometry.ports).idxOf family) 0
  linkCount := out.count family
  linkValue := (linkTargets out.links).getD ((occupiedFamilies geometry.ports).idxOf family) 0
  traceScale := c.traceScale
  traceWeight g := c.traceWeight (vertexIndex g)
  pushedTrace := c.pushedTrace
  pushed := c.pushed
  memory := memory

/-- The scale in the record member reproduces the attached trace pair even at zero. -/
theorem KeyOutput.traceScale_once (family : StraddleFamily) (c : CrossingInput bundle)
    (memory : FamilyMemory family) (g : Vertex (geometry.recordBits family)) :
    let input := out.familyInput family c memory
    input.traceScale * input.traceWeight g =
      (if vertexIndex g < c.crossing.table.live then
        ∑ b : Fin (2 ^ wordBits), BinaryJoltQed.Records.PublicTiles.cubeWeight c.bitPoint b.val *
          c.scaled.weight (vertexIndex g) b.val
      else 0) ∧ input.traceScale * input.pushedTrace = c.scaled.value :=
  c.traceScale_once (vertexIndex g)

end BinaryJoltQed.Piop.Composition.Epoch1
