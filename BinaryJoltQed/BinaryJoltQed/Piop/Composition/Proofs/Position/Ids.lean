import BinaryJoltQed.Piop.Composition.Defs.Correspondence
import BinaryJoltQed.Piop.Composition.Defs.Error

/-!
# Phase identifiers from the public windows

The public windows determine the phase identifiers for each batch in verifier order.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Hosted Integer.Bridge Reduce.Ports Protocol Ledger

/-- Hosted draws and rounds have separate zero-based indices. -/
def hostedIds (batch : Ledger.Batch) (draws rounds : ℕ) : List PhaseId :=
  ((List.range draws).map fun i => ⟨batch, 0, .draw i⟩) ++
    ((List.range rounds).map fun i => ⟨batch, 0, .round i⟩)

/-- Only a nonempty membership point precedes the gather. -/
def coverageIds (bits : ℕ) : List PhaseId :=
  (if bits = 0 then [] else [bridgeId .membership]) ++ [bridgeId .gather]

namespace NativeWindows

variable (w : NativeWindows)

/-- The longest hosted window sets the bytecode round count. -/
def byteRounds (records : List MemberShape) : ℕ :=
  (records ++ plannedPorts w.ports).foldr (fun m r => max m.windowLength r)
    (Tables.logKBytecode w.widths)

/-- The cycle reduction opens columns exactly when the family claim is deferred. -/
def finalIds (families : ℕ) : List PhaseId :=
  hostedIds .reduceCycles 2 w.cycles ++
    (if w.deferred families then hostedIds .openColumns 2 (8 + w.sheets) else [])

/-- Memory batches followed by the reduction and its openings. -/
def memoryIds (records : List MemberShape) (integer : ℕ) : List PhaseId :=
  let comparisons := Memory.Read.portComparisons (memoryPlan w.ports)
  let draws := if comparisons.isEmpty then 3 else 4 + comparisons.length
  hostedIds .memoryRead draws (Tables.logKRam w.widths + w.cycles) ++
    (hostedIds .memoryValue 2 w.cycles ++
    (hostedIds .memoryBytecode (2 + (!(occupiedFamilies w.ports).isEmpty).toNat)
      (w.byteRounds records) ++ w.finalIds (integer + w.portCount)))

/-- Slot and cycle routing share the same windows for both censuses. -/
def routerIds : List PhaseId :=
  hostedIds .routerSlots 2 17 ++
    hostedIds .routerCycles (1 + (linkPhase w.ports).isSome.toNat) w.cycles

/-- Public identifiers in the absence of integer records. -/
def emptyIds : List PhaseId :=
  hostedIds .spartanOuter 2 (hostRounds (outerShape w.cycles) []) ++
    (w.routerIds ++ w.memoryIds [] 0)

/-- The pointer certificate follows the routers and precedes memory. -/
def registeredIds (r : RecordWindows) : List PhaseId :=
  coverageIds r.logRecords ++ (w.routerIds ++
    ([bridgeId .pointerCertificate] ++ w.memoryIds [r.member] (r.mirrors + 1 + r.advice)))

end NativeWindows

/-- The selected arithmetic front precedes the joint outer argument. -/
def LivePlan.ids {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst) :
    List PhaseId :=
  let w := headerWindows shape ⟨inst⟩
  (arithmeticPhases inst.header.integerCapacity live.plan ++ exponentPhases live.plan).map Phase.id ++
    ((sparseProloguePhases (ScheduleInputs.ofShape shape)).map Phase.id ++
    (hostedIds .spartanOuter 2 (hostRounds (outerShape w.cycles) (sparseWindows live.sparse.shape)) ++
    w.registeredIds (recordWindows shape live.integer live.sparse)))

end BinaryJoltQed.Piop.Composition
