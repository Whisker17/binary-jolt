import BinaryJoltQed.Piop.Composition.Defs.Outer
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Memory
import BinaryJoltQed.Piop.Memory.Read.Defs.Protocol
import BinaryJoltQed.Piop.Memory.Value.Defs.Protocol
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Straddle

/-!
# Passing the router and RAM claims to Bytecode

The read and value arguments use the same write table. Each occupied family contributes a
comparison, and the store supplies a write opening at each of the two memory points.

## Main definitions

* `RouterClaims` keeps the router openings and the claims on the other side of the links.
* `MemoryClaims` adds the read and value results, including the protection draw.
* `memory` runs the two configured memory arguments in order.

## Main results

The statements for the two interfaces are in `Proofs/Interfaces.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Verifier.Transcript Memory Integer.Bridge Reduce.Ports
open Reduce.Cycles (TableView)

variable {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}

/-- The cycle openings and the public data of each link. The link point and target are
fixed before the cycle Sum-check. Only the weight and count are opened at its terminal.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
structure RouterClaims (admitted : Verifier.Admitted) (geometry : PortGeometry) where
  /-- The shared point of the slot router. -/
  slot : Fin 17 → F128
  /-- The terminal point of the cycle router. -/
  cycle : Fin admitted.logT → F128
  /-- The eighteen native openings. -/
  values : Verifier.Stages.Router.Cycles.Values
  /-- The advice selector, zero without a live advice family. -/
  advice : F128
  /-- The increment for a crossing load, zero when absent. -/
  increment : F128
  /-- The kind and address shared by all occupied links. -/
  cells : Option Straddle.RouterCells
  /-- The three coefficients for each link. -/
  link : StraddleFamily → Straddle.LinkCoefficients
  /-- The record point of each link. -/
  point : (family : StraddleFamily) → Fin (geometry.recordBits family) → F128
  /-- The pushed weight at the cycle point. -/
  weight : StraddleFamily → F128
  /-- The count of each family at the cycle point. -/
  count : StraddleFamily → F128
  /-- The record-side claim sent before the cycle rounds. -/
  target : StraddleFamily → F128

variable (native : Bytecode.NativeConfiguration admitted)
  (placement : PortPlacement geometry view)

/-- Use the public rows of the configured program at the selected chunk widths. -/
def readConfig : Read.ReadConfig := { Read.ReadConfig.native admitted with pub := native.pub }

/-- The old words and both address tables come from the same port rectangles.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::with_straddle` -/
def readHooks : Read.PortHooks (readConfig native) bundle (memoryPlan geometry) :=
  let hooks := memoryHooks placement
  ⟨hooks.oldWords, hooks.comparedRead, hooks.virtualRead, hooks.writeTable⟩

/-- The value argument keeps the same initial RAM and the same store increments. -/
def valueTables : Value.ValueConfig := { valueConfig placement with pub := native.pub }

/-- The output of the two RAM batches next to the earlier router claims.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
structure MemoryClaims where
  /-- The earlier router openings and link claims. -/
  router : RouterClaims admitted geometry
  /-- The RAM read point, openings, comparison claims and protection draw. -/
  read : Read.ConfiguredOutput (readConfig native) (memoryPlan geometry)
  /-- The new cycle point and openings of the value check. -/
  value : Value.ValueClaims (valueTables native placement)

/-- The read point is in address-first order. The value check needs the coefficient
of the native protection term as well as the three values.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::from_upstream_with_evaluators` -/
def valueView (router : RouterClaims admitted geometry) :
    Value.UpstreamView (valueTables native placement) (Read.ReadOutput (readConfig native)) where
  registersVal read := read.values.registersVal
  ramVal read := read.values.ramVal
  ramFinal read := read.values.ramFinal
  readPoint read := Fin.append read.aRam read.r₄
  routerPoint _ := router.slot
  γp read := read.γp

/-- Run both memory batches. The two straddle families have compared reads only, so
there is no virtual memory target. With comparisons, the output point and register
coefficients have separate draws. Each comparison adds one more draw.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def memory (trace : bundle.Data → BitTable admitted) (router : RouterClaims admitted geometry)
    (rest : MemoryClaims native placement → Batches bundle) : Batches bundle :=
  let reads : Read.ReadSources (readConfig native) :=
    ⟨router.slot, router.cycle, router.values.rs1, router.values.rs2,
      router.values.rdPre, router.values.ramRead⟩
  let plan := memoryPlan geometry
  let comparisons := Read.portComparisons plan
  let draws := if comparisons.isEmpty then 3 else 4 + comparisons.length
  Batches.applyBatch (Read.configuredProtocol (readConfig native) bundle trace plan
    (readHooks native placement)) (Read.projectConfiguredInput plan id (fun _ _ => 0) reads)
    (PhaseMap.hosted .memoryRead draws) fun result =>
      Batches.applyBatch (Value.recordProtocol _ (valueView native placement router))
        (Read.ConfiguredOutput.native plan result) (PhaseMap.hosted .memoryValue 2) fun values =>
          rest ⟨router, result, values.2⟩

/-- An absent consumer makes no claim.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::present` -/
def addedClaim : (present : Bool) → F128 → Bytecode.AddedClaim present
  | true, value => value
  | false, _ => ()

namespace MemoryClaims

variable {native placement} (claims : MemoryClaims native placement)

/-- The seven native openings and the protection coefficient at the read point. -/
def reads := Read.ConfiguredOutput.native (memoryPlan geometry) claims.read

/-- The fifteen native claims, the advice selector when occupied and the shared kind code.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
def bytecode (occupancy : Bytecode.Occupancy) : Bytecode.ConfiguredInput admitted native occupancy :=
  let router := claims.router.values
  let read := claims.reads.values
  let value := claims.value.values
  { base := {
      points := {
        x := claims.router.slot, r₃ := claims.router.cycle, r₄ := claims.reads.r₄,
        r₅ := claims.value.r₅, aRam := claims.reads.aRam }
      claims := {
        imm := router.imm, fallThroughPC := router.fallThroughPC,
        pcPlusImm := router.pcPlusImm, pc := router.pc, nextPC := router.nextPC,
        variant := router.variant, shiftKind := router.shiftKind, accessKind := router.accessKind,
        keyKind := router.keyKind, branch := router.branch, rs1Ra := read.rs1Ra,
        rs2Ra := read.rs2Ra, rdWaRead := read.rdWa, rdWaWrite := value.rdWa, store := value.store } }
    adviceClaim := addedClaim _ claims.router.advice
    straddleValue := addedClaim _ ((claims.router.cells.map Straddle.RouterCells.code).getD 0) }

/-- The empty plan has no comparisons and no port endpoints. -/
def portReport {config : Read.ReadConfig} :
    (plan : Read.PortPlan) → Read.ConfiguredOutput config plan → Read.PortOutput config plan
  | [], output => ⟨((), output.γp), Fin.elim0⟩
  | _ :: _, output => output.2

/-- Use the same index for the comparison, the protection fold and the read endpoint.
The single store share follows every read endpoint.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::FamilyBound` -/
def familyMemory (family : StraddleFamily) : FamilyMemory geometry family :=
  let plan := memoryPlan geometry
  let report := portReport (config := readConfig native) plan claims.read
  let position := (occupiedFamilies geometry).idxOf family
  let parameters := readParameters geometry family report.draws position
  let targets := Read.comparisonTargets _ report.draws.1
  let endpoints := List.ofFn report.endpoints
  { readTarget := targets.getD position 0
    readFold := parameters.2
    readWeight := parameters.1.coefficient
    readPoint := parameters.1.point
    accessClaim := endpoints.getD position 0
    writeClaims := match family with
      | .load => ()
      | .store => (⟨(List.ofFn claims.value.portValues).getD 0 0,
          endpoints.getD (Read.accessorCount plan) 0⟩ : StoreWriteClaims) }

/-- All port members use the common router and memory points. Each family keeps its own
link coefficients, record point and target.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def ports : PortInput geometry :=
  let router := claims.router
  let cycles := congrArg PortGeometry.logCycles placement.dimensions
  { shared := ⟨router.cycle ∘ Fin.cast cycles, claims.reads.r₄ ∘ Fin.cast cycles,
      claims.value.r₅ ∘ Fin.cast cycles, claims.reads.aRam ∘ Fin.cast placement.ram, claims.reads.p⟩
    cells := router.cells
    family := fun family => ⟨claims.familyMemory family, router.link family,
      router.point family, router.weight family, router.count family, router.target family⟩ }

end MemoryClaims

end BinaryJoltQed.Piop.Composition
