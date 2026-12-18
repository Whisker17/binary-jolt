import BinaryJoltQed.Piop.Ledger.Defs

/-!
# The ledger rows of each family

The ledger mixes rows of three kinds. M adds the BitZ, sparse prologue and bridge batches.
Zicclsm adds the link draw, the comparison and protection draws of the memory read and the
port parameter draw. Every other row belongs to a batch that each configuration runs.

The schedules here use the batch builders of `Piop/Ledger/Defs.lean` directly and never call
`ledger` or `ScheduleInputs.ofShape`. The family ledger obligations compare `ledger` against them.

## Main definitions

* `integerBatches` lists the batches that only M adds.
* `crossingDrawNames` lists the draws that only Zicclsm adds.
* `integerPhases` and `crossingPhases` give the rows of each extension family.
* `hostedWithoutInteger` and `hostedWithoutCrossing` give the hosted members of each batch
  without M and without crossing ports.
* `phasesWithoutInteger` gives the ledger of a shape without M members.
* `phasesWithoutCrossing` gives the ledger of a shape without crossing ports.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Spec Ledger

/-- These batches occur only with an M table: BitZ, the sparse prologue, the coverage draws and
the pointer certificate.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def integerBatches : List Batch :=
  [.bitzArithmetic, .bitzExponent, .bitzExponentLayer, .sparsePrologue, .membership, .gather,
    .pointerCertificate, .columnReads]

/-- These draws occur only with an occupied crossing family.
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::insert_read_phases`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::link_groups` -/
def crossingDrawNames : List String :=
  ["router.cycles link", "memory.read output point", "memory.read comparison",
    "memory.read register-read coefficients", "memory.read RamProtect", "reduce.ports parameters"]

/-- The M rows in verifier order. The BitZ plan gives the arithmetic and exponent rows. The M
placement gives the bridge, whose blocks set the sparse prologue loss.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def integerPhases (shape : Shape) : List Phase :=
  let blocks := (shape.bitzPlan.map fun plan =>
    (plan.boundLayout (shape.header 0).integerCapacity
      (shape.header 0).integerCount).classBlocks).getD []
  let bridge := shape.placement.integer.map fun integer => bridgePlan shape.logT integer blocks
  let loss := sparseLoss blocks (shape.bitzPlan.bind auxiliaryVariables)
  (shape.bitzPlan.map fun plan =>
      arithmeticPhases (shape.header 0).integerCapacity plan ++ exponentPhases plan).getD [] ++
    (if loss = 0 then [] else
      drawPhases .sparsePrologue 0 [binaryDraw "bridge.sparse prologue" loss]) ++
    bridge.toList.flatMap coveragePhases ++ bridge.toList.flatMap pointerCertificatePhases

/-- The crossing rows in verifier order. The link draw opens the router's cycle stage. The memory
read draws its output point, one comparison per family, the register-read coefficients and,
when present, the protection groups. The port parameters follow the bytecode folding draw.
`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::insert_read_phases`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::parameter_groups` -/
def crossingPhases (shape : Shape) : List Phase :=
  let families := occupiedStraddles shape
  let protect := ramProtectGroups (families.any fun family => family.1 == .store)
    shape.logKRam.toNat families.length
  if families.isEmpty then [] else
    drawPhases .routerCycles 0 [groupDraw "router.cycles link"
        (parameterGroups (families.map fun family => [.linear 3, .point family.2]))] ++
      drawPhases .memoryRead 0
        ([binaryDraw "memory.read output point" shape.logKRam.toNat] ++
          families.map (fun family => groupDraw "memory.read comparison"
            (comparisonGroups 1 family.2 1)) ++
          [binaryDraw "memory.read register-read coefficients" 1] ++
          (if protect.isEmpty then [] else [groupDraw "memory.read RamProtect" protect])) ++
      drawPhases .memoryBytecode 0 [groupDraw "reduce.ports parameters"
        (parameterGroups (families.map fun family =>
          straddleParameters shape family.1 family.2))] (start := 1)

/-- The record columns need an opening when the placement uses more sheets than the native
columns. The opening has eight column rounds and one round per sheet coordinate.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::round_count` -/
def openColumnPhases (shape : Shape) : List Phase :=
  if shape.placement.nativeLogSheets shape.logKBytecode shape.logKRam.toNat <
      shape.placement.logSheets then
    openColumnsPhases (8 + shape.placement.logSheets)
  else []

/-- The hosted members of each batch without M. Each occupied crossing family adds a cycle member
to the router and its port members to the bytecode batch. The reduction gets one cycle member
when at least one crossing family is occupied.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def hostedWithoutInteger (shape : Shape) (batch : Batch) : List (List ℕ) :=
  let families := occupiedStraddles shape
  let cycleMember := List.replicate shape.logT 2
  match batch with
  | .routerCycles => List.replicate families.length cycleMember
  | .memoryBytecode => families.flatMap fun family => straddleDegrees shape family.1 family.2
  | .reduceCycles => if families.isEmpty then [] else [cycleMember]
  | _ => []

/-- The hosted members of each batch without crossing ports. Only the BitZ plan and the M
bridge add members. Spartan hosts the sparse checks and the router's slot stage hosts the
gather prefixes. The later batches host a cycle member and the record degrees.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def hostedWithoutCrossing (shape : Shape) (batch : Batch) : List (List ℕ) :=
  let blocks := (shape.bitzPlan.map fun plan =>
    (plan.boundLayout (shape.header 0).integerCapacity
      (shape.header 0).integerCount).classBlocks).getD []
  let auxiliary := shape.bitzPlan.bind auxiliaryVariables
  let bridge := shape.placement.integer.map fun integer => bridgePlan shape.logT integer blocks
  let cycleMember := List.replicate shape.logT 2
  match batch with
  | .spartanOuter =>
    blocks.flatMap sparseDegrees ++ auxiliary.toList.map fun rounds => List.replicate rounds 2
  | .routerSlots => List.replicate ((bridge.map BridgePlan.sourceCount).getD 0)
      (List.replicate 6 2 ++ List.replicate 11 1)
  | .routerCycles => List.replicate bridge.isSome.toNat cycleMember
  | .memoryBytecode => bridge.toList.map BridgePlan.degrees
  | .reduceCycles => if bridge.isNone then [] else [cycleMember]
  | _ => []

/-- The ledger of a shape without M. No M batch runs and every batch hosts the members of
`hostedWithoutInteger`. Each occupied crossing family adds its link groups, read comparisons
and port parameters.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def phasesWithoutInteger (shape : Shape) : List Phase :=
  let p := BaseParameters.ofShape shape
  let families := occupiedStraddles shape
  let hosted := hostedWithoutInteger shape
  spartanOuterPhases p (hosted .spartanOuter) ++ routerSlotsPhases (hosted .routerSlots) ++
    routerCyclesPhases p (parameterGroups (families.map fun family =>
        [.linear 3, .point family.2])) (hosted .routerCycles) ++
    memoryReadPhases p (straddleReads shape families) (hosted .memoryRead) ++
    memoryValuePhases p (hosted .memoryValue) ++
    memoryBytecodePhases p (parameterGroups (families.map fun family =>
        straddleParameters shape family.1 family.2)) (hosted .memoryBytecode) ++
    reduceCyclesPhases p (hosted .reduceCycles) ++
    openColumnPhases shape

/-- The ledger of a shape without crossing ports. The memory read uses the native draws, the
router draws no link and the bytecode batch draws no port parameters. Every batch hosts the
members of `hostedWithoutCrossing`.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def phasesWithoutCrossing (shape : Shape) : List Phase :=
  let p := BaseParameters.ofShape shape
  let blocks := (shape.bitzPlan.map fun plan =>
    (plan.boundLayout (shape.header 0).integerCapacity
      (shape.header 0).integerCount).classBlocks).getD []
  let bridge := shape.placement.integer.map fun integer => bridgePlan shape.logT integer blocks
  let loss := sparseLoss blocks (shape.bitzPlan.bind auxiliaryVariables)
  let hosted := hostedWithoutCrossing shape
  (shape.bitzPlan.map fun plan =>
      arithmeticPhases (shape.header 0).integerCapacity plan ++ exponentPhases plan).getD [] ++
    (if loss = 0 then [] else
      drawPhases .sparsePrologue 0 [binaryDraw "bridge.sparse prologue" loss]) ++
    spartanOuterPhases p (hosted .spartanOuter) ++
    bridge.toList.flatMap coveragePhases ++
    routerSlotsPhases (hosted .routerSlots) ++
    routerCyclesPhases p [] (hosted .routerCycles) ++
    bridge.toList.flatMap pointerCertificatePhases ++
    memoryReadPhases p .native (hosted .memoryRead) ++ memoryValuePhases p (hosted .memoryValue) ++
    memoryBytecodePhases p [] (hosted .memoryBytecode) ++
    reduceCyclesPhases p (hosted .reduceCycles) ++
    openColumnPhases shape

end BinaryJoltQed.Piop.Composition.Configured
