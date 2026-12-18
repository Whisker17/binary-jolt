import BinaryJoltQed.Piop.Composition.Defs.Batches

/-!
# The verifier's public windows

A schedule records the message and challenge types together with the uniform sampler
of each challenge. The native and port windows use only dimensions of the header.

## Main definitions

* `Moves.followedBy` puts the second schedule after every path of the first.
* `NativeWindows` keeps the dimensions used by the native batches.
* `NativeWindows.reduction` and `NativeWindows.opening` give the final two batches.

## Main results

The matching proofs for the memory and opening batches are in `Proofs/Windows.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction PFunctor FreeM Hosted Integer.Bridge Reduce.Ports Reduce.Cycles
open Verifier.Transcript Protocol

/-- A sequence of verifier moves, including the uniform sampler used at each draw. -/
structure Moves where
  /-- The types of the messages and challenges, in order. -/
  spec : OracleProtocolSpec
  /-- Every challenge has a uniform sampler. -/
  uniform : Choreo.UniformChallenges spec

/-- Use the uniform samplers of the configured batch. -/
def Moves.batch (spec : OracleProtocolSpec) [draws : Choreo.HasUniformChallenges spec] : Moves :=
  ⟨spec, draws.uniform⟩

/-- No messages or challenges remain. -/
def Moves.done : Moves := ⟨OracleProtocolSpec.done, .done⟩

/-- The same second batch follows every path of the first. -/
def Moves.followedBy (first later : Moves) : Moves :=
  ⟨first.spec.append (fun _ => later.spec), first.uniform.append fun _ => later.uniform⟩

/-- The layout uses the exponents of the header and the public program.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
def headerWidths (shape : Spec.Shape) : Layout.ChunkWidths :=
  shape.placement.widths shape.logKBytecode shape.logKRam.toNat

/-- Link and port sizes come from the two straddle capacities. An absent family is left out of
every batch.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def headerPorts (shape : Spec.Shape) : PortGeometry :=
  let size := fun family : StraddleFamily =>
    shape.records.capacityOf family.headerFamily.recordType
  ⟨shape.logT, shape.logKRam.toNat, size, fun family => size family != 0⟩

/-- The verifier can compute the port windows before it knows the table or the
claims. Evaluate the member descriptions with zero rows, targets and parameters.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def plannedPorts (geometry : PortGeometry) : List MemberShape :=
  let tables : Unit → PortTables geometry := fun _ _ _ =>
    ⟨fun _ => false, fun _ => 0, 0, fun _ => false, fun _ => false⟩
  portShapes (O := .empty) geometry (pointerReads geometry) tables (zeroPortInput geometry) 0

/-- The dimensions shared by both branches of the integer census.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
structure NativeWindows where
  /-- The number of cycle rounds. -/
  cycles : ℕ
  /-- Admission requires a nonempty cycle window. -/
  cycles_pos : 0 < cycles
  /-- The chunk sizes selected by the placement. -/
  widths : Layout.ChunkWidths
  /-- The bytecode address window has at least one round. -/
  bytecode_pos : 0 < Tables.logKBytecode widths
  /-- The configured advice consumer uses one more bytecode coefficient. -/
  advice : Bool
  /-- The two straddle descriptors. -/
  ports : PortGeometry
  /-- The exponent of the number of sheets of the native trace. -/
  traceSheets : ℕ
  /-- The sheet bits of the full commitment, including the records. -/
  sheets : ℕ

variable {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle}

/-- Read the dimensions of a configured table without its program or its oracle.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def tableWindows (native : Memory.Bytecode.NativeConfiguration admitted)
    (view : TableView admitted bundle) (geometry : PortGeometry) : NativeWindows :=
  ⟨admitted.logT, admitted.dims.trace.1, admitted.widths, admitted.dims.bytecode.1,
    native.configuration.adv, geometry, view.logTraceSheets, view.logCommittedSheets⟩

/-- The auxiliary commitment remains to be opened exactly in the second branch.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def LastOpening.hasAuxiliary : LastOpening view → Bool
  | .original _ => false
  | .both _ _ _ => true

namespace NativeWindows

variable (windows : NativeWindows)

/-- The load increment, the bridge read and the common straddle address, when present.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
def added (bridge : Bool) : ℕ :=
  (if windows.ports.occupied .load then 1 else 0) + bridge.toNat +
    (if (occupiedFamilies windows.ports).isEmpty then 0 else 1)

/-- One claim per endpoint of each occupied port family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims` -/
def portCount : ℕ :=
  ((occupiedFamilies windows.ports).map fun family => (endpointPlan windows.ports family).length).sum

/-- A family claim needs a separate opening when the records extend beyond the trace.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def deferred (families : ℕ) : Bool :=
  (if families = 0 then none else some families).isSome && decide (windows.traceSheets < windows.sheets)

/-- The four native claims and the family claim when checked at the cycle point.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def cycleShape (families : ℕ) : NativeShape where
  claimCount := 4 + if (if families = 0 then none else some families).isSome &&
    !decide (windows.traceSheets < windows.sheets) then 1 else 0
  rounds := windows.cycles
  rounds_pos := windows.cycles_pos
  degrees _ := Verifier.Stages.Reduce.Cycles.degreeFor windows.widths
  degrees_pos _ := lt_of_lt_of_le (by decide : 0 < 3) (le_max_left _ _)
  valueCount := 256 * 2 ^ windows.traceSheets

/-- Draw the member coefficients together, then reduce the trace and family claims.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def reduction (columns families : ℕ) : Moves :=
  let coefficients := (Fin 5 → F128) × (Fin columns → F128) × (Fin 2 → F128) ×
    (Fin (certifiedMirrorSet windows.widths).chunks.card → F128) ×
    (Fin ((if families = 0 then none else some families).getD 0) → F128)
  let member : MemberShape := ⟨windows.cycles, fun _ => 2, fun _ => by decide, 0, true⟩
  let shapes := if windows.deferred families then [member] else []
  Moves.batch (OracleProtocolSpec.challenge coefficients <|
    FreeM.append (hostProtocolSpec (windows.cycleShape families) shapes) fun _ =>
      OracleProtocolSpec.done)

/-- A direct opening has no messages. With growth the verifier draws one coefficient
per trace column and one scale before the quadratic column rounds.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def columns : Bool → Moves
  | false => .done
  | true => Moves.batch (OracleProtocolSpec.challenge (Fin (256 * 2 ^ windows.traceSheets) → F128) <|
      OracleProtocolSpec.challenge F128 <|
        FreeM.append (Openings.columnCodec.sumcheckProtocolSpec (8 + windows.sheets)) fun _ =>
          OracleProtocolSpec.done)

/-- An auxiliary check adds queries but no messages after the original opening.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def opening (families : ℕ) (auxiliary : Bool) : Moves :=
  let main := windows.columns (windows.deferred families)
  if auxiliary then main.followedBy .done else main

/-- The cycle reduction precedes both openings. The integer contribution counts
the pointer and advice claims before the first port claim.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def finish (bridge auxiliary : Bool) (integer : ℕ) : Moves :=
  let families := integer + windows.portCount
  (windows.reduction (windows.added bridge) families).followedBy
    ((windows.opening families auxiliary).followedBy .done)

/-- The address rounds host the record member before the occupied ports.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def bytecode (records : List MemberShape) : Moves :=
  let occupied := !(occupiedFamilies windows.ports).isEmpty
  let native : NativeShape :=
    ⟨1, Tables.logKBytecode windows.widths, windows.bytecode_pos, fun _ => 2, fun _ => by decide, 1⟩
  Moves.batch (OracleProtocolSpec.challenge (Fin (17 + (windows.advice.toNat + occupied.toNat)) → F128)
    (FreeM.append (portPhaseSpec windows.ports occupied) fun _ =>
      FreeM.append (hostProtocolSpec native (records ++ plannedPorts windows.ports)) fun _ =>
        OracleProtocolSpec.done))

/-- RAM read and value use the same port plan. The store adds one writer.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def memory (later : Moves) : Moves :=
  let plan := memoryPlan windows.ports
  (Moves.batch (Memory.Read.configuredProtocolSpec plan (Tables.logKRam windows.widths)
    windows.cycles)).followedBy <|
    (Moves.batch (Memory.Value.valueEvaluationProtocolSpec windows.cycles
      (Memory.Read.writerCount plan))).followedBy later

end NativeWindows

end BinaryJoltQed.Piop.Composition
