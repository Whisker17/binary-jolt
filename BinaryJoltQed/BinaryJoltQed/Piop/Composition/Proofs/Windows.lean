import BinaryJoltQed.Piop.Composition.Defs.Windows

/-!
# The memory and opening windows do not depend on the claims

The port reports and pointer openings determine the values passed to the cycle
reduction. Their lengths are fixed before the first memory challenge.

## Main definitions

* `tableWindows` projects the dimensions of the actual reader.
* `LastOpening.hasAuxiliary` distinguishes the two opening scripts.

## Main results

* `memory_follows` checks the read and value batches for every pair of outputs.
* `MemoryClaims.reduction_follows` checks the cycle reduction and both openings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Hosted Integer.Bridge Reduce.Ports Reduce.Cycles
open Verifier.Transcript Protocol

variable {admitted : Verifier.Admitted} {bundle next : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}
  {placement : PortPlacement geometry view} {native : Memory.Bytecode.NativeConfiguration admitted}

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- A configured batch consumes the first window. The remaining windows must fit
every output, including outputs that do not arise in an honest execution. -/
theorem Batches.follows_step {Output : Type} {spec : OracleProtocolSpec}
    {batch : Choreo .oracle (.base bundle) next Unit Unit Output spec}
    {phases : PhaseMap spec} {rest : Output → Batches next} {first later : Moves}
    (same : spec = first.spec) (follows : ∀ output, (rest output).Follows later.spec) :
    (Batches.step batch phases rest).Follows (first.followedBy later).spec := by
  exact ⟨later.spec, congrArg (fun start : OracleProtocolSpec => start.append fun _ => later.spec)
    same.symm, follows⟩

-- CHECK: crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule
/-- Changing the table changes only the summands of the port members. -/
theorem port_windows_eq (placement : PortPlacement geometry view) :
    portWindows placement = plannedPorts geometry := by
  simp only [portWindows, plannedPorts, portShapes, claimShapes, portMemberClaims, List.map_flatMap]
  apply List.flatMap_congr
  intro family _
  cases family <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims
/-- The report position and values do not change the number of port claims. -/
theorem port_count (placement : PortPlacement geometry view) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (preceding : ℕ) {shape : NativeShape}
    {shapes : List MemberShape} (output : HostOutput shape shapes) :
    (portTensors placement input draws preceding (shape := shape) (shapes := shapes) output).length =
      ((occupiedFamilies geometry).map fun family => (endpointPlan geometry family).length).sum := by
  simp only [portTensors, portClaims, List.length_flatMap, List.length_ofFn]

-- CHECK: crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream
/-- The column window is empty unless a family member deferred its terminal. -/
private theorem columns_eq (native : Memory.Bytecode.NativeConfiguration admitted)
    (view : TableView admitted bundle) (geometry : PortGeometry) (deferred : Bool) :
    Openings.openingProtocolSpec view deferred =
      ((tableWindows native view geometry).columns deferred).spec := by
  cases deferred <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream
/-- Both opening scripts use the same column window. The auxiliary check adds
only the final queries. -/
theorem LastOpening.follows (native : Memory.Bytecode.NativeConfiguration admitted)
    (geometry : PortGeometry) (columns families : ℕ)
    (output : CyclesOutput view (reductionShape admitted columns families))
    (opening : LastOpening view) :
    (LastOpening.run (reductionShape admitted columns families) output opening).Follows
      (((tableWindows native view geometry).opening families opening.hasAuxiliary).followedBy
        .done).spec := by
  cases opening with
  | original access =>
    refine Batches.follows_step ?_ (fun _ => rfl)
    exact columns_eq native view geometry _
  | both access claim auxiliary =>
    refine Batches.follows_step ?_ (fun _ => rfl)
    exact congrArg (fun start : OracleProtocolSpec =>
      start.append fun _ => OracleProtocolSpec.done) (columns_eq native view geometry _)

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction
/-- The extra column count depends on occupancy and the presence of a bridge read.
The router supplies shared cells exactly for a nonempty list of families. -/
theorem added_count (router : RouterClaims admitted geometry)
    (bridge : Option (AddedColumnClaim 256))
    (shared : router.cells.isSome = !(occupiedFamilies geometry).isEmpty) :
    (addedColumns router bridge).length =
      (if geometry.occupied .load then 1 else 0) + bridge.isSome.toNat +
        (if (occupiedFamilies geometry).isEmpty then 0 else 1) := by
  simp only [addedColumns, List.length_append, List.length_map]
  cases cells : router.cells <;> cases bridge <;> split_ifs <;> simp_all

-- CHECK: crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream
/-- The coefficient vector has one coordinate per family claim. Only the length
of each group enters the schedule. -/
theorem MemoryClaims.reduction_follows (claims : MemoryClaims native placement)
    {occupancy : Memory.Bytecode.Occupancy}
    (output : Memory.Bytecode.ConfiguredOutput admitted native occupancy)
    (bridge : Option (AddedColumnClaim 256)) (integer ports : List (TensorClaim view))
    (opening : LastOpening view)
    (shared : claims.router.cells.isSome = !(occupiedFamilies geometry).isEmpty)
    (portSize : ports.length = (tableWindows native view geometry).portCount) :
    (claims.reduction output bridge integer ports opening).Follows
      ((tableWindows native view geometry).finish bridge.isSome opening.hasAuxiliary
        integer.length).spec := by
  have columns : (addedColumns claims.router bridge).length =
      (tableWindows native view geometry).added bridge.isSome := added_count _ _ shared
  have families : (integer ++ ports).length =
      integer.length + (tableWindows native view geometry).portCount := by
    rw [List.length_append, portSize]
  unfold NativeWindows.finish
  rw [← columns, ← families]
  refine Batches.follows_step rfl ?_
  exact fun result => LastOpening.follows native geometry _ _ result opening

-- CHECK: crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify
/-- The two memory arguments preserve the earlier router claims. The same
continuation schedule must work at every new pair of memory points. -/
theorem memory_follows (trace : bundle.Data → BitTable admitted)
    (router : RouterClaims admitted geometry)
    (rest : MemoryClaims native placement → Batches bundle) (later : Moves)
    (follows : ∀ claims, claims.router = router → (rest claims).Follows later.spec) :
    (memory native placement trace router rest).Follows
      ((tableWindows native view geometry).memory later).spec := by
  refine Batches.follows_step rfl fun result => Batches.follows_step rfl fun values => ?_
  exact follows ⟨router, result, values.2⟩ rfl

end BinaryJoltQed.Piop.Composition
