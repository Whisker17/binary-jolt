import BinaryJoltQed.Piop.Composition.Defs.Rounds

/-!
# Routing and memory without an M reservation

The header fixes the windows for the native routers and the occupied port families.
Port claims can still require column rounds if the placement adds sheets.

## Main definitions

`NativeWindows.empty` lists these batches in verifier order.

## Main results

* `empty_follows` checks the schedule without an M reservation for every sequence of output claims.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Verifier.Transcript Integer.Bridge Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape} {inst : Spec.Instance shape}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : TableView admitted bundle} {geometry : PortGeometry}

-- CHECK: crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles
/-- Exactly the occupied links supply shared cells to the final column reduction. -/
theorem router_shared (input : Cycles.Input admitted) {advice : Bool}
    (cycle : Fin admitted.logT → F128)
    (values : CycleValues advice (geometry.occupied .load) (geometry.occupied .store))
    (linked : Cycles.LinkedStatement Unit (linkPhase geometry))
    (opening : StraddleOpening (geometry.occupied .load) (geometry.occupied .store)) :
    (routerClaims geometry input cycle values linked opening).cells.isSome =
      !(occupiedFamilies geometry).isEmpty := by
  simp only [routerClaims]
  cases (occupiedFamilies geometry).isEmpty <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify
/-- With no record member the port reports start at zero. The final reduction
receives no integer claims and opens just the original commitment. -/
theorem empty_bytecode_follows (mask : shape.configuration.mask = 3)
    (native : Memory.Bytecode.NativeConfiguration admitted) (rows : NativeRows inst native)
    (trace : bundle.Data → BitTable admitted) (placement : PortPlacement geometry view)
    (access : Openings.ColumnAccess view) (claims : MemoryClaims native placement)
    (shared : claims.router.cells.isSome = !(occupiedFamilies geometry).isEmpty) :
    let windows := tableWindows native view geometry
    (emptyBytecode mask native rows trace placement (.original access) claims).Follows
      ((windows.bytecode []).followedBy (windows.finish false false 0)).spec := by
  intro windows
  unfold emptyBytecode
  extract_lets host input
  refine Batches.follows_step ?_ fun output => ?_
  · unfold NativeWindows.bytecode
    dsimp only [windows, tableWindows, Moves.batch]
    rw [← port_windows_eq placement]
    rfl
  · extract_lets tensors
    refine claims.reduction_follows _ none [] tensors (.original access) shared ?_
    exact port_count placement claims.ports output.2.2.1.2 0
      (shape := host.batch.shape) (shapes := host.batch.shapes) output.2.2.2

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- For every mask-3 instance, `emptyBatches` follows the native schedule with
the load and store windows from its header. -/
theorem empty_follows (inst : Spec.Instance shape) (mask : shape.configuration.mask = 3) :
    (emptyBatches inst mask).Follows (headerWindows shape ⟨inst⟩).empty.spec := by
  have same := table_windows_eq (native_rows inst) (traceView shape (nativeContext inst))
    rfl rfl rfl ⟨inst⟩
  unfold headerWindows
  rw [← same]
  unfold emptyBatches NativeWindows.empty
  extract_lets
  refine Batches.follows_step rfl fun _ => Batches.follows_step rfl fun result =>
    Batches.follows_step rfl fun _ => Batches.follows_step rfl fun slots => ?_
  extract_lets
  refine Batches.follows_step rfl fun output => ?_
  extract_lets
  refine Batches.follows_step rfl fun _ => memory_follows _ _ _ _ ?_
  intro claims retained
  apply empty_bytecode_follows
  rw [retained]
  apply router_shared

end BinaryJoltQed.Piop.Composition
