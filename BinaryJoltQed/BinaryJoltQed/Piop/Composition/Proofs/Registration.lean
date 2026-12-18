import BinaryJoltQed.Piop.Composition.Defs.Registration
import BinaryJoltQed.Piop.Composition.Proofs.EmptySchedule

/-!
# The schedule after registration

The source count fixes the gather prefix. The digit widths determine both
the shared draw and the report of the record member in the bytecode host.

## Main definitions

* `registeredWindows` reads the dimensions after attaching the actual endpoints.

## Main results

* `LivePlan.registered_follows` checks the batches from coverage through the openings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Integer Integer.Bridge Router Reduce.Ports Reduce.Cycles
open Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

variable (view : BridgeView bundle) (certificate : PointerCertificateView view)
  (reads : List BridgeRead) (endpoints : MEndpoints)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordShape
/-- The verifier mirrors a digit exactly when its width differs from one. -/
theorem mirror_count :
    certificate.mirrorCount = (registeredWindows view reads endpoints).mirrors := by
  simp only [registeredWindows, RecordWindows.mirrors, List.ofFn_eq_map,
    List.filter_map, List.length_map, List.length_finRange]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/records.rs::RecordShape
/-- The record window has one round per record bit. The number of digits fixes
the degree and the mirrors fix the output count. -/
theorem record_window :
    recordShape view certificate = (registeredWindows view reads endpoints).member := by
  unfold recordShape RecordWindows.member
  simp only [PointerCertificateView.readCount, mirror_count view certificate reads endpoints,
    registeredWindows, List.length_ofFn]

-- CHECK: crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows
/-- The certificate and column coefficients fit one shared challenge vector. -/
theorem preparation_eq :
    Ledger.sharedRecordProtocolSpec view certificate reads.length =
      (registeredWindows view reads endpoints).preparation.spec := by
  unfold Ledger.sharedRecordProtocolSpec pointerDrawCount
  rw [mirror_count view certificate reads endpoints]
  rfl

-- CHECK: crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction
/-- The bridge supplies one added column precisely when there are reads to fold. -/
private theorem bridge_present {count : ℕ} (columns : Fin count → BridgeRead)
    (point : Fin wordBits → F128) (coefficients values : Fin count → F128) :
    (bridgeColumnClaim columns point coefficients values).isSome =
      if count = 0 then false else true := by
  unfold bridgeColumnClaim
  split <;> rfl

-- CHECK: crates/binary-jolt-verifier/src/verifier.rs::verify_body
/-- Each sequence of registered claims uses the same coverage, gather and memory
windows. The opening branch records whether the front committed partials. -/
theorem LivePlan.registered_follows (live : LivePlan inst) (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view)) :
    let windows := tableWindows view.bytecode (committedTable view)
      (portGeometry inst view.straddleLoad view.straddleStore)
    (live.registered view placement certificate reads endpoints input opening).Follows
      (windows.registered (registeredWindows view reads endpoints) opening.hasAuxiliary).spec := by
  intro windows
  unfold registered NativeWindows.registered
  extract_lets geometry tables routing
  refine Batches.follows_step rfl fun coverage => Batches.follows_step rfl fun record => ?_
  extract_lets host
  refine Batches.follows_step rfl fun result => ?_
  extract_lets router
  refine Batches.follows_step (preparation_eq view certificate reads endpoints) fun prepared =>
    memory_follows _ _ _ _ ?_
  intro claims retained
  have shared : claims.router.cells.isSome = !(occupiedFamilies geometry).isEmpty := by
    rw [retained]
    apply router_shared
  extract_lets bytecode projected
  unfold NativeWindows.withRecords
  refine Batches.follows_step ?_ fun output => ?_
  · dsimp only [NativeWindows.bytecode, Moves.batch, windows, tableWindows]
    rw [← port_windows_eq placement, ← record_window view certificate reads endpoints]
    rfl
  · extract_lets tensors integer
    have size : integer.length = (registeredWindows view reads endpoints).mirrors + 1 +
        (registeredWindows view reads endpoints).advice := by
      simp only [integer, List.length_append, List.length_ofFn, List.length_map]
      change certificate.mirrorCount + 1 + endpoints.advice.length = _
      rw [mirror_count view certificate reads endpoints]
      rfl
    have present : projected.2.isSome =
        if (registeredWindows view reads endpoints).reads = 0 then false else true :=
      bridge_present _ _ _ _
    rw [← size, ← present]
    refine claims.reduction_follows _ projected.2 integer tensors opening shared ?_
    exact port_count placement claims.ports output.2.2.1.2 1
      (shape := bytecode.batch.shape) (shapes := bytecode.batch.shapes) output.2.2.2

end BinaryJoltQed.Piop.Composition
