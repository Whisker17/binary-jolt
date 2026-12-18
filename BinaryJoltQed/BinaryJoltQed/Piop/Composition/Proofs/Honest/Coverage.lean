import BinaryJoltQed.Piop.Composition.Proofs.Honest.Bridge
import BinaryJoltQed.Piop.Composition.Proofs.Honest.FlagWeights
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Widths

/-!
# The native arithmetic endpoints at registration

At each live rank the pointer singles out a cycle of the original trace. Its
virtual words, flags and position give exactly the record used by the front.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Integer Integer.Records Integer.Bridge Hosted Verifier.Transcript
open private MachineProofs.source_eq from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
open private MachineProofs.nativeRecord MachineProofs.native_record MachineProofs.native_record_eq
  from BinaryJoltQed.Piop.Integer.Bridge.Proofs.CommittedFront
open private tiles_eq from BinaryJoltQed.Piop.Composition.Proofs.Honest.Widths

variable {shape : Spec.Shape} {inst : Spec.Instance shape} (live : LivePlan inst)
  {bundle : OracleBundle} {view : BridgeView bundle} {read : bundle.Data → Witness shape}

/-- The live tile lookup in the registered view is the arithmetic layout's rank lookup. -/
private theorem bridge_tiles (matched : live.Matches read view) :
    view.registration.placement.tiles = recordTiles live.front.stage.plan.layout.counts := by
  rw [view.registration.placement.admitted.2.2.2, matched.commitment.counts, tiles_eq live]

/-- The arithmetic record at a live rank uses the same operands and flags as its virtual reads. -/
private theorem live_record (matched : live.Matches read view) (data : bundle.Data)
    (input : HonestProverInput inst (read data)) (split : live.front.stage.Split)
    (rank : Fin (2 ^ view.logRecords)) (active : rank.val < view.live)
    (op : MOpcode) (i : ℕ) (found : live.front.stage.plan.rankRecord rank.val = some (op, i))
    (source : SourceId) (allowed : MachineProofs.native source) (bit : Fin 64) :
    view.recordBit source data rank bit =
      MachineProofs.sourceBit (live.front.stage.plan.recordsOf (read data) op i) source bit := by
  let plan := live.front.stage.plan
  let witness : ArithmeticWitness view :=
    ⟨plan.layout, plan.admitted, (funext fun op => (live.front.packing.live op).symm).trans
      matched.commitment.counts.symm,
      live.front.stage.sparseShape split, rfl,
      fun d code index => (plan.recordsOf (read d) code index).advice, fun _ _ => 0⟩
  have lookup : view.registration.placement.recordAt rank = some (op, i) := by
    rw [Bridge.RecordPlacement.recordAt, bridge_tiles live matched]
    exact found
  obtain ⟨bridge, selected⟩ := live.bridge_holds matched data input
  have hot := live.pointer_hot matched data input
  have positions := ((input.nativeChecks live.mask matched.native (view.trace data)
    (matched.commitment.trace data)).equations 0).position
  obtain ⟨code, index, record, placed, _, decoded, _, bound, points⟩ := bridge.pointers rank active
  obtain ⟨sameOp, sameIndex⟩ := Prod.mk.inj (Option.some.inj (placed.symm.trans found))
  subst code index
  let cycle : Fin (2 ^ plan.logT) := ⟨record.cycle, bound⟩
  let time := Fin.cast (congrArg (2 ^ ·) bridge.traceLength.symm) cycle
  have target : PointsTo view data rank time := by
    intro j
    rw [points]
    simp only [Fin.ext_iff, time, cycle, Fin.val_cast]
  have reads := MachineProofs.native_record witness lookup active target positions selected
    bridge.membership
  have same := MachineProofs.native_record_eq matched.commitment.traceLength
    matched.commitment.widths (matched.commitment.trace data) matched.commitment.publicRows
    time cycle rfl (witness.advice data op i)
  have recordEq : witness.live data op i = plan.recordsOf (read data) op i := by
    refine reads.trans (same.trans ?_)
    change MachineProofs.nativeRecord _ _ _ _ (plan.recordsOf (read data) op i).advice =
      plan.recordsOf (read data) op i
    change (plan.decoded (read data) op)[i]? = some record at decoded
    change record.cycle < 2 ^ plan.logT at bound
    simp only [ConfiguredLayout.recordsOf, decoded, dite_eq_left bound]
    rfl
  rw [MachineProofs.source_eq witness hot positions lookup source allowed bit, recordEq]

/-- Every native endpoint is true on the registered virtual source, and membership holds. -/
theorem LivePlan.coverage_input (matched : live.Matches read view) (data : bundle.Data)
    (input : HonestProverInput inst (read data)) (split : live.front.stage.Split)
    (sparse : SparseShape) (draws : Fin sparse.drawCount → F128)
    (batch : SparseBatch live.front.stage.extended) {nativeShape : NativeShape}
    (output : HostOutput nativeShape batch.shapes) (plan : CyclePlan view) :
    let stage := live.front.stage
    let claims := stage.endpoints (nativeShape := nativeShape) split sparse draws batch output
    ∀ order : EndpointOrder plan claims,
      claims.Holds stage.plan (stage.plan.recordsOf (read data)) →
      (order.registeredView.registration.endpointValues, data) ∈
        coverageInputLanguage order.registeredView := by
  intro stage claims order reported
  have registered := live.registered_matches matched order
  have bridge := (live.bridge_holds registered data input).1
  refine (coverage_input_of_endpoints view plan stage.plan claims order data
    (stage.plan.recordsOf (read data)) (bridge_tiles live matched) bridge.live ?_).mpr
    ⟨bridge.membership, fun claim mem => reported _ (List.mem_append_left _ mem)⟩
  intro endpoint rank active claim i found bit used
  obtain ⟨allowed, same⟩ := endpoint_source stage split sparse draws batch
    (nativeShape := nativeShape) output claim (claims.native.get_mem endpoint)
    (plan.source (order.index endpoint)) (order.source endpoint)
    (stage.plan.recordsOf (read data) claim.opcode i) i bit used
  exact (live_record live registered data input split rank active claim.opcode i found _
    allowed bit).trans same

end BinaryJoltQed.Piop.Composition
