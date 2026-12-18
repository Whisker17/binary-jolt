import BinaryJoltQed.Piop.Composition.Proofs.Honest.LiveReports
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Port.Input
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Ports
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Registered

/-!
# Memory and reduction after registration

All three families of tensors refer to the original cells. The extra column
from the bridge uses the same cycle point as the native and straddle routers.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Spec Ledger Verifier.Transcript Memory Reduce.Ports Reduce.Cycles
open Router Integer Integer.Bridge Hosted

variable {shape : Shape} {inst : Instance shape} {bundle : OracleBundle}

-- The memory and bytecode reports share dependent projections of the registered cycle host.
set_option maxHeartbeats 1600000 in
/-- A registered gather with true endpoints reaches the original and any auxiliary opening. -/
theorem LivePlan.registered_complete (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (view : BridgeView bundle) (matched : live.Matches read view)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (rectangles : placement.configured.placement.rects = shape.placement.rects)
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view))
    (data : bundle.Data) (honest : HonestProverInput inst (read data))
    (ordered : ReadPlanMatches view reads.get)
    (truth : (view.registration.endpointValues, data) ∈ coverageInputLanguage view)
    (slotTruth : (input, data) ∈ Slots.inputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) view.bytecode view.trace view.straddles) view.straddleLoad))
    (advice : PortClaimsHold (committedTable view) data
      (endpoints.advice.map (live.physical.adviceClaim (committedTable view))))
    (valid : opening.Holds data) :
    (live.registered view placement certificate reads endpoints input opening).CompleteAt data := by
  have same := matched.commitment.trace data
  have cells : ∀ j z, (committedTable view).cells data j z =
      if cell (shape := shape) (read data) j.val z.val then 1 else 0 := by
    intro j z
    exact congrArg Records.boolField (matched.cells data j z)
  have sameTrace := native_sheet placement matched.native data (view.trace data) same rfl cells
  have checked := honest.nativeChecks live.mask matched.native (view.trace data) same
  obtain ⟨ports, census, writes⟩ := honest.portRecords live.mask matched.native (view.trace data)
    same placement (live.geometry_eq matched) matched.sheets rectangles data cells
  have decoded : view.straddles data = inst.decodeStraddle (read data) := by
    rw [matched.records]
    rfl
  rw [← decoded] at checked ports census writes
  have equations := checked.equations 0
  have active := honest_disjoint view.bytecode placement (view.trace data) _ data ports
    checked.disjoint
  have compared := honest_comparisons view.bytecode placement (view.trace data) _ data ports
    equations.straddleRecords writes
  refine live.registered_prefix view placement certificate reads endpoints input opening
    matched data honest ordered truth slotTruth ports equations.straddleRecords ?_
  intro geometry coverage record host linked point router prepared pending ready
  have initial := memory_input view.bytecode placement view.trace router data (view.straddles data)
    rfl writes active compared equations.outputs checked.protection
  refine memory_complete view.trace router _ data sameTrace initial ?_
  intro claims reported bits readOutput memoryValues
  rw [← reported] at bits memoryValues ready
  let occupancy : Bytecode.Occupancy := ⟨true, (schedule placement).occupied⟩
  obtain ⟨mirrors, selector, straddle⟩ := bytecode_selectors view.bytecode view.trace
    view.straddles placement claims data record.projectInput point linked true occupancy
    reported rfl rfl equations.chunksOneHot (by simp)
  have native : claims.router.values = nativeValues view.bytecode (view.straddles data)
      claims.router.slot claims.router.cycle (view.trace data) := by
    rw [reported]
    rfl
  have address := memory_bytecode_input view.bytecode view.trace view.straddles placement claims
    occupancy data sameTrace native readOutput memoryValues equations.entryPc equations.finalRow
    mirrors selector straddle
  have portInput := honest_port_input view.bytecode placement view.trace view.straddles claims
    data record.projectInput point linked true reported pending bits ports census readOutput
    memoryValues
  refine live_bytecode_complete view placement rfl rfl certificate host.weights reads.get
    prepared claims data opening (endpoints.advice.map (live.physical.adviceClaim
      (committedTable view))) ordered ready address portInput ?_
  intro output pointers tensors points checkedAddress pointerReports portReports extra
  have canonical := native_openings view.bytecode view.trace view.straddles placement claims
    output data sameTrace bits points native readOutput memoryValues checkedAddress
  have first : (fun j => sheetZero ((committedTable view).traceRow data j)) =
      fieldTable (view.trace data) := sameTrace
  refine claims.complete_reduction output _ _ tensors opening data rfl ?_ ?_ ?_ ?_ valid
  · rw [first]
    exact canonical
  · rw [first]
    exact equations.chunksOneHot
  · rw [reported] at extra ⊢
    have columns := reported_columns (bundle := bundle) geometry view.bytecode view.trace
      view.straddles placement.tables record.projectInput data point
      (host.native.batch.openingAt linked point data) linked
      (host.straddles.openingAt linked point data) _ rfl rfl
      (fun c member => by rw [← first]; exact extra c member)
    intro c present
    have value := columns c present
    rw [← first] at value
    exact value
  · intro c member
    rcases List.mem_append.mp member with integer | port
    · rcases List.mem_append.mp integer with pointer | endpoint
      · exact (pointerReports c pointer).symm
      · exact (advice c endpoint).symm
    · exact (portReports c port).symm

end BinaryJoltQed.Piop.Composition
