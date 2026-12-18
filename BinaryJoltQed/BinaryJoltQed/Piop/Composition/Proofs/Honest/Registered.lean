import BinaryJoltQed.Piop.Composition.Proofs.Honest.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Bridge
import BinaryJoltQed.Piop.Composition.Proofs.Honest.CycleHost
import BinaryJoltQed.Piop.Composition.Proofs.Honest.GatherSlots
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Preparation
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace

/-!
# The registered gathers through the shared record draw

The slot prefix fixes the pending gathers. The cycle host then supplies the points
for both record preparation and the memory claims.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Verifier.Transcript Hosted Integer Integer.Bridge
open Router Reduce.Ports Reduce.Cycles

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {bundle : OracleBundle}

-- The cycle output projects both the native router values and the dependent record input.
set_option maxHeartbeats 1400000 in
/-- The joint gathers pass the link targets and the prepared record claims to memory. -/
theorem LivePlan.registered_prefix (live : LivePlan inst) {read : bundle.Data → Witness shape}
    (view : BridgeView bundle)
    (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
      (committedTable view))
    (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
    (input : Slots.Input ⟨view.logT⟩) (opening : LastOpening (committedTable view))
    (matched : live.Matches read view) (data : bundle.Data)
    (honest : HonestProverInput inst (read data)) (ordered : ReadPlanMatches view reads.get)
    (truth : (view.registration.endpointValues, data) ∈ coverageInputLanguage view)
    (slotTruth : (input, data) ∈ Slots.inputLanguage (Slots.NativeRouting.configured
      (machineTables (bundle := bundle) view.bytecode view.trace view.straddles) view.straddleLoad))
    (ports : PortRecords (placement.tables data) (view.straddles data))
    (straddleRecords : Constraints.Run.StraddleRecordsHold view.bytecode.configuration
      view.admitted.widths (fieldTable (view.trace data)) (view.straddles data) view.bytecode.pub)
    (afterPreparation :
      let geometry := portGeometry inst view.straddleLoad view.straddleStore
      ∀ (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
          (record : SlotRecord view),
        let host := gatherHost inst view placement coverage record reads
        ∀ (linked : Cycles.LinkedStatement Unit (linkPhase geometry)) (point : Fin view.logT → F128),
          let router := routerClaims geometry record.projectInput point
            (host.native.batch.openingAt linked point data) linked
            (host.straddles.openingAt linked point data)
          ∀ prepared : RecordPreparationInput view.sourceCount reads.length ×
              RecordPreparation view certificate reads.length,
            host.native.pendingLinks record.projectInput.slotPoint linked.links data →
            (prepared, data) ∈ recordPreparationOutputLanguage view certificate host.weights
              (prefixHead wordBits router.slot) router.cycle reads.get →
            (memory view.bytecode placement view.trace router fun claims =>
              let bytecode : BytecodeHost bundle :=
                ⟨view, view.admitted.dims.bytecode.1, certificate, host.weights,
                  prepared.2.pointerDraws, schedule placement,
                  congrArg PortGeometry.logCycles placement.dimensions, placement.ram, rfl, rfl⟩
              let projected := bytecode.projectInput (claims.bytecode bytecode.occupancy)
                claims.ports reads.get prepared
              Batches.applyBatch bytecode.batch.run projected.1
                  (PhaseMap.hosted .memoryBytecode (2 + bytecode.schedule.occupied.toNat)) fun output =>
                let tensors := portTensors placement claims.ports output.2.2.1.2 1
                  (shape := bytecode.batch.shape) (shapes := bytecode.batch.shapes) output.2.2.2
                let integer := List.ofFn (bytecode.finish output) ++
                  endpoints.advice.map (live.physical.adviceClaim (committedTable view))
                claims.reduction (bytecode.batch.addressOutput output) projected.2 integer tensors
                  opening).CompleteAt data) :
    (live.registered view placement certificate reads endpoints input opening).CompleteAt data := by
  unfold LivePlan.registered
  extract_lets geometry tables routing
  refine Batches.complete_step fun registration hr => ?_
  obtain ⟨accepted, kept, registered, _⟩ := gather_coverage_complete view data truth registration hr
  refine ⟨accepted, ?_⟩
  rw [kept]
  let coverage := registration.2.1.1.1
  refine Batches.complete_step fun prefixRun hp => ?_
  obtain ⟨accepted, kept, pending, slots, _, reported, projected⟩ :=
    gather_slots_complete view routing coverage input data
      (Slots.configured_initial tables view.straddleLoad)
      (Slots.configured_terminal tables view.straddleLoad) slotTruth registered prefixRun hp
  refine ⟨accepted, ?_⟩
  rw [kept]
  let record := prefixRun.2.1.1.1
  let host := gatherHost inst view placement coverage record reads
  have checked := honest.nativeChecks live.mask matched.native (view.trace data)
    (matched.commitment.trace data)
  have families := honest_links (bundle := bundle) view.bytecode geometry
    (congrArg PortGeometry.logCycles placement.dimensions) view.trace view.straddles
    placement.tables record.projectInput true data (checked.equations 0).bytecodeRow
    straddleRecords ports
  refine Batches.complete_step fun cycleRun hc => ?_
  obtain ⟨accepted, kept, valid, linked, point, values, built, targets⟩ :=
    gather_cycles_complete view placement coverage record reads data live matched live.mask ordered
      slots reported projected pending families cycleRun hc
  refine ⟨accepted, ?_⟩
  rw [kept, built]
  rw [built] at valid
  have agree := gather_openings live view matched placement coverage record reads ordered
  refine Batches.complete_step fun preparation hd => ?_
  obtain ⟨accepted, kept, prepared⟩ :=
    prepare_shared_honest host certificate () _ data agree valid (live.pointer_hot matched data honest)
      (live.parity matched data honest) preparation hd
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact afterPreparation coverage record linked point _ targets prepared

end BinaryJoltQed.Piop.Composition
