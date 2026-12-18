import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Bridge
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Memory
import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Mirror

/-!
# The live suffix after the router and record draws

At a fixed gathered output the memory and reduction batches authenticate the pending
record preparation, the router values and the chunk mirrors. The suffix also preserves
any fixed consequence of the reduction, including the advice and auxiliary openings.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.LivePlan

open Interactive Interaction Hosted Integer Integer.Bridge Verifier.Transcript
  Reduce.Ports Reduce.Cycles Memory

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {O : OracleBundle}
  (live : LivePlan inst) (view : BridgeView O)
  (placement : PortPlacement (portGeometry inst view.straddleLoad view.straddleStore)
    (committedTable view))
  (certificate : PointerCertificateView view) (reads : List BridgeRead) (endpoints : MEndpoints)
  (opening : LastOpening (committedTable view))

def tail (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (router : RouterClaims view.admitted (portGeometry inst view.straddleLoad view.straddleStore))
    (prepared : RecordPreparationInput view.sourceCount reads.length ×
      RecordPreparation view certificate reads.length) : Batches O :=
  memory view.bytecode placement view.trace router fun claims =>
    let bytecode : BytecodeHost O :=
      ⟨view, view.admitted.dims.bytecode.1, certificate, weights, prepared.2.pointerDraws,
        schedule placement, congrArg PortGeometry.logCycles placement.dimensions,
        placement.ram, rfl, rfl⟩
    let projected := bytecode.projectInput (claims.bytecode bytecode.occupancy)
      claims.ports reads.get prepared
    Batches.applyBatch bytecode.batch.run projected.1
        (PhaseMap.hosted .memoryBytecode (2 + bytecode.schedule.occupied.toNat)) fun output =>
      let tensors := portTensors placement claims.ports output.2.2.1.2 1
        (shape := bytecode.batch.shape) (shapes := bytecode.batch.shapes) output.2.2.2
      let integer := List.ofFn (bytecode.finish output) ++
        endpoints.advice.map (live.physical.adviceClaim (committedTable view))
      claims.reduction (bytecode.batch.addressOutput output) projected.2 integer tensors opening

def tailSound (d : O.Data) (addressFailure : Prop) : Prop :=
  ∀ (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (router : RouterClaims view.admitted (portGeometry inst view.straddleLoad view.straddleStore))
    (prepared : RecordPreparationInput view.sourceCount reads.length ×
      RecordPreparation view certificate reads.length),
    let bytecode : BytecodeHost O :=
      ⟨view, view.admitted.dims.bytecode.1, certificate, weights, prepared.2.pointerDraws,
        schedule placement, congrArg PortGeometry.logCycles placement.dimensions,
        placement.ram, rfl, rfl⟩
    let advice := endpoints.advice.map (live.physical.adviceClaim (committedTable view))
    let rest := live.tail view placement certificate reads endpoints opening weights router prepared
    router.cells.isSome = !(occupiedFamilies (portGeometry inst view.straddleLoad view.straddleStore)).isEmpty →
    (∀ P : Prop,
      (∀ (claims : MemoryClaims view.bytecode placement)
        (out : Bytecode.ConfiguredOutput view.admitted view.bytecode bytecode.occupancy)
        (pointers tensors : List (TensorClaim (committedTable view))),
        let projected := bytecode.projectInput (claims.bytecode bytecode.occupancy)
          claims.ports reads.get prepared
        claims.router = router →
        out.points = (claims.bytecode bytecode.occupancy).base.points →
        Reduced claims out projected.2 (pointers ++ advice) tensors opening d → P) →
      rest.Proves shape d
        ((prepared,d) ∈ recordPreparationOutputLanguage view certificate weights
          (prefixHead wordBits router.slot) router.cycle reads.get ∧
        MemoryFacts view.bytecode placement (view.trace d) (view.straddles d) d router ∧
        RouterMirrors (view.trace d) router.slot router.cycle ∧ P)) ∧
    (addressFailure → rest.Proves shape d False)

end BinaryJoltQed.Piop.Composition.Configured.LivePlan
