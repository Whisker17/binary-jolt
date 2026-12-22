import BinaryJoltQed.Piop.Composition.Defs.Memory.Bytecode
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Tensors

/-!
# Cycle reduction and opening after the joint bytecode batch

The integer claims precede the store increment and both crossing families' fields.
Without an integer reservation the batch omits the bridge and the integer tensors.

## Main definitions

* `CycleSource.finish` supplies the native input and both groups of extra claims.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles Integer.Bridge
open Reduce.Cycles Reduce.Ports.Epoch1

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {host : JoinHost admitted oracles}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

/-- The claims still to be opened for M. The read fold is absent on an empty read plan. -/
structure IntegerClaims {bundle : OracleBundle} (view : TableView admitted bundle) where
  /-- A claim on the word columns, if M used those reads. -/
  bridge : Option (AddedColumnClaim 256)
  /-- The record member's claims followed by the pending advice claims. -/
  tensors : List (TensorClaim view)

namespace CycleSource

variable (source : CycleSource host placement) (cycle : CycleResult host source.links placement)
    (claims : MemoryClaims (geometry := portGeometry placement.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records))

/-- Reduce the native and extra claims and check the original and pending openings.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
def finish (output : Memory.Bytecode.ConfiguredOutput admitted source.native
      (bytecodeOccupancy placement.frame))
    (integer : placement.frame.placement.integer.isSome = true → IntegerClaims view)
    (draws : Draws (.ofPlaced placement.frame))
    (point : (family : Reduce.Ports.StraddleFamily) →
      Fin ((Geometry.ofPlaced placement.frame).recordBits family + 1) → F128)
    (fields : (family : Reduce.Ports.StraddleFamily) →
      Fin (fieldPlan (.ofPlaced placement.frame) family).length → F128)
    (opening : LastOpening view) : Batches oracles.bundle :=
  let packet := source.packet cycle claims draws point fields
  let added := source.addedColumns cycle (fun h => (integer h).bridge)
  let first := if h : placement.frame.placement.integer.isSome then (integer h).tensors else []
  let families := first ++ packet.tensors placement
  let shape := reductionShape admitted added.length families.length
  let input : Reduce.Cycles.ConfiguredInput view shape :=
    { base := source.nativeInput cycle claims output
      added := fun index =>
        let claim := added.get index
        ⟨fun column => if within : column.val < 256 then claim.columnWeight ⟨column, within⟩
          else 0, claim.value⟩
      family := fun index => families.get (Fin.cast (by
        simp [shape, reductionShape, familySize]; split <;> simp_all) index) }
  Batches.applyBatch (reduceCycles view shape) input (PhaseMap.hosted .reduceCycles 2) fun result =>
    LastOpening.run shape result opening

end CycleSource

end BinaryJoltQed.Piop.Composition.Epoch1
