import BinaryJoltQed.Piop.Composition.Defs.Reduction.Ordered
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Materialization
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Family

/-!
# Crossing claims as cycle-reduction tensors

Cycle reduction indexes each sheet by cycle and flattened column. The port members
use rank and cell instead. Reindexing and materialization give the same sum for
every binary commitment, including malformed indicators and nonzero padding.

## Main results

* `tensor_eval` equates the scalar products in the two indexings.
* `Packet.tensors_length` counts the actual claims passed to cycle reduction.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction Verifier Verifier.Transcript Reduce.Ports
open Reduce.Ports.Epoch1
open Reduce.Cycles (TableView TensorClaim)

variable {admitted : Admitted} {bundle : OracleBundle} {view : TableView admitted bundle}
    (p : Placement view)

/-- Compile a record claim into the committed column coordinates of the family member.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/pieces.rs::RecordPieces::new` -/
def tensor (claim : CellClaim (.ofPlaced p.frame)) : TensorClaim view where
  weight i j := placedWeight p.frame (family := claim.family) claim.weight
    (Fin.cast (congrArg (2 ^ ·) p.trace.symm) i)
    (Fin.cast (congrArg (fun n => 256 * 2 ^ n) p.sheets) j)
  value := claim.target

/-- The committed binary table evaluates the same functional before and after placement. -/
theorem tensor_eval (claim : CellClaim (.ofPlaced p.frame)) (data : bundle.Data)
    (binary : ∀ i j, view.cells data i j = 0 ∨ view.cells data i j = 1) :
    (∑ i, ∑ j, (tensor p claim).weight i j * view.cells data i j) =
      claim.eval (placedRows p.frame (p.bit data)) := by
  have h : ∀ i j, p.field data i j = 0 ∨ p.field data i j = 1 := fun _ _ => binary _ _
  refine Eq.trans ?_ (placedWeight_eval_binary p.frame (family := claim.family)
    claim.weight (p.field data) h)
  refine Fintype.sum_equiv (finCongr (congrArg (2 ^ ·) p.trace.symm)) _ _ fun i => ?_
  refine Fintype.sum_equiv (finCongr (congrArg (fun n => 256 * 2 ^ n) p.sheets)) _ _ fun j => ?_
  simp [tensor, Placement.field, finCongr]

/-- Map the ordered claims without regrouping them by family. -/
def Packet.tensors (packet : Packet (.ofPlaced p.frame)) : List (TensorClaim view) :=
  packet.ordered.map (tensor p)

/-- Cycle reduction draws exactly the number of coefficients that the ledger charges. -/
theorem Packet.tensors_length (packet : Packet (.ofPlaced p.frame)) :
    (packet.tensors p).length = crossingClaimCount (.ofPlaced p.frame) := by
  rw [tensors, List.length_map, packet.ordered_length]

/-- The store increment stays first, followed by the occupied families' fields. -/
theorem Packet.tensor_targets (packet : Packet (.ofPlaced p.frame)) :
    (packet.tensors p).map (·.value) =
      packet.delta.toList.map (·.target) ++
        (occupiedFamilies (portGeometry p.frame)).flatMap fun family =>
          List.ofFn (packet.fields family) := by
  simp only [tensors, ordered, List.map_append, List.map_map, List.map_flatMap,
    List.map_ofFn, Function.comp_def, tensor, deltaClaim, fieldClaim]
  rfl

end BinaryJoltQed.Piop.Composition.Epoch1
