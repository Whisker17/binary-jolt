import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Members
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Terminals

/-!
# Cube sums of the epoch-1 record members

A member's summand substitutes the multilinear extension of each read into a product formula. At
a Boolean point every extension takes its table value, so the sum over the cube is the formula
evaluated on each row. A lane member also sums over the two lanes, whose coordinate comes first.

## Main results

* `recordMember_sum`: the sum of a member over the record window.
* `laneMember_sum`: the sum of a member over the lane and record window.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)

variable (geometry : Geometry) (family : StraddleFamily)

/-- **A record member sums its formula over the rows**, each read at lane zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
theorem recordMember_sum (shared : SharedPoints geometry.ports)
    (parameters : Parameters geometry family) (formula : RecordFormula geometry family)
    (tables : Tables geometry) :
    (recordMember geometry family shared parameters formula).sum tables =
      ∑ g : Vertex (geometry.recordBits family), MvPolynomial.eval
        (Sum.elim (fun read => RecordRead.atLane shared parameters (tables family g) 0 read)
          (vertexPoint g)) formula := by
  rw [Member.sum, cube_eval]
  refine Finset.sum_congr rfl fun g _ => ?_
  simp only [recordMember]
  symm
  apply Terminal.eval_formula
  intro read
  rw [eval_column]

/-- The leading Boolean coordinate is the lane, followed by the record bits. -/
theorem vertexPoint_cons {m : ℕ} (g : Vertex m) (lane : Fin 2) :
    vertexPoint (Fin.cons lane g) =
      (Fin.cons ((![0, 1] : Fin 2 → F128) lane) (vertexPoint g) : Fin (m + 1) → F128) := by
  funext i
  cases i using Fin.cases <;> simp [vertexPoint]

/-- A lifted public factor ignores the lane coordinate. -/
theorem eval_liftRecord {m : ℕ} (g : Vertex m) (lane : Fin 2)
    (p : MvPolynomial (Fin m) F128) :
    MvPolynomial.eval (vertexPoint (Fin.cons lane g)) (liftRecord p) =
      MvPolynomial.eval (vertexPoint g) p := by
  rw [liftRecord, MvPolynomial.eval_rename]
  rfl

/-- **A lane member sums its formula over both lanes and the rows**, the lane coordinate first.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
theorem laneMember_sum (shared : SharedPoints geometry.ports)
    (parameters : Parameters geometry family) (formula : LaneFormula geometry family)
    (tables : Tables geometry) :
    (laneMember geometry family shared parameters formula).sum tables =
      ∑ lane : Fin 2, ∑ g : Vertex (geometry.recordBits family), MvPolynomial.eval
        (Sum.elim (fun read => RecordRead.atLane shared parameters (tables family g) lane read)
          (Fin.cons ((![0, 1] : Fin 2 → F128) lane) (vertexPoint g) :
            Fin (geometry.recordBits family + 1) → F128)) formula := by
  rw [Member.sum, cube_eval, sum_slots, Finset.sum_comm]
  refine Finset.sum_congr rfl fun lane _ => Finset.sum_congr rfl fun g _ => ?_
  rw [← vertexPoint_cons]
  simp only [laneMember]
  symm
  apply Terminal.eval_formula
  intro read
  rw [eval_lane]

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
