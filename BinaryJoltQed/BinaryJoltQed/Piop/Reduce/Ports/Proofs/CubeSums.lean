import BinaryJoltQed.Piop.Reduce.Ports.Proofs.DegreeBounds
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemoryProofs
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.RouterProofs

/-!
# The link and memory sums on the Boolean grid

The degree bounds remove the guards before evaluation. Splitting off the low coordinate
gives the two lanes of a record, with the same cycle read in both.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript MvPolynomial

variable {O : OracleBundle} {g : PortGeometry} {f : StraddleFamily} {n : ℕ}

/-- Splitting off the low coordinate separates records from lanes. -/
theorem cube_lane (a : MvPolynomial (Fin (n + 1)) F128) :
    Hosted.cubeSum a = ∑ s : Vertex n, ∑ l : Fin 2, eval (vertexPoint (Fin.cons l s)) a :=
  sum_slots (fun v => eval (vertexPoint v) a)

/-- The record equality ignores the low coordinate. -/
private theorem eval_suffix (p : Fin n → F128) (s : Vertex n) (l : Fin 2) :
    eval (vertexPoint (Fin.cons l s)) (recordEquality p) = equalityWeight p (vertexPoint s) := by
  rw [recordEquality, eval_rename, eval_equality]
  rfl

local macro "evalColumns" : tactic => `(tactic|
  simp only [formulaPolynomial, map_sum, map_prod, map_mul, map_add,
    public_subst, read_subst, aeval_C, algebraMap_eq, eval_C, eval_column, eval_lane,
    eval_equality, eval_suffix, lane_eq])

/-- The selector sums exactly the flags multiplying the common cycle read. -/
theorem countSum : LinkCountSumEq := by
  intro O g f r v u d
  rw [(boundedCount g f r v u d).raw]
  unfold linkCountMember
  simp only [columnMember]
  rw [cube_eval]
  evalColumns
  simp only [RecordRow.selectorSum, cycleProduct, Finset.sum_mul]

/-- Only lane zero remains in the weighted record sum. -/
theorem weightsSum : LinkWeightsSum := by
  intro O g f r v u d
  rw [(boundedWeights g f r v u d).raw]
  unfold linkWeightsMember
  simp only [columnMember]
  rw [cube_lane]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [Fin.sum_univ_two]
  evalColumns
  simp [map_sub, vertexPoint, RecordRow.selectorSum, cycleProduct, Finset.sum_mul, Finset.mul_sum]

/-- Convert the value-form subtype into a guarded sum over all flags. -/
private theorem value_sum (f : StraddleFamily) (v : Fin f.flagCount → F128) :
    ∑ i : {j // f.hasValue j}, v i.val = ∑ j, if f.hasValue j then v j else 0 := by
  rw [← Finset.sum_filter]
  exact (Finset.sum_subtype _ (by simp) v).symm

/-- Distribute the three link coefficients over their respective columns. -/
theorem keySum : LinkTableSumEq := by
  intro O g f r v u d
  rw [(boundedTable g f r v u d).raw]
  unfold linkTableMember
  simp only [columnMember]
  rw [cube_eval]
  refine Finset.sum_congr rfl fun s _ => ?_
  evalColumns
  unfold recordKey
  rw [← value_sum f (fun h => (v d f s).flagValue h * valueForm h u.shared.wordBits (v d f s))]
  simp only [mul_add, Finset.mul_sum, ← Finset.sum_add_distrib]
  apply congrArg₂ (· + ·) <;> refine Finset.sum_congr rfl fun _ _ => ?_ <;> ring

/-- The old-word sum uses the comparison point's lane weight. -/
theorem oldSum : TableSum := by
  intro O g f v d u
  dsimp only
  rw [(boundedOld g f v u d).raw]
  unfold portTableMember
  simp only [columnMember]
  rw [cube_lane]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun l _ => ?_
  evalColumns
  simp only [RecordRow.selectorSum, Finset.mul_sum, Finset.sum_mul, mul_assoc]

/-- Summing the carry paths yields the RAM head at the selected lane. -/
theorem accessSum : AccessSum := by
  intro O g f v d u
  dsimp only
  rw [(boundedAccess g f (pointerReads g f) v u d).raw]
  unfold portAccessMember
  simp only [columnMember]
  rw [cube_lane]
  refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun l _ => ?_
  evalColumns
  simp only [RecordRow.selectorSum, cycleProduct, headValue, Finset.mul_sum, Finset.sum_mul,
    mul_assoc]
  exact Finset.sum_comm

/-- Expand the optional protection fold once, then sum its two shares separately. -/
theorem writeSum : PortWriteSumEq := by
  intro O g r v u p d
  rw [(boundedWrite g v u d r p).raw]
  unfold portWriteMember
  simp only [columnMember]
  rw [cube_lane]
  cases h : p.protectionWeight <;> simp only [Option.map, Option.getD, add_zero] <;>
    evalColumns
  · simp only [writeShare, cycleProduct, headValue, Finset.mul_sum]
  · simp only [writeShare, cycleProduct, headValue, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun l _ =>
      Finset.sum_congr rfl fun flag _ => Finset.sum_congr rfl fun term _ => ?_
    ring

end BinaryJoltQed.Piop.Reduce.Ports
