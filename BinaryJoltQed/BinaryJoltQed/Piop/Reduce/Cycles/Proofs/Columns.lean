import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Native

/-!
# Column functionals on the first sheet and added column claims

Unit coefficient vectors isolate the five claims on the first sheet and each additional column
claim.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Reduce
open BinaryJoltQed.Exec hiding columnWeight bitsColumnWeight

variable {adm : Admitted} {w n t : ℕ}

/-- Appending more chunks cannot reduce the number of occupied columns. -/
private theorem start_append_le (s : ℕ) (xs ys : List ℕ) :
    Layout.startAt s xs xs.length ≤ Layout.startAt s (xs ++ ys) (xs ++ ys).length := by
  induction xs generalizing s with
  | nil => exact Layout.le_startAt _ _ _
  | cons x xs ih =>
    simp only [List.cons_append, List.length_cons, Layout.startAt]
    exact ih _

/-- Admission puts all variant source columns in sheet zero. -/
private theorem variant_bound (adm : Admitted) : Tables.variantEnd adm.widths ≤ 256 :=
  (start_append_le Layout.fixedColumns adm.widths.ram adm.widths.bytecode).trans adm.admissible

/-- A window of consecutive indices can be summed starting at zero. -/
private theorem sum_window {N s d : ℕ} (h : s + d ≤ N) (f : ℕ → F128) :
    (∑ y ∈ Finset.range N, if s ≤ y ∧ y < s + d then f y else 0) =
      ∑ k ∈ Finset.range d, f (s + k) := by
  rw [← Finset.sum_filter, show (Finset.range N).filter (fun y => s ≤ y ∧ y < s + d) =
      Finset.Ico s (s + d) by ext; simp; omega, Finset.sum_Ico_eq_sum_range, Nat.add_sub_cancel_left]

/-- In a sum of column reads the first sheet agrees with the unbounded natural index. -/
private theorem column_read (rows : Fin t → Fin w → F128) (j : Fin t) (y : ℕ)
    (hy : y < 256) (hw : 256 ≤ w) :
    Tables.column (fun l => sheetZero (rows l)) j y = rows j ⟨y, by omega⟩ := by
  simp [Tables.column, sheetZero, hy, hy.trans_le hw]

/-- Rewrite a Boolean-cube sum with the executable integer equality kernel. -/
private theorem mle_range (p : Fin n → F128) (f : ℕ → F128) :
    EvalContext.mleAt p (fun v => f v.val) =
      ∑ v ∈ Finset.range (2 ^ n), EvalContext.eqAt p v * f v := by
  rw [EvalContext.mleAt, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun v _ => ?_
  simp [EvalContext.eqAt, Nat.mod_eq_of_lt v.isLt]

variable (rows : Fin t → Fin w → F128) (hw : 256 ≤ w) (j : Fin t)

include hw in
/-- The high half of the variant table contributes exactly the occupied variant columns. -/
private theorem variant_row (adm : Admitted) (p : Fin 10 → F128) (a : F128) :
    (∑ y : Fin w, (if y.val < Tables.variantEnd adm.widths then
      a * EvalContext.eqAt p (512 + y.val) else 0) * rows j y) =
    a * EvalContext.mleAt p (fun v => Tables.variantBits adm.widths
      (fun l => sheetZero (rows l)) v j) := by
  let B := fun l => sheetZero (rows l)
  let stop := Tables.variantEnd adm.widths
  have hs : stop ≤ 256 := variant_bound adm
  have hsum := mle_range p (fun v => if 512 ≤ v ∧ v - 512 < stop then
    Tables.column B j (v - 512) else 0)
  unfold Tables.variantBits
  rw [hsum]
  simp only [mul_ite, mul_zero, show ∀ v, (512 ≤ v ∧ v - 512 < stop) ↔
    (512 ≤ v ∧ v < 512 + stop) from fun _ => by omega]
  rw [sum_window (by omega : 512 + stop ≤ 2 ^ 10), Finset.mul_sum]
  let f := fun y => a * EvalContext.eqAt p (512 + y) * Tables.column B j y
  have hwindow := sum_window (show 0 + stop ≤ w by omega) f
  simp only [zero_add, Nat.zero_le, true_and] at hwindow
  rw [← Fin.sum_univ_eq_sum_range] at hwindow
  refine Eq.trans ?_ (hwindow.trans ?_)
  · refine Finset.sum_congr rfl fun y _ => ?_
    by_cases hy : y.val < stop
    · rw [ite_eq_left hy, ite_eq_left hy]
      unfold f B
      rw [column_read rows j _ (hy.trans_le hs) hw]
    · rw [ite_eq_right hy, ite_eq_right hy, zero_mul]
  · simp [f, mul_assoc]

include hw in
/-- The low 64 columns are the increment word. -/
private theorem inc_row (p : Fin 6 → F128) (a : F128) :
    (∑ y : Fin w, (if y.val < 64 then a * EvalContext.eqAt p y else 0) * rows j y) =
    a * EvalContext.mleAt p (fun v => Tables.incTable (fun l => sheetZero (rows l)) v j) := by
  let B := fun l => sheetZero (rows l)
  let f := fun y => a * EvalContext.eqAt p y * Tables.column B j y
  have hwindow := sum_window (show 0 + 64 ≤ w by omega) f
  simp only [zero_add, Nat.zero_le, true_and] at hwindow
  rw [← Fin.sum_univ_eq_sum_range] at hwindow
  refine Eq.trans ?_ (hwindow.trans ?_)
  · refine Finset.sum_congr rfl fun y _ => ?_
    by_cases hy : y.val < 64
    · rw [ite_eq_left hy, ite_eq_left hy]
      unfold f B
      rw [column_read rows j _ (by omega) hw]
    · rw [ite_eq_right hy, ite_eq_right hy, zero_mul]
  · rw [show EvalContext.mleAt p (fun v => Tables.incTable B v j) = _ from
      mle_range p (Tables.column B j), Finset.mul_sum]
    simp only [f, mul_assoc]
    rfl

include hw in
/-- The branch functional selects column 64. -/
private theorem branch_row (a : F128) :
    (∑ y : Fin w, (if y.val = 64 then a else 0) * rows j y) =
      a * Tables.sbTable (fun l => sheetZero (rows l)) j := by
  let k : Fin w := ⟨64, by omega⟩
  rw [Finset.sum_eq_single k]
  · rw [ite_eq_left (show k.val = 64 from rfl), Tables.sbTable, Layout.shouldBranchColumn,
      column_read rows j 64 (by decide) hw]
  · intro y _ hy
    rw [ite_eq_right (show y.val ≠ 64 from fun h => hy (Fin.ext h)), zero_mul]
  · simp

/-- Restoring the missing position digit contributes one additional equality weight. -/
private theorem restored_position (B : Fin t → Fin 256 → F128) (d : Fin 2) (p : Fin 3 → F128) :
    (∑ k ∈ Finset.range 7, (EvalContext.eqAt p (k + 1) + EvalContext.eqAt p 0) *
      Tables.column B j (Layout.posChunkStart d + k)) =
      EvalContext.mleAt p (fun v => Tables.posTable B d v j) + EvalContext.eqAt p 0 := by
  rw [show EvalContext.mleAt p (fun v => Tables.posTable B d v j) = _ from
    mle_range p (fun v => Tables.restoredEntry B (fun a => Layout.posChunkStart d + a - 1) 3 v j)]
  conv_rhs => rw [show (2 : ℕ) ^ 3 = 7 + 1 from rfl, Finset.sum_range_succ']
  simp only [Tables.restoredEntry, Nat.add_one_ne_zero, ↓reduceIte]
  rw [Finset.sum_Ico_eq_sum_range, show (2 : ℕ) ^ 3 - 1 = 7 from rfl]
  simp only [show ∀ s k : ℕ, s + (k + 1) - 1 = s + k from fun _ _ => by omega,
    show ∀ s k : ℕ, s + (1 + k) - 1 = s + k from fun _ _ => by omega,
    add_mul, Finset.sum_add_distrib, ← Finset.mul_sum, mul_add, mul_one, add_assoc]
  rw [add_left_comm (EvalContext.eqAt p 0) (_ * _), CharTwo.add_self_eq_zero, add_zero]

include hw in
/-- The seven stored position columns carry the corrected opening of the restored table. -/
private theorem position_row (d : Fin 2) (p : Fin 3 → F128) (a : F128) :
    let s := Layout.posChunkStart d
    (∑ y : Fin w, (if s ≤ y.val ∧ y.val < s + 7 then
      a * (EvalContext.eqAt p (y.val + 1 - s) + EvalContext.eqAt p 0) else 0) * rows j y) =
      a * (EvalContext.mleAt p (fun v => Tables.posTable (fun l => sheetZero (rows l)) d v j) +
        EvalContext.eqAt p 0) := by
  let s := Layout.posChunkStart d
  have hs : s + 7 ≤ 256 := by unfold s Layout.posChunkStart; omega
  let B := fun l => sheetZero (rows l)
  let f := fun y => a * (EvalContext.eqAt p (y + 1 - s) + EvalContext.eqAt p 0) * Tables.column B j y
  have hwindow := sum_window (hs.trans hw) f
  rw [← Fin.sum_univ_eq_sum_range] at hwindow
  dsimp only
  rw [← restored_position]
  refine Eq.trans ?_ (hwindow.trans ?_)
  · refine Finset.sum_congr rfl fun y _ => ?_
    by_cases hy : s ≤ y.val ∧ y.val < s + 7
    · rw [ite_eq_left hy, ite_eq_left hy]
      unfold f B
      rw [column_read rows j _ (hy.2.trans_le hs) hw]
    · rw [ite_eq_right hy, ite_eq_right hy, zero_mul]
  · rw [Finset.mul_sum]
    simp only [f, show ∀ k, s + k + 1 - s = k + 1 from fun _ => by omega, mul_assoc]
    rfl


include hw in
/-- On each cycle the column expansion is the sum of the five corrected functionals. -/
private theorem column_row (i : StageInput adm) (δ : Fin 5 → F128) (a b : F128) :
    let B := fun l => sheetZero (rows l)
    let x := pointOf i.x
    let p := EvalContext.slice x 6 3
    let q := EvalContext.slice x 9 3
    (∑ y : Fin w, bitsColumnWeight i δ a b y.val * rows j y) =
      δ 0 * a * EvalContext.mleAt (EvalContext.slice x 0 10)
        (fun v => Tables.variantBits adm.widths B v j) +
      δ 1 * a * (EvalContext.mleAt p (fun v => Tables.posTable B 0 v j) + EvalContext.eqAt p 0) +
      δ 2 * a * (EvalContext.mleAt q (fun v => Tables.posTable B 1 v j) + EvalContext.eqAt q 0) +
      δ 3 * a * Tables.sbTable B j +
      δ 4 * b * EvalContext.mleAt (EvalContext.slice x 0 6) (fun v => Tables.incTable B v j) := by
  dsimp only
  simp only [bitsColumnWeight, variantEnd, Widths.variantEnd_eq, Widths.toChunkWidths_ofChunkWidths,
    columnWeight, point_array, slicePt_ofFn, eqIndex_ofFn, Vector.getElem_ofFn,
    add_mul, Finset.sum_add_distrib]
  refine congrArg₂ (· + ·) ?_ (inc_row rows hw j _ _)
  refine congrArg₂ (· + ·) ?_ (branch_row rows hw j _)
  refine congrArg₂ (· + ·) ?_ (position_row rows hw j 1 _ _)
  exact congrArg₂ (· + ·) (variant_row rows hw j adm _ _) (position_row rows hw j 0 _ _)

/-- Summing row extensions gives the two-dimensional opening. -/
private theorem sum_table (p : Fin n → F128) (r : Fin t → F128)
    (B : Fin (2 ^ n) → Fin (2 ^ t) → F128) :
    (∑ j, Protocol.eq r (bits j) * EvalContext.mleAt p (fun v => B v j)) = tableAt p r B := by
  simp only [EvalContext.mleAt, tableAt, Finset.mul_sum, mul_assoc]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- The cycle equality weights preserve a constant correction. -/
private theorem sum_position (p : Fin 3 → F128) (r : Fin t → F128)
    (B : Fin (2 ^ 3) → Fin (2 ^ t) → F128) :
    (∑ j, Protocol.eq r (bits j) *
      (EvalContext.mleAt p (fun v => B v j) + EvalContext.eqAt p 0)) =
        tableAt p r B + EvalContext.eqAt p 0 := by
  have hone := Exec.mleAt_one r
  simp only [EvalContext.mleAt, mul_one] at hone
  simp only [mul_add, Finset.sum_add_distrib, sum_table, ← Finset.sum_mul, hone, one_mul]

section Claims

variable (i : StageInput adm) (R : Fin (2 ^ adm.logT) → Fin w → F128)

/-- At Boolean cycle points, factor evaluation reads that cycle's row. -/
private theorem sum_value (terms : List (FactorTerm adm w)) :
    termsSum R terms = ∑ j, termsValueAt (bits j) (R j) terms := by
  have h (j : Fin (2 ^ adm.logT)) (factor : CycleFactor adm w) :
      factor.table R j = factor.valueAt (bits j) (R j) := by cases factor <;> rfl
  simp only [termsSum, termsValueAt, h]
  rfl

include hw in
/-- The cycle sum of the bits member is the weighted sum of its five openings. -/
private theorem bits_sum (δ : Fin 5 → F128) :
    let B := fun j => sheetZero (R j)
    let x := pointOf i.x
    let r := pointOf i.r₃
    let s := pointOf i.r₅
    let p := EvalContext.slice x 6 3
    let q := EvalContext.slice x 9 3
    termsSum R (bitsReductionTerms i δ) =
      δ 0 * tableAt (EvalContext.slice x 0 10) r (Tables.variantBits adm.widths B) +
      δ 1 * (tableAt p r (Tables.posTable B 0) + EvalContext.eqAt p 0) +
      δ 2 * (tableAt q r (Tables.posTable B 1) + EvalContext.eqAt q 0) +
      δ 3 * (∑ j, Protocol.eq r (bits j) * Tables.sbTable B j) +
      δ 4 * tableAt (EvalContext.slice x 0 6) s (Tables.incTable B) := by
  dsimp only
  simp only [sum_value, bits_value, column_row R hw, Finset.sum_add_distrib, mul_assoc,
    ← Finset.mul_sum]
  rw [sum_table, sum_position, sum_position, sum_table]

include hw in
/-- Unit coefficients isolate each upstream claim, cancelling both position corrections. -/
theorem bits_claims :
    let B := fun j => sheetZero (R j)
    let x := pointOf i.x
    let r := pointOf i.r₃
    (∀ k : Fin 5, termsSum R (bitsReductionTerms i (Pi.single k 1)) =
      bitsReductionInput i (Pi.single k 1)) ↔
    i.claims.variantBits = tableAt (EvalContext.slice x 0 10) r (Tables.variantBits adm.widths B) ∧
    i.claims.posRa0 = tableAt (EvalContext.slice x 6 3) r (Tables.posTable B 0) ∧
    i.claims.posRa1 = tableAt (EvalContext.slice x 9 3) r (Tables.posTable B 1) ∧
    i.claims.shouldBranch = ∑ j, Protocol.eq r (bits j) * Tables.sbTable B j ∧
    i.claims.inc = tableAt (EvalContext.slice x 0 6) (pointOf i.r₅) (Tables.incTable B) := by
  dsimp only
  simp only [bits_sum hw i R, bitsReductionInput, point_array, slicePt_ofFn, eqIndex_ofFn]
  constructor
  · intro h
    refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · simpa [Pi.single_apply] using (h 0).symm
    · simpa [Pi.single_apply] using (h 1).symm
    · simpa [Pi.single_apply] using (h 2).symm
    · simpa [Pi.single_apply] using (h 3).symm
    · simpa [Pi.single_apply] using (h 4).symm
  · rintro ⟨hv, hp, hq, hb, hi⟩ k
    rw [hv, hp, hq, hb, hi]
    ring

/-- A unit coefficient selects one added claim across every trace column. -/
theorem added_sum {count : ℕ} (added : Fin count → AddedColumnClaim w) (k : Fin count) :
    termsSum R (addedClaimTerms i added (Pi.single k 1)) =
      ∑ j, Protocol.eq (pointOf i.r₃) (bits j) * ∑ y, (added k).columnWeight y * R j y := by
  unfold termsSum addedClaimTerms
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [List.map_flatMap, sum_flatMap_fin, Finset.sum_eq_single k]
  · rw [List.map_map, ← Fin.sum_univ_def, Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    simp [CycleFactor.table, mul_left_comm]
  · intro l _ hl
    rw [List.map_map, ← Fin.sum_univ_def]
    simp [Pi.single_eq_of_ne hl]
  · simp

end Claims

end BinaryJoltQed.Piop.Reduce.Cycles
