import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Native
import BinaryJoltQed.Exec.FetchedOpenings

/-!
# Address openings as products over consecutive digit slices

The products of digit evaluations recover the folded bytecode address claim and the RAM address
openings at both cycle points.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Reduce BinaryJoltQed.Verifier.Stages.Reduce.Cycles
open BinaryJoltQed.Exec

variable {adm : Admitted} {n w T : ℕ}

/-- One restored digit evaluated at a list of address coordinates. -/
private def digitEval (B : Fin T → Fin 256 → F128) (j : Fin T)
    (p : ℕ × ℕ) (u : List F128) : F128 :=
  ∑ v : Fin (2 ^ p.2), Protocol.eq (fun h => u.getD h.val 0) (bits v) *
    Tables.restoredEntry B (fun a => p.1 + a - 1) p.2 v j

/-- The first digit consumes the low bits, leaving the quotient for the remaining chunks. -/
private theorem digit_product (B : Fin T → Fin 256 → F128) (j : Fin T) (u : Fin n → F128)
    (cs : List (ℕ × ℕ)) (o : ℕ) :
    (List.zipWith (digitEval B j) cs (EvalContext.chunkPoints u (cs.map Prod.snd) o)).prod =
      ∑ k ∈ Finset.range (2 ^ (cs.map Prod.snd).sum),
        eqN (EvalContext.coord u) o (cs.map Prod.snd).sum k * Tables.chunkProduct B cs k j := by
  induction cs generalizing o with
  | nil => simp [eqN, Tables.chunkProduct]
  | cons p cs ih =>
    obtain ⟨s, d⟩ := p
    have hhead : digitEval B j (s, d) ((List.range d).map fun i => EvalContext.coord u (o + i)) =
        ∑ v ∈ Finset.range (2 ^ d), eqN (EvalContext.coord u) o d v *
          Tables.restoredEntry B (fun a => s + a - 1) d v j := by
      rw [digitEval, ← Fin.sum_univ_eq_sum_range]
      refine Finset.sum_congr rfl fun v _ => ?_
      rw [eq_eqN _ o (EvalContext.coord u) (by
        intro i
        simp [List.getD_eq_getElem?_getD, i.isLt])]
    simp only [List.map_cons, List.sum_cons, EvalContext.chunkPoints, List.zipWith_cons_cons,
      List.prod_cons, hhead, ih]
    rw [pow_add, sum_range_mul, Finset.sum_mul_sum, Finset.sum_comm]
    refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun v hv => ?_
    have hv := Finset.mem_range.mp hv
    rw [eqN_split _ _ _ _ hv, Tables.chunkProduct, Nat.add_mul_mod_self_left,
      Nat.mod_eq_of_lt hv, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt hv,
      zero_add]
    ac_rfl

/-- The entire digit product is the address extension at the given cycle. -/
private theorem address_product (B : Fin T → Fin 256 → F128) (j : Fin T) (u : Fin n → F128)
    (cs : List (ℕ × ℕ)) (ws : List ℕ) (hcs : cs.map Prod.snd = ws) (hn : ws.sum = n) :
    (List.zipWith (digitEval B j) cs (EvalContext.chunkPoints u ws 0)).prod =
      ∑ k, Protocol.eq u (bits k) * Tables.chunkProduct B cs k j := by
  have h := digit_product B j u cs 0
  rw [hcs, hn, ← Fin.sum_univ_eq_sum_range] at h
  rw [h]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [eq_eqN _ 0 (EvalContext.coord u) (by intro i; simp [EvalContext.coord, i.isLt])]

/-- The executable lists are the successive slices of the two address points. -/
private theorem points_layout (i : StageInput adm) : digitPointsOf i = layoutDigitPoints i := by
  simp only [digitPointsOf, digitPoints, point_array, chunkPointsAt_ofFn, slicePt_ofFn,
    Array.toList_ofFn, layoutDigitPoints]

/-- The cycle factor reads its digit from sheet zero, in constraint order. -/
private theorem digit_factor (i : StageInput adm) (rows : Fin (2 ^ adm.logT) → Fin w → F128)
    (j : Fin (2 ^ adm.logT)) (c : Fin (Layout.constraintChunks adm.widths).length) :
    CycleFactor.table rows (.chunk c (digitPoint i c)) j =
      digitEval (fun l => sheetZero (rows l)) j (Layout.constraintChunks adm.widths)[c.val]
        ((layoutDigitPoints i).getD c.val []) := by
  rw [← points_layout]
  rfl

variable (i : StageInput adm) (rows : Fin (2 ^ adm.logT) → Fin w → F128)

/-- The leading constraint chunks reconstruct the program address opening. -/
private theorem bytecode_product (j : Fin (2 ^ adm.logT)) :
    ((bytecodeChunkFactors i).map fun factor => factor.table rows j).prod =
      ∑ k, Protocol.eq (pointOf i.aBc) (bits k) *
        Tables.bcRa adm.widths (fun l => sheetZero (rows l)) k j := by
  refine Eq.trans ?_ (address_product _ _ _ _ _ (map_snd_bytecodeChunks adm.widths) rfl)
  apply congrArg List.prod
  rw [bytecodeChunkFactors, List.map_map]
  apply List.ext_getElem
  · simp [Layout.bytecodeChunks, length_chunkPoints]
  · intro k hk _
    simp only [List.length_map, List.length_finRange] at hk
    simp only [List.getElem_map, Function.comp_apply, digit_factor, List.getElem_zipWith]
    simp [bytecodeChunk, layoutDigitPoints, List.getD_eq_getElem?_getD,
      Layout.constraintChunks_eq, Layout.bytecodeChunks, Layout.ramChunks,
      length_chunkPoints, hk, List.getElem_append_left, List.getElem?_append]

/-- RAM digits start immediately after the bytecode digits in constraint order. -/
private theorem ram_product (j : Fin (2 ^ adm.logT)) :
    ((ramChunkFactors i).map fun factor => factor.table rows j).prod =
      ∑ k, Protocol.eq (pointOf i.aRam) (bits k) *
        Tables.ramRa adm.widths (fun l => sheetZero (rows l)) k j := by
  refine Eq.trans ?_ (address_product _ _ _ _ _ (Tables.map_snd_ramChunks adm.widths) rfl)
  apply congrArg List.prod
  rw [ramChunkFactors, List.map_map]
  apply List.ext_getElem
  · simp [Layout.ramChunks, length_chunkPoints]
  · intro k hk _
    simp only [List.length_map, List.length_finRange] at hk
    simp only [List.getElem_map, Function.comp_apply, digit_factor, List.getElem_zipWith]
    simp [ramChunk, layoutDigitPoints, List.getD_eq_getElem?_getD,
      Layout.constraintChunks_eq, Layout.bytecodeChunks, Layout.ramChunks, length_chunkPoints, hk,
      List.getElem?_append]

/-- Exchange the sums over cycles and addresses, keeping each of the five public folds. -/
theorem bytecode_sum :
    termsSum rows (bytecodeReadCycleTerms i) = ∑ k, Protocol.eq (pointOf i.aBc) (bits k) *
      Tables.bytecodeAddressClaim adm.widths (fun j => sheetZero (rows j)) (foldOf i)
        (Tables.bytecodeCycleWeight (pointOf i.r₃) (pointOf i.r₄) (pointOf i.r₅)) k := by
  simp only [termsSum, bytecodeReadCycleTerms, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, add_zero, List.prod_cons, bytecode_product]
  simp only [CycleFactor.table,
    Tables.bytecodeAddressClaim, Tables.bytecodeWeighted, sum_bytecodeGroup,
    Tables.bytecodeCycleWeight, foldOf, Finset.mul_sum, Finset.sum_add_distrib, mul_add]
  simp only [add_assoc, mul_left_comm (Protocol.eq (pointOf i.aBc) _)]
  repeat' first | apply congrArg₂ (· + ·) | exact Finset.sum_comm

/-- The RAM member evaluates the same address at the two upstream cycle points. -/
theorem ram_sum (γ : Fin 2 → F128) :
    termsSum rows (ramRaProductTerms i γ) =
      γ 0 * tableAt (pointOf i.aRam) (pointOf i.r₄)
        (Tables.ramRa adm.widths (fun j => sheetZero (rows j))) +
      γ 1 * tableAt (pointOf i.aRam) (pointOf i.r₅)
        (Tables.ramRa adm.widths (fun j => sheetZero (rows j))) := by
  simp only [termsSum, ramRaProductTerms, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, add_zero, List.prod_cons, ram_product]
  simp only [CycleFactor.table, tableAt,
    Finset.mul_sum, Finset.sum_add_distrib, mul_assoc]
  apply congrArg₂ (· + ·) <;> rw [Finset.sum_comm] <;>
    simp only [mul_left_comm (Protocol.eq (pointOf i.aRam) _)]

end BinaryJoltQed.Piop.Reduce.Cycles
