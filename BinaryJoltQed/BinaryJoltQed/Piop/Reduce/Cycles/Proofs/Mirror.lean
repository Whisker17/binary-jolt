import BinaryJoltQed.Piop.Reduce.Cycles.Statements
import BinaryJoltQed.Run.Sound.Transfer

/-!
# Proofs about the mirror set and the machine tables

## Main definitions

None.

## Main statements

* `oneBitChunk_oneHot`: proof of `OneBitChunkOneHot` (Lemma E).
* `certifiedMirrorIndex_eq`: proof of `CertifiedMirrorIndexEq`.
* `mirrorIndexOpenings_eq`: proof of `MirrorIndexOpeningsEq`.
* `mirrorIndexOpenings_executable`: proof of `MirrorIndexOpeningsExecutable`.
* `mirrorClaim_iff_residualEval`: proof of `MirrorClaimIffResidualEval`.
* `chunksOneHot_of_mirrorResiduals`: proof of `ChunksOneHotOfMirrorResiduals`.
* `reduceCyclesEntries_of_mirrorResiduals`: proof of `ReduceCyclesEntriesOfMirrorResiduals`.
-/

namespace BinaryJoltQed.Piop.Reduce.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Reduce BinaryJoltQed.Verifier.Stages.Reduce.Cycles
open BinaryJoltQed.Exec

variable {adm : Admitted}

/-- A chunk of one-bit digits of a Boolean table is one-hot at every cycle. -/
theorem oneBitChunk_oneHot : OneBitChunkOneHot := by
  intro F _ _ T widths B c hwidth hbits j
  let s := chunkStartColumn widths c
  have hbit : Tables.column B j s = 0 ∨ Tables.column B j s = 1 := by
    unfold Tables.column
    split
    · exact hbits j _
    · exact Or.inl rfl
  unfold Tables.mirrorChunk
  unfold digitWidth at hwidth
  rw [hwidth]
  simp only [s, chunkStartColumn, Fin.getElem_fin] at hbit
  rcases hbit with hzero | hone
  · refine ⟨0, fun w => ?_⟩
    fin_cases w <;> simp [Tables.restoredEntry, hzero]
  · refine ⟨1, fun w => ?_⟩
    fin_cases w <;> simp [Tables.restoredEntry, hone, CharTwo.add_self_eq_zero]

/-- The certified mirror set lists the certified chunks in increasing order. -/
theorem certifiedMirrorIndex_eq : CertifiedMirrorIndexEq := by
  intro widths
  rw [List.ofFn_eq_map, mirrorIndex, Finset.listMap_orderEmbOfFin_finRange]
  apply List.SortedLT.eq_of_mem_iff (Finset.sortedLT_sort _)
  · exact ((List.sortedLT_finRange _).pairwise.filter _).sortedLT
  · simp [certifiedIndices, certifiedMirrorSet, digitWidth]

/-- The executable digit list at a layout index has exactly the requested coordinates. -/
private theorem digitPointsOf_get (record : StageInput adm)
    (c : Fin (Layout.constraintChunks adm.widths).length) :
    (digitPointsOf record)[c.val]? = some (List.ofFn (digitPoint record c)) := by
  have hlengths := map_length_digitPointsOf record
  have hlen : (digitPointsOf record).length = (Layout.constraintChunks adm.widths).length := by
    simpa using congrArg List.length hlengths
  have hc : c.val < (digitPointsOf record).length := by
    rw [hlen]
    exact c.isLt
  have hw : (digitPointsOf record)[c.val].length = digitWidth adm.widths c := by
    have h := congrArg (fun l : List ℕ => l[c.val]?) hlengths
    simpa [List.getElem?_eq_getElem hc, List.getElem?_eq_getElem c.isLt, digitWidth] using h
  rw [List.getElem?_eq_getElem hc]
  congr 1
  apply List.ext_getElem
  · simp [hw]
  · intro i hi _
    simp [digitPoint, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hc,
      List.getElem?_eq_getElem hi]

/-- Taking the cycle extension commutes with restoring a digit, including the affine zero. -/
private theorem mirrorChunk_mle {logT : ℕ} (widths : Layout.ChunkWidths)
    (B : Fin (2 ^ logT) → Fin 256 → F128) (r : Fin logT → F128)
    (c : Fin (Layout.constraintChunks widths).length) (v : Fin (2 ^ digitWidth widths c)) :
    Tables.mirrorChunk widths (fun _ : Fin 1 => fun y => ∑ j, Protocol.eq r (bits j) * B j y)
      c v 0 = EvalContext.mleAt r (Tables.mirrorChunk widths B c v) := by
  let row := fun _ : Fin 1 => fun y => EvalContext.mleAt r (fun j => B j y)
  have hcol (y : ℕ) :
      EvalContext.mleAt r (fun j => Tables.column B j y) = Tables.column row 0 y := by
    by_cases hy : y < 256 <;> simp [Tables.column, hy, row, EvalContext.mleAt]
  exact (mleAt_restoredEntry B r _ hcol (fun w => chunkStartColumn widths c + w - 1)
    (digitWidth widths c) v).symm

/-- Each mirror index's digit point and chunk values are those of its layout chunk. -/
theorem mirrorIndexOpenings_eq : MirrorIndexOpeningsEq := by
  intro admitted M record B r k
  let c := mirrorIndex M k
  have harray {n : ℕ} (v : Vector F128 n) : v.toArray = Array.ofFn (pointOf v) := by
    ext i <;> simp [pointOf]
  have hpoints : digitPointsOf record = layoutDigitPoints record := by
    simp only [digitPointsOf, digitPoints, harray, chunkPointsAt_ofFn, slicePt_ofFn,
      Array.toList_ofFn, layoutDigitPoints]
  refine ⟨hpoints ▸ digitPointsOf_get record c, ?_, ?_⟩
  · unfold chunkValueAt tableAt
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [mirrorChunk_mle, EvalContext.mleAt, Finset.mul_sum]
    simp only [mul_assoc]
  · unfold flippedChunkValueAt tableAt Tables.mirrorFlip
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [mirrorChunk_mle, EvalContext.mleAt, Finset.mul_sum]
    simp only [mul_assoc]

/-- Specialize the projection theorem to a single row to read either factor from its columns. -/
private theorem projection_of_row (record : StageInput adm) (columns : Vector F128 256)
    (c : Fin (Layout.constraintChunks adm.widths).length) (flip : Bool)
    (T : Fin (2 ^ digitWidth adm.widths c) → Fin 1 → F128)
    (hT : ∀ v j, T v j = Tables.mirrorChunk adm.widths (fun _ : Fin 1 => pointOf columns)
      c (if flip then v.rev else v) j) :
    let pair := (projections columns adm.widths (digitPointsOf record)).getD c.val (0, 0)
    (if flip then pair.2 else pair.1) = EvalContext.mleAt (digitPoint record c) (fun v => T v 0) := by
  let B := fun _ : Fin (2 ^ 0) => pointOf columns
  let r : Fin 0 → F128 := Fin.elim0
  have hcol (y : ℕ) (hy : y < Layout.width) :
      specOpening (some (BooleanTable.ofOne 0 fun j => Tables.column B j y)) (Array.ofFn r) =
        some (colAt columns y) := by
    have hy' : y < 256 := hy
    erw [specOpening_ofFn, BooleanTable.extension_ofOne]
    simp [EvalContext.mleAt, Protocol.eq, Tables.column, B, pointOf, colAt,
      Array.getD_eq_getD_getElem?, hy']
  have hproj := specOpening_projection B (Array.ofFn r) columns hcol adm.admissible
    (map_length_digitPointsOf record) c.isLt flip rfl T (by
      intro v j
      rw [hT]
      cases flip <;> rfl)
  rw [chunkPoint, digitPointsOf_get] at hproj
  simp only [← Array.toList_ofFn, Array.toArray_toList, ofFn_append_ofFn] at hproj
  erw [specOpening_ofFn, BooleanTable.extension_ofTwo] at hproj
  simpa [EvalContext.mleAt, Protocol.eq] using! (Option.some.inj hproj).symm

/-- The executable mirror openings are the protocol's chunk factors at the digit points. -/
theorem mirrorIndexOpenings_executable : MirrorIndexOpeningsExecutable := by
  intro admitted record message challenges unused draws out hrun k
  obtain ⟨-, rfl⟩ := run_replay hrun
  let c := mirrorIndex (certifiedMirrorSet admitted.widths) k
  have hindices := certifiedMirrorIndex_eq admitted.widths
  have hk : k.val < Batches.chunkCount admitted.widths := by
    unfold Batches.chunkCount
    rw [← hindices, List.length_ofFn]
    exact k.isLt
  have hindex : (certifiedIndices (Layout.constraintChunks admitted.widths))[k.val]'hk = c := by
    have hget := congrArg (fun l => l[k.val]?) hindices.symm
    unfold Batches.chunkCount at hk
    simpa [List.getElem?_eq_getElem hk, List.getElem?_ofFn, k.isLt, c] using hget
  have hpoint := digitPointsOf_get record c
  have hchunk := projection_of_row record message.columns c false
    (Tables.mirrorChunk admitted.widths (fun _ => pointOf message.columns) c) (fun _ _ => rfl)
  have hflip := projection_of_row record message.columns c true
    (Tables.mirrorFlip admitted.widths (fun _ => pointOf message.columns) c) (fun _ _ => rfl)
  simp only [Out.point, pointAt, Out.openings, chunkCount, hk, ↓reduceDIte, hindex,
    output_points, chunkPoint, hpoint]
  exact ⟨rfl, rfl, hchunk, hflip⟩

section Residual

open MvPolynomial

variable {F : Type} [Field F] [CharP F 2] {n t : ℕ}

/-- The equality weight of a Boolean vector uses its low-first integer index. -/
private theorem eval_eqPolynomial_bits (u : Fin n → F) (v : Fin n → Fin 2) :
    eval u (eqPolynomial (v : Fin n → F)) = Protocol.eq u (bits (finFunctionFinEquiv v)) := by
  change eqTilde (v : Fin n → F) u = _
  rw [← eq_eq_eqTilde]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [bits_finFunctionFinEquiv]
  exact add_right_comm _ _ _

/-- ArkLib's integer-indexed multilinear extension evaluates to the cycle sum. -/
private theorem eval_mleAt (u : Fin n → F) (f : Fin (2 ^ n) → F) :
    eval u (MLE' f) = EvalContext.mleAt u f := by
  rw [MLE', MLE_eval, EvalContext.mleAt, ← finFunctionFinEquiv.sum_comp]
  exact Finset.sum_congr rfl fun v _ => congrArg (· * f (finFunctionFinEquiv v))
    (eval_eqPolynomial_bits u v)

/-- Complementing every coordinate of the point reverses the integer-indexed table. -/
private theorem eval_flip_mle (u : Fin n → F) (f : Fin (2 ^ n) → F) :
    eval u (OneHotMirror.flip (MLE' f)) = EvalContext.mleAt u (fun v => f v.rev) := by
  have hcomp : (aeval (R := F) u).comp OneHotMirror.flip = aeval (fun i => 1 + u i) := by
    ext1 i
    simp [OneHotMirror.flip]
  have heval : eval u (OneHotMirror.flip (MLE' f)) = eval (fun i => 1 + u i) (MLE' f) :=
    DFunLike.congr_fun hcomp _
  rw [heval, eval_mleAt, EvalContext.mleAt, EvalContext.mleAt]
  refine Fintype.sum_equiv Fin.revPerm _ _ fun v => ?_
  rw [Fin.revPerm_apply, Fin.rev_rev]
  congr 1
  refine Finset.prod_congr rfl fun i _ => ?_
  have hbit : v.rev.val.testBit i.val = !v.val.testBit i.val := by
    change (BitVec.ofFin v).toFin.rev.val.testBit i.val = _
    rw [← BitVec.toFin_not]
    change (~~~BitVec.ofFin v).getLsbD i.val = !(BitVec.ofFin v).getLsbD i.val
    simp [i.isLt]
  simp only [bits, hbit, CharTwo.add_cancel_left]
  cases v.val.testBit i.val <;>
    simp [add_comm (1 : F) (u i), add_assoc, CharTwo.add_self_eq_zero]

/-- The batched mirror residual evaluates to the weighted product sum minus its target. -/
private theorem eval_batchedResidual (r : Fin t → F) (u : Fin n → F)
    (f : Fin (2 ^ t) → Fin (2 ^ n) → F) :
    eval (Sum.elim r u) (OneHotMirror.batchedResidual
      (fun j v => f (finFunctionFinEquiv j) (finFunctionFinEquiv v))) =
    EvalContext.mleAt r (fun j => EvalContext.mleAt u (f j) *
      EvalContext.mleAt u (fun v => f j v.rev)) - mirrorTarget u := by
  have hrow (j : Fin (2 ^ t)) :
      eval u (OneHotMirror.mirrorResidual (fun v => f j (finFunctionFinEquiv v))) =
        EvalContext.mleAt u (f j) * EvalContext.mleAt u (fun v => f j v.rev) - mirrorTarget u := by
    change eval u (MLE' (f j) * OneHotMirror.flip (MLE' (f j)) - OneHotMirror.target) = _
    rw [map_sub, map_mul, eval_mleAt, eval_flip_mle, mirrorTarget_eq_eval_target]
  simp only [OneHotMirror.batchedResidual, map_sum, map_mul, eval_rename, Sum.elim_comp_inl,
    Sum.elim_comp_inr, eval_eqPolynomial_bits, hrow, mul_sub, Finset.sum_sub_distrib]
  have hweight := Exec.mleAt_one r
  simp only [EvalContext.mleAt, mul_one] at hweight
  rw [← Finset.sum_mul, finFunctionFinEquiv.sum_comp (fun j => Protocol.eq r (bits j)),
    hweight, one_mul]
  congr 1
  exact finFunctionFinEquiv.sum_comp (fun j => Protocol.eq r (bits j) *
    (EvalContext.mleAt u (f j) * EvalContext.mleAt u (fun v => f j v.rev)))

end Residual

/-- A mirror claim holds exactly when the chunk's mirror residual vanishes at the drawn point. -/
theorem mirrorClaim_iff_residualEval : MirrorClaimIffResidualEval := by
  intro admitted M record B k
  let c := mirrorIndex M k
  let u := digitPoint record c
  let f := fun j v => Tables.mirrorChunk admitted.widths B c v j
  have hterms : termsSum B (chunkMirrorTerms M record (Pi.single k 1)) =
      EvalContext.mleAt (pointOf record.r₃) (fun j =>
        EvalContext.mleAt u (f j) * EvalContext.mleAt u (fun v => f j v.rev)) := by
    unfold termsSum EvalContext.mleAt
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [chunkMirrorTerms, List.map_map, ← Fin.sum_univ_def, Finset.sum_eq_single k]
    · simp only [Function.comp_apply, Pi.single_eq_same, one_mul, List.map_cons, List.map_nil,
        List.prod_cons, List.prod_nil, mul_one, CycleFactor.table]
      have hrow : sheetZero (B j) = B j := by
        funext y
        simp [sheetZero, y.isLt]
      rw [hrow]
      rfl
    · intro l _ hl
      simp [Pi.single_eq_of_ne hl]
    · simp
  have heval := eval_batchedResidual (pointOf record.r₃) u f
  rw [hterms, ← sub_eq_zero, ← heval]
  rfl

/-- Zero mirror residuals on the mirror set and a Boolean table give one-hot chunks. -/
theorem chunksOneHot_of_mirrorResiduals : ChunksOneHotOfMirrorResiduals := by
  intro F _ _ logT widths M B hbits hzero c j
  by_cases hc : c ∈ M.chunks
  · have hot := (OneHotMirror.batchedResidual_eq_zero_iff _).mp (hzero c hc)
    obtain ⟨v, hv⟩ := hot (finFunctionFinEquiv.symm j)
    refine ⟨finFunctionFinEquiv v, fun w => ?_⟩
    simpa [mirrorFamily, OneHotMirror.indicator, Equiv.symm_apply_eq] using
      congrFun hv (finFunctionFinEquiv.symm w)
  · exact oneBitChunk_oneHot widths B c (M.digitWidth_eq_one_of_not_mem c hc) hbits j

/-- Zero mirror residuals on the mirror set and a Boolean table give the entries of
`reduce.cycles`. -/
theorem reduceCyclesEntries_of_mirrorResiduals : ReduceCyclesEntriesOfMirrorResiduals := by
  classical
  intro F _ _ logT widths M B hbits hzero
  have hot := chunksOneHot_of_mirrorResiduals widths M B hbits hzero
  refine ⟨hot, fun j => ?_⟩
  let rows := Run.boolOf B
  have hembed : B = fun i y => (Tables.ofBool (rows i y) : F) := by
    funext i y
    rcases hbits i y with h | h <;> simp [rows, Run.boolOf, h, Tables.ofBool]
  have hmap := hembed.trans (Tables.embed_eq_mapTable rows)
  have hrows : ChunksOneHot widths (boolTable rows) := by
    intro c i
    obtain ⟨v, hv⟩ := hot c i
    refine ⟨v, fun w => Run.Sound.bitHom_injective (F := F) ?_⟩
    rw [← Tables.mirrorChunk_map, ← hmap, hv, Tables.map_indicator]
  have hram : ∀ c ∈ Layout.ramChunks widths, Tables.OneHot (rows j) c.1 c.2 := by
    intro c hc
    apply Run.Sound.oneHot_of_chunksOneHot widths rows hrows j
    simp [Layout.constraintChunks_eq, hc]
  obtain ⟨hlt, hselect⟩ := ramWordSelected_ramIndex (R := F) widths rows j hram
  rw [hembed]
  exact ⟨⟨_, hlt⟩, hselect⟩

end BinaryJoltQed.Piop.Reduce.Cycles
