import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Reduction
import BinaryJoltQed.Piop.Composition.Proofs.Interfaces

/-!
# Digit points at the reduction boundary

The digit points in the final reduction are slices of the earlier address and slot points.
These equalities transfer sampled mirror residuals back to the bytecode and memory protocols.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Protocol EvalContext Reduce.Cycles Memory Verifier.Transcript
open private points_layout from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Addresses
open private digitPointsOf_get from BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Mirror
open private folds_at from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured

variable {a : Verifier.Admitted} {B : OracleBundle} {v : TableView a B}
  {g : Reduce.Ports.PortGeometry} {placement : Reduce.Ports.PortPlacement g v}
  {native : Bytecode.NativeConfiguration a} {occ : Bytecode.Occupancy}

private theorem chunk_coords {n : ℕ} (x : Fin n → F128) (ws : List ℕ) (i o : ℕ)
    (h : i < ws.length) :
    (chunkPoints x ws o)[i]? =
      some ((List.range ws[i]).map fun j => coord x (o + (ws.take i).sum + j)) := by
  induction ws generalizing i o with
  | nil => simp at h
  | cons w ws ih =>
    cases i with
    | zero => simp [chunkPoints]
    | succ i =>
      simp only [chunkPoints, List.getElem?_cons_succ, List.getElem_cons_succ,
        List.take_succ_cons, List.sum_cons]
      rw [ih i (o+w) (by simpa using h), Nat.add_assoc o w]

private theorem digit_bc (i : StageInput a) (c : Fin (Layout.constraintChunks a.widths).length)
    (hc : c.val < a.widths.bytecode.length) :
    digitPoint i c = fun h => Bytecode.addressCoordinate (pointOf i.aBc)
      (Bytecode.chunkOffset a.widths c + h.val) := by
  have points := digitPointsOf_get i c
  have size : c.val < (chunkPoints (pointOf i.aBc) a.widths.bytecode 0).length := by
    rwa [Exec.length_chunkPoints]
  rw [points_layout, layoutDigitPoints, List.append_assoc, List.getElem?_append_left size,
    chunk_coords _ _ _ _ hc, Option.some.injEq] at points
  have same : ((Layout.constraintChunks a.widths).map Prod.snd).take c.val =
      a.widths.bytecode.take c.val := by
    have layout (w : Layout.ChunkWidths) :
        (Layout.constraintChunks w).map Prod.snd =
          w.bytecode ++ ((Layout.ramChunks w).map Prod.snd ++ [3,3]) := by
      rw [Layout.constraintChunks, List.map_append, List.map_append, Exec.map_snd_bytecodeChunks,
        List.append_assoc]
      rfl
    rw [layout, List.take_append_of_le_length hc.le]
  have len := congrArg List.length points
  simp only [List.length_map, List.length_range, List.length_ofFn] at len
  funext h
  have he := congrArg (fun l : List F128 => l[h.val]?) points
  have hh : h.val < a.widths.bytecode[c.val] := len.symm ▸ h.isLt
  simp [hh, h.isLt] at he
  rw [Bytecode.chunkOffset, List.map_take, same]
  exact he.symm

theorem Reduced.bytecode {claims : MemoryClaims native placement}
    {out : Bytecode.ConfiguredOutput a native occ} {bridge integer ports opening d}
    (h : Reduced claims out bridge integer ports opening d)
    {trace : BitTable a} (rows : (fun j => sheetZero (v.traceRow d j)) = fieldTable trace)
    (points : out.points = (claims.bytecode occ).base.points) :
    (out, trace) ∈ Bytecode.configuredOutputLanguage a native occ := by
  have canonical := h.canonical
  have mirrors := h.mirrors
  rw [rows] at canonical mirrors
  have unpack {n : ℕ} (p : Fin n → F128) : pointOf (Vector.ofFn p) = p := by
    funext i
    simp [pointOf]
  constructor
  · have folds : foldOf (claims.nativeInput out) = fun group =>
        mleAt out.aBc (Bytecode.configuredFoldTable a native occ
          out.points out.coefficients group) := by
      funext group
      cases group <;> simp only [foldOf, MemoryClaims.nativeInput, bytecodeFolds,
        Vector.getElem_ofFn] <;> rfl
    have addr := canonical.1
    rw [folds] at addr
    simp only [MemoryClaims.nativeInput, unpack] at addr
    erw [unpack claims.reads.r₄, unpack claims.value.r₅] at addr
    change out.addressClaim = Bytecode.configuredAddressClaimAt a native occ
      out.points out.coefficients out.aBc trace
    rw [Bytecode.configured_address_claim_eq_opening a native occ out.points
      out.coefficients out.aBc trace, folds_at native occ out.points out.coefficients out.aBc]
    rw [points] at addr ⊢
    exact addr
  · intro c hc
    have residual := mirrors c hc.2
    rw [digit_bc _ c hc.1] at residual
    simp only [MemoryClaims.nativeInput, unpack] at residual
    unfold Bytecode.mirrorResidualAt
    dsimp only
    rw [points]
    exact residual

end BinaryJoltQed.Piop.Composition.Configured
