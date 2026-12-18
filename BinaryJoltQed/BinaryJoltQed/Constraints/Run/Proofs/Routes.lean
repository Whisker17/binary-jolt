import BinaryJoltQed.Constraints.Run.Proofs.Columns
import BinaryJoltQed.Constraints.Run.Proofs.Memory

/-!
# Routed columns over a field of characteristic two

At a selected row the five router sums give the lane bits together with the correction for
a crossing access.
-/

namespace BinaryJoltQed.Constraints.Run.Routing

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i (Word StraddleRecord)
open Protocol (boolTable laneParts posDigit posDigit_lt)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode LaneRouter ofBool)
open Protocol.Routes hiding laneRoute

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
  (j : Fin T) (low : Word) (cfg : Configuration) (occupied : Bool)

variable {k : Fin (2 ^ logKBytecode widths)} {row : BytecodeRow}
  (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
    Protocol.Tables.fetch widths (boolTable B) f j = f k)
  (hs : StoresRow cfg pub k row)
  (hot : Protocol.Tables.OneHot (B j) (Protocol.Layout.posChunkStart 0) 3)

include hf hs hot in
/-- At a selected row the five router sums give the lane bits and the crossing correction. -/
theorem selected_column (ha : cfg.ap = false)
    (high : Protocol.Tables.OneHot (B j) (Protocol.Layout.posChunkStart 1) 3)
    (c : Fin 448) (ok : c.val = crossingColumn ∨
      (occupied = false → crossingBit cfg B widths pub j = true →
        stores (laneRow cfg B widths pub j) = true)) :
    routedWitness widths (boolTable B) records pub (laneRoute cfg widths low occupied) c j =
      ofBool ((laneWitness records B widths pub cfg low j).column c.val) +
      if c.val = crossingColumn then crossingCorrection cfg B widths records pub j else 0 := by
  obtain ⟨q,v,hidx,hv,hq⟩ := hs.variant
  have mem : v ∈ cfg.variants := List.mem_of_getElem? hidx
  have fetched := (fetched_variant hs hf).trans hv
  have store : Protocol.Tables.store widths (boolTable B) pub j = ofBool (isStore v) := by
    simp only [Protocol.Tables.store, hf, hs.store, store_digit cfg, bind_eq hv, bindsStoreValue]
  obtain ⟨shift,cmp,branch⟩ :=
    static_terms B widths records pub j low cfg occupied hf hs hot high ha hv mem c
  have memory := memory_term B widths records pub j low cfg occupied hf hs hot c hv ok
  have variant := variant_term B widths records pub j low cfg occupied ha c hot hf hq hidx fetched
  have rail := rails B widths records pub j low cfg ha mem store q.val c.val
  have ordinaryValue := ordinary_columns B widths records pub j low cfg ha mem store q.val c.val
  have lane := lane_bits low cfg ha mem fetched (laneBase records B widths pub j) (laneParts B widths j) c
  have hex : (laneRow cfg B widths pub j).exit = false := rfl
  have rd : (laneBase records B widths pub j).rdWriteValue =
      (Protocol.laneBase B widths pub j).rdWriteValue := rfl
  have pc : (laneBase records B widths pub j).nextPc = (Protocol.laneBase B widths pub j).nextPc := rfl
  simp only [hex, exitOutput_false, bitAt_zero_bv, add_zero, rd, pc] at lane
  simp only [routedWitness, mul_assoc]
  change (∑ r, term B widths records pub j low cfg occupied c r) + _ = _
  rw [sum_laneRouter, variant, shift, memory, cmp, branch, ordinaryValue, laneWitness, lane]
  unfold words at rail ⊢
  linear_combination rail + control_correction c.val

open Protocol.Tables (bitHom mapTable map_ofBool select_map source_map
  rdPre_map incTable_map ramRa_map ramVal_map embed_eq_mapTable)

variable {F : Type} [Field F] [CharP F 2]

/-- The adjusted RAM history and both family counts commute with the bit embedding. -/
theorem configured_source_map (increment : RecordIncrementEq) (r : LaneRouter)
    (s : Fin (2 ^ sourceBits cfg.zicclsm r)) :
    source widths (mapTable bitHom (boolTable B)) records pub cfg.zicclsm occupied r s j =
      (bitHom (source widths (boolTable B) records pub cfg.zicclsm occupied r s j) : F) := by
  cases r with
  | shift => exact source_map bitHom widths (boolTable B) pub .shift s j
  | compare => exact source_map bitHom widths (boolTable B) pub .compare s j
  | branch => exact source_map bitHom widths (boolTable B) pub .branch s j
  | variant =>
    simp only [source, map_add, apply_ite bitHom, familyCount, map_natCast, map_zero]
    exact congrArg (· + _ + _) (source_map bitHom widths (boolTable B) pub .variant s j)
  | memory =>
    have read : ∀ i, ramRead widths (mapTable bitHom (boolTable B)) records pub i j =
        (bitHom (ramRead widths (boolTable B) records pub i j) : F) := by
      intro i
      simp only [ramRead, ramVal, map_sum, map_add, map_mul, ramRa_map, ramVal_map,
        Protocol.Tables.map_indicator, increment F, increment (ZMod 2), map_ofBool]
    simp only [source, read, rdPre_map, incTable_map, apply_ite bitHom, map_zero]

/-- The entire configured tensor evaluation commutes with the bit embedding. -/
theorem witness_map (increment : RecordIncrementEq) (c : Fin 448) :
    routedWitness widths (fun j y => ofBool (B j y)) records pub
      (laneRoute cfg widths low occupied) c j =
    (bitHom (routedWitness widths (boolTable B) records pub
      (laneRoute cfg widths low occupied) c j) : F) := by
  rw [embed_eq_mapTable]
  simp only [routedWitness, map_add, map_sum, map_mul, map_ofBool, Protocol.Tables.map_indicator, select_map,
    show (laneRoute cfg widths low occupied).straddleLoad = occupied from rfl,
    configured_source_map B widths records pub j cfg occupied increment]

/-- The field identity holds at the crossing column even before load admission. -/
theorem column (increment : RecordIncrementEq) (ha : cfg.ap = false)
    (chunks : ∀ d ∈ Protocol.Layout.constraintChunks widths, Protocol.Tables.OneHot (B j) d.1 d.2)
    (stored : ∃ (k : Fin (2 ^ logKBytecode widths)) (row : BytecodeRow),
      Protocol.Layout.bytecodeIndex widths (B j) = k.val ∧ StoresRow cfg pub k row)
    (c : Fin 448) (ok : c.val = crossingColumn ∨
      (occupied = false → crossingBit cfg B widths pub j = true →
        stores (laneRow cfg B widths pub j) = true)) :
    routedWitness widths (fun j y => (ofBool (B j y) : F)) records pub
        (laneRoute cfg widths low occupied) c j =
      ofBool ((laneWitness records B widths pub cfg low j).column c.val) +
        (if c.val = crossingColumn then crossingCorrection cfg B widths records pub j else 0) ∧
    (cfg.zicclsm = true → (laneWitness records B widths pub cfg low j).column crossingColumn = false) := by
  obtain ⟨⟨i,hi⟩,row,idx,stored⟩ := stored
  simp only at idx
  subst i
  obtain ⟨_,fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j
    (fun d hd => chunks d (by simp [Protocol.Layout.constraintChunks, hd]))
  have read : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Protocol.Tables.fetch widths (boolTable B) f j = f ⟨_,hi⟩ := fun f => fetch f
  constructor
  · rw [witness_map B widths records pub j low cfg occupied increment,
      selected_column B widths records pub j low cfg occupied read stored
        (chunks (Protocol.Layout.posChunkStart 0, 3) (by simp [Protocol.Layout.constraintChunks])) ha
        (chunks (Protocol.Layout.posChunkStart 1, 3) (by simp [Protocol.Layout.constraintChunks])) c ok]
    simp only [map_add, map_ofBool, crossingCorrection, apply_ite bitHom, familyCount, map_natCast,
      map_zero]
  · obtain ⟨q,v,hidx,hv,_⟩ := stored.variant
    have mem : v ∈ cfg.variants := List.mem_of_getElem? hidx
    intro hz
    exact lane_crossing B widths records pub j low cfg ha mem hz ((fetched_variant stored read).trans hv)

end BinaryJoltQed.Constraints.Run.Routing
