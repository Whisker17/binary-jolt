import BinaryJoltQed.Constraints.Run.Proofs.MemorySelect

/-!
# The two passes of the memory router

The two passes give the memory contribution for the selected row, including the case of a
skipped crossing load.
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

/-- The occupied memory tensor is the concatenation of the two complementary passes. -/
theorem memory_dense (c : Fin 448) :
    term B widths records pub j low cfg occupied c .memory =
      let ctx : Context := ⟨widths, low.toNat⟩
      let x := readSource B widths records pub j cfg occupied .memory
      let y := selAt widths (boolTable B) pub .memory j
      sparse x y c.val (pass cfg ctx false) +
        if occupied then sparse x y c.val (pass cfg ctx true) else 0 := by
  let ctx : Context := ⟨widths, low.toNat⟩
  let f := fun s => source widths (boolTable B) records pub cfg.zicclsm occupied .memory s j
  let g := fun h => Protocol.Tables.select widths (boolTable B) pub .memory h j
  have main : Fits (Configured.memoryToggles cfg ctx) := by
    rw [main_pass]; exact pass_fits cfg ctx false
  have extra : Fits (crossingLoadToggles cfg ctx) := pass_fits cfg ctx true
  have both : Fits (Configured.memoryToggles cfg ctx ++ crossingLoadToggles cfg ctx) :=
    fun e he => (List.mem_append.mp he).elim (main e) (extra e)
  have base := dense f g c main
  have full := dense f g c both
  dsimp only
  rw [← main_pass cfg, ← extra_pass cfg]
  cases occupied
  · rw [ite_eq_right (by decide : ¬ false = true), add_zero]
    exact base
  · rw [ite_eq_left (rfl : true = true)]
    refine full.trans ?_
    simp only [sparse, List.map_append, List.sum_append]
    rfl

/-- A skipped access is a crossing load, including a load to the zero register. -/
theorem skipped_load {a : AccessKind} (kind : row.accessKind cfg = some a) {p : ℕ}
    (skip : Configured.skipsLoad cfg a p = true) :
    row.crossesWord cfg p = true ∧ stores row = false := by
  simp only [Configured.skipsLoad, Bool.and_eq_true, Bool.not_eq_true'] at skip
  rw [BytecodeRow.crosses_word_eq, BytecodeRow.width_of_access_kind kind, ← store_digit cfg]
  have store : row.variant.any (Protocol.Configured.isStore cfg) = false := by
    unfold BytecodeRow.accessKind at kind
    cases hv : row.variant with
    | none => rfl
    | some v =>
      simp only [hv, Option.bind_some] at kind
      simp only [Option.any_some, Protocol.Configured.isStore, kind]
      have no := skip.1.2
      cases a <;> first | rfl | contradiction
  have width : Configured.accessWidth a = a.width := by cases a <;> rfl
  simp [store, skip.1.1, ← width, skip.2]

/-- Combine the two complementary tests without expanding their common value. -/
theorem combine_passes (skip occ : Bool) (x : ZMod 2) :
    (if skip = false then x else 0) + (if occ then if skip then x else 0 else 0) =
      if skip = true ∧ occ = false then 0 else x := by
  cases skip <;> cases occ <;> simp

include hf hs hot in
/-- A selected memory block is missing exactly for an unoccupied crossing load. -/
theorem selected_memory (c : Fin 448) {v : Variant} (hv : row.variant = some v) :
    term B widths records pub j low cfg occupied c .memory =
      match (v.lineFor cfg).access.bind (·.kind) with
      | none => 0
      | some a =>
        if Configured.skipsLoad cfg a (posDigit B j 0) = true ∧ occupied = false then 0
        else values (readSource B widths records pub j cfg occupied .memory) c.val
          (memoryBlock cfg ⟨widths,low.toNat⟩ a (posDigit B j 0)) := by
  refine (memory_dense B widths records pub j low cfg occupied c).trans ?_
  dsimp only
  rw [pass_sum B widths pub j cfg hf hs hot _ _ _ false hv,
    pass_sum B widths pub j cfg hf hs hot _ _ _ true hv]
  cases (v.lineFor cfg).access.bind (·.kind) with
  | none => simp
  | some a => exact combine_passes _ _ _

/-- At an available position the two placed forms compute both residual words. -/
theorem memory_values (ctx : Context) (c : ℕ) (a : AccessKind) {p : ℕ} (hp : p < 8)
    (live : ¬ (Configured.skipsLoad cfg a p = true ∧ occupied = false)) :
    values (readSource B widths records pub j cfg occupied .memory) c (memoryBlock cfg ctx a p) =
      bitAt 256 (((loadFormForTable cfg a).getD p []).eval (words B widths records pub j low cfg)) c +
      bitAt 320 (((storeFormForTable cfg a).getD p []).eval (words B widths records pub j low cfg)) c := by
  have enabled : Configured.skipsLoad cfg a p = true →
      cfg.zicclsm = true ∧ occupied = true := by
    intro h
    have ho : occupied = true := Bool.eq_true_of_not_eq_false (fun no => live ⟨h,no⟩)
    simp only [Configured.skipsLoad, Bool.and_eq_true] at h
    exact ⟨h.1.1, ho⟩
  obtain ⟨load,store⟩ := memory_checks cfg a hp
  rw [memoryBlock, values_append]
  exact congrArg₂ (· + ·)
    (memory_form B widths records pub j low cfg occupied ctx rdResidual _ c enabled load)
    (memory_form B widths records pub j low cfg occupied ctx ramResidual _ c enabled store)

/-- The load and increment outputs read only the block at the selected byte position. -/
theorem memory_outputs (s : Sources) (v : Variant) (c p : ℕ)
    (pos : (s .Pos).toNat % 8 = p) (x : AccessKind → ZMod 2)
    (missing : ∀ a, (v.lineFor cfg).access.bind (·.kind) = some a →
      Configured.skipsLoad cfg a p = true → occupied = false → c = crossingColumn)
    (live : ∀ a, ¬ (Configured.skipsLoad cfg a p = true ∧ occupied = false) →
      x a = bitAt 256 (((loadFormForTable cfg a).getD p []).eval s) c +
        bitAt 320 (((storeFormForTable cfg a).getD p []).eval s) c) :
    (match (v.lineFor cfg).access.bind (·.kind) with
    | none => 0
    | some a => if Configured.skipsLoad cfg a p = true ∧ occupied = false then 0 else x a) =
      bitAt 256 (loadOutput cfg v s) c + bitAt 320 (storeInc cfg v s) c := by
  simp only [loadOutput, storeInc, pos]
  cases acc : (v.lineFor cfg).access.bind (·.kind) with
  | none => simp
  | some a =>
    simp only [Option.map_some, Option.getD_some]
    split
    · rename_i miss
      rw [missing a acc miss.1 miss.2]
      simp [bitAt, crossingColumn, Lane.controlResidualColumn]
    · exact live a (by assumption)

include hf hs in
/-- The crossing equation can be read even before crossing loads are admitted. -/
theorem missing_column (c : Fin 448) {v : Variant} (hv : row.variant = some v)
    (ok : c.val = crossingColumn ∨ (occupied = false → crossingBit cfg B widths pub j = true →
      stores (laneRow cfg B widths pub j) = true)) :
    ∀ a, (v.lineFor cfg).access.bind (·.kind) = some a →
      Configured.skipsLoad cfg a (posDigit B j 0) = true → occupied = false →
      c.val = crossingColumn := by
    intro a acc skip absent
    have kind : (laneRow cfg B widths pub j).accessKind cfg = some a := by
      simp only [BytecodeRow.accessKind, fetched_variant hs hf, hv, Option.bind_some, acc]
    obtain ⟨cross,load⟩ := skipped_load cfg kind skip
    exact ok.resolve_right fun hadm => by
      have h := hadm absent (by rw [crossingBit, offset_eq]; exact cross)
      exact absurd (load.symm.trans h) (by decide)

/-- Position is a committed word independent of the configured memory history. -/
theorem position_low :
    ((words B widths records pub j low cfg) .Pos).toNat % 8 = posDigit B j 0 := by
  change ((laneParts B widths j).pos.zeroExtend 64).toNat % 8 = _
  rw [BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth,
    Nat.mod_eq_of_lt (show (laneParts B widths j).pos.toNat < 2 ^ 64 by
      have := Protocol.laneParts_pos_lt B widths j; omega)]
  exact offset_eq B widths j

include hf hs hot in
/-- A skipped crossing load cannot affect the control column, even before admission. -/
theorem memory_term (c : Fin 448) {v : Variant} (hv : row.variant = some v)
    (ok : c.val = crossingColumn ∨ (occupied = false → crossingBit cfg B widths pub j = true →
      stores (laneRow cfg B widths pub j) = true)) :
    term B widths records pub j low cfg occupied c .memory =
      bitAt 256 (loadOutput cfg v (words B widths records pub j low cfg)) c.val +
      bitAt 320 (storeInc cfg v (words B widths records pub j low cfg)) c.val := by
  have pos := position_low B widths records pub j low cfg
  have missing := missing_column B widths pub j cfg occupied hf hs c hv ok
  exact (selected_memory B widths records pub j low cfg occupied hf hs hot c hv).trans
    (memory_outputs cfg occupied _ v c.val _ pos
      (fun a => values (readSource B widths records pub j cfg occupied .memory) c.val
        (memoryBlock cfg ⟨widths,low.toNat⟩ a (posDigit B j 0)))
      missing (fun a => memory_values B widths records pub j low cfg occupied
        ⟨widths,low.toNat⟩ c.val a (posDigit_lt B j 0)))

end BinaryJoltQed.Constraints.Run.Routing
