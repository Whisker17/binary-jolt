import BinaryJoltQed.Constraints.Run.Proofs.MemoryBlock

/-!
# Selection of a memory access

Only the selected access kind and low position digit can contribute to either pass of the
memory router.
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

open Protocol.Configured (accessDigit)

/-- Every kind selected by a configured line belongs to its access catalogue. -/
theorem kind_mem (v : Variant) {a : AccessKind}
    (h : (v.lineFor cfg).access.bind (·.kind) = some a) : a ∈ cfg.accessKinds := by
  rw [Configuration.mem_accessKinds_iff]
  rw [Variant.lineFor_eq_withFlags] at h
  revert h
  cases cfg.zicclsm <;> cases cfg.ap <;> cases v <;> intro h <;> cases h <;> decide

include hf hs hot in
/-- A memory selector reads the stored access digit and the low position digit. -/
theorem memory_selector {p i : ℕ} (hp : p < 8) (hi : i < 16) :
    selAt widths (boolTable B) pub .memory j (p + 8 * i) =
      if p = posDigit B j 0 ∧ row.variant.bind (accessDigit cfg) = some i then 1 else 0 := by
  have hlt : p + 8 * i < 2 ^ LaneRouter.selectBits .memory := by
    simp only [LaneRouter.selectBits]; omega
  rw [selAt, natExt, dite_eq_left hlt]
  have hp₀ : ∀ w : Fin (2 ^ 3), Protocol.Tables.posTable (boolTable B) 0 w j =
      if w.val = posDigit B j 0 then 1 else 0 :=
    Protocol.posTable_oneHot (R := ZMod 2) B j 0 hot
  simp only [Protocol.Tables.select, hp₀, Protocol.Tables.accessKind, hf, hs.accessKind,
    Protocol.Tables.slice, Nat.reducePow, Nat.div_one, show (p + 8 * i) % 8 = p by omega,
    show (p + 8 * i) / 8 % 16 = i by omega]
  by_cases pos : p = posDigit B j 0 <;>
    by_cases digit : row.variant.bind (accessDigit cfg) = some i <;> simp [ofBool, pos, digit]

include hf hs hot in
/-- In either pass only the selected kind at the low digit can contribute. -/
theorem pass_sum (ctx : Context) (c : ℕ) (x : ℕ → ZMod 2) (cross : Bool)
    {v : Variant} (hv : row.variant = some v) :
    sparse x (selAt widths (boolTable B) pub .memory j) c (pass cfg ctx cross) =
      match (v.lineFor cfg).access.bind (·.kind) with
      | none => 0
      | some a => if Configured.skipsLoad cfg a (posDigit B j 0) = cross then
          values x c (memoryBlock cfg ctx a (posDigit B j 0)) else 0 := by
  let y := selAt widths (boolTable B) pub .memory j
  let block := fun a p => if Configured.skipsLoad cfg a p = cross then memoryBlock cfg ctx a p else []
  let val := fun a p => values x c (block a p)
  have oneKind : ∀ a ∈ cfg.accessKinds,
      sparse x y c ((List.range 8).flatMap (block a)) =
        if row.variant.bind (accessDigit cfg) = some (cfg.accessKinds.idxOf a) then
          val a (posDigit B j 0) else 0 := by
    intro a ha
    have hi := List.idxOf_lt_length_iff.mpr ha
    have size := cfg.accessKinds_length_le
    rw [sparse_flatMap]
    refine Eq.trans ?_ (sum_range_and_indicator _ _ (val a) (posDigit_lt B j 0))
    refine congrArg List.sum (List.map_congr_left fun p hp => ?_)
    have lt := List.mem_range.mp hp
    have hb : Block 1024 (p + 8 * cfg.accessKinds.idxOf a) (block a p) := by
      unfold block
      split
      · exact memory_block_bound cfg ctx a lt
      · simp [Block]
    rw [sparse_block x y c hb, show y _ = _ from memory_selector B widths pub j cfg hf hs hot
      lt (show cfg.accessKinds.idxOf a < 16 by omega)]
  change sparse x y c (cfg.accessKinds.flatMap fun a => (List.range 8).flatMap (block a)) = _
  rw [sparse_flatMap, List.map_congr_left oneKind]
  simp only [hv, Option.bind_some, accessDigit]
  cases hacc : (v.lineFor cfg).access.bind (·.kind) with
  | none => simp
  | some a =>
    have ha := kind_mem cfg v hacc
    simp only [Option.bind_some, Configuration.accessSelector, ha, ↓reduceIte, Option.some.injEq]
    trans val a (posDigit B j 0)
    · rw [← sum_list_indicator (fun a => val a (posDigit B j 0)) a cfg.accessKinds_nodup ha]
      refine congrArg List.sum (List.map_congr_left fun b _ => ?_)
      exact if_congr ((List.idxOf_inj ha).trans eq_comm) rfl rfl
    · unfold val block
      split <;> rfl

end BinaryJoltQed.Constraints.Run.Routing
