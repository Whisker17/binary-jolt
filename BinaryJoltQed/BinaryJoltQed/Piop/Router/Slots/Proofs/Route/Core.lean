import BinaryJoltQed.Piop.Router.Slots.Statements
import BinaryJoltQed.Protocol.Routes.Correct.Matches
import BinaryJoltQed.Protocol.Constraints.Bitness

/-!
# Reading the configured dense tensor as a sum of selected toggles

Sorting the route entries and cancelling equal pairs preserves their weighted sum in each
column over the binary field.
-/

namespace BinaryJoltQed.Piop.Router.Slots.Routing

open BinaryJoltQed.Bytecode BinaryJoltQed.Protocol BinaryJoltQed.Protocol.Routes
open BinaryJoltQed.Rv64i (StraddleRecord)
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

noncomputable section

/-- The source contribution at a column, before weighting by the selector. -/
def columnSum (f : ℕ → ZMod 2) (c : ℕ) (L : List Entry) : ZMod 2 :=
  (L.map fun e => if e.column = c then f e.source else 0).sum

/-- The source and selector contribution at a column. -/
def weighted (f g : ℕ → ZMod 2) (c : ℕ) (L : List Entry) : ZMod 2 :=
  (L.map fun e => if e.column = c then f e.source * g e.selector else 0).sum

/-- Contributions add when concatenating toggle lists. -/
theorem column_append (f : ℕ → ZMod 2) (c : ℕ) (L K : List Entry) :
    columnSum f c (L ++ K) = columnSum f c L + columnSum f c K := by
  simp [columnSum]

/-- Sum over the blocks produced by a builder. -/
theorem weighted_flatMap {α : Type} (f g : ℕ → ZMod 2) (c : ℕ)
    (L : List α) (build : α → List Entry) :
    weighted f g c (L.flatMap build) = (L.map fun a => weighted f g c (build a)).sum := by
  induction L with
  | nil => rfl
  | cons a L ih => simp [weighted, List.flatMap_cons] at ih ⊢; exact ih

/-- All entries of a block with one selector acquire the same scalar. -/
theorem weighted_block (f g : ℕ → ZMod 2) (c h : ℕ) (L : List Entry)
    (hs : ∀ e ∈ L, e.selector = h) :
    weighted f g c L = g h * columnSum f c L := by
  induction L with
  | nil => simp [weighted, columnSum]
  | cons e L ih =>
    specialize ih (fun x hx => hs x (List.mem_cons_of_mem _ hx))
    simp only [weighted, columnSum, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, hs e List.mem_cons_self, mul_add]
    split <;> ring

/-- A block fits the source field of the packed entry and has constant selector. -/
def Block (bound h : ℕ) (es : List Entry) : Prop :=
  ∀ e ∈ es, e.source < bound ∧ e.selector = h

/-- Concatenate blocks with the same selector. -/
theorem Block.append {b h : ℕ} {L K : List Entry} (hl : Block b h L) (hk : Block b h K) :
    Block b h (L ++ K) := by
  intro e he
  exact (List.mem_append.mp he).elim (hl e) (hk e)

/-- Flatten blocks with the same selector. -/
theorem blocks {α : Type} {b h : ℕ} {L : List α} {f : α → List Entry}
    (good : ∀ a ∈ L, Block b h (f a)) : Block b h (L.flatMap f) := by
  intro e he
  obtain ⟨a, ha, he⟩ := List.mem_flatMap.mp he
  exact good a ha e he

/-- Two packed entries in range have equal codes only if they coincide. -/
def Fits (L : List Entry) : Prop := ∀ e ∈ L, e.source < 1024 ∧ e.selector < 512

/-- Canceling even multiplicities preserves the weighted sum over any source width. -/
theorem dense {n m : ℕ} (f : Fin n → ZMod 2) (g : Fin m → ZMod 2)
    (c : Fin 448) (L : List Entry) (fits : Fits L) :
    ∑ s, ∑ h, ofBool ((cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).contains
      ⟨c.val, s.val, h.val⟩) * (f s * g h) = weighted (natExt f) (natExt g) c.val L := by
  have hinj : ∀ a ∈ L, ∀ b ∈ L, a.code = b.code → a = b :=
    fun a ha b hb => code_injective (fits a ha) (fits b hb)
  unfold weighted
  have key := sum_count_entries (n := n) (m := m)
    (fun x y => natExt f x * natExt g y) c.val L
  simp only [natExt_fin] at key
  simp only [ofBool_contains_cancelPairs_mergeSort _ hinj]
  rw [key]
  congr 1
  refine List.map_congr_left fun e _ => ?_
  by_cases hc : e.column = c.val
  · by_cases hs : e.source < n
    · by_cases hh : e.selector < m
      · simp [hc, hs, hh]
      · simp [hc, hs, hh, natExt_of_le g (Nat.not_lt.mp hh)]
    · simp [hc, hs, natExt_of_le f (Nat.not_lt.mp hs)]
  · simp [hc]

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  (records : List StraddleRecord) (cfg : Configuration) (occupied : Bool)

/-- One router's contribution to the configured witness. -/
def contribution (low : BitVec 64) (c : Fin 448) (r : LaneRouter) : ZMod 2 :=
  ∑ s, ∑ h, ofBool ((canonicalRoutes cfg widths low occupied).route r c s h) *
    (Constraints.Run.source widths (boolTable B) records pub cfg.zicclsm occupied r s j *
      Tables.select widths (boolTable B) pub r h j)

/-- The configured source table extended by zero outside the router's indices. -/
def readSource (r : LaneRouter) : ℕ → ZMod 2 :=
  natExt fun s => Constraints.Run.source widths (boolTable B) records pub cfg.zicclsm occupied r s j

/-- Shift, Compare and Branch keep both their sources and their route entries. -/
theorem unchanged (low : BitVec 64) (c : Fin 448) (r : LaneRouter)
    (hv : r ≠ .variant) (hm : r ≠ .memory) :
    contribution B widths pub j records cfg occupied low c r =
      toggleSum widths (boolTable B) pub r j (laneToggles ⟨widths, low.toNat⟩ r) c.val := by
  have formEq (ctx : Context) (base h : ℕ) (v : Variant) (f : Form) :
      Routes.Configured.form cfg ctx r base h v f = form ctx r base h v f := by
    unfold Routes.Configured.form form
    refine List.flatMap_congr fun w _ => ?_
    unfold Routes.Configured.wire wire Routes.Configured.sources sources
    cases r <;> first | contradiction | rfl | simp [Routes.Configured.routerWord_of_ne_memory cfg hm]
  have ht : Routes.Configured.laneToggles cfg ⟨widths, low.toNat⟩ r =
      laneToggles ⟨widths, low.toNat⟩ r := by
    cases r <;> first | contradiction | simp only [Routes.Configured.laneToggles, laneToggles,
      Routes.Configured.shiftToggles, shiftToggles, Routes.Configured.compareToggles,
      compareToggles, Routes.Configured.shiftKinds_eq, Routes.Configured.keyKinds_eq, formEq]
  have he : routeEntries cfg ⟨widths, low.toNat⟩ occupied r = canonical ⟨widths, low.toNat⟩ r := by
    simp [routeEntries, hm, Routes.Configured.canonical, canonical, ht]
  unfold contribution
  simp only [canonicalRoutes, he]
  have hr := sum_laneRoute widths low.toNat r c
    (fun s => Tables.source widths (boolTable B) pub r s j)
    (fun h => Tables.select widths (boolTable B) pub r h j)
  unfold laneRoute at hr
  unfold toggleSum srcAt selAt
  cases r with
  | variant => exact (hv rfl).elim
  | memory => exact (hm rfl).elim
  | shift | compare | branch => exact hr

/-- Every admitted configuration has expansion rows disabled. -/
theorem no_expansion (scope : cfg.InScope = true) : cfg.ap = false := by
  simp [Configuration.InScope] at scope
  simp [Configuration.ap_eq, scope]

/-- The original and configured rows give all non-memory wires identical values. -/
abbrev configuredSources (low : BitVec 64) : Sources :=
  Sources.fromParts (Constraints.Run.laneRow cfg B widths pub j)
    (Constraints.Run.laneBase records B widths pub j) (laneParts B widths j) low

/-- In the absence of expansion rows the rails, shift and branch descriptions are unchanged. -/
theorem common_line (hap : cfg.ap = false) (v : Variant) :
    (v.lineFor cfg).rails = (v.lineFor .rv64i).rails ∧
    (v.lineFor cfg).shift = (v.lineFor .rv64i).shift ∧
    (v.lineFor cfg).branch = (v.lineFor .rv64i).branch ∧
    Protocol.Configured.isStore cfg v = Routes.isStore v := by
  unfold Protocol.Configured.isStore
  rw [Variant.lineFor_eq_withFlags cfg, hap]
  cases cfg.zicclsm <;> cases v <;> exact ⟨rfl, rfl, rfl, rfl⟩

end

end BinaryJoltQed.Piop.Router.Slots.Routing
