import BinaryJoltQed.Constraints.Run.Proofs.Scan
import BinaryJoltQed.Protocol.Routes.Correct.Matches

/-!
# Sparse evaluation of the lane routers

The dense sums for the shift, comparison and branch routers agree with their sums over
toggles.
-/

namespace BinaryJoltQed.Constraints.Run.Routing

open BinaryJoltQed.Bytecode
open BinaryJoltQed.Rv64i (Word StraddleRecord)
open Protocol (boolTable laneParts posDigit posDigit_lt)
open Protocol.Layout (ChunkWidths)
open Protocol.Tables (PublicRows logKRam logKBytecode LaneRouter ofBool)
open Protocol.Routes hiding laneRoute

/-- Entry sources fit the given bound and all entries share the selector. -/
def Block (limit h : ℕ) (L : List Entry) : Prop :=
  ∀ e ∈ L, e.source < limit ∧ e.selector = h

/-- Each packed sort key decodes uniquely within these bounds. -/
def Fits (L : List Entry) : Prop :=
  ∀ e ∈ L, e.source < 1024 ∧ e.selector < 512

/-- Contribution of a list of toggles, with arbitrary extended source and selector tables. -/
noncomputable def sparse (x y : ℕ → ZMod 2) (c : ℕ) (L : List Entry) : ZMod 2 :=
  (L.map fun e => if e.column = c then x e.source * y e.selector else 0).sum

/-- Contribution after selecting a block. -/
noncomputable def values (x : ℕ → ZMod 2) (c : ℕ) (L : List Entry) : ZMod 2 :=
  (L.map fun e => if e.column = c then x e.source else 0).sum

/-- Sorting and cancelling a bounded list computes its sparse sum in characteristic two. -/
theorem dense {n m : ℕ} (f : Fin n → ZMod 2) (g : Fin m → ZMod 2) (c : Fin 448)
    {L : List Entry} (fits : Fits L) :
    (∑ s, ∑ h, ofBool ((cancelPairs (L.mergeSort fun a b => a.code ≤ b.code)).contains
      ⟨c.val, s.val, h.val⟩) * (f s * g h)) = sparse (natExt f) (natExt g) c.val L := by
  have inj := fun a ha b hb => code_injective (fits a ha) (fits b hb)
  have key := sum_count_entries (n := n) (m := m)
    (fun x y => natExt f x * natExt g y) c.val L
  simp only [natExt_fin] at key
  simp only [ofBool_contains_cancelPairs_mergeSort _ inj]
  rw [key]
  refine congrArg List.sum (List.map_congr_left fun e _ => ?_)
  by_cases hc : e.column = c.val
  · by_cases hs : e.source < n
    · by_cases hh : e.selector < m
      · simp [hc, hs, hh]
      · simp [hc, hs, hh, natExt_of_le g (Nat.not_lt.mp hh)]
    · simp [hc, hs, natExt_of_le f (Nat.not_lt.mp hs)]
  · simp [hc]

/-- Sparse sums distribute over blocks. -/
theorem sparse_flatMap {α : Type} (x y : ℕ → ZMod 2) (c : ℕ) (l : List α)
    (f : α → List Entry) :
    sparse x y c (l.flatMap f) = (l.map fun a => sparse x y c (f a)).sum := by
  induction l with
  | nil => simp [sparse]
  | cons a l ih =>
    rw [List.flatMap_cons, List.map_cons, List.sum_cons, ← ih]
    simp only [sparse, List.map_append, List.sum_append]

/-- The same selector weights every source in a block. -/
theorem sparse_block (x y : ℕ → ZMod 2) (c : ℕ) {n h : ℕ} {L : List Entry}
    (hb : Block n h L) : sparse x y c L = y h * values x c L := by
  induction L with
  | nil => simp [sparse, values]
  | cons a l ih =>
    have tail := ih (fun e he => hb e (List.mem_cons_of_mem _ he))
    simp only [sparse, values, List.map_cons, List.sum_cons] at tail ⊢
    rw [tail, (hb a List.mem_cons_self).2, mul_add]
    split <;> ring

/-- The source values of disjoint builder passes add, even if their entries coincide. -/
theorem values_append (x : ℕ → ZMod 2) (c : ℕ) (a b : List Entry) :
    values x c (a ++ b) = values x c a + values x c b := by
  simp [values]

/-- The small masks disable the port-specific line changes. -/
theorem no_port {cfg : Configuration} (hm : cfg.mask ≤ 3) : cfg.ap = false := by
  obtain ⟨m,z,b,g,k,x⟩ := cfg
  cases m <;> cases z <;> cases b <;> cases g <;> cases k <;> cases x <;>
    first | rfl | exact absurd hm (by decide)

/-- The line forms fit their words and reserve control bit 3 under Zicclsm. -/
theorem line_checks {cfg : Configuration} (ha : cfg.ap = false) {v : Variant}
    (hv : v ∈ cfg.variants) :
    (routedForms (v.lineFor cfg)).all formWF = true ∧
    (routedForms (v.lineFor cfg)).all (FormRoutable .variant) = true ∧
    (formWires (v.lineFor cfg).control).all
      (fun w => decide (w.out < 11 ∧ (cfg.zicclsm = true → w.out ≠ 3))) = true := by
  obtain ⟨h₁,h₂,-⟩ := (cfg.mem_variants_iff v).mp hv
  rw [Variant.lineFor_eq_withFlags, ha]
  cases cfg.zicclsm <;> cases v <;> first | contradiction | decide

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (records : List StraddleRecord) (pub : PublicRows (logKRam widths) (logKBytecode widths))
  (j : Fin T) (low : Word) (cfg : Configuration) (occupied : Bool)

/-- Sources of the configured lane, including the record-adjusted RAM history. -/
abbrev words : Sources :=
  Sources.fromParts (laneRow cfg B widths pub j) (laneBase records B widths pub j)
    (laneParts B widths j) low

/-- The configured source table extended by zero outside its source domain. -/
noncomputable def readSource (r : LaneRouter) : ℕ → ZMod 2 :=
  natExt fun s => source widths (boolTable B) records pub cfg.zicclsm occupied r s j

/-- One router's dense term in the routed witness. -/
noncomputable def term (c : Fin 448) (r : LaneRouter) : ZMod 2 :=
  ∑ s, ∑ h, ofBool ((laneRoute cfg widths low occupied).route r c s h) *
    (source widths (boolTable B) records pub cfg.zicclsm occupied r s j *
      Protocol.Tables.select widths (boolTable B) pub r h j)

/-- Only memory wires have a configuration-dependent source list. -/
theorem wire_eq (ctx : Context) {r : LaneRouter} (hr : r ≠ .memory) (col h : ℕ)
    (v : Variant) (w : Wire) :
    Configured.wire cfg ctx r col h v w = wire ctx r col h v w := by
  unfold Configured.wire wire Configured.sources sources
  cases r <;> first | rfl | contradiction

/-- The configured form builder agrees with RV64I away from memory. -/
theorem form_eq (ctx : Context) {r : LaneRouter} (hr : r ≠ .memory) (base h : ℕ)
    (v : Variant) (f : Form) :
    Configured.form cfg ctx r base h v f = form ctx r base h v f := by
  simp only [Configured.form, form, wire_eq cfg ctx hr]

/-- The static routers have the same entries in both builders. -/
theorem static_entries (ctx : Context) {r : LaneRouter} (hv : r ≠ .variant) (hm : r ≠ .memory) :
    Configured.laneToggles cfg ctx r = laneToggles ctx r := by
  cases r <;> first | contradiction | simp only [Configured.laneToggles, laneToggles,
    Configured.shiftToggles, shiftToggles, Configured.shiftKinds_eq, Configured.compareToggles,
    compareToggles, Configured.keyKinds_eq, form_eq cfg ctx hm]

/-- On the three unchanged routers the dense sum is the original toggle sum. -/
theorem static_term (c : Fin 448) {r : LaneRouter} (hv : r ≠ .variant) (hm : r ≠ .memory) :
    term B widths records pub j low cfg occupied c r =
      toggleSum widths (boolTable B) pub r j (laneToggles ⟨widths, low.toNat⟩ r) c.val := by
  have route : ∀ s h, (laneRoute cfg widths low occupied).route r c s h =
      (cancelPairs ((laneToggles ⟨widths, low.toNat⟩ r).mergeSort
        fun a b => a.code ≤ b.code)).contains ⟨c.val, s.val, h.val⟩ := by
    simp only [laneRoute, hm, false_and, ↓reduceIte, Configured.canonical,
      static_entries cfg _ hv hm, implies_true]
  unfold term
  simp only [route]
  have base := sum_laneRoute widths low.toNat r c
    (fun s => Protocol.Tables.source widths (boolTable B) pub r s j)
    (fun h => Protocol.Tables.select widths (boolTable B) pub r h j)
  cases r with
  | variant => exact absurd rfl hv
  | memory => exact absurd rfl hm
  | shift | compare | branch => exact base

/-- The position read by the lane has low digit equal to the one-hot byte offset. -/
theorem offset_eq : (laneParts B widths j).pos.toNat % 8 = posDigit B j 0 := by
  rw [Protocol.laneParts_pos_toNat]
  have := posDigit_lt B j 0
  omega

end BinaryJoltQed.Constraints.Run.Routing
