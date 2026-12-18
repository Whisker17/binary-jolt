import BinaryJoltQed.Protocol.Routes.Correct.Forms
import BinaryJoltQed.Protocol.Constraints.RowEncoding
import BinaryJoltQed.Protocol.Constraints.Indices

/-!
# Route correctness: the selected toggles

At a cycle whose position and bytecode chunks are one-hot and whose fetched bytecode row stores a
source row (`StoresRow`), every selector table is an indicator: the Variant selector of the
variant's dense position, the Shift and Compare selectors of the position and the kind digit,
the Memory selector of the low position digit and the access digit, and the Branch selector
$\mathrm{Branch}\cdot\mathrm{SB}$. Each router's contribution to a column (`toggleSum`) is then
the sum of the source values (`srcSum`) of the toggles that the builder places under the
selected index: the variant's toggles (`toggleSum_variant`), the shift form at the position
(`toggleSum_shift`), the load and store forms at the low position digit (`toggleSum_memory`),
the compare block at the position (`toggleSum_compare`) and the branch form
(`toggleSum_branch`). Together they give the routed witness at a cycle as the sum of the
selected source values (`routedWitness_selected`).
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode)

/-! ## Sums over toggles -/

section Sums

variable {T : Nat} (widths : ChunkWidths) (bits : Fin T → Fin 256 → ZMod 2)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (r : LaneRouter) (j : Fin T)

/-- The source values of the toggles of router `r` in column `c` at cycle `j`, without their
selector values. -/
noncomputable def srcSum (L : List Entry) (c : Nat) : ZMod 2 :=
  (L.map fun e => if e.column = c then srcAt widths bits pub r j e.source else 0).sum

/-- The contribution of a concatenation is the sum of the contributions. -/
theorem toggleSum_append (L₁ L₂ : List Entry) (c : Nat) :
    toggleSum widths bits pub r j (L₁ ++ L₂) c =
      toggleSum widths bits pub r j L₁ c + toggleSum widths bits pub r j L₂ c := by
  simp only [toggleSum, List.map_append, List.sum_append]

/-- The source values of a concatenation are the sum of the source values. -/
theorem srcSum_append (L₁ L₂ : List Entry) (c : Nat) :
    srcSum widths bits pub r j (L₁ ++ L₂) c =
      srcSum widths bits pub r j L₁ c + srcSum widths bits pub r j L₂ c := by
  simp only [srcSum, List.map_append, List.sum_append]

/-- When every toggle of `L` carries the selector `h`, the contribution of `L` is the selector
value at `h` times the source values. -/
theorem toggleSum_of_selector {h : Nat} :
    ∀ {L : List Entry}, (∀ e ∈ L, e.selector = h) → ∀ c,
      toggleSum widths bits pub r j L c =
        selAt widths bits pub r j h * srcSum widths bits pub r j L c
  | [], _, c => by simp [toggleSum, srcSum]
  | e :: L, hL, c => by
    have ih := toggleSum_of_selector (L := L) (fun x hx => hL x (List.mem_cons_of_mem _ hx)) c
    simp only [toggleSum, srcSum, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, hL e List.mem_cons_self, mul_add]
    split <;> ring

/-- Every toggle of a `Good` list carries its selector. -/
theorem selector_of_good {r : LaneRouter} {h : Nat} {L : List Entry} (hg : Good r h L) :
    ∀ e ∈ L, e.selector = h :=
  fun e he => (hg e he).2.2

end Sums

/-! ## Indicator sums -/

/-- Summing a function against the indicator of the index `q` over `l.zipIdx n` picks the
entry at `q`. -/
theorem sum_zipIdx_indicator {α : Type} (g : α → Nat → ZMod 2) (q : Nat) :
    ∀ (l : List α) (n : Nat),
      ((l.zipIdx n).map fun p => (if p.2 = q then (1 : ZMod 2) else 0) * g p.1 p.2).sum =
        if n ≤ q then ((l[q - n]?).map fun a => g a q).getD 0 else 0
  | [], n => by simp
  | a :: l, n => by
    rw [List.zipIdx_cons, List.map_cons, List.sum_cons, sum_zipIdx_indicator g q l (n + 1)]
    simp only
    rcases Nat.lt_trichotomy q n with h | rfl | h
    · simp [show ¬ n = q by omega, show ¬ n ≤ q by omega, show ¬ n + 1 ≤ q by omega]
    · simp
    · have e : q - n = (q - (n + 1)) + 1 := by omega
      simp [show ¬ n = q by omega, show n ≤ q by omega, show n + 1 ≤ q by omega, e]

/-- Summing `F` against the indicator of `P` over `range n` gives `F P` when `P < n`. -/
theorem sum_range_indicator (P : Nat) (F : Nat → ZMod 2) :
    ∀ n, ((List.range n).map fun pos => if pos = P then F pos else 0).sum =
      if P < n then F P else 0
  | 0 => by simp
  | n + 1 => by
    rw [List.range_succ, List.map_append, List.sum_append, sum_range_indicator P F n]
    rcases Nat.lt_trichotomy P n with h | rfl | h
    · simp [h, show P < n + 1 by omega, show ¬ n = P by omega]
    · simp
    · simp [show ¬ P < n by omega, show ¬ P < n + 1 by omega, show ¬ n = P by omega]

/-- Summing `F` against the indicator of `pos = P ∧ C` over `range n` gives `F P` when `C`
holds and `P < n`. -/
theorem sum_range_and_indicator (P : Nat) (C : Prop) [Decidable C] (F : Nat → ZMod 2) {n : Nat}
    (hP : P < n) :
    ((List.range n).map fun pos => (if pos = P ∧ C then (1 : ZMod 2) else 0) * F pos).sum =
      if C then F P else 0 := by
  have := sum_range_indicator P (fun pos => if C then F pos else 0) n
  simp only [hP, ↓reduceIte] at this
  rw [← this]
  refine congrArg List.sum (List.map_congr_left fun pos _ => ?_)
  by_cases h₁ : pos = P <;> by_cases h₂ : C <;> simp [h₁, h₂]

/-- Summing `G` against the indicator of `a` over a list without duplicates that holds `a`
gives `G a`. -/
theorem sum_list_indicator {α : Type} [DecidableEq α] (G : α → ZMod 2) (a : α) :
    ∀ {l : List α}, l.Nodup → a ∈ l → (l.map fun k => if k = a then G k else 0).sum = G a
  | [], _, ha => absurd ha List.not_mem_nil
  | b :: l, hnd, ha => by
    rw [List.nodup_cons] at hnd
    rw [List.map_cons, List.sum_cons]
    by_cases hb : b = a
    · subst hb
      have hz : (l.map fun k => if k = b then G k else 0).sum = 0 := by
        refine List.sum_eq_zero fun x hx => ?_
        obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hx
        have hkb : k ≠ b := fun e => hnd.1 (e ▸ hk)
        simp [hkb]
      simp [hz]
    · simp only [hb, ite_false, zero_add]
      exact sum_list_indicator G a hnd.2 ((List.mem_cons.mp ha).resolve_left (Ne.symm hb))

/-! ## Selector values -/

/-- A position below 64 has low digit `d₀` and high digit `d₁` exactly when it is
$d_0+8d_1$, for a low digit below 8. -/
theorem pos_digits_iff {pos d₀ d₁ : Nat} (h₀ : d₀ < 8) :
    (pos % 8 = d₀ ∧ pos / 8 = d₁) ↔ pos = d₀ + 8 * d₁ := by
  omega

section Selected

variable {T : Nat} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)

variable {k : Fin (2 ^ logKBytecode widths)}
  (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2, Tables.fetch widths (boolTable boolBits) f j = f k)

include hf

/-- The Variant selector is the indicator of the stored variant position `q`. -/
theorem selAt_variant {q : Fin (2 ^ 6)} (hq : ∀ q', pub.variant k q' = decide (q' = q)) (h : Nat) :
    selAt widths (boolTable boolBits) pub .variant j h = if h = q.val then 1 else 0 := by
  unfold selAt natExt
  split
  · rename_i hh
    simp only [Tables.select, Tables.variant, hf]
    by_cases e : h = q.val
    · simp only [Tables.ofBool, e, ite_true]
      rw [ite_eq_left_iff]
      intro hne
      exact absurd ((hq q).trans (by simp)) hne
    · simp only [Tables.ofBool, e, ite_false]
      rw [ite_eq_right_iff]
      intro hy
      exact absurd ((hq ⟨h, hh⟩).symm.trans hy) (by simp [Fin.ext_iff, e])
  · rename_i hh
    have : h ≠ q.val := by
      have := q.isLt
      simp only [LaneRouter.selectBits] at hh
      omega
    simp [this]

variable {row : BytecodeRow} (hs : StoresRow pub k row)
  (hot₀ : Tables.OneHot (boolBits j) (Layout.posChunkStart 0) 3)
  (hot₁ : Tables.OneHot (boolBits j) (Layout.posChunkStart 1) 3)

include hs hot₀ hot₁ in
/-- The Shift selector at `pos + 64 i` is the indicator of `pos` being the position and `i`
the shift digit of the stored variant. -/
theorem selAt_shift {pos i : Nat} (hpos : pos < 64) (hi : i < 8) :
    selAt widths (boolTable boolBits) pub .shift j (pos + 64 * i) =
      if pos = (laneParts boolBits widths j).pos.toNat ∧
        row.variant.bind shiftDigit = some i then 1 else 0 := by
  rw [laneParts_pos_toNat boolBits widths j]
  have hlt : pos + 64 * i < 2 ^ LaneRouter.selectBits .shift := by
    simp only [LaneRouter.selectBits]; omega
  have h₀ := posDigit_lt boolBits j 0
  have h₁ := posDigit_lt boolBits j 1
  rw [selAt, natExt, dite_eq_left_of_eq_true (eq_true hlt)]
  have hp₀ : ∀ w : Fin (2 ^ 3), Tables.posTable (boolTable boolBits) 0 w j =
      if w.val = posDigit boolBits j 0 then 1 else 0 :=
    posTable_oneHot (R := ZMod 2) boolBits j 0 hot₀
  have hp₁ : ∀ w : Fin (2 ^ 3), Tables.posTable (boolTable boolBits) 1 w j =
      if w.val = posDigit boolBits j 1 then 1 else 0 :=
    posTable_oneHot (R := ZMod 2) boolBits j 1 hot₁
  simp only [Tables.select, hp₀, hp₁,
    Tables.shiftKind, hf, hs.shiftKind, Tables.slice, Nat.reducePow, Nat.div_one]
  have e₀ : (pos + 64 * i) % 8 = pos % 8 := by omega
  have e₁ : (pos + 64 * i) / 8 % 8 = pos / 8 := by omega
  have e₂ : (pos + 64 * i) / 64 % 8 = i := by omega
  simp only [e₀, e₁, e₂, ← pos_digits_iff h₀]
  by_cases a₀ : pos % 8 = posDigit boolBits j 0 <;>
    by_cases a₁ : pos / 8 = posDigit boolBits j 1 <;>
    by_cases hD : row.variant.bind shiftDigit = some i <;>
    simp [Tables.ofBool, a₀, a₁, hD]

include hs hot₀ hot₁ in
/-- The Compare selector at `pos + 64 i` is the indicator of `pos` being the position and `i`
the key digit of the stored variant. -/
theorem selAt_compare {pos i : Nat} (hpos : pos < 64) (hi : i < 8) :
    selAt widths (boolTable boolBits) pub .compare j (pos + 64 * i) =
      if pos = (laneParts boolBits widths j).pos.toNat ∧
        row.variant.bind keyDigit = some i then 1 else 0 := by
  rw [laneParts_pos_toNat boolBits widths j]
  have hlt : pos + 64 * i < 2 ^ LaneRouter.selectBits .compare := by
    simp only [LaneRouter.selectBits]; omega
  have h₀ := posDigit_lt boolBits j 0
  have h₁ := posDigit_lt boolBits j 1
  rw [selAt, natExt, dite_eq_left_of_eq_true (eq_true hlt)]
  have hp₀ : ∀ w : Fin (2 ^ 3), Tables.posTable (boolTable boolBits) 0 w j =
      if w.val = posDigit boolBits j 0 then 1 else 0 :=
    posTable_oneHot (R := ZMod 2) boolBits j 0 hot₀
  have hp₁ : ∀ w : Fin (2 ^ 3), Tables.posTable (boolTable boolBits) 1 w j =
      if w.val = posDigit boolBits j 1 then 1 else 0 :=
    posTable_oneHot (R := ZMod 2) boolBits j 1 hot₁
  simp only [Tables.select, hp₀, hp₁,
    Tables.keyKind, hf, hs.keyKind, Tables.slice, Nat.reducePow, Nat.div_one]
  have e₀ : (pos + 64 * i) % 8 = pos % 8 := by omega
  have e₁ : (pos + 64 * i) / 8 % 8 = pos / 8 := by omega
  have e₂ : (pos + 64 * i) / 64 % 8 = i := by omega
  simp only [e₀, e₁, e₂, ← pos_digits_iff h₀]
  by_cases a₀ : pos % 8 = posDigit boolBits j 0 <;>
    by_cases a₁ : pos / 8 = posDigit boolBits j 1 <;>
    by_cases hD : row.variant.bind keyDigit = some i <;>
    simp [Tables.ofBool, a₀, a₁, hD]

include hs hot₀ in
/-- The Memory selector at `pos + 8 i` is the indicator of `pos` being the low position digit
and `i` the access digit of the stored variant. -/
theorem selAt_memory {pos i : Nat} (hpos : pos < 8) (hi : i < 16) :
    selAt widths (boolTable boolBits) pub .memory j (pos + 8 * i) =
      if pos = posDigit boolBits j 0 ∧ row.variant.bind accessDigit = some i then 1 else 0 := by
  have hlt : pos + 8 * i < 2 ^ LaneRouter.selectBits .memory := by
    simp only [LaneRouter.selectBits]; omega
  rw [selAt, natExt, dite_eq_left_of_eq_true (eq_true hlt)]
  have hp₀ : ∀ w : Fin (2 ^ 3), Tables.posTable (boolTable boolBits) 0 w j =
      if w.val = posDigit boolBits j 0 then 1 else 0 :=
    posTable_oneHot (R := ZMod 2) boolBits j 0 hot₀
  simp only [Tables.select, hp₀, Tables.accessKind, hf, hs.accessKind,
    Tables.slice, Nat.reducePow, Nat.div_one]
  have e₀ : (pos + 8 * i) % 8 = pos := by omega
  have e₁ : (pos + 8 * i) / 8 % 16 = i := by omega
  simp only [e₀, e₁]
  by_cases a₀ : pos = posDigit boolBits j 0 <;>
    by_cases hD : row.variant.bind accessDigit = some i <;>
    simp [Tables.ofBool, a₀, hD]

include hs in
/-- The Branch selector is $\mathrm{Branch}\cdot\mathrm{SB}$: whether the stored variant is a
conditional branch, times the `ShouldBranch` column. -/
theorem selAt_branch :
    selAt widths (boolTable boolBits) pub .branch j 0 =
      Tables.ofBool (row.variant.any isBranch) *
        Tables.ofBool (Layout.readColumn (boolBits j) Layout.shouldBranchColumn) := by
  rw [selAt, natExt, dite_eq_left_of_eq_true (eq_true (by simp [LaneRouter.selectBits]))]
  simp only [Tables.select, Tables.branch, hf, hs.branch, Tables.sbTable]
  exact congrArg _ (Tables.column_ofBool boolBits j _)

end Selected

/-! ## The kind lists -/

/-- Every shift kind is a shift kind of an RV64I variant. -/
theorem mem_shiftKinds : ∀ k : ShiftKind, k ∈ shiftKinds := by intro k; cases k <;> decide

/-- `ShiftKind.all` lists every shift kind. -/
theorem mem_shiftKind_all : ∀ k : ShiftKind, k ∈ ShiftKind.all := by intro k; cases k <;> decide

/-- `shiftKinds` lists each shift kind once. -/
theorem shiftKinds_nodup : shiftKinds.Nodup := by decide

/-- The shift digit is below 8, so it fits in the three kind bits of the Shift selector. -/
theorem shiftKind_idxOf_lt (k : ShiftKind) : ShiftKind.all.idxOf k < 8 :=
  List.idxOf_le_length.trans_lt (by decide)

/-- Every key kind is a key kind of an RV64I variant. -/
theorem mem_keyKinds : ∀ k : KeyKind, k ∈ keyKinds := by intro k; cases k <;> decide

/-- `KeyKind.all` lists every key kind. -/
theorem mem_keyKind_all : ∀ k : KeyKind, k ∈ KeyKind.all := by intro k; cases k <;> decide

/-- `keyKinds` lists each key kind once. -/
theorem keyKinds_nodup : keyKinds.Nodup := by decide

/-- The key digit is below 8, so it fits in the three kind bits of the Compare selector. -/
theorem keyKind_idxOf_lt (k : KeyKind) : KeyKind.all.idxOf k < 8 :=
  List.idxOf_le_length.trans_lt (by decide)

/-- The RV64I access kinds are listed once each. -/
theorem accessKinds_nodup : Configuration.rv64i.accessKinds.Nodup := by decide

/-- The access digit is below 16, so it fits in the four kind bits of the Memory selector. -/
theorem accessKind_idxOf_lt (k : AccessKind) : Configuration.rv64i.accessKinds.idxOf k < 16 :=
  List.idxOf_le_length.trans_lt (by decide)

/-- The access kind of every RV64I variant with one is an RV64I access kind. -/
theorem accessKind_mem :
    ∀ v ∈ Configuration.rv64i.variants,
      ((v.lineFor .rv64i).access.bind (·.kind)).all (· ∈ Configuration.rv64i.accessKinds) = true := by
  decide

/-! ## The selected toggles of each router -/

section Routers

variable {T : Nat} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)
  {k : Fin (2 ^ logKBytecode widths)}
  (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2, Tables.fetch widths (boolTable boolBits) f j = f k)
  {row : BytecodeRow} (hs : StoresRow pub k row)
  (hot₀ : Tables.OneHot (boolBits j) (Layout.posChunkStart 0) 3)
  (hot₁ : Tables.OneHot (boolBits j) (Layout.posChunkStart 1) 3)
  (ctx : Context) (c : Nat)

include hf in
/-- **Variant router.** The Variant router contributes the toggles of the stored variant `v`
at its dense position `q`. -/
theorem toggleSum_variant {q : Fin (2 ^ 6)} {v : Variant}
    (hq : ∀ q', pub.variant k q' = decide (q' = q)) (hv : variantAt q.val = some v) :
    toggleSum widths (boolTable boolBits) pub .variant j (laneToggles ctx .variant) c =
      srcSum widths (boolTable boolBits) pub .variant j (variantToggles ctx v q.val) c := by
  simp only [laneToggles]
  rw [toggleSum_flatMap]
  trans ((Configuration.rv64i.variants.zipIdx).map fun p =>
    (if p.2 = q.val then (1 : ZMod 2) else 0) *
      srcSum widths (boolTable boolBits) pub .variant j (variantToggles ctx p.1 p.2) c).sum
  · refine congrArg List.sum (List.map_congr_left ?_)
    rintro ⟨v', i⟩ hp
    obtain ⟨hlt, hv'⟩ := List.mem_zipIdx' hp
    have hmem : v' ∈ Configuration.rv64i.variants := hv' ▸ List.getElem_mem hlt
    simp only
    rw [toggleSum_of_selector _ _ _ _ _ (selector_of_good (good_variantToggles ctx hmem i)),
      selAt_variant boolBits widths pub j hf hq]
  · rw [sum_zipIdx_indicator (fun a i =>
      srcSum widths (boolTable boolBits) pub .variant j (variantToggles ctx a i) c) q.val _ 0]
    have hv' : Configuration.rv64i.variants[q.val]? = some v := hv
    simp [hv']

include hf hs hot₀ hot₁ in
/-- **Shift router.** The Shift router contributes the shift form of the stored variant's shift
kind at the position, placed into RdRes; nothing when the variant has no shift. -/
theorem toggleSum_shift {v : Variant} (hv : row.variant = some v) :
    toggleSum widths (boolTable boolBits) pub .shift j (laneToggles ctx .shift) c =
      match (v.lineFor .rv64i).shift with
      | some sh => srcSum widths (boolTable boolBits) pub .shift j
          (form ctx .shift rdResidual ((laneParts boolBits widths j).pos.toNat + 64 * ShiftKind.all.idxOf sh.kind) .NOOP
            ((shiftFormTable sh.kind).getD ((laneParts boolBits widths j).pos.toNat) [])) c
      | none => 0 := by
  have hP := laneParts_pos_lt boolBits widths j
  simp only [laneToggles, shiftToggles]
  rw [toggleSum_flatMap]
  have step : ∀ kk ∈ shiftKinds,
      toggleSum widths (boolTable boolBits) pub .shift j ((List.range 64).flatMap fun pos =>
        form ctx .shift rdResidual (pos + 64 * ShiftKind.all.idxOf kk) .NOOP
          ((shiftFormTable kk).getD pos [])) c =
      if row.variant.bind shiftDigit = some (ShiftKind.all.idxOf kk) then
        srcSum widths (boolTable boolBits) pub .shift j
          (form ctx .shift rdResidual ((laneParts boolBits widths j).pos.toNat + 64 * ShiftKind.all.idxOf kk) .NOOP
            ((shiftFormTable kk).getD ((laneParts boolBits widths j).pos.toNat) [])) c
      else 0 := by
    intro kk _
    rw [toggleSum_flatMap]
    rw [List.map_congr_left fun pos hpos => by
      rw [toggleSum_of_selector _ _ _ _ _ (selector_of_good (good_form ctx .shift rdResidual _ _
          (formWF_getD (shiftFormTable_wf kk) pos) (by decide))),
        selAt_shift boolBits widths pub j hf hs hot₀ hot₁ (List.mem_range.mp hpos)
          (shiftKind_idxOf_lt kk)]]
    exact sum_range_and_indicator ((laneParts boolBits widths j).pos.toNat) _ (fun pos =>
      srcSum widths (boolTable boolBits) pub .shift j
        (form ctx .shift rdResidual (pos + 64 * ShiftKind.all.idxOf kk) .NOOP
          ((shiftFormTable kk).getD pos [])) c) hP
  rw [List.map_congr_left step]
  simp only [hv, Option.bind_some, shiftDigit, Configured.shiftDigit]
  cases hsh : (v.lineFor .rv64i).shift with
  | none =>
    simp
  | some sh =>
    simp only [Option.map_some, Option.some.injEq]
    refine (congrArg List.sum (List.map_congr_left fun kk _ => ?_)).trans
      (sum_list_indicator (fun kk => srcSum widths (boolTable boolBits) pub .shift j
        (form ctx .shift rdResidual ((laneParts boolBits widths j).pos.toNat + 64 * ShiftKind.all.idxOf kk) .NOOP
          ((shiftFormTable kk).getD ((laneParts boolBits widths j).pos.toNat) [])) c) sh.kind shiftKinds_nodup
        (mem_shiftKinds _))
    by_cases h : kk = sh.kind
    · subst h; simp
    · have h' : ¬ ShiftKind.all.idxOf sh.kind = ShiftKind.all.idxOf kk :=
        fun e => h ((List.idxOf_inj (mem_shiftKind_all _)).mp e).symm
      simp [h, h']

include hf hs hot₀ in
/-- **Memory router.** The Memory router contributes the load form into RdRes and the store
form into RamRes of the stored variant's access kind at the low position digit; nothing when
the variant has no access kind. -/
theorem toggleSum_memory {v : Variant} (hv : row.variant = some v)
    (hmem : v ∈ Configuration.rv64i.variants) :
    toggleSum widths (boolTable boolBits) pub .memory j (laneToggles ctx .memory) c =
      match (v.lineFor .rv64i).access.bind (·.kind) with
      | some a => srcSum widths (boolTable boolBits) pub .memory j
          (form ctx .memory rdResidual
              (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf a) .NOOP
              ((loadFormForTable .rv64i a).getD (posDigit boolBits j 0) []) ++
            form ctx .memory ramResidual
              (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf a) .NOOP
              ((storeFormTable a).getD (posDigit boolBits j 0) [])) c
      | none => 0 := by
  have hP := posDigit_lt boolBits j 0
  simp only [laneToggles, memoryToggles]
  rw [toggleSum_flatMap]
  have step : ∀ kk ∈ Configuration.rv64i.accessKinds,
      toggleSum widths (boolTable boolBits) pub .memory j ((List.range 8).flatMap fun pos =>
        form ctx .memory rdResidual (pos + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
            ((loadFormForTable .rv64i kk).getD pos []) ++
          form ctx .memory ramResidual (pos + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
            ((storeFormTable kk).getD pos [])) c =
      if row.variant.bind accessDigit = some (Configuration.rv64i.accessKinds.idxOf kk) then
        srcSum widths (boolTable boolBits) pub .memory j
          (form ctx .memory rdResidual
              (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
              ((loadFormForTable .rv64i kk).getD (posDigit boolBits j 0) []) ++
            form ctx .memory ramResidual
              (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
              ((storeFormTable kk).getD (posDigit boolBits j 0) [])) c
      else 0 := by
    intro kk hk
    rw [toggleSum_flatMap]
    rw [List.map_congr_left fun pos hpos => by
      rw [toggleSum_of_selector _ _ _ _ _ (selector_of_good (good_append
          (good_form ctx .memory rdResidual _ _ (formWF_getD (loadFormTable_wf kk hk) pos)
            (by decide))
          (good_form ctx .memory ramResidual _ _ (formWF_getD (storeFormTable_wf kk hk) pos)
            (by decide)))),
        selAt_memory boolBits widths pub j hf hs hot₀ (List.mem_range.mp hpos)
          (accessKind_idxOf_lt kk)]]
    exact sum_range_and_indicator (posDigit boolBits j 0) _ (fun pos =>
      srcSum widths (boolTable boolBits) pub .memory j
        (form ctx .memory rdResidual (pos + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
            ((loadFormForTable .rv64i kk).getD pos []) ++
          form ctx .memory ramResidual (pos + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
            ((storeFormTable kk).getD pos [])) c) hP
  rw [List.map_congr_left step]
  have hall := accessKind_mem v hmem
  cases hacc : (v.lineFor .rv64i).access.bind (·.kind) with
  | none =>
    have hD : row.variant.bind accessDigit = none := by
      simp only [hv, Option.bind_some, accessDigit, Configured.accessDigit, hacc, Option.bind_none]
    simp [hD]
  | some a =>
    have ha : a ∈ Configuration.rv64i.accessKinds := by simpa [hacc] using hall
    have hD : row.variant.bind accessDigit = some (Configuration.rv64i.accessKinds.idxOf a) := by
      simp only [hv, Option.bind_some, accessDigit, Configured.accessDigit, hacc, Configuration.accessSelector, ha,
        ↓reduceIte]
    rw [hD]
    refine (congrArg List.sum (List.map_congr_left fun kk hk => ?_)).trans
      (sum_list_indicator (fun kk => srcSum widths (boolTable boolBits) pub .memory j
        (form ctx .memory rdResidual
            (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
            ((loadFormForTable .rv64i kk).getD (posDigit boolBits j 0) []) ++
          form ctx .memory ramResidual
            (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf kk) .NOOP
            ((storeFormTable kk).getD (posDigit boolBits j 0) [])) c) a accessKinds_nodup ha)
    by_cases h : kk = a
    · subst h; simp
    · have h' : ¬ Configuration.rv64i.accessKinds.idxOf a =
          Configuration.rv64i.accessKinds.idxOf kk :=
        fun e => h ((List.idxOf_inj ha).mp e).symm
      simp [h, h']

include hf hs hot₀ hot₁ in
/-- **Compare router.** The Compare router contributes the compare block of the stored
variant's key kind at the position; nothing when the variant has no compare rails. -/
theorem toggleSum_compare {v : Variant} (hv : row.variant = some v) :
    toggleSum widths (boolTable boolBits) pub .compare j (laneToggles ctx .compare) c =
      match (v.lineFor .rv64i).rails with
      | .compare kk _ => srcSum widths (boolTable boolBits) pub .compare j
          (compareBlock ctx kk ((laneParts boolBits widths j).pos.toNat)) c
      | _ => 0 := by
  have hP := laneParts_pos_lt boolBits widths j
  simp only [laneToggles]
  simp only [compareToggles]
  rw [toggleSum_flatMap]
  have step : ∀ kk ∈ keyKinds,
      toggleSum widths (boolTable boolBits) pub .compare j ((List.range 64).flatMap fun pos =>
        compareBlock ctx kk pos) c =
      if row.variant.bind keyDigit = some (KeyKind.all.idxOf kk) then
        srcSum widths (boolTable boolBits) pub .compare j
          (compareBlock ctx kk ((laneParts boolBits widths j).pos.toNat)) c
      else 0 := by
    intro kk _
    rw [toggleSum_flatMap]
    rw [List.map_congr_left fun pos hpos => by
      rw [toggleSum_of_selector _ _ _ _ _ (selector_of_good
          (good_compareBlock ctx kk (List.mem_range.mp hpos))),
        selAt_compare boolBits widths pub j hf hs hot₀ hot₁ (List.mem_range.mp hpos)
          (keyKind_idxOf_lt kk)]]
    exact sum_range_and_indicator ((laneParts boolBits widths j).pos.toNat) _ (fun pos =>
      srcSum widths (boolTable boolBits) pub .compare j (compareBlock ctx kk pos) c) hP
  rw [List.map_congr_left step]
  cases hr : (v.lineFor .rv64i).rails with
  | compare kk lt =>
    have hD : row.variant.bind keyDigit = some (KeyKind.all.idxOf kk) := by
      simp only [hv, Option.bind_some, keyDigit, Configured.keyDigit, hr]
    rw [hD]
    refine (congrArg List.sum (List.map_congr_left fun k' _ => ?_)).trans
      (sum_list_indicator (fun k' => srcSum widths (boolTable boolBits) pub .compare j
        (compareBlock ctx k' ((laneParts boolBits widths j).pos.toNat)) c) kk keyKinds_nodup (mem_keyKinds _))
    by_cases h : k' = kk
    · subst h; simp
    · have h' : ¬ KeyKind.all.idxOf kk = KeyKind.all.idxOf k' :=
        fun e => h ((List.idxOf_inj (mem_keyKind_all _)).mp e).symm
      simp [h, h']
  | none | adder _ _ _ | and _ _ _ =>
    have hD : row.variant.bind keyDigit = none := by
      simp only [hv, Option.bind_some, keyDigit, Configured.keyDigit, hr]
    simp [hD]

include hf hs in
/-- **Branch router.** The Branch router contributes `branchForm` into NextPCRes when the stored
variant is a conditional branch and `ShouldBranch` is set. -/
theorem toggleSum_branch {v : Variant} (hv : row.variant = some v) :
    toggleSum widths (boolTable boolBits) pub .branch j (laneToggles ctx .branch) c =
      Tables.ofBool (isBranch v) *
        Tables.ofBool (Layout.readColumn (boolBits j) Layout.shouldBranchColumn) *
        srcSum widths (boolTable boolBits) pub .branch j
          (form ctx .branch nextPCResidual 0 .NOOP branchForm) c := by
  simp only [laneToggles]
  rw [toggleSum_of_selector _ _ _ _ _ (selector_of_good
      (good_form ctx .branch nextPCResidual 0 .NOOP branchForm_wf (by decide))),
    selAt_branch boolBits widths pub j hf hs, hv]
  rfl

end Routers

/-- A sum over the five lane routers. -/
theorem sum_laneRouter (f : LaneRouter → ZMod 2) :
    ∑ r, f r = f .variant + f .shift + f .memory + f .compare + f .branch := by
  have : (Finset.univ : Finset LaneRouter) = {.variant, .shift, .memory, .compare, .branch} := rfl
  rw [this, Finset.sum_insert (by decide), Finset.sum_insert (by decide),
    Finset.sum_insert (by decide), Finset.sum_insert (by decide), Finset.sum_singleton]
  ring

/-- **The selected toggles.** At a cycle `j` whose position chunks are one-hot, whose fetches
read row `k` (`hf`), and whose row `k` stores a source row with variant `v` at dense position `q`,
the routed witness at the lane route tensor in column `c` is the sum of the source values of the
toggles that the builder places under the selected indices: the variant's toggles, the shift
form at the position, the load and store forms at the low position digit, the compare block at
the position and, under $\mathrm{Branch}\cdot\mathrm{SB}$, the branch form; plus the
correction $[c=1]$. -/
theorem routedWitness_selected {T : Nat} (boolBits : Fin T → Fin 256 → Bool)
    (widths : ChunkWidths) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    (lowestAddress : Nat) (j : Fin T) {k : Fin (2 ^ logKBytecode widths)}
    (hf : ∀ f : Fin (2 ^ logKBytecode widths) → ZMod 2,
      Tables.fetch widths (boolTable boolBits) f j = f k)
    {row : BytecodeRow} (hs : StoresRow pub k row)
    (hot₀ : Tables.OneHot (boolBits j) (Layout.posChunkStart 0) 3)
    (hot₁ : Tables.OneHot (boolBits j) (Layout.posChunkStart 1) 3)
    {q : Fin (2 ^ 6)} {v : Variant} (hq : ∀ q', pub.variant k q' = decide (q' = q))
    (hvq : variantAt q.val = some v) (hv : row.variant = some v) (c : Fin 448) :
    Tables.routedWitness widths (boolTable boolBits) pub (laneRoute widths lowestAddress) c j =
      srcSum widths (boolTable boolBits) pub .variant j
          (variantToggles ⟨widths, lowestAddress⟩ v q.val) c.val +
        (match (v.lineFor .rv64i).shift with
          | some sh => srcSum widths (boolTable boolBits) pub .shift j
              (form ⟨widths, lowestAddress⟩ .shift rdResidual
                ((laneParts boolBits widths j).pos.toNat + 64 * ShiftKind.all.idxOf sh.kind) .NOOP
                ((shiftFormTable sh.kind).getD ((laneParts boolBits widths j).pos.toNat) [])) c.val
          | none => 0) +
        (match (v.lineFor .rv64i).access.bind (·.kind) with
          | some a => srcSum widths (boolTable boolBits) pub .memory j
              (form ⟨widths, lowestAddress⟩ .memory rdResidual
                  (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf a) .NOOP
                  ((loadFormForTable .rv64i a).getD (posDigit boolBits j 0) []) ++
                form ⟨widths, lowestAddress⟩ .memory ramResidual
                  (posDigit boolBits j 0 + 8 * Configuration.rv64i.accessKinds.idxOf a) .NOOP
                  ((storeFormTable a).getD (posDigit boolBits j 0) [])) c.val
          | none => 0) +
        (match (v.lineFor .rv64i).rails with
          | .compare kk _ => srcSum widths (boolTable boolBits) pub .compare j
              (compareBlock ⟨widths, lowestAddress⟩ kk
                ((laneParts boolBits widths j).pos.toNat)) c.val
          | _ => 0) +
        Tables.ofBool (isBranch v) *
          Tables.ofBool (Layout.readColumn (boolBits j) Layout.shouldBranchColumn) *
          srcSum widths (boolTable boolBits) pub .branch j
            (form ⟨widths, lowestAddress⟩ .branch nextPCResidual 0 .NOOP branchForm) c.val +
        if c.val = Lane.controlResidualColumn then 1 else 0 := by
  have hmem : v ∈ Configuration.rv64i.variants := List.mem_of_getElem? hvq
  rw [routedWitness_laneRoute, sum_laneRouter,
    toggleSum_variant boolBits widths pub j hf _ _ hq hvq,
    toggleSum_shift boolBits widths pub j hf hs hot₀ hot₁ _ _ hv,
    toggleSum_memory boolBits widths pub j hf hs hot₀ _ _ hv hmem,
    toggleSum_compare boolBits widths pub j hf hs hot₀ hot₁ _ _ hv,
    toggleSum_branch boolBits widths pub j hf hs _ _ hv]

end BinaryJoltQed.Protocol.Routes
