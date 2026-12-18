import BinaryJoltQed.Protocol.Routes.Correct.Dense
import BinaryJoltQed.Protocol.Constraints.Indices
import BinaryJoltQed.Protocol.Constraints.RowEncoding

/-!
# Route correctness: the sources of a wire

A wire of the lane builder reads bit `bit` of a source word (`Wire`), and `sources` lists the
source indices of router `r` that the wire toggles (Rust `Builder::wire`,
`public/routes/builder.rs::wire`). This file shows that, over $\mathbb{F}_2$ and on any Boolean
table, the source table summed over these indices is bit `bit` of the source word that
`Sources.fromParts` builds from the lane row, base words and source parts of the cycle
(`sum_sources`):
$$\sum_{x\in\mathrm{sources}(r,v,\mathrm{src},\mathrm{bit})}\mathrm{Source}_r[x,j]
=\mathrm{fromParts}(\mathrm{laneRow}_j,\mathrm{laneBase}_j,\mathrm{laneParts}_j)
(\mathrm{src})_{\mathrm{bit}}.$$

The cases follow `variantSources` and `routerWord`:

* a source word of the router's list is one index, `64 n + bit` (`Tables.source` reads word `n`
  there);
* `Inc`, `KeysDiffer`, `ShouldBranch` and `JalrLowBit` are committed columns, read through
  `Tables.variantBits` at `512 + y` (every such column lies below `Tables.variantEnd`);
* `One` and `LowestAddress` are the constant index 768;
* `RdWriteValue` is `RdPre` plus, off stores, `Inc`, which matches
  $\mathrm{RdPre}+(1+\mathrm{Store})\mathrm{Inc}$ of `laneBase` when the fetched `Store` is
  `Routes.isStore` of the variant (`store_eq_isStore_of_storesRow`);
* `Pos` and `RamAddress` expand to the parities of indicator columns (`indicatorSources`), which
  are the digit bits `Layout.digitBit` that `laneParts` decodes; the RAM address bits from 3 up
  are the RAM index bits, located by `ramAddressDigit`.

No hypothesis on the layout is needed: committed sources are cut off at column 256 exactly where
`Layout.readColumn` reads zero, and every RAM chunk column lies below `Tables.variantEnd` by
construction. The sources a router cannot route (`Routable`) are excluded: `RamReadValue` for the
Variant router, and the sources outside `routerWord` for the others.

`Routes.isStore` is `Protocol.isStore` by definition (`isStore_eq_protocolIsStore`), and
`Protocol.stores_eq_isStore` relates both to `Bytecode.stores` on the RV64I variants.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Routes

open BinaryJoltQed.Bytecode
open Layout (ChunkWidths)
open Tables (LaneRouter PublicRows logKRam logKBytecode ofBool)

/-! ## Bits over `ZMod 2` -/

/-- An element of $\mathbb{F}_2$ is the embedding of whether it is 1. -/
theorem ofBool_decide_eq_one (x : ZMod 2) : (ofBool (decide (x = 1)) : ZMod 2) = x := by
  fin_cases x <;> rfl

/-- Bit `i < 64` of `wordOf f`, embedded in $\mathbb{F}_2$, is `f i`. -/
theorem ofBool_getLsbD_wordOf (f : Fin 64 → ZMod 2) (i : Fin 64) :
    (ofBool ((wordOf f).getLsbD i) : ZMod 2) = f i := by
  unfold wordOf
  rw [getLsbD_boolWord, ofBool_decide_eq_one]

/-- Bit `i < 64` of `wordOf f`, embedded in $\mathbb{F}_2$, is `f i`, with a natural index. -/
theorem ofBool_getLsbD_wordOf' (f : Fin 64 → ZMod 2) (i : ℕ) (hi : i < 64) :
    (ofBool ((wordOf f).getLsbD i) : ZMod 2) = f ⟨i, hi⟩ :=
  ofBool_getLsbD_wordOf f ⟨i, hi⟩

/-- Bit `i < 64` of `boolWord g`, with a natural index. -/
theorem getLsbD_boolWord' (g : Fin 64 → Bool) (i : ℕ) (hi : i < 64) :
    (boolWord g).getLsbD i = g ⟨i, hi⟩ :=
  getLsbD_boolWord g ⟨i, hi⟩

/-- A sum over a filtered list is the sum of the terms that pass the filter. -/
theorem sum_map_filter {α : Type*} (p : α → Bool) (f : α → ZMod 2) (l : List α) :
    ((l.filter p).map f).sum = (l.map fun x => if p x then f x else 0).sum := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    by_cases h : p a <;> simp [h, ih]

/-! ## Bits of decoded digits and indices -/

/-- Bit `i` of `d + 2^k r` for `d < 2^k`: bit `i` of `d` below `k`, bit `i - k` of `r` above. -/
theorem testBit_add_two_pow_mul (d r k i : ℕ) (hd : d < 2 ^ k) :
    (d + 2 ^ k * r).testBit i = if i < k then d.testBit i else r.testBit (i - k) := by
  split
  · rename_i hi
    have h := Nat.testBit_mod_two_pow (d + 2 ^ k * r) k i
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd] at h
    simp [hi] at h
    exact h.symm
  · rename_i hi
    have h := Nat.testBit_div_two_pow (n := k) (d + 2 ^ k * r) (i - k)
    rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos k), Nat.div_eq_of_lt hd, Nat.zero_add,
      Nat.sub_add_cancel (Nat.le_of_not_lt hi)] at h
    exact h.symm

/-- The number with bit `i` set exactly when `g i`, for `i < n`; its bound is `sum_pow_lt`. -/
theorem testBit_sum_pow (g : ℕ → Bool) (n : ℕ) (i : ℕ) :
    ((List.range n).map fun i => if g i then 2 ^ i else 0).sum.testBit i =
      (decide (i < n) && g i) := by
  induction n generalizing i with
  | zero => simp
  | succ n ih =>
    have e : ((List.range (n + 1)).map fun i => if g i then 2 ^ i else 0).sum =
        ((List.range n).map fun i => if g i then 2 ^ i else 0).sum +
          2 ^ n * (if g n then 1 else 0) := by
      rw [List.range_succ, List.map_append, List.sum_append]
      cases h : g n <;> simp [h]
    rw [e, testBit_add_two_pow_mul _ _ _ _ (sum_pow_lt g n), ih]
    by_cases hi : i < n
    · simp [hi, show i < n + 1 by omega]
    · by_cases hn : i = n
      · subst hn; cases g i <;> simp
      · have h1 : (1 : ℕ).testBit (i - n) = false :=
          Nat.testBit_lt_two_pow (Nat.one_lt_two_pow (by omega))
        cases g n <;> simp [hi, show ¬ i < n + 1 by omega, h1]

/-- Bit `i` of a decoded digit is the digit bit `i` below the chunk width, and zero above; no
one-hot assumption is needed. -/
theorem testBit_digit (row : Fin Layout.width → Bool) (s k i : ℕ) :
    (Layout.digit row s k).testBit i = (decide (i < k) && Layout.digitBit row s k i) :=
  testBit_sum_pow _ k i

/-- The digit bit that a located RAM address bit reads, or `false` when no chunk holds it. -/
def locatedBit (row : Fin Layout.width → Bool) : Option ((ℕ × ℕ) × ℕ) → Bool
  | none => false
  | some ((s, k), d) => Layout.digitBit row s k d

/-- `ramAddressDigit.go` locates bit `bit - low` of the index decoded from the chunks `cs`. -/
theorem testBit_indexOf_go (row : Fin Layout.width → Bool) (bit : ℕ) :
    ∀ (cs : List (ℕ × ℕ)) (low : ℕ), low ≤ bit →
      (Layout.indexOf row cs).testBit (bit - low) = locatedBit row (ramAddressDigit.go bit low cs)
  | [], low, _ => by simp [Layout.indexOf, ramAddressDigit.go, locatedBit]
  | (s, k) :: cs, low, hl => by
    simp only [Layout.indexOf, ramAddressDigit.go]
    rw [testBit_add_two_pow_mul _ _ _ _ (digit_lt_two_pow row s k)]
    by_cases h : bit < low + k
    · have h' : low ≤ bit ∧ bit < low + k := ⟨hl, h⟩
      simp [show bit - low < k by omega, h', testBit_digit, locatedBit]
    · simp only [show ¬ bit - low < k by omega, ↓reduceIte, show ¬ (low ≤ bit ∧ bit < low + k) by omega]
      rw [← testBit_indexOf_go row bit cs (low + k) (by omega)]
      congr 1
      omega

/-- A chunk that `ramAddressDigit.go` returns is one of its chunks. -/
theorem mem_of_go {bit low : ℕ} {cs : List (ℕ × ℕ)} {s k d : ℕ}
    (h : ramAddressDigit.go bit low cs = some ((s, k), d)) : (s, k) ∈ cs := by
  induction cs generalizing low with
  | nil => simp [ramAddressDigit.go] at h
  | cons c cs ih =>
    obtain ⟨s', k'⟩ := c
    simp only [ramAddressDigit.go] at h
    split at h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h
      obtain ⟨⟨rfl, rfl⟩, -⟩ := h
      simp
    · exact List.mem_cons_of_mem _ (ih h)

/-! ## Committed columns below `variantEnd` -/

/-- Placing more chunks after a list does not move the chunks of the list. -/
theorem startAt_append (s : ℕ) (l₁ l₂ : List ℕ) (c : ℕ) (hc : c < l₁.length) :
    Layout.startAt s (l₁ ++ l₂) c = Layout.startAt s l₁ c := by
  induction l₁ generalizing s c with
  | nil => simp at hc
  | cons k ks ih =>
    cases c with
    | zero => rfl
    | succ c =>
      simp only [List.cons_append, Layout.startAt]
      exact ih _ c (by simp at hc; omega)

/-- `variantEnd` is at least the number of fixed columns. -/
theorem fixedColumns_le_variantEnd (widths : ChunkWidths) :
    Layout.fixedColumns ≤ Tables.variantEnd widths :=
  Layout.le_startAt _ _ _

/-- Every indicator column of a RAM chunk lies below `variantEnd`. -/
theorem lt_variantEnd_of_mem_ramChunks (widths : ChunkWidths) {s k : ℕ}
    (h : (s, k) ∈ Layout.ramChunks widths) {y : ℕ} (hy : y < s + Layout.indicators k) :
    y < Tables.variantEnd widths := by
  simp only [Layout.ramChunks, List.mem_map, List.mem_finRange, true_and, Prod.mk.injEq] at h
  obtain ⟨i, rfl, rfl⟩ := h
  have h₁ := Layout.startAt_add_le Layout.fixedColumns widths.ram i i.isLt
  have h₂ := Layout.startAt_mono Layout.fixedColumns widths.ram (c := i + 1)
    (c' := widths.ram.length) i.isLt
  have e : Layout.chunkStart widths (Layout.ramChunk widths i) =
      Layout.startAt Layout.fixedColumns widths.ram i :=
    startAt_append _ _ _ _ i.isLt
  have e' : Layout.indicators widths.ram[i] = Layout.indicators widths.ram[i.val] := rfl
  unfold Tables.variantEnd
  omega

/-! ## The source tables at the indices of a wire -/

section Table

variable {T : ℕ} (widths : ChunkWidths) (bits : Fin T → Fin 256 → ZMod 2)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)

/-- The Variant source at `64 n + bit` (`n < 8`, `bit < 64`) is bit `bit` of the Variant word
`n`. -/
theorem srcAt_variant_word {x : ℕ} (n : ℕ) (hn : n < 8) (bit : ℕ) (hb : bit < 64)
    (hx : x = 64 * n + bit) :
    srcAt widths bits pub .variant j x = Tables.variantWord widths bits pub ⟨n, hn⟩ ⟨bit, hb⟩ j := by
  subst hx
  have hlt : 64 * n + bit < 2 ^ LaneRouter.sourceBits .variant := by
    simp only [LaneRouter.sourceBits]; omega
  have hs : (Tables.slice (64 * n + bit) 6 4).val = n := by
    simp only [Tables.slice, Nat.reducePow]; omega
  have hb' : Tables.slice (64 * n + bit) 0 6 = ⟨bit, hb⟩ :=
    Fin.ext (by simp only [Tables.slice, Nat.reducePow]; omega)
  simp only [srcAt, natExt, hlt, ↓reduceDIte, Tables.source, hs, hb', Tables.variantBits,
    show ¬ (512 ≤ 64 * n + bit) by omega, false_and, ↓reduceIte,
    show 64 * n + bit ≠ 768 by omega, add_zero]
  rw [Finset.sum_eq_single ⟨n, hn⟩]
  · simp
  · intro m _ hm
    simp [show n ≠ m.val from fun h => hm (Fin.ext h.symm)]
  · simp

/-- The Variant source at `512 + y` is committed column `y`, for a column below 256 and below
`variantEnd`. -/
theorem srcAt_variant_committed {x : ℕ} (y : ℕ) (hy : y < 256)
    (he : y < Tables.variantEnd widths) (hx : x = 512 + y) :
    srcAt widths bits pub .variant j x = Tables.column bits j y := by
  subst hx
  have hlt : 512 + y < 2 ^ LaneRouter.sourceBits .variant := by
    simp only [LaneRouter.sourceBits]; omega
  have hs : ∀ m : Fin 8, (Tables.slice (512 + y) 6 4).val ≠ m.val := by
    intro m; have := m.isLt; simp only [Tables.slice, Nat.reducePow]; omega
  simp only [srcAt, natExt, hlt, ↓reduceDIte, Tables.source, hs, ↓reduceIte, zero_mul,
    Finset.sum_const_zero, zero_add, Tables.variantBits, show 512 ≤ 512 + y by omega,
    show 512 + y - 512 = y by omega, he, and_self, show 512 + y ≠ 768 by omega, add_zero]

/-- The Variant source at the constant index 768 is one. -/
theorem srcAt_variant_one : srcAt widths bits pub .variant j variantOne = 1 := by
  have hlt : 768 < 2 ^ LaneRouter.sourceBits .variant := by
    simp only [LaneRouter.sourceBits]; omega
  have hs : ∀ m : Fin 8, (Tables.slice 768 6 4).val ≠ m.val := by
    intro m; have := m.isLt; simp only [Tables.slice, Nat.reducePow]; omega
  have hc : Tables.variantBits widths bits ⟨768, hlt⟩ j = 0 := by
    unfold Tables.variantBits Tables.column
    have h : ¬ ((⟨768, hlt⟩ : Fin (2 ^ LaneRouter.sourceBits .variant)).val - 512 < 256) := by
      change ¬ (768 - 512 < 256); omega
    simp only [h, ↓reduceDIte, ite_self]
  simp only [variantOne, srcAt, natExt, hlt, ↓reduceDIte, Tables.source, hs, ↓reduceIte,
    zero_mul, Finset.sum_const_zero, zero_add]
  show Tables.variantBits widths bits ⟨768, hlt⟩ j + 1 = 1
  rw [hc, zero_add]

/-- The Shift source at `bit < 64` is bit `bit` of `Rs2`, the Shift router's only word. -/
theorem srcAt_shift {x : ℕ} (bit : ℕ) (hb : bit < 64) (hx : x = bit) :
    srcAt widths bits pub .shift j x = Tables.rs2 widths bits pub ⟨bit, hb⟩ j := by
  subst hx
  simp only [srcAt, natExt, LaneRouter.sourceBits, Nat.reducePow, hb, ↓reduceDIte, Tables.source]

/-- The Memory source at `64 n + bit` is bit `bit` of `RamRead` for `n = 0` and of `RdPre`
for `n = 1`. -/
theorem srcAt_memory {x : ℕ} (n : ℕ) (hn : n < 2) (bit : ℕ) (hb : bit < 64)
    (hx : x = 64 * n + bit) :
    srcAt widths bits pub .memory j x =
      if n = 0 then Tables.ramRead widths bits pub ⟨bit, hb⟩ j
      else Tables.rdPre widths bits pub ⟨bit, hb⟩ j := by
  subst hx
  have hlt : 64 * n + bit < 2 ^ LaneRouter.sourceBits .memory := by
    simp only [LaneRouter.sourceBits]; omega
  have hb' : Tables.slice (64 * n + bit) 0 6 = ⟨bit, hb⟩ :=
    Fin.ext (by simp only [Tables.slice, Nat.reducePow]; omega)
  have hs : (Tables.slice (64 * n + bit) 6 1).val = n := by
    simp only [Tables.slice, Nat.reducePow]; omega
  simp only [srcAt, natExt, hlt, ↓reduceDIte, Tables.source, hb', hs]
  interval_cases n <;> simp [ofBool, CharTwo.add_self_eq_zero]

/-- The Compare source at `64 n + bit`, `n < 3`, is bit `bit` of the Compare word `n`
(`Rs1`, `Rs2`, `Imm`). -/
theorem srcAt_compare_word {x : ℕ} (n : ℕ) (hn : n < 3) (bit : ℕ) (hb : bit < 64)
    (hx : x = 64 * n + bit) :
    srcAt widths bits pub .compare j x = Tables.compareWord widths bits pub ⟨n, hn⟩ ⟨bit, hb⟩ j := by
  subst hx
  have hlt : 64 * n + bit < 2 ^ LaneRouter.sourceBits .compare := by
    simp only [LaneRouter.sourceBits]; omega
  have hb' : Tables.slice (64 * n + bit) 0 6 = ⟨bit, hb⟩ :=
    Fin.ext (by simp only [Tables.slice, Nat.reducePow]; omega)
  have hs : (Tables.slice (64 * n + bit) 6 2).val = n := by
    simp only [Tables.slice, Nat.reducePow]; omega
  simp only [srcAt, natExt, hlt, ↓reduceDIte, Tables.source, hb', hs,
    show n ≠ 3 by omega, false_and, ↓reduceIte, add_zero]
  rw [Finset.sum_eq_single ⟨n, hn⟩]
  · simp
  · intro m _ hm
    simp [show n ≠ m.val from fun h => hm (Fin.ext h.symm)]
  · simp

/-- The Compare source at `192 = 64 · 3`, bit 0 of the constant word, is one. -/
theorem srcAt_compare_one {x : ℕ} (hx : x = 192) :
    srcAt widths bits pub .compare j x = 1 := by
  subst hx
  have hlt : 192 < 2 ^ LaneRouter.sourceBits .compare := by decide
  have h3 : (Tables.slice 192 6 2).val = 3 ∧ (Tables.slice 192 0 6).val = 0 := by decide
  have hs : ∀ m : Fin 3, (3 : ℕ) ≠ m.val := fun m => Nat.ne_of_gt m.isLt
  simp only [srcAt, natExt, hlt, ↓reduceDIte, Tables.source, h3, hs, ↓reduceIte, zero_mul,
    Finset.sum_const_zero, zero_add, and_self]

/-- The Branch source at `64 n + bit` is bit `bit` of `FT` for `n = 0` and of `PCImm` for
`n = 1`. -/
theorem srcAt_branch {x : ℕ} (n : ℕ) (hn : n < 2) (bit : ℕ) (hb : bit < 64)
    (hx : x = 64 * n + bit) :
    srcAt widths bits pub .branch j x =
      if n = 0 then Tables.ft widths bits pub ⟨bit, hb⟩ j
      else Tables.pcImm widths bits pub ⟨bit, hb⟩ j := by
  subst hx
  have hlt : 64 * n + bit < 2 ^ LaneRouter.sourceBits .branch := by
    simp only [LaneRouter.sourceBits]; omega
  have hb' : Tables.slice (64 * n + bit) 0 6 = ⟨bit, hb⟩ :=
    Fin.ext (by simp only [Tables.slice, Nat.reducePow]; omega)
  have hs : (Tables.slice (64 * n + bit) 6 1).val = n := by
    simp only [Tables.slice, Nat.reducePow]; omega
  simp only [srcAt, natExt, hlt, ↓reduceDIte, Tables.source, hb', hs]
  interval_cases n <;> simp [ofBool, CharTwo.add_self_eq_zero]

end Table

/-! ## Source words of a Boolean table -/

section Cycle

/-- `false` embeds as 0. -/
@[simp] theorem ofBool_false : (ofBool false : ZMod 2) = 0 := rfl

/-- `true` embeds as 1. -/
@[simp] theorem ofBool_true : (ofBool true : ZMod 2) = 1 := rfl

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)

/-- Column `y` of the $\mathbb{F}_2$ table of `B` is the embedded `Layout.readColumn`. -/
theorem column_boolTable (y : ℕ) :
    Tables.column (boolTable B) j y = ofBool (Layout.readColumn (B j) y) :=
  Tables.column_ofBool (R := ZMod 2) B j y

/-- The indicator sources of digit bit `i` of a chunk, summed over the Variant source table,
give that digit bit (`Layout.digitBit`, Rust `Chunk::digit_bit`), provided the chunk's columns
lie below `variantEnd`. Columns from 256 on are absent from `indicatorSources` and read as zero
in `Layout.readColumn`. -/
theorem sum_indicatorSources (s k i : ℕ)
    (he : ∀ y, y < s + Layout.indicators k → y < Tables.variantEnd widths) :
    ((indicatorSources s k i).map (srcAt widths (boolTable B) pub .variant j)).sum =
      ofBool (Layout.digitBit (B j) s k i) := by
  unfold indicatorSources Layout.digitBit
  rw [Tables.ofBool_foldl_xor, List.map_map, sum_map_filter, ofBool_false, zero_add]
  congr 1
  refine List.map_congr_left fun y hy => ?_
  rw [List.mem_range] at hy
  simp only [Function.comp_apply, committedSource]
  by_cases h : s + y < 256
  · rw [srcAt_variant_committed widths _ pub j (s + y) h (he _ (by omega)) rfl, column_boolTable]
    cases (y + 1).testBit i <;> cases Layout.readColumn (B j) (s + y) <;> simp [h]
  · have hr : Layout.readColumn (B j) (s + y) = false := by
      simp [Layout.readColumn, Layout.width, h]
    simp [h, hr]

/-- The columns of the two position chunks lie below `variantEnd`. -/
theorem pos_lt_variantEnd (d : Fin 2) (y : ℕ)
    (hy : y < Layout.posChunkStart d + Layout.indicators 3) : y < Tables.variantEnd widths := by
  have := fixedColumns_le_variantEnd widths
  have hd := d.isLt
  simp only [Layout.posChunkStart, Layout.indicators, Layout.fixedColumns, Nat.reducePow] at hy this
  omega

/-- Bit `i` of the position index decoded from the two position chunks: digit bit `i` of the low
chunk below 3, digit bit `i - 3` of the high chunk below 6, and zero above. -/
theorem testBit_posIndex (row : Fin Layout.width → Bool) (i : ℕ) :
    (Layout.indexOf row [(Layout.posChunkStart 0, 3), (Layout.posChunkStart 1, 3)]).testBit i =
      if i < 3 then Layout.digitBit row (Layout.posChunkStart 0) 3 i
      else if i < 6 then Layout.digitBit row (Layout.posChunkStart 1) 3 (i - 3) else false := by
  simp only [Layout.indexOf, mul_zero, add_zero]
  rw [testBit_add_two_pow_mul _ _ _ _ (digit_lt_two_pow _ _ _), testBit_digit, testBit_digit]
  by_cases h3 : i < 3
  · simp [h3]
  · by_cases h6 : i < 6
    · simp [h3, h6, show i - 3 < 3 by omega]
    · simp [h3, h6, show ¬ i - 3 < 3 by omega]

/-- Bit `i < 64` of the `Pos` source word of `laneParts`. -/
theorem getLsbD_pos (i : ℕ) (hi : i < 64) :
    ((laneParts B widths j).pos.zeroExtend 64).getLsbD i =
      if i < 3 then Layout.digitBit (B j) (Layout.posChunkStart 0) 3 i
      else if i < 6 then Layout.digitBit (B j) (Layout.posChunkStart 1) 3 (i - 3) else false := by
  have hp := testBit_posIndex (B j) i
  simp only [laneParts, BitVec.getLsbD_setWidth, BitVec.getLsbD_ofNat]
  by_cases h3 : i < 3
  · simp only [h3, ↓reduceIte] at hp
    simp [h3, hi, show i < 8 by omega]
    exact hp
  · by_cases h6 : i < 6
    · simp only [h3, h6, ↓reduceIte] at hp
      simp [h3, h6, hi, show i < 8 by omega]
      exact hp
    · simp only [h3, h6, ↓reduceIte] at hp
      simp [h3, h6]
      intro _ _
      exact hp

/-- Bit `i < 64` of the `RamAddress` source word, $8k+(\mathrm{Pos}\bmod 8)$: the low position
digit bit below 3, and from 3 on the digit bit of the RAM chunk that `ramAddressDigit` locates
(zero above the RAM exponent). -/
theorem getLsbD_ramAddress (row : BytecodeRow) (base : BaseWords)
    (lowestAddress : BitVec 64) (i : ℕ) (hi : i < 64) :
    (Sources.fromParts row base (laneParts B widths j) lowestAddress .RamAddress).getLsbD i =
      if i < 3 then Layout.digitBit (B j) (Layout.posChunkStart 0) 3 i
      else locatedBit (B j) (ramAddressDigit widths i) := by
  have hpos := getLsbD_pos B widths j i hi
  simp only [Sources.fromParts, BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_and,
    hpos, hi, decide_true, Bool.true_and]
  by_cases h3 : i < 3
  · have h7 : (7#64).getLsbD i = true := by interval_cases i <;> decide
    simp [h3, h7]
  · have h7 : (7#64).getLsbD i = false := by
      rw [BitVec.getLsbD_ofNat, Nat.testBit_lt_two_pow (lt_of_lt_of_le (by norm_num : 7 < 2 ^ 3)
        (Nat.pow_le_pow_right (by norm_num) (by omega))), Bool.and_false]
    have hg := testBit_indexOf_go (B j) i (Layout.ramChunks widths) 3 (by omega)
    simp only [h3, decide_false, Bool.not_false, Bool.true_and, h7, Bool.and_false, Bool.xor_false,
      ↓reduceIte, laneParts, BitVec.getLsbD_ofNat, show i - 3 < 64 by omega]
    exact hg

/-! ## The sources of a wire -/

/-- The sources that router `r` routes: every source but `RamReadValue` for the Variant router
(`variantSources` gives it no index; no RV64I line form reads it), and the sources of the
router's word list (`routerWord`) for the other routers. The Variant router admits `PrevAddress`
and `PrevFT2` although `variantSources` gives them no index either: the empty sum is zero, and
both words are zero in `laneBase` (`Constraints/Witness.lean`), so `sum_sources` holds for them. -/
def Routable : LaneRouter → Source → Bool
  | .variant, src => src != .RamReadValue
  | r, src => (routerWord r src).isSome

/-- **Variant sources.** Over $\mathbb{F}_2$ and on any Boolean table `B`, the Variant source
table summed over the indices that a wire of source `src` and bit `bit < 64` toggles
(`variantSources`, Rust `Builder::wire` for `Router::Variant`) is bit `bit` of the source word
`Sources.fromParts` of the cycle's lane row, base words and source parts. `RamReadValue` is
excluded. For `RdWriteValue` the fetched `Store` must be `Routes.isStore v`, since the builder
drops the `Inc` index exactly on stores (`Variant::rd_write_sources`) while `laneBase` weights
`Inc` by $1+\mathrm{Store}$. -/
theorem sum_variantSources (lowestAddress : BitVec 64) (v : Variant) (src : Source) (bit : ℕ)
    (hb : bit < 64) (hr : src ≠ .RamReadValue)
    (hstore : src = .RdWriteValue →
      Tables.store widths (boolTable B) pub j = ofBool (isStore v)) :
    ((variantSources ⟨widths, lowestAddress.toNat⟩ v src bit).map
        (srcAt widths (boolTable B) pub .variant j)).sum =
      ofBool ((Sources.fromParts (laneRow B widths pub j) (laneBase B widths pub j)
        (laneParts B widths j) lowestAddress src).getLsbD bit) := by
  have hfix : ∀ y, y < Layout.fixedColumns → y < Tables.variantEnd widths := fun y hy =>
    lt_of_lt_of_le hy (fixedColumns_le_variantEnd widths)
  have hcol : ∀ y, y < Layout.fixedColumns →
      srcAt widths (boolTable B) pub .variant j (committedSource y) =
        ofBool (Layout.readColumn (B j) y) := fun y hy => by
    rw [srcAt_variant_committed widths _ pub j (x := committedSource y) y
      (lt_of_lt_of_le hy (by decide)) (hfix y hy) rfl, column_boolTable]
  have hflag : ∀ (y : ℕ) (b : Bool), y < Layout.fixedColumns → Layout.readColumn (B j) y = b →
      ((if bit = 0 then [committedSource y] else []).map
        (srcAt widths (boolTable B) pub .variant j)).sum =
        ofBool ((if b then 1#64 else 0#64).getLsbD bit) := fun y b hy hyb => by
    by_cases h0 : bit = 0
    · subst h0
      simp only [↓reduceIte, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
        hcol y hy, hyb]
      cases b <;> rfl
    · simp only [h0, ↓reduceIte, List.map_nil, List.sum_nil]
      cases b <;> simp [BitVec.getLsbD_one, h0]
  have hsingle : ∀ x, ([x].map (srcAt widths (boolTable B) pub .variant j)).sum =
      srcAt widths (boolTable B) pub .variant j x := fun x => by simp
  cases src
  case Rs1Value =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneBase]
    rw [srcAt_variant_word widths _ pub j 0 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case Rs2Value =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneBase]
    rw [srcAt_variant_word widths _ pub j 1 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case RdPreValue =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneBase]
    rw [srcAt_variant_word widths _ pub j 2 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case Imm =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneRow]
    rw [srcAt_variant_word widths _ pub j 3 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case FallThroughPC =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneRow]
    rw [srcAt_variant_word widths _ pub j 4 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case PCPlusImm =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneRow]
    rw [srcAt_variant_word widths _ pub j 5 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case PC =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneRow]
    rw [srcAt_variant_word widths _ pub j 6 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case NextPC =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneBase]
    rw [srcAt_variant_word widths _ pub j 7 (by norm_num) bit hb (by omega),
      ofBool_getLsbD_wordOf' _ _ hb]
    rfl
  case Inc =>
    simp only [variantSources, variantWord, hsingle, Sources.fromParts, laneParts]
    rw [srcAt_variant_committed widths _ pub j bit (by omega)
        (hfix bit (by simp only [Layout.fixedColumns]; omega)) (by omega),
      column_boolTable, getLsbD_boolWord' _ _ hb]
    rfl
  case RdWriteValue =>
    have hs := hstore rfl
    simp only [Sources.fromParts, laneBase]
    rw [ofBool_getLsbD_wordOf' _ _ hb, hs]
    simp only [variantSources]
    cases isStore v
    · simp only [Bool.false_eq_true, ↓reduceIte, List.map_cons, List.map_nil, List.sum_cons,
        List.sum_nil, add_zero, ofBool_false, one_mul]
      rw [srcAt_variant_word widths _ pub j 2 (by norm_num) bit hb (by omega),
        srcAt_variant_committed widths _ pub j bit (by omega)
          (hfix bit (by simp only [Layout.fixedColumns]; omega)) (by omega)]
      rfl
    · simp only [↓reduceIte, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero,
        ofBool_true, show (1 : ZMod 2) + 1 = 0 by decide, zero_mul]
      rw [srcAt_variant_word widths _ pub j 2 (by norm_num) bit hb (by omega)]
      rfl
  case RamReadValue => exact absurd rfl hr
  case PrevAddress =>
    simp [variantSources, variantWord, Sources.fromParts, laneBase]
  case PrevFT2 =>
    simp [variantSources, variantWord, Sources.fromParts, laneBase]
  case LowestAddress =>
    simp only [variantSources, Sources.fromParts, ← BitVec.testBit_toNat]
    cases lowestAddress.toNat.testBit bit
    · simp
    · simp only [↓reduceIte, hsingle, ofBool_true]
      exact srcAt_variant_one widths _ pub j
  case One =>
    simp only [variantSources, Sources.fromParts, BitVec.getLsbD_one]
    by_cases h0 : bit = 0
    · simp only [h0, ↓reduceIte, hsingle]
      rw [srcAt_variant_one]
      rfl
    · simp [h0]
  case KeysDiffer =>
    exact hflag _ _ (by decide) rfl
  case ShouldBranch =>
    exact hflag _ _ (by decide) rfl
  case JalrLowBit =>
    exact hflag _ _ (by decide) rfl
  case Pos =>
    simp only [Sources.fromParts]
    rw [getLsbD_pos B widths j bit hb]
    simp only [variantSources]
    by_cases h3 : bit < 3
    · simp only [h3, ↓reduceIte]
      exact sum_indicatorSources B widths pub j _ 3 bit (pos_lt_variantEnd widths 0)
    · by_cases h6 : bit < 6
      · simp only [h3, h6, ↓reduceIte]
        exact sum_indicatorSources B widths pub j _ 3 (bit - 3) (pos_lt_variantEnd widths 1)
      · simp [h3, h6]
  case RamAddress =>
    rw [getLsbD_ramAddress B widths j _ _ lowestAddress bit hb]
    simp only [variantSources]
    by_cases h3 : bit < 3
    · simp only [h3, ↓reduceIte]
      exact sum_indicatorSources B widths pub j _ 3 bit (pos_lt_variantEnd widths 0)
    · simp only [h3, ↓reduceIte]
      cases hg : ramAddressDigit widths bit with
      | none => simp [locatedBit]
      | some a =>
        obtain ⟨⟨s, k⟩, d⟩ := a
        simp only [locatedBit]
        exact sum_indicatorSources B widths pub j s k d
          (fun y hy => lt_variantEnd_of_mem_ramChunks widths (mem_of_go hg) hy)

/-- **Sources of a wire.** Over $\mathbb{F}_2$ and on any Boolean table `B`, the source table of
router `r` summed over the indices that a wire of source `src` and bit `bit < 64` toggles
(`sources`, Rust `Builder::wire`) is bit `bit` of the source word `Sources.fromParts` of the
cycle's lane row, base words and source parts, for every source the router routes
(`Routable`). The store hypothesis is used only for `RdWriteValue` in the Variant router
(`sum_variantSources`); `store_eq_isStore_of_storesRow` supplies it on a fetched `StoresRow`.
This is the source factor of each toggle in the sum over toggles of `routedWitness_laneRoute`
(`toggleSum`). -/
theorem sum_sources (r : LaneRouter) (lowestAddress : BitVec 64) (v : Variant) (src : Source)
    (bit : ℕ) (hb : bit < 64) (hr : Routable r src = true)
    (hstore : src = .RdWriteValue →
      Tables.store widths (boolTable B) pub j = ofBool (isStore v)) :
    ((sources ⟨widths, lowestAddress.toNat⟩ r v src bit).map
      (srcAt widths (boolTable B) pub r j)).sum =
      ofBool ((Sources.fromParts (laneRow B widths pub j) (laneBase B widths pub j)
        (laneParts B widths j) lowestAddress src).getLsbD bit) := by
  cases r with
  | variant =>
    exact sum_variantSources B widths pub j lowestAddress v src bit hb
      (by simpa [Routable] using hr) hstore
  | shift =>
    cases src <;> simp [Routable, routerWord] at hr
    simp only [sources, routerWord, reduceCtorEq, false_and, ↓reduceIte, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, add_zero, Sources.fromParts, laneBase]
    rw [srcAt_shift widths _ pub j bit hb (by omega), ofBool_getLsbD_wordOf' _ _ hb]
  | memory =>
    cases src <;> simp [Routable, routerWord] at hr <;>
      simp only [sources, routerWord, reduceCtorEq, false_and, ↓reduceIte, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, add_zero, Sources.fromParts, laneBase]
    · rw [srcAt_memory widths _ pub j 0 (by norm_num) bit hb (by omega),
        ofBool_getLsbD_wordOf' _ _ hb]
      rfl
    · rw [srcAt_memory widths _ pub j 1 (by norm_num) bit hb (by omega),
        ofBool_getLsbD_wordOf' _ _ hb]
      rfl
  | compare =>
    cases src <;> simp [Routable, routerWord] at hr <;>
      simp only [sources, routerWord, reduceCtorEq, false_and, ↓reduceIte, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, add_zero, Sources.fromParts, laneBase, laneRow]
    · rw [srcAt_compare_word widths _ pub j 0 (by norm_num) bit hb (by omega),
        ofBool_getLsbD_wordOf' _ _ hb]
      rfl
    · rw [srcAt_compare_word widths _ pub j 1 (by norm_num) bit hb (by omega),
        ofBool_getLsbD_wordOf' _ _ hb]
      rfl
    · rw [srcAt_compare_word widths _ pub j 2 (by norm_num) bit hb (by omega),
        ofBool_getLsbD_wordOf' _ _ hb]
      rfl
    · by_cases h0 : bit = 0
      · subst h0
        simp only [true_and, ne_eq, not_true_eq_false, ↓reduceIte, List.map_cons, List.map_nil,
          List.sum_cons, List.sum_nil, add_zero]
        rw [srcAt_compare_one widths _ pub j (by omega)]
        rfl
      · simp [h0, BitVec.getLsbD_one]
  | branch =>
    cases src <;> simp [Routable, routerWord] at hr <;>
      simp only [sources, routerWord, reduceCtorEq, false_and, ↓reduceIte, List.map_cons,
        List.map_nil, List.sum_cons, List.sum_nil, add_zero, Sources.fromParts, laneRow]
    · rw [srcAt_branch widths _ pub j 0 (by norm_num) bit hb (by omega),
        ofBool_getLsbD_wordOf' _ _ hb]
      rfl
    · rw [srcAt_branch widths _ pub j 1 (by norm_num) bit hb (by omega),
        ofBool_getLsbD_wordOf' _ _ hb]
      rfl

end Cycle

/-! ## The decode-table forms read routable sources -/

/-- Every term of the form reads a source that router `r` routes. -/
def FormRoutable (r : LaneRouter) (f : Form) : Bool := f.all fun t => Routable r t.source

/-- A wire of a form whose terms read routable sources reads a routable source. -/
theorem routable_of_mem_formWires {r : LaneRouter} {f : Form} (hf : FormRoutable r f = true)
    {w : Wire} (hw : w ∈ formWires f) : Routable r w.source = true := by
  obtain ⟨t, ht, hw⟩ := mem_formWires.mp hw
  obtain ⟨i, -, rfl⟩ := mem_termWires.mp hw
  exact List.all_eq_true.mp hf t ht

/-- No form that the Variant router places for an RV64I variant reads `RamReadValue`
(finite check). -/
theorem routedForms_routable : ∀ v ∈ Configuration.rv64i.variants,
    (routedForms (v.lineFor .rv64i)).all (FormRoutable .variant) = true := by
  decide

/-- Every shift form reads only `Rs2Value`, the Shift router's word (finite check). -/
theorem shiftFormTable_routable :
    ∀ k : ShiftKind, (shiftFormTable k).all (FormRoutable .shift) = true := by
  intro k; cases k <;> decide

/-- Every RV64I load form reads only `RamReadValue` and `RdPreValue`, the Memory router's words
(finite check). -/
theorem loadFormTable_routable : ∀ k ∈ Configuration.rv64i.accessKinds,
    (loadFormForTable .rv64i k).all (FormRoutable .memory) = true := by
  decide

/-- Every store form of an RV64I access kind reads only the Memory router's words (finite
check). -/
theorem storeFormTable_routable : ∀ k ∈ Configuration.rv64i.accessKinds,
    (storeFormTable k).all (FormRoutable .memory) = true := by
  decide

/-- The comparison keys of every key kind read only the Compare router's words (finite
check). -/
theorem keys_routable : ∀ k : KeyKind,
    FormRoutable .compare k.keys.1 = true ∧ FormRoutable .compare k.keys.2 = true := by
  intro k; cases k <;> decide

/-- `branchForm` reads only `FallThroughPC` and `PCPlusImm`, the Branch router's words. -/
theorem branchForm_routable : FormRoutable .branch branchForm = true := by decide

/-! ## The store predicates -/

/-- `Routes.isStore`, which reads the variant's own line, is `Protocol.isStore`, which reads its
`rv64i` line: `Variant.lineFor .rv64i` is `Variant.line` by definition. -/
theorem isStore_eq_protocolIsStore (v : Variant) : isStore v = Protocol.isStore v := rfl

section Fetched

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (j : Fin T)

/-- **The fetched store flag.** At a cycle whose bytecode chunks are one-hot and select a row
that stores `row` (`StoresRow`) with variant `v`, the fetched `Store` is `Routes.isStore v`.
This is the store hypothesis of `sum_sources`; `StoresRow.store` states it with
`Protocol.isStore`, which is `Routes.isStore` by definition (`isStore_eq_protocolIsStore`). -/
theorem store_eq_isStore_of_storesRow
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, Tables.OneHot (B j) c.1 c.2)
    (h : Layout.bytecodeIndex widths (B j) < 2 ^ logKBytecode widths) (row : BytecodeRow)
    (hs : StoresRow pub ⟨_, h⟩ row) (v : Variant) (hv : row.variant = some v) :
    Tables.store widths (boolTable B) pub j = ofBool (isStore v) := by
  obtain ⟨_, hf'⟩ := bytecodeRowSelected_bytecodeIndex (R := ZMod 2) widths B j hot
  have hf : ∀ f, Tables.fetch widths (boolTable B) f j = f ⟨_, h⟩ := fun f => hf' f
  simp only [Tables.store]
  rw [hf]
  simp only [hs.store, hv, Option.any_some, isStore_eq_protocolIsStore]

end Fetched

end BinaryJoltQed.Protocol.Routes
