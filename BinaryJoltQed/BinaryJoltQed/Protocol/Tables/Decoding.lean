module

public import BinaryJoltQed.Protocol.Tables.Lane

/-!
# Protocol tables: agreement with decoding

`regVal_succ`, the register-history recursion, and the agreement of the address products with
Rust's decoding on one-hot chunks: `ramRa_oneHot`, `bcRa_oneHot` and the index bounds.

The conventions are those of `Protocol/Tables.lean`.
-/

@[expose] public section

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Tables

open Layout (ChunkWidths ChunkIndex)

variable {R : Type*} [CommRing R] {T : ℕ}

/-- The register-history recursion: for `j + 1 < T`,
$\mathrm{RegVal}[k,i,j+1]=\mathrm{RegVal}[k,i,j]+\mathrm{RdWa}[k,j](1+\mathrm{Store}[j])
\mathrm{Inc}[i,j]$. -/
theorem regVal_succ (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (k : Fin 32) (i : Fin 64) (j : Fin T)
    (h : j.val + 1 < T) :
    regVal widths bits pub k i ⟨j.val + 1, h⟩ =
      regVal widths bits pub k i j + rdWa widths bits pub k j * (1 + store widths bits pub j) * incTable bits i j := by
  have split : ∀ l : Fin T, (if l < ⟨j.val + 1, h⟩ then (1 : R) else 0) =
      (if l < j then 1 else 0) + (if l = j then 1 else 0) := by
    intro l
    simp only [Fin.lt_def, Fin.ext_iff]
    split_ifs <;> first | (exfalso; omega) | simp
  unfold regVal
  simp only [split, add_mul, Finset.sum_add_distrib, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]

/-! ### Agreement with decoding on one-hot chunks -/

/-- The chunk with first column `s` and `w` index bits is one-hot in the Boolean row `row`: at
most one of its stored indicators (columns `s + v - 1` for $1\le v<2^w$) is set. Then the
restored vector $e_c$ is the indicator of one digit: the set digit, or digit
zero when none is set. `ChunksOneHot` states this for every chunk and cycle. -/
def OneHot (row : Fin Layout.width → Bool) (s w : ℕ) : Prop :=
  ∀ v₁ v₂ : ℕ, 1 ≤ v₁ → v₁ < 2 ^ w → 1 ≤ v₂ → v₂ < 2 ^ w →
    Layout.readColumn row (s + v₁ - 1) = true → Layout.readColumn row (s + v₂ - 1) = true →
    v₁ = v₂

private theorem foldl_xor_false (f : ℕ → Bool) :
    ∀ (l : List ℕ), (∀ j ∈ l, f j = false) → ∀ b : Bool,
      l.foldl (fun acc j => acc ^^ f j) b = b
  | [], _, _ => rfl
  | a :: l, hf, b => by
      rw [List.foldl_cons, hf a (by simp), Bool.xor_false]
      exact foldl_xor_false f l (fun j hj => hf j (by simp [hj])) b

private theorem foldl_xor_single (f : ℕ → Bool) (j₀ : ℕ) :
    ∀ (l : List ℕ), l.Nodup → (∀ j ∈ l, j ≠ j₀ → f j = false) → ∀ b : Bool,
      l.foldl (fun acc j => acc ^^ f j) b = (b ^^ (decide (j₀ ∈ l) && f j₀))
  | [], _, _, b => by simp
  | a :: l, hnd, hf, b => by
      rw [List.foldl_cons, foldl_xor_single f j₀ l (List.nodup_cons.mp hnd).2
        (fun j hj hne => hf j (by simp [hj]) hne)]
      by_cases ha : a = j₀
      · subst ha
        have hl : a ∉ l := (List.nodup_cons.mp hnd).1
        simp [hl]
      · have hfa : f a = false := hf a (by simp) ha
        simp [hfa, Ne.symm ha]

private theorem sum_testBit (v : ℕ) : ∀ w : ℕ,
    ((List.range w).map fun i => if v.testBit i then 2 ^ i else 0).sum = v % 2 ^ w
  | 0 => by simp [Nat.mod_one]
  | w + 1 => by
      rw [List.range_succ, List.map_append, List.sum_append, sum_testBit v w, Nat.mod_pow_succ]
      simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
      congr 1
      rw [Nat.testBit_eq_decide_div_mod_eq]
      rcases Nat.mod_two_eq_zero_or_one (v / 2 ^ w) with h | h <;> simp [h]

/-- The selected digit of a one-hot chunk with a set indicator is decoded by `Layout.digit`. -/
theorem digit_eq_of_set (row : Fin Layout.width → Bool) (s w : ℕ) (hot : OneHot row s w)
    (v₀ : ℕ) (hv₀ : 1 ≤ v₀ ∧ v₀ < 2 ^ w ∧ Layout.readColumn row (s + v₀ - 1) = true) :
    Layout.digit row s w = v₀ := by
  have hbit : ∀ i, Layout.digitBit row s w i = v₀.testBit i := by
    intro i
    unfold Layout.digitBit
    have h := foldl_xor_single (fun j => Layout.readColumn row (s + j) && (j + 1).testBit i)
      (v₀ - 1) (List.range (Layout.indicators w)) List.nodup_range ?_ false
    · rw [h]
      have hmem : v₀ - 1 ∈ List.range (Layout.indicators w) := by
        rw [List.mem_range]; unfold Layout.indicators; omega
      have hcol : s + (v₀ - 1) = s + v₀ - 1 := by omega
      have hv : v₀ - 1 + 1 = v₀ := by omega
      simp [hmem, hcol, hv, hv₀.2.2]
    · intro j hj hne
      rw [List.mem_range] at hj
      unfold Layout.indicators at hj
      cases hr : Layout.readColumn row (s + j)
      · simp
      · exfalso
        apply hne
        have e : s + (j + 1) - 1 = s + j := by omega
        have := hot (j + 1) v₀ (by omega) (by omega) hv₀.1 hv₀.2.1 (by rw [e]; exact hr) hv₀.2.2
        omega
  unfold Layout.digit
  simp only [hbit]
  rw [sum_testBit, Nat.mod_eq_of_lt hv₀.2.1]

/-- A chunk with no set indicator decodes to digit zero. -/
theorem digit_eq_of_unset (row : Fin Layout.width → Bool) (s w : ℕ)
    (h : ∀ v, 1 ≤ v → v < 2 ^ w → Layout.readColumn row (s + v - 1) ≠ true) :
    Layout.digit row s w = 0 := by
  have hbit : ∀ i, Layout.digitBit row s w i = (0 : ℕ).testBit i := by
    intro i
    rw [Nat.zero_testBit]
    unfold Layout.digitBit
    have h' := foldl_xor_false (fun j => Layout.readColumn row (s + j) && (j + 1).testBit i)
      (List.range (Layout.indicators w)) ?_ false
    · simpa using h'
    · intro j hj
      rw [List.mem_range] at hj
      unfold Layout.indicators at hj
      have e : s + (j + 1) - 1 = s + j := by omega
      have hr := h (j + 1) (by omega) (by omega)
      rw [e] at hr
      simp [hr]
  unfold Layout.digit
  simp only [hbit]
  rw [sum_testBit, Nat.zero_mod]

/-- The digit decoded from a one-hot chunk of width `w` is below $2^w$. -/
theorem digit_lt (row : Fin Layout.width → Bool) (s w : ℕ) (hot : OneHot row s w) :
    Layout.digit row s w < 2 ^ w := by
  by_cases hset : ∃ v₀, 1 ≤ v₀ ∧ v₀ < 2 ^ w ∧ Layout.readColumn row (s + v₀ - 1) = true
  · obtain ⟨v₀, hv₀⟩ := hset
    rw [digit_eq_of_set row s w hot v₀ hv₀]
    exact hv₀.2.1
  · push Not at hset
    rw [digit_eq_of_unset row s w hset]
    exact Nat.two_pow_pos w
/-- Column `y` of an embedded Boolean table is the embedded bit that `Layout.readColumn` reads. -/
theorem column_ofBool (boolBits : Fin T → Fin 256 → Bool) (j : Fin T) (y : ℕ) :
    column (fun j y => (ofBool (boolBits j y) : R)) j y = ofBool (Layout.readColumn (boolBits j) y) := by
  unfold column Layout.readColumn Layout.width
  by_cases h : y < 256 <;> simp [h, ofBool]

/-- On a one-hot chunk, the restored entry at digit `v` is the indicator of `v` being the
decoded digit. -/
theorem restoredEntry_oneHot [CharP R 2] (bits : Fin T → Fin 256 → R) (j : Fin T)
    (row : Fin Layout.width → Bool) (hcol : ∀ y, column bits j y = ofBool (Layout.readColumn row y))
    (s w v : ℕ) (hot : OneHot row s w) (hv : v < 2 ^ w) :
    restoredEntry bits (fun v => s + v - 1) w v j =
      if v = Layout.digit row s w then 1 else 0 := by
  unfold restoredEntry
  simp only [hcol]
  by_cases hset : ∃ v₀, 1 ≤ v₀ ∧ v₀ < 2 ^ w ∧ Layout.readColumn row (s + v₀ - 1) = true
  · obtain ⟨v₀, hv₀⟩ := hset
    rw [digit_eq_of_set _ s w hot v₀ hv₀]
    have hsum : ∑ x ∈ Finset.Ico 1 (2 ^ w),
        (ofBool (Layout.readColumn row (s + x - 1)) : R) = 1 := by
      rw [Finset.sum_eq_single v₀]
      · simp [ofBool, hv₀.2.2]
      · intro x hx hne
        rw [Finset.mem_Ico] at hx
        cases hr : Layout.readColumn row (s + x - 1)
        · simp [ofBool]
        · exact absurd (hot x v₀ hx.1 hx.2 hv₀.1 hv₀.2.1 hr hv₀.2.2) hne
      · intro h
        exact absurd (Finset.mem_Ico.mpr ⟨hv₀.1, hv₀.2.1⟩) h
    by_cases hv0 : v = 0
    · have hne : v ≠ v₀ := by omega
      rw [ite_eq_left hv0, ite_eq_right hne, hsum, CharTwo.add_self_eq_zero]
    · rw [ite_eq_right hv0]
      by_cases hvv : v = v₀
      · subst hvv
        simp [ofBool, hv₀.2.2]
      · rw [ite_eq_right hvv]
        cases hr : Layout.readColumn row (s + v - 1)
        · simp [ofBool]
        · exact absurd (hot v v₀ (by omega) hv hv₀.1 hv₀.2.1 hr hv₀.2.2) hvv
  · push Not at hset
    rw [digit_eq_of_unset _ s w hset]
    have hsum : ∑ x ∈ Finset.Ico 1 (2 ^ w),
        (ofBool (Layout.readColumn row (s + x - 1)) : R) = 0 := by
      refine Finset.sum_eq_zero fun x hx => ?_
      rw [Finset.mem_Ico] at hx
      simp [ofBool, hset x hx.1 hx.2]
    by_cases hv0 : v = 0
    · rw [ite_eq_left hv0, ite_eq_left hv0, hsum, add_zero]
    · rw [ite_eq_right hv0, ite_eq_right hv0]
      simp [ofBool, hset v (by omega) hv]

/-- On one-hot chunks, `chunkProduct` is the indicator of the index that `Layout.indexOf`
decodes from the same chunks. -/
private theorem chunkProduct_oneHot [CharP R 2] (bits : Fin T → Fin 256 → R) (j : Fin T)
    (row : Fin Layout.width → Bool) (hcol : ∀ y, column bits j y = ofBool (Layout.readColumn row y)) :
    ∀ (cs : List (ℕ × ℕ)) (k : ℕ), (∀ c ∈ cs, OneHot row c.1 c.2) →
      k < 2 ^ (cs.map Prod.snd).sum →
      chunkProduct bits cs k j = if k = Layout.indexOf row cs then 1 else 0
  | [], k, _, hk => by
      simp only [List.map_nil, List.sum_nil, pow_zero, Nat.lt_one_iff] at hk
      subst hk
      simp [chunkProduct, Layout.indexOf]
  | (s, w) :: cs, k, hot, hk => by
      have hhot : OneHot row s w := hot (s, w) (by simp)
      have hrest : ∀ c ∈ cs, OneHot row c.1 c.2 := fun c hc => hot c (by simp [hc])
      simp only [List.map_cons, List.sum_cons] at hk
      have hdiv : k / 2 ^ w < 2 ^ (cs.map Prod.snd).sum := by
        rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos w), ← Nat.pow_add, Nat.add_comm]
        exact hk
      rw [chunkProduct, restoredEntry_oneHot bits j row hcol s w _ hhot (Nat.mod_lt _ (Nat.two_pow_pos w)),
        chunkProduct_oneHot bits j row hcol cs _ hrest hdiv]
      have hidx : Layout.indexOf row ((s, w) :: cs) =
          Layout.digit row s w + 2 ^ w * Layout.indexOf row cs := by
        simp only [Layout.indexOf]
      rw [hidx]
      have hd : Layout.digit row s w < 2 ^ w := digit_lt _ s w hhot
      have key : (k % 2 ^ w = Layout.digit row s w ∧
          k / 2 ^ w = Layout.indexOf row cs) ↔
          k = Layout.digit row s w + 2 ^ w * Layout.indexOf row cs := by
        constructor
        · rintro ⟨h1, h2⟩
          rw [← h1, ← h2, Nat.mod_add_div]
        · rintro rfl
          constructor
          · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hd]
          · rw [Nat.add_mul_div_left _ _ (Nat.two_pow_pos w), Nat.div_eq_of_lt hd, Nat.zero_add]
      by_cases hk' : k = Layout.digit row s w + 2 ^ w * Layout.indexOf row cs
      · obtain ⟨h1, h2⟩ := key.mpr hk'
        rw [ite_eq_left h1, ite_eq_left h2, ite_eq_left hk', one_mul]
      · rw [ite_eq_right hk']
        by_cases h1 : k % 2 ^ w = Layout.digit row s w
        · have h2 : ¬ k / 2 ^ w = Layout.indexOf row cs := fun h2 => hk' (key.mp ⟨h1, h2⟩)
          rw [ite_eq_right h2, mul_zero]
        · rw [ite_eq_right h1, zero_mul]

/-- The widths of the RAM chunks are `widths.ram`. -/
theorem map_snd_ramChunks (widths : ChunkWidths) :
    (Layout.ramChunks widths).map Prod.snd = widths.ram := by
  unfold Layout.ramChunks
  rw [List.map_map]
  exact List.map_getElem_finRange widths.ram

/-- Agreement with Rust's decoding for RAM: on a Boolean table whose RAM chunks are
one-hot at cycle `j`, $\mathrm{RamRa}[k,j]$ is the indicator of `k` being the RAM index that
Rust's decoder reads from the row (`Layout.ramIndex`, `Layout::ram_index`). -/
theorem ramRa_oneHot [CharP R 2] (widths : ChunkWidths) (boolBits : Fin T → Fin 256 → Bool)
    (j : Fin T)
    (hot : ∀ c ∈ Layout.ramChunks widths, OneHot (boolBits j) c.1 c.2) (k : Fin (2 ^ logKRam widths)) :
    ramRa widths (fun j y => (ofBool (boolBits j y) : R)) k j =
      if k.val = Layout.ramIndex widths (boolBits j) then 1 else 0 := by
  unfold ramRa Layout.ramIndex
  refine chunkProduct_oneHot _ j (boolBits j) (column_ofBool boolBits j) _ k hot ?_
  rw [map_snd_ramChunks]
  exact k.isLt

/-- Agreement with Rust's decoding for bytecode: on a Boolean table whose bytecode chunks
are one-hot at cycle `j`, $\mathrm{BcRa}[k,j]$ is the indicator of `k` being the bytecode index
read from the row (`Layout.bytecodeIndex`, Rust `Layout::bytecode_index`). -/
theorem bcRa_oneHot [CharP R 2] (widths : ChunkWidths) (boolBits : Fin T → Fin 256 → Bool)
    (j : Fin T)
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, OneHot (boolBits j) c.1 c.2)
    (k : Fin (2 ^ logKBytecode widths)) :
    bcRa widths (fun j y => (ofBool (boolBits j y) : R)) k j =
      if k.val = Layout.bytecodeIndex widths (boolBits j) then 1 else 0 := by
  unfold bcRa Layout.bytecodeIndex
  refine chunkProduct_oneHot _ j (boolBits j) (column_ofBool boolBits j) _ k hot ?_
  have h : (Layout.bytecodeChunks widths).map Prod.snd = widths.bytecode := by
    unfold Layout.bytecodeChunks
    rw [List.map_map]
    exact List.map_getElem_finRange widths.bytecode
  rw [h]
  exact k.isLt


/-- On a row whose chunks are one-hot, the index read from the chunks fits their total width:
$\mathrm{indexOf}<2^{\sum_c k_c}$, since every digit is below $2^{k_c}$. This gives the
index bounds in `RamWordSelected` and `BytecodeRowSelected`. -/
theorem indexOf_lt (row : Fin Layout.width → Bool) :
    ∀ cs : List (ℕ × ℕ), (∀ c ∈ cs, OneHot row c.1 c.2) →
      Layout.indexOf row cs < 2 ^ (cs.map Prod.snd).sum
  | [], _ => by simp [Layout.indexOf]
  | (s, w) :: cs, hot => by
      have hd : Layout.digit row s w < 2 ^ w := digit_lt row s w (hot (s, w) (by simp))
      have hr := indexOf_lt row cs fun c hc => hot c (by simp [hc])
      simp only [Layout.indexOf, List.map_cons, List.sum_cons, Nat.pow_add]
      calc Layout.digit row s w + 2 ^ w * Layout.indexOf row cs
          < 2 ^ w + 2 ^ w * Layout.indexOf row cs := by omega
        _ = 2 ^ w * (Layout.indexOf row cs + 1) := by ring
        _ ≤ 2 ^ w * 2 ^ (cs.map Prod.snd).sum := Nat.mul_le_mul_left _ hr

/-- The RAM index bound: on a row whose RAM chunks are one-hot, the decoded
RAM word index is below $K=2^a$ (`logKRam`). -/
theorem ramIndex_lt (widths : ChunkWidths) (row : Fin Layout.width → Bool)
    (hot : ∀ c ∈ Layout.ramChunks widths, OneHot row c.1 c.2) :
    Layout.ramIndex widths row < 2 ^ logKRam widths := by
  have h : (Layout.ramChunks widths).map Prod.snd = widths.ram := by
    unfold Layout.ramChunks
    rw [List.map_map]
    exact List.map_getElem_finRange widths.ram
  have := indexOf_lt row (Layout.ramChunks widths) hot
  rwa [h] at this

/-- The bytecode index bound: on a row whose bytecode chunks are one-hot, the
decoded bytecode index is below $2^b$ (`logKBytecode`). -/
theorem bytecodeIndex_lt (widths : ChunkWidths) (row : Fin Layout.width → Bool)
    (hot : ∀ c ∈ Layout.bytecodeChunks widths, OneHot row c.1 c.2) :
    Layout.bytecodeIndex widths row < 2 ^ logKBytecode widths := by
  have h : (Layout.bytecodeChunks widths).map Prod.snd = widths.bytecode := by
    unfold Layout.bytecodeChunks
    rw [List.map_map]
    exact List.map_getElem_finRange widths.bytecode
  have := indexOf_lt row (Layout.bytecodeChunks widths) hot
  rwa [h] at this

end BinaryJoltQed.Protocol.Tables
