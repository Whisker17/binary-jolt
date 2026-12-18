import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# Decoded indices of the lane witness

`laneParts` (`Protocol/Constraints.lean`) reads the position `pos` and the RAM word index
`ramIndex` of a cycle from the Boolean table with the parity decoder `Layout.indexOf`. Rust's
`Layout::pos` and `Layout::ram_index` (`crates/binary-jolt-arith/src/layout.rs::ram_index`,
`crates/binary-jolt-arith/src/layout.rs::pos`) call `Layout::index` (`layout.rs::index`), which
takes the same parity of the stored indicators as `Chunk::digit_bit` (`layout.rs::digit_bit`). The
Lean row is one sheet of 256 columns (`Layout.width`). Rust also admits layouts with a second sheet
(`MAX_LOG_SHEETS = 1`), which this model does not represent, and the correspondence below is for
single-sheet layouts.

The cycle theorems take these words as `parts` and require `Obligations.pos` and
`Obligations.ramIndex`. This file shows, for every layout `widths` and every Boolean table, that
the decoded words are the digits and the index that the polynomial tables select:

- `laneParts_pos_toNat`: the position is $d_0+8d_1$, where $d_0$ and $d_1$ (`posDigit`) are the
  parity digits of the position chunks. Each digit is below 8 on every row (`posDigit_lt`).
  Hence the position is below 64 (`laneParts_pos_lt`, which is `Obligations.pos`). On one-hot
  position chunks, $d_0$ and $d_1$ are the digits that the chunks select in `Tables.posTable`
  (`posTable_oneHot`), and `PositionSelected` holds with the decoded position
  (`positionSelected_laneParts`, `positionSelected_of_oneHot`).
- `laneParts_ramIndex_lt`: the RAM index word is below $2^a$ on every row, which is
  `Obligations.ramIndex` at $K=2^a$. On one-hot RAM chunks with $a\le64$, it is the index $k_j$
  that the RAM chunks select in `Tables.ramRa` (`laneParts_ramIndex_toNat`, `ramRa_laneParts`).
- `ramAddress_laneParts`: the `RamAddress` source of `Sources.fromParts` is the byte address
  $8k_j+d_0$ when $k_j<2^{61}$, because $k_j$ and $d_0$ occupy disjoint bits. Rust's RAM
  exponent is at most 32 (`ExponentRange.ram`), which gives this bound.
-/

namespace BinaryJoltQed.Protocol

open Layout (ChunkWidths)
open Tables (logKRam)
open BinaryJoltQed.Bytecode (Sources Source BytecodeRow BaseWords)

section Indices

variable {T : ℕ} (boolBits : Fin T → Fin 256 → Bool) (widths : ChunkWidths)

/-- A sum of distinct powers $\sum_{i<k,\,p(i)}2^i$ is below $2^k$. -/
theorem sum_pow_lt (p : ℕ → Bool) :
    ∀ k : ℕ, ((List.range k).map fun i => if p i then 2 ^ i else 0).sum < 2 ^ k
  | 0 => by simp
  | k + 1 => by
    have ih := sum_pow_lt p k
    have hk : (if p k then 2 ^ k else 0) ≤ 2 ^ k := by split <;> omega
    rw [List.range_succ, List.map_append, List.sum_append, pow_succ]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    omega

/-- Every parity digit of a `k`-bit chunk is below $2^k$, whatever indicators are stored. -/
theorem digit_lt_two_pow (row : Fin Layout.width → Bool) (s k : ℕ) :
    Layout.digit row s k < 2 ^ k :=
  sum_pow_lt _ k

/-- The index read from the chunks `cs` is below $2^{\sum_c k_c}$, whatever indicators are
stored. -/
private theorem indexOf_lt_pow (row : Fin Layout.width → Bool) :
    ∀ cs : List (ℕ × ℕ), Layout.indexOf row cs < 2 ^ (cs.map Prod.snd).sum
  | [] => by simp [Layout.indexOf]
  | (s, k) :: cs => by
    have hd := digit_lt_two_pow row s k
    have ih := indexOf_lt_pow row cs
    simp only [Layout.indexOf, List.map_cons, List.sum_cons, pow_add]
    have : 2 ^ k * Layout.indexOf row cs + 2 ^ k ≤ 2 ^ k * 2 ^ (cs.map Prod.snd).sum := by
      rw [← Nat.mul_succ]
      exact Nat.mul_le_mul_left _ ih
    omega

/-- The digit $d_d$ that position chunk `d` decodes at cycle `j` with Rust's parity decoder
(`Layout.digit` on the chunk at `Layout.posChunkStart d` with 3 index bits). Rust `Layout::pos`
(`crates/binary-jolt-arith/src/layout.rs::pos`) reads it with the same parity calculation as
`Chunk::digit_bit`. -/
def posDigit (j : Fin T) (d : Fin 2) : ℕ :=
  Layout.digit (boolBits j) (Layout.posChunkStart d) 3

/-- The decoded position digit is below 8, whatever indicators the chunk stores. -/
theorem posDigit_lt (j : Fin T) (d : Fin 2) : posDigit boolBits j d < 8 :=
  digit_lt_two_pow (boolBits j) _ 3

/-- On a Boolean table whose position chunk `d` is one-hot at cycle `j`, the position table
$\mathrm{Pos}_d[w,j]$ (`Tables.posTable`) is the indicator of the decoded digit
$d_d$ (`posDigit`). -/
theorem posTable_oneHot {R : Type*} [CommRing R] [CharP R 2] (j : Fin T) (d : Fin 2)
    (hot : Tables.OneHot (boolBits j) (Layout.posChunkStart d) 3) (w : Fin (2 ^ 3)) :
    Tables.posTable (fun j y => (Tables.ofBool (boolBits j y) : R)) d w j =
      if w.val = posDigit boolBits j d then 1 else 0 :=
  Tables.restoredEntry_oneHot _ j (boolBits j) (Tables.column_ofBool boolBits j) _ 3 w hot w.isLt

/-- At every cycle `j`, the position word of `laneParts` is $d_0+8d_1$, the two decoded digits
(`posDigit`). -/
theorem laneParts_pos_toNat (j : Fin T) :
    (laneParts boolBits widths j).pos.toNat = posDigit boolBits j 0 + 8 * posDigit boolBits j 1 := by
  have h₀ := posDigit_lt boolBits j 0
  have h₁ := posDigit_lt boolBits j 1
  unfold posDigit at h₀ h₁ ⊢
  simp only [laneParts, BitVec.toNat_ofNat, Layout.indexOf]
  rw [Nat.mod_eq_of_lt (by omega)]
  omega

/-- At every cycle `j`, the position word of `laneParts` is below 64. This is
`Obligations.pos`. -/
theorem laneParts_pos_lt (j : Fin T) : (laneParts boolBits widths j).pos.toNat < 64 := by
  have h₀ := posDigit_lt boolBits j 0
  have h₁ := posDigit_lt boolBits j 1
  rw [laneParts_pos_toNat boolBits widths j]
  omega

/-- On a Boolean table whose two position chunks are one-hot at cycle `j`, the position tables
select the low and high three bits of the position word of `laneParts`:
$\mathrm{Pos}_0[w,j]=[w=p_{0:3}]$ and $\mathrm{Pos}_1[w,j]=[w=p_{3:6}]$ for
$p=$ `(laneParts boolBits widths j).pos.toNat`. This is the condition of `PositionSelected` at
`j`, with the decoded position as its witness. -/
theorem positionSelected_laneParts {R : Type*} [CommRing R] [CharP R 2] (j : Fin T)
    (hot₀ : Tables.OneHot (boolBits j) (Layout.posChunkStart 0) 3)
    (hot₁ : Tables.OneHot (boolBits j) (Layout.posChunkStart 1) 3) (w : Fin (2 ^ 3)) :
    Tables.posTable (fun j y => (Tables.ofBool (boolBits j y) : R)) 0 w j =
        (if w = Tables.slice (laneParts boolBits widths j).pos.toNat 0 3 then 1 else 0) ∧
      Tables.posTable (fun j y => (Tables.ofBool (boolBits j y) : R)) 1 w j =
        (if w = Tables.slice (laneParts boolBits widths j).pos.toNat 3 3 then 1 else 0) := by
  have h₀ := posDigit_lt boolBits j 0
  have h₁ := posDigit_lt boolBits j 1
  rw [posTable_oneHot boolBits j 0 hot₀, posTable_oneHot boolBits j 1 hot₁,
    laneParts_pos_toNat boolBits widths j]
  simp only [Tables.slice, Fin.ext_iff]
  constructor
  · congr 1
    apply propext
    omega
  · congr 1
    apply propext
    omega

/-- If the two position chunks of a Boolean table are one-hot at every cycle, `PositionSelected`
holds for its embedding, with the position that `laneParts` decodes at each cycle as the
witness. The position does not depend on the layout, and the proof passes the empty layout
`⟨[], []⟩` to `laneParts` only to name it. -/
theorem positionSelected_of_oneHot {R : Type*} [CommRing R] [CharP R 2]
    (hot : ∀ j : Fin T, ∀ d : Fin 2, Tables.OneHot (boolBits j) (Layout.posChunkStart d) 3) :
    PositionSelected (fun j y => (Tables.ofBool (boolBits j y) : R)) := fun j =>
  ⟨⟨_, by simpa using laneParts_pos_lt boolBits ⟨[], []⟩ j⟩,
    positionSelected_laneParts boolBits ⟨[], []⟩ j (hot j 0) (hot j 1)⟩

/-- On a Boolean table whose RAM chunks are one-hot at cycle `j`, the RAM index word of
`laneParts` is the index $k_j$ that Rust's parity decoder reads (`Layout.ramIndex`, Rust
`Layout::ram_index`, `crates/binary-jolt-arith/src/layout.rs::ram_index`), when the RAM exponent $a$
is at most 64. -/
theorem laneParts_ramIndex_toNat (j : Fin T)
    (hot : ∀ c ∈ Layout.ramChunks widths, Tables.OneHot (boolBits j) c.1 c.2)
    (ha : logKRam widths ≤ 64) :
    (laneParts boolBits widths j).ramIndex.toNat = Layout.ramIndex widths (boolBits j) := by
  have h := Tables.ramIndex_lt widths (boolBits j) hot
  have h' : 2 ^ logKRam widths ≤ 2 ^ 64 := Nat.pow_le_pow_right (by norm_num) ha
  simp only [laneParts, BitVec.toNat_ofNat]
  exact Nat.mod_eq_of_lt (by omega)

/-- At every cycle `j`, the RAM index word of `laneParts` is below $K=2^a$ (`logKRam`). This is
`Obligations.ramIndex` at $K=2^a$. The decoded index is below $2^a$ whatever indicators are
stored, and the conversion to a 64-bit word takes a remainder, which cannot increase it. -/
theorem laneParts_ramIndex_lt (j : Fin T) :
    (laneParts boolBits widths j).ramIndex.toNat < 2 ^ logKRam widths := by
  have h : (Layout.ramChunks widths).map Prod.snd = widths.ram := by
    unfold Layout.ramChunks
    rw [List.map_map]
    exact List.map_getElem_finRange widths.ram
  have hk := indexOf_lt_pow (boolBits j) (Layout.ramChunks widths)
  rw [h] at hk
  simp only [laneParts, BitVec.toNat_ofNat]
  exact lt_of_le_of_lt (Nat.mod_le _ _) hk

/-- On a Boolean table whose RAM chunks are one-hot at cycle `j`, the RAM address product is
the indicator of the RAM index word of `laneParts`:
$\mathrm{RamRa}[k,j]=[k=k_j]$ with $k_j$ = `(laneParts boolBits widths j).ramIndex.toNat`, when
$a\le64$. This is the condition of `RamWordSelected` at `j`, with the decoded index as its
witness. -/
theorem ramRa_laneParts {R : Type*} [CommRing R] [CharP R 2] (j : Fin T)
    (hot : ∀ c ∈ Layout.ramChunks widths, Tables.OneHot (boolBits j) c.1 c.2)
    (ha : logKRam widths ≤ 64) (k : Fin (2 ^ logKRam widths)) :
    Tables.ramRa widths (fun j y => (Tables.ofBool (boolBits j y) : R)) k j =
      if k.val = (laneParts boolBits widths j).ramIndex.toNat then 1 else 0 := by
  rw [Tables.ramRa_oneHot widths boolBits j hot, laneParts_ramIndex_toNat boolBits widths j hot ha]

/-- The byte address that `Sources.fromParts` forms from a RAM word index `k` and a position
`p` below 64, $(k\ll3)\oplus(p\mathbin{\&}7)$ with the position zero-extended to 64 bits, is
$8k+(p\bmod8)$ when $k<2^{61}$: the shifted index and the low position bits occupy disjoint
bits, and the shift does not wrap. -/
theorem ramAddress_toNat (k p : ℕ) (hk : k < 2 ^ 61) (hp : p < 64) :
    ((BitVec.ofNat 64 k <<< 3) ^^^ ((BitVec.ofNat 8 p).zeroExtend 64 &&& 7#64)).toNat =
      8 * k + p % 8 := by
  have hk' : k * 2 ^ 3 < 2 ^ 64 := by omega
  have ha : (BitVec.ofNat 64 k <<< 3).toNat = 8 * k := by
    rw [BitVec.toNat_shiftLeft, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : k < 2 ^ 64),
      Nat.shiftLeft_eq, Nat.mod_eq_of_lt hk']
    omega
  have hb : ((BitVec.ofNat 8 p).zeroExtend 64 &&& 7#64).toNat = p % 8 := by
    rw [BitVec.toNat_and, BitVec.zeroExtend_eq_setWidth, BitVec.toNat_setWidth, BitVec.toNat_ofNat,
      BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : p < 2 ^ 8),
      Nat.mod_eq_of_lt (by omega : p < 2 ^ 64), Nat.mod_eq_of_lt (by norm_num : 7 < 2 ^ 64),
      show (7 : ℕ) = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
  rw [BitVec.toNat_xor, ha, hb]
  set n := 8 * k ^^^ p % 8 with hn
  have hmod : n % 2 ^ 3 = p % 8 := by
    rw [hn, Nat.xor_mod_two_pow]
    simp only [show (2 : ℕ) ^ 3 = 8 from rfl, Nat.mul_mod_right, Nat.mod_mod, Nat.zero_xor]
  have hdiv : n / 2 ^ 3 = k := by
    rw [hn, Nat.xor_div_two_pow]
    simp only [show (2 : ℕ) ^ 3 = 8 from rfl, Nat.mul_div_cancel_left k (by norm_num : 0 < 8),
      Nat.div_eq_of_lt (Nat.mod_lt p (by norm_num : 0 < 8)), Nat.xor_zero]
  have := Nat.div_add_mod n (2 ^ 3)
  rw [hmod, hdiv] at this
  omega

/-- At every cycle `j` whose decoded RAM index $k_j$ (`Layout.ramIndex`) is below $2^{61}$, the
`RamAddress` source of `Sources.fromParts` on `laneParts` (Rust `ram_address(ram_index, pos)` in
`Sources::from_parts`, `crates/binary-jolt-arith/src/decode.rs::from_parts`) is the byte address
$8k_j+d_0$, where $d_0$ is the decoded low position digit (`posDigit`). The bound gives
$8k_j<2^{64}$. Rust's RAM exponent is at most 32 (`ExponentRange.ram`), which gives it. The
address masks off the high position digit. -/
theorem ramAddress_laneParts (row : BytecodeRow) (base : BaseWords) (lowestAddress : BitVec 64)
    (j : Fin T) (hk : Layout.ramIndex widths (boolBits j) < 2 ^ 61) :
    (Sources.fromParts row base (laneParts boolBits widths j) lowestAddress .RamAddress).toNat =
      8 * Layout.ramIndex widths (boolBits j) + posDigit boolBits j 0 := by
  have hp := laneParts_pos_lt boolBits widths j
  have hpos := laneParts_pos_toNat boolBits widths j
  have h₀ := posDigit_lt boolBits j 0
  have hpos' : (laneParts boolBits widths j).pos =
      BitVec.ofNat 8 (posDigit boolBits j 0 + 8 * posDigit boolBits j 1) := by
    rw [← hpos, BitVec.ofNat_toNat, BitVec.setWidth_eq]
  simp only [Sources.fromParts]
  rw [hpos']
  simp only [laneParts]
  rw [ramAddress_toNat _ _ hk (by omega)]
  omega

end Indices

end BinaryJoltQed.Protocol
