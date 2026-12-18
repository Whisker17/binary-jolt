import BinaryJoltQed.Protocol.Bytecode

/-!
# Reading the bytecode fields from the packed sheet

This file defines readers of the bytecode fields from one packed sheet row (`SheetReading`), over a
ring of characteristic two, and proves that on the packed row of `packedSheet cfg lowestAddress pub`
they return the bytecode fields of `pub` at every row index `k`, valid or not, under
`Configured.RowsEncoded cfg` (`sheetReading_valid` to `sheetReading_pcImm`). Each reader is the
field formula, at one row, of Rust's fold computation from the column evaluations
(`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::from_columns`).
The readers are linear in the columns. `foldsFromColumns_spec`
(`Verifier/Stages/Memory/Bytecode/Folds.lean`) uses the RV64I readers to equate, for
`Configuration.rv64i` only, the folds computed from the column evaluations with those of the rows.
The readers are:

- `SheetReading.valid`, the sum of the variant lanes, and `SheetReading.variant`, the variant lane
  of a selector position;
- `SheetReading.flag` and `SheetReading.kind`, the sum of the variant lanes whose variant has a
  property or a kind digit;
- `SheetReading.register`, the lane of a nonzero name, and for register 0 `valid` plus the other
  lanes;
- `SheetReading.imm`, the low immediate word from its lanes and the high word
  `sign_nonmem + U·access + (U ⊕ (U+1))·mem_upper_wrap`, with $U$ = `upperWord lowestAddress`;
- `SheetReading.pcImm`, the low `PCImm` word from its lanes and the high word
  $W_0\cdot\mathrm{valid}+\sum_{d=1}^3(W_0\oplus W_d)\,\mathrm{flag}_d$, with
  $W_d$ = `pcWindow pcBase d`.

The readers are defined in `SheetReading.Configured` and the theorems in `Protocol.Configured`; the
RV64I readers and theorems are these at `Configuration.rv64i`. The theorems hold for every `cfg`.
The sheet they read corresponds to Rust's for the rows that `Configured.packedSheet` describes:
normalized rows that the codec accepts with `exit` false.

The geometric PC and FT are not sheet fields. `Exec.pcLift_eq` relates their carry-recurrence lift
to `PublicRows.pc` and `PublicRows.ft`.
-/

open scoped BigOperators

namespace BinaryJoltQed.Protocol

open Tables (PublicRows ofBool)
open BinaryJoltQed.Bytecode (Configuration Variant)
open Configured (variantCount variantCount_le)

namespace SheetReading

variable {R : Type*} [CommRing R]

/-- The evaluation of sheet column `y`, zero past the 256 columns. Every index that the theorems
below read is below 256. -/
def lane (columns : Fin 256 → R) (y : ℕ) : R := if h : y < 256 then columns ⟨y, h⟩ else 0

namespace Configured

/-- The sum of the variant lanes of `cfg`. Cost: one `variantCount` and at most 46 lane reads and
additions. -/
def valid (cfg : Configuration) (columns : Fin 256 → R) : R :=
  ∑ q : Fin (variantCount cfg), lane columns q.val

/-- The `Variant` indicator at selector position `q`: the variant lane for the dense variants,
zero beyond them. Cost: one `variantCount` and at most one lane read. -/
def variant (cfg : Configuration) (columns : Fin 256 → R) (q : Fin (2 ^ 6)) : R :=
  if q.val < variantCount cfg then lane columns q.val else 0

/-- The sum of the variant lanes whose variant has property `p`. Cost: one `variantCount` for the
range, then at most 46 positions, each one `variantAt`, one `p` and one lane read. `variantAt` walks
`cfg.variants` from the front, so the sum visits up to $46\cdot 47/2$ list cells, quadratic in the
catalogue size; the catalogue has at most 46 variants (`variantCount_le`). -/
def flag (cfg : Configuration) (p : Variant → Bool) (columns : Fin 256 → R) : R :=
  ∑ q : Fin (variantCount cfg),
    if (Protocol.Configured.variantAt cfg q.val).any p then lane columns q.val else 0

/-- The sum of the variant lanes whose variant has kind digit `s` under `digit`: the per-variant
kind weights for `shiftDigit`, `accessDigit` and `keyDigit`. Cost: as `flag` (one `variantCount`,
then the positions), with one `digit` in place of `p`: quadratic in the catalogue size, which is at
most 46. -/
def kind (cfg : Configuration) (digit : Variant → Option ℕ) (columns : Fin 256 → R) (s : ℕ) : R :=
  ∑ q : Fin (variantCount cfg),
    if (Protocol.Configured.variantAt cfg q.val).bind digit = some s then lane columns q.val else 0

/-- The register reading on the lanes of names 1 to 31 from lane `start`: the lane of a nonzero
name, and for register 0 `valid` plus the 31 lanes, which is `valid` minus them in characteristic
two. Cost: one lane read, or for register 0 one `valid` and 31 lane reads. -/
def register (cfg : Configuration) (start : ℕ) (columns : Fin 256 → R) (u : Fin (2 ^ 5)) : R :=
  if u.val = 0 then valid cfg columns + ∑ n : Fin 31, lane columns (start + n.val)
  else lane columns (start + u.val - 1)

/-- Bit `b` of the immediate: the 32 low immediate lanes for the low word, and
`sign_nonmem + U_b·access + (U ⊕ (U+1))_b·mem_upper_wrap` for the high word, with
$U$ = `upperWord lowestAddress`. The lanes are written as `variantCount cfg` plus constants, the `immLow`, `signNonmem` and
`memUpperWrap` fields of `laneLayout cfg` by its definition. Cost: one `variantCount` and one lane
read for a low bit; for a high bit two `variantCount`s, two lane reads, one `flag` and a constant
number of word operations. -/
def imm (cfg : Configuration) (lowestAddress : BitVec 64) (columns : Fin 256 → R) (b : Fin 64) :
    R :=
  if b.val < 32 then lane columns (variantCount cfg + 93 + b.val)
  else
    lane columns (variantCount cfg + 125) +
      ofBool ((upperWord lowestAddress).getLsbD (b.val - 32)) *
        flag cfg (Protocol.Configured.hasAccess cfg) columns +
      ofBool ((upperWord lowestAddress ^^^ (upperWord lowestAddress + 1#32)).getLsbD (b.val - 32)) *
        lane columns (variantCount cfg + 126)

/-- Bit `b` of `PCImm`: the 32 low `PCImm` lanes for the low word, and
$W_0\cdot\mathrm{valid}+\sum_{d=1}^3(W_0\oplus W_d)\,\mathrm{flag}_d$ for the high word, with the
three window flags and $W_d$ = `pcWindow pcBase d`. The lanes are written as `variantCount cfg` plus
constants, the `pcImmLow` and `pcImmHigh` fields of `laneLayout cfg` by its definition. Cost: one
`variantCount` and one lane read for a low bit; for a high bit one `valid`, three `variantCount`s,
three lane reads and a constant number of word operations. -/
def pcImm (cfg : Configuration) (pcBase : BitVec 64) (columns : Fin 256 → R) (b : Fin 64) : R :=
  if b.val < 32 then lane columns (variantCount cfg + 127 + b.val)
  else
    ofBool ((pcWindow pcBase 0).getLsbD (b.val - 32)) * valid cfg columns +
      ∑ d : Fin 3, ofBool ((pcWindow pcBase 0 ^^^ pcWindow pcBase (d.val + 1)).getLsbD (b.val - 32)) *
        lane columns (variantCount cfg + 159 + d.val)

end Configured

/-- The sum of the 45 `rv64i` variant lanes. Cost: one `variantCount` (one mask lookup) and 45 lane
reads and additions. -/
def valid (columns : Fin 256 → R) : R := Configured.valid .rv64i columns

/-- The `rv64i` `Variant` indicator at selector position `q`. Cost: one `variantCount` and at most
one lane read. -/
def variant (columns : Fin 256 → R) (q : Fin (2 ^ 6)) : R := Configured.variant .rv64i columns q

/-- The `rv64i` sum of the variant lanes whose variant has property `p`. Cost: one `variantCount`,
then 45 positions, each one `variantAt`, at most one `p` and at most one lane read; the `variantAt`
walks visit up to $45\cdot 46/2$ list cells. -/
def flag (p : Variant → Bool) (columns : Fin 256 → R) : R := Configured.flag .rv64i p columns

/-- The `rv64i` sum of the variant lanes whose variant has kind digit `s` under `digit`. Cost: as
`flag`, with one `digit` in place of `p`. -/
def kind (digit : Variant → Option ℕ) (columns : Fin 256 → R) (s : ℕ) : R :=
  Configured.kind .rv64i digit columns s

/-- The register reading for `rv64i`. Cost: one lane read, or for register 0 one `valid` (45
lane reads) and 31 lane reads. -/
def register (start : ℕ) (columns : Fin 256 → R) (u : Fin (2 ^ 5)) : R :=
  Configured.register .rv64i start columns u

/-- Bit `b` of the `rv64i` immediate: lanes 138 to 169 for the low word, lanes 170 and 171 for
the high word. Cost: as `Configured.imm`; a high bit reads one `flag` over 45 positions. -/
def imm (lowestAddress : BitVec 64) (columns : Fin 256 → R) (b : Fin 64) : R :=
  Configured.imm .rv64i lowestAddress columns b

/-- Bit `b` of the `rv64i` `PCImm`: lanes 172 to 203 for the low word, and the window flags at
lanes 204 to 206. Cost: as `Configured.pcImm`; a high bit reads one `valid` of 45 lanes. -/
def pcImm (pcBase : BitVec 64) (columns : Fin 256 → R) (b : Fin 64) : R :=
  Configured.pcImm .rv64i pcBase columns b

end SheetReading

section Identities

variable {R : Type*} [CommRing R] {a b : ℕ} (cfg : Configuration) (lowestAddress : BitVec 64)
  (pub : PublicRows a b)

/-- In characteristic two, $x+(x\oplus y)=y$ for bits. -/
theorem ofBool_add_xor [CharP R 2] (x y : Bool) : (ofBool x : R) + ofBool (x ^^ y) = ofBool y := by
  cases x <;> cases y <;> simp [ofBool, CharTwo.add_self_eq_zero]

/-- Bit `i < 32` of `highWord w` is bit $32+i$ of `w`. -/
theorem highWord_getLsbD (w : BitVec 64) (i : ℕ) (hi : i < 32) :
    (highWord w).getLsbD i = w.getLsbD (32 + i) := by
  simp [highWord, BitVec.getLsbD_ushiftRight, hi]

/-- The four `PCImm` high words $W_0,\dots,W_3$ are distinct. -/
theorem pcWindow_inj (p : BitVec 64) {i j : ℕ} (hi : i < 4) (hj : j < 4)
    (h : pcWindow p i = pcWindow p j) : i = j := by
  have h' : BitVec.ofNat 32 i = BitVec.ofNat 32 j := by
    simpa [pcWindow] using h
  have := congrArg BitVec.toNat h'
  simp only [BitVec.toNat_ofNat] at this
  omega

/-- The four `PCImm` high words $W_i$, $W_j$ with $i,j<4$ are equal exactly when $i=j$. -/
private theorem pcWindow_eq_iff (p : BitVec 64) {i j : ℕ} (hi : i < 4) (hj : j < 4) :
    pcWindow p i = pcWindow p j ↔ i = j :=
  ⟨pcWindow_inj p hi hj, fun e => e ▸ rfl⟩

namespace Configured

/-- The evaluations of the packed sheet columns at row `k`: the packed row of
`packedSheet cfg lowestAddress pub` embedded in `R`. Cost: one `packedSheet` per column read. -/
abbrev sheetRow (k : Fin (2 ^ b)) : Fin 256 → R :=
  fun y => ofBool (packedSheet cfg lowestAddress pub k y)

/-- A dense variant position is below the variant count. -/
theorem variantAt_lt {q : ℕ} {v : Variant} (h : variantAt cfg q = some v) :
    q < variantCount cfg := by
  unfold variantAt at h
  rw [List.getElem?_eq_some_iff] at h
  obtain ⟨hq, -⟩ := h
  rw [variantCount_eq]
  exact hq

theorem variantCount_pos : 0 < variantCount cfg := by
  unfold variantCount
  omega

/-- On an invalid row the packed row is zero. -/
theorem sheetRow_invalid (k : Fin (2 ^ b)) (hk : pub.valid k = false) (y : ℕ) :
    SheetReading.lane (sheetRow (R := R) cfg lowestAddress pub k) y = 0 := by
  unfold SheetReading.lane
  split_ifs <;> simp [packedSheet, hk, ofBool]

/-- Lane `y < 256` of the packed row of `k` is the embedded sheet bit. -/
theorem sheetRow_lane (k : Fin (2 ^ b)) (y : ℕ) (hy : y < 256) :
    SheetReading.lane (sheetRow (R := R) cfg lowestAddress pub k) y =
      ofBool (packedSheet cfg lowestAddress pub k ⟨y, hy⟩) := by
  simp [SheetReading.lane, hy]

/-- The decoded variant facts of a valid row under `RowsEncoded`: every variant lane at a
dense position `q'` is $[q'=q]$. -/
private theorem variant_lanes (k : Fin (2 ^ b))
    (hk : pub.valid k = true) {q : Fin (2 ^ 6)}
    (hq : ∀ q', pub.variant k q' = decide (q' = q)) (q' : Fin (variantCount cfg)) :
    SheetReading.lane (sheetRow (R := R) cfg lowestAddress pub k) q'.val =
      if q'.val = q.val then 1 else 0 := by
  have hle := variantCount_le cfg
  rw [sheetRow_lane cfg lowestAddress pub k q'.val (by omega)]
  have hlt : q'.val < variantCount cfg := q'.isLt
  simp [packedSheet, hk, hlt, hq, ofBool, Fin.ext_iff]

/-- A sum over the dense variant positions whose terms vanish off `q₀` is its `q₀` term. -/
private theorem sum_single {n : ℕ} (f : Fin n → R) (q₀ : Fin n) (hf : ∀ q, q ≠ q₀ → f q = 0) :
    ∑ q, f q = f q₀ :=
  Finset.sum_eq_single q₀ (fun q _ hq => hf q hq) (by simp)

/-- `rowAccess` of a valid row is `hasAccess` of its variant. -/
private theorem rowAccess_of_variant (k : Fin (2 ^ b)) {q : Fin (2 ^ 6)} {v : Variant}
    (hv : variantAt cfg q.val = some v) (hq : ∀ q', pub.variant k q' = decide (q' = q)) :
    rowAccess cfg pub k = hasAccess cfg v := by
  apply Bool.eq_iff_iff.mpr
  simp [rowAccess, hq, hv]

/-- **Validity.** `valid` on the packed row of `k` is $\mathrm{Valid}[k]$. -/
theorem sheetReading_valid (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b)) :
    SheetReading.Configured.valid cfg (sheetRow (R := R) cfg lowestAddress pub k) =
      ofBool (pub.valid k) := by
  cases hk : pub.valid k
  · simp [SheetReading.Configured.valid, sheetRow_invalid cfg lowestAddress pub k hk, ofBool]
  · obtain ⟨q, v, hv, hq, -⟩ := h.kinds k hk
    have hqn := variantAt_lt cfg hv
    unfold SheetReading.Configured.valid
    rw [sum_single _ ⟨q.val, hqn⟩ (fun q' hq' => by
      rw [variant_lanes cfg lowestAddress pub k hk hq q']
      exact ite_eq_right (fun e => hq' (Fin.ext e))),
      variant_lanes cfg lowestAddress pub k hk hq]
    simp [ofBool]

/-- **Variant.** The variant lane of position `q` on the packed row of `k` is
$\mathrm{Variant}[k,q]$, also for the positions beyond the dense variants. -/
theorem sheetReading_variant (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (q' : Fin (2 ^ 6)) :
    SheetReading.Configured.variant cfg (sheetRow (R := R) cfg lowestAddress pub k) q' =
      ofBool (pub.variant k q') := by
  cases hk : pub.valid k
  · obtain ⟨hvar, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.variant, sheetRow_invalid cfg lowestAddress pub k hk, hvar, ofBool]
  · obtain ⟨q, v, hv, hq, -⟩ := h.kinds k hk
    have hqn := variantAt_lt cfg hv
    unfold SheetReading.Configured.variant
    split_ifs with hlt
    · rw [variant_lanes cfg lowestAddress pub k hk hq ⟨q'.val, hlt⟩, hq]
      simp [ofBool, Fin.ext_iff]
    · rw [hq]
      have : q' ≠ q := fun e => hlt (e ▸ hqn)
      simp [this, ofBool]

/-- The flag sum of property `p` on a valid row is `p` of its variant. -/
private theorem flag_valid (k : Fin (2 ^ b))
    (hk : pub.valid k = true) {q : Fin (2 ^ 6)} {v : Variant} (hv : variantAt cfg q.val = some v)
    (hq : ∀ q', pub.variant k q' = decide (q' = q)) (p : Variant → Bool) :
    SheetReading.Configured.flag cfg p (sheetRow (R := R) cfg lowestAddress pub k) =
      ofBool (p v) := by
  have hqn := variantAt_lt cfg hv
  unfold SheetReading.Configured.flag
  rw [sum_single _ ⟨q.val, hqn⟩ (fun q' hq' => by
    rw [variant_lanes cfg lowestAddress pub k hk hq q', ite_eq_right (fun e => hq' (Fin.ext e))]
    simp)]
  rw [variant_lanes cfg lowestAddress pub k hk hq]
  simp [hv, ofBool]

/-- The kind sum of `digit` at `s` on a valid row is $[\mathrm{digit}(v)=s]$ of its variant. -/
private theorem kind_valid (k : Fin (2 ^ b))
    (hk : pub.valid k = true) {q : Fin (2 ^ 6)} {v : Variant} (hv : variantAt cfg q.val = some v)
    (hq : ∀ q', pub.variant k q' = decide (q' = q)) (digit : Variant → Option ℕ) (s : ℕ) :
    SheetReading.Configured.kind cfg digit (sheetRow (R := R) cfg lowestAddress pub k) s =
      ofBool (decide (digit v = some s)) := by
  have hqn := variantAt_lt cfg hv
  unfold SheetReading.Configured.kind
  rw [sum_single _ ⟨q.val, hqn⟩ (fun q' hq' => by
    rw [variant_lanes cfg lowestAddress pub k hk hq q', ite_eq_right (fun e => hq' (Fin.ext e))]
    simp)]
  rw [variant_lanes cfg lowestAddress pub k hk hq]
  by_cases hd : digit v = some s <;> simp [hv, hd, ofBool]

/-- The flag and kind sums vanish on an invalid row. -/
private theorem flag_invalid (k : Fin (2 ^ b)) (hk : pub.valid k = false) (p : Variant → Bool) :
    SheetReading.Configured.flag cfg p (sheetRow (R := R) cfg lowestAddress pub k) = 0 := by
  simp [SheetReading.Configured.flag, sheetRow_invalid cfg lowestAddress pub k hk]

/-- **Shift kind.** The shift kind weight of digit `s` on the packed row of `k` is
$\mathrm{ShiftKind}[k,s]$. -/
theorem sheetReading_shiftKind (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (s : Fin (2 ^ 3)) :
    SheetReading.Configured.kind cfg (shiftDigit cfg) (sheetRow (R := R) cfg lowestAddress pub k)
      s.val = ofBool (pub.shiftKind k s) := by
  cases hk : pub.valid k
  · obtain ⟨-, hs, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.kind, sheetRow_invalid cfg lowestAddress pub k hk, hs, ofBool]
  · obtain ⟨q, v, hv, hq, hs, -⟩ := h.kinds k hk
    rw [kind_valid cfg lowestAddress pub k hk hv hq, hs]

/-- **Access kind.** The access kind weight of digit `s` on the packed row of `k` is
$\mathrm{AccessKind}[k,s]$. -/
theorem sheetReading_accessKind (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (s : Fin (2 ^ 4)) :
    SheetReading.Configured.kind cfg (accessDigit cfg) (sheetRow (R := R) cfg lowestAddress pub k)
      s.val = ofBool (pub.accessKind k s) := by
  cases hk : pub.valid k
  · obtain ⟨-, -, hs, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.kind, sheetRow_invalid cfg lowestAddress pub k hk, hs, ofBool]
  · obtain ⟨q, v, hv, hq, -, hs, -⟩ := h.kinds k hk
    rw [kind_valid cfg lowestAddress pub k hk hv hq, hs]

/-- **Key kind.** The key kind weight of digit `s` on the packed row of `k` is
$\mathrm{KeyKind}[k,s]$. -/
theorem sheetReading_keyKind (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (s : Fin (2 ^ 3)) :
    SheetReading.Configured.kind cfg (keyDigit cfg) (sheetRow (R := R) cfg lowestAddress pub k)
      s.val = ofBool (pub.keyKind k s) := by
  cases hk : pub.valid k
  · obtain ⟨-, -, -, hs, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.kind, sheetRow_invalid cfg lowestAddress pub k hk, hs, ofBool]
  · obtain ⟨q, v, hv, hq, -, -, hs, -⟩ := h.kinds k hk
    rw [kind_valid cfg lowestAddress pub k hk hv hq, hs]

/-- **Branch.** The branch weight on the packed row of `k` is $\mathrm{Branch}[k]$. -/
theorem sheetReading_branch (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b)) :
    SheetReading.Configured.flag cfg (isBranch cfg) (sheetRow (R := R) cfg lowestAddress pub k) =
      ofBool (pub.branch k) := by
  cases hk : pub.valid k
  · obtain ⟨-, -, -, -, hb, -⟩ := h.invalid k hk
    rw [flag_invalid cfg lowestAddress pub k hk, hb]; rfl
  · obtain ⟨q, v, hv, hq, -, -, -, hb, -⟩ := h.kinds k hk
    rw [flag_valid cfg lowestAddress pub k hk hv hq, hb]

/-- **Store.** The store weight on the packed row of `k` is $\mathrm{Store}[k]$. -/
theorem sheetReading_store (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b)) :
    SheetReading.Configured.flag cfg (isStore cfg) (sheetRow (R := R) cfg lowestAddress pub k) =
      ofBool (pub.store k) := by
  cases hk : pub.valid k
  · obtain ⟨-, -, -, -, -, hs, -⟩ := h.invalid k hk
    rw [flag_invalid cfg lowestAddress pub k hk, hs]; rfl
  · obtain ⟨q, v, hv, hq, -, -, -, -, hs, -⟩ := h.kinds k hk
    rw [flag_valid cfg lowestAddress pub k hk hv hq, hs]

/-- `register` returns the indicator of the stored name `r` when the lanes of names 1 to 31 hold its
indicator and `valid` is one. -/
private theorem register_eq [CharP R 2] (columns : Fin 256 → R) (start : ℕ) (r : Fin (2 ^ 5))
    (hvalid : SheetReading.Configured.valid cfg columns = 1)
    (hlane : ∀ n : ℕ, n < 31 → SheetReading.lane columns (start + n) =
      if n + 1 = r.val then 1 else 0) (u : Fin (2 ^ 5)) :
    SheetReading.Configured.register cfg start columns u = ofBool (decide (u = r)) := by
  unfold SheetReading.Configured.register
  split_ifs with hu
  · rw [hvalid]
    simp only [fun n : Fin 31 => hlane n.val n.isLt]
    by_cases hr : r.val = 0
    · have hur : u = r := Fin.ext (by omega)
      have : ∀ n : Fin 31, ¬ (n.val + 1 = r.val) := fun n => by omega
      simp only [this, ↓reduceIte, Finset.sum_const_zero, add_zero, hur, decide_true]
      simp [ofBool]
    · have hur : u ≠ r := fun e => hr (by rw [← e]; exact hu)
      rw [Finset.sum_eq_single ⟨r.val - 1, by omega⟩ (fun n _ hn => by
        rw [ite_eq_right (fun e => hn (Fin.ext (by simp; omega)))]) (by simp)]
      have : r.val - 1 + 1 = r.val := by omega
      simp only [this, ↓reduceIte, hur, decide_false, CharTwo.add_self_eq_zero]
      simp [ofBool]
  · rw [show start + u.val - 1 = start + (u.val - 1) by omega, hlane _ (by omega)]
    by_cases e : u = r
    · have : r.val - 1 + 1 = r.val := by rw [← e]; omega
      simp [this, e, ofBool]
    · have : ¬ (u.val - 1 + 1 = r.val) := fun h' => e (Fin.ext (by omega))
      simp [this, e, ofBool]

/-- **Register `rs1`.** `register` on the `rs1` lanes (from lane `rs1` of `laneLayout cfg`) on the
packed row of `k` is $\mathrm{Rs1Ra}[k,u]$, register 0 included. -/
theorem sheetReading_rs1Ra [CharP R 2] (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (u : Fin (2 ^ 5)) :
    SheetReading.Configured.register cfg (variantCount cfg)
      (sheetRow (R := R) cfg lowestAddress pub k) u = ofBool (pub.rs1Ra k u) := by
  have hle := variantCount_le cfg
  have hpos := variantCount_pos cfg
  cases hk : pub.valid k
  · obtain ⟨-, -, -, -, -, -, hr, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.register, SheetReading.Configured.valid,
      sheetRow_invalid cfg lowestAddress pub k hk, hr, ofBool]
  · obtain ⟨r, -, -, hr, -, -⟩ := h.registers k hk
    rw [hr]
    refine register_eq cfg _ _ r ?_ (fun n hn => ?_) u
    · rw [sheetReading_valid cfg lowestAddress pub h k, hk]; simp [ofBool]
    · rw [sheetRow_lane cfg lowestAddress pub k _ (by omega)]
      have e : variantCount cfg + n - (variantCount cfg - 1) = n + 1 := by omega
      simp [packedSheet, hk, hr, ofBool, Fin.ext_iff, e,
        show ¬ variantCount cfg + n < variantCount cfg by omega,
        show variantCount cfg + n < variantCount cfg + 31 by omega]

/-- **Register `rs2`.** `register` on the `rs2` lanes on the packed row of `k` is
$\mathrm{Rs2Ra}[k,u]$, register 0 included. -/
theorem sheetReading_rs2Ra [CharP R 2] (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (u : Fin (2 ^ 5)) :
    SheetReading.Configured.register cfg (variantCount cfg + 31)
      (sheetRow (R := R) cfg lowestAddress pub k) u = ofBool (pub.rs2Ra k u) := by
  have hle := variantCount_le cfg
  cases hk : pub.valid k
  · obtain ⟨-, -, -, -, -, -, -, hr, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.register, SheetReading.Configured.valid,
      sheetRow_invalid cfg lowestAddress pub k hk, hr, ofBool]
  · obtain ⟨-, r, -, -, hr, -⟩ := h.registers k hk
    rw [hr]
    refine register_eq cfg _ _ r ?_ (fun n hn => ?_) u
    · rw [sheetReading_valid cfg lowestAddress pub h k, hk]; simp [ofBool]
    · rw [sheetRow_lane cfg lowestAddress pub k _ (by omega)]
      have e : variantCount cfg + 31 + n - (variantCount cfg + 30) = n + 1 := by omega
      simp [packedSheet, hk, hr, ofBool, Fin.ext_iff, e,
        show ¬ variantCount cfg + 31 + n < variantCount cfg by omega,
        show ¬ variantCount cfg + 31 + n < variantCount cfg + 31 by omega,
        show variantCount cfg + 31 + n < variantCount cfg + 62 by omega]

/-- **Register `rd`.** `register` on the `rd` lanes on the packed row of `k` is
$\mathrm{RdWa}[k,u]$, register 0 included. -/
theorem sheetReading_rdWa [CharP R 2] (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (u : Fin (2 ^ 5)) :
    SheetReading.Configured.register cfg (variantCount cfg + 62)
      (sheetRow (R := R) cfg lowestAddress pub k) u = ofBool (pub.rdWa k u) := by
  have hle := variantCount_le cfg
  cases hk : pub.valid k
  · obtain ⟨-, -, -, -, -, -, -, -, hr, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.register, SheetReading.Configured.valid,
      sheetRow_invalid cfg lowestAddress pub k hk, hr, ofBool]
  · obtain ⟨-, -, r, -, -, hr⟩ := h.registers k hk
    rw [hr]
    refine register_eq cfg _ _ r ?_ (fun n hn => ?_) u
    · rw [sheetReading_valid cfg lowestAddress pub h k, hk]; simp [ofBool]
    · rw [sheetRow_lane cfg lowestAddress pub k _ (by omega)]
      have e : variantCount cfg + 62 + n - (variantCount cfg + 61) = n + 1 := by omega
      simp [packedSheet, hk, hr, ofBool, Fin.ext_iff, e,
        show ¬ variantCount cfg + 62 + n < variantCount cfg by omega,
        show ¬ variantCount cfg + 62 + n < variantCount cfg + 31 by omega,
        show ¬ variantCount cfg + 62 + n < variantCount cfg + 62 by omega,
        show variantCount cfg + 62 + n < variantCount cfg + 93 by omega]

/-- **Immediate.** `imm` on the packed row of `k` is bit `i` of
$\mathrm{Imm}[k]$: the low word from its lanes, and the high word from `sign_nonmem`, the access
flag and `mem_upper_wrap` with the public words $U$ and $U+1$. -/
theorem sheetReading_imm [CharP R 2] (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (i : Fin 64) :
    SheetReading.Configured.imm cfg lowestAddress (sheetRow (R := R) cfg lowestAddress pub k) i =
      ofBool ((pub.imm k).getLsbD i.val) := by
  have hle := variantCount_le cfg
  cases hk : pub.valid k
  · obtain ⟨-, -, -, -, -, -, -, -, -, himm, -⟩ := h.invalid k hk
    simp [SheetReading.Configured.imm, sheetRow_invalid cfg lowestAddress pub k hk,
      flag_invalid cfg lowestAddress pub k hk, himm, ofBool]
  obtain ⟨q, v, hv, hq, -, -, -, -, -, hacc, hnon⟩ := h.kinds k hk
  unfold SheetReading.Configured.imm
  split_ifs with hi
  · rw [sheetRow_lane cfg lowestAddress pub k _ (by omega)]
    have e : variantCount cfg + 93 + i.val - (variantCount cfg + 93) = i.val := by omega
    simp [packedSheet, hk, ofBool, e,
      show ¬ variantCount cfg + 93 + i.val < variantCount cfg by omega,
      show ¬ variantCount cfg + 93 + i.val < variantCount cfg + 31 by omega,
      show ¬ variantCount cfg + 93 + i.val < variantCount cfg + 62 by omega,
      show ¬ variantCount cfg + 93 + i.val < variantCount cfg + 93 by omega,
      show variantCount cfg + 93 + i.val < variantCount cfg + 125 by omega]
  have l170 : packedSheet cfg lowestAddress pub k ⟨variantCount cfg + 125, by omega⟩ =
      (!rowAccess cfg pub k && (pub.imm k).getLsbD 31) := by
    simp [packedSheet, hk]
  have l171 : packedSheet cfg lowestAddress pub k ⟨variantCount cfg + 126, by omega⟩ =
      (rowAccess cfg pub k && highWord (pub.imm k) == upperWord lowestAddress + 1#32) := by
    simp [packedSheet, hk]
  rw [sheetRow_lane cfg lowestAddress pub k _ (by omega),
    sheetRow_lane cfg lowestAddress pub k (variantCount cfg + 126) (by omega),
    l170, l171, flag_valid cfg lowestAddress pub k hk hv hq,
    rowAccess_of_variant cfg pub k hv hq]
  have hbit : (pub.imm k).getLsbD i.val = (highWord (pub.imm k)).getLsbD (i.val - 32) := by
    rw [highWord_getLsbD _ _ (by omega)]; congr 1; omega
  cases hA : hasAccess cfg v
  · have hext : (pub.imm k).getLsbD i.val = (pub.imm k).getLsbD 31 := by
      rw [hnon hA, BitVec.getLsbD_signExtend, BitVec.getLsbD_signExtend]
      simp [hi, i.isLt, BitVec.msb_eq_getLsbD_last]
    rw [hext]
    simp [ofBool]
  · obtain ⟨-, hw⟩ := hacc hA
    rw [hbit]
    rcases hw with hw | hw
    · rw [hw]
      simp [ofBool]
    · rw [hw, BitVec.getLsbD_xor]
      simp only [Bool.not_true, Bool.false_and, beq_self_eq_true, Bool.and_self]
      rw [show (ofBool true : R) = 1 from by simp [ofBool], mul_one, mul_one,
        show (ofBool false : R) = 0 from by simp [ofBool], zero_add, ofBool_add_xor]

/-- **Target.** `pcImm` on the packed row of `k` is bit `i` of
$\mathrm{PCImm}[k]$: the low word from its lanes, and the high word from `valid` and the three
window flags with the public words $W_0,\dots,W_3$. -/
theorem sheetReading_pcImm [CharP R 2] (h : RowsEncoded cfg lowestAddress pub) (k : Fin (2 ^ b))
    (i : Fin 64) :
    SheetReading.Configured.pcImm cfg pub.pcBase (sheetRow (R := R) cfg lowestAddress pub k) i =
      ofBool ((pub.pcImm k).getLsbD i.val) := by
  have hle := variantCount_le cfg
  have hval := sheetReading_valid (R := R) cfg lowestAddress pub h k
  cases hk : pub.valid k
  · obtain ⟨-, -, -, -, -, -, -, -, -, -, hpc⟩ := h.invalid k hk
    rw [hk] at hval
    simp [SheetReading.Configured.pcImm, sheetRow_invalid cfg lowestAddress pub k hk, hval, hpc,
      ofBool]
  rw [hk] at hval
  unfold SheetReading.Configured.pcImm
  split_ifs with hi
  · rw [sheetRow_lane cfg lowestAddress pub k _ (by omega)]
    have e : variantCount cfg + 127 + i.val - (variantCount cfg + 127) = i.val := by omega
    simp [packedSheet, hk, ofBool, e,
      show ¬ variantCount cfg + 127 + i.val < variantCount cfg by omega,
      show ¬ variantCount cfg + 127 + i.val < variantCount cfg + 31 by omega,
      show ¬ variantCount cfg + 127 + i.val < variantCount cfg + 62 by omega,
      show ¬ variantCount cfg + 127 + i.val < variantCount cfg + 93 by omega,
      show ¬ variantCount cfg + 127 + i.val < variantCount cfg + 125 by omega,
      show variantCount cfg + 127 + i.val ≠ variantCount cfg + 125 by omega,
      show variantCount cfg + 127 + i.val ≠ variantCount cfg + 126 by omega,
      show variantCount cfg + 127 + i.val < variantCount cfg + 159 by omega]
  obtain ⟨d₀, hd⟩ := h.window k hk
  have hflag : ∀ d : Fin 3,
      SheetReading.lane (sheetRow (R := R) cfg lowestAddress pub k) (variantCount cfg + 159 + d.val) =
        if d₀.val = d.val + 1 then 1 else 0 := fun d => by
    rw [sheetRow_lane cfg lowestAddress pub k _ (by omega)]
    have e : variantCount cfg + 159 + d.val - (variantCount cfg + 158) = d.val + 1 := by omega
    have hw : (pcWindow pub.pcBase d₀.val = pcWindow pub.pcBase (d.val + 1)) ↔ d₀.val = d.val + 1 :=
      pcWindow_eq_iff _ d₀.isLt (by omega)
    simp [packedSheet, hk, hd, e, hw, ofBool,
      show ¬ variantCount cfg + 159 + d.val < variantCount cfg by omega,
      show ¬ variantCount cfg + 159 + d.val < variantCount cfg + 31 by omega,
      show ¬ variantCount cfg + 159 + d.val < variantCount cfg + 62 by omega,
      show ¬ variantCount cfg + 159 + d.val < variantCount cfg + 93 by omega,
      show ¬ variantCount cfg + 159 + d.val < variantCount cfg + 125 by omega,
      show variantCount cfg + 159 + d.val ≠ variantCount cfg + 125 by omega,
      show variantCount cfg + 159 + d.val ≠ variantCount cfg + 126 by omega,
      show ¬ variantCount cfg + 159 + d.val < variantCount cfg + 159 by omega,
      show variantCount cfg + 159 + d.val < variantCount cfg + 162 by omega]
  have hbit : (pub.pcImm k).getLsbD i.val = (highWord (pub.pcImm k)).getLsbD (i.val - 32) := by
    rw [highWord_getLsbD _ _ (by omega)]; congr 1; omega
  rw [hval, hbit, hd, Fin.sum_univ_three, hflag, hflag, hflag]
  have h1 : (ofBool true : R) = 1 := by simp [ofBool]
  rw [h1, mul_one]
  fin_cases d₀ <;> simp only [Fin.val_zero, Fin.val_one, Fin.val_two, Fin.isValue] <;>
    simp [BitVec.getLsbD_xor, ofBool_add_xor]

end Configured

/-! ## RV64I

Each theorem is its `Configured` counterpart at `Configuration.rv64i`, under `RowsEncoded`
(`rowsEncoded_iff`). The `rs1`, `rs2` and `rd` lanes start at 45, 76 and 107. -/

/-- The evaluations of the `rv64i` packed sheet columns at row `k`. Cost: one `packedSheet` per
column read. -/
abbrev sheetRow (k : Fin (2 ^ b)) : Fin 256 → R :=
  fun y => ofBool (packedSheet lowestAddress pub k y)

/-- A dense variant position is below 45. -/
theorem variantAt_lt {q : ℕ} {v : Variant} (h : variantAt q = some v) : q < 45 :=
  Configured.variantAt_lt .rv64i h

/-- On an invalid row the packed row is zero. -/
theorem sheetRow_invalid (k : Fin (2 ^ b)) (hk : pub.valid k = false) (y : ℕ) :
    SheetReading.lane (sheetRow (R := R) lowestAddress pub k) y = 0 :=
  Configured.sheetRow_invalid .rv64i lowestAddress pub k hk y

/-- Lane `y < 256` of the packed row of `k` is the embedded sheet bit. -/
theorem sheetRow_lane (k : Fin (2 ^ b)) (y : ℕ) (hy : y < 256) :
    SheetReading.lane (sheetRow (R := R) lowestAddress pub k) y =
      ofBool (packedSheet lowestAddress pub k ⟨y, hy⟩) :=
  Configured.sheetRow_lane .rv64i lowestAddress pub k y hy

/-- **Validity.** `valid` on the packed row of `k` is $\mathrm{Valid}[k]$. -/
theorem sheetReading_valid (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b)) :
    SheetReading.valid (sheetRow (R := R) lowestAddress pub k) = ofBool (pub.valid k) :=
  Configured.sheetReading_valid .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k

/-- **Variant.** The variant lane of position `q` on the packed row of `k` is
$\mathrm{Variant}[k,q]$, also for the positions beyond the 45 dense variants. -/
theorem sheetReading_variant (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (q' : Fin (2 ^ 6)) :
    SheetReading.variant (sheetRow (R := R) lowestAddress pub k) q' = ofBool (pub.variant k q') :=
  Configured.sheetReading_variant .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k q'

/-- **Shift kind.** The shift kind weight of digit `s` on the packed row of `k` is
$\mathrm{ShiftKind}[k,s]$. -/
theorem sheetReading_shiftKind (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (s : Fin (2 ^ 3)) :
    SheetReading.kind shiftDigit (sheetRow (R := R) lowestAddress pub k) s.val =
      ofBool (pub.shiftKind k s) :=
  Configured.sheetReading_shiftKind .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k s

/-- **Access kind.** The access kind weight of digit `s` on the packed row of `k` is
$\mathrm{AccessKind}[k,s]$. -/
theorem sheetReading_accessKind (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (s : Fin (2 ^ 4)) :
    SheetReading.kind accessDigit (sheetRow (R := R) lowestAddress pub k) s.val =
      ofBool (pub.accessKind k s) :=
  Configured.sheetReading_accessKind .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k s

/-- **Key kind.** The key kind weight of digit `s` on the packed row of `k` is
$\mathrm{KeyKind}[k,s]$. -/
theorem sheetReading_keyKind (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (s : Fin (2 ^ 3)) :
    SheetReading.kind keyDigit (sheetRow (R := R) lowestAddress pub k) s.val =
      ofBool (pub.keyKind k s) :=
  Configured.sheetReading_keyKind .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k s

/-- **Branch.** The branch weight on the packed row of `k` is $\mathrm{Branch}[k]$. -/
theorem sheetReading_branch (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b)) :
    SheetReading.flag isBranch (sheetRow (R := R) lowestAddress pub k) = ofBool (pub.branch k) :=
  Configured.sheetReading_branch .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k

/-- **Store.** The store weight on the packed row of `k` is $\mathrm{Store}[k]$. -/
theorem sheetReading_store (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b)) :
    SheetReading.flag isStore (sheetRow (R := R) lowestAddress pub k) = ofBool (pub.store k) :=
  Configured.sheetReading_store .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k

/-- **Register `rs1`.** `register` on the `rs1` lanes (from lane 45) on the packed
row of `k` is $\mathrm{Rs1Ra}[k,u]$, register 0 included. -/
theorem sheetReading_rs1Ra [CharP R 2] (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (u : Fin (2 ^ 5)) :
    SheetReading.register 45 (sheetRow (R := R) lowestAddress pub k) u = ofBool (pub.rs1Ra k u) :=
  Configured.sheetReading_rs1Ra .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k u

/-- **Register `rs2`.** `register` on the `rs2` lanes (from lane 76) on the packed
row of `k` is $\mathrm{Rs2Ra}[k,u]$, register 0 included. -/
theorem sheetReading_rs2Ra [CharP R 2] (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (u : Fin (2 ^ 5)) :
    SheetReading.register 76 (sheetRow (R := R) lowestAddress pub k) u = ofBool (pub.rs2Ra k u) :=
  Configured.sheetReading_rs2Ra .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k u

/-- **Register `rd`.** `register` on the `rd` lanes (from lane 107) on the packed
row of `k` is $\mathrm{RdWa}[k,u]$, register 0 included. -/
theorem sheetReading_rdWa [CharP R 2] (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (u : Fin (2 ^ 5)) :
    SheetReading.register 107 (sheetRow (R := R) lowestAddress pub k) u = ofBool (pub.rdWa k u) :=
  Configured.sheetReading_rdWa .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k u

/-- **Immediate.** `imm` on the packed row of `k` is bit `i` of
$\mathrm{Imm}[k]$. -/
theorem sheetReading_imm [CharP R 2] (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (i : Fin 64) :
    SheetReading.imm lowestAddress (sheetRow (R := R) lowestAddress pub k) i =
      ofBool ((pub.imm k).getLsbD i.val) :=
  Configured.sheetReading_imm .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k i

/-- **Target.** `pcImm` on the packed row of `k` is bit `i` of
$\mathrm{PCImm}[k]$. -/
theorem sheetReading_pcImm [CharP R 2] (h : RowsEncoded lowestAddress pub) (k : Fin (2 ^ b))
    (i : Fin 64) :
    SheetReading.pcImm pub.pcBase (sheetRow (R := R) lowestAddress pub k) i =
      ofBool ((pub.pcImm k).getLsbD i.val) :=
  Configured.sheetReading_pcImm .rv64i lowestAddress pub ((rowsEncoded_iff _ _).mp h) k i

end Identities

end BinaryJoltQed.Protocol
