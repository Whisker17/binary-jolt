import ExecSpike.Ghash

/-!
# Spike only: multilinear evaluation and the `eq` table over arrays

Prototypes of the two kernels the executable layer is built on, timed by the spike executables.
Points are low variable first: coordinate `i` of the point binds bit `i` of the table index, the
convention of `EvalContext.mleAt`.

- `mle`: bind one variable at a time, in place, `a[j] := a[2j] + r (a[2j] + a[2j+1])`, which is
  `(1 + r) a[2j] + r a[2j+1]` in characteristic two. `2^n - 1` multiplications.
- `eqTable`: the table `k ↦ eq(u, bits k)` by doubling, one multiplication per entry.
- `mleFlat`, `eqTableFlat`: the same for the two-limb stand-in `G` over a flat `ByteArray`,
  16 bytes per element, low limb first, little-endian.

Every loop is structurally recursive on a `Nat` count of remaining steps and carries a `USize`
index, so that a later correctness proof can induct on the count. This spike measures only and
proves nothing.
-/

namespace ExecSpike

section Boxed

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- Read entry `i`, `default` out of bounds. -/
@[inline] def rd (a : Array α) (i : USize) : α :=
  if h : i.toNat < a.size then a.uget i h else default

/-- Write entry `i`, no change out of bounds. -/
@[inline] def wr (a : Array α) (i : USize) (v : α) : Array α :=
  if h : i.toNat < a.size then a.uset i v h else a

/-- `cnt` steps of one fold round from index `j`. -/
@[specialize] def foldRound (r : α) : Nat → USize → Array α → Array α
  | 0, _, a => a
  | cnt + 1, j, a =>
    let x := rd a (2 * j)
    let y := rd a (2 * j + 1)
    foldRound r cnt (j + 1) (wr a j (x + r * (x + y)))

/-- Rounds `i, i+1, …` of the fold of a table of current length `len`. -/
@[specialize] def foldAll (u : Array α) : Nat → USize → Nat → Array α → Array α
  | 0, _, _, a => a
  | rounds + 1, i, len, a =>
    let half := len / 2
    foldAll u rounds (i + 1) half (foldRound (rd u i) half 0 a)

/-- The multilinear extension of `f` (length `2^n`) at `u` (length `n`). -/
@[specialize] def mle (u : Array α) (f : Array α) : α :=
  rd (foldAll u u.size 0 f.size f) 0

/-- `cnt` steps of one doubling round of the `eq` table: entries `k < 2^i` split by `ui`. -/
@[specialize] def eqRound (ui : α) (step : USize) : Nat → USize → Array α → Array α
  | 0, _, t => t
  | cnt + 1, k, t =>
    let v := rd t k
    let hi := v * ui
    eqRound ui step cnt (k + 1) (wr (wr t (k + step) hi) k (v + hi))

/-- Doubling rounds `i, i+1, …` of the `eq` table. -/
@[specialize] def eqAll (u : Array α) : Nat → USize → Nat → Array α → Array α
  | 0, _, _, t => t
  | rounds + 1, i, len, t =>
    eqAll u rounds (i + 1) (2 * len) (eqRound (rd u i) len.toUSize len 0 t)

/-- The table `k ↦ eq(u, bits k)` of length `2^n` for `u` of length `n`. -/
@[specialize] def eqTable (u : Array α) : Array α :=
  eqAll u u.size 0 1 ((Array.replicate (2 ^ u.size) 0).set! 0 1)

/-- `cnt` steps of the inner product of `e` and `f` from index `k`. -/
@[specialize] def dotFrom (e f : Array α) : Nat → USize → α → α
  | 0, _, acc => acc
  | cnt + 1, k, acc => dotFrom e f cnt (k + 1) (acc + rd e k * rd f k)

/-- The multilinear extension through the `eq` table: `∑ₖ eq(u,k) f[k]`. -/
@[specialize] def mleViaEq (u : Array α) (f : Array α) : α :=
  dotFrom (eqTable u) f f.size 0 0

end Boxed

section Flat

theorem off_lt {i : USize} {n k : Nat} (hk : k < 8) (h : i.toNat + 8 ≤ n) :
    (i + USize.ofNat k).toNat < n := by
  rw [USize.toNat_add]
  have h1 := USize.toNat_ofNat_le (n := k)
  exact Nat.lt_of_le_of_lt (Nat.mod_le _ _) (by omega)

theorem size_uset (a : ByteArray) (i : USize) (v : UInt8) (h : i.toNat < a.size) :
    (a.uset i v h).size = a.size := by
  cases a
  simp [ByteArray.uset, ByteArray.size]

/-- The little-endian 64-bit word at byte offset `i`, zero out of bounds. -/
@[inline] def rd64 (a : ByteArray) (i : USize) : UInt64 :=
  if h : i.toNat + 8 ≤ a.size then
    (a.uget i (by omega)).toUInt64 |||
    ((a.uget (i + USize.ofNat 1) (off_lt (by decide) h)).toUInt64 <<< 8) |||
    ((a.uget (i + USize.ofNat 2) (off_lt (by decide) h)).toUInt64 <<< 16) |||
    ((a.uget (i + USize.ofNat 3) (off_lt (by decide) h)).toUInt64 <<< 24) |||
    ((a.uget (i + USize.ofNat 4) (off_lt (by decide) h)).toUInt64 <<< 32) |||
    ((a.uget (i + USize.ofNat 5) (off_lt (by decide) h)).toUInt64 <<< 40) |||
    ((a.uget (i + USize.ofNat 6) (off_lt (by decide) h)).toUInt64 <<< 48) |||
    ((a.uget (i + USize.ofNat 7) (off_lt (by decide) h)).toUInt64 <<< 56)
  else 0

/-- Write the little-endian 64-bit word `v` at byte offset `i`, no change out of bounds. -/
@[inline] def wr64 (a : ByteArray) (i : USize) (v : UInt64) : ByteArray :=
  if h : i.toNat + 8 ≤ a.size then
    let a1 := a.uset i v.toUInt8 (by omega)
    have h1 : i.toNat + 8 ≤ a1.size := by simp [a1, size_uset, h]
    let a2 := a1.uset (i + USize.ofNat 1) (v >>> 8).toUInt8 (off_lt (by decide) h1)
    have h2 : i.toNat + 8 ≤ a2.size := by simp [a2, size_uset, h1]
    let a3 := a2.uset (i + USize.ofNat 2) (v >>> 16).toUInt8 (off_lt (by decide) h2)
    have h3 : i.toNat + 8 ≤ a3.size := by simp [a3, size_uset, h2]
    let a4 := a3.uset (i + USize.ofNat 3) (v >>> 24).toUInt8 (off_lt (by decide) h3)
    have h4 : i.toNat + 8 ≤ a4.size := by simp [a4, size_uset, h3]
    let a5 := a4.uset (i + USize.ofNat 4) (v >>> 32).toUInt8 (off_lt (by decide) h4)
    have h5 : i.toNat + 8 ≤ a5.size := by simp [a5, size_uset, h4]
    let a6 := a5.uset (i + USize.ofNat 5) (v >>> 40).toUInt8 (off_lt (by decide) h5)
    have h6 : i.toNat + 8 ≤ a6.size := by simp [a6, size_uset, h5]
    let a7 := a6.uset (i + USize.ofNat 6) (v >>> 48).toUInt8 (off_lt (by decide) h6)
    have h7 : i.toNat + 8 ≤ a7.size := by simp [a7, size_uset, h6]
    a7.uset (i + USize.ofNat 7) (v >>> 56).toUInt8 (off_lt (by decide) h7)
  else a

/-- Element `i` of a flat field vector. -/
@[inline] def rdG (a : ByteArray) (i : USize) : G := ⟨rd64 a (16 * i), rd64 a (16 * i + 8)⟩

/-- Write element `i` of a flat field vector. -/
@[inline] def wrG (a : ByteArray) (i : USize) (v : G) : ByteArray :=
  wr64 (wr64 a (16 * i) v.lo) (16 * i + 8) v.hi

/-- A flat field vector of `m` zeros. -/
def zerosFlat (m : Nat) : ByteArray := ⟨Array.replicate (16 * m) 0⟩

/-- `cnt` steps of one flat fold round from index `j`. -/
def foldRoundFlat (r : G) : Nat → USize → ByteArray → ByteArray
  | 0, _, a => a
  | cnt + 1, j, a =>
    let x := rdG a (2 * j)
    let y := rdG a (2 * j + 1)
    foldRoundFlat r cnt (j + 1) (wrG a j (x + r * (x + y)))

/-- Rounds of the flat fold of a table of current length `len`. -/
def foldAllFlat (u : ByteArray) : Nat → USize → Nat → ByteArray → ByteArray
  | 0, _, _, a => a
  | rounds + 1, i, len, a =>
    let half := len / 2
    foldAllFlat u rounds (i + 1) half (foldRoundFlat (rdG u i) half 0 a)

/-- The multilinear extension of the flat table `f` (`2^n` elements) at the flat point `u`
(`n` elements). -/
def mleFlat (n : Nat) (u : ByteArray) (f : ByteArray) : G :=
  rdG (foldAllFlat u n 0 (2 ^ n) f) 0

/-- `cnt` steps of one flat doubling round of the `eq` table. -/
def eqRoundFlat (ui : G) (step : USize) : Nat → USize → ByteArray → ByteArray
  | 0, _, t => t
  | cnt + 1, k, t =>
    let v := rdG t k
    let hi := v * ui
    eqRoundFlat ui step cnt (k + 1) (wrG (wrG t (k + step) hi) k (v + hi))

/-- Doubling rounds of the flat `eq` table. -/
def eqAllFlat (u : ByteArray) : Nat → USize → Nat → ByteArray → ByteArray
  | 0, _, _, t => t
  | rounds + 1, i, len, t =>
    eqAllFlat u rounds (i + 1) (2 * len) (eqRoundFlat (rdG u i) len.toUSize len 0 t)

/-- The flat table `k ↦ eq(u, bits k)` of `2^n` elements. -/
def eqTableFlat (n : Nat) (u : ByteArray) : ByteArray :=
  eqAllFlat u n 0 1 (wrG (zerosFlat (2 ^ n)) 0 1)

/-- `cnt` steps of the flat inner product from element `k`, the accumulator kept as two words so
that the loop state is unboxed. -/
def dotFlatFrom (e f : ByteArray) : Nat → USize → UInt64 → UInt64 → G
  | 0, _, lo, hi => ⟨lo, hi⟩
  | cnt + 1, k, lo, hi =>
    let p := rdG e k * rdG f k
    dotFlatFrom e f cnt (k + 1) (lo ^^^ p.lo) (hi ^^^ p.hi)

/-- The flat inner product of two vectors of `m` elements. -/
def dotFlat (m : Nat) (e f : ByteArray) : G := dotFlatFrom e f m 0 0 0

/-- The multilinear extension of eight consecutive flat entries from element `off` at
`(u₀, u₁, u₂)`, fully inlined. -/
@[inline] def leaf8 (f : ByteArray) (off : USize) (u0 u1 u2 : G) : G :=
  let c (a b : G) (r : G) : G := a + r * (a + b)
  let x0 := c (rdG f off) (rdG f (off + 1)) u0
  let x1 := c (rdG f (off + 2)) (rdG f (off + 3)) u0
  let x2 := c (rdG f (off + 4)) (rdG f (off + 5)) u0
  let x3 := c (rdG f (off + 6)) (rdG f (off + 7)) u0
  c (c x0 x1 u1) (c x2 x3 u1) u2

/-- The multilinear extension of the flat block of `2^(L+3)` entries from element `off` at the
first `L+3` coordinates of the flat point `u`: depth-first, no array writes, one returned
element per eight entries. -/
def mleBlock (u f : ByteArray) (u0 u1 u2 : G) : Nat → USize → G
  | 0, off => leaf8 f off u0 u1 u2
  | L + 1, off =>
    let a := mleBlock u f u0 u1 u2 L off
    let b := mleBlock u f u0 u1 u2 L (off + (8 : USize) <<< L.toUSize)
    a + rdG u (L + 3).toUSize * (a + b)

/-- The multilinear extension of the flat table `f` (`2^n` entries, `n ≥ 3`) at the flat point
`u`, depth-first. -/
def mleRec (n : Nat) (u f : ByteArray) : G :=
  mleBlock u f (rdG u 0) (rdG u 1) (rdG u 2) (n - 3) 0

/-- Convert a boxed vector to a flat one. -/
def toFlat (a : Array G) : ByteArray :=
  (List.range a.size).foldl (fun b i => wrG b i.toUSize (rd a i.toUSize)) (zerosFlat a.size)

end Flat

end ExecSpike
