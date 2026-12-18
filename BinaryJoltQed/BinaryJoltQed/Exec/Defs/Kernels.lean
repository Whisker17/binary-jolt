/-!
# Array kernels for multilinear evaluation

The runtime array kernels of the executable layer, over any type with the core arithmetic
classes: the in-place fold `mle`, the `eq` table `eqTable` by doubling, its inner product
`mleViaEq`, the Boolean-table extension `mleBool`, the one-pass `ltFast` and `nextFast`, and the
byte tables `liftTables` with the eight-lookup word lift `liftFast`. This module imports nothing,
so that it can move to CompPoly unchanged; `Exec/Kernels.lean` proves each kernel equal to its
definition in `Protocol/`.

Points are low variable first: coordinate `i` of a point binds bit `i` of a table index, the
convention of `EvalContext.mleAt`. Every loop is structurally recursive on a `Nat` count of
remaining steps and carries a `USize` index. The theorems assume that every index is below
`USize.size`.

- `mle u f`: the fold that binds one variable at a time, in place,
  `a[j] := a[2j] + r (a[2j] + a[2j+1])`, which is `(1 + r) a[2j] + r a[2j+1]`. One
  multiplication per pair.
- `eqTable u`: the table `k ↦ eq(u, k)` by doubling, one multiplication per entry.
- `mleViaEq u f`: the inner product of `f` with the `eq` table of `u`.
- `mleBool e f`: the extension of a Boolean-valued table from a precomputed `eq` table, by
  additions only.
- `ltFast`, `nextFast`: `lt` and `next` of two points in one pass, carrying `eq`.
- `liftTables p`, `liftFast tables U`: eight byte tables of 256 entries for a six-variable bit
  point, built by doubling with one addition per entry, and the lift of a word as eight lookups.

Each definition's docstring cites its Rust counterpart in `crates/binary-jolt-verifier`,
`crates/binary-jolt-arith` or `crates/binary-jolt-keccak-gkr`, or says that there is none.
-/

namespace BinaryJoltQed.Exec

section Arrays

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

/-- The multilinear extension of `f` (length `2^n`) at `u` (length `n`). The Rust verifier's
counterpart is `fold_multilinear`
(`crates/binary-jolt-verifier/src/whir/verify.rs::fold_multilinear`), which folds `f_0 + p (f_1 -
f_0)` low variable first, the same recurrence in characteristic two. -/
@[specialize] def mle (u : Array α) (f : Array α) : α :=
  rd (foldAll u u.size 0 f.size f) 0

/-- `cnt` steps of one doubling round from index `k`: with `h := hi t[k]`, entry `k + step`
becomes `h` and entry `k` becomes `lo t[k] h`, so that `hi` runs once per entry. -/
@[specialize] def dblRound (lo : α → α → α) (hi : α → α) (step : USize) :
    Nat → USize → Array α → Array α
  | 0, _, t => t
  | cnt + 1, k, t =>
    let v := rd t k
    let h := hi v
    dblRound lo hi step cnt (k + 1) (wr (wr t (k + step) h) k (lo v h))

/-- Doubling rounds `i, i+1, …` of the `eq` table, from a prefix of length `len`. -/
@[specialize] def eqAll (u : Array α) : Nat → USize → Nat → Array α → Array α
  | 0, _, _, t => t
  | rounds + 1, i, len, t =>
    let ui := rd u i
    eqAll u rounds (i + 1) (2 * len) (dblRound (fun v h => v + h) (fun v => v * ui)
      len.toUSize len 0 t)

/-- The table `k ↦ eq(u, bits k)` of length `2^n` for `u` of length `n`. Rust builds the same
table, low variable first, in `equality_table` and `expand_equality_table`
(`crates/binary-jolt-verifier/src/points.rs::equality_table`,
`crates/binary-jolt-verifier/src/points.rs::expand_equality_table`), also with one product per
split; Rust starts from `[1 - u₀, u₀]` and so spends one product fewer. -/
@[specialize] def eqTable (u : Array α) : Array α :=
  eqAll u u.size 0 1 ((Array.replicate (2 ^ u.size) 0).set! 0 1)

/-- `cnt` steps of the inner product of `e` and `f` from index `k`. -/
@[specialize] def dotFrom (e f : Array α) : Nat → USize → α → α
  | 0, _, acc => acc
  | cnt + 1, k, acc => dotFrom e f cnt (k + 1) (acc + rd e k * rd f k)

/-- The multilinear extension through the `eq` table: `∑ₖ eq(u,k) f[k]`, as `multilinear_eval`
computes it (`crates/binary-jolt-keccak-gkr/src/primitives/multilinear.rs::multilinear_eval`). -/
@[specialize] def mleViaEq (u : Array α) (f : Array α) : α :=
  dotFrom (eqTable u) f f.size 0 0

/-- `cnt` steps of the sum of the entries of `e` over the support of `f`, from index `k`. -/
@[specialize] def boolFrom (e : Array α) (f : Nat → Bool) : Nat → USize → α → α
  | 0, _, acc => acc
  | cnt + 1, k, acc => boolFrom e f cnt (k + 1) (if f k.toNat then acc + rd e k else acc)

/-- The extension of a Boolean-valued table from a precomputed `eq` table `e`: the sum of the
entries of `e` over the support of `f`, with no multiplication. Rust has no general counterpart;
`WordLift::sum` (`crates/binary-jolt-verifier/src/points.rs::sum`) does the same for the 64
bits of one word. -/
@[specialize] def mleBool (e : Array α) (f : Nat → Bool) : α :=
  boolFrom e f e.size 0 0

/-- Doubling rounds `i, i+1, …` of the byte table of byte `m`: bit `i` of the index adds
`e[8m + i]`. -/
@[specialize] def sumAll (e : Array α) (m : USize) : Nat → USize → Nat → Array α → Array α
  | 0, _, _, t => t
  | rounds + 1, i, len, t =>
    let w := rd e (8 * m + i)
    sumAll e m rounds (i + 1) (2 * len) (dblRound (fun v _ => v) (fun v => v + w) len.toUSize len 0 t)

/-- The byte table of byte `m`: entry `v` is the sum of `e[8m + i]` over the set bits `i` of
`v`. -/
@[specialize] def byteTable (e : Array α) (m : USize) : Array α :=
  sumAll e m 8 0 1 (Array.replicate 256 0)

/-- The byte tables of a bit point $p$: entry `256 m + v` is the sum of $\mathrm{eq}(p, 8m+i)$
over the set bits `i` of `v`, so that a word lift is eight lookups. Rust builds the same tables
in `BitLinearMap::new` (`crates/binary-jolt-arith/src/lift.rs::BitLinearMap::new`,
`crates/binary-jolt-arith/src/lift.rs::BitLinearMap::ADDITIONS`, 255 additions per byte table) from
the 64 `eq` weights of `WordLift::point_weights`
(`crates/binary-jolt-verifier/src/points.rs::point_weights`). -/
def liftTables (p : Array α) : Array α :=
  let e := eqTable p
  let tables := (Array.range 8).map fun m => byteTable e m.toUSize
  Array.ofFn (n := 2048) fun x => tables[x.val / 256]![x.val % 256]!

/-- The lift of a word through the byte tables: always eight lookups and seven additions. Rust's
byte-table evaluation (`BitLinearMap::evaluate` and `evaluate`,
`crates/binary-jolt-arith/src/lift.rs::BitLinearMap::evaluate`,
`crates/binary-jolt-arith/src/lift.rs::evaluate`) reads the same tables but skips the upper four
lookups when the upper 32 bits of the word are zero. Repeated `WordLift::evaluate` calls on one
`WordLift` (`crates/binary-jolt-verifier/src/points.rs::WordLift::evaluate`) sum the weights of the
set bits sparsely (`WordLift::sum`, `points.rs::sum`) until those sums have spent the tables' build
cost, and only then build and read the tables. Rust's standalone `lift` (`points.rs::lift`) builds a
fresh `WordLift` and evaluates once, so it always takes the sparse path. Every path returns the
spec's `lift`. -/
def liftFast (tables : Array α) (U : UInt64) : α :=
  (List.range' 1 7).foldl
    (fun acc m => acc + tables[256 * m + ((U >>> (8 * m).toUInt64) &&& 0xFF).toNat]!)
    tables[(U &&& 0xFF).toNat]!

end Arrays

section Points

variable {α : Type} [Add α] [Mul α] [Zero α] [One α]

/-- `lt` and `eq` of two points in one pass over the coordinates: $O(n)$ multiplications.
Returns `(lt x y, eq x y)`. Rust's `lt` (`crates/binary-jolt-verifier/src/points.rs::lt`) is
also one pass, low coordinate first, and carries only the running `lt`. -/
def ltEqFast : List α → List α → α × α
  | x₀ :: x, y₀ :: y =>
    let (l, e) := ltEqFast x y
    ((1 + x₀) * y₀ * e + l, (1 + x₀ + y₀) * e)
  | _, _ => (0, 1)

/-- `lt` in $O(n)$. -/
def ltFast (x y : List α) : α := (ltEqFast x y).1

/-- `next` and `eq` in one pass: $O(n)$ multiplications. Returns `(next x y, eq x y)`. Rust's
`next` (`crates/binary-jolt-verifier/src/points.rs::next`) is one pass that carries the
successor and the carry instead of `eq`. -/
def nextEqFast : List α → List α → α × α
  | x₀ :: x, y₀ :: y =>
    let (nx, e) := nextEqFast x y
    ((1 + x₀) * y₀ * e + x₀ * (1 + y₀) * nx, (1 + x₀ + y₀) * e)
  | _, _ => (0, 1)

/-- `next` in $O(n)$. -/
def nextFast (x y : List α) : α := (nextEqFast x y).1

end Points

end BinaryJoltQed.Exec
