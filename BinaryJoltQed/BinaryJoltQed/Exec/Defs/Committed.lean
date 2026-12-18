import BinaryJoltQed.Exec.Defs.Kernels
import BinaryJoltQed.Exec.Defs.Input

/-!
# Committed openings

The openings of the committed polynomials (`CommittedPolynomial`), computed from the committed rows
in machine words, with no Mathlib. `columnSums` gives the 256 column sums at any row weights in one
pass over the rows, with at most $256T$ additions. Rust's `TransparentCore::verify_opening`
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_opening`) makes
the same weighted row pass but accumulates 128 folded partials, partial $b$ being
$(1+h)S[b]+hS[b+128]$ at the high column coordinate $h$; folding Lean's 256 sums that way gives
Rust's partials. `openCommitted` opens each committed polynomial at a point from the committed rows:
one column sum for a `column` and for `shouldBranch`, the column sums at the cycle part for `inc`
and `variantBits`, and a restored chunk per cycle for `posRa0` and `posRa1`; it returns `none` for
`bridgeColumns`, for a column index from 256 on, and for a point of the wrong length. The layout
constants are restated over `Nat`. `Exec/Committed.lean` proves the openings equal to `specOpening`
of `CommittedPolynomial.table`.

In detail:

- `columnSums c E`: the 256 column sums $S_E[y]=\sum_j E[j]\,\mathrm{Bits}[j,y]$ for any weights
  `E`, in one pass over the rows that reads each row's four words once and adds `E[j]` for each
  set bit. At most $256T$ additions. With the `eq` table of a row point as `E`, the same sums,
  folded as above, are the partials of the `TransparentBits` check
  (`Verifier/Commitment/Transparent.lean`).
- `openCommitted inp q u`: the opening of `q` at `u`. Points are low variable first, the
  address or bit part before the cycle part, as `BooleanTable.ofTwo` reads them:
  - `column i` and `shouldBranch`: one column sum, `mleBool` on the `eq` table of `u`;
  - `inc`: the column sums at the cycle part, then $\sum_{i<64}\mathrm{eq}(p,i)S[i]$, 64
    multiplications;
  - `posRa0`, `posRa1`: per cycle, the restored 3-bit chunk at the address part from an 8-entry
    `eq` table, $e_0+\sum_{w<7}[\mathrm{Bits}[j,s+w]](e_{w+1}+e_0)$, then one multiplication by
    the cycle weight;
  - `variantBits`: the column sums at the cycle part, then
    $\sum_{y<\min(\mathrm{end},256)}\mathrm{eq}(z,512+y)S[y]$ from one 1024-entry `eq` table.

The column map constants (column 64 for `ShouldBranch`, columns $66+7d+w$ for position chunk
$d$, the first 64 columns for `Inc`) and the end of the Variant router's columns
(`Widths.variantEnd`) are restated over `Nat`, since `Protocol/Tables/Layout.lean` imports
Mathlib; `Exec/Committed.lean` proves them equal to `Layout`. This module imports no Mathlib.

Rust computes no committed opening: its verifier receives them as claims and checks them through
the commitment.
-/

namespace BinaryJoltQed.Exec

open Protocol

section Committed

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- `(List.range n).foldl` of `acc + g k` from zero: $\sum_{k<n} g(k)$. -/
@[inline] def sumRange (n : Nat) (g : Nat → α) : α :=
  (List.range n).foldl (fun acc k => acc + g k) 0

/-- The four words of cycle `j`, read once. -/
def Committed.row (c : Committed) (j : Nat) : Array UInt64 :=
  #[c.word j 0, c.word j 1, c.word j 2, c.word j 3]

/-- `cnt` columns from column `y` of one row: add `e` to `S[y]` when bit `y` of the row's words
`ws` is set. -/
@[specialize] def addBits (ws : Array UInt64) (e : α) : Nat → Nat → Array α → Array α
  | 0, _, S => S
  | cnt + 1, y, S =>
    addBits ws e cnt (y + 1) (if bitOf ws[y / 64]! (y % 64) then S.set! y (S[y]! + e) else S)

/-- `cnt` rows from cycle `j`: add each row's weight to the sums of its set columns. -/
@[specialize] def sumRows (c : Committed) (E : Array α) : Nat → Nat → Array α → Array α
  | 0, _, S => S
  | cnt + 1, j, S => sumRows c E cnt (j + 1) (addBits (c.row j) E[j]! 256 0 S)

/-- The 256 column sums $S_E[y]=\sum_{j<|E|}E[j]\,\mathrm{Bits}[j,y]$, one pass over the rows.
Rust's `TransparentCore::verify_opening` makes the same pass with the folded weights
$(1+c)\,\mathrm{eq}(r,j)$ and $c\,\mathrm{eq}(r,j)$
(`crates/binary-jolt-prover/src/commitment/transparent.rs::TransparentCore::verify_opening`). -/
@[specialize] def columnSums (c : Committed) (E : Array α) : Array α :=
  sumRows c E E.size 0 (Array.replicate 256 0)

/-- Rust `Chunk::indicators`: $2^k-1$ stored columns for a chunk of `k` bits. -/
def indicatorsNat (k : Nat) : Nat := 2 ^ k - 1

/-- `Layout.padStart` over `Nat` with `width = 256`. -/
def padStartNat (s k : Nat) : Nat :=
  if 256 < s % 256 + indicatorsNat k then s + (256 - s % 256) % 256 else s

/-- `Layout.startAt` over `Nat`. -/
def startAtNat : Nat → List Nat → Nat → Nat
  | s, [], _ => s
  | s, k :: _, 0 => padStartNat s k
  | s, k :: ks, c + 1 => startAtNat (padStartNat s k + indicatorsNat k) ks c

/-- The column after the last RAM chunk, `Tables.variantEnd` (Rust `Layout::variant_columns`,
`crates/binary-jolt-arith/src/layout.rs::variant_columns`), with `fixedColumns = 81`. -/
def Widths.variantEnd (w : Widths) : Nat := startAtNat 81 w.ram w.ram.length

/-- The `inc` opening from the column sums `S` at the cycle part and the `eq` table `ep` of the
six bit coordinates: $\sum_{i<64}\mathrm{eq}(p,i)S[i]$. -/
def incValue (S ep : Array α) : α :=
  sumRange 64 fun i => ep[i]! * S[i]!

/-- The restored 3-bit position chunk `d` of cycle `j` at the address part, from its 8-entry
`eq` table `e`: $e_0+\sum_{w<7}[\mathrm{Bits}[j,66+7d+w]](e_{w+1}+e_0)$, the extension of
$e_{d,v}[j]$ in `v` (`Tables.posTable`, the formula of `Protocol.chunkEval`). -/
def posEntry (c : Committed) (d : Nat) (e : Array α) (j : Nat) : α :=
  e[0]! + sumRange 7 fun w => if c.bit j (66 + 7 * d + w) then e[w + 1]! + e[0]! else 0

/-- The `posRa` opening of chunk `d`: $\sum_j E[j]\,\mathrm{posEntry}(j)$, one multiplication per
cycle. -/
def posValue (c : Committed) (d : Nat) (E e : Array α) : α :=
  sumRange E.size fun j => E[j]! * posEntry c d e j

/-- The `variantBits` opening from the column sums `S` at the cycle part and the 1024-entry `eq`
table `ez` of the address part: $\sum_{y<256,\,y<\mathrm{stop}}\mathrm{eq}(z,512+y)S[y]$. The
columns from 256 on are zero, so the sum stops at 256. -/
def variantValue (stop : Nat) (S ez : Array α) : α :=
  sumRange 256 fun y => if y < stop then ez[512 + y]! * S[y]! else 0

/-- The opening of the committed polynomial `q` at `u`: `none` for `bridgeColumns`, for a column
index from 256 on, and for a point whose length is not the table's arity; otherwise the value
from the committed rows (see the module documentation). -/
def openCommitted (inp : Inputs α) (q : CommittedPolynomial) (u : Array α) : Option α :=
  let logT := inp.logT
  let c := inp.committed
  match q with
  | .column i =>
    if i < 256 ∧ u.size = logT then some (mleBool (eqTable u) fun j => c.bit j i) else none
  | .shouldBranch =>
    if u.size = logT then some (mleBool (eqTable u) fun j => c.bit j 64) else none
  | .inc =>
    if u.size = 6 + logT then
      some (incValue (columnSums c (eqTable (u.extract 6 u.size))) (eqTable (u.extract 0 6)))
    else none
  | .posRa0 =>
    if u.size = 3 + logT then
      some (posValue c 0 (eqTable (u.extract 3 u.size)) (eqTable (u.extract 0 3)))
    else none
  | .posRa1 =>
    if u.size = 3 + logT then
      some (posValue c 1 (eqTable (u.extract 3 u.size)) (eqTable (u.extract 0 3)))
    else none
  | .variantBits =>
    if u.size = 10 + logT then
      some (variantValue inp.widths.variantEnd (columnSums c (eqTable (u.extract 10 u.size)))
        (eqTable (u.extract 0 10)))
    else none
  | .bridgeColumns => none

end Committed

end BinaryJoltQed.Exec
