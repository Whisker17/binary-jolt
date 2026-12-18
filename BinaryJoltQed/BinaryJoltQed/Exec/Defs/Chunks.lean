import BinaryJoltQed.Protocol.Mirror
import BinaryJoltQed.Exec.Defs.Fetched

/-!
# Chunk openings and the RAM address product

The runtime side of the openings of the single chunk tables (`ramRaChunk i`, `bytecodeRaChunk i`,
`mirrorChunk c`, `mirrorFlip c`) and of `ramRa`, the product of the RAM chunks, with no Mathlib:
the RAM and constraint-order chunk layouts (`Widths.ramChunks`, `Widths.constraintChunks`),
`chunkOpening` (one chunk by `mleBool` over its restored entries, or over the complemented digits
for `mirrorFlip`), `openRamRa` (`claimSum` over the RAM chunks' `chunkTables`, the factorization
of `openBytecodeClaim`) and the dispatch `openChunks`. `Exec/Chunks.lean` proves each opening
equal to `specOpening` of its spec table.

In detail:

- `Widths.ramChunks`, `Widths.constraintChunks`: the `(start, width)` pairs of the RAM chunks and
  of all chunks in constraint order (bytecode, RAM, the two position chunks), Rust's
  `Layout::ram_ra` and `Layout::chunks` (`crates/binary-jolt-arith/src/layout.rs::ram_ra`,
  `crates/binary-jolt-arith/src/layout.rs::pos_ra`,
  `crates/binary-jolt-arith/src/layout.rs::chunks`), restated over `Nat` as
  `Widths.bytecodeChunks` is.
- `chunkOpening`: $\sum_j \mathrm{eq}(r,j)A_c(x,j)$ at `u = (x, r)`, with the chunk evaluation
  $A_c(x,j)=\sum_v \mathrm{eq}(x,v)\,e_{c,v}[j]$ of Rust's `points::chunk`
  (`crates/binary-jolt-verifier/src/points.rs::chunk`) computed by `mleBool` over the restored
  entries instead of the affine form. With `flip`, digit `v` reads the restored entry of the
  complemented digit $2^{k_c}-1-v$: the opening of the `mirrorFlip` table.
- `openRamRa`: $\sum_j \mathrm{eq}(r,j)\prod_c A_c(a^{(c)},j)$ at `u = (a, r)`, with $a^{(c)}$
  the coordinates of chunk `c`: `claimSum` over the RAM chunks' `chunkTables`, the chunk
  factorization `openBytecodeClaim` uses for the bytecode chunks.

No definition assumes that a chunk is one-hot: each sums over every digit whose restored entry is
one.
-/

namespace BinaryJoltQed.Exec

open Protocol

/-! ## Chunk layout -/

/-- The `(start, width)` pairs of the RAM chunks, least significant first: chunk `i` is placed
from column 81 first, before the bytecode chunks, as `Layout::from_widths` places them after the
`FIXED_COLUMNS` columns (`crates/binary-jolt-arith/src/layout.rs::from_widths`,
`crates/binary-jolt-arith/src/layout.rs::FIXED_COLUMNS`). Rust: `Layout::ram_ra`
(`crates/binary-jolt-arith/src/layout.rs::ram_ra`). -/
def Widths.ramChunks (w : Widths) : List (Nat × Nat) :=
  (List.range w.ram.length).map fun i => (startAtNat 81 (w.ram ++ w.bytecode) i, w.ram.getD i 0)

/-- The `(start, width)` pairs of the chunks in constraint order: bytecode, RAM, then the low
and high 3-bit position chunks at columns 66 and 73. Rust: `Layout::chunks`
(`crates/binary-jolt-arith/src/layout.rs::chunks`). -/
def Widths.constraintChunks (w : Widths) : List (Nat × Nat) :=
  w.bytecodeChunks ++ w.ramChunks ++ [(66, 3), (73, 3)]

/-! ## Openings -/

section Openings

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- The opening of the chunk `(s, w)` at `u = (x, r)` (`x` the low `w` coordinates):
$\sum_j \mathrm{eq}(r,j)\sum_v \mathrm{eq}(x,v)\,e_v[j]$ over the restored entries $e_v[j]$, or
with `flip` over the entries $e_{2^w-1-v}[j]$ of the complemented digits. `none` for a point of
the wrong length. -/
def chunkOpening (c : Committed) (logT s w : Nat) (flip : Bool) (u : Array α) : Option α :=
  if u.size = w + logT then
    let eX := eqTable (u.extract 0 w)
    let eR := eqTable (u.extract w u.size)
    let digit (v : Nat) : Nat := if flip then 2 ^ w - (v + 1) else v
    some (sumRange (2 ^ logT) fun j => eR[j]! * mleBool eX fun v => chunkBit c j s w (digit v))
  else none

/-- The opening of `ramRa` at `u = (a, r)` (`a` the low $a$ coordinates):
$\sum_j \mathrm{eq}(r,j)\prod_c A_c(a^{(c)},j)$, one `eq` table of $2^{k_c}$ entries per chunk and
one product per cycle. `none` for a point of the wrong length. -/
def openRamRa (inp : Inputs α) (u : Array α) : Option α :=
  let a := inp.widths.logKRam
  if u.size = a + inp.logT then
    some (claimSum inp.committed (eqTable (u.extract a u.size))
      (chunkTables u inp.widths.ramChunks 0) (2 ^ inp.logT))
  else none

/-- The openings of the chunk tables and of `ramRa` at a point `u`: `ramRaChunk i` and
`bytecodeRaChunk i` open RAM and bytecode chunk `i`, `mirrorChunk c` and `mirrorFlip c` open
certified chunk `c` in constraint order, the second at the complemented digit. `none` for a chunk index
past the layout, a point of the wrong length and every other id. -/
def openChunks (inp : Inputs α) (v : VirtualPolynomial) (u : Array α) : Option α :=
  let chunk (cs : List (Nat × Nat)) (i : Nat) (flip : Bool) : Option α :=
    match cs[i]? with
    | some p => chunkOpening inp.committed inp.logT p.1 p.2 flip u
    | none => none
  match v with
  | .ramRaChunk i => chunk inp.widths.ramChunks i false
  | .bytecodeRaChunk i => chunk inp.widths.bytecodeChunks i false
  | .mirrorChunk i =>
      if h : i < (certifiedIndices inp.widths.constraintChunks).length then
        chunk inp.widths.constraintChunks (certifiedIndices inp.widths.constraintChunks)[i].val false
      else none
  | .mirrorFlip i =>
      if h : i < (certifiedIndices inp.widths.constraintChunks).length then
        chunk inp.widths.constraintChunks (certifiedIndices inp.widths.constraintChunks)[i].val true
      else none
  | .ramRa => openRamRa inp u
  | _ => none

end Openings

end BinaryJoltQed.Exec
