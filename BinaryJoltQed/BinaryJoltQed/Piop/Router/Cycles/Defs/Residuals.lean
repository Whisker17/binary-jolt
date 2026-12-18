import BinaryJoltQed.Piop.Router.Cycles.Defs.Languages
import BinaryJoltQed.Piop.Router.Slots.Defs.Residuals
import BinaryJoltQed.Protocol.Mirror

/-!
# The deferred residuals that the router cycle Sum-check carries

Two kinds of deferred residual (`docs/arklib-model/obligations.md`, "Deferred residuals") pass
through batch `router.cycles`, which binds their cycle coordinates to $r_3$ and leaves every other
coordinate as it was.

* The protected-write residual
  $P(i, j) = \sum_k \mathrm{RamRa}[k, j]\,C[k]\,\mathrm{Store}[j]\,\mathrm{Inc}[i, j]$ of
  `Protocol.ProtectedStoresKeep`. Batch `router.slots` has already bound its bit coordinate to
  $p = x_{0:6}$, so before this batch it is the cycle table $j \mapsto \widetilde P(p, j)$.
* The batched mirror residual $Q_c$ of each chunk $c$ (`OneHotMirror.batchedResidual` of
  `Protocol.mirrorFamily`), a polynomial in the cycle coordinates and the chunk's digit
  coordinates. Batch `router.slots` has bound the digit coordinates of the two `Pos` chunks to
  $x_{6:9}$ and $x_{9:12}$. The digit coordinates of the RAM and bytecode chunks stay free until
  `memory.read` and `memory.bytecode` draw them.
  `crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror`

Each residual is a family of cycle tables in the shape of `ResidualsVanish`. The mirror family
takes a selection of chunks: a map from dense mirror indices to layout chunks. Rust uses the
certified chunks (`certifiedChunk`, from `Protocol.certifiedIndices`), which omit the one-bit
chunks: their affine digit zero makes them one-hot on every Boolean table, so their residuals
vanish identically (`OneBitMirrorResidualVanishes`). A mirror residual is indexed by a selected
chunk and by a monomial in the free digit coordinates: the table at cycle $j$ is the coefficient
of that monomial in $Q_c$ at the cycle $j$ and the bound digits. $Q_c$ has degree one in each
cycle coordinate, so the multilinear extension of that table at $r_3$ is the same coefficient of
$Q_c$ with its cycle coordinates at $r_3$ (`MirrorResidualsVanishAtIff`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`

## Main definitions

* `protectedWriteResidual`: $j \mapsto \widetilde P(x_{0:6}, j)$.
* `ConstraintChunk`, `chunkWidth`, `certifiedChunk`: the layout chunks, their widths, and the
  certified chunks in dense order.
* `posDigitOf`, `boundDigits`: which chunks are `Pos` chunks, and the substitution of their digit
  coordinates by coordinates of $x$.
* `mirrorAt`: $Q_c$ with its cycle coordinates at a point and the `Pos` digits bound.
* `MirrorIndex`, `mirrorResidual`: the mirror residuals of a selection of chunks as a family of
  cycle tables.
* `DeferredIndex`, `deferredResidual`, `certifiedDeferredResidual`: the protected-write and mirror
  residuals together, and their instance at the certified chunks.

## Main statements

None. The statements are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles

open MvPolynomial
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable (admitted : Admitted)

/-- The protected-write residual with its bit coordinate bound to $p = x_{0:6}$, as a cycle table:
$j \mapsto \sum_{i < 64} \mathrm{eq}(x_{0:6}, i)\,P(i, j)$, where $P$ is the same
`Slots.protectedWriteTable` that the router slot batch uses. -/
def protectedWriteResidual (slotPoint : Fin 17 → F128) (witness : BitTable admitted) :
    Fin (2 ^ admitted.logT) → F128 :=
  fun j => EvalContext.mleAt (EvalContext.slice slotPoint 0 6) fun i =>
    Slots.protectedWriteTable admitted witness i j

/-- A chunk of the constraint layout (`Layout.constraintChunks`). -/
abbrev ConstraintChunk := Fin (Layout.constraintChunks admitted.widths).length

/-- The number of digit coordinates of chunk `c`. -/
abbrev chunkWidth (c : ConstraintChunk admitted) : ℕ :=
  ((Layout.constraintChunks admitted.widths)[c]).2

/-- The certified chunk at dense mirror index `i`: the chunks of width other than one, in layout
order (`Protocol.certifiedIndices`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared` -/
def certifiedChunk (i : Fin (certifiedIndices (Layout.constraintChunks admitted.widths)).length) :
    ConstraintChunk admitted :=
  (certifiedIndices (Layout.constraintChunks admitted.widths))[i]

/-- The position digit that chunk `c` stores, if it is one of the two `Pos` chunks
(`Layout.posChunkStart`). -/
def posDigitOf (c : ConstraintChunk admitted) : Option (Fin 2) :=
  if ((Layout.constraintChunks admitted.widths)[c]).1 = Layout.posChunkStart 0 then some 0
  else if ((Layout.constraintChunks admitted.widths)[c]).1 = Layout.posChunkStart 1 then some 1
  else none

/-- The substitution of the digit coordinates of chunk `c` after `router.slots`: digit `i` of
$\mathrm{Pos}_d$ becomes the constant $x_{6 + 3d + i}$, and the digits of the other chunks stay
variables. -/
-- CHECK: this assumes that digit `i` of $\mathrm{Pos}_d$ is coordinate $6 + 3d + i$ of $x$, the
-- coordinate that `positionFactor` reads for it, as `Tables.posTable` and `Tables.mirrorChunk`
-- index the same restored entries.
def boundDigits (slotPoint : Fin 17 → F128)
    (c : ConstraintChunk admitted) :
    Fin (chunkWidth admitted c) → MvPolynomial (Fin (chunkWidth admitted c)) F128 :=
  match posDigitOf admitted c with
  | some digit => fun i => C (EvalContext.coord slotPoint (6 + 3 * digit.val + i.val))
  | none => X

/-- The batched mirror residual $Q_c$ of chunk `c` with its cycle coordinates at `cyclePoint` and
the `Pos` digits bound to $x$, as a polynomial in the digit coordinates of the chunk. -/
def mirrorAt (slotPoint : Fin 17 → F128) (witness : BitTable admitted)
    (c : ConstraintChunk admitted)
    (cyclePoint : Fin admitted.logT → F128) : MvPolynomial (Fin (chunkWidth admitted c)) F128 :=
  bind₁ (Sum.elim (fun i => C (cyclePoint i)) (boundDigits admitted slotPoint c))
    (OneHotMirror.batchedResidual (mirrorFamily admitted.widths (fieldTable witness) c))

variable {admitted}

/-- The index of a mirror residual table for the selection `select` of chunks: a dense index `i`
and a monomial in the digit coordinates of chunk `select i`. -/
abbrev MirrorIndex {n : ℕ} (select : Fin n → ConstraintChunk admitted) :=
  (i : Fin n) × (Fin (chunkWidth admitted (select i)) →₀ ℕ)

/-- The mirror residuals of the selected chunks as cycle tables: at index $(i, m)$ and cycle $j$,
the coefficient of the monomial $m$ in $Q_c$ for $c$ = `select i` at the cycle $j$ with the `Pos`
digits bound to $x$. With `select = id` it is every chunk. -/
def mirrorResidual {n : ℕ} (select : Fin n → ConstraintChunk admitted)
    (index : MirrorIndex select) (slotPoint : Fin 17 → F128)
    (witness : BitTable admitted) : Fin (2 ^ admitted.logT) → F128 :=
  fun j => (mirrorAt admitted slotPoint witness (select index.1) (Protocol.bits j)).coeff index.2

/-- The index of a deferred residual table: the protected-write residual, or a mirror table of a
selected chunk. -/
abbrev DeferredIndex {n : ℕ} (select : Fin n → ConstraintChunk admitted) :=
  Unit ⊕ MirrorIndex select

/-- The deferred residuals that batch `router.cycles` carries for the selection `select` of
mirror chunks: the protected-write residual and the mirror residual tables. -/
def deferredResidual {n : ℕ} (select : Fin n → ConstraintChunk admitted) :
    DeferredIndex select → (Fin 17 → F128) → BitTable admitted → Fin (2 ^ admitted.logT) → F128
  | .inl _ => protectedWriteResidual admitted
  | .inr index => mirrorResidual select index

variable (admitted) in
/-- The deferred residuals of the Rust verifier: the protected-write residual and the mirror
residuals of the certified chunks. -/
abbrev certifiedDeferredResidual :=
  deferredResidual (admitted := admitted) (certifiedChunk admitted)

end BinaryJoltQed.Piop.Router.Cycles
