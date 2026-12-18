import BinaryJoltQed.Verifier.Stages.Reduce.Cycles

/-!
# The mirrored chunks of the final cycle reduction

The final cycle reduction (batch 5b, the Lean stage `Verifier.Stages.Reduce.Cycles`)
tests that the restored digit vectors of the address chunks are one-hot. It runs the mirror test
(`OneHotMirror.mirror_iff`) on a set `M` of chunks. A chunk outside `M` must have a one-bit
digit: such a chunk is one-hot as soon as the committed bits are Boolean, with no test.

The chunks are listed in the constraint order of `Layout.constraintChunks`: the program-index
chunks, the RAM-address chunks, then the two position chunks. The protocol numbers the chunks of
`M` densely, in this order (`mirrorIndex`): index `k` names the `k`-th chunk of `M`. The mirror
coefficients $\mu$ and the opening claims of the mirror member use these dense indices.

## Main definitions

* `digitWidth`, `chunkStartColumn`: the number of digit bits of a chunk and the column of its
  first stored digit.
* `MirrorSet`: a set of chunks such that every chunk outside it has a one-bit digit.
* `mirrorIndex`: the dense numbering of a mirror set, in layout order.
* `certifiedMirrorSet`: the chunks whose digit has more than one bit, the set that the Rust
  verifier tests.

## Main statements

None. `Statements.lean` states that `certifiedMirrorSet` lists the chunks of
`Protocol.certifiedIndices` (`CertifiedMirrorIndexEq`) and the one-hot lemma for one-bit chunks
(`OneBitChunkOneHot`).
-/

namespace BinaryJoltQed.Piop.Reduce.Cycles

open BinaryJoltQed.Protocol

/-- The number of digit bits of chunk `c` in the constraint order. A chunk of `k` bits stores the
digits $1, \dots, 2^k - 1$ in consecutive columns, and its digit $0$ is affine in the others.
`crates/binary-jolt-arith/src/layout.rs::chunks` -/
abbrev digitWidth (widths : Layout.ChunkWidths) (c : Fin (Layout.constraintChunks widths).length) :
    ℕ :=
  ((Layout.constraintChunks widths)[c]).2

/-- The column that holds digit $1$ of chunk `c` in the constraint order. Digit $v \ge 1$ sits at
column `chunkStartColumn widths c + v - 1`.
`crates/binary-jolt-arith/src/layout.rs::chunks` -/
abbrev chunkStartColumn (widths : Layout.ChunkWidths)
    (c : Fin (Layout.constraintChunks widths).length) : ℕ :=
  ((Layout.constraintChunks widths)[c]).1

/-- A set of chunks on which the final cycle reduction runs the mirror test. Every chunk outside
the set has a one-bit digit, so Boolean committed bits already make it one-hot. -/
structure MirrorSet (widths : Layout.ChunkWidths) where
  /-- The chunks that the mirror member tests, as positions in `Layout.constraintChunks`. -/
  chunks : Finset (Fin (Layout.constraintChunks widths).length)
  /-- Every chunk outside `chunks` has a one-bit digit. -/
  digitWidth_eq_one_of_not_mem : ∀ c, c ∉ chunks → digitWidth widths c = 1

/-- The dense numbering of the chunks of a mirror set, in layout order: `mirrorIndex M k` is the
`k`-th chunk of `M`. The mirror coefficient $\mu_k$ and the opening claims of the mirror member
with index `k` belong to this chunk.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror` -/
def mirrorIndex {widths : Layout.ChunkWidths} (M : MirrorSet widths) :
    Fin M.chunks.card → Fin (Layout.constraintChunks widths).length :=
  M.chunks.orderEmbOfFin rfl

-- Rust and `Verifier/Stages/Reduce/Cycles.lean` both use the certified chunks
-- (`certifiedIndices`, with one coefficient per certified chunk).
/-- The chunks whose digit has more than one bit. The Rust verifier draws a mirror coefficient
exactly for these chunks (`Protocol.certifiedIndices`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror` -/
def certifiedMirrorSet (widths : Layout.ChunkWidths) : MirrorSet widths where
  chunks := Finset.univ.filter fun c => digitWidth widths c ≠ 1
  digitWidth_eq_one_of_not_mem c hc := by simpa using hc

end BinaryJoltQed.Piop.Reduce.Cycles
