import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Language
import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# Mirror residuals of the bytecode chunks

Batch `reduce.cycles` checks that each bytecode chunk is one-hot through its batched mirror
residual (`OneHotMirror.batchedResidual` of `Protocol.mirrorFamily`). It tests the residual with
the cycle coordinates at $r_3$ and the digit coordinates at the chunk's slice of the address
point $a_{\mathrm{bc}}$ that this batch draws
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::new_shared`,
which takes `a_bc[offset..offset + width]`). So this batch carries the residual: if it vanishes
as a polynomial in the digit coordinates before the batch, it vanishes at $a_{\mathrm{bc}}$
after it.

## Main definitions

* `MirroredBytecodeChunk`: the bytecode chunks that the mirror test covers.
* `chunkOffset`, `addressCoordinate`: where a chunk's digit coordinates sit in $a_{\mathrm{bc}}$.
* `mirrorResidualAtCycle`, `mirrorResidualAt`: the residual with the cycle coordinates at $r_3$,
  and its value with the digit coordinates at the slice of $a_{\mathrm{bc}}$.
* `BytecodeMirrorsVanish`, `BytecodeMirrorsVanishAt`: every covered residual vanishes.
* `mirrorInputLanguage`, `mirrorOutputLanguage` and their relations: the languages of `protocol`
  strengthened by the residuals.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open MvPolynomial Interactive Interaction
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The chunk `c` of `Layout.constraintChunks` is a bytecode chunk that the mirror test covers:
it comes before the RAM chunks, and its width is not one (a one-bit chunk with an affine digit
zero is one-hot by construction).
`crates/binary-jolt-arith/src/layout.rs::Layout::certified_chunks` and
`crates/binary-jolt-arith/src/mirror.rs::DigitZero::needs_mirror` -/
def MirroredBytecodeChunk (widths : Layout.ChunkWidths)
    (c : Fin (Layout.constraintChunks widths).length) : Prop :=
  c.val < widths.bytecode.length ∧ ((Layout.constraintChunks widths)[c]).2 ≠ 1

/-- The offset of chunk `c`'s digit coordinates in the address point: the total width of the
chunks before it. For a bytecode chunk this is its position in $a_{\mathrm{bc}}$.
`crates/binary-jolt-arith/src/layout.rs::Layout::certified_chunks` -/
def chunkOffset (widths : Layout.ChunkWidths)
    (c : Fin (Layout.constraintChunks widths).length) : ℕ :=
  (((Layout.constraintChunks widths).take c.val).map Prod.snd).sum

/-- Coordinate `n` of the address point `aBc`, zero past its end. For a covered chunk,
`chunkOffset` plus the digit index is always below $b$. -/
def addressCoordinate {admitted : Admitted} (aBc : Fin admitted.logKBytecode → F128) (n : ℕ) :
    F128 :=
  if h : n < admitted.logKBytecode then aBc ⟨n, h⟩ else 0

/-- The batched mirror residual of chunk `c` (`OneHotMirror.batchedResidual` of
`Protocol.mirrorFamily`) with its cycle coordinates fixed to `r₃`: a polynomial in the chunk's
digit coordinates. -/
def mirrorResidualAtCycle (admitted : Admitted) (bits : BitTable admitted)
    (c : Fin (Layout.constraintChunks admitted.widths).length) (r₃ : Fin admitted.logT → F128) :
    MvPolynomial (Fin ((Layout.constraintChunks admitted.widths)[c]).2) F128 :=
  aeval (Sum.elim (fun i => C (r₃ i)) X)
    (OneHotMirror.batchedResidual (mirrorFamily admitted.widths (fieldTable bits) c))

/-- The batched mirror residual of chunk `c` at the cycle point `r₃` and, for the digit
coordinates, the slice of `aBc` from `chunkOffset`. -/
def mirrorResidualAt (admitted : Admitted) (bits : BitTable admitted)
    (c : Fin (Layout.constraintChunks admitted.widths).length) (r₃ : Fin admitted.logT → F128)
    (aBc : Fin admitted.logKBytecode → F128) : F128 :=
  eval (Sum.elim r₃ fun h => addressCoordinate aBc (chunkOffset admitted.widths c + h.val))
    (OneHotMirror.batchedResidual (mirrorFamily admitted.widths (fieldTable bits) c))

/-- Every covered bytecode chunk's residual, with the cycle coordinates at `r₃`, is the zero
polynomial in its digit coordinates. -/
def BytecodeMirrorsVanish (admitted : Admitted) (bits : BitTable admitted)
    (r₃ : Fin admitted.logT → F128) : Prop :=
  ∀ c, MirroredBytecodeChunk admitted.widths c → mirrorResidualAtCycle admitted bits c r₃ = 0

/-- Every covered bytecode chunk's residual vanishes at `r₃` and the chunk's slice of `aBc`. -/
def BytecodeMirrorsVanishAt (admitted : Admitted) (bits : BitTable admitted)
    (r₃ : Fin admitted.logT → F128) (aBc : Fin admitted.logKBytecode → F128) : Prop :=
  ∀ c, MirroredBytecodeChunk admitted.widths c → mirrorResidualAt admitted bits c r₃ aBc = 0

/-- `inputLanguage` strengthened by the mirror residuals: the covered residuals vanish at the
input's $r_3$ as polynomials in the digit coordinates. -/
def mirrorInputLanguage (admitted : Admitted) :
    Set (InputStatement admitted × (bitsOracle admitted).Data) :=
  {input | input ∈ inputLanguage admitted ∧
    BytecodeMirrorsVanish admitted input.2 input.1.points.r₃}

/-- `outputLanguage` strengthened by the mirror residuals: the covered residuals vanish at the
output's $r_3$ and address point. -/
def mirrorOutputLanguage (admitted : Admitted) :
    Set (OutputStatement admitted × (bitsOracle admitted).Data) :=
  {output | output ∈ outputLanguage admitted ∧
    BytecodeMirrorsVanishAt admitted output.2 output.1.points.r₃ output.1.aBc}

/-- `mirrorInputLanguage` as a relation with an empty witness. -/
def mirrorInputRelation (admitted : Admitted) :
    Set ((InputStatement admitted × (bitsOracle admitted).Data) × Unit) :=
  {input | input.1 ∈ mirrorInputLanguage admitted}

/-- `mirrorOutputLanguage` as a relation with an empty witness. -/
def mirrorOutputRelation (admitted : Admitted) :
    Set (OracleVerifier.Output (OutputStatement admitted) (bitsOracle admitted) × Unit) :=
  {output | output.1 ∈ mirrorOutputLanguage admitted}

end BinaryJoltQed.Piop.Memory.Bytecode
