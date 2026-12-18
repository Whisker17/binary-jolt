import BinaryJoltQed.Piop.Reduce.Cycles.Defs.MirrorSet
import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Table

/-!
# The four native members of the final cycle reduction

The final cycle reduction (batch 5b) has four native Sum-check members over the
$t$ cycle variables, in this order:
1. **bytecode read cycle**: $\left(\sum_w h_w\, \omega_w(j)\right) \prod_c \mathrm{BcChunk}_c(u_c, j)$,
   with the five bytecode folds $h_w$ and the cycle weights $\omega_w$: $\mathrm{eq}(r_3, j)$,
   $\mathrm{eq}(r_4, j)$, $\mathrm{eq}(r_5, j)$, $\mathrm{eq}(0, j)$ and $\mathrm{next}(r_3, j)$;
2. **RAM address product**: $(\gamma_0\, \mathrm{eq}(r_4, j) + \gamma_1\, \mathrm{eq}(r_5, j))
   \prod_c \mathrm{RamChunk}_c(u_c, j)$;
3. **bits reduction**: $\sum_y w_y(j)\, \mathrm{Bits}(y, j)$, where the column weight $w_y$
   combines five column functionals with the coefficients $\delta$ and the cycle weights
   $\mathrm{eq}(r_3, j)$, $\mathrm{eq}(r_5, j)$, plus the added column claims of mask 3 with the
   coefficients $\kappa$;
4. **chunk mirror**: $\mathrm{eq}(r_3, j) \sum_{k} \mu_k\, \mathrm{Chunk}_{c_k}(u_{c_k}, j)\,
   \mathrm{Flip}_{c_k}(u_{c_k}, j)$ over the chunks $c_k$ of the mirror set.

Here $u_c$ is the digit point of chunk $c$, drawn by earlier stages. Each factor is the
multilinear extension in the cycle variables of a *cycle factor* (`CycleFactor`), which has two
readings: a cycle table computed from the rows of the trace (`CycleFactor.table`), and the value
at the final point $r_6$ computed from the column values $C$ that the prover sends
(`CycleFactor.valueAt`). The terminal check evaluates every member with the second reading. Rows
have `width` columns: 256 on RV64I, the $W_T$ trace columns under mask 3.

## Main definitions

* `StageInput`: the RV64I input of the stage, the record `Verifier.Stages.Reduce.Cycles.In`.
* `chunkValueAt`, `flippedChunkValueAt`: the extension of a chunk's digit vector at a digit point.
* `CycleFactor`, `FactorTerm`: the factors and terms, with their tables, polynomials and values.
* `AddedColumnClaim`: a column functional that mask 3 adds to the bits-reduction member.
* `bytecodeReadCycleTerms`, `ramRaProductTerms`, `bitsReductionTerms`, `addedClaimTerms`,
  `chunkMirrorTerms`: the terms of the members.
* `termsPolynomial`, `termsValueAt`: a list of terms as a polynomial and at the final point.

## Main statements

None. `Statements.lean` bounds the degrees of the members (`ReduceCyclesSummandsWithinDegree`).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The RV64I input of the final cycle reduction: the eight input claims, the points of the
earlier stages ($x$, $r_3$, $r_4$, $r_5$, $a_{\rm ram}$, $a_{\rm bc}$) and the five bytecode
folds. This is the input record of the executable stage `Verifier.Stages.Reduce.Cycles.run`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
abbrev StageInput (admitted : Admitted) := Verifier.Stages.Reduce.Cycles.In admitted

/-- A vector of field elements as a point, coordinate $0$ first. -/
def pointOf {n : ℕ} (vector : Vector F128 n) : Fin n → F128 :=
  fun i => vector[i]

/-! ## Chunk values -/

/-- The extension $A_c(u)$ of the digit vector of chunk `c` at the digit point `u`, read from one
row of 256 column values `row`: $\sum_v \mathrm{eq}(u, v)\, e_{c,v}$, where $e_{c,v}$ is the
restored digit entry (`Tables.mirrorChunk`): the stored column for $v \ge 1$, and one plus the sum
of the stored columns for $v = 0$. With `row` the committed row of a cycle $j$, this is
$\mathrm{Chunk}_c(u, j)$. With `row` the column values at $r_6$, it is the chunk opening that the
verifier projects (`Verifier.Stages.Reduce.chunkPair`).
`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` -/
def chunkValueAt (widths : Layout.ChunkWidths) (row : Fin 256 → F128)
    (c : Fin (Layout.constraintChunks widths).length) (u : Fin (digitWidth widths c) → F128) :
    F128 :=
  ∑ v : Fin (2 ^ digitWidth widths c),
    Protocol.eq u (Protocol.bits v) * Tables.mirrorChunk widths (fun _ : Fin 1 => row) c v 0

/-- The extension of the complemented digit vector of chunk `c` at the digit point `u`:
$\sum_v \mathrm{eq}(u, v)\, e_{c,\bar v}$, which is $A_c(1 + u)$ (`Tables.mirrorFlip`).
`crates/binary-jolt-verifier/src/claims/chunk_mirror.rs::ChunkMirrorSymbolic` -/
def flippedChunkValueAt (widths : Layout.ChunkWidths) (row : Fin 256 → F128)
    (c : Fin (Layout.constraintChunks widths).length) (u : Fin (digitWidth widths c) → F128) :
    F128 :=
  ∑ v : Fin (2 ^ digitWidth widths c),
    Protocol.eq u (Protocol.bits v) * Tables.mirrorFlip widths (fun _ : Fin 1 => row) c v 0

/-! ## Factors -/

/-- A factor of a member term, as a function of the cycle, over rows of `width` columns. -/
inductive CycleFactor (admitted : Admitted) (width : ℕ) where
  /-- The equality weight $\mathrm{eq}(p, j)$ at the point $p$. -/
  | equality (point : Fin admitted.logT → F128)
  /-- The successor weight $\mathrm{next}(p, j)$, which is $[j = p + 1]$ on Boolean $p$. -/
  | successor (point : Fin admitted.logT → F128)
  /-- The trace column $\mathrm{Bits}(y, j)$. -/
  | column (y : Fin width)
  /-- The digit-vector extension $\mathrm{Chunk}_c(u, j)$ of chunk `c` at the digit point `u`. -/
  | chunk (c : Fin (Layout.constraintChunks admitted.widths).length)
      (digitPoint : Fin (digitWidth admitted.widths c) → F128)
  /-- The complemented extension $\mathrm{Flip}_c(u, j)$ of chunk `c` at the digit point `u`. -/
  | flippedChunk (c : Fin (Layout.constraintChunks admitted.widths).length)
      (digitPoint : Fin (digitWidth admitted.widths c) → F128)

/-- A factor as a cycle table of the trace rows `rows`: its value at each cycle $j$. Each table
is affine in the row of cycle $j$ or does not depend on it. The constraint chunks fit in the
first sheet by `Admitted.admissible`. -/
def CycleFactor.table {admitted : Admitted} {width : ℕ}
    (rows : Fin (2 ^ admitted.logT) → Fin width → F128) :
    CycleFactor admitted width → Fin (2 ^ admitted.logT) → F128
  | .equality point => fun j => Protocol.eq point (Protocol.bits j)
  | .successor point => fun j => Protocol.next point (Protocol.bits j)
  | .column y => fun j => rows j y
  | .chunk c u => fun j => chunkValueAt admitted.widths (sheetZero (rows j)) c u
  | .flippedChunk c u => fun j => flippedChunkValueAt admitted.widths (sheetZero (rows j)) c u

/-- A factor at the cycle point `r`, computed from the column values `C` that stand for
$\mathrm{Bits}(\cdot, r)$. On true column values this is the extension of `CycleFactor.table` at
`r`. Each table is affine in the row: the restored digit zero of a chunk is one plus the sum of
the stored digits, and the equality weights $\mathrm{eq}(r, j)$ sum to one over the cycles, so the
extension keeps the constant term.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def CycleFactor.valueAt {admitted : Admitted} {width : ℕ} (r : Fin admitted.logT → F128)
    (C : Fin width → F128) : CycleFactor admitted width → F128
  | .equality point => Protocol.eq point r
  | .successor point => Protocol.next point r
  | .column y => C y
  | .chunk c u => chunkValueAt admitted.widths (sheetZero C) c u
  | .flippedChunk c u => flippedChunkValueAt admitted.widths (sheetZero C) c u

/-- A member term: a coefficient and the list of factors that it multiplies. -/
abbrev FactorTerm (admitted : Admitted) (width : ℕ) := F128 × List (CycleFactor admitted width)

/-- The value of a term at the cycle point `r` from the column values `C`: the coefficient times
the product of the factor values. -/
def FactorTerm.valueAt {admitted : Admitted} {width : ℕ} (r : Fin admitted.logT → F128)
    (C : Fin width → F128) (term : FactorTerm admitted width) : F128 :=
  term.1 * (term.2.map (CycleFactor.valueAt r C)).prod

/-- A term as a polynomial in the cycle variables: the coefficient times the product of the
multilinear extensions of its factor tables. A term of $m$ factors has degree at most $m$ in each
variable. -/
def FactorTerm.polynomial {admitted : Admitted} {width : ℕ}
    (rows : Fin (2 ^ admitted.logT) → Fin width → F128) (term : FactorTerm admitted width) :
    MvPolynomial (Fin admitted.logT) F128 :=
  MvPolynomial.C term.1 * (term.2.map fun factor => cycleMle (factor.table rows)).prod

/-- A list of terms as a polynomial in the cycle variables: the sum of the term polynomials. -/
def termsPolynomial {admitted : Admitted} {width : ℕ}
    (rows : Fin (2 ^ admitted.logT) → Fin width → F128) (terms : List (FactorTerm admitted width)) :
    MvPolynomial (Fin admitted.logT) F128 :=
  (terms.map (FactorTerm.polynomial rows)).sum

/-- A list of terms at the final point `r`, from the column values `C`. -/
def termsValueAt {admitted : Admitted} {width : ℕ} (r : Fin admitted.logT → F128)
    (C : Fin width → F128) (terms : List (FactorTerm admitted width)) : F128 :=
  (terms.map (FactorTerm.valueAt r C)).sum

/-- The sum over all cycles $j$ of a list of terms, each factor read as a cycle table of the rows
`rows`: the Sum-check claim of the terms over the Boolean cube. -/
def termsSum {admitted : Admitted} {width : ℕ}
    (rows : Fin (2 ^ admitted.logT) → Fin width → F128) (terms : List (FactorTerm admitted width)) :
    F128 :=
  ∑ j : Fin (2 ^ admitted.logT),
    (terms.map fun term => term.1 * (term.2.map fun factor => factor.table rows j).prod).sum

/-! ## Chunk positions and digit points -/

/-- Program-index chunk `c` as a position in `Layout.constraintChunks`, which lists the
program-index chunks first. -/
def bytecodeChunk (widths : Layout.ChunkWidths) (c : Fin widths.bytecode.length) :
    Fin (Layout.constraintChunks widths).length :=
  ⟨c.val, by rw [Batches.length_constraintChunks]; omega⟩

/-- RAM-address chunk `c` as a position in `Layout.constraintChunks`, which lists the RAM-address
chunks after the program-index chunks. -/
def ramChunk (widths : Layout.ChunkWidths) (c : Fin widths.ram.length) :
    Fin (Layout.constraintChunks widths).length :=
  ⟨widths.bytecode.length + c.val, by rw [Batches.length_constraintChunks]; omega⟩

/-- The digit point $u_c$ of chunk `c`: the coordinates of $a_{\rm bc}$, $a_{\rm ram}$ or $x$ that
index the chunk's digits (`Verifier.Stages.Reduce.digitPoints`). Missing coordinates read as
zero; on an admitted layout there are none.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks` -/
def digitPoint {admitted : Admitted} (record : StageInput admitted)
    (c : Fin (Layout.constraintChunks admitted.widths).length) :
    Fin (digitWidth admitted.widths c) → F128 :=
  fun h => ((Verifier.Stages.Reduce.Cycles.digitPointsOf record).getD c.val []).getD h.val 0

/-! ## The members -/

variable {admitted : Admitted} {width : ℕ}

/-- The chunk factors $\mathrm{BcChunk}_c(u_c, j)$ of the bytecode read-cycle member. -/
def bytecodeChunkFactors (record : StageInput admitted) : List (CycleFactor admitted width) :=
  (List.finRange admitted.widths.bytecode.length).map fun c =>
    .chunk (bytecodeChunk admitted.widths c) (digitPoint record (bytecodeChunk admitted.widths c))

/-- The chunk factors $\mathrm{RamChunk}_c(u_c, j)$ of the RAM address-product member. -/
def ramChunkFactors (record : StageInput admitted) : List (CycleFactor admitted width) :=
  (List.finRange admitted.widths.ram.length).map fun c =>
    .chunk (ramChunk admitted.widths c) (digitPoint record (ramChunk admitted.widths c))

/-- **The bytecode read-cycle member**,
$\left(\sum_w h_w\, \omega_w(j)\right) \prod_c \mathrm{BcChunk}_c(u_c, j)$, as five terms, one per
fold $h_w$ with its cycle weight $\omega_w$: $\mathrm{eq}(r_3, j)$, $\mathrm{eq}(r_4, j)$,
$\mathrm{eq}(r_5, j)$, $\mathrm{eq}(0, j)$ and $\mathrm{next}(r_3, j)$ (`CycleWeight` order).
Its input claim is the address claim of `memory.bytecode`.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bytecode_read_cycle.rs::BytecodeReadCycle` -/
def bytecodeReadCycleTerms (record : StageInput admitted) : List (FactorTerm admitted width) :=
  let chunks := bytecodeChunkFactors record
  [(record.folds[0], .equality (pointOf record.r₃) :: chunks),
    (record.folds[1], .equality (pointOf record.r₄) :: chunks),
    (record.folds[2], .equality (pointOf record.r₅) :: chunks),
    (record.folds[3], .equality (fun _ => 0) :: chunks),
    (record.folds[4], .successor (pointOf record.r₃) :: chunks)]

/-- **The RAM address-product member**,
$(\gamma_0\, \mathrm{eq}(r_4, j) + \gamma_1\, \mathrm{eq}(r_5, j)) \prod_c \mathrm{RamChunk}_c(u_c, j)$.
Its input claim is $\gamma_0\, \mathrm{ram\_ra}_{\rm read} + \gamma_1\, \mathrm{ram\_ra}_{\rm val}$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/ram_ra_product.rs::RamRaProduct` -/
def ramRaProductTerms (record : StageInput admitted) (γ : Fin 2 → F128) :
    List (FactorTerm admitted width) :=
  let chunks := ramChunkFactors record
  [(γ 0, .equality (pointOf record.r₄) :: chunks), (γ 1, .equality (pointOf record.r₅) :: chunks)]

/-- The end of the Variant columns in the committed row of the admitted layout. -/
def variantEnd (admitted : Admitted) : ℕ :=
  (Exec.Widths.ofChunkWidths admitted.widths).variantEnd

/-- The weight of column `y` in the bits-reduction member with coefficients `δ` and cycle factors
$e_3$, $e_5$ (`Verifier.Stages.Reduce.columnWeight`). It is linear in $(e_3, e_5)$, and zero on
the columns that no native functional reads.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
def bitsColumnWeight (record : StageInput admitted) (δ : Fin 5 → F128) (e₃ e₅ : F128) (y : ℕ) :
    F128 :=
  Verifier.Stages.Reduce.columnWeight record.x.toArray (variantEnd admitted) (Vector.ofFn δ) e₃ e₅ y

/-- **The bits-reduction member** $\sum_y w_y(j)\, \mathrm{Bits}(y, j)$ over the `width` trace
columns, with $w_y(j) = A_y\, \mathrm{eq}(r_3, j) + B_y\, \mathrm{eq}(r_5, j)$, where $A_y$ and
$B_y$ are the column weights at $(e_3, e_5) = (1, 0)$ and $(0, 1)$ (`bitsColumnWeight`). It
combines five column functionals with $\delta$: `VariantBits`, $\mathrm{Pos}_0$, $\mathrm{Pos}_1$
and `ShouldBranch` at $r_3$, and `Inc` at $r_5$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
def bitsReductionTerms (record : StageInput admitted) (δ : Fin 5 → F128) :
    List (FactorTerm admitted width) :=
  (List.finRange width).flatMap fun y =>
    [(bitsColumnWeight record δ 1 0 y.val, [.equality (pointOf record.r₃), .column y]),
      (bitsColumnWeight record δ 0 1 y.val, [.equality (pointOf record.r₅), .column y])]

/-- The input claim of the bits-reduction member: the five column claims combined with $\delta$,
plus the digit-zero corrections $\delta_1\, \mathrm{eq}(x_{6..9}, 0) + \delta_2\,
\mathrm{eq}(x_{9..12}, 0)$ of the two position chunks, whose digit zero is affine in the stored
digits.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
def bitsReductionInput (record : StageInput admitted) (δ : Fin 5 → F128) : F128 :=
  let x := record.x.toArray
  let claims := record.claims
  δ 0 * claims.variantBits + δ 1 * claims.posRa0 + δ 2 * claims.posRa1 +
    δ 3 * claims.shouldBranch + δ 4 * claims.inc +
    δ 1 * Exec.eqIndex (Exec.slicePt x 6 3) 0 + δ 2 * Exec.eqIndex (Exec.slicePt x 9 3) 0

/-- **A column functional that mask 3 adds to the bits-reduction member**: the Inc link, the
bridge functional or the straddle functional, in this order. It claims
$\sum_j \mathrm{eq}(r_3, j) \sum_y w_y\, \mathrm{Bits}(y, j) = $ `value` over the `width` trace
columns. All three use the cycle weight $\mathrm{eq}(r_3, j)$ (`BitsReduction::column_weights`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction`,
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream` -/
structure AddedColumnClaim (width : ℕ) where
  /-- The weight $w_y$ of each trace column. -/
  columnWeight : Fin width → F128
  /-- The claimed value. -/
  value : F128

/-- The terms of the added column claims, each scaled by its coefficient $\kappa_i$: for each
claim and each column $y$, the term $\kappa_i w_y\, \mathrm{eq}(r_3, j)\, \mathrm{Bits}(y, j)$. -/
def addedClaimTerms {count : ℕ} (record : StageInput admitted)
    (added : Fin count → AddedColumnClaim width) (κ : Fin count → F128) :
    List (FactorTerm admitted width) :=
  (List.finRange count).flatMap fun i => (List.finRange width).map fun y =>
    (κ i * (added i).columnWeight y, [.equality (pointOf record.r₃), .column y])

/-- **The chunk-mirror member**
$\mathrm{eq}(r_3, j) \sum_k \mu_k\, \mathrm{Chunk}_{c_k}(u_{c_k}, j)\, \mathrm{Flip}_{c_k}(u_{c_k}, j)$
over the chunks $c_k$ = `mirrorIndex M k` of the mirror set, one term of three factors per chunk.
Its input claim is $\sum_k \mu_k \prod_h u_{c_k,h}(1 + u_{c_k,h})$ (`mirrorTarget`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror` -/
def chunkMirrorTerms (M : MirrorSet admitted.widths) (record : StageInput admitted)
    (μ : Fin M.chunks.card → F128) : List (FactorTerm admitted width) :=
  (List.finRange M.chunks.card).map fun k =>
    (μ k, [.equality (pointOf record.r₃),
      .chunk (mirrorIndex M k) (digitPoint record (mirrorIndex M k)),
      .flippedChunk (mirrorIndex M k) (digitPoint record (mirrorIndex M k))])

end BinaryJoltQed.Piop.Reduce.Cycles
