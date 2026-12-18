import BinaryJoltQed.Verifier.Stages.Reduce.Chunks

/-!
# The derived terms of `reduce.cycles`

The values that batch `reduce.cycles`
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks`)
computes from the points and draws, beside the chunk openings of `Reduce/Chunks.lean`, and their
equality with the spec's derived values (`Protocol/Catalogue/Semantics.lean`) under hypotheses on
the points alone. Rust paths below are under `crates/binary-jolt-verifier/src/`.

- `columnWeight`: the column weight $w_y$ of `bits_reduction` with the two cycle factors
  $e_3 = \mathrm{eq}(r_3, r_6)$ and $e_5 = \mathrm{eq}(r_5, r_6)$ as arguments, as Rust computes
  them once (`stages/reduce/cycles/bits_reduction.rs::BitsReduction::column_weights`).
  `columnWeight_eq_exec` proves it equal to `Exec.bitsColumnWeight`, which recomputes $e_3$ for
  every column and $e_5$ for the columns $y < 64$, and `columnWeight_eq` to
  `EvalContext.bitsColumnWeight`;
- `mirrorInput`: the input claim of `chunk_mirror`, $\sum_c \mu_c \prod_h m_{c,h}(1 + m_{c,h})$
  over the digit points (`stages/reduce/cycles/chunk_mirror.rs::ChunkMirror::mirror_input`), and
  `mirrorInput_eq`;
- `digitPoints_eq`: the digit points of `Reduce/Chunks.lean` are `Exec.mirrorPoints`.

The Exec layer proves the same equalities under `Exec.Inputs.Represents` (`bitsColumnWeight_eq`,
`mirrorInput_represents`, `Exec/Derived.lean`), which needs a whole executable input. The stage
has only its points, so the lemmas here assume only the fields their proofs read.
-/

namespace BinaryJoltQed.Verifier.Stages.Reduce

open BinaryJoltQed.Protocol BinaryJoltQed.Exec BinaryJoltQed.Verifier.Transcript

/-- A vector whose list is `List.ofFn f` is `Array.ofFn f`, whatever the two lengths are. -/
theorem toArray_eq_ofFn {n m : Nat} {f : Fin n → F128} {v : Vector F128 m}
    (h : List.ofFn f = v.toList) : v.toArray = Array.ofFn f := by
  rw [← List.toArray_ofFn, h, Vector.toArray_toList]

/-! ## The column weights -/

/-- The column weight $w_y$ at the slot point `x`, with the Variant columns ending at
`variantEnd`, the draws `δ` in field order (Variant, `Pos₀`, `Pos₁`, ShouldBranch, Inc) and the
cycle factors $e_3$, $e_5$: at most five `eqIndex` calls over at most ten coordinates and ten
products. -/
def columnWeight (x : Array F128) (variantEnd : Nat) (δ : Vector F128 5) (e₃ e₅ : F128)
    (y : Nat) : F128 :=
  let pos (d : Nat) (δd : F128) : F128 :=
    let s := 66 + 7 * d
    if s ≤ y ∧ y < s + 7 then
      δd * e₃ *
        (eqIndex (slicePt x (6 + 3 * d) 3) (y + 1 - s) + eqIndex (slicePt x (6 + 3 * d) 3) 0)
    else 0
  (if y < variantEnd then δ[0] * e₃ * eqIndex (slicePt x 0 10) (512 + y) else 0) +
    pos 0 δ[1] + pos 1 δ[2] +
    (if y = 64 then δ[3] * e₃ else 0) +
    (if y < 64 then δ[4] * e₅ * eqIndex (slicePt x 0 6) y else 0)

/-- `columnWeight` with the cycle factors of an executable input is `Exec.bitsColumnWeight`. -/
theorem columnWeight_eq_exec (inp : Exec.Inputs F128) (δ : Vector F128 5)
    (hδ : δ = #v[inp.points.δ .variantBits, inp.points.δ .posRa0, inp.points.δ .posRa1,
      inp.points.δ .shouldBranch, inp.points.δ .inc]) (y : Nat) :
    columnWeight inp.points.x inp.widths.variantEnd δ (eqPts inp.points.r₃ inp.points.r₆)
        (eqPts inp.points.r₅ inp.points.r₆) y = Exec.bitsColumnWeight inp y := by
  subst hδ
  rfl

/-- `columnWeight` at the points of `ctx` is `EvalContext.bitsColumnWeight`. -/
theorem columnWeight_eq (ctx : EvalContext F128) (δ : Vector F128 5)
    (hδ : δ = #v[ctx.δ .variantBits, ctx.δ .posRa0, ctx.δ .posRa1, ctx.δ .shouldBranch,
      ctx.δ .inc]) (y : Nat) :
    columnWeight (Array.ofFn ctx.x) (Widths.ofChunkWidths ctx.widths).variantEnd δ
        (eq ctx.r₃ ctx.r₆) (eq ctx.r₅ ctx.r₆) y = ctx.bitsColumnWeight y := by
  subst hδ
  unfold columnWeight EvalContext.bitsColumnWeight
  simp only [Widths.variantEnd_eq, Widths.toChunkWidths_ofChunkWidths, slicePt_ofFn,
    eqIndex_ofFn]
  rfl

/-- The omitted-zero weight $z_d = \mathrm{eq}(p_d, 0)$ at the points of `ctx`. -/
theorem posZero_eq (ctx : EvalContext F128) (d : Fin 2) :
    eqIndex (slicePt (Array.ofFn ctx.x) (6 + 3 * d.val) 3) 0 =
      EvalContext.eqAt (ctx.posPoint d) 0 := by
  rw [slicePt_ofFn, eqIndex_ofFn]
  rfl

/-! ## The mirror input -/

/-- The mirror input over the digit points `pts` with the weights `μ`: two products per
coordinate and one per chunk. -/
def mirrorInput (pts : List (List F128)) (μ : Array F128) : F128 :=
  (pts.zipIdx.map fun (u, c) => μ.getD c 0 * (u.map fun a => a * (1 + a)).prod).sum

/-- The digit points at the points of `ctx` are `Exec.mirrorPoints`. -/
theorem digitPoints_eq (ctx : EvalContext F128) :
    digitPoints ctx.widths (Array.ofFn ctx.aBc) (Array.ofFn ctx.aRam) (Array.ofFn ctx.x) =
      mirrorPoints ctx := by
  simp only [digitPoints, mirrorPoints, chunkPointsAt_ofFn, slicePt_ofFn, Array.toList_ofFn]
  rfl

theorem length_mirrorPoints (ctx : EvalContext F128) :
    (mirrorPoints ctx).length = (Layout.constraintChunks ctx.widths).length := by
  rw [← List.length_map (f := List.length), map_length_mirrorPoints, List.length_map]

/-- The mirror input at the digit points of `ctx`, with weights that agree with `ctx.μ` on every
chunk, is `EvalContext.mirrorInput`. -/
theorem mirrorInput_eq (ctx : EvalContext F128) (μ : Array F128)
    (hμ : ∀ c < (certifiedIndices (Layout.constraintChunks ctx.widths)).length, μ.getD c 0 = ctx.μ c) :
    mirrorInput (certifiedPoints (Layout.constraintChunks ctx.widths) (mirrorPoints ctx)) μ = ctx.mirrorInput := by
  rw [Exec.mirrorInput_eq, mirrorInput]
  refine congrArg List.sum (List.map_congr_left fun ⟨u, c⟩ hm => ?_)
  have hc := List.snd_lt_of_mem_zipIdx hm
  simp only [certifiedPoints, List.length_map] at hc
  simp only [hμ c (by simpa using hc)]

end BinaryJoltQed.Verifier.Stages.Reduce
