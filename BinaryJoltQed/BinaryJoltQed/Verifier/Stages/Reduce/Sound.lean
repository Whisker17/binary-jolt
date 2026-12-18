import BinaryJoltQed.Verifier.Stages.Reduce.Cycles

/-!
# The theorems of the `reduce/cycles` stage

`run_sound` is the stage theorem of `docs/executable-layer/verifier.md` ("The theorem") for the
four members of batch `reduce.cycles` (`Batches.reduceCycles`, `members_reduceCycles`). Every
member spans the batch, so every scale is the empty product and every member's slice of the batch
point is the whole point.

`run_chunks` links the chunk openings of an accepting run to the spec. The output's chunk values
are `Reduce.projections` of the message's column values (`run_replay`). If every column value is
the spec's opening of its column at $r_6$, every chunk opening the batch reads is the spec's
opening of its chunk table at its point (`Reduce.specOpening_projection`). The theorem assumes the
column premise; the stage does not establish it. The commitment opening after the stage tests the
columns against the committed table only through the scheme's own sampled check, and turning that
into the premise needs a scheme-specific argument (`docs/executable-layer/stages/reduce-cycles.md`,
"What the opening receives").
-/

namespace BinaryJoltQed.Verifier.Stages.Reduce.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Exec BinaryJoltQed.Verifier.Stages.Reduce
open Protocol.BooleanTable (ofOne ofTwo)

/-! ## The members -/

/-- The four member specifications in field order: four constructor calls, each building its
expression tree, $O(m_{\rm bc} + m_{\rm ram} + 256)$ nodes in all. Only the proofs use it. -/
def specs (adm : Admitted) : List Batches.MemberSpec :=
  [Batches.bytecodeReadCycleMember adm.logT adm.widths,
    Batches.ramRaProductMember adm.logT adm.widths, Batches.bitsReductionMember adm.logT,
    Batches.chunkMirrorMember adm.logT adm.widths]

/-- Member `k`, placed in the batch: one member specification, one `specs` and one
`Batches.maxRounds` over four members, $O(m_{\rm bc} + m_{\rm ram} + 256)$ steps. Only the
proofs use it. -/
def member (adm : Admitted) : Fin 4 → Member
  | 0 => (Batches.bytecodeReadCycleMember adm.logT adm.widths).place (Batches.maxRounds (specs adm))
  | 1 => (Batches.ramRaProductMember adm.logT adm.widths).place (Batches.maxRounds (specs adm))
  | 2 => (Batches.bitsReductionMember adm.logT).place (Batches.maxRounds (specs adm))
  | 3 => (Batches.chunkMirrorMember adm.logT adm.widths).place (Batches.maxRounds (specs adm))

/-- `member` lists the members of batch `reduce.cycles`. -/
theorem members_reduceCycles (adm : Admitted) :
    (Batches.reduceCycles adm.logT adm.widths).members = List.ofFn (member adm) := rfl

theorem member_offset (adm : Admitted) (k : Fin 4) : (member adm k).offset = 0 := by
  fin_cases k <;>
    simp [member, specs, Batches.MemberSpec.place, Batches.maxRounds,
      Batches.bytecodeReadCycleMember, Batches.ramRaProductMember, Batches.bitsReductionMember,
      Batches.chunkMirrorMember]

theorem member_rounds (adm : Admitted) (k : Fin 4) : (member adm k).rounds = adm.logT := by
  fin_cases k <;> rfl

/-- The input opening map: the eight input claims at their openings, zero elsewhere. One match
and one read. -/
def resolve (adm : Admitted) (i : In adm) : OpeningId → F128
  | ⟨.virtual .bytecodeAddressClaim, .bytecodeReadAddress⟩ => i.claims.addressClaim
  | ⟨.virtual .ramRa, .ramReadChecking⟩ => i.claims.ramRaRead
  | ⟨.virtual .ramRa, .ramValEvaluation⟩ => i.claims.ramRaVal
  | ⟨.committed .variantBits, .routerCycleVariant⟩ => i.claims.variantBits
  | ⟨.committed .posRa0, .routerCycleShift⟩ => i.claims.posRa0
  | ⟨.committed .posRa1, .routerCycleShift⟩ => i.claims.posRa1
  | ⟨.committed .shouldBranch, .routerCycleBranch⟩ => i.claims.shouldBranch
  | ⟨.committed .inc, .registersValEvaluation⟩ => i.claims.inc
  | _ => 0

/-- The point map of the members: one `pointAt` at the digit points and the member's slice of
the batch point, $O(m_{\rm bc} + m_{\rm ram} + N + k_c + t)$ steps for chunk $c$. Only the proofs
use it. -/
def pointMap (adm : Admitted) (pts : List (List F128)) (_k : Fin 4) (q : OpeningId) {n : Nat}
    (s : Vector F128 n) : Option (Array F128) :=
  pointAt adm.widths pts q s.toArray

theorem pointMap_isSome (adm : Admitted) (pts : List (List F128)) (k : Fin 4) {n : Nat}
    (s : Vector F128 n) : ∀ q ∈ pointIds (member adm k), (pointMap adm pts k q s).isSome := by
  fin_cases k <;>
    simp only [pointIds, member, Batches.MemberSpec.place, Batches.bytecodeReadCycleMember,
      Batches.ramRaProductMember, Batches.bitsReductionMember, Batches.chunkMirrorMember,
      Expr.openings, Batches.expr, Batches.virt, Batches.comm, List.mem_eraseDups,
      List.map_nil, List.append_nil, List.forall_mem_flatMap, List.forall_mem_filterMap,
      List.forall_mem_map, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true,
      Source.opening?, Option.some.injEq, reduceCtorEq, forall_eq', and_true, true_and,
      List.cons_append, List.nil_append, List.mem_range]
  repeat' apply And.intro
  all_goals intro c hc <;> simp [pointMap, pointAt, hc]

/-- `S.InputAgrees`: every point of the input is the field of `ctx` it names, and the folds are
the spec's bytecode folds in `CycleWeight` order. -/
structure InputAgrees (adm : Admitted) (ctx : EvalContext F128) (i : In adm) : Prop where
  /-- $x$. -/
  x : List.ofFn ctx.x = i.x.toList
  /-- $r_3$. -/
  r₃ : List.ofFn ctx.r₃ = i.r₃.toList
  /-- $r_4$. -/
  r₄ : List.ofFn ctx.r₄ = i.r₄.toList
  /-- $r_5$. -/
  r₅ : List.ofFn ctx.r₅ = i.r₅.toList
  /-- $a_{\rm ram}$. -/
  aRam : List.ofFn ctx.aRam = i.aRam.toList
  /-- $a_{\rm bc}$. -/
  aBc : List.ofFn ctx.aBc = i.aBc.toList
  /-- The bytecode folds $h_w$. -/
  folds : i.folds = #v[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read,
    ctx.bytecodeFolds .value, ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next]

/-- `ctx.Agrees adm c`: `ctx` takes its public data from `adm`, $\theta = X$, the member draws
are the coefficients of `ctx` they name, and $r_6$ is the round point. The batching coefficients
are the theorem's $\alpha$. -/
structure Agrees (ctx : EvalContext F128) (adm : Admitted) (c : Draws adm) : Prop where
  /-- The public data. -/
  pub : ctx.PublicAgrees adm
  /-- $\theta = X$. -/
  θ : ctx.θ = theta
  /-- $\delta$, in field order. -/
  δ : c.δ = #v[ctx.δ .variantBits, ctx.δ .posRa0, ctx.δ .posRa1, ctx.δ .shouldBranch,
    ctx.δ .inc]
  /-- $\gamma_{\rm read}$, $\gamma_{\rm val}$. -/
  γ : c.γ = #v[ctx.γRamRa .read, ctx.γRamRa .val]
  /-- $\mu_c$ for every chunk. -/
  μ : ∀ k : Fin (chunkCount adm), ctx.μ k.val = c.μ[k]
  /-- $r_6$ is the round point. -/
  point : List.ofFn ctx.r₆ = c.rounds.toList

/-- `S.CarriedOut.Agrees`: no later stage reads a value this stage carries. -/
def CarriedOut.Agrees (_ctx : EvalContext F128) {adm : Admitted} (_o : Out adm) : Prop := True

/-! ## The spec side -/

theorem ev_input_bytecode (adm : Admitted) (ctx : EvalContext F128) (i : In adm) :
    ev ctx (member adm 0).input (resolve adm i) = i.claims.addressClaim := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.bytecodeReadCycleMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, resolve]
  ring

theorem ev_input_ram (adm : Admitted) (ctx : EvalContext F128) (i : In adm) :
    ev ctx (member adm 1).input (resolve adm i) =
      ctx.γRamRa .read * i.claims.ramRaRead + ctx.γRamRa .val * i.claims.ramRaVal := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.ramRaProductMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, resolve]
  change 1 * (ctx.γRamRa .read * (i.claims.ramRaRead * 1)) +
    (1 * (ctx.γRamRa .val * (i.claims.ramRaVal * 1)) + 0) = _
  ring

theorem ev_input_bits (adm : Admitted) (ctx : EvalContext F128) (i : In adm) :
    ev ctx (member adm 2).input (resolve adm i) =
      ctx.δ .variantBits * i.claims.variantBits + ctx.δ .posRa0 * i.claims.posRa0 +
        ctx.δ .posRa1 * i.claims.posRa1 + ctx.δ .shouldBranch * i.claims.shouldBranch +
        ctx.δ .inc * i.claims.inc + ctx.δ .posRa0 * EvalContext.eqAt (ctx.posPoint 0) 0 +
        ctx.δ .posRa1 * EvalContext.eqAt (ctx.posPoint 1) 0 := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.bitsReductionMember, Batches.expr,
    Batches.comm, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one, resolve]
  change 1 * (ctx.δ .variantBits * (i.claims.variantBits * 1)) +
    (1 * (ctx.δ .posRa0 * (i.claims.posRa0 * 1)) +
    (1 * (ctx.δ .posRa1 * (i.claims.posRa1 * 1)) +
    (1 * (ctx.δ .shouldBranch * (i.claims.shouldBranch * 1)) +
    (1 * (ctx.δ .inc * (i.claims.inc * 1)) +
    (1 * (ctx.δ .posRa0 * (EvalContext.eqAt (ctx.posPoint 0) 0 * 1)) +
    (1 * (ctx.δ .posRa1 * (EvalContext.eqAt (ctx.posPoint 1) 0 * 1)) + 0)))))) = _
  ring

theorem ev_input_mirror (adm : Admitted) (ctx : EvalContext F128) (i : In adm) :
    ev ctx (member adm 3).input (resolve adm i) = ctx.mirrorInput := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.chunkMirrorMember, Batches.expr,
    Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, Source.eval, Nat.cast_one]
  change 1 * (ctx.mirrorInput * 1) + 0 = _
  ring

theorem derived_fold (ctx : EvalContext F128) (w : CycleWeight) :
    DerivedId.value ctx (.bytecodeReadCycle (.bytecodeFold w)) = ctx.bytecodeFolds w.toGroup := rfl

theorem derived_weight (ctx : EvalContext F128) (w : CycleWeight) :
    DerivedId.value ctx (.bytecodeReadCycle (.weight w)) = ctx.cycleWeight w.toGroup := rfl

/-- The product of the chunk openings of `ids` at `o`: $n$ `Out.openings` calls and $n$
products. Only the proofs use it. -/
abbrev chunkProd {adm : Admitted} (o : Out adm) (n : Nat) (id : Nat → OpeningId) : F128 :=
  ((List.range n).map fun c => o.openings (id c)).prod

theorem ev_output_bytecode (adm : Admitted) (ctx : EvalContext F128) (o : Out adm) :
    ev ctx (member adm 0).output o.openings =
      (ctx.bytecodeFolds .router * ctx.cycleWeight .router +
        ctx.bytecodeFolds .read * ctx.cycleWeight .read +
        ctx.bytecodeFolds .value * ctx.cycleWeight .value +
        ctx.bytecodeFolds .entry * ctx.cycleWeight .entry +
        ctx.bytecodeFolds .next * ctx.cycleWeight .next) *
        chunkProd o adm.widths.bytecode.length
          fun c => ⟨.virtual (.bytecodeRaChunk c), .bytecodeReadCycle⟩ := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.bytecodeReadCycleMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.cons_append, List.nil_append, List.prod_cons, List.map_map, Function.comp_def,
    Source.eval, Nat.cast_one, derived_fold, derived_weight, chunkProd, CycleWeight.toGroup]
  ring

theorem challenge_ramRa (ctx : EvalContext F128) (c : RamRaChallenge) :
    ChallengeId.value ctx (.ramRaProduct c) = ctx.γRamRa c := by
  cases c <;> rfl

theorem derived_eqRead (ctx : EvalContext F128) :
    DerivedId.value ctx (.ramRaProduct .eqRead) = eq ctx.r₄ ctx.r₆ := rfl

theorem derived_eqVal (ctx : EvalContext F128) :
    DerivedId.value ctx (.ramRaProduct .eqVal) = eq ctx.r₅ ctx.r₆ := rfl

theorem ev_output_ram (adm : Admitted) (ctx : EvalContext F128) (o : Out adm) :
    ev ctx (member adm 1).output o.openings =
      (ctx.γRamRa .read * eq ctx.r₄ ctx.r₆ + ctx.γRamRa .val * eq ctx.r₅ ctx.r₆) *
        chunkProd o adm.widths.ram.length fun c => ⟨.virtual (.ramRaChunk c), .ramRaProduct⟩ := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.ramRaProductMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.cons_append, List.nil_append, List.prod_cons, List.map_map, Function.comp_def,
    Source.eval, Nat.cast_one, chunkProd, challenge_ramRa, derived_eqRead, derived_eqVal]
  ring

theorem derived_columnWeight (ctx : EvalContext F128) {y : Nat} (hy : y < Layout.width) :
    DerivedId.value ctx (.bitsReduction (.columnWeight y)) = ctx.bitsColumnWeight y := by
  unfold DerivedId.value
  simp only [DerivedId.modelled, decide_eq_true hy, ↓reduceIte]
  rfl

theorem derived_mirrorWeight (ctx : EvalContext F128) {c : Nat}
    (hc : c < (certifiedIndices (Layout.constraintChunks ctx.widths)).length) :
    DerivedId.value ctx (.chunkMirror (.mirrorWeight c)) = ctx.μ c := by
  unfold DerivedId.value
  simp only [DerivedId.modelled, decide_eq_true hc, ↓reduceIte]
  rfl

theorem derived_eqCycle (ctx : EvalContext F128) :
    DerivedId.value ctx (.chunkMirror .eqCycle) = eq ctx.r₃ ctx.r₆ := rfl

theorem ev_output_bits (adm : Admitted) (ctx : EvalContext F128) (o : Out adm) :
    ev ctx (member adm 2).output o.openings =
      ((List.range Layout.width).map fun y =>
        ctx.bitsColumnWeight y * o.openings ⟨.committed (.column y), .bitsReduction⟩).sum := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.bitsReductionMember, Batches.expr,
    Batches.comm, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.prod_cons,
    List.prod_nil, List.map_map, Function.comp_def, Source.eval, Nat.cast_one]
  refine congrArg List.sum (List.map_congr_left fun y hy => ?_)
  rw [derived_columnWeight ctx (List.mem_range.mp hy)]
  ring

theorem ev_output_mirror (adm : Admitted) (ctx : EvalContext F128) (o : Out adm)
    (hw : ctx.widths = adm.widths) :
    ev ctx (member adm 3).output o.openings =
      ((List.range (chunkCount adm)).map fun c =>
        eq ctx.r₃ ctx.r₆ * ctx.μ c * o.openings ⟨.virtual (.mirrorChunk c), .chunkMirror⟩ *
          o.openings ⟨.virtual (.mirrorFlip c), .chunkMirror⟩).sum := by
  simp only [ev, member, Batches.MemberSpec.place, Batches.chunkMirrorMember, Batches.expr,
    Batches.virt, Expr.eval, Term.eval, List.map_cons, List.map_nil, List.prod_cons,
    List.prod_nil, List.map_map, Function.comp_def, Source.eval, Nat.cast_one]
  refine congrArg List.sum (List.map_congr_left fun c hc => ?_)
  have hc' : c < (certifiedIndices (Layout.constraintChunks ctx.widths)).length := by
    rw [hw]
    exact List.mem_range.mp hc
  rw [derived_mirrorWeight ctx hc', derived_eqCycle]
  ring

/-! ## The executable side -/

@[simp] theorem output_r₆ {adm : Admitted} (i : In adm) (m : Msg adm) (r : Vector F128 adm.logT) :
    (output i m r).r₆ = r := rfl

@[simp] theorem output_points {adm : Admitted} (i : In adm) (m : Msg adm)
    (r : Vector F128 adm.logT) : (output i m r).points = digitPointsOf i := rfl

/-- The digit points of an agreeing input are `Exec.mirrorPoints`. -/
theorem digitPointsOf_eq {adm : Admitted} {ctx : EvalContext F128} {i : In adm}
    (hin : InputAgrees adm ctx i) (hw : ctx.widths = adm.widths) :
    digitPointsOf i = mirrorPoints ctx := by
  rw [digitPointsOf, toArray_eq_ofFn hin.aBc, toArray_eq_ofFn hin.aRam, toArray_eq_ofFn hin.x,
    ← hw, digitPoints_eq]

/-- The weights `μ` of agreeing draws are `ctx.μ` on every chunk. -/
theorem μ_getD {adm : Admitted} {ctx : EvalContext F128} {c : Draws adm} (hctx : Agrees ctx adm c)
    {k : Nat} (hk : k < chunkCount adm) : c.μ.toArray.getD k 0 = ctx.μ k := by
  rw [hctx.μ ⟨k, hk⟩]
  simp [Array.getD_eq_getD_getElem?, hk]

/-- The batched input claims are $\sum_k \beta_k$ times member `k`'s input expression. -/
theorem batched_inputClaims {adm : Admitted} {ctx : EvalContext F128} {i : In adm}
    {c : Draws adm} (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c) :
    batched c.β (inputClaims i c.δ c.γ c.μ) =
      ∑ k : Fin 4, c.β[k] * ev ctx (member adm k).input (resolve adm i) := by
  have hw := hctx.pub.widths
  have hx := toArray_eq_ofFn hin.x
  have hm : mirrorInput (certifiedPoints (Layout.constraintChunks adm.widths) (digitPointsOf i))
      c.μ.toArray = ctx.mirrorInput := by
    rw [digitPointsOf_eq hin hw, ← hw]
    refine mirrorInput_eq ctx _ fun k hk => μ_getD hctx ?_
    show k < Batches.chunkCount adm.widths
    rwa [Batches.chunkCount, ← hw]
  have h0 : eqIndex (slicePt i.x.toArray 6 3) 0 = EvalContext.eqAt (ctx.posPoint 0) 0 := by
    rw [hx]
    exact posZero_eq ctx 0
  have h1 : eqIndex (slicePt i.x.toArray 9 3) 0 = EvalContext.eqAt (ctx.posPoint 1) 0 := by
    rw [hx]
    exact posZero_eq ctx 1
  rw [Fin.sum_univ_four, ev_input_bytecode, ev_input_ram, ev_input_bits, ev_input_mirror]
  simp only [batched, inputClaims, hctx.δ, hctx.γ, h0, h1, hm]
  simp

/-- The expected final claim of an accepting run is $\sum_k \beta_k$ times member `k`'s output
expression at the output's openings. -/
theorem expected_output {adm : Admitted} {ctx : EvalContext F128} {i : In adm} {m : Msg adm}
    {c : Draws adm} (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c) :
    expected i c.δ c.γ c.μ c.β (output i m c.rounds) =
      ∑ k : Fin 4, c.β[k] * ev ctx (member adm k).output (output i m c.rounds).openings := by
  have hw := hctx.pub.widths
  have hr : c.rounds.toArray = Array.ofFn ctx.r₆ := toArray_eq_ofFn hctx.point
  have he₃ : eqPts i.r₃.toArray c.rounds.toArray = eq ctx.r₃ ctx.r₆ := by
    rw [toArray_eq_ofFn hin.r₃, hr, eqPts_ofFn]
  have he₄ : eqPts i.r₄.toArray c.rounds.toArray = eq ctx.r₄ ctx.r₆ := by
    rw [toArray_eq_ofFn hin.r₄, hr, eqPts_ofFn]
  have he₅ : eqPts i.r₅.toArray c.rounds.toArray = eq ctx.r₅ ctx.r₆ := by
    rw [toArray_eq_ofFn hin.r₅, hr, eqPts_ofFn]
  have hz : eqIndex c.rounds.toArray 0 = EvalContext.eqAt ctx.r₆ 0 := by
    rw [hr, eqIndex_ofFn]
  have hn : nextFast i.r₃.toList c.rounds.toList = next ctx.r₃ ctx.r₆ := by
    rw [← hin.r₃, ← hctx.point, nextFast_eq]
  have hv : (Widths.ofChunkWidths adm.widths).variantEnd =
      (Widths.ofChunkWidths ctx.widths).variantEnd := by rw [hw]
  have hcw : ∀ y, columnWeight i.x.toArray (Widths.ofChunkWidths ctx.widths).variantEnd c.δ
      (eq ctx.r₃ ctx.r₆) (eq ctx.r₅ ctx.r₆) y = ctx.bitsColumnWeight y := by
    intro y
    rw [toArray_eq_ofFn hin.x]
    exact columnWeight_eq ctx c.δ hctx.δ y
  have hmir : ∀ k ∈ List.range (chunkCount adm), c.μ.toArray.getD k 0 = ctx.μ k :=
    fun k hk => μ_getD hctx (List.mem_range.mp hk)
  rw [Fin.sum_univ_four, ev_output_bytecode, ev_output_ram, ev_output_bits,
    ev_output_mirror adm ctx _ hw]
  have hms : ((List.range (chunkCount adm)).map fun k => eq ctx.r₃ ctx.r₆ * c.μ.toArray.getD k 0 *
        (output i m c.rounds).openings ⟨.virtual (.mirrorChunk k), .chunkMirror⟩ *
        (output i m c.rounds).openings ⟨.virtual (.mirrorFlip k), .chunkMirror⟩) =
      (List.range (chunkCount adm)).map fun k => eq ctx.r₃ ctx.r₆ * ctx.μ k *
        (output i m c.rounds).openings ⟨.virtual (.mirrorChunk k), .chunkMirror⟩ *
        (output i m c.rounds).openings ⟨.virtual (.mirrorFlip k), .chunkMirror⟩ :=
    List.map_congr_left fun k hk => by rw [hmir k hk]
  simp only [expected, output_r₆, he₃, he₄, he₅, hz, hn, hv, hcw, hin.folds, hctx.γ, chunkProd,
    hms]
  simp only [Vector.getElem_mk, List.getElem_toArray, List.getElem_cons_zero,
    List.getElem_cons_succ, EvalContext.cycleWeight]
  simp only [show c.β[(0 : Fin 4)] = c.β[0] from rfl, show c.β[(1 : Fin 4)] = c.β[1] from rfl,
    show c.β[(2 : Fin 4)] = c.β[2] from rfl, show c.β[(3 : Fin 4)] = c.β[3] from rfl]

/-! ## The stage theorem -/

/-- The stage theorem of `reduce/cycles`: the general statement of `verifier.md` with the four
members, the batching coefficients $\beta$ as $\alpha$, every scale the empty product, no
aliases, every point at its member's slice of the batch point (the whole point), and no carried
value. -/
theorem run_sound (adm : Admitted) (i : In adm) (m : Msg adm) (ctx : EvalContext F128)
    {c : Draws adm} {o : Out adm} {cs rest : List F128}
    (hin : InputAgrees adm ctx i) (hctx : Agrees ctx adm c)
    (h : (run adm i m).runReplay cs = .ok ((c, o), rest)) :
    Chain (claims i m c) m.rounds c.rounds ∧
    claims i m c 0 = ∑ k : Fin 4, c.β[k] * ev ctx (member adm k).input (resolve adm i) ∧
    claims i m c (Fin.last _) = ∑ k : Fin 4, c.β[k] *
        (∏ j ∈ Finset.univ.filter (fun j : Fin adm.logT => ¬ inWindow (member adm k) j),
          (1 + c.rounds[j])) *
        ev ctx (member adm k).output o.openings ∧
    (∀ k, ∀ p ∈ (member adm k).aliases, o.openings p.1 = o.openings p.2) ∧
    (∀ k q, q ∈ pointIds (member adm k) →
      o.point q = pointMap adm (digitPointsOf i) k q (slice (member adm k) c.rounds)) ∧
    CarriedOut.Agrees ctx o := by
  obtain ⟨⟨cs₁, cs₂, hr⟩, rfl⟩ := run_replay h
  have hf : ∀ k : Fin 4,
      Finset.univ.filter (fun j : Fin adm.logT => ¬ inWindow (member adm k) j) = ∅ :=
    fun k => filter_not_inWindow (member_offset adm k) (member_rounds adm k)
  refine ⟨chain_claimChain _ _ _, ?_, ?_, ?_, ?_, trivial⟩
  · rw [claims, claimChain_zero, batched_inputClaims hin hctx]
  · rw [claims, rounds_claimChain hr, expected_output hin hctx]
    simp only [hf, Finset.prod_empty, mul_one]
  · intro k p hp
    fin_cases k <;>
      simp [member, Batches.MemberSpec.place, Batches.bytecodeReadCycleMember,
        Batches.ramRaProductMember, Batches.bitsReductionMember, Batches.chunkMirrorMember] at hp
  · intro k q _
    simp only [Out.point, pointMap, output_points, output_r₆,
      slice_whole _ (member_offset adm k) (member_rounds adm k)]

/-! ## The chunk openings and the spec -/

/-- The digit points of an input have the chunks' widths. -/
theorem map_length_digitPointsOf {adm : Admitted} (i : In adm) :
    (digitPointsOf i).map List.length = (Layout.constraintChunks adm.widths).map Prod.snd :=
  map_length_digitPoints _ _ _ _

/-- Chunk `k` of an output, from its column values `C` at its round point `r`: if every column
value is the spec's opening of its column at `r`, the chunk's projection is the spec's opening
of any table that restores the chunk's digits, at the chunk's point. -/
theorem output_projection {adm : Admitted} (i : In adm) (m : Msg adm) (r : Vector F128 adm.logT)
    {ctx : EvalContext F128} (hw : ctx.widths = adm.widths)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → F128)
    (hC : ∀ y < Layout.width,
      specOpening (some (ofOne ctx.logT fun j => Tables.column B j y)) r.toArray =
        some (colAt m.columns y))
    {k : Nat} (hk : k < (Layout.constraintChunks ctx.widths).length) (flip : Bool) {k' : Nat}
    (hk' : k' = ((Layout.constraintChunks ctx.widths)[k]).2)
    (T : Fin (2 ^ k') → Fin (2 ^ ctx.logT) → F128)
    (hT : ∀ v j, T v j =
      Tables.restoredEntry B (fun x => ((Layout.constraintChunks ctx.widths)[k]).1 + x - 1) k'
        (if flip then v.rev.val else v.val) j) :
    specOpening (some (ofTwo k' ctx.logT T)) (chunkPoint (digitPointsOf i) k r.toArray) =
      some (if flip then ((output i m r).chunk k).2 else ((output i m r).chunk k).1) := by
  have hpts : (digitPointsOf i).map List.length =
      (Layout.constraintChunks ctx.widths).map Prod.snd := by
    rw [map_length_digitPointsOf, hw]
  have h := specOpening_projection B r.toArray m.columns hC (hw ▸ adm.admissible) hpts hk flip hk'
    T hT
  have hp : projections m.columns ctx.widths (digitPointsOf i) =
      projections m.columns adm.widths (digitPointsOf i) := by rw [hw]
  rw [hp] at h
  exact h

/-- The chunk openings of an accepting run and the spec. If every column value the run outputs
is the spec's opening of its column table at its point, then every chunk opening the batch
reads, of `bytecodeRaChunk`, `ramRaChunk`, `mirrorChunk` and `mirrorFlip`, is the spec's opening
of its table at its point. The column premise is an assumption: neither the stage nor the
commitment opening establishes it pointwise. -/
theorem run_chunks {adm : Admitted} {i : In adm} {m : Msg adm} {c : Draws adm} {o : Out adm}
    {cs rest : List F128} (h : (run adm i m).runReplay cs = .ok ((c, o), rest))
    (ctx : EvalContext F128) (hpub : ctx.PublicAgrees adm)
    (B : Fin (2 ^ ctx.logT) → Fin 256 → F128)
    (hcol : ∀ y < Layout.width,
      let q : OpeningId := ⟨.committed (.column y), .bitsReduction⟩
      (o.point q).bind (specOpening (PolynomialId.table ctx B q.polynomial)) =
        some (o.openings q)) :
    (∀ k < adm.widths.bytecode.length,
      let q : OpeningId := ⟨.virtual (.bytecodeRaChunk k), .bytecodeReadCycle⟩
      (o.point q).bind (specOpening (PolynomialId.table ctx B q.polynomial)) =
        some (o.openings q)) ∧
    (∀ k < adm.widths.ram.length,
      let q : OpeningId := ⟨.virtual (.ramRaChunk k), .ramRaProduct⟩
      (o.point q).bind (specOpening (PolynomialId.table ctx B q.polynomial)) =
        some (o.openings q)) ∧
    (∀ k < chunkCount adm,
      let q : OpeningId := ⟨.virtual (.mirrorChunk k), .chunkMirror⟩
      (o.point q).bind (specOpening (PolynomialId.table ctx B q.polynomial)) =
        some (o.openings q)) ∧
    (∀ k < chunkCount adm,
      let q : OpeningId := ⟨.virtual (.mirrorFlip k), .chunkMirror⟩
      (o.point q).bind (specOpening (PolynomialId.table ctx B q.polynomial)) =
        some (o.openings q)) := by
  obtain ⟨-, rfl⟩ := run_replay h
  have hw := hpub.widths
  have hC : ∀ y < Layout.width,
      specOpening (some (ofOne ctx.logT fun j => Tables.column B j y)) c.rounds.toArray =
        some (colAt m.columns y) := by
    intro y hy
    have h := hcol y hy
    simp only [PolynomialId.table, CommittedPolynomial.table, hy, ↓reduceIte, Out.point, pointAt,
      Option.bind_some] at h
    exact h
  have hN : ∀ {k}, k < chunkCount adm →
      k < (certifiedIndices (Layout.constraintChunks ctx.widths)).length := by
    intro k hk
    rw [hw]
    exact hk
  have hidx (w : Layout.ChunkWidths) (he : w = adm.widths) {k : Nat}
      (hk : k < chunkCount adm) (hc : k < Batches.chunkCount w) :
      ((certifiedIndices (Layout.constraintChunks w))[k]'hc).val =
        ((certifiedIndices (Layout.constraintChunks adm.widths))[k]'hk).val := by
    subst w
    rfl
  refine ⟨fun k hk => ?_, fun k hk => ?_, fun k hk => ?_, fun k hk => ?_⟩
  · have hk₁ : k < ctx.widths.bytecode.length := hw ▸ hk
    have hc : k < (Layout.constraintChunks ctx.widths).length := by
      rw [Batches.length_constraintChunks]; omega
    have he := getElem_constraintChunks_bytecode ctx.widths hk₁
    have := output_projection i m c.rounds hw B hC hc false (by rw [he])
      (Tables.bytecodeRaChunk ctx.widths B ⟨k, hk₁⟩) (fun v j => by rw [he]; rfl)
    simp only [PolynomialId.table, VirtualPolynomial.table, hk₁, ↓reduceDIte, Out.point, pointAt,
      Out.openings, hk, ↓reduceIte, Option.bind_some, output_r₆, output_points]
    simpa using this
  · have hk₁ : k < ctx.widths.ram.length := hw ▸ hk
    have hc : adm.widths.bytecode.length + k < (Layout.constraintChunks ctx.widths).length := by
      rw [hw, Batches.length_constraintChunks]; omega
    have hbl : ctx.widths.bytecode.length = adm.widths.bytecode.length := by rw [hw]
    have he := getElem_constraintChunks_ram ctx.widths hk₁
    simp only [hbl] at he
    have := output_projection i m c.rounds hw B hC hc false (by rw [he])
      (Tables.ramRaChunk ctx.widths B ⟨k, hk₁⟩) (fun v j => by rw [he]; rfl)
    simp only [PolynomialId.table, VirtualPolynomial.table, hk₁, ↓reduceDIte, Out.point, pointAt,
      Out.openings, hk, ↓reduceIte, Option.bind_some, output_r₆, output_points]
    simpa using this
  · let j := (certifiedIndices (Layout.constraintChunks ctx.widths))[k]'(hN hk)
    have := output_projection i m c.rounds hw B hC j.isLt false rfl
      (Tables.mirrorChunk ctx.widths B j) (fun v j => rfl)
    simp only [PolynomialId.table, VirtualPolynomial.table, hN hk, ↓reduceDIte, Out.point,
      pointAt, Out.openings, hk, Option.bind_some, output_r₆, output_points]
    rw [← hidx ctx.widths hw hk (hN hk)]
    simpa using this
  · let j := (certifiedIndices (Layout.constraintChunks ctx.widths))[k]'(hN hk)
    have := output_projection i m c.rounds hw B hC j.isLt true rfl
      (Tables.mirrorFlip ctx.widths B j) (fun v j => rfl)
    simp only [PolynomialId.table, VirtualPolynomial.table, hN hk, ↓reduceDIte, Out.point,
      pointAt, Out.openings, hk, Option.bind_some, output_r₆, output_points]
    rw [← hidx ctx.widths hw hk (hN hk)]
    simpa using this

end BinaryJoltQed.Verifier.Stages.Reduce.Cycles
