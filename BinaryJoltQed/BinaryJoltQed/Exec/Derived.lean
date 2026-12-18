import BinaryJoltQed.Exec.Chunks
import BinaryJoltQed.Exec.DerivedFolds
import BinaryJoltQed.Exec.OpeningPoints
import BinaryJoltQed.Exec.SparseIo

/-!
# Derived values and challenge values against the spec

Under `Inputs.Represents inp ctx`, the runtime values of `Exec/Defs/Derived.lean` are the
spec's, on every id. `derivedValue_eq` says that under `Inputs.Represents`, the route premise
`RoutesAre` and the fold premise of `openBytecodeClaim_eq` (folds equal to the five
`ctx.bytecodeFolds` values in `CycleWeight` order), the runtime value of every derived id is
`DerivedId.value`: `derivedValue inp routes folds d = DerivedId.value ctx d`.
`derivedValue_canonical` discharges `RoutesAre` with the canonical entries of the input's own
layout and the fold premise with `bytecodeFolds_eq` for `bytecodeFolds inp`. `challengeValue_eq`
says that the runtime coefficient of every challenge id is `ChallengeId.value`:
`challengeValue inp.points c = ChallengeId.value ctx c`.

Both read `DerivedId.value` and `ChallengeId.value` through `value_eq_formula` and
`ChallengeId.value_eq_formula`, which restate the private formulas of
`Protocol/Catalogue/Semantics.lean` by `rfl`, so `Semantics.lean` is unchanged. The runtime
values are zero on the ids outside the base path, so no theorem needs a `modelled` premise.
-/

namespace BinaryJoltQed.Exec

open Protocol Tables Layout

/-! ## The spec formulas -/

section Formulas

variable {F : Type} [Field F] [CharP F 2] (ctx : EvalContext F)

/-- The formula of a derived id before the `modelled` gate, as `DerivedId.rawValue`. -/
private def formula : DerivedId → F
  | .spartanOuter d => OuterDerived.value ctx d
  | .routerShort d => RouterShortDerived.value ctx d
  | .routerCycle r d => RouterCycleDerived.value ctx r d
  | .registersReadChecking d => ReadCheckingDerived.value ctx d
  | .ramReadChecking d => ReadCheckingDerived.value ctx d
  | .ramOutputCheck d => OutputCheckDerived.value ctx d
  | .registersValEvaluation d => ValEvaluationDerived.value ctx d
  | .ramValEvaluation d => RamValEvaluationDerived.value ctx d
  | .bytecodeReadAddress d => BytecodeAddressDerived.value ctx d
  | .bytecodeReadCycle d => BytecodeCycleDerived.value ctx d
  | .ramRaProduct d => RamRaProductDerived.value ctx d
  | .bitsReduction d => BitsReductionDerived.value ctx d
  | .imageInitEval _d => 0
  | .chunkMirror d => ChunkMirrorDerived.value ctx d
  | .linkCycleGf _d => 0
  | .linkCycleCl _d => 0

private theorem value_eq_formula (d : DerivedId) :
    DerivedId.value ctx d = if DerivedId.modelled ctx.widths d then formula ctx d else 0 := by
  cases d <;> rfl

/-- The coefficient of a challenge id before the `modelled` gate, as `ChallengeId.rawValue`. -/
private def challengeFormula : ChallengeId → F
  | .routerShort .laneA => ctx.laneA
  | .routerShort .laneB => ctx.laneB
  | .registersReadChecking c => ctx.γRead c
  | .ramValEvaluation c => ctx.γRamVal c
  | .bytecodeReadAddress c => ctx.γBc c
  | .ramRaProduct c => ctx.γRamRa c
  | .bitsReduction c => ctx.δ c
  | .registersValEvaluation .val => 1
  | .registersValEvaluation .final => 0
  | .linkCycleGf _c => 0
  | .linkCycleCl _c => 0
  | .linkCycleKeccak _i => 0

private theorem challenge_value_eq_formula (c : ChallengeId) :
    ChallengeId.value ctx c = if c.modelled then challengeFormula ctx c else 0 := by
  rcases c with (_ | _) | (_ | _ | _ | _ | _ | _) | _ | _ | _ | _ | (_ | _) | _ | _ | _ <;> rfl

end Formulas

/-! ## Lists and chunks -/

section Chunks

variable {R : Type} [CommRing R]

theorem chunkPointsAt_ofFn {n : ℕ} (u : Fin n → R) :
    ∀ (ws : List ℕ) (o : ℕ),
      chunkPointsAt (Array.ofFn u) ws o = EvalContext.chunkPoints u ws o
  | [], _ => rfl
  | w :: ws, o => by
    simp only [chunkPointsAt, EvalContext.chunkPoints, getD_ofFn_coord, chunkPointsAt_ofFn u ws]

end Chunks

/-! ## Under `Represents` -/

section Represents

variable {F : Type} [Field F] [CharP F 2] [Inhabited F] {inp : Inputs F} {ctx : EvalContext F}

omit [Inhabited F] in
theorem Inputs.Represents.chunkCount (h : inp.Represents ctx) :
    (certifiedIndices inp.widths.constraintChunks).length =
      (certifiedIndices (constraintChunks ctx.widths)).length := by
  rw [Widths.constraintChunks_eq, h.widths]

omit [Inhabited F] in
theorem Inputs.Represents.variantEnd (h : inp.Represents ctx) :
    inp.widths.variantEnd = variantEnd ctx.widths := by
  rw [Widths.variantEnd_eq, ← h.widths]

omit [Inhabited F] in
theorem Inputs.Represents.slice (h : inp.Represents ctx) (l w : ℕ) :
    slicePt inp.points.x l w = Array.ofFn (EvalContext.slice ctx.x l w) := by
  rw [h.x, slicePt_ofFn]

omit [Inhabited F] in
theorem Inputs.Represents.finalRow (h : inp.Represents ctx) :
    finalRow inp.pub inp.widths.logKBytecode = ctx.pub.finalRow.map Fin.val := by
  rw [← h.pub, h.logKBytecode]
  unfold Exec.finalRow PublicRows.finalRow
  simp only [PublicData.toRows, UInt64.toNat_toBitVec]
  split_ifs <;> rfl

omit [Inhabited F] in
/-- The bit-reduction column weight is `EvalContext.bitsColumnWeight`. -/
theorem bitsColumnWeight_eq (h : inp.Represents ctx) (y : ℕ) :
    bitsColumnWeight inp y = ctx.bitsColumnWeight y := by
  have hδ : ∀ c, ChallengeId.modelled (.bitsReduction c) = true → inp.points.δ c = ctx.δ c := h.δ
  unfold bitsColumnWeight EvalContext.bitsColumnWeight
  simp only [h.variantEnd, h.slice, eqIndex_ofFn, h.r₃, h.r₅, h.r₆, eqPts_ofFn,
    hδ .variantBits rfl, hδ .posRa0 rfl, hδ .posRa1 rfl, hδ .shouldBranch rfl, hδ .inc rfl]
  rfl

omit [Inhabited F] in
/-- The mirror input is `EvalContext.mirrorInput`. -/
theorem mirrorInput_represents (h : inp.Represents ctx) : mirrorInput inp = ctx.mirrorInput := by
  unfold mirrorInput EvalContext.mirrorInput
  simp only [h.slice, h.aBc, h.aRam, chunkPointsAt_ofFn, Array.toList_ofFn,
    Widths.constraintChunks_eq, ← h.widths]
  congr 1
  refine List.map_congr_left fun ⟨u, c⟩ hm => ?_
  have hc := List.snd_lt_of_mem_zipIdx hm
  have hc' : c < (certifiedIndices (constraintChunks ctx.widths)).length := by
    rw [← h.widths]
    simpa only [certifiedPoints, List.length_map, Nat.add_zero, Nat.zero_add] using hc
  simp only
  rw [h.μ c hc']

/-! ## Derived values -/

omit [Inhabited F] in
theorem eqPts_points (h : inp.Represents ctx) :
    eqPts inp.points.τ (inp.points.ρ₁ ++ inp.points.r₁) = eq ctx.τ (Fin.append ctx.ρ₁ ctx.r₁) := by
  rw [h.τ, h.ρ₁, h.r₁, ofFn_append_ofFn, eqPts_ofFn]

omit [Inhabited F] in
theorem cycleWeight_eq (h : inp.Represents ctx) (w : CycleWeight) :
    cycleWeight inp w = ctx.cycleWeight w.toGroup := by
  cases w <;>
    simp only [cycleWeight, EvalContext.cycleWeight, CycleWeight.toGroup, h.r₃, h.r₄, h.r₅,
      h.r₆, eqPts_ofFn, eqIndex_ofFn, Array.toList_ofFn, nextFast_eq]

omit [Inhabited F] in
/-- The weight `eqIndex` at $a_{\rm ram}$ of every RAM word index is $\mathrm{eq}(a_{\rm ram},k)$,
the weight `valIoEval_eq` and `inputWordsEval_eq` take. -/
theorem eqIndex_aRam (h : inp.Represents ctx) (k : Fin (2 ^ Tables.logKRam ctx.widths)) :
    eqIndex inp.points.aRam k.val = eq ctx.aRam (bits k) := by
  rw [h.aRam, eqIndex_ofFn, EvalContext.eqAt]
  simp only [Nat.mod_eq_of_lt k.isLt]

/-- **Derived values.** Under `Inputs.Represents`, the route premise and the fold premise, the
runtime value of every derived id is `DerivedId.value`. The fold premise `hf` is the one of
`openBytecodeClaim_eq`; `bytecodeFolds_eq` discharges it for `bytecodeFolds inp`. -/
theorem derivedValue_eq (h : inp.Represents ctx) {routes : RouteEntries}
    (hr : RoutesAre routes ctx) {folds : Array F}
    (hf : folds = #[ctx.bytecodeFolds .router, ctx.bytecodeFolds .read,
      ctx.bytecodeFolds .value, ctx.bytecodeFolds .entry, ctx.bytecodeFolds .next])
    (d : DerivedId) :
    derivedValue inp (fun r => routes r.toLane) folds d = DerivedId.value ctx d := by
  rw [value_eq_formula]
  rcases d with d | d | ⟨r, d⟩ | d | d | d | d | d | d | d | d | d | d | d | d | d
  · cases d
    simp only [derivedValue, DerivedId.modelled, formula, OuterDerived.value, eqPts_points h,
      ↓reduceIte]
  · cases d with
    | routeWeight r =>
      simp only [derivedValue, DerivedId.modelled, formula, RouterShortDerived.value,
        routeWeight_eq h hr, ↓reduceIte]
    | controlOne =>
      simp only [derivedValue, DerivedId.modelled, formula, RouterShortDerived.value, ↓reduceIte,
        h.ρ₁, columnWeight_eq, h.laneA, h.laneB, h.θ]
      rfl
  · cases d with
    | eqCycle =>
      simp only [derivedValue, DerivedId.modelled, formula, RouterCycleDerived.value, ↓reduceIte,
        h.r₁, h.r₃, eqPts_ofFn]
    | wordWeight n =>
      simp only [derivedValue, DerivedId.modelled, formula, RouterCycleDerived.value]
      by_cases hn : n < 8
      · simp only [hn, decide_true, ↓reduceIte]
        cases r <;> simp only [wordWeight, EvalContext.wordWeight, h.slice, eqIndex_ofFn]
      · simp [hn]
    | oneWeight =>
      simp only [derivedValue, DerivedId.modelled, formula, RouterCycleDerived.value, ↓reduceIte]
      cases r <;> simp only [oneWeight, EvalContext.oneWeight, h.slice, eqIndex_ofFn]
      rfl
    | countWeight _ => rfl
  · cases d <;> simp [derivedValue, DerivedId.modelled, formula, ReadCheckingDerived.value,
      h.r₃, h.r₄, eqPts_ofFn]
  · cases d <;> simp [derivedValue, DerivedId.modelled, formula, ReadCheckingDerived.value,
      h.r₃, h.r₄, eqPts_ofFn]
  · cases d with
    | eqTau =>
      simp only [derivedValue, DerivedId.modelled, formula, OutputCheckDerived.value, ↓reduceIte,
        h.τOut, h.aRam, eqPts_ofFn]
    | ioMask =>
      simp only [derivedValue, DerivedId.modelled, formula, OutputCheckDerived.value, ↓reduceIte]
      rw [h.aRam, ioMaskEval_eq _ _ h.sized.2.2.2.2.2.2.2.2.2.2.2]
      refine congrArg (EvalContext.mleAt ctx.aRam) (funext fun k => ?_)
      rw [Tables.ioMask, ← h.pub, PublicData.ioMask_toRows]
      simp [ofBool]
    | valIo =>
      simp only [derivedValue, DerivedId.modelled, formula, OutputCheckDerived.value, ↓reduceIte]
      rw [h.logKRam, h.x, slicePt_ofFn, valIoEval_eq ctx.aRam _ (eqIndex_aRam h), ← h.pub]
      rfl
  · cases d <;> simp [derivedValue, DerivedId.modelled, formula, ValEvaluationDerived.value,
      h.r₄, h.r₅, Array.toList_ofFn, ltFast_eq]
  · cases d with
    | lt =>
      simp [derivedValue, DerivedId.modelled, formula, RamValEvaluationDerived.value,
        h.r₄, h.r₅, Array.toList_ofFn, ltFast_eq]
    | ramInitialInput =>
      simp only [derivedValue, DerivedId.modelled, formula, RamValEvaluationDerived.value,
        ↓reduceIte]
      rw [h.logKRam, h.x, slicePt_ofFn, inputWordsEval_eq ctx.aRam _ (eqIndex_aRam h)]
      exact congrArg (EvalContext.mleAt ctx.aRam) (funext fun k => by rw [← h.inputRam k]; rfl)
    | protectionWeight =>
      simp only [derivedValue, DerivedId.modelled, formula, RamValEvaluationDerived.value,
        ↓reduceIte]
      rw [h.aRam, protectionMask_eq, h.γProtect, h.protectedWords]
    | eqReadCycle =>
      simp only [derivedValue, DerivedId.modelled, formula, RamValEvaluationDerived.value,
        ↓reduceIte, h.r₄, h.r₅, eqPts_ofFn]
    | _ => simp [derivedValue, DerivedId.modelled]
  · cases d with
    | entryPc =>
      simp only [derivedValue, DerivedId.modelled, formula, BytecodeAddressDerived.value,
        ↓reduceIte, h.liftFast, ← h.pub]
      rfl
    | finalPc =>
      simp only [derivedValue, DerivedId.modelled, formula, BytecodeAddressDerived.value,
        ↓reduceIte, h.liftFast, ← h.pub, h.r₃, Array.toList_ofFn, List.prod_ofFn]
      rfl
    | eqFinal =>
      simp only [derivedValue, DerivedId.modelled, formula, BytecodeAddressDerived.value,
        ↓reduceIte, h.finalRow]
      cases ctx.pub.finalRow with
      | none => rfl
      | some f =>
        simp only [Option.map_some, h.aBc, eqIndex_ofFn, EvalContext.eqAt]
        congr 2
        exact Fin.ext (Nat.mod_eq_of_lt f.isLt)
    | haltCoefficient _ => simp [derivedValue, DerivedId.modelled]
    | straddleFold => simp [derivedValue, DerivedId.modelled]
  · cases d with
    | bytecodeFold w =>
      simp only [derivedValue, DerivedId.modelled, formula, BytecodeCycleDerived.value, ↓reduceIte,
        hf]
      cases w <;> rfl
    | weight w =>
      simp only [derivedValue, DerivedId.modelled, formula, BytecodeCycleDerived.value, ↓reduceIte,
        cycleWeight_eq h]
    | _ => simp [derivedValue, DerivedId.modelled]
  · cases d <;> simp [derivedValue, DerivedId.modelled, formula, RamRaProductDerived.value,
      h.r₄, h.r₅, h.r₆, eqPts_ofFn]
  · cases d with
    | posZero i =>
      simp only [derivedValue, DerivedId.modelled, formula, BitsReductionDerived.value]
      by_cases hi : i < 2
      · simp only [hi, decide_true, ↓reduceIte, dite_true, h.slice, eqIndex_ofFn]
        rfl
      · simp [hi]
    | columnWeight y =>
      simp only [derivedValue, DerivedId.modelled, formula, BitsReductionDerived.value,
        bitsColumnWeight_eq h, Layout.width]
      by_cases hy : y < 256 <;> simp [hy]
    | straddleColumns => simp [derivedValue, DerivedId.modelled]
  · simp [derivedValue, DerivedId.modelled]
  · cases d with
    | mirrorInput =>
      simp only [derivedValue, DerivedId.modelled, formula, ChunkMirrorDerived.value, ↓reduceIte,
        mirrorInput_represents h]
    | eqCycle =>
      simp only [derivedValue, DerivedId.modelled, formula, ChunkMirrorDerived.value, ↓reduceIte,
        h.r₃, h.r₆, eqPts_ofFn]
    | mirrorWeight c =>
      simp only [derivedValue, DerivedId.modelled, formula, ChunkMirrorDerived.value,
        h.chunkCount]
      by_cases hc : c < (certifiedIndices (constraintChunks ctx.widths)).length
      · simp only [hc, decide_true, ↓reduceIte, h.μ c hc]
      · simp [hc]
  · simp [derivedValue, DerivedId.modelled]
  · simp [derivedValue, DerivedId.modelled]

/-- `derivedValue_eq` over the canonical route entries of the input's own layout and lowest
address and the folds `bytecodeFolds inp`: the call site's `RoutesAre` is
`Inputs.Represents.routesAre` and its fold premise is `bytecodeFolds_eq`. -/
theorem derivedValue_canonical (h : inp.Represents ctx) (d : DerivedId) :
    derivedValue inp
        (fun r => Routes.canonical ⟨inp.widths.toChunkWidths, inp.lowestAddress.toNat⟩ r.toLane)
        (bytecodeFolds inp) d =
      DerivedId.value ctx d :=
  derivedValue_eq h h.routesAre (bytecodeFolds_eq h) d

/-! ## Challenge values -/

omit [Inhabited F] in
/-- **Challenge values.** Under `Inputs.Represents`, the runtime coefficient of every challenge
id is `ChallengeId.value`. -/
theorem challengeValue_eq (h : inp.Represents ctx) (c : ChallengeId) :
    challengeValue inp.points c = ChallengeId.value ctx c := by
  rw [challenge_value_eq_formula]
  rcases c with c | c | c | c | c | c | c | c | c | i <;> (try cases c) <;>
    simp [challengeValue, challengeFormula, ChallengeId.modelled, h.laneA, h.laneB]
  all_goals first
    | exact h.γRead _ rfl | exact h.γRamVal _ rfl | exact h.γBc _ rfl | exact h.γRamRa _ rfl
    | exact h.δ _ rfl

end Represents

end BinaryJoltQed.Exec
