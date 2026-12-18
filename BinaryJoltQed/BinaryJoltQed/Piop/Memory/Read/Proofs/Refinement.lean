import BinaryJoltQed.Piop.Memory.Read.Statements

/-!
# Agreement of the memory read batch with the executable verifier

## Main statements

* `memoryRead_refines`: proof of `MemoryReadRefines`.
* `memoryRead_decision_agreement`: proof of `MemoryReadDecisionAgreement`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Stages.Memory.Read
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- The public I/O mask and the two disjoint word segments evaluate to the protocol's tables. -/
private theorem public_io (admitted : Admitted) (aRam : Fin admitted.logKRam → F128)
    (p : Fin 6 → F128) :
    Exec.ioMaskEval (Array.ofFn aRam) (ioMemory admitted) =
        mleAt aRam (Tables.ioMask admitted.widths admitted.pub) ∧
      wordsEval admitted.inputWords (Array.ofFn aRam) (Array.ofFn p) +
        wordsEval admitted.outputWords (Array.ofFn aRam) (Array.ofFn p) =
        twoPartValue aRam p (Tables.valIo admitted.widths admitted.pub) := by
  let ctx : EvalContext F128 :=
    { logT := admitted.logT
      widths := admitted.widths
      dims := admitted.dims
      pub := admitted.pub
      inputRam := admitted.inputRam
      protectedWords := admitted.protectedWords
      lowestAddress := admitted.lowestAddress.toBitVec
      encoded := admitted.encoded
      pcRange := admitted.pcRange
      θ := Encoding.theta
      x := fun j => EvalContext.coord p j.val
      aRam := aRam
      τ := 0, ρ₁ := 0, r₁ := 0, r₃ := 0, τOut := 0, r₄ := 0, r₅ := 0, aBc := 0, r₆ := 0
      laneA := 0, laneB := 0, γRead := 0, γProtect := 0, γRamVal := 0, γBc := 0
      γRamRa := 0, δ := 0, μ := 0 }
  have hPublic : ctx.PublicAgrees admitted := ⟨rfl, rfl, rfl, HEq.rfl, HEq.rfl, rfl⟩
  have hBitPoint : ctx.p = p := by
    funext j
    simp [EvalContext.p, EvalContext.slice, EvalContext.coord, ctx, j.isLt,
      show j.val < 17 by omega]
  refine ⟨ioMask_eq admitted ctx hPublic, ?_⟩
  have hWords := valIoEval_eq admitted ctx hPublic fun _ h => admitted.outputWord_eq_zero h
  simp only [OutputCheckDerived.value, hBitPoint] at hWords
  refine hWords.trans ?_
  simp only [mleAt, lift, Finset.mul_sum, twoPartValue, mul_assoc]
  rfl

/-- The placement factors and public I/O terms give the executable terminal claim. -/
private theorem terminal_eq (admitted : Admitted) (input : In admitted.logT)
    (draws : Draws admitted.logKRam admitted.logT) (values : ReadValues)
    (aRam : Vector F128 admitted.logKRam) (r₄ : Vector F128 admitted.logT) :
    terminalClaim (ReadConfig.native admitted) (fun j => input.p[j]) (fun j => input.r₃[j])
        (fun j => draws.τ[j]) (fun j => draws.γ[j]) (fun j => draws.β[j])
        (fun j => aRam[j]) (fun j => r₄[j]) values =
      expected admitted input.p input.r₃ draws.τ draws.γ draws.β aRam r₄
        (wordsEval admitted.inputWords aRam.toArray input.p.toArray) values := by
  have hArray {n : ℕ} (v : Vector F128 n) :
      v.toArray = Array.ofFn (fun j : Fin n => v[j]) :=
    (congrArg Vector.toArray (Vector.ofFn_getElem (xs := v))).symm
  have hWeight {n : ℕ} (left right : Vector F128 n) :
      Exec.eqPts left.toArray right.toArray = Protocol.eq left.get right.get := by
    rw [hArray left, hArray right]
    exact Exec.eqPts_ofFn left.get right.get
  obtain ⟨hMask, hWords⟩ := public_io admitted aRam.get input.p.get
  unfold Admitted.outputWords at hWords
  let cycleWeight := Exec.eqPts input.r₃.toArray r₄.toArray
  let outputEval := (WordEvaluation.new aRam.toArray input.p.toArray).segment
    admitted.io.outputIndex admitted.statement.outputs
  change _ = draws.β[0] * registersScale aRam *
      (cycleWeight * (draws.γ[0] * values.rs1Ra + draws.γ[1] * values.rs2Ra +
        draws.γ[2] * values.rdWa) * values.registersVal) +
    draws.β[1] * (cycleWeight * values.ramRa * values.ramVal) +
    draws.β[2] * outputScale r₄ * (Exec.eqPts draws.τ.toArray aRam.toArray *
      Exec.ioMaskEval aRam.toArray (ioMemory admitted) *
      (values.ramFinal + (wordsEval admitted.inputWords aRam.toArray input.p.toArray + outputEval)))
  unfold cycleWeight outputEval
  rw [WordEvaluation.segment_eq_wordsEval, hWeight, hWeight, hArray aRam, hArray input.p]
  erw [hMask, hWords]
  simp only [terminalClaim, registerPlacementWeight, outputPlacementWeight, registersScale,
    outputScale, List.prod_take_ofFn, Finset.prod_filter, List.prod_ofFn, mul_assoc]
  rfl

/-- Fixing the free coordinates of a product appends the challenges in draw order. -/
private theorem fixed_point {count remaining : ℕ} (oracle : OracleBundle)
    (factors : oracle.Data → Fin 3 → (Fin count → Fin 2) → F128)
    (challenges : Fin remaining → F128) (fixed : FixedChallenges count remaining) :
    ((productSummand count oracle factors).fixStmts challenges fixed).val =
      fixed.val ++ List.ofFn challenges := by
  induction remaining with
  | zero => simp only [List.ofFn_zero, List.append_nil]; rfl
  | succ remaining ih =>
    refine (ih (Fin.tail challenges) ⟨fixed.val ++ [challenges 0],
      Spartan.length_append_singleton_add _ _ fixed.property⟩).trans ?_
    simp only [List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- The product records each challenge in its statement and leaves its oracles unchanged. -/
private theorem fixed_table {count remaining : ℕ} (oracle : OracleBundle)
    (factors : oracle.Data → Fin 3 → (Fin count → Fin 2) → F128)
    (challenges : Fin remaining → F128) (data : oracle.Data) :
    ((productSummand count oracle factors).fixOracles challenges).f data = data := by
  induction remaining with
  | zero => rfl
  | succ remaining ih => exact ih (Fin.tail challenges)

/-- At the last round, the two projections read exactly the executable point slices. -/
private theorem split_point (config : ReadConfig)
    (rs : Vector F128 (config.logKRam + config.logT)) :
    let fixed : FixedChallenges (config.logKRam + config.logT) 0 := ⟨rs.toList, by simp⟩
    pointAddress (config := config) fixed = (fun j => (addressPart rs)[j]) ∧
      pointCycle (config := config) fixed = (fun j => (cyclePart rs)[j]) := by
  constructor <;> funext j
  · simp [pointAddress, addressPart, List.getD_eq_getElem?_getD,
      show j.val < config.logKRam + config.logT by omega]
  · simp [pointCycle, cyclePart, List.getD_eq_getElem?_getD, j.isLt]

/-- The output point and values read directly from the replay transcript. -/
private def reported (admitted : Admitted) (input : In admitted.logT)
    (message : Stages.Memory.Read.Msg admitted.logKRam admitted.logT)
    (draws : Draws admitted.logKRam admitted.logT) : OutputStatement admitted :=
  ⟨fun j => input.p[j], fun j => (addressPart draws.rounds)[j],
    fun j => (cyclePart draws.rounds)[j], draws.γp, message.values⟩

/-- All cubic checks pass and the only remaining check compares the last claim to `expected`. -/
private theorem protocol_evaluation (admitted : Admitted) (input : In admitted.logT)
    (message : Stages.Memory.Read.Msg admitted.logKRam admitted.logT)
    (draws : Draws admitted.logKRam admitted.logT) (bits : BitTable admitted) :
    let evaluation :=
      (protocol admitted (protocolInput input)).eval bits (memoryReadTranscript message draws)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      claims input message draws (Fin.last _) =
        expected admitted input.p input.r₃ draws.τ draws.γ draws.β (addressPart draws.rounds)
          (cyclePart draws.rounds) (wordsEval admitted.inputWords (addressPart draws.rounds).toArray
            input.p.toArray) message.values) ∧
      evaluation.2 = (reported admitted input message draws, bits) := by
  let config := ReadConfig.native admitted
  let count := admitted.logKRam + admitted.logT
  let β := draws.β.get
  let γ := draws.γ.get
  let batch := members config (bitsOracle admitted) id input.p.get
    input.r₃.get draws.τ.get γ draws.γp
  let target := β ⬝ᵥ memberTargets γ input.rs1Value input.rs2Value input.rdPreValue input.ramReadValue
  have hTarget : target = initialClaim draws.γ draws.β input := by
    unfold target
    rw [dotProduct, Fin.sum_univ_three]
    change initialClaim draws.γ draws.β input + β 2 * 0 = _
    rw [mul_zero, add_zero]
  let fixed : FixedChallenges count 0 := ⟨draws.rounds.toList, by simp [count]⟩
  have hPoint (i : Fin 3) :
      (batch i).fixStmts (fun j => draws.rounds[j]) (initialStatement config) = fixed := by
    apply Subtype.ext
    unfold batch members
    erw [fixed_point, ofFn_getElem_eq_toList]
    rfl
  have hTable (i : Fin 3) :
      ((batch i).fixOracles (fun j => draws.rounds[j])).f bits = bits :=
    fixed_table _ _ _ _
  let statement : (Summand.sumOf batch).Stmt count := (β, fun _ => initialStatement config)
  let tables : (MemberTables (bitsOracle admitted)).Data := fun _ => bits
  have hRounds := cubic_rounds_agree (Summand.sumOf batch) target statement tables
    message.rounds draws.rounds
  generalize hEvaluation :
    ((Summand.sumOf batch).sumcheckWith ![0, 1] cubicCodec count Unit (target, statement)).eval
      tables (roundTranscript message.rounds draws.rounds) = result at hRounds
  obtain ⟨checks, last, data⟩ := result
  obtain ⟨hChecks, hOutput⟩ := hRounds
  dsimp only at hChecks hOutput
  unfold statement at hOutput
  erw [hTarget, Summand.sumOf_fixStmts, Summand.fixOracles_sumOf] at hOutput
  unfold tables at hOutput
  erw [funext hPoint, funext hTable] at hOutput
  cases hOutput
  dsimp only [«protocol», nativeProtocol, memoryReadTranscript, protocolInput]
  erw [Choreo.eval, Choreo.eval, Choreo.eval, Choreo.eval_bind, Choreo.eval_mapBundle, hEvaluation]
  dsimp only
  obtain ⟨hAddress, hCycle⟩ := split_point config draws.rounds
  erw [hAddress, hCycle]
  refine ⟨?_, rfl⟩
  rw [List.forall_mem_append, and_iff_right hChecks, ← terminal_eq]
  exact ⟨fun h => of_decide_eq_true (h _ List.mem_cons_self),
    fun hEquation check hMember => by
      obtain rfl := List.mem_singleton.mp hMember
      exact decide_eq_true hEquation⟩

/-- Every accepting replay of the executable verifier of the memory read batch passes every check
of `protocol` with the same output, for every attached witness table. -/
theorem memoryRead_refines : MemoryReadRefines := by
  intro admitted input message challenges draws output bits unused hReplay
  obtain ⟨-, ⟨_, _, hRounds⟩, hValues, hBit, hAddress, hCycle, hInput, -⟩ := run_replay hReplay
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted input message draws bits
  rw [hAddress] at hInput
  rw [hInput] at hRounds
  refine ⟨hDecision.mpr (rounds_claimChain hRounds), ?_⟩
  rw [hResult]
  simp only [protocolOutput, reported, hValues, hBit, hAddress, hCycle, and_self]

/-- Once the executable verifier of the memory read batch has drawn its challenges, it accepts
exactly when `protocol` does, and otherwise rejects at the final check. -/
theorem memoryRead_decision_agreement : MemoryReadDecisionAgreement := by
  intro admitted input message bits draws pointSchedule schedule finalClaim challenges
    afterPoint afterRegister afterProtection afterFirst afterSecond afterThird unused hPoint
    hRegister hProtection hFirst hSecond hThird hRounds
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted input message draws bits
  have hFinal : claims input message draws (Fin.last _) = finalClaim := rounds_claimChain hRounds
  rw [hFinal] at hDecision
  have hCoefficients : #v[draws.β[0], draws.β[1], draws.β[2]] = draws.β := by
    apply Vector.ext
    intro j hj
    interval_cases j <;> rfl
  have hVector {n : ℕ} (v : Vector F128 n) : Vector.ofFn (fun j : Fin n => v[j]) = v :=
    Vector.ofFn_getElem
  dsimp only
  simp only [List.all_eq_true, hDecision, hResult, replayOutput, reported, hVector]
  unfold run
  simp only [FS.runReplay_bind, absorbMsg, FS.runReplay, absorbValues, pure, hPoint, hRegister,
    hProtection, hFirst, hSecond, hThird, hCoefficients, hRounds, expected,
    WordEvaluation.segment_eq_wordsEval, Admitted.inputWords]
  split <;> rfl

end BinaryJoltQed.Piop.Memory.Read
