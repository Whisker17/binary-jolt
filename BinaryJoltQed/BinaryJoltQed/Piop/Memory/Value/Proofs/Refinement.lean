import BinaryJoltQed.Piop.CubicRounds
import BinaryJoltQed.Piop.Memory.Value.Statements

/-!
# Proofs of agreement with the executable verifier of the value evaluation

## Main definitions

This file defines nothing.

## Main statements

* `valueEvaluation_refines`: proof of `ValueEvaluationRefines`.
* `valueEvaluation_decision_agreement`: proof of `ValueEvaluationDecisionAgreement`.
-/

namespace BinaryJoltQed.Piop.Memory.Value

open Interactive Interaction Sumcheck
open Sumcheck.Impl.Representation (Message evaluate evaluate_ofFn)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.Memory.Value
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound decompress decompress_endpoints eval evalList)

/-- Horner evaluation of the executable coefficients agrees with ArkLib's power sum. -/
private theorem horner_evaluation {degree : ℕ} (coefficients : Vector F128 (degree + 1))
    (challenge : F128) :
    evaluate F128 degree (Message.ofFn fun i => coefficients[i]) challenge =
      eval coefficients challenge := by
  have hHorner {n : ℕ} (entries : Fin n → F128) :
      evalList (List.ofFn entries) challenge = ∑ i, entries i * challenge ^ (i : ℕ) := by
    induction n with
    | zero => simp [evalList]
    | succ n ih =>
      rw [List.ofFn_succ, Fin.sum_univ_succ]
      change entries 0 + challenge * evalList (List.ofFn (fun i : Fin n =>
        entries i.succ)) challenge = _
      rw [ih, Finset.mul_sum]
      simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ']
      exact congrArg (entries 0 + ·) (Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _)
  rw [evaluate_ofFn, eval, ← ofFn_getElem_eq_toList, hHorner]

/-- The Boolean sum and the four transmitted coefficients determine the same quartic. -/
private theorem quartic_evaluation (claim : F128) (message : CompressedRound 4)
    (challenge : F128) :
    evaluate F128 4 (quarticCodec.decode (Rule.grid ![0, 1]) claim
      (fun i => message.coeffs[i])) challenge = eval (decompress claim message) challenge := by
  let polynomial := Message.ofFn (deg := 4) fun i => (decompress claim message)[i]
  have hSum : (Rule.grid ![(0 : F128), 1]).apply polynomial = claim := by
    rw [Rule.apply_grid, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_zero]
    unfold polynomial
    rw [horner_evaluation, horner_evaluation, decompress_endpoints]
  have hEncode : quarticCodec.encode polynomial = (fun i : Fin 4 => message.coeffs[i]) := by
    funext i
    rw [Codec.omitCoeff_encode, Message.coeff_ofFn_fin]
    refine Fin.cases ?_ (fun index => ?_) i
    · rw [Fin.succAbove_ne_zero_zero (by decide : (1 : Fin 5) ≠ 0)]
      rfl
    · rw [Fin.succAbove_of_le_castSucc (1 : Fin 5) index.succ (by
        rw [Fin.le_iff_val_le_val, Fin.val_one, Fin.val_castSucc, Fin.val_succ]
        omega)]
      simp only [Fin.getElem_fin, Fin.val_succ, decompress, Vector.getElem_mk,
        List.getElem_toArray, List.getElem_cons_succ, CompressedRound.higher,
        List.getElem_tail, Vector.getElem_toList]
  have hLawful : quarticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have hDecode := hLawful polynomial
  rw [hSum, hEncode] at hDecode
  rw [hDecode]
  exact horner_evaluation _ _

/-- Each quartic round passes, advances the claim and appends its draw to the cycle point. -/
private theorem value_rounds (config : ValueConfig) {n : ℕ}
    (β : Fin 2 → F128) (statements : Fin 2 → MemberStatement config n)
    (witness : config.Oracle.Data) (messages : Fin n → CompressedRound 4)
    (challenges : Fin n → F128) (chain : Fin (n + 1) → F128)
    (hUpdate : ∀ i : Fin n, chain i.succ =
      eval (decompress (chain i.castSucc) (messages i)) (challenges i)) :
    let result := ((valueSummand config).sumcheckWith ![0, 1] quarticCodec n Unit
      (chain 0, β, statements)).eval witness (quarticRoundTranscript n messages challenges)
    (∀ check ∈ result.1, check.holds = true) ∧
      result.2.1.1 = chain (Fin.last n) ∧
      (result.2.1.2.2 0).2.val = (statements 0).2.val ++ List.ofFn challenges ∧
      result.2.2 = witness := by
  induction n with
  | zero => exact ⟨fun _ hMember => (nomatch hMember), rfl, (List.append_nil _).symm, rfl⟩
  | succ remaining ih =>
    let summand := valueSummand config
    let first : OracleTranscript quarticCodec.roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := summand.roundWith ![0, 1] quarticCodec remaining Unit (chain 0, β, statements)
    let next := summand.fixStmt (challenges 0) (β, statements)
    have hDetermines : quarticCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have hStep : round.eval witness first =
        ([⟨"sum", true⟩], (Fin.tail chain 0, next), witness) := by
      refine Prod.ext (summand.check_roundWith_of_determines ![0, 1] quarticCodec
        hDetermines remaining Unit (chain 0) (β, statements) witness
        (fun i => (messages 0).coeffs[i]) (challenges 0)) ?_
      unfold round first
      erw [Summand.eval_roundWith, Summand.eval_round, quartic_evaluation]
      exact congrArg (fun claim => ((claim, next), witness)) (hUpdate 0).symm
    have hFirst := Choreo.eval_bind round (summand.sumcheckWith ![0, 1] quarticCodec remaining Unit)
      witness first (quarticRoundTranscript remaining (Fin.tail messages) (Fin.tail challenges))
    rw [hStep] at hFirst
    have hTail := ih next.2 (Fin.tail messages) (Fin.tail challenges)
      (Fin.tail chain) (fun i => hUpdate i.succ)
    dsimp only
    erw [hFirst]
    refine ⟨List.forall_mem_append.mpr ⟨?_, hTail.1⟩, hTail.2.1, ?_, hTail.2.2.2⟩
    · intro check hMember
      obtain rfl := List.mem_singleton.mp hMember
      rfl
    · refine hTail.2.2.1.trans ?_
      change ((statements 0).2.val ++ [challenges 0]) ++ List.ofFn (Fin.tail challenges) = _
      rw [List.append_assoc, List.singleton_append, List.ofFn_succ]
      rfl

/-- The initial RAM opening is the sum of the two sparse evaluations used by replay. -/
private theorem initial_memory {admitted : Admitted}
    {input : ValueInput (ValueConfig.native admitted)}
    {executable : In admitted.logKRam admitted.logT}
    (hMatch : InputMatches admitted input executable) :
    initialMemoryAt (ValueConfig.native admitted) input.aRam input.p =
      executable.ramInitialInput + ramInitialImage admitted executable := by
  have hAddress := toArray_eq_ofFn (hMatch.aRam ▸ ofFn_getElem_eq_toList executable.aRam :
    List.ofFn input.aRam = executable.aRam.toList)
  have hBit := toArray_eq_ofFn (hMatch.p ▸ ofFn_getElem_eq_toList executable.p :
    List.ofFn input.p = executable.p.toList)
  rw [hMatch.ramInitialInput, ramInitialImage, WordEvaluation.image_eq_wordsEval,
    ← Admitted.imageWords, hAddress, hBit, wordsEval_eq admitted.logKRam_le _ _ admitted.inputWords
      (segmentWords_pairwise _ _), wordsEval_eq admitted.logKRam_le _ _ admitted.imageWords
      admitted.imageWords_pairwise, add_comm]
  simp only [initialMemoryAt, Protocol.EvalContext.mleAt, Admitted.wordAt_imageWords,
    Admitted.wordAt_inputWords, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [← mul_add, ← Exec.lift_xor, UInt64.toBitVec_xor]
  rfl

/-- With no port writes, the terminal expression uses exactly the replay weights and points. -/
private theorem terminal_value {admitted : Admitted}
    {input : ValueInput (ValueConfig.native admitted)}
    {executable : In admitted.logKRam admitted.logT}
    (hMatch : InputMatches admitted input executable) (draws : Draws admitted.logT)
    (values : Values) :
    terminalValue (ValueConfig.native admitted) input ![draws.γv, draws.γf] ![draws.βR, draws.βM]
      (fun i => draws.rounds[i]) values Fin.elim0 =
      expected draws.γv draws.γf draws.βR draws.βM executable.protectionWeight
        draws.rounds executable.r₄ values := by
  have hAddress := toArray_eq_ofFn (hMatch.aRam ▸ ofFn_getElem_eq_toList executable.aRam :
    List.ofFn input.aRam = executable.aRam.toList)
  have hCycles : List.ofFn input.r₄ = executable.r₄.toList := by
    rw [← hMatch.r₄, ofFn_getElem_eq_toList]
  have hPorts : (∑ port : Fin 0, (Fin.elim0 port : F128)) = 0 := Finset.sum_of_isEmpty _
  unfold terminalValue expected protectionWeightAt
  dsimp only
  rw [hPorts, mul_zero, add_zero, hMatch.protectionWeight, hAddress, Exec.protectionMask_eq,
    ← hCycles, ← ofFn_getElem_eq_toList draws.rounds, Exec.ltFast_eq, toArray_eq_ofFn hCycles,
    toArray_eq_ofFn (ofFn_getElem_eq_toList draws.rounds), Exec.eqPts_ofFn]
  rfl

/-- The two independent linear combinations produce the replay's starting claim. -/
private theorem starting_claim {admitted : Admitted}
    {input : ValueInput (ValueConfig.native admitted)}
    {executable : In admitted.logKRam admitted.logT}
    (hMatch : InputMatches admitted input executable) (draws : Draws admitted.logT) :
    let config := ValueConfig.native admitted
    let γ := ![draws.γv, draws.γf]
    let ramTarget := γ ⬝ᵥ fun i => (ramClaims config input i).1
    (![draws.βR, draws.βM] ⬝ᵥ fun i => (memberClaims config input γ ramTarget i).1) =
      draws.βR * executable.registersVal + draws.βM *
        ramInput executable (ramInitialImage admitted executable) draws.γv draws.γf := by
  simp only [dotProduct, Fin.sum_univ_two, memberClaims, ramClaims, Matrix.cons_val_zero,
    Matrix.cons_val_one, initial_memory hMatch, ramInput, hMatch.registersVal, hMatch.ramVal,
    hMatch.ramFinal]

/-- Only the terminal equality remains after batching and replaying the compressed rounds. -/
private theorem protocol_evaluation {admitted : Admitted}
    {input : ValueInput (ValueConfig.native admitted)}
    {executable : In admitted.logKRam admitted.logT}
    (hMatch : InputMatches admitted input executable) (message : Msg admitted.logT)
    (draws : Draws admitted.logT) (witness : BitTable admitted) :
    let evaluation := (Value.protocol (ValueConfig.native admitted) input).eval witness
      (valueTranscript message draws)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      claims admitted executable message draws (Fin.last _) =
        expected draws.γv draws.γf draws.βR draws.βM executable.protectionWeight
          draws.rounds executable.r₄ message.values) ∧
    evaluation.2 = (protocolOutput admitted ⟨message.values, executable.aRam, executable.p,
      draws.rounds⟩, witness) := by
  let config := ValueConfig.native admitted
  let γ := ![draws.γv, draws.γf]
  let β := ![draws.βR, draws.βM]
  let statements : Fin 2 → MemberStatement config admitted.logT :=
    fun _ => (⟨input, γ⟩, ⟨[], Nat.zero_add _⟩)
  let target := draws.βR * executable.registersVal + draws.βM *
    ramInput executable (ramInitialImage admitted executable) draws.γv draws.γf
  have hRounds := value_rounds config β statements witness (fun i => message.rounds[i])
    (fun i => draws.rounds[i]) (claimChain target message.rounds draws.rounds)
    (claimChain_succ target message.rounds draws.rounds)
  rw [claimChain_zero] at hRounds
  generalize hRoundEvaluation :
    ((valueSummand config).sumcheckWith ![0, 1] quarticCodec admitted.logT Unit
      (target, β, statements)).eval witness (quarticRoundTranscript admitted.logT
        (fun i => message.rounds[i]) (fun i => draws.rounds[i])) = result at hRounds
  obtain ⟨checks, ⟨finalClaim, weights, final⟩, table⟩ := result
  obtain ⟨hChecks, hFinal, hFixed, hTable⟩ := hRounds
  dsimp only at hChecks hFinal hFixed hTable
  subst finalClaim table
  have hPoint : (final 0).2.point = (fun i => draws.rounds[i]) := by
    funext i
    simp only [statements, List.nil_append] at hFixed
    simp only [FixedCycles.point, hFixed, List.getElem_ofFn]
    rfl
  dsimp only [Value.protocol, valueTranscript]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [CoreDefinitions.independentGenerator]
  rw [starting_claim hMatch draws]
  erw [Choreo.eval_bind, hRoundEvaluation]
  dsimp only
  rw [List.nil_append, List.nil_append, List.forall_mem_append, and_iff_right hChecks]
  change ((∀ check ∈ [Choreo.VerifierCheck.mk "memory value" (decide
    (claims admitted executable message draws (Fin.last _) =
      terminalValue config input γ β (final 0).2.point message.values Fin.elim0))],
      check.holds = true) ↔ _) ∧
    ((⟨input.aRam, input.p, (final 0).2.point, message.values, Fin.elim0⟩ :
      ValueOutput config), witness) = _
  rw [hPoint, terminal_value hMatch draws message.values]
  simp only [List.mem_singleton, forall_eq, decide_eq_true_eq, protocolOutput, hMatch.aRam,
    hMatch.p, true_and]
  rfl

/-- Every accepting replay of the executable verifier of the value evaluation passes every check
of the protocol's verifier with the same outputs, for every attached witness table. -/
theorem valueEvaluation_refines : ValueEvaluationRefines := by
  intro admitted input executable message challenges draws output witness unused hMatch hReplay
  obtain ⟨⟨_, _, hRounds⟩, rfl⟩ := run_replay hReplay
  obtain ⟨hDecision, hOutput⟩ := protocol_evaluation hMatch message draws witness
  exact ⟨hDecision.mpr (rounds_claimChain hRounds), congrArg Prod.fst hOutput,
    congrArg Prod.snd hOutput⟩

/-- Once the executable verifier of the value evaluation has drawn all its challenges, it accepts
exactly when the protocol's verifier does, with the same outputs, and otherwise rejects at the
terminal check. -/
theorem valueEvaluation_decision_agreement : ValueEvaluationDecisionAgreement := by
  intro admitted input executable message witness draws finalClaim challenges afterγv afterγf
    afterβR afterβM unused hMatch hγv hγf hβR hβM hRounds
  obtain ⟨hDecision, hOutput⟩ := protocol_evaluation hMatch message draws witness
  have hFinal : claims admitted executable message draws (Fin.last _) = finalClaim :=
    rounds_claimChain hRounds
  rw [hFinal] at hDecision
  dsimp only
  simp only [List.all_eq_true, hDecision, hOutput, replayOutput, protocolOutput,
    Fin.getElem_fin, Vector.ofFn_getElem]
  unfold run
  simp only [FS.runReplay_bind, absorbValues, Values.toList, absorbMsg, pure, FS.runReplay,
    hγv, hγf, hβR, hβM, hRounds]
  split <;> rfl

end BinaryJoltQed.Piop.Memory.Value
