import BinaryJoltQed.Piop.CubicRounds
import BinaryJoltQed.Piop.Router.Slots.Statements

/-!
# Proofs that the executable verifier refines the router slots batch

## Main results

* `routerSlots_refines`: proof of `RouterSlotsRefines`.
* `routerSlots_decision_agreement`: proof of `RouterSlotsDecisionAgreement`.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction Sumcheck
open Sumcheck.Impl.Representation (Message evaluate evaluate_ofFn)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.Router.Slots
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound decompress decompress_endpoints eval evalList)

/-- ArkLib and the executable verifier evaluate a quadratic in the same coefficient order. -/
private theorem evaluate_quadratic (coefficients : Vector F128 3) (x : F128) :
    evaluate F128 2 (Message.ofFn (fun i => coefficients[i])) x = eval coefficients x := by
  rw [evaluate_ofFn, Fin.sum_univ_three, eval, ← ofFn_getElem_eq_toList]
  simp only [List.ofFn_succ, List.ofFn_zero, evalList, List.foldr_cons, List.foldr_nil]
  change coefficients[0] * x ^ 0 + coefficients[1] * x ^ 1 + coefficients[2] * x ^ 2 =
    coefficients[0] + x * (coefficients[1] + x * (coefficients[2] + x * 0))
  ring

/-- The Boolean sum and the two transmitted coefficients determine the decompressed quadratic. -/
private theorem decode_quadratic (claim : F128) (message : CompressedRound 2) :
    quadraticCodec.decode (Rule.grid ![0, 1]) claim (fun i => message.coeffs[i]) =
      Message.ofFn (deg := 2) (fun i => (decompress claim message)[i]) := by
  let polynomial := Message.ofFn (deg := 2) (fun i => (decompress claim message)[i])
  have hSum : (Rule.grid ![(0 : F128), 1]).apply polynomial = claim := by
    rw [Rule.apply_grid, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_zero]
    unfold polynomial
    rw [evaluate_quadratic, evaluate_quadratic, decompress_endpoints]
  have hEncode : quadraticCodec.encode polynomial = (fun i : Fin 2 => message.coeffs[i]) := by
    funext i
    rw [Codec.omitCoeff_encode, Message.coeff_ofFn_fin]
    fin_cases i
    · rfl
    · change (decompress claim message)[2] = message.coeffs[1]
      simp only [decompress, Vector.getElem_mk, List.getElem_toArray, List.getElem_cons_succ,
        CompressedRound.higher, List.getElem_tail, Vector.getElem_toList]
  have hLawful : quadraticCodec.Lawful (Rule.grid ![0, 1]) :=
    (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have hDecode := hLawful polynomial
  rw [hSum, hEncode] at hDecode
  exact hDecode

/-- Compressed quadratic rounds pass all checks and follow the executable claim recurrence. -/
private theorem quadratic_rounds_agree (summand : Summand F128 2) {n : ℕ}
    (statement : summand.Stmt n) (tables : (summand.Oracle n).Data)
    (messages : Fin n → CompressedRound 2) (challenges : Fin n → F128)
    (chain : Fin (n + 1) → F128)
    (hUpdate : ∀ i : Fin n, chain i.succ =
      eval (decompress (chain i.castSucc) (messages i)) (challenges i)) :
    let evaluation :=
      (summand.sumcheckWith ![0, 1] quadraticCodec n Unit (chain 0, statement)).eval
        tables (quadraticRoundTranscript n messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((chain (Fin.last n), summand.fixStmts challenges statement),
        (summand.fixOracles challenges).f tables) := by
  induction n with
  | zero => exact ⟨fun _ hMember => (nomatch hMember), rfl⟩
  | succ remaining inductionHypothesis =>
    let first : OracleTranscript quadraticCodec.roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := summand.roundWith ![0, 1] quadraticCodec remaining Unit (chain 0, statement)
    have hDetermines : quadraticCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have hStep : round.eval tables first = ([⟨"sum", true⟩],
        (Fin.tail chain 0, summand.fixStmt (challenges 0) statement),
        (summand.fixOracle (challenges 0)).f tables) := by
      refine Prod.ext (summand.check_roundWith_of_determines ![0, 1] quadraticCodec
        hDetermines remaining Unit (chain 0) statement tables
        (fun i => (messages 0).coeffs[i]) (challenges 0)) ?_
      unfold round first
      rw [Summand.eval_roundWith, Summand.eval_round, decode_quadratic (chain 0) (messages 0),
        evaluate_quadratic]
      exact congrArg (fun next => ((next, summand.fixStmt (challenges 0) statement),
        (summand.fixOracle (challenges 0)).f tables)) (hUpdate 0).symm
    have hFirst := Choreo.eval_bind round
      (summand.sumcheckWith ![0, 1] quadraticCodec remaining Unit) tables first
      (quadraticRoundTranscript remaining (Fin.tail messages) (Fin.tail challenges))
    rw [hStep] at hFirst
    have hTail := inductionHypothesis (summand.fixStmt (challenges 0) statement)
      ((summand.fixOracle (challenges 0)).f tables) (Fin.tail messages) (Fin.tail challenges)
      (Fin.tail chain) (fun i => hUpdate i.succ)
    dsimp only
    erw [hFirst]
    exact ⟨List.forall_mem_cons.mpr ⟨rfl, hTail.1⟩, hTail.2⟩

/-- Each round appends its challenge to the slot point and leaves the witness table intact. -/
private theorem fix_slots (admitted : Admitted) {n : ℕ} (statement : SlotStatement admitted n)
    (challenges : Fin n → F128) (bits : BitTable admitted) :
    let summand := slotSummand (NativeRouting.base admitted)
    (summand.fixStmts challenges statement).fixed = statement.fixed ++ List.ofFn challenges ∧
      (summand.fixOracles challenges).f bits = bits := by
  induction n with
  | zero => simp only [List.ofFn_zero, List.append_nil]; exact ⟨rfl, rfl⟩
  | succ remaining inductionHypothesis =>
    have hTail := inductionHypothesis (statement.fix (challenges 0)) (Fin.tail challenges)
    refine ⟨hTail.1.trans ?_, hTail.2⟩
    simp only [SlotStatement.fix, List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- A leading challenge selects the continuation that evaluates the remaining transcript. -/
private theorem eval_challenge {C : Type} {scope : Choreo.OracleScope} {Out : OracleBundle}
    {P Q A : Type} {rest : OracleProtocolSpec}
    (next : C → Choreo .oracle scope Out P Q A rest) (data : scope.bundle.Data)
    (draw : C) (tail : OracleTranscript rest) :
    (Choreo.challenge C next).eval data
        (Generic.Transcript.append (OracleProtocolSpec.challenge C OracleProtocolSpec.done)
          (fun _ => rest) ⟨draw, ⟨⟩⟩ tail) = (next draw).eval data tail :=
  rfl

/-- With the base routing, the final fold equation is exactly the executable comparison. -/
private theorem fold_equation (admitted : Admitted) (input : In admitted.logT)
    (message : Router.Slots.Msg) (draws : Draws) :
    draws.β * (sumRouters fun router =>
      (NativeRouting.base admitted).routeWeight (protocolInput admitted input).rowPoint
        ![draws.laneA, draws.laneB] (fun i => draws.rounds[i]) router *
        foldOf message.folds router) =
      expected admitted draws.laneA draws.laneB (rowPoint input) draws.β draws.rounds
        message.folds := by
  have hArray : Array.ofFn (fun i : Fin slotCount => draws.rounds[i]) = draws.rounds.toArray := by
    rw [← List.toArray_ofFn, ofFn_getElem_eq_toList, Vector.toArray_toList]
  simp only [NativeRouting.base, hArray]
  rfl

/-- The rounds leave only the fold check, and the output records the draws and reported folds. -/
private theorem protocol_evaluation (admitted : Admitted) (input : In admitted.logT)
    (message : Router.Slots.Msg) (draws : Draws) (bits : BitTable admitted) :
    let evaluation :=
      («protocol» admitted (NativeRouting.base admitted) (protocolInput admitted input)).eval bits
        (routerSlotsTranscript message draws)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      claims input message draws (Fin.last _) =
        expected admitted draws.laneA draws.laneB (rowPoint input) draws.β draws.rounds
          message.folds) ∧
      evaluation.2 = (protocolOutput admitted input draws ⟨message.folds, draws.rounds⟩, bits) := by
  let summand := slotSummand (NativeRouting.base admitted)
  let lanes := ![draws.laneA, draws.laneB]
  let statement := initialStatement (protocolInput admitted input) lanes draws.β
  let initialClaim := draws.β * slotClaim (protocolInput admitted input) lanes
  let point := fun i : Fin slotCount => draws.rounds[i]
  have hRounds := quadratic_rounds_agree summand statement bits (fun i => message.rounds[i])
    point (claimChain initialClaim message.rounds draws.rounds)
    (claimChain_succ initialClaim message.rounds draws.rounds)
  rw [claimChain_zero] at hRounds
  obtain ⟨hFixed, hTable⟩ := fix_slots admitted statement point bits
  have hPoint : (summand.fixStmts point statement).point = point := by
    funext i
    change (summand.fixStmts point statement).fixed = List.ofFn point at hFixed
    simp only [SlotStatement.point, hFixed, List.getElem_ofFn]
  obtain ⟨hChecks, hOutput⟩ := hRounds
  rw [hTable] at hOutput
  have pair {X Y : Type} {result : X × Y} {output : Y} (h : result.2 = output) :
      result = (result.1, output) := Prod.ext rfl h
  have hRoundEvaluation := pair hOutput
  dsimp only [«protocol», nativeProtocol, routerSlotsTranscript]
  erw [eval_challenge, eval_challenge, Choreo.eval_bind, hRoundEvaluation]
  dsimp only
  rw [hPoint]
  refine ⟨?_, rfl⟩
  rw [List.forall_mem_append, and_iff_right hChecks, ← fold_equation]
  exact ⟨fun h => of_decide_eq_true (h _ List.mem_cons_self),
    fun hEquation check hMember => by
      obtain rfl := List.mem_singleton.mp hMember
      exact decide_eq_true hEquation⟩

/-- Every accepting replay of the executable verifier passes every check of `protocol`, with the
same output. -/
theorem routerSlots_refines : RouterSlotsRefines := by
  intro admitted input message challenges draws output bits unused hReplay
  obtain ⟨⟨_, _, hRounds⟩, hFolds, hPoint⟩ := run_replay hReplay
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted input message draws bits
  refine ⟨hDecision.mpr (rounds_claimChain hRounds), ?_⟩
  dsimp only
  rw [hResult]
  simp only [protocolOutput, hFolds, hPoint, and_self]

/-- Converting the protocol output back restores the five folds in wire order and the point. -/
private theorem replay_output (admitted : Admitted) (input : In admitted.logT)
    (draws : Draws) (folds : Vector F128 5) :
    replayOutput (protocolOutput admitted input draws ⟨folds, draws.rounds⟩) =
      ⟨folds, draws.rounds⟩ := by
  have hFolds : #v[folds[0], folds[1], folds[2], folds[3], folds[4]] = folds := by
    ext i hi
    interval_cases i <;> rfl
  simp only [replayOutput, protocolOutput, foldOf, hFolds]
  exact congrArg (Out.mk folds) (Vector.ofFn_getElem (xs := draws.rounds))

/-- Absorbing the reported folds consumes no challenges during replay. -/
private theorem replay_absorbValues (values challenges : List F128) :
    (absorbValues (ε := StageError) values).runReplay challenges = .ok ((), challenges) := by
  induction values with
  | nil => rfl
  | cons value values inductionHypothesis =>
    simp only [absorbValues, FS.runReplay_bind, absorbMsg, FS.runReplay, inductionHypothesis]

/-- Once the executable verifier has drawn its challenges, it accepts exactly when `protocol`
does, and otherwise rejects at the final check. -/
theorem routerSlots_decision_agreement : RouterSlotsDecisionAgreement := by
  intro admitted input message bits draws finalClaim challenges afterLaneA afterLaneB
    afterCoefficient unused hLaneA hLaneB hCoefficient hRounds
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted input message draws bits
  have hFinal : claims input message draws (Fin.last _) = finalClaim := rounds_claimChain hRounds
  rw [hFinal] at hDecision
  dsimp only
  simp only [List.all_eq_true, hDecision, hResult, replay_output]
  unfold run
  simp only [FS.runReplay_bind, absorbMsg, FS.runReplay, hLaneA, hLaneB, hCoefficient, hRounds]
  split
  · rw [FS.runReplay_bind, replay_absorbValues]
    rfl
  · rfl

end BinaryJoltQed.Piop.Router.Slots
