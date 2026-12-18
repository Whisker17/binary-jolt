import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.CubicRounds
import BinaryJoltQed.Piop.Router.Cycles.Statements

/-!
# Agreement of the executable verifier with the router cycle Sum-check

## Main statements

* `routerCycles_refines`: proof of `RouterCyclesRefines`.
* `routerCycles_decision_agreement`: proof of `RouterCyclesDecisionAgreement`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open Interactive Interaction Sumcheck CoreDefinitions
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.Router.Cycles
  (Values In Msg Draws run initialClaim expected claims run_replay)
open BinaryJoltQed.Verifier.Sumcheck (CompressedRound decompress eval)
open private decompress_eq_decode evaluate_coefficients from BinaryJoltQed.Piop.CubicRounds

/-- The quintic rounds pass their checks and follow the executable recurrence in draw order. -/
private theorem quintic_rounds (summand : Summand F128 5) {n : ℕ}
    (statement : summand.Stmt n) (tables : (summand.Oracle n).Data)
    (messages : Fin n → CompressedRound 5) (challenges : Fin n → F128)
    (chain : Fin (n + 1) → F128)
    (hUpdate : ∀ i : Fin n, chain i.succ =
      eval (decompress (chain i.castSucc) (messages i)) (challenges i)) :
    let evaluation := (summand.sumcheckWith ![0, 1] quinticCodec n Unit (chain 0, statement)).eval
      tables (quinticRoundTranscriptOfFunctions n messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((chain (Fin.last n), summand.fixStmts challenges statement),
        (summand.fixOracles challenges).f tables) := by
  induction n with
  | zero => exact ⟨fun _ hMember => (nomatch hMember), rfl⟩
  | succ remaining inductionHypothesis =>
    let first : OracleTranscript quinticCodec.roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := summand.roundWith ![0, 1] quinticCodec remaining Unit (chain 0, statement)
    have hDetermines : quinticCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr
        (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have hStep : round.eval tables first = ([⟨"sum", true⟩],
        (Fin.tail chain 0, summand.fixStmt (challenges 0) statement),
        (summand.fixOracle (challenges 0)).f tables) := by
      refine Prod.ext (summand.check_roundWith_of_determines ![0, 1] quinticCodec
        hDetermines remaining Unit (chain 0) statement tables
        (fun i => (messages 0).coeffs[i]) (challenges 0)) ?_
      unfold round first
      rw [Summand.eval_roundWith, Summand.eval_round,
        ← decompress_eq_decode (chain 0) (messages 0), evaluate_coefficients]
      exact congrArg (fun nextClaim => ((nextClaim, summand.fixStmt (challenges 0) statement),
        (summand.fixOracle (challenges 0)).f tables)) (hUpdate 0).symm
    have hFirst := Choreo.eval_bind round (summand.sumcheckWith ![0, 1] quinticCodec remaining Unit)
      tables first (quinticRoundTranscriptOfFunctions remaining (Fin.tail messages)
        (Fin.tail challenges))
    rw [hStep] at hFirst
    have hTail := inductionHypothesis (summand.fixStmt (challenges 0) statement)
      ((summand.fixOracle (challenges 0)).f tables) (Fin.tail messages) (Fin.tail challenges)
      (Fin.tail chain) (fun i => hUpdate i.succ)
    dsimp only
    erw [hFirst]
    refine ⟨List.forall_mem_append.mpr ⟨?_, hTail.1⟩, hTail.2⟩
    intro check hMember
    obtain rfl := List.mem_singleton.mp hMember
    rfl

/-- Each member appends the round challenges to its fixed coordinates in draw order. -/
private theorem fixed_coordinates {admitted : Admitted} (input : Input admitted) (k : Fin 5)
    {remaining : ℕ} (challenges : Fin remaining → F128)
    (fixed : FixedCycleCoordinates admitted remaining) :
    ((memberSummand admitted input k).fixStmts challenges fixed).val =
      fixed.val ++ List.ofFn challenges := by
  induction remaining with
  | zero => simp only [List.ofFn_zero, List.append_nil]; rfl
  | succ remaining inductionHypothesis =>
    refine (inductionHypothesis (Fin.tail challenges) ⟨fixed.val ++ [challenges 0],
      Spartan.length_append_singleton_add _ _ fixed.property⟩).trans ?_
    simp only [List.ofFn_succ, List.append_assoc, List.singleton_append]
    rfl

/-- The cycle point read from member zero is the vector of round challenges. -/
private theorem fixed_point {admitted : Admitted} (input : Input admitted)
    (challenges : Vector F128 admitted.logT) :
    cyclePointOf (input := input) (fun k => (memberSummand admitted input k).fixStmts
      (fun i => challenges[i]) (FixedCycleCoordinates.initial admitted)) =
      fun i => challenges[i] := by
  have hFixed : (memberSummand admitted input 0).fixStmts (fun i => challenges[i])
      (FixedCycleCoordinates.initial admitted) =
      (⟨challenges.toList, by simp⟩ : FixedCycleCoordinates admitted 0) := by
    apply Subtype.ext
    erw [fixed_coordinates, ofFn_getElem_eq_toList]
    rfl
  funext i
  dsimp only [cyclePointOf]
  erw [hFixed]
  simp only [FixedCycleCoordinates.toPoint, Vector.getElem_toList, Fin.getElem_fin]

/-- Substitution in a cycle member leaves its copy of the witness table unchanged. -/
private theorem fixed_table {admitted : Admitted} (input : Input admitted) (k : Fin 5)
    {remaining : ℕ} (challenges : Fin remaining → F128) (witness : BitTable admitted) :
    ((memberSummand admitted input k).fixOracles challenges).f witness = witness := by
  induction remaining with
  | zero => rfl
  | succ remaining inductionHypothesis => exact inductionHypothesis (Fin.tail challenges)

/-- The executable terminal expression factors the common cycle equality out of the five terms. -/
private theorem terminal_sum {n : ℕ} (x : Vector F128 17) (r₁ r₃ : Vector F128 n)
    (β : Vector F128 5) (values : Values) :
    ∑ k : Fin 5, β[k] * (Protocol.eq (fun i => r₁[i]) (fun i => r₃[i]) *
      memberOutput (fun i => x[i]) values k) = expected x r₁ r₃ β values := by
  have hArray {m : ℕ} (v : Vector F128 m) :
      v.toArray = Array.ofFn (fun i : Fin m => v[i]) := by
    rw [← List.toArray_ofFn, ofFn_getElem_eq_toList, Vector.toArray_toList]
  simp_rw [mul_left_comm _ (Protocol.eq _ _), ← Finset.mul_sum]
  simp only [expected, hArray, Exec.slicePt_ofFn, Exec.eqIndex_ofFn, Exec.eqPts_ofFn,
    Fin.sum_univ_five, memberOutput, Fin.sum_univ_eight, variantWordValues, variantWordWeight,
    variantOneWeight, memoryWordWeight, compareWordWeight, compareOneWeight, branchWordWeight]
  refine congrArg (Protocol.eq (fun i : Fin n => r₁[i]) (fun i => r₃[i]) * ·) ?_
  norm_num
  rw [mul_right_comm _ values.pos1 values.shiftKind, mul_right_comm _ values.pos0 values.shiftKind,
    mul_right_comm _ values.pos0 values.accessKind, mul_right_comm _ values.pos1 values.keyKind,
    mul_right_comm _ values.pos0 values.keyKind]

/-- Only the terminal equation remains after the rounds, and the witness passes through. -/
private theorem protocol_evaluation (admitted : Admitted) (input : In admitted.logT)
    (message : Msg admitted.logT) (draws : Draws admitted.logT) (witness : BitTable admitted) :
    let evaluation := («protocol» admitted (protocolInput admitted input)).eval witness
      (routerCyclesTranscript message draws)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      claims input message draws (Fin.last _) =
        expected input.x input.r₁ draws.rounds draws.β message.values) ∧
    evaluation.2 = (protocolOutput admitted ⟨message.values, input.x, draws.rounds⟩, witness) := by
  let statement := protocolInput admitted input
  let summand := Summand.sumOf (memberSummand admitted statement)
  let start : summand.Stmt admitted.logT :=
    (fun k => draws.β[k], fun _ => FixedCycleCoordinates.initial admitted)
  let tables : (summand.Oracle admitted.logT).Data := fun _ => witness
  have hRounds := quintic_rounds summand start tables (fun i => message.rounds[i])
    (fun i => draws.rounds[i]) (claims input message draws)
    (claimChain_succ (initialClaim draws.β input.folds) message.rounds draws.rounds)
  unfold claims at hRounds
  rw [claimChain_zero] at hRounds
  obtain ⟨hChecks, hOutput⟩ := hRounds
  unfold start summand tables at hOutput
  erw [Summand.sumOf_fixStmts, Summand.fixOracles_sumOf] at hOutput
  simp only [fixed_table] at hOutput
  have pair {X Y : Type} {result : X × Y} {output : Y} (h : result.2 = output) :
      result = (result.1, output) := Prod.ext rfl h
  have hRoundEvaluation := pair hOutput

  have hInitial : (fun k : Fin 5 => draws.β[k]) ⬝ᵥ (fun k => input.folds[k]) =
      initialClaim draws.β input.folds := by
    rw [dotProduct, Fin.sum_univ_five]
    rfl
  dsimp only [«protocol», routerCyclesTranscript]
  erw [Choreo.eval_bind, Batching.eval_combineClaims]
  dsimp only [independentGenerator, initialClaims, protocolInput]
  erw [Choreo.eval_bind, Choreo.eval_mapBundle]
  rw [hInitial]
  erw [hRoundEvaluation]
  dsimp only

  let point := cyclePointOf (input := statement) (fun k =>
    (memberSummand admitted statement k).fixStmts (fun i => draws.rounds[i])
      (FixedCycleCoordinates.initial admitted))
  let lastClaim := claims input message draws (Fin.last _)
  change ((∀ check ∈ _ ++ [Choreo.VerifierCheck.mk "router cycles" (decide
        (lastClaim = ∑ k : Fin 5, draws.β[k] * (Protocol.eq (fun i => input.r₁[i]) point *
          memberOutput (fun i => input.x[i]) message.values k)))], check.holds = true) ↔ _) ∧
    ((⟨fun i => input.x[i], point, message.values⟩ : Output admitted), witness) = _
  have hPoint : point = fun i => draws.rounds[i] := fixed_point statement draws.rounds
  rw [hPoint]
  refine ⟨?_, rfl⟩
  rw [List.forall_mem_append, and_iff_right hChecks, ← terminal_sum]
  exact ⟨fun h => of_decide_eq_true (h _ List.mem_cons_self),
    fun hEquation check hMember => by
      obtain rfl := List.mem_singleton.mp hMember
      exact decide_eq_true hEquation⟩

/-- Every accepting replay of the executable verifier passes every check of the protocol's
verifier with the same outputs. -/
theorem routerCycles_refines : RouterCyclesRefines := by
  intro admitted input message challenges draws output witness unused hReplay
  obtain ⟨⟨_, _, hRounds⟩, hValues, hSlot, hCycle⟩ := run_replay hReplay
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted input message draws witness
  refine ⟨hDecision.mpr (rounds_claimChain hRounds), ?_⟩
  dsimp only
  rw [hResult]
  simp only [protocolOutput, hValues, hSlot, hCycle, and_self]

/-- Absorbing the input folds or the output values consumes no replay challenges. -/
private theorem replay_absorbValues (values challenges : List F128) :
    (absorbValues (ε := StageError) values).runReplay challenges = .ok ((), challenges) := by
  induction values with
  | nil => rfl
  | cons value values inductionHypothesis =>
    rw [absorbValues, FS.runReplay_bind]
    exact inductionHypothesis

/-- A single replay draw consumes the head of the challenge list. -/
private theorem replay_challenge (value : F128) (rest : List F128) :
    (challenge (ε := StageError)).runReplay (value :: rest) = .ok (value, rest) := by
  rfl

/-- Once the executable verifier has drawn all its challenges, it accepts exactly when the
protocol's verifier does, with the same outputs, and otherwise rejects at the terminal check. -/
theorem routerCycles_decision_agreement : RouterCyclesDecisionAgreement := by
  intro admitted input message witness draws finalClaim afterCoefficients unused hRounds
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation admitted input message draws witness
  have hFinal : claims input message draws (Fin.last _) = finalClaim := rounds_claimChain hRounds
  rw [hFinal] at hDecision
  have hList : draws.β.toList =
      [draws.β[0], draws.β[1], draws.β[2], draws.β[3], draws.β[4]] := by
    rw [← ofFn_getElem_eq_toList]
    simp only [List.ofFn_succ, List.ofFn_zero]
    rfl
  have hVector : #v[draws.β[0], draws.β[1], draws.β[2], draws.β[3], draws.β[4]] = draws.β := by
    apply Vector.toList_inj.mp
    exact hList.symm
  have output : replayOutput admitted (protocolOutput admitted
        ⟨message.values, input.x, draws.rounds⟩) = ⟨message.values, input.x, draws.rounds⟩ := by
    simp only [replayOutput, protocolOutput]
    exact congrArg₂ (Verifier.Stages.Router.Cycles.Out.mk message.values)
      (Vector.ofFn_getElem (xs := input.x)) (Vector.ofFn_getElem (xs := draws.rounds))
  dsimp only
  simp only [List.all_eq_true, hDecision, hResult, output, hList, List.cons_append,
    List.nil_append]
  unfold run
  simp only [FS.runReplay_bind, replay_absorbValues, replay_challenge, hVector, hRounds]
  split
  · rw [FS.runReplay_bind, replay_absorbValues]
    rfl
  · rfl

end BinaryJoltQed.Piop.Router.Cycles
