import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.CubicRounds
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Mirror
import BinaryJoltQed.Piop.Memory.Bytecode.Statements

/-!
# Proofs of agreement between the executable bytecode stage and the protocol

## Main statements

* `bytecode_refines`: proof of `BytecodeRefines`.
* `bytecode_decision_agreement`: proof of `BytecodeDecisionAgreement`.
* `bytecode_halt_rejection`: proof of `BytecodeHaltRejection`.
* `bytecode_carried_agree`: proof of `BytecodeCarriedAgree`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages.Memory.Bytecode

open private decompress_eq_decode evaluate_coefficients from BinaryJoltQed.Piop.CubicRounds
open private fixed_address reportClaim afterScale from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Mirror
open private columnsAt_opening run_replay_columns from BinaryJoltQed.Verifier.Stages.Memory.Bytecode

/-- The quadratic verifier passes each round and follows the decompressed claim recurrence. -/
private theorem quadratic_rounds_of_recurrence (summand : Summand F128 2) {n : ℕ}
    (statement : summand.Stmt n) (tables : (summand.Oracle n).Data)
    (messages : Fin n → CompressedRound 2) (challenges : Fin n → F128)
    (claims : Fin (n + 1) → F128)
    (hUpdate : ∀ i : Fin n, claims i.succ =
      eval (decompress (claims i.castSucc) (messages i)) (challenges i)) :
    let evaluation := (summand.sumcheckWith ![0, 1] quadraticCodec n Unit (claims 0, statement)).eval
      tables (quadraticRoundTranscript n messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((claims (Fin.last n), summand.fixStmts challenges statement),
        (summand.fixOracles challenges).f tables) := by
  induction n with
  | zero => exact ⟨fun _ hMember => (nomatch hMember), rfl⟩
  | succ remaining inductionHypothesis =>
    let first : OracleTranscript quadraticCodec.roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := summand.roundWith ![0, 1] quadraticCodec remaining Unit (claims 0, statement)
    have hDetermines : quadraticCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr
        (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have hStep : ∃ checks : List Choreo.VerifierCheck,
        round.eval tables first = (checks,
          (Fin.tail claims 0, summand.fixStmt (challenges 0) statement),
          (summand.fixOracle (challenges 0)).f tables) ∧
        ∀ check ∈ checks, check.holds = true := by
      refine ⟨_, Prod.ext (summand.check_roundWith_of_determines ![0, 1] quadraticCodec
        hDetermines remaining Unit (claims 0) statement tables
        (fun i => (messages 0).coeffs[i]) (challenges 0)) ?_, ?_⟩
      · unfold round first
        rw [Summand.eval_roundWith, Summand.eval_round,
          ← decompress_eq_decode (claims 0) (messages 0), evaluate_coefficients]
        exact congrArg (fun nextClaim => ((nextClaim, summand.fixStmt (challenges 0) statement),
          (summand.fixOracle (challenges 0)).f tables)) (hUpdate 0).symm
      · intro check hMember
        obtain rfl := List.mem_singleton.mp hMember
        rfl
    obtain ⟨checks, hStep, hPass⟩ := hStep
    have hFirst := Choreo.eval_bind round (summand.sumcheckWith ![0, 1] quadraticCodec remaining Unit)
      tables first (quadraticRoundTranscript remaining (Fin.tail messages) (Fin.tail challenges))
    rw [hStep] at hFirst
    have hTail := inductionHypothesis (summand.fixStmt (challenges 0) statement)
      ((summand.fixOracle (challenges 0)).f tables) (Fin.tail messages) (Fin.tail challenges)
      (Fin.tail claims) (fun i => hUpdate i.succ)
    dsimp only
    erw [hFirst]
    exact ⟨List.forall_mem_append.mpr ⟨hPass, hTail.1⟩, hTail.2⟩

variable {admitted : Admitted} {record : InputStatement admitted}
  {input : In admitted.logKRam admitted.logT}

/-- The catalogue context has the stage's public data, coefficients and address point. -/
private theorem context_agrees (points : Points admitted) (draws : Draws admitted.logKBytecode) :
    Agrees (bytecodeContext admitted points (fun i => draws.γ[i]) (fun i => draws.rounds[i]))
      admitted draws := by
  refine ⟨⟨rfl, rfl, rfl, HEq.rfl, HEq.rfl, rfl⟩, rfl, ?_, ofFn_getElem_eq_toList _⟩
  intro k _
  change coeff (Vector.ofFn (fun i => draws.γ[i])) k = coeff draws.γ k
  exact congrArg (fun v => coeff v k) (Vector.ofFn_getElem (xs := draws.γ))

/-- The three shared points suffice for the executable verifier's input agreement. -/
private theorem input_agrees (hMatch : InputMatches admitted record input)
    (draws : Draws admitted.logKBytecode) :
    InputAgrees admitted
      (bytecodeContext admitted record.points (fun i => draws.γ[i]) (fun i => draws.rounds[i]))
      input :=
  ⟨hMatch.2.1, hMatch.2.2.1, hMatch.2.2.2⟩

/-- The fifteen matching claims give the same starting sum before scaling by β. -/
private theorem input_claim_agrees (hMatch : InputMatches admitted record input)
    (draws : Draws admitted.logKBytecode) :
    inputClaim admitted record (fun i => draws.γ[i]) =
      Verifier.Stages.Memory.Bytecode.inputClaim admitted input draws.γBc := by
  rw [inputClaim_eq (input_agrees hMatch draws) (context_agrees record.points draws), ev_input]
  unfold inputClaim inputClaimOf
  rw [hMatch.1]
  rfl

/-- At every round point the stage opens the multilinear extensions of the public columns. -/
private theorem columns_agree (hMatch : InputMatches admitted record input)
    (draws : Draws admitted.logKBytecode) (y : Fin 256) :
    (columnsAt (draws.inputs admitted input) draws.rounds.toArray)[y] =
      columnAt admitted (fun i => draws.rounds[i]) y := by
  have hRows := rowsAgree (input_agrees hMatch draws) (context_agrees record.points draws)
  have hOpening := columnsAt_opening hRows admitted.bytecodeFits hRows.aBc y
  exact Option.some.inj (hOpening.symm.trans (bytecodeColumn_specOpening _ y))

/-- The stage sums the first 45 columns in the same order as the protocol. -/
private theorem lane_sum_agrees (cols : Vector F128 256) :
    laneSum cols = ∑ y : Fin Batches.variantLanes,
      cols[Fin.castLE (by decide : Batches.variantLanes ≤ 256) y] := by
  rw [laneSum, ← List.sum_ofFn]
  apply congrArg List.sum
  refine List.ext_getElem (by simp) ?_
  intro i hi _
  have hBound : i < cols.toArray.size := by
    simp only [List.length_map, List.length_range, Batches.variantLanes] at hi
    rw [Vector.size_toArray]
    omega
  rw [List.getElem_map, List.getElem_range, List.getElem_ofFn, column, Array.getD_eq_getD_getElem?,
    getElem?_pos cols.toArray i hBound]
  rfl

/-- The final-row equality weight and the public lane sum give the stage's expected claim. -/
private theorem terminal_agrees (hMatch : InputMatches admitted record input)
    (draws : Draws admitted.logKBytecode) (z : F128) :
    terminalValue admitted (fun i => draws.γ[i]) draws.β z (fun i => draws.rounds[i]) =
      expected admitted (draws.γBc .kappa) draws.β z draws.rounds
        (columnsAt (draws.inputs admitted input) draws.rounds.toArray) := by
  have hContext := context_agrees record.points draws
  have hFinal : Exec.eqIndex draws.rounds.toArray (finalIndex admitted) =
      eqFinalAt admitted (fun i => draws.rounds[i]) := by
    rw [← Vector.toArray_toList, ← hContext.point, List.toArray_ofFn, Exec.eqIndex_ofFn]
    rw [eqAt_finalIndex hContext.pub, BytecodeAddressDerived.value, eqFinalAt, eqFinalOf]
    dsimp only [bytecodeContext]
    cases admitted.pub.finalRow <;> rfl
  have hKappa : bytecodeCoefficient (fun i => draws.γ[i]) .kappa = draws.γBc .kappa :=
    hContext.γBc .kappa rfl
  rw [terminalValue, terminalValueOf, hKappa, expected,
    hFinal, lane_sum_agrees]
  simp only [columns_agree hMatch draws]

/-- Absorbing the input or output values consumes no replay challenges. -/
private theorem replay_absorb_values (values challenges : List F128) :
    (absorbValues (ε := StageError) values).runReplay challenges = .ok ((), challenges) := by
  induction values with
  | nil => rfl
  | cons value values ih =>
    simpa only [absorbValues, FS.runReplay_bind, absorbMsg, FS.runReplay] using ih

/-- Replay returns exactly the address claim, columns, point and folds of `stageOutput`. -/
private theorem replay_output {message : Msg admitted.logKBytecode}
    {draws : Draws admitted.logKBytecode} {output : Out admitted.logKBytecode}
    {drawList unused : List F128}
    (hReplay : (run admitted input message).runReplay drawList = .ok ((draws, output), unused)) :
    output = stageOutput admitted input message draws := by
  obtain ⟨_, _, hClaim, hColumns, hPoint, hFolds⟩ := run_replay_columns hReplay
  change Out.mk output.addressClaim output.columns output.aBc output.folds = _
  rw [hClaim, hColumns, hPoint, hFolds]
  rfl

/-- With a valid final row, only the comparison with the stage's expected claim can fail. -/
private theorem protocol_evaluation (hMatch : InputMatches admitted record input)
    (hHalt : haltCheck admitted = true) (message : Msg admitted.logKBytecode)
    (draws : Draws admitted.logKBytecode) (bits : BitTable admitted) :
    let evaluation := (protocol admitted record).eval bits (bytecodeTranscript message draws)
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      claims admitted input message draws (Fin.last _) =
        expected admitted (draws.γBc .kappa) draws.β message.addressClaim draws.rounds
          (columnsAt (draws.inputs admitted input) draws.rounds.toArray)) ∧
    evaluation.2 =
      (protocolOutput admitted record.points draws (stageOutput admitted input message draws), bits) := by
  let γ : Fin 17 → F128 := fun i => draws.γ[i]
  let r : Fin admitted.logKBytecode → F128 := fun i => draws.rounds[i]
  let S := addressSummand admitted record.points γ draws.β
  let target := draws.β * inputClaim admitted record γ
  let tr := quadraticRoundTranscript admitted.logKBytecode (fun i => message.rounds[i]) r
  have hRounds := quadratic_rounds_of_recurrence S (initialCoordinates admitted) bits
    (fun i => message.rounds[i]) r (claimChain target message.rounds draws.rounds)
    (claimChain_succ target message.rounds draws.rounds)
  rw [claimChain_zero] at hRounds
  obtain ⟨hFixed, hTable⟩ := fixed_address record bits γ draws.β r (initialCoordinates admitted)
  have hPoint : addressPoint (S.fixStmts r (initialCoordinates admitted)) = r := by
    have hCoords : S.fixStmts r (initialCoordinates admitted) =
        (⟨List.ofFn r, by simp⟩ : AddressCoordinates admitted 0) := Subtype.ext hFixed
    rw [hCoords]
    funext i
    simp [addressPoint]
  generalize hEval : (S.sumcheckWith ![0, 1] quadraticCodec admitted.logKBytecode Unit
    (target, initialCoordinates admitted)).eval bits tr = result at hRounds
  obtain ⟨checks, last, table⟩ := result
  obtain ⟨hChecks, hResult⟩ := hRounds
  dsimp only at hResult hChecks
  rw [hTable] at hResult
  cases hResult
  let tail := Generic.Transcript.append (quadraticCodec.sumcheckProtocolSpec admitted.logKBytecode)
    (fun _ => addressClaimProtocolSpec) tr ⟨message.addressClaim, ⟨⟩⟩
  have hProtocol : (protocol admitted record).eval bits (bytecodeTranscript message draws) =
      let rest := (afterScale record γ draws.β).eval bits tail
      (⟨"final row halts", decide (haltCheck admitted = true)⟩ :: rest.1, rest.2) := rfl
  dsimp only
  rw [hProtocol]
  unfold afterScale tail
  erw [Choreo.eval_bind, hEval]
  dsimp only
  have hReport (c : F128) (a : AddressCoordinates admitted 0) :
      (reportClaim record.points γ draws.β (c, a)).eval bits ⟨message.addressClaim, ⟨⟩⟩ =
        ([⟨"bytecode read address", decide
            (c = terminalValue admitted γ draws.β message.addressClaim (addressPoint a))⟩],
          ⟨record.points, γ, addressPoint a, message.addressClaim⟩, bits) := rfl
  have hLast : claimChain target message.rounds draws.rounds =
      claims admitted input message draws := by
    unfold target γ
    rw [input_claim_agrees hMatch draws]
    rfl
  erw [hReport, hPoint, hLast]
  refine ⟨?_, rfl⟩
  have hExpected := terminal_agrees hMatch draws message.addressClaim
  simp only [List.forall_mem_cons, List.forall_mem_append, hHalt, decide_eq_true_eq, true_and]
  erw [hExpected, and_iff_right hChecks, and_iff_left (by simp)]

/-- Every accepting replay of the executable stage passes every check of the protocol's verifier
with the same outputs. -/
theorem bytecode_refines : BytecodeRefines := by
  intro admitted record input message drawList draws output bits unused hMatch hReplay
  obtain ⟨hHalt, ⟨_, _, hRounds⟩, _⟩ := run_replay hReplay
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation hMatch hHalt message draws bits
  refine ⟨hDecision.mpr (rounds_claimChain hRounds), ?_⟩
  dsimp only
  rw [hResult, replay_output hReplay]
  exact ⟨rfl, rfl⟩

/-- Once the last comparison is known, absorbing the reported values leaves the remaining
challenges untouched. A mismatch returns the bytecode stage's error. -/
private theorem replay_report {Output : Type} (agrees : Prop) [Decidable agrees]
    (values : List F128) (result : Output) (unused : List F128) :
    (do
      unless agrees do failWith (.outputMismatch 6)
      absorbValues values
      pure result : FS StageError Output).runReplay unused =
      if agrees then .ok (result, unused) else .error (.stage (.outputMismatch 6)) := by
  split
  · rw [FS.runReplay_bind, replay_absorb_values]
    rfl
  · rfl

/-- Once the executable stage has drawn all its challenges, it accepts exactly when the protocol's
verifier does, with the same outputs, and otherwise rejects at the terminal check. -/
theorem bytecode_decision_agreement : BytecodeDecisionAgreement := by
  intro admitted record input message bits draws finalClaim drawList afterCoefficients afterβ
    unused hMatch hCoefficients hβ hRounds
  have hHalt : haltCheck admitted = true := by
    unfold drawHostChallenges at hCoefficients
    obtain ⟨_, _, hCheck, _⟩ := runReplay_bind_ok hCoefficients
    exact haltCheck_of_replay hCheck
  obtain ⟨hDecision, hResult⟩ := protocol_evaluation hMatch hHalt message draws bits
  have hLast : claims admitted input message draws (Fin.last _) = finalClaim :=
    rounds_claimChain hRounds
  rw [hLast] at hDecision
  refine ⟨?_, congrArg Prod.fst hResult⟩
  simp only [List.all_eq_true, hDecision, run, verifyPrepared, FS.runReplay_bind,
    replay_absorb_values, hCoefficients, hβ, hRounds, Draws.γBc, Draws.inputs]
  exact replay_report _ _ (draws, stageOutput admitted input message draws) unused

/-- Both verifiers reject a final row that does not halt. -/
theorem bytecode_halt_rejection : BytecodeHaltRejection := by
  intro admitted hHalt
  constructor
  · intro input message drawList
    simp only [run, drawHostChallenges, checkHalt, hHalt, Bool.false_eq_true, ↓reduceIte]
    rfl
  · intro record bits transcript
    refine ⟨⟨"final row halts", decide (haltCheck admitted = true)⟩, List.mem_cons_self .., ?_⟩
    simp [hHalt]

/-- The executable stage's carried columns and folds are the values that the protocol computes. -/
theorem bytecode_carried_agree : BytecodeCarriedAgree := by
  intro admitted record input message drawList draws output unused hMatch hReplay
  have hOutput := replay_output hReplay
  have hCarried := (run_sound admitted input message _ (input_agrees hMatch draws)
    (context_agrees record.points draws) hReplay).2.2.2.2.2
  subst output
  exact ⟨rfl, columns_agree hMatch draws, hCarried.folds⟩

end BinaryJoltQed.Piop.Memory.Bytecode
