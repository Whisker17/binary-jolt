import ArkLib.ProofSystem.Sumcheck.CodecLoop
import BinaryJoltQed.Piop.CubicCodec
import BinaryJoltQed.Verifier.Stages.Batch

/-!
# Compressed cubic Sum-check rounds in both verifiers

In a compressed round the prover sends every coefficient of the round polynomial except the
linear one, and the verifier recovers it from the current claimed sum (`cubicCodec`). This file
shows that ArkLib's Sum-check verifier with this message format and the executable verifier
(`Verifier.Sumcheck`) compute the same sequence of claims from the same messages and
challenges.

## Main definitions

* `roundTranscript`: the transcript of ArkLib's Sum-check built from the executable verifier's
  round messages and challenges.
* `CubicRoundsAgree`: on that transcript, every round check of ArkLib's verifier passes and its
  final claim, statement and oracles are those of the executable verifier.

## Main results

* `cubic_rounds_agree`: the two verifiers agree on every sequence of cubic round messages and
  challenges.
-/

namespace BinaryJoltQed.Piop

open Interactive Interaction Sumcheck
open Sumcheck.Impl.Representation (Message evaluate evaluate_ofFn)
open BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages

/-- Horner evaluation of $n$ coefficients in ascending order gives the sum of the terms
$\text{coefficient}_i X^i$ at the challenge, with $i$ starting at zero. -/
private theorem horner_eq_sum {n : ℕ} (coefficients : Fin n → F128) (challenge : F128) :
    evalList (List.ofFn coefficients) challenge =
      ∑ i, coefficients i * challenge ^ (i : ℕ) := by
  induction n with
  | zero => simp [evalList]
  | succ n inductionHypothesis =>
    rw [List.ofFn_succ, Fin.sum_univ_succ]
    change coefficients 0 + challenge * evalList (List.ofFn (fun i : Fin n =>
      coefficients i.succ)) challenge = _
    rw [inductionHypothesis, Finset.mul_sum]
    simp only [Fin.val_zero, pow_zero, mul_one, Fin.val_succ, pow_succ']
    exact congrArg (coefficients 0 + ·) (Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _)

/-- Listing the entries of a vector `v` by increasing index gives `v.toList`. -/
theorem ofFn_getElem_eq_toList {α : Type} {n : ℕ} (v : Vector α n) :
    List.ofFn (fun i : Fin n => v[i]) = v.toList := by
  rw [← Vector.toList_ofFn]
  exact congrArg Vector.toList (Vector.ofFn_getElem (xs := v))

/-- The executable verifier and the interactive verifier evaluate the same polynomial at
every challenge when given its full coefficient vector in ascending order. -/
private theorem evaluate_coefficients {degree : ℕ} (coefficients : Vector F128 (degree + 1))
    (challenge : F128) :
    evaluate F128 degree (Message.ofFn (fun i => coefficients[i])) challenge =
      eval coefficients challenge := by
  rw [evaluate_ofFn, eval, ← ofFn_getElem_eq_toList, horner_eq_sum]

/-- Decompression gives the same round polynomial as the interactive decoder.
Positive degree guarantees a linear coefficient. The Boolean sum fixes that coefficient
uniquely because $0^1 + 1^1 = 1$, including in characteristic two. -/
private theorem decompress_eq_decode {degree : ℕ} [NeZero degree] (claimedSum : F128)
    (message : CompressedRound degree) :
    Message.ofFn (deg := degree) (fun i => (decompress claimedSum message)[i]) =
      (Codec.omitCoeff (1 : Fin (degree + 1))).decode (Rule.grid ![0, 1]) claimedSum
        (fun i => message.coeffs[i]) := by
  cases degree with
  | zero => exact (NeZero.ne 0 rfl).elim
  | succ higherCount =>
    have hLinearIndex : (1 : Fin (higherCount + 2)) ≠ 0 := by
      intro hEqual
      have hValues := congrArg Fin.val hEqual
      simp only [Fin.val_one, Fin.val_zero] at hValues
      contradiction
    let polynomial := Message.ofFn (deg := higherCount + 1)
      (fun i => (decompress claimedSum message)[i])
    have hSum : (Rule.grid ![(0 : F128), 1]).apply polynomial = claimedSum := by
      rw [Rule.apply_grid, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_zero]
      unfold polynomial
      rw [evaluate_coefficients, evaluate_coefficients, decompress_endpoints]
    have hEncode : (Codec.omitCoeff 1).encode polynomial =
        (fun i : Fin (higherCount + 1) => message.coeffs[i]) := by
      funext i
      rw [Codec.omitCoeff_encode, Message.coeff_ofFn_fin]
      refine Fin.cases ?_ (fun index => ?_) i
      · rw [Fin.succAbove_ne_zero_zero hLinearIndex]
        simp only [Fin.getElem_fin, Fin.val_zero, decompress, Vector.getElem_mk,
          List.getElem_toArray, List.getElem_cons_zero, CompressedRound.constant]
      · rw [Fin.succAbove_of_le_castSucc (1 : Fin (higherCount + 2)) index.succ (by
          rw [Fin.le_iff_val_le_val, Fin.val_one, Fin.val_castSucc, Fin.val_succ]
          omega)]
        simp only [Fin.getElem_fin, Fin.val_succ, decompress, Vector.getElem_mk,
          List.getElem_toArray, List.getElem_cons_succ, CompressedRound.higher,
          List.getElem_tail, Vector.getElem_toList]
    have hLawful : (Codec.omitCoeff (1 : Fin (higherCount + 2))).Lawful
        (Rule.grid ![(0 : F128), 1]) :=
      (Codec.omitCoeff_lawful_iff _ _).mpr
        (Rule.coeffWeight_boolean_of_ne_zero hLinearIndex)
    have hDecode := hLawful polynomial
    rw [hSum, hEncode] at hDecode
    exact hDecode.symm

/-- The transcript of $n$ cubic rounds in draw order. Each message contains the constant,
quadratic and cubic coefficients. Only the verifier needs the running claim to decode them.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
private def transcriptFromFunctions : (n : ℕ) → (Fin n → CompressedRound 3) →
    (Fin n → F128) → OracleTranscript (cubicCodec.sumcheckProtocolSpec n)
  | 0, _, _ => ⟨⟩
  | remaining + 1, messages, challenges =>
    ⟨(fun i => (messages 0).coeffs[i]), challenges 0,
      transcriptFromFunctions remaining (Fin.tail messages) (Fin.tail challenges)⟩

/-- The transcript of $n$ rounds of ArkLib's Sum-check with `cubicCodec`, built from the
executable verifier's $n$ compressed cubic round messages (the coefficients $p_0, p_2, p_3$) and
its $n$ challenges: round $i$ is message $i$ followed by challenge $i$. The transcript holds no
claimed sums, since the verifier recomputes them.
`crates/binary-jolt-verifier/src/sumcheck.rs::RoundEvidence::reduce` -/
def roundTranscript {n : ℕ} (messages : Vector (CompressedRound 3) n)
    (challenges : Vector F128 n) : OracleTranscript (cubicCodec.sumcheckProtocolSpec n) :=
  transcriptFromFunctions n (fun i => messages[i]) (fun i => challenges[i])

/-- If each of the $n$ rounds updates the claim by evaluating its decompressed polynomial,
the protocol passes every check, returns the last claim and fixes the variables in draw
order. Each Boolean sum check passes because decompression chooses the omitted linear
coefficient so that the sum over $\{0, 1\}$ equals the claim. -/
private theorem rounds_pass_of_recurrence (summand : Summand F128 3) {n : ℕ}
    (statement : summand.Stmt n) (tables : (summand.Oracle n).Data)
    (messages : Fin n → CompressedRound 3) (challenges : Fin n → F128)
    (claims : Fin (n + 1) → F128)
    (hUpdate : ∀ i : Fin n, claims i.succ =
      eval (decompress (claims i.castSucc) (messages i)) (challenges i)) :
    let evaluation := (summand.sumcheckWith ![0, 1] cubicCodec n Unit (claims 0, statement)).eval
      tables (transcriptFromFunctions n messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((claims (Fin.last n), summand.fixStmts challenges statement),
        (summand.fixOracles challenges).f tables) := by
  induction n with
  | zero => exact ⟨fun _ hMember => (nomatch hMember), rfl⟩
  | succ remaining inductionHypothesis =>
    let first : OracleTranscript cubicCodec.roundProtocolSpec :=
      ⟨(fun i => (messages 0).coeffs[i]), challenges 0, ⟨⟩⟩
    let round := summand.roundWith ![0, 1] cubicCodec remaining Unit (claims 0, statement)
    have hDetermines : cubicCodec.Determines (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_determines_iff _ _).mpr
        (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    have hStep : ∃ checks : List Choreo.VerifierCheck,
        round.eval tables first = (checks,
          (Fin.tail claims 0, summand.fixStmt (challenges 0) statement),
          (summand.fixOracle (challenges 0)).f tables) ∧
        ∀ check ∈ checks, check.holds = true := by
      refine ⟨_, Prod.ext (summand.check_roundWith_of_determines ![0, 1] cubicCodec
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
    have hFirst := Choreo.eval_bind round (summand.sumcheckWith ![0, 1] cubicCodec remaining Unit)
      tables first (transcriptFromFunctions remaining (Fin.tail messages) (Fin.tail challenges))
    rw [hStep] at hFirst
    have hTail := inductionHypothesis (summand.fixStmt (challenges 0) statement)
      ((summand.fixOracle (challenges 0)).f tables) (Fin.tail messages) (Fin.tail challenges)
      (Fin.tail claims) (fun i => hUpdate i.succ)
    dsimp only
    erw [hFirst]
    exact ⟨List.forall_mem_append.mpr ⟨hPass, hTail.1⟩, hTail.2⟩

/-- ArkLib's Sum-check verifier and the executable verifier agree on compressed cubic rounds.
For every summand of degree three, starting claim $s$, statement, oracle data, $n$ round messages
and $n$ challenges, ArkLib's verifier with `cubicCodec` on `roundTranscript`:
* passes every round check $p(0) + p(1) = s_i$;
* ends with the claim that the executable verifier computes (`claimChain`, the sequence of
  claims $s_{i+1} = p_i(r_i)$ starting from $s$);
* outputs the statement and oracle data with the $n$ challenges fixed, in draw order.

The final check against the reported factor values is not part of the rounds. -/
def CubicRoundsAgree : Prop :=
  ∀ {n : ℕ} (summand : Summand F128 3) (claimedSum : F128) (statement : summand.Stmt n)
    (tables : (summand.Oracle n).Data) (messages : Vector (CompressedRound 3) n)
    (challenges : Vector F128 n),
    let evaluation := (summand.sumcheckWith ![0, 1] cubicCodec n Unit (claimedSum, statement)).eval
      tables (roundTranscript messages challenges)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((claimChain claimedSum messages challenges (Fin.last n),
        summand.fixStmts (fun i => challenges[i]) statement),
        (summand.fixOracles (fun i => challenges[i])).f tables)

/-- ArkLib's Sum-check verifier with `cubicCodec` and the executable verifier agree on every
sequence of compressed cubic rounds. -/
theorem cubic_rounds_agree : CubicRoundsAgree := by
  intro n summand claimedSum statement tables messages challenges
  have hRounds := rounds_pass_of_recurrence summand statement tables
    (fun i => messages[i]) (fun i => challenges[i]) (claimChain claimedSum messages challenges)
    (claimChain_succ claimedSum messages challenges)
  rw [claimChain_zero] at hRounds
  exact hRounds

end BinaryJoltQed.Piop
