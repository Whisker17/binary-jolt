import ArkLib.ProofSystem.Sumcheck.ZeroCheck

/-!
# Checking a weighted quadratic equation after Sum-check

Consider a Sum-check over an equality-weighted summand whose value is $A B + C$ for three
factors $A$, $B$, $C$. After the last round no variables remain, and the final claim states
$s = w \cdot (A B + C)$ at the point of the verifier's challenges, where the weight $w$ collects
the equality polynomial and any scaling coefficient. In this step the prover sends the three
factor values $a$, $b$, $c$, and the verifier checks $s = w (a b + c)$. The three values become
claims for a later step to check.

## Main definitions

* `factorProtocolSpec`: three prover messages and no challenge.
* `reportFactors`: the protocol that reduces the final Sum-check claim to three value claims.
* `factorLanguage`: the true value claims.
* `FactorEquation`: the condition that the factors compute the summand.
* `ReportFactorsSound`: given `FactorEquation`, the step is round-by-round sound with error zero.

## Main results

* `report_factors_sound`: the step adds no soundness error.
-/

namespace BinaryJoltQed.Piop

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck

/-- The message types for `reportFactors`. The prover sends three elements of the field $F$
in succession, and the verifier draws no challenge. -/
abbrev factorProtocolSpec (F : Type) : OracleProtocolSpec :=
  OracleProtocolSpec.message F fun _ => OracleProtocolSpec.message F fun _ =>
    OracleProtocolSpec.message F fun _ => OracleProtocolSpec.done

variable {F : Type} [Field F] [DecidableEq F] (summand : Summand F 2) (checkName : String)
  (factors : summand.Stmt 0 → (summand.Oracle 0).Data → F × F × F)

/-- **Reporting the three factor values after Sum-check.** The input is the final claim of a
Sum-check over `summand.eqWeighted` with no variables left: a claimed sum $s$, the final
statement of `summand`, the weight $w$ and the empty point. The prover sends three values $a$,
$b$, $c$. The honest prover computes them with `factors` from the final statement and the
oracle data. The verifier accepts when $s = w (a b + c)$, a check it logs under `checkName`, and
outputs the final statement with the three values. The verifier queries no oracle, and the
oracles pass through unchanged. -/
def reportFactors :
    Choreo.OracleScript (F × summand.eqWeighted.Stmt 0) (summand.Oracle 0)
      (summand.Stmt 0 × F × F × F) (summand.Oracle 0) (factorProtocolSpec F) Unit Unit :=
  protocol
    input (claimedSum, (statement, weight, _)), oracles tables
    prover sends first : F := (factors statement tables).1
    prover sends second : F := (factors statement tables).2.1
    prover sends third : F := (factors statement tables).2.2
    verifier runs _ := Choreo.VerifierComp.check checkName
      (decide (claimedSum = weight * (first * second + third)))
    output (statement, first, second, third), oracles tables

/-- **Evaluating `reportFactors`.** On the messages `first`, `second` and `third`, every check
of the verifier passes exactly when `claimedSum = weight * (first * second + third)`. The output
is the final statement with the three values in message order, and the oracle data pass through
unchanged. -/
theorem eval_reportFactors (claimedSum : F) (statement : summand.Stmt 0) (weight : F)
    (emptyPoint : Fin 0 → F) (tables : (summand.Oracle 0).Data) (first second third : F) :
    let evaluation := (reportFactors summand checkName factors
      (claimedSum, statement, weight, emptyPoint)).eval tables ⟨first, second, third, ⟨⟩⟩
    ((∀ check ∈ evaluation.1, check.holds = true) ↔
      claimedSum = weight * (first * second + third)) ∧
    evaluation.2 = ((statement, first, second, third), tables) := by
  refine ⟨?_, rfl⟩
  exact ⟨fun hChecks => of_decide_eq_true (hChecks _ List.mem_cons_self),
    fun hEquation check hMember => by
      obtain rfl := List.mem_singleton.mp hMember
      exact decide_eq_true hEquation⟩

/-- The true output claims of `reportFactors`: the three reported values equal the values that
`factors` computes from the final statement and the oracle data. -/
def factorLanguage : Set ((summand.Stmt 0 × F × F × F) × (summand.Oracle 0).Data) :=
  {output | output.1.2 = factors output.1.1 output.2}

/-- The factors compute the summand: for every final statement, oracle data, weight $w$ and
claimed sum $s$, the final claim about `summand.eqWeighted` with no variables left holds exactly
when $w (A B + C) = s$, where $(A, B, C)$ are the values that `factors` computes. Equivalently,
the constant polynomial `summand.poly` with no variables left equals $A B + C$. -/
def FactorEquation : Prop :=
  ∀ (claimedSum : F) (statement : summand.Stmt 0) (weight : F) (emptyPoint : Fin 0 → F)
      (tables : (summand.Oracle 0).Data),
    ((claimedSum, (statement, weight, emptyPoint)), tables) ∈
        summand.eqWeighted.language ![0, 1] 0 ↔
      weight * ((factors statement tables).1 * (factors statement tables).2.1 +
        (factors statement tables).2.2) = claimedSum

/-- **Round-by-round soundness of `reportFactors`** with error zero, from the true final
claims about `summand.eqWeighted` to `factorLanguage`. The premise `FactorEquation` is needed:
the verifier's equation $s = w (a b + c)$ says something about the summand only if the summand
is $A B + C$ of these factors. Given it, a false final claim and three true values would fail the
verifier's equation, so an accepting prover must send a false value. No challenge is drawn, so no
error is charged. -/
def ReportFactorsSound : Prop :=
  FactorEquation summand factors →
    (Choreo.oracleVerifier (reportFactors summand checkName factors)).rbrSoundness
      (summand.eqWeighted.language ![0, 1] 0) (factorLanguage summand factors)
      (fun _ => 0)

/-- If the factors compute the summand, reporting the three factor values is round-by-round
sound with error zero. -/
theorem report_factors_sound : ReportFactorsSound summand checkName factors := by
  intro hEquation
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _
    fun ⟨⟨claimedSum, point, weight, empty⟩, tables⟩ hFalse => ?_
  refine .messageKeep fun first => .messageKeep fun second =>
    .messageKeep fun third => .done fun _ hAccept => hFalse ?_
  have hVerified := (Choreo.oracleVerifier_validAcceptance_iff
    (reportFactors summand checkName factors)
    (claimedSum, point, weight, empty) tables ⟨first, second, third, ⟨⟩⟩
    (factorLanguage summand factors)).mp hAccept
  apply (hEquation claimedSum point weight empty tables).mpr
  rw [← show (first, second, third) = factors point tables from hVerified.2]
  exact (of_decide_eq_true (hVerified.1 _ List.mem_cons_self)).symm

end BinaryJoltQed.Piop
