import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Languages
import BinaryJoltQed.Piop.ScaleClaim

/-!
# Messages and challenges of the configured opening

The direct opening draws nothing. When the family member defers, the verifier mixes the
trace columns with its residual, scales the mixed claim and runs a quadratic Sum-check.

## Main definitions

* `openColumnsProtocolSpec`, `openColumnsRoundError`: the draws and errors under growth.
* `openingProtocolSpec`, `openingRoundError`: the two cases of the opening.
* `withAuxiliaryProtocolSpec`, `withAuxiliaryRoundError`: the main opening followed by the
  auxiliary check.

## Main results

None. The security statements are in `Statements.lean`.

## References

* `docs/executable-layer/mask3-events.md`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Sumcheck
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Reduce.Cycles (TableView)

variable {admitted : Admitted} {O : OracleBundle}

/-- The eight column bits within a sheet followed by the committed sheet bits, low first.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::round_count` -/
abbrev columnRounds (view : TableView admitted O) := 8 + view.logCommittedSheets

/-- The prover sends the constant and quadratic coefficients. The verifier recovers the
linear coefficient from the claimed sum.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::COLUMNS_DEGREE` -/
abbrev columnCodec : Codec F128 2 := Codec.omitCoeff 1

/-- The verifier draws one coefficient per trace column, with no intervening message.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::ColumnMix::draw` -/
abbrev deltaProtocolSpec (view : TableView admitted O) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin view.traceColumns → F128) OracleProtocolSpec.done

/-- The verifier draws the column coefficients $\delta$, then the scalar $\alpha$. Each
column and sheet bit contributes one compressed quadratic round and one challenge.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify` -/
abbrev openColumnsProtocolSpec (view : TableView admitted O) : OracleProtocolSpec :=
  OracleProtocolSpec.challenge (Fin view.traceColumns → F128) <|
    OracleProtocolSpec.challenge F128 <|
      FreeM.append (columnCodec.sumcheckProtocolSpec (columnRounds view)) fun _ =>
        OracleProtocolSpec.done

/-- A false column or residual claim makes the difference of the two sides a nonzero affine
form in $\delta$. It vanishes with probability at most $1/|F|$. Scaling loses a false claim
only at $\alpha = 0$, another $1/|F|$. Each quadratic round costs $2/|F|$. -/
def openColumnsRoundError (view : TableView admitted O) :
    ChallengeNode oracleRoles (openColumnsProtocolSpec view) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (deltaProtocolSpec view)
    (fun _ => FreeM.append (scaleProtocolSpec F128) fun _ =>
      FreeM.append (columnCodec.sumcheckProtocolSpec (columnRounds view)) fun _ =>
        OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (scaleProtocolSpec F128)
    (fun _ => FreeM.append (columnCodec.sumcheckProtocolSpec (columnRounds view)) fun _ =>
      OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (columnCodec.sumcheckProtocolSpec (columnRounds view)) (fun _ => OracleProtocolSpec.done)
    (columnCodec.sumcheckRbrError (columnRounds view)) fun _ _ => 0

/-- The opening has messages only when the family member defers its terminal check.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
abbrev openingProtocolSpec (view : TableView admitted O) : Bool → OracleProtocolSpec
  | false => OracleProtocolSpec.done
  | true => openColumnsProtocolSpec view

/-- All challenges of the opening are independent and uniform. -/
@[reducible] instance openingUniformChallenges (view : TableView admitted O) :
    (deferred : Bool) → Choreo.HasUniformChallenges (openingProtocolSpec view deferred)
  | false => inferInstanceAs (Choreo.HasUniformChallenges OracleProtocolSpec.done)
  | true => inferInstanceAs (Choreo.HasUniformChallenges (openColumnsProtocolSpec view))

/-- The direct opening has zero error. A deferred endpoint incurs the errors of
`openColumnsRoundError`. -/
def openingRoundError (view : TableView admitted O) :
    (deferred : Bool) → ChallengeNode oracleRoles (openingProtocolSpec view deferred) → ℝ≥0∞
  | false => fun _ => 0
  | true => openColumnsRoundError view

/-- The auxiliary check follows the main opening without further messages or challenges.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
abbrev withAuxiliaryProtocolSpec (view : TableView admitted O) (deferred : Bool) :
    OracleProtocolSpec :=
  FreeM.append (openingProtocolSpec view deferred) fun _ => OracleProtocolSpec.done

/-- The main opening accounts for every challenge. The auxiliary queries add no error. -/
def withAuxiliaryRoundError (view : TableView admitted O) (deferred : Bool) :
    ChallengeNode oracleRoles (withAuxiliaryProtocolSpec view deferred) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (openingProtocolSpec view deferred)
    (fun _ => OracleProtocolSpec.done) (openingRoundError view deferred) fun _ _ => 0

end BinaryJoltQed.Piop.Openings
