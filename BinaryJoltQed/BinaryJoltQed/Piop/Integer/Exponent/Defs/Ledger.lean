import ArkLib.Interactive.Security.ChallengeReplay
import BinaryJoltQed.Piop.Integer.Exponent.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Ledger.Defs

/-!
# The exponent schedule and the soundness ledger

The plan lists the bit and row logarithms of each level. The exponent protocol takes the row
logarithms and computes the bit logarithms from the input size. We compare the two descriptions
level by level and read the error of each challenge directly from the protocol transcript.

## Main definitions

* `ExponentSchedule.planLevels`, `ExponentSchedule.ofPlan?`: the two descriptions of the levels.
* `exponentChallengeErrors`: the round-by-round errors in the order of the verifier's draws.

## Main results

`ExponentLedgerEq` in `Statements.lean` relates the dimensions and ordered errors to the ledger.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped ENNReal
open Interactive

/-- The levels of the schedule in the plan's format, starting at the input bit table.
Each pair gives the logarithms of the number of bits and the number of rows.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::Level` -/
def ExponentSchedule.planLevels {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits) :
    List Spec.BitzLevel :=
  (List.range schedule.levelCount).map fun level =>
    ⟨schedule.logBits level, schedule.logRows level⟩

open scoped Classical in
/-- Recover the schedule from the plan's row logarithms. The row bounds let the protocol
form the schedule. Comparing all the levels checks that each bit count is the one obtained by
writing out the preceding level's 128-bit partials, starting from the plan's input size.
`crates/binary-jolt-verifier/src/bitz/plan/geometry.rs::checked_levels` -/
noncomputable def ExponentSchedule.ofPlan? (plan : Spec.BitzPlan) :
    Option (ExponentSchedule plan.logBits) :=
  let terminal := plan.levels.length - 1
  let logRows := fun level => (plan.levels.map (·.rows)).getD level 0
  if hRows : (∀ level ≤ terminal, 1 ≤ logRows level) ∧
      (∀ level ≤ terminal, logRows level ≤ chainLogBits plan.logBits logRows level) ∧
      (∀ level < terminal, nonterminalRowLogMin ≤ logRows level ∧
        logRows level < chainLogBits plan.logBits logRows level) then
    let schedule : ExponentSchedule plan.logBits :=
      ⟨terminal, logRows, hRows.1, hRows.2.1, hRows.2.2⟩
    if schedule.planLevels = plan.levels then some schedule else none
  else none

/-- The error at each challenge of the exponent argument, in transcript order. ArkLib lists
only the challenges the verifier draws, so an omitted move contributes no entry.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::PhaseTable::append_exponent_rows` -/
noncomputable def exponentChallengeErrors {inputLogBits : ℕ}
    (schedule : ExponentSchedule inputLogBits) (sources : LeafSources)
    (transcript : OracleTranscript (exponentFrontProtocolSpec schedule sources)) : List ℝ≥0∞ :=
  (Generic.Transcript.challengeEntries transcript).map fun entry =>
    exponentFrontRoundError schedule sources entry.1

end BinaryJoltQed.Piop.Integer
