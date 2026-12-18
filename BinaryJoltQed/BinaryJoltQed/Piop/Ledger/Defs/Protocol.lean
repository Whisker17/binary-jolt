import BinaryJoltQed.Piop.Ledger.Defs.ProtocolSpec

/-!
# Record preparation with a single verifier challenge

The verifier splits the shared vector into the two fields of the bridge's record preparation
output. The record member and the column reduction use these fields unchanged.

## Main definitions

* `prepareSharedRecords` checks coverage and draws the shared vector.

## Main results

The security statements are in `Piop/Ledger/Statements/Records.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Ledger

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Verifier.Transcript Integer.Bridge

/-- The verifier checks the M contribution against the other families' counts at the
cycle point, then draws the certificate and read coefficients together. The first
coordinates determine the record claim. The remaining coordinates fold the column reads.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare`,
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim` -/
def prepareSharedRecords {oracle : OracleBundle} (view : BridgeView oracle)
    (certificate : PointerCertificateView view) (cyclePoint : Fin view.logT → F128)
    (readCount : ℕ) :
    Choreo.OracleScript (RecordPreparationInput view.sourceCount readCount) oracle
      (RecordPreparationInput view.sourceCount readCount ×
        RecordPreparation view certificate readCount) oracle
      (sharedRecordProtocolSpec view certificate readCount) :=
  protocol
    input input, oracles data
    prover sends contribution : F128 := ∑ record : Fin (2 ^ view.logRecords),
      if (record : ℕ) < view.live then digitProduct certificate data cyclePoint record else 0
    verifier checks "advice coverage" : contribution + input.otherCounts = input.advice
    verifier sends challenge draws : Fin (pointerDrawCount view certificate + readCount) → F128
    output (input, ⟨contribution, fun index => draws (Fin.castAdd readCount index),
      fun index => draws (Fin.natAdd (pointerDrawCount view certificate) index)⟩), oracles data

end BinaryJoltQed.Piop.Ledger
