import BinaryJoltQed.Piop.Ledger.Defs.Protocol

/-!
# Security of record preparation at the shared price

The input and output languages are those of the integer bridge. The verifier draws one
challenge after checking the contribution, so ArkLib charges one node.

## Main definitions

* `SharedRecordsComplete` gives perfect completeness for every challenge oracle.
* `SharedRecordsRoundByRoundSound`, `SharedRecordsKnowledgeSound` use uniform challenges.

## Main results

The proofs are in `Piop/Ledger/Proofs/Records.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Ledger

open Interactive Interaction OracleComp Verifier.Transcript Integer.Bridge

/-- True gather weights, coverage, pointer residuals and column reads give true record
and column claims for every choice of the shared vector. -/
def SharedRecordsComplete : Prop :=
  ∀ {bundle : OracleBundle} (view : BridgeView bundle) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead)
    (oracle : StatefulOracle unifSpec
      (challengeSpec oracleRoles (sharedRecordProtocolSpec view certificate readCount))),
    (Choreo.oracleReduction (prepareSharedRecords view certificate cyclePoint readCount)).completeness
      oracle
      {pair | pair.1 ∈
        recordPreparationInputLanguage view certificate gatherWeights bitPoint cyclePoint reads}
      {pair | pair.1 ∈
        recordPreparationOutputLanguage view certificate gatherWeights bitPoint cyclePoint reads}
      0

/-- A uniform shared draw gives round-by-round soundness at the pointer certificate's
price. Affine dependence on the mirror weights bounds the degree of a false residual in
the same challenge that tests the record claim and the folded column reads. -/
def SharedRecordsRoundByRoundSound : Prop :=
  ∀ {bundle : OracleBundle} (view : BridgeView bundle) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    AffineMirrorResidual certificate cyclePoint →
    (Choreo.oracleVerifier (prepareSharedRecords view certificate cyclePoint readCount)).rbrSoundness
      (recordPreparationInputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (recordPreparationOutputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (sharedRecordRbrError view certificate readCount)

/-- The same degree bound gives round-by-round knowledge soundness. The input and output
languages already include the oracle data, so the auxiliary witness is empty. -/
def SharedRecordsKnowledgeSound : Prop :=
  ∀ {bundle : OracleBundle} (view : BridgeView bundle) (certificate : PointerCertificateView view)
    (gatherWeights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (reads : Fin readCount → BridgeRead),
    AffineMirrorResidual certificate cyclePoint →
    (Choreo.oracleVerifier
      (prepareSharedRecords view certificate cyclePoint readCount)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈
        recordPreparationInputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (fun _ _ output (_ : Unit) => output ∈
        recordPreparationOutputLanguage view certificate gatherWeights bitPoint cyclePoint reads)
      (sharedRecordRbrError view certificate readCount)

end BinaryJoltQed.Piop.Ledger
