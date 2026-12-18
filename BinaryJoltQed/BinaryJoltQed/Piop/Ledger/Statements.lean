import BinaryJoltQed.Piop.Ledger.Defs

/-!
# Statements about the soundness ledger

## Main definitions

* `SpartanOuterErrorEq`: the Spartan outer term is $(4(6+t)+1)/2^{128}$, the bound of
  `SpartanOuterPathErrorLe`.
* `BasePathErrorEq`: the base path sums to $(70 + (16 + D)t + 4a + 2b)/2^{128}$.
* `RamProtectLossEq`: with an occupied writer the `RamProtect` phase has loss
  $a + 1 + [\mathrm{folds} \ne 0]$.
* `LedgerIdsNodup`: the phases of a ledger have distinct identifiers, so `phasePrice` addresses
  each phase.
* `PrimeSampleErrorEq`: the sampled-prime price agrees with the integer protocol.
* `BridgePathErrorLe`: coverage and the shared certificate draw fit the ledger.
* `SplitBridgePathErrorLe`: the bound also holds with a separate price for column reads.

## Main results

The proofs are in `Piop/Ledger/Proofs/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Ledger

open scoped ENNReal
open Interactive Interaction PFunctor FreeM
open BinaryJoltQed.Piop.Integer.Bridge

/-- The Spartan outer term of the ledger is $(4(6+t)+1)/2^{128}$, the bound that
`Piop/SpartanOuter/ProtocolSpec.lean::SpartanOuterPathErrorLe` proves for every execution of
Spartan's outer Sum-check. -/
def SpartanOuterErrorEq : Prop :=
  ∀ p : BaseParameters,
    spartanOuterError p = (4 * (6 + (p.logT : ℝ≥0∞)) + 1) / (2 : ℝ≥0∞) ^ 128

/-- The base path without ports sums to $(70 + (16 + D)t + 4a + 2b)/2^{128}$, with
$D = \max(3, 1 + m_{\mathrm{bc}}, 1 + m_{\mathrm{ram}})$ the degree `Reduce.Cycles.degreeFor`
of the chunk widths. -/
def BasePathErrorEq : Prop :=
  ∀ p : BaseParameters,
    basePathError p =
      (70 + (16 + p.reduceDegree) * p.logT + 4 * p.logKRam + 2 * p.logKBytecode : ℕ) /
        (2 : ℝ≥0∞) ^ 128

/-- With an occupied writer, the `RamProtect` phase draws the address over $a \ge 1$
coordinates, $\gamma$ and the read folds in one relation, so its loss is
$a + 1 + [\mathrm{folds} \ne 0]$; the native protection coefficient it replaces has loss 1. -/
def RamProtectLossEq : Prop :=
  ∀ logKRam folds : ℕ, 0 < logKRam →
    phaseLoss (ramProtectGroups true logKRam folds) =
      logKRam + 1 + (if folds = 0 then 0 else 1)

/-- The phases of the ledger of every shape have distinct identifiers: no two phases share a
batch, layer and position, so `phasePrice` gives each phase's price and `binaryJoltError` is the
sum of `phasePrice` over the ledger's identifiers. -/
def LedgerIdsNodup : Prop :=
  ∀ (shape : Spec.Shape) (inputs : ScheduleInputs), ((ledger shape inputs).map (·.id)).Nodup

/-- The sampled-prime charge equals the integer protocol's error at the actual draw.
The external count bound makes the published interval a sampler input. The work meter
controls aborts and does not change the charge.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::projection_error_counts` -/
def PrimeSampleErrorEq : Prop :=
  ∀ (hCount : Integer.PublishedPrimeCountBound) (rank : Fin 12) (choice : Fin 5)
    (logBound : ℕ) (work : Integer.SamplerWork),
    let source := Integer.PrimeSource.sampled (Integer.publishedInterval hCount rank choice) work
    ∀ node, Integer.primeError source logBound node =
      (Price.primeSample rank choice logBound).error

/-- The verifier draws one certificate vector, including one coefficient per column read.
Its single ArkLib charge and the coverage charges fit their ledger entries on every path.
The record exponent fixes the membership point, the source and mirror counts fix the
vector length, and the digit count fixes the hosted record degrees.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage` -/
def BridgePathErrorLe : Prop :=
  ∀ (shape : Spec.Shape) (bridge : BridgePlan),
    (ScheduleInputs.ofShape shape).bridge = some bridge →
    ∀ {oracle : OracleBundle} (view : BridgeView oracle) (certificate : PointerCertificateView view),
      view.logRecords = bridge.logRecords → view.sourceCount = bridge.sourceCount →
      certificate.digitCount = bridge.widths.length →
      certificate.mirrorCount = mirrorDraws bridge.widths →
      pointerDrawCount view certificate + bridge.readCount =
        (bridge.sharedGroups.map (·.kind.len)).sum ∧
      phasePrice shape (ScheduleInputs.ofShape shape) (bridgeId .columnReads) = none ∧
      ((ScheduleInputs.ofShape shape).hosted .memoryBytecode).head? =
        some (List.ofFn (recordShape view certificate).degrees) ∧
      (∀ node, coverageRbrError view.logRecords bridge.endpointCount node =
        bridgeCharge shape (coveragePhaseId view.logRecords bridge.endpointCount node)) ∧
      (∀ node, sharedRecordRbrError view certificate bridge.readCount node =
        bridgeCharge shape (recordPhaseId view certificate bridge.readCount node)) ∧
      ∀ (registration : Path (coverageProtocolSpec view.logRecords bridge.endpointCount))
        (preparation : Path (sharedRecordProtocolSpec view certificate bridge.readCount)),
        (∑ node ∈ challengeNodesOn oracleRoles
          (coverageProtocolSpec view.logRecords bridge.endpointCount) registration,
          coverageRbrError view.logRecords bridge.endpointCount node) +
        (∑ node ∈ challengeNodesOn oracleRoles
          (sharedRecordProtocolSpec view certificate bridge.readCount) preparation,
          sharedRecordRbrError view certificate bridge.readCount node) ≤
        pathError (coveragePhases bridge ++ pointerCertificatePhases bridge)

/-- Charging the column reads separately still bounds the bridge error. The certificate
entry already covers the shared draw. A nonempty read plan adds one linear charge to
the bound, while the certificate vector and hosted record degrees stay the same.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def SplitBridgePathErrorLe : Prop :=
  ∀ (shape : Spec.Shape) (bridge : BridgePlan),
    (ScheduleInputs.ofShape shape).bridge = some bridge →
    ∀ {oracle : OracleBundle} (view : BridgeView oracle) (certificate : PointerCertificateView view),
      view.logRecords = bridge.logRecords → view.sourceCount = bridge.sourceCount →
      certificate.digitCount = bridge.widths.length →
      certificate.mirrorCount = mirrorDraws bridge.widths →
      pointerDrawCount view certificate = (bridge.pointerGroups.map (·.kind.len)).sum ∧
      ((ScheduleInputs.ofShape shape).hosted .memoryBytecode).head? =
        some (List.ofFn (recordShape view certificate).degrees) ∧
      (∀ node, coverageRbrError view.logRecords bridge.endpointCount node =
        bridgeCharge shape (coveragePhaseId view.logRecords bridge.endpointCount node)) ∧
      (∀ node, recordPreparationRbrError view certificate bridge.readCount node =
        splitRecordCharge bridge (splitRecordPhaseId view certificate bridge.readCount node)) ∧
      ∀ (registration : Path (coverageProtocolSpec view.logRecords bridge.endpointCount))
        (preparation : Path (recordPreparationProtocolSpec view certificate bridge.readCount)),
        (∑ node ∈ challengeNodesOn oracleRoles
          (coverageProtocolSpec view.logRecords bridge.endpointCount) registration,
          coverageRbrError view.logRecords bridge.endpointCount node) +
        (∑ node ∈ challengeNodesOn oracleRoles
          (recordPreparationProtocolSpec view certificate bridge.readCount) preparation,
          recordPreparationRbrError view certificate bridge.readCount node) ≤
        pathError (coveragePhases bridge ++ splitRecordPhases bridge)

end BinaryJoltQed.Piop.Ledger
