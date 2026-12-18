import BinaryJoltQed.Piop.Integer.Defs.Physical

/-!
# The original-root claims left by the M reductions

The unbatched identities below account for the affine constants and the advice cells
before the verifier draws the coefficients of the joint family member.

## Main definitions

* `IntegerClaimsExact` identifies the claims on the original sheets with the values
  reported by the record member and the normalized advice claims.
* `BridgeColumnClaimExact` identifies the bridge's added column claim at the cycle point.

## Main results

The proofs are in `Piop/Integer/Proofs/Physical.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Bridge Verifier.Transcript
open Reduce.Cycles (TableView columnValuesAt)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new
-- builds the padding read inside the certificate used by the record member.
/-- **The joint member receives exactly the record reads and the physical advice
claims**. The placement identifies the active advice bits and the certificate's affine
reads at Boolean ranks. The projection to the original data forgets any auxiliary
oracle added by the front. Preparation supplies the coefficients for the last read,
including all allocated padding ranks. At the record point the public constants cancel.
Each advice claim evaluates exactly to its logical endpoint on an arbitrary commitment,
since the odd cells of interleaved narrow words have zero weight.
`crates/binary-jolt-verifier/src/bitz/front.rs::advice_claims`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RecordReduction::claims` -/
def IntegerClaimsExact : Prop :=
  ∀ {admitted : Verifier.Admitted} (stage : IntegerStage)
    {bundle : OracleBundle} (placement : MPlacement stage.plan) (table : TableView admitted bundle)
    (original : bundle.Data → stage.bundle.Data) (data : bundle.Data)
    (view : BridgeView bundle) (columns : PointerColumns view)
    (certificate : PointerCertificateView view)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (bitPoint : Fin wordBits → F128) (cyclePoint : Fin view.logT → F128)
    (draws : Fin (pointerDrawCount view certificate) → F128)
    (point : Fin view.logRecords → F128) (values : Fin certificate.readCount → F128)
    (split : stage.Split) (shape : SparseShape) (prologue : Fin shape.drawCount → F128)
    (batch : SparseBatch stage.extended) (nativeShape : NativeShape)
    (output : HostOutput nativeShape batch.shapes),
    let records := stage.plan.recordsOf (stage.witness (original data))
    let endpoints := stage.endpoints (nativeShape := nativeShape) split shape prologue batch output
    let claims := placement.integerClaims table columns certificate cyclePoint draws point
      values endpoints
    let member := recordMember view certificate weights bitPoint cyclePoint draws
    placement.ReadsAdvice table data records →
    placement.ReadsPointers table columns certificate cyclePoint data →
    claims.length = certificate.readCount + endpoints.advice.length ∧
      (∀ read : Fin certificate.readCount,
        let claim := placement.pointerClaim table columns certificate cyclePoint draws point values read
        tensorAt table data claim = member.outputs data point read +
          columns.readConstant cyclePoint (columns.readOrder.getD read.val .padding)) ∧
      (∀ advice ∈ endpoints.advice,
        tensorAt table data (placement.adviceClaim table advice) =
          advice.evaluate stage.plan records) ∧
      ((∀ claim ∈ claims, claim.value = tensorAt table data claim) ↔
        values = member.outputs data point ∧
          ∀ advice ∈ endpoints.advice,
            advice.value = advice.evaluate stage.plan records)

/-- **The folded read claim evaluates to the same functional of the committed
columns**. The bridge and the native member agree on the trace length and the
projection of the first sheet at the native point. The conclusion needs only the
folded value, even when the prover reported incorrect individual reads.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::ReadPlan::column_claim`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/bits_reduction.rs::BitsReduction` -/
def BridgeColumnClaimExact : Prop :=
  ∀ {admitted : Verifier.Admitted} {bundle : OracleBundle} {view : BridgeView bundle}
    (plan : CyclePlan view) (table : TableView admitted bundle) (data : bundle.Data)
    (sameTrace : admitted.logT = view.logT) (bitPoint : Fin wordBits → F128)
    (cyclePoint : Fin view.logT → F128) (coefficients reads : Fin plan.reads.length → F128),
    let columns := columnValuesAt table (cyclePoint ∘ Fin.cast sameTrace) data
    let claim := plan.columnClaim table bitPoint coefficients reads
    (∀ column : Fin table.traceColumns, column.val < 256 →
      view.bitsColumnAt data column.val cyclePoint = columns column) →
    (claim.value = ∑ column, claim.columnWeight column * columns column ↔
      columnValue coefficients reads =
        ∑ index, coefficients index * readValue view data bitPoint cyclePoint (plan.reads.get index))

end BinaryJoltQed.Piop.Integer
