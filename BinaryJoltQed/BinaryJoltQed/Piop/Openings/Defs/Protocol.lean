import BinaryJoltQed.Piop.Openings.Defs.Auxiliary

/-!
# Opening the trace columns and the family residual

The final cycle reduction reports the trace column values at $r_6$. A checked family needs
only these openings. When the family member defers, the verifier also has a weighted residual
over all committed sheets. It reduces both obligations to one query by Sum-check.
Both branches return the entire oracle bundle for the auxiliary opening, when present.

## Main definitions

* `directOpening`: check each trace column against the oracle.
* `mixedInput`, `columnWeight`, `columnSummand`: the target and summand under growth.
* `openColumns`: the quadratic Sum-check and its endpoint check.
* `configuredOpening`: the opening selected by the shape of the final cycle reduction.
* `auxiliaryOpening`, `openingWithAuxiliary`: the auxiliary check and the two openings in order.

## Main results

None. The security statements are in `Statements.lean`.

## References

* `docs/executable-layer/mask3-events.md`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol (EvalContext)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Reduce.Cycles (TableView BatchShape CyclesOutput familyDeferred committedValuesAt)

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}
  {shape : BatchShape admitted}

/-- **The direct opening** checks that the family left no residual and that each trace
column agrees with the witness oracle at $r_6$. The trace sheets come first, so the high
sheet bits of each query are zero on any additional committed sheets.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def directOpening (view : TableView admitted O) (shape : BatchShape admitted)
    (access : ColumnAccess view) :
    Choreo.OracleScript (CyclesOutput view shape) O Unit O OracleProtocolSpec.done Unit Unit :=
  protocol
    input claim, oracles table
    verifier checks "no family endpoint" : claim.endpoint.isNone = true
    verifier runs answers := Choreo.VerifierComp.ofFn view.traceColumns (β := fun _ => F128)
      fun column => access.bitsAt table
        (Protocol.bits (Fin.cast (by simp [columnRounds, pow_add]) (view.traceColumn column)))
        claim.point
    verifier checks "column claims" : ∀ column, answers column = claim.columns column
    output (), oracles table

/-- The claimed sum $h = u + \sum_y \delta_y C_y$. The verifier fixes this value before
drawing $\alpha$. The endpoint check rejects a missing residual.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::ColumnMix::draw` -/
def mixedInput (claim : CyclesOutput view shape) (δ : Fin view.traceColumns → F128) : F128 :=
  (claim.endpoint.map (·.residual)).getD 0 + ∑ column, δ column * claim.columns column

/-- The weight $\Psi(z)$ at a Boolean committed column $z$. The family contributes
$c_F \sum_i \gamma_i \hat\omega_i(r_6,z)$, where $c_F$ includes the idle scale.
Only trace columns also receive a coefficient from $\delta$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::psi_at` -/
def columnWeight (claim : CyclesOutput view shape) (δ : Fin view.traceColumns → F128)
    (vertex : Fin (2 ^ columnRounds view)) : F128 :=
  let column := committedColumn view vertex
  let family := claim.endpoint.map fun endpoint =>
    endpoint.weight * ∑ i, endpoint.gammas i *
      EvalContext.mleAt claim.point (fun cycle => (endpoint.claims i).weight cycle column)
  family.getD 0 + if hTrace : column.val < view.traceColumns then δ ⟨column.val, hTrace⟩ else 0

/-- The polynomial $\alpha \Psi(z) A(z)$ for the honest prover, with $A(z)$ the extension
of all committed column values at $r_6$. Each factor is multilinear in the column and
sheet variables, so the product has degree at most two in each variable.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify` -/
def columnSummand (claim : CyclesOutput view shape) (δ : Fin view.traceColumns → F128)
    (α : F128) (data : O.Data) : Sumcheck.Input F128 2 (columnRounds view) :=
  let weights := fun vertex => α * columnWeight claim δ vertex
  let values := fun vertex => committedValuesAt view claim.point data (committedColumn view vertex)
  Hosted.inputOfBounded 2 (MvPolynomial.MLE' weights * MvPolynomial.MLE' values) fun coordinate =>
    (MvPolynomial.degreeOf_mul_le coordinate _ _).trans (Nat.add_le_add
      (MvPolynomial.MLE_degreeOf (weights ∘ finFunctionFinEquiv) coordinate)
      (MvPolynomial.MLE_degreeOf (values ∘ finFunctionFinEquiv) coordinate))

/-- **The opening under growth.** The verifier requires the deferred endpoint, draws one
$\delta_y$ per trace column, then scales the mixed claim by a fresh $\alpha$. The compressed
quadratic rounds bind column bits before sheet bits. At the resulting point $q$ the verifier
computes $\Psi(q)$ from the public weights and queries the oracle once for $A(q)$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::verify` -/
def openColumns (view : TableView admitted O) (shape : BatchShape admitted)
    (access : ColumnAccess view) :
    Choreo.OracleScript (CyclesOutput view shape) O Unit O
      (openColumnsProtocolSpec view) Unit Unit :=
  protocol
    input claim
    verifier checks "family endpoint" : claim.endpoint.isSome = true
    verifier sends challenge δ : Fin view.traceColumns → F128
    verifier sends challenge α : F128
    run (finalClaim, (_, challenges)), oracles table ← fun _ =>
      (Hosted.symbolicSummand O 2).recordChallenges.sumcheckWith ![0, 1] columnCodec
        (columnRounds view) Unit (α * mixedInput claim δ, (columnSummand claim δ α, []))
    verifier runs answer := access.bitsAt table
      (Hosted.pointOfChallenges (columnRounds view) challenges) claim.point
    verifier checks "columns" : finalClaim = α *
      EvalContext.mleAt (Hosted.pointOfChallenges (columnRounds view) challenges)
        (columnWeight claim δ) * answer
    output (), oracles table

/-- **The opening after `reduceCycles view shape`.** The public batch shape and sheet counts
select the protocol. The prover cannot select the direct check by omitting the endpoint.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def configuredOpening (view : TableView admitted O) (shape : BatchShape admitted)
    (access : ColumnAccess view) :
    Choreo.OracleScript (CyclesOutput view shape) O Unit O
      (openingProtocolSpec view (familyDeferred view shape)) Unit Unit :=
  match familyDeferred view shape with
  | false => directOpening view shape access
  | true => openColumns view shape access

/-- **The auxiliary opening** checks all 128 partials of the earlier auxiliary member
against the attached bit table. The verifier draws no challenge.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::open_in` -/
def auxiliaryOpening (highBits : ℕ) :
    Choreo.OracleScript (AuxiliaryClaim highBits) (auxiliarySlot highBits).bundle Unit .empty
      OracleProtocolSpec.done Unit Unit :=
  protocol
    input claim, oracles payload
    verifier queries answers low : F128 := payload (low, claim.highPoint)
      for low < 2 ^ Integer.Records.auxiliaryPartialBits
    verifier checks "auxiliary partials" : ∀ low, answers low = claim.partials low
    output ()

/-- **The two openings on a multilevel schedule.** The record from
`Reduce.Cycles.updateOutput` fixes the pending claim before the main opening. The verifier
then selects the auxiliary table from the returned bundle and checks that claim. Only
after this check does it discard the bundle.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def openingWithAuxiliary {Record : Type} {highBits : ℕ}
    (view : TableView admitted O) (shape : BatchShape admitted) (access : ColumnAccess view)
    (pending : Record → AuxiliaryClaim highBits)
    (auxiliary : OracleMap O (auxiliarySlot highBits).bundle) :
    Choreo.OracleScript (Record × CyclesOutput view shape) O Unit .empty
      (withAuxiliaryProtocolSpec view (familyDeferred view shape)) Unit Unit :=
  protocol
    input (record, claim)
    run _, oracles table ← fun _ => configuredOpening view shape access claim
    run (fun _ => auxiliaryOpening highBits (pending record)) using auxiliary.comp table

end BinaryJoltQed.Piop.Openings
