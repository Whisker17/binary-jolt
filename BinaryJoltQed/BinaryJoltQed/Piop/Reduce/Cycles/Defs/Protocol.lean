import BinaryJoltQed.Piop.Reduce.Cycles.Defs.ProtocolSpec

/-!
# The final cycle reduction as a protocol

`reduceCycles view shape` is the final cycle reduction (batch 5b), the last
Sum-check batch, for the committed table `view` and the batch shape `shape`. It is an ArkLib
oracle protocol built on the host batch of `Piop.Hosted` (`Hosted.hostProtocol`), which batches
the claims with ArkLib's `Batching.combineClaims`. It reduces the claims that the earlier stages
leave to one claim about the trace column values $C$ at the final cycle point $r_6$, and, when
the table grows, one weighted residual about the committed table at $r_6$, which `open.columns`
proves. The ideal opening (`Piop.Openings.idealOpening`) checks $C$ on RV64I.

RV64I is `reduceCycles (baseView admitted) (BatchShape.base admitted)`: one sheet, the certified
mirror set, no added claim and no family, so the host has no member.

## Main definitions

* `FamilyEndpoint`, `CyclesOutput`: the output statement.
* `familyEndpointOf`: the endpoint of the deferring family member.
* `reduceCycles`: the protocol, one line per move.

## Main statements

None. `Statements.lean` states the refinement, completeness and soundness of `reduceCycles`.

## References

* `sections/04_piop.tex`, "one row of Bits" (`figures/piop_stages`, batch 5b).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Hosted
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle}

/-- **The endpoint of the joint family member under growth**, which `open.columns` closes: the
tensor claims and their coefficients, the member's weight (its batching coefficient times its
idle scale) and the residual of the host.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::Closure` -/
structure FamilyEndpoint (view : TableView admitted O) (count : ℕ) where
  /-- The tensor claims. -/
  claims : Fin count → TensorClaim view
  /-- Their coefficients $\gamma$. -/
  gammas : Fin count → F128
  /-- The member's weight $c_F \lambda$. -/
  weight : F128
  /-- The residual $u = c_F \lambda \sum_z \Omega(r_6, z)\, \mathrm{Bits}(r_6, z)$. -/
  residual : F128

/-- **The output statement of the final cycle reduction**: the final cycle point $r_6$, the
trace column values $C$, and the family endpoint under growth. -/
structure CyclesOutput (view : TableView admitted O) (shape : BatchShape admitted) where
  /-- The final cycle point $r_6$. -/
  point : Fin admitted.logT → F128
  /-- The trace column values that the prover claims at $r_6$. -/
  columns : Fin view.traceColumns → F128
  /-- The family endpoint, present exactly when the family member defers. -/
  endpoint : Option (FamilyEndpoint view (familySize shape))

/-- The family endpoint from the host's output: present when the host returns a residual, with
the weight of the deferring member times its idle scale at the host's point.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::closure` -/
def familyEndpointOf {view : TableView admitted O} {shape : BatchShape admitted}
    {native : NativeShape}
    (context : FamilyContext view (familySize shape))
    (weights : Fin (native.claimCount + (familyShapes view shape).length) → F128)
    (point : Fin (hostRounds native (familyShapes view shape)) → F128)
    (residual : Option F128) : Option (FamilyEndpoint view (familySize shape)) :=
  residual.map fun u =>
    ⟨context.1, context.2,
      ((deferredMember (familyShapes view shape)).map fun member =>
        memberWeight weights member *
          idleScale (hostRounds native (familyShapes view shape) -
            ((familyShapes view shape).get member).windowLength) point).getD 0,
      u⟩

/-- **The host batch of the final cycle reduction** for the record `record` and the member
coefficients `coefficients`: `Hosted.hostProtocol` on the native part and the hosted members. Its
message and challenge types are those of the shape of the native part (`nativeShape`), since the
native part changes only summands, values and terms with the record, not its counts, rounds or
degrees. -/
def hostedBatch (view : TableView admitted O) (shape : BatchShape admitted)
    (record : ConfiguredInput view shape) (coefficients : MemberCoefficients shape) :
    Choreo.OracleScript
      (Fin ((nativeShape view shape).claimCount +
        (familyShapes view shape).length) → F128)
      (HostOracle view (familySize shape))
      (HostOutput (nativeShape view shape) (familyShapes view shape))
      (HostOracle view (familySize shape))
      (hostProtocolSpec (nativeShape view shape) (familyShapes view shape)) Unit Unit :=
  hostProtocol (nativePart view shape record coefficients) (familyMembers view shape)

/-- **The final cycle reduction** for the committed table `view` and the batch shape `shape`,
with $t$ = `admitted.logT` cycle variables. The input is the record with the added column claims
and the tensor claims (`ConfiguredInput`); the committed table is attached as an oracle.

1. The verifier draws the member coefficients $(\delta, \kappa, \gamma, \mu, \gamma_F)$. They
   combine the input claims into one claim per member (`nativeInputs`, `familyInput`).
2. The host batch runs (`Hosted.hostProtocol`) on the native part (`nativePart`) and the hosted
   members (`familyMembers`), with the family context attached to the oracles: it draws the
   batching coefficients, runs $t$ rounds of degree $D$ to the point $r_6$, receives the trace
   column values $C$ (`columnValuesAt`), and checks the terminal. Without growth the check is
   $s = \sum \beta \cdot \mathrm{term}$ over all native claims; under growth the family member
   defers and the residual becomes an output claim.

The output is $r_6$ (the last $t$ coordinates of the host's point, which has $t$ rounds), $C$
and the family endpoint, with the committed table still attached.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def reduceCycles (view : TableView admitted O) (shape : BatchShape admitted) :
    Choreo.OracleScript (ConfiguredInput view shape) O (CyclesOutput view shape) O
      (reduceCyclesProtocolSpec view shape) Unit Unit :=
  protocol
    input record, oracles table
    verifier sends challenge coefficients : MemberCoefficients shape
    run (host : HostOutput (nativeShape view shape) (familyShapes view shape)),
        oracles data ← (fun _ =>
        hostedBatch view shape record coefficients (hostClaims view shape record coefficients))
        using (attachContext O (record.family, coefficients.2.2.2.2)).comp table
    output (CyclesOutput.mk (view := view) (shape := shape) (tailPoint admitted.logT host.1)
        host.2.2.1
        (familyEndpointOf (record.family, coefficients.2.2.2.2) host.2.1 host.1 host.2.2.2.2)),
      oracles (OracleMap.fst O (contextBundle (FamilyContext view (familySize shape)))).comp data

end BinaryJoltQed.Piop.Reduce.Cycles
