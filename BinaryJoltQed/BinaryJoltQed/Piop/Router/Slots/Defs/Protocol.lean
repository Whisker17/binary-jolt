import BinaryJoltQed.Piop.Router.Slots.Defs.Summand

/-!
# The router slots batch as a protocol

`protocol` is the protocol of the router slots batch, the second batch (paper batch
2a). It has ArkLib's type `Choreo.OracleScript` and uses the message and challenge types in
`routerSlotsProtocolSpec`. It reduces the three claimed factor values of Spartan's outer Sum-check
to five claims about router folds at one slot point $x$, on the same witness table.

## Main definitions

* `nativeProtocol`: the protocol on a trace domain, one line per move.
* `protocol`: the same protocol at the executable verifier's trace exponent.
* `inputOfOuter`: the input of the batch from the output of Spartan's outer Sum-check.
* `projectInput`: the input of the batch from any upstream record with a projection to that
  output.
* `updateOutput`: the record after the batch, the upstream record paired with the batch's output.

## References

* `sections/04_piop.tex`, "router slots" (`figures/piop_stages`, batch 2a).
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol (Router)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {bundle : OracleBundle}

/-- **The router slots batch** on the given trace domain, with the routing
`routing` of its configuration and occupancy (`NativeRouting.base` for RV64I). The input $\sigma$
holds the outer point $(\rho_1, r_1)$ and the claimed values $v_A, v_B, v_C$ of Spartan's outer
Sum-check, and the witness table is attached as an oracle.

1. The verifier draws the lane coefficients $c = (c_A, c_B)$.
2. The verifier draws the batching coefficient $\beta$. Together the draws turn the three claimed
   values into the claim
   $\beta (c_A v_A + c_B v_B + v_C + \theta^4 \mathrm{eq}(\rho_1, 1))
   = \sum_{u \in \{0,1\}^{17}} \beta \sum_r W_r(u) \mathrm{Fold}_r(u)$ (`slotClaim`,
   `slotSummand`).
3. Sum-check runs for 17 rounds over `slotSummand`. Each round polynomial has degree at most two,
   and the prover sends its coefficients $p_0, p_2$ and omits $p_1$ (`quadraticCodec`). The rounds
   end at the slot point $x$ with claimed sum $e$.
4. The prover sends the five router folds $\mathrm{Fold}_r(x)$ (`NativeRouting.foldsAt`).
5. The verifier checks $e = \beta \sum_r W_r(x) \mathrm{Fold}_r(x)$ with the route weights
   $W_r(x)$ it computes itself.

The output keeps the input and adds the draws, the slot point and the five folds. The output
claims are that the folds are the router folds of the witness table at $x$.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def nativeProtocol (domain : TraceDomain) (routing : NativeRouting domain bundle) :
    Choreo.OracleScript (Input domain) bundle (Output domain)
      bundle routerSlotsProtocolSpec Unit Unit :=
  protocol
    input σ
    verifier sends challenge c : Fin 2 → F128
    verifier sends challenge β : F128
    -- 17 rounds of degree 2, ending at the slot point x with claimed sum e
    run (e, x), oracles data ← fun _ =>
      (slotSummand routing).sumcheckWith ![0, 1] quadraticCodec slotCount Unit
        (β * slotClaim σ c, initialStatement σ c β)
    prover sends fold : Router → F128 := routing.foldsAt data σ.cyclePoint x.point
    verifier checks "router slots" :
      e = β * sumRouters fun r => routing.routeWeight σ.rowPoint c x.point r * fold r
    output ⟨σ, ⟨c, β, x.point, fold⟩⟩, oracles data

/-- The native batch on the trace domain of the executable verifier. -/
def «protocol» (admitted : Admitted) (routing : NativeRouting admitted bundle) :
    Choreo.OracleScript (Input admitted) bundle (Output admitted)
      bundle routerSlotsProtocolSpec Unit Unit :=
  nativeProtocol admitted routing

/-- The input of the router slots batch from the output of Spartan's outer Sum-check: the outer
point split into the row point $\rho_1$ (its first six coordinates) and the cycle point $r_1$
(the rest), and the three claimed factor values.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def inputOfOuter (admitted : Admitted)
    (outer : SpartanOuter.FixedCoordinates admitted 0 × F128 × F128 × F128) : Input admitted where
  rowPoint i := outer.1.val[i.val]'(by have h := outer.1.property; omega)
  cyclePoint (cycle : Fin admitted.logT) :=
    outer.1.val[6 + cycle.val]'(by have h := outer.1.property; omega)
  valueA := outer.2.1
  valueB := outer.2.2.1
  valueC := outer.2.2.2

/-- The input of the router slots batch from any upstream record `record` that holds the output
of Spartan's outer Sum-check, read through `outer`. -/
def projectInput (admitted : Admitted) {Record : Type}
    (outer : Record → SpartanOuter.FixedCoordinates admitted 0 × F128 × F128 × F128)
    (record : Record) : Input admitted :=
  inputOfOuter admitted (outer record)

/-- The record after the router slots batch: the whole upstream record `record`, unchanged, paired
with the batch's output. -/
def updateOutput {admitted : Admitted} {Record : Type} (record : Record)
    (output : Output admitted) : Record × Output admitted :=
  (record, output)

end BinaryJoltQed.Piop.Router.Slots
