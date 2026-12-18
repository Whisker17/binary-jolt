import BinaryJoltQed.Piop.Router.Slots.Defs.Summand
import BinaryJoltQed.Piop.SpartanOuter.Soundness

/-!
# Input and output languages of the router slots batch

## Main definitions

* `inputLanguage`: the claimed values $v_A, v_B, v_C$ are the values of the lane factors of the
  witness table at the outer point.
* `outputLanguage`: the five claimed folds are the router folds of the witness table at the slot
  point.
* `NativeRouting.SumsToClaim`, `NativeRouting.FinalValueMatches`: the two facts about a routing
  that completeness and soundness use: the paper's identity, and the final check tests the
  summand.
* `restrictSlots`: a polynomial in the 17 slot coordinates and further coordinates, with the slot
  coordinates fixed to a point. A residual that a later batch checks is carried through this batch
  in this form.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive
open BinaryJoltQed.Protocol (Router)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {bundle : OracleBundle}

/-- The true input claims: the three claimed values are the values of $\tilde A, \tilde B,
\tilde C$ of the attached witness table at the outer point $(\rho_1, r_1)$, under the routing
`routing` (`NativeRouting.factorTriple`). For the base routing this is the output language of
Spartan's outer Sum-check (`SpartanOuter.factorTripleAt`), read through `inputOfOuter`. -/
def inputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle) :
    Set (Input domain × bundle.Data) :=
  {claim | (claim.1.valueA, claim.1.valueB, claim.1.valueC) =
    routing.factorTriple claim.1.outerPoint claim.2}

/-- The true output claims: each claimed fold is the router fold $\mathrm{Fold}_r(x)$ of the
attached witness table at the slot point $x$, with cycle weight $\mathrm{eq}(r_1, \cdot)$
(`NativeRouting.foldValue`). The output claims constrain nothing else: the draws and the
passed-through input are statement data, which a later batch reads.
`crates/binary-jolt-verifier/src/claims/router_short.rs::RouterShortOutputClaims` -/
def outputLanguage {domain : TraceDomain} (routing : NativeRouting domain bundle) :
    Set (Output domain × bundle.Data) :=
  {claim | ∀ router, claim.1.claims.folds router =
    routing.foldValue claim.2 claim.1.input.cyclePoint claim.1.claims.slotPoint router}

/-- The polynomial `residual` in the 17 slot coordinates and `m` further coordinates, with the slot
coordinates fixed to `slotPoint`: a polynomial in the further coordinates. -/
def restrictSlots {m : ℕ} (residual : MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (slotPoint : Fin slotCount → F128) : MvPolynomial (Fin m) F128 :=
  MvPolynomial.bind₁ (Sum.elim (fun i => MvPolynomial.C (slotPoint i)) MvPolynomial.X) residual

/-! ## What a routing must satisfy -/

/-- The paper's identity for batch 2a under the routing `routing`: for every witness table and
every lane coefficients $(c_A, c_B)$, if the three claimed values are the true lane factor values
at the outer point, then
$c_A v_A + c_B v_B + v_C + \theta^4 \mathrm{eq}(\rho_1, 1)
= \sum_{u \in \{0,1\}^{17}} \sum_r W_r(u) \, \mathrm{Fold}_r(u)$. -/
def NativeRouting.SumsToClaim {domain : TraceDomain} (routing : NativeRouting domain bundle) : Prop :=
  ∀ (input : Input domain) (data : bundle.Data) (laneCoefficients : Fin 2 → F128),
    (input, data) ∈ inputLanguage routing →
    slotClaim input laneCoefficients =
      ∑ vertex : Fin slotCount → Fin 2, sumRouters fun router =>
        routing.routeWeight input.rowPoint laneCoefficients (cubePoint vertex) router *
          routing.foldValue data input.cyclePoint (cubePoint vertex) router

/-- The verifier's final check tests the summand under the routing `routing`: with every slot
coordinate fixed, `slotResidual` is the constant $\beta \sum_r W_r(x) \mathrm{Fold}_r(x)$, with
the route weight that the verifier computes in closed form and the true router fold. -/
def NativeRouting.FinalValueMatches {domain : TraceDomain} (routing : NativeRouting domain bundle) :
    Prop :=
  ∀ (data : bundle.Data) (statement : SlotStatement domain 0),
    (slotResidual routing data statement).eval Fin.elim0 =
      statement.batchingCoefficient * sumRouters fun router =>
        routing.routeWeight statement.input.rowPoint statement.laneCoefficients statement.point
            router *
          routing.foldValue data statement.input.cyclePoint statement.point router

end BinaryJoltQed.Piop.Router.Slots
