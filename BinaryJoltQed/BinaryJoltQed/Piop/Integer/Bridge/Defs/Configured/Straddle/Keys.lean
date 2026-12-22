import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Straddle
import BinaryJoltQed.Piop.Straddle.KeyLink

/-!
# The epoch-1 crossing key links at the cycle openings

The epoch-1 crossing link carries two coefficients per occupied family, on the kind code and the
relative address. It reads no native word: the value check binds the trace and RAM words
separately. Each terminal is the family's weight times $\alpha_K$ times the shared code plus
$\alpha_A$ times the shared address. The opening message is the epoch-5 one: the shared code and
address once, then one weight per family.

The member polynomial is the epoch-5 link summand with a zero value coefficient, whose value
terms vanish. `evaluateLink_toLink` states that its terminal is the key terminal.

## Main definitions

* `KeyLinks`: the claims, coefficient pairs, shared columns and weights of the occupied families.
* `KeyLinks.toStraddleLinks`, `KeyLinks.member`, `KeyLinks.openingAt`: the member polynomial and
  honest openings through the epoch-5 link with a zero value coefficient.
* `KeyLinks.terminal`: the verifier's terminal of a key link.
* `attachKeyLinks`: append the key links to a cycle batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier Verifier.Transcript Router.Cycles

/-- The claims, coefficient pairs, shared columns and weights of the occupied crossing families,
loads first. The coefficients come from the linked statement. The record members check the same
claim on the record side.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws` -/
structure KeyLinks (admitted : Admitted) (O : OracleBundle) (Statement : Type)
    (load store : Bool) where
  /-- The claim of each family, fixed before the batching draw. -/
  claim : Statement → Fin (straddleFamilies load store).length → F128
  /-- Each family's coefficients $(\alpha_K, \alpha_A)$. -/
  coefficients : Statement → Fin (straddleFamilies load store).length →
    Straddle.KeyCoefficients F128
  /-- The kind code and lifted address common to all links. The other columns are unused. -/
  shared : Statement → O.Data → Straddle.LinkColumn → Fin (2 ^ admitted.logT) → F128
  /-- The cycle weight obtained from each family's record pointers and record point. -/
  weight : Statement → O.Data → Fin (straddleFamilies load store).length →
    Fin (2 ^ admitted.logT) → F128

namespace KeyLinks

variable {admitted : Admitted} {O : OracleBundle} {Statement : Type} {load store : Bool}
  (links : KeyLinks admitted O Statement load store)

/-- The key links as epoch-5 links with a zero value coefficient. -/
def toStraddleLinks : StraddleLinks admitted O Statement load store where
  claim := links.claim
  coefficients statement index := (links.coefficients statement index).toLink
  shared := links.shared
  weight := links.weight

/-- The quadratic key polynomial as a member of the degree-five cycle batch. -/
def member (statement : Statement) (index : Fin (straddleFamilies load store).length) :
    CycleMember admitted O :=
  links.toStraddleLinks.member statement index

/-- The honest shared cells and weights at the common cycle point. -/
def openingAt (statement : Statement) (point : Fin admitted.logT → F128) (data : O.Data) :
    StraddleOpening load store :=
  links.toStraddleLinks.openingAt statement point data

/-- **The key terminal**: the family's weight times $\alpha_K$ times the shared code plus
$\alpha_A$ times the shared address.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms`,
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::evaluate_link` -/
def terminal (statement : Statement) (opening : StraddleOpening load store)
    (index : Fin (straddleFamilies load store).length) : F128 :=
  Straddle.evaluateLink (Straddle.keyTerms (links.coefficients statement index))
    (opening.weights index) (Straddle.keySource opening.shared)

end KeyLinks

/-- Append the occupied key links to the batch. Each terminal reads only the straddle opening.
The output keeps the linked statement and point needed to verify the shared cells at the final
reduction.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def attachKeyLinks {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {Statement : Type} {phase : Option LinkPhase} {load store : Bool}
    (native : NativeBatch admitted oracles Statement phase)
    (links : KeyLinks admitted oracles.bundle (LinkedStatement Statement phase) load store) :
    NativeBatch admitted oracles Statement phase where
  count := native.count + (straddleFamilies load store).length
  member statement := Fin.append (native.member statement) (links.member statement)
  claim statement := Fin.append (native.claim statement) (links.claim statement)
  Opening := native.Opening × StraddleOpening load store
  openingAt statement point data :=
    (native.openingAt statement point data, links.openingAt statement point data)
  terminal statement point opening := Fin.append (native.terminal statement point opening.1)
    (links.terminal statement opening.2)
  Out := native.Out × LinkedStatement Statement phase × (Fin admitted.logT → F128) ×
    StraddleOpening load store
  output statement point opening :=
    (native.output statement point opening.1, statement, point, opening.2)
  outputClaims := {claim | (claim.1.1, claim.2) ∈ native.outputClaims ∧
    claim.1.2.2.2 = links.openingAt claim.1.2.1 claim.1.2.2.1 claim.2}
  routers_le := native.routers_le.trans (Nat.le_add_right _ _)
  outputSlotPoint output := native.outputSlotPoint output.1
  outputCyclePoint output := native.outputCyclePoint output.1
  outputLinks output := native.outputLinks output.1

end BinaryJoltQed.Piop.Integer.Bridge
