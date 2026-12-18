import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Openings
import BinaryJoltQed.Piop.Router.Cycles.Defs.Configured
import BinaryJoltQed.Piop.Straddle.Defs.Executable

/-!
# Straddle links at the native cycle openings

The straddle links follow the ports and any integer gather. They share the old
destination word and the load increment with the native batch, and the two families
share the kind code and RAM address with one another.

## Main definitions

* `StraddleOpening` contains just the additional fields of the proof.
* `StraddleLinks.member` uses the straddle link summand at the router's challenges.
* `attachStraddles` supplies the actual native openings to the link terminals.

## Main results

`ConfiguredCycleAdapter` states terminal agreement and honesty for the combined batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier Verifier.Transcript Router.Cycles

/-- The occupied links, loads first.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def straddleFamilies (load store : Bool) : List Straddle.Family :=
  (if load then [.load] else []) ++ (if store then [.store] else [])

/-- The extra opening message of the straddle members. Each family reports one
weight. Only the first reports the shared cells. Counts are native Variant openings.
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleOutputs::read_straddle` -/
structure StraddleOpening (load store : Bool) where
  /-- The kind code and address, present when at least one family is occupied. -/
  cells : (load || store) = true → Straddle.RouterCells
  /-- Each occupied family's weight in member order. -/
  weights : Fin (straddleFamilies load store).length → F128

variable {load store advicePresent : Bool}

/-- Read the shared cells. No terminal reads them when both families are absent. -/
def StraddleOpening.shared (opening : StraddleOpening load store) : Straddle.RouterCells :=
  if present : (load || store) = true then opening.cells present else ⟨0, 0⟩

/-- Assemble a family's opening values. Only a load uses the increment, and neither
family sends a separate copy of the old destination word.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def StraddleOpening.linkValues (opening : StraddleOpening load store)
    (values : CycleValues advicePresent load store)
    (index : Fin (straddleFamilies load store).length) : Straddle.LinkOpenings :=
  let wire : Straddle.LinkWire ((straddleFamilies load store).get index) :=
    ⟨opening.shared, opening.weights index, values.base.rdPre, fun _ => values.incrementValue⟩
  wire.memberOpenings

/-- The first occupied family supplies the shared code and address. Each family
supplies one weight. The verifier reads the increment from the native Memory opening.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleCycleMember::wire_outputs` -/
def StraddleOpening.wireOutputs (opening : StraddleOpening load store) : List F128 :=
  (if present : (load || store) = true then
    [(opening.cells present).code, (opening.cells present).address] else []) ++
    List.ofFn opening.weights

/-- The link claims, coefficients and cycle tables for the occupied families. The
coefficients come from the linked statement. The port reduction checks the same
claim and weight for each family on the record side.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleDraws` -/
structure StraddleLinks (admitted : Admitted) (O : OracleBundle) (Statement : Type)
    (load store : Bool) where
  /-- The claim of each family, fixed before the batching draw. -/
  claim : Statement → Fin (straddleFamilies load store).length → F128
  /-- Each family's three link coefficients, in kind, address and value order. -/
  coefficients : Statement → Fin (straddleFamilies load store).length → Straddle.LinkCoefficients
  /-- The kind code, lifted address and native words common to all links. -/
  shared : Statement → O.Data → Straddle.LinkColumn → Fin (2 ^ admitted.logT) → F128
  /-- The cycle weight obtained from each family's record pointers and link point. -/
  weight : Statement → O.Data → Fin (straddleFamilies load store).length →
    Fin (2 ^ admitted.logT) → F128

namespace StraddleLinks

variable {admitted : Admitted} {O : OracleBundle} {Statement : Type}
  (links : StraddleLinks admitted O Statement load store)

/-- The actual tables of one link use the family's weight and the common sources. -/
def tables (statement : Statement) (index : Fin (straddleFamilies load store).length)
    (data : O.Data) : Straddle.LinkColumn → Fin (2 ^ admitted.logT) → F128
  | .weight => links.weight statement data index
  | source => links.shared statement data source

/-- The quadratic straddle polynomial as a member of the degree-five cycle batch. -/
def member (statement : Statement) (index : Fin (straddleFamilies load store).length) :
    CycleMember admitted O :=
  let summand := Straddle.linkSummand admitted.logT ((straddleFamilies load store).get index)
    (links.coefficients statement index)
  { poly := fun fixed data => (summand.poly fixed (links.tables statement index data)).val
    degreeOf_le := fun fixed data coordinate =>
      ((summand.poly fixed (links.tables statement index data)).property coordinate).trans
        (by decide : 2 ≤ 5)
    partialEvalFirst_poly := fun fixed data challenge =>
      (summand.poly_fix challenge fixed (links.tables statement index data)).symm }

/-- The honest shared cells and weights at the common cycle point. -/
def openingAt (statement : Statement) (point : Fin admitted.logT → F128)
    (data : O.Data) : StraddleOpening load store where
  cells _ := ⟨Straddle.tableValue (links.shared statement data .code) point,
    Straddle.tableValue (links.shared statement data .address) point⟩
  weights index := Straddle.tableValue (links.weight statement data index) point

/-- The link verifier uses the native destination and, for loads, its increment.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms` -/
def terminal (statement : Statement) (values : CycleValues advicePresent load store)
    (opening : StraddleOpening load store) (index : Fin (straddleFamilies load store).length) :
    F128 :=
  let family := (straddleFamilies load store).get index
  let reported := opening.linkValues values index
  Straddle.evaluateLink (Straddle.linkTerms family (links.coefficients statement index))
    reported.weight reported.source

/-- The shared word openings must evaluate the same columns as the link summands.
Only a load needs the increment. -/
def NativeWordsAgree (statement : Statement) (point : Fin admitted.logT → F128)
    (values : CycleValues advicePresent load store) (data : O.Data) : Prop :=
  ((load || store) = true →
    values.base.rdPre = Straddle.tableValue (links.shared statement data .rdPre) point) ∧
  (load = true →
    values.incrementValue = Straddle.tableValue (links.shared statement data .inc) point)

end StraddleLinks

/-- Append the occupied straddle links to the batch. Each terminal reads the projection
of the very same opening passed to the native terminal. The output keeps the linked
statement and point needed to verify the additional cells at the final reduction.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def attachStraddles {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {Statement : Type} {phase : Option LinkPhase}
    (native : NativeBatch admitted oracles Statement phase)
    (project : native.Opening → CycleValues advicePresent load store)
    (links : StraddleLinks admitted oracles.bundle (LinkedStatement Statement phase) load store) :
    NativeBatch admitted oracles Statement phase where
  count := native.count + (straddleFamilies load store).length
  member statement := Fin.append (native.member statement) (links.member statement)
  claim statement := Fin.append (native.claim statement) (links.claim statement)
  Opening := native.Opening × StraddleOpening load store
  openingAt statement point data :=
    (native.openingAt statement point data, links.openingAt statement point data)
  terminal statement point opening := Fin.append (native.terminal statement point opening.1)
    (links.terminal statement (project opening.1) opening.2)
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
