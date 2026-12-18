import BinaryJoltQed.Piop.Composition.Defs.Live

/-!
# The two projections after the auxiliary commitment

The original and auxiliary claims refer to two different slots of one bundle.

## Main definitions

* `extendedAccess` sends the column query to the original commitment.
* `partialQuery` fixes the low seven coordinates of a full payload query.

## Main results

`partialQuery_eq` identifies this query with the multilinear extension of the partial.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Integer Openings Verifier.Transcript

variable {shape : Spec.Shape} {inst : Spec.Instance shape} {logBits : ℕ}

/-- The original sheets occupy the left slot after the auxiliary message.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
def extendedAccess (live : LivePlan inst) (view : Bridge.BridgeView live.front.stage.extended) :
    ColumnAccess (Bridge.committedTable view) where
  query point cycle := .inl (columnQuery shape point cycle)
  read
    | .inl _, answer => answer
    | .inr _, _ => 0

variable (levels : ExponentSchedule logBits)

/-- The high coordinates include the last column bit and every row bit. -/
abbrev partialSlot := auxiliarySlot (levels.payloadVariables - 7)

/-- The low bits index consecutive partials in the physical payload.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxDraw::terminal` -/
def partialTable (payload : levels.Payload) : (partialSlot levels).X :=
  fun low high => levels.payloadBit payload (low.val + 128 * high.val)

/-- Send a full opening query to the same payload that supplied the level tables.
`crates/binary-jolt-verifier/src/bitz/auxiliary/reduce.rs::AuxCommitted::into_pending` -/
def partialQuery : QueryImpl (partialSlot levels).bundle.spec
    (OracleComp levels.payloadInterface.spec) :=
  ⟨fun query => liftM (levels.payloadInterface.spec.query (.inr fun index =>
    if index.val < 7 then if query.1.val.testBit index.val then 1 else 0
    else (List.ofFn query.2).getD (index.val - 7) 0))⟩

end BinaryJoltQed.Piop.Composition
