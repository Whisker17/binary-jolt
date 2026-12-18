import BinaryJoltQed.Piop.Composition.Configured.Defs.Empty

/-!
# The batches and schedule fixed by a configured header

RV64I and RV64I_Zicclsm disable M and always take the branch without an M reservation.
RV64IM and RV64IM_Zicclsm enable M and take that branch only when all M capacities
are zero. Any positive M capacity selects the arithmetic plan, even at zero live count.

## Main definitions

* `afterCommit` selects the batches from the admitted header.
* `headerMoves` selects the moves after the original commitment.

## Main results

`afterCommit_follows` in `Proofs/Schedule.lean` checks the batches against the moves.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Integer Integer.Records

variable {shape : Spec.Shape}

/-- The verifier skips M registration when M is disabled. With M enabled but no
reservation, registration still checks that there are no native M endpoints.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def afterCommit (inst : Spec.Instance shape) (scope : shape.configuration.InScope = true) :
    Batches (original shape) :=
  match selected : shape.bitzPlan with
  | none => emptyBatches inst scope
  | some plan =>
    let recovered := plan_recovered inst plan selected
    let integer := shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1)
    let sparse := (arithmeticPlan inst.header.integerCapacity inst.header.integerCount plan).get
      (Option.isSome_iff_exists.mpr recovered.2)
    let live : LivePlan inst :=
      ⟨scope, plan, integer, sparse, selected, (Option.some_get _).symm, (Option.some_get _).symm⟩
    live.batches

open Classical in
/-- The schedule after the first commitment for a configuration in scope.
The moves are those of `Composition.headerMoves`, with the scope in place of mask 3.
An admitted instance is needed only to justify the window bounds and plan recovery.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def headerMoves (shape : Spec.Shape) (scope : shape.configuration.InScope = true) : Moves :=
  if possible : Nonempty (Spec.Instance shape) then
    match selected : shape.bitzPlan with
    | none => (headerWindows shape possible).empty
    | some plan =>
      have recovered : (∃ integer, shape.placement.integer = some integer) ∧
          ∃ sparse, arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan = some sparse :=
        possible.elim fun inst => plan_recovered inst plan selected
      let integer := shape.placement.integer.get (Option.isSome_iff_exists.mpr recovered.1)
      let sparse := (arithmeticPlan (shape.header 0).integerCapacity (shape.header 0).integerCount plan).get
        (Option.isSome_iff_exists.mpr recovered.2)
      have bounded : sparse.layout.ResidualBounded := by
        obtain ⟨inst⟩ := possible
        let live : LivePlan inst :=
          ⟨scope, plan, integer, sparse, selected, (Option.some_get _).symm,
            (Option.some_get _).symm⟩
        exact live.valid.bounded
      liveMoves shape possible plan integer sparse bounded
  else .done

end BinaryJoltQed.Piop.Composition.Configured
