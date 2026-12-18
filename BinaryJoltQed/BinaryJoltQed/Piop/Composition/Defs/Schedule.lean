import BinaryJoltQed.Piop.Composition.Defs.Registration

/-!
# The schedule fixed by a mask-3 header

The placement selects the native windows. The integer plan, when present,
also fixes the prime source, the exponent levels and the sparse windows.
No message or draw supplies data to this construction.

## Main definitions

* `frontMoves` selects the prime and exponent protocols.
* `liveMoves` joins the arithmetic and sparse batches to the native windows.
* `headerMoves` selects the full schedule after the original commitment.

## Main results

`afterCommit_follows` checks this schedule for every instance of the shape.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction Integer Integer.Records

/-- A sampled plan draws uniformly among primes of the selected interval.
Both prime sources use the same modular equations.
`crates/binary-jolt-verifier/src/bitz/plan/prime.rs::PrimeSource::choose` -/
def modularMoves (plan : Spec.BitzPlan) (system : IntegerSystem) : Moves :=
  match plan.prime with
  | .fixed => Moves.batch (bitzFrontProtocolSpec (fixedSource plan.rank) system)
  | .sampled choice =>
    Moves.batch (idealBitzFrontProtocolSpec (idealInterval plan.rank choice) system)

/-- A multilevel plan commits the payload before the first exponent challenge.
The residual bound supplies the integer system of the admitted layout.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` -/
def frontMoves (plan : Spec.BitzPlan) (sparse : SparsePlan)
    (bounded : sparse.layout.ResidualBounded) (auxiliary : Bool) : Moves :=
  let start := modularMoves plan (sparse.layout.toIntegerSystem bounded)
  start.followedBy <| if auxiliary then
    Moves.batch (configuredPayloadProtocolSpec sparse.schedule sparse.leafSources)
  else
    Moves.batch (logicalArgumentProtocolSpec sparse.schedule sparse.leafSources)

/-- The sparse draw precedes the joint outer batch. The prepared windows then
determine the gathers, record checks, memory arguments and openings.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def liveMoves (shape : Spec.Shape) (possible : Nonempty (Spec.Instance shape))
    (plan : Spec.BitzPlan) (integer : Spec.IntegerPlacement) (sparse : SparsePlan)
    (bounded : sparse.layout.ResidualBounded) : Moves :=
  let windows := headerWindows shape possible
  let auxiliary := if sparse.schedule.nonterminalCount = 0 then false else true
  (frontMoves plan sparse bounded auxiliary).followedBy <|
  (Moves.batch (sparseDrawProtocolSpec sparse.shape.drawCount)).followedBy <|
  (windows.outer (sparseWindows sparse.shape)).followedBy <|
  windows.registered (recordWindows shape integer sparse) auxiliary

open Classical in
/-- The mask-3 schedule after the first commitment. An admitted instance is needed
only to justify the window bounds and the success of plan recovery. The counts of
`shape.header 0` are independent of the final PC. An uninhabited shape has no tail.
`crates/binary-jolt-verifier/src/verifier.rs::verify_body` -/
def headerMoves (shape : Spec.Shape) (mask : shape.configuration.mask = 3) : Moves :=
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
          ⟨mask, plan, integer, sparse, selected, (Option.some_get _).symm,
            (Option.some_get _).symm⟩
        exact live.valid.bounded
      liveMoves shape possible plan integer sparse bounded
  else .done

end BinaryJoltQed.Piop.Composition
