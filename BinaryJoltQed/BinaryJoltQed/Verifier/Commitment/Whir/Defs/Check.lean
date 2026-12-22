import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Bridge
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Lookup
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.State

/-!
# WHIR typed validation

Before the first transcript event of an opening, the verifier checks the retained state, the
proof's shape and the request. Each check below returns Rust's first error, in Rust's order.

The typed path (`whir/verify/body.rs::OpeningBody::new`) checks the retained geometry with the
`GeometryMismatch` arguments swapped, then the parameter set, then the whole typed proof
(`Opening.check`), then the commit sample count and the level dimensions. The streaming path
(`whir/verify/body.rs::OpeningBody::streamed`) has no proof to check yet. It checks the geometry
without the swap, then the sample count and the level dimensions. Both paths then check the
request (`whir/verify.rs::WhirBits::opening_body`).

Neither path checks the retained parameter set against the schedule. The commit program builds
every retained state, and it takes the schedule from the lookup (`checkCommitment`). The theorems
in `Commitment/Whir/Sound.lean` carry that as the hypothesis `State.WellFormed`.

Rust stores each closing round as a scalar pair, so a typed Rust proof cannot hold an affine
closing round. Lean's `Opening` stores closing rounds as `Round`. `TypedOpening` restricts it to
scalar closing rounds, which is the input the typed path takes.

## Main definitions

* `nonceOk`, `checkNonce`, `checkLength`: the nonce and length checks.
* `LevelProof.check`, `Opening.check`: the typed proof check.
* `TypedOpening`: an opening whose closing rounds are scalar pairs, as in Rust's typed proof.
* `checkGeometry`, `checkDimensions`, `checkCovered`, `checkLevels`, `checkTyped`,
  `checkStreamed`: the retained-state checks.
* `checkRequest`: the request check, which returns the 128 partials.
* `checkCommitment`: the commit phase's checks, which return the schedule.

## Main results

This module states no theorems. `Commitment/Whir/Sound.lean` states `Opening.check_eq_ok_iff`.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The nonce fits a site of difficulty `bits`: absent at difficulty 0, and otherwise present
and below $2^{\mathrm{bits}+7}$. This is the decidable form of `NonceOk`.
`crates/binary-jolt-verifier/src/whir/wire.rs::validate_nonce` -/
def nonceOk (bits : Nat) : Option UInt32 → Bool
  | none => bits == 0
  | some nonce => 0 < bits && nonce.toNat < 2 ^ (bits + 7)

/-- Rejects a nonce that does not fit its site with `nonceShape`.
`crates/binary-jolt-verifier/src/whir/wire.rs::validate_nonce` -/
def checkNonce (bits : Nat) (nonce : Option UInt32) (site : Site) : Except Error Unit :=
  unless nonceOk bits nonce do throw (.nonceShape site)

/-- Rejects a size `actual` that differs from `expected` with `shape`.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::check_length` -/
def checkLength (part : Part) (expected actual : Nat) : Except Error Unit :=
  unless expected = actual do throw (.shape part expected actual)

/-- The number of fields of a round of the given form: 4 when affine and 2 when scalar.
`crates/binary-jolt-verifier/src/whir/fold.rs::FoldForm::slots` -/
def slots (affine : Bool) : Nat := if affine then 4 else 2

/-- Checks the proof of level `i`, whose schedule entry is `level`. The order is Rust's: the
round count and forms, the nonce count, each fold nonce, the batch nonce, the message kind, the
overflow length, the sample or final value count, the position nonce, and the width of nonempty
leaves.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::validate`,
`crates/binary-jolt-verifier/src/whir/wire.rs::validate_rounds` -/
def LevelProof.check (schedule : Schedule) (i : Nat) (level : Level) (proof : LevelProof) :
    Except Error Unit := do
  checkLength .rounds level.k proof.rounds.size
  if let some round := proof.rounds.find? (·.isAffine != level.isJohnson) then
    throw (.shape .rounds (slots level.isJohnson) (slots round.isAffine))
  checkLength .nonce level.k proof.roundNonces.size
  for (bits, nonce, j) in (level.foldBits.toList.zip proof.roundNonces.toList).zipIdx.map
      (fun ((bits, nonce), j) => (bits, nonce, j)) do
    checkNonce bits nonce ⟨.fold, i, j⟩
  checkNonce (schedule.batchBits i) proof.batchNonce ⟨.batch, i, 0⟩
  let isLast : Bool := i + 1 == schedule.levels.size
  match proof.message, isLast with
  | .next _ overflow samples, false =>
    checkLength .overflow level.overflowLen overflow.size
    checkLength .laneValues (schedule.samplesBefore (i + 1)) samples.size
  | .final values overflow, true =>
    checkLength .overflow level.overflowLen overflow.size
    checkLength .finalValues (2 ^ schedule.res) values.size
  | .next .., true => throw (.shape .levels 1 0)
  | .final .., false => throw (.shape .levels 0 1)
  checkNonce level.positionBits proof.positionNonce ⟨.positions, i, 0⟩
  if proof.leaves.count ≠ 0 then
    checkLength .leaves level.leafBytes proof.leaves.width

/-- Checks the typed opening against `schedule`: the level count, the bridge nonce, each level
(`LevelProof.check`), then the closing round count, the closing nonce count and each closing
nonce. Rust stores closing rounds as scalar pairs and checks no closing form. `TypedOpening`
gives the same guarantee to the typed path.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::validate` -/
def Opening.check (schedule : Schedule) (proof : Opening) : Except Error Unit := do
  checkLength .levels schedule.levels.size proof.levels.size
  checkNonce schedule.bridgeBits proof.bridgeNonce ⟨.bridge, 0, 0⟩
  for (levelProof, level, i) in (proof.levels.toList.zip schedule.levels.toList).zipIdx.map
      (fun ((levelProof, level), i) => (levelProof, level, i)) do
    levelProof.check schedule i level
  checkLength .rounds schedule.res proof.closingRounds.size
  checkLength .nonce schedule.res proof.closingNonces.size
  for (bits, nonce, j) in (schedule.closingBits.toList.zip proof.closingNonces.toList).zipIdx.map
      (fun ((bits, nonce), j) => (bits, nonce, j)) do
    checkNonce bits nonce ⟨.closing, schedule.levels.size, j⟩

/-- A typed opening proof as Rust holds it. Rust stores each closing round as a scalar pair, so
every closing round is scalar.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof` -/
structure TypedOpening where
  /-- The opening. -/
  proof : Opening
  /-- Every closing round is scalar. -/
  scalar : proof.closingRounds.all (!·.isAffine) = true

/-- Rejects row exponents outside the range of a bit table.
`crates/binary-jolt-verifier/src/commitment.rs::BitsGeometry::validate` -/
private def checkRowExponent (logRows : Nat) : Except Error Unit :=
  unless 1 ≤ logRows ∧ logRows ≤ 32 do throw (.unsupportedGeometry logRows)

/-- Checks a geometry against the schedule: the row exponent lies in 1 through 32, the schedule
has $\mu = \mathrm{logRows} + 1$, and it has a level. It returns the first level. A mismatch
reports the schedule's row exponent as expected. With `swap`, as on the typed opening path, it
reports it as actual.
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::validate_geometry`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::new` -/
def checkGeometry (swap : Bool) (schedule : Schedule) (geometry : BitsGeometry) :
    Except Error Level := do
  checkRowExponent geometry.logRows
  unless schedule.mu = geometry.logRows + 1 do
    throw (if swap then .geometryMismatch geometry.logRows (schedule.mu - 1)
      else .geometryMismatch (schedule.mu - 1) geometry.logRows)
  let some first := schedule.levels[0]? | throw (.shape .levels 1 0)
  pure first

/-- The most domain variables a level may have: Rust's `MAX_DOMAIN_VARIABLES`, which is below
the 128 bits of the field.
`crates/binary-jolt-verifier/src/whir/params.rs::MAX_DOMAIN_VARIABLES` -/
def maxDomainVariables : Nat := 32

/-- Checks the dimensions of a domain table: $d$ is at most `maxDomainVariables`, then $c$ is at
most $d$. Each failure is `Shape{Levels}` with the bound as expected and the dimension as actual.
`crates/binary-jolt-verifier/src/whir/code.rs::DomainTable::check_dimensions` -/
def checkDimensions (c d : Nat) : Except Error Unit := do
  if maxDomainVariables < d then throw (.shape .levels maxDomainVariables d)
  if d < c then throw (.shape .levels d c)

/-- Checks that the table of dimensions $(c_0, d_0)$ covers a level with dimensions $(c, d)$:
the level's own dimensions, then $c \le c_0$, then $d \le d_0$.
`crates/binary-jolt-verifier/src/whir/code.rs::DomainTable::check_covered` -/
def checkCovered (c₀ d₀ c d : Nat) : Except Error Unit := do
  checkDimensions c d
  if c₀ < c then throw (.shape .levels c₀ c)
  if d₀ < d then throw (.shape .levels d₀ d)

/-- Checks the level dimensions of a schedule whose first level is `first`. It checks the first
level's table, then for each level in order its coverage and, at a Johnson level, the inequalities
$k \le 2^c$ and $2^c + k < 2^d$. A Johnson level that fails them is `invalidSchedule`.
`crates/binary-jolt-verifier/src/whir/verify.rs::check_levels` -/
def checkLevels (first : Level) (schedule : Schedule) : Except Error Unit := do
  checkDimensions first.c first.d
  for (level, i) in schedule.levels.toList.zipIdx do
    checkCovered first.c first.d level.c level.d
    if level.isJohnson ∧ (2 ^ level.c < level.k ∨ 2 ^ level.d ≤ 2 ^ level.c + level.k) then
      throw (.invalidSchedule i)

/-- The checks of the typed opening path before any transcript event: the retained geometry
with swapped mismatch arguments, the parameter set, the typed proof, the commit sample count and
the level dimensions.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::new` -/
def checkTyped (state : State) (typed : TypedOpening) : Except Error Unit := do
  let first ← checkGeometry true state.schedule state.geometry
  unless typed.proof.parameters = state.parameters do
    throw (.parameterSetMismatch state.parameters typed.proof.parameters)
  typed.proof.check state.schedule
  checkLength .commitSamples state.schedule.commitSamples state.samples.size
  checkLevels first state.schedule

/-- The checks of the streaming opening path before any read: the retained geometry, the commit
sample count and the level dimensions. There is no proof to check yet.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::streamed` -/
def checkStreamed (state : State) : Except Error Unit := do
  let first ← checkGeometry false state.schedule state.geometry
  checkLength .commitSamples state.schedule.commitSamples state.samples.size
  checkLevels first state.schedule

/-- Both the partials and the derived claim use the last column coordinate.
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsOpening::claim` -/
private def columnHigh (request : BitsOpening) : Except Error F128 :=
  match request.columnPoint.back? with
  | some x => .ok x
  | none => .error (.shape .columnPoint 8 request.columnPoint.size)

/-- Checks the request against the retained state and returns the 128 partials, in Rust's
order. The request must have the retained geometry. `slice_claims` then checks the geometry's
range, 8 column coordinates, `logRows` row coordinates and 256 column values. It folds the
columns at the last column coordinate. `BitsOpening::claim` retrieves that coordinate again
before `BitsClaim::validate_geometry` rechecks the range and the row count.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body`,
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsOpening::claim`,
`crates/binary-jolt-verifier/src/commitment.rs::BitsClaim::validate_geometry` -/
def checkRequest (state : State) (request : BitsOpening) : Except Error (Vector F128 128) := do
  unless request.geometry = state.geometry do
    throw (.geometryMismatch state.geometry.logRows request.geometry.logRows)
  let logRows := request.geometry.logRows
  checkRowExponent logRows
  checkLength .columnPoint 8 request.columnPoint.size
  checkLength .rowPoint logRows request.rowPoint.size
  checkLength .columns 256 request.columns.size
  let slices := partials request.columns (← columnHigh request)
  let _ ← columnHigh request
  checkRowExponent logRows
  checkLength .rowPoint logRows request.rowPoint.size
  pure slices

/-- The commit phase's checks, which return the schedule. Lean checks the raw set id first and
reports any id outside 1 through 6 as `unsupportedParameterSet`. It then checks the row exponent
and looks up the schedule, reporting a missing one as `missingParameters`. Rust's checks follow:
the geometry, the level count, the commit sample count and the level dimensions. The parameter
set of the context is the commitment's, so Rust's parameter check always passes here.
`crates/binary-jolt-verifier/src/whir/params.rs::TraceContext::for_opening`,
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::commit_with_context`,
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirCommitment::validate` -/
def checkCommitment (geometry : BitsGeometry) (commitment : Commitment) :
    Except Error Schedule := do
  unless 1 ≤ commitment.parameters ∧ commitment.parameters ≤ 6 do
    throw (.unsupportedParameterSet commitment.parameters)
  checkRowExponent geometry.logRows
  let some schedule := publicTrace commitment.parameters geometry
    | throw (.missingParameters geometry.logRows commitment.parameters)
  let first ← checkGeometry false schedule geometry
  checkLength .commitSamples schedule.commitSamples commitment.samples.size
  checkLevels first schedule
  pure schedule

end BinaryJoltQed.Verifier.Whir
