import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Batch
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Check
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Code
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Fold
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Merkle
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Positions
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Stream
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# The WHIR commit program and opening walk

`commit` is the commit phase as a transcript program. The opening walk visits the levels in
order, as `crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` does. One definition,
`walk`, serves two sources of proof messages:

* `typedSource` takes them from a `TypedOpening`, after `checkTyped` has checked its shape.
  `opening` is the typed program
  (`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::verify_opening`).
* `streamSource` reads each one from the execution stream at the point where Rust reads it.
  `openingStream` is the production walk
  (`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::verify_opening_stream`,
  `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`).

A source reads a fold or closing round together with its nonce, as
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::record` does. It reads
the whole level message before the verifier absorbs it, and reads the leaves and siblings after
the position draws. The streaming source reads exactly the siblings that the drawn positions
need (`hintSiblings`).

Both programs return the claims, positions, folded values and closing identity in `Opened`.

## Main definitions

* `checkSite`, `absorbFields`, `drawElements`: transcript steps shared by every phase.
* `commit`: the commit program.
* `Walk`, `Source`, `walk`: the walk state, a message source and the walk over it.
* `typedSource`, `opening`: the typed opening program.
* `WalkError`, `Streaming`, `streamSource`, `openingStream`: the production walk.

## Main results

This module states no theorems. `Commitment/Whir/Sound.lean` states them.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- Runs a check that touches no transcript state inside a transcript program. Its error stops
the program, as Rust's `?` on a `WhirError` does.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirError` -/
def liftCheck {α : Type} : Except Error α → FS Error α
  | .ok value => pure value
  | .error error => failWith error

/-- Rejects a nonce that does not fit the difficulty with `nonceShape`, then checks the proof
of work on the transcript. For a valid schedule, a failed transcript check is
`grindRejected`, which Rust reports as `PhaseProofOfWork` at `site`. An excessive difficulty
can cause `grindShape`. A site of difficulty 0 has no nonce and no event.
`crates/binary-jolt-verifier/src/whir/verify.rs::check_site` -/
def checkSite (bits : Nat) (nonce : Option UInt32) (site : Site) : FS Error Unit := do
  liftCheck (checkNonce bits nonce site)
  checkGrind bits (nonce.map UInt32.toUInt64)

/-- Absorbs a block of field elements as one message. An empty block absorbs nothing.
`crates/binary-jolt-verifier/src/whir/challenge.rs::append_elements` -/
def absorbFields (values : Array F128) : FS Error Unit :=
  if values.isEmpty then pure () else absorbMsg (.fields values)

/-- Draws `count` field elements, each in its own 16-byte draw.
`crates/binary-jolt-verifier/src/whir/challenge.rs::draw_point` -/
def drawElements : Nat → FS Error (Array F128)
  | 0 => pure #[]
  | count + 1 => do
    let first ← challenge
    let rest ← drawElements count
    pure (#[first] ++ rest)

/-- Draws one point per sample value, then absorbs the values. Returns the samples, each a point
and its claimed value.
`crates/binary-jolt-verifier/src/whir/verify.rs::draw_samples` -/
def drawSamples (values : Array F128) : FS Error (Array (F128 × F128)) := do
  let points ← drawElements values.size
  absorbFields values
  pure (points.zip values)

/-- The commit program. It runs `checkCommitment`, absorbs the root, then draws the sample points
and absorbs the sample values. The state keeps the suite, geometry, root, samples, schedule and
parameter set.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::commit_with_context` -/
def commit (suite : HashSuite) (geometry : BitsGeometry) (commitment : Commitment) :
    FS Error State := do
  let schedule ← liftCheck (checkCommitment geometry commitment)
  absorbMsg (.digest commitment.root)
  let samples ← drawSamples commitment.samples
  pure { suite, geometry, root := commitment.root, samples, schedule
         parameters := commitment.parameters }

/-- One fold or closing round from the running claim `sigma`. It absorbs the round's fields,
checks the site, draws $a$ and, in an affine round, $b$. It returns the next claim and the
challenges. The challenge form follows the round's form, so `nextClaim` always succeeds. Rust
reports a form mismatch as `Shape{Rounds}`.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::round` -/
def roundStep (sigma : F128) (round : Round) (nonce : Option UInt32) (bits : Nat) (site : Site) :
    FS Error (F128 × Challenge) := do
  absorbMsg (.fields round.fields)
  checkSite bits nonce site
  let a ← challenge
  let challenges ← match round with
    | .scalar .. => pure (Challenge.scalar a)
    | .affine .. => do
      let b ← challenge
      pure (Challenge.affine a b)
  match nextClaim sigma round challenges with
  | some next => pure (next, challenges)
  | none => failWith (.shape .rounds (slots challenges.isAffine) round.fields.size)

/-- Absorbs a level message and draws the next level's sample points. A message before the last
level absorbs the root, the overflow, then draws one point per sample value and absorbs the
values. It returns the samples. The final message absorbs the final values, then the overflow.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::message` -/
def messageStep : LevelMessage → FS Error (Array (F128 × F128))
  | .next root overflow values => do
    absorbMsg (.digest root)
    absorbFields overflow
    drawSamples values
  | .final values overflow => do
    absorbFields values
    absorbFields overflow
    pure #[]

/-- The opened positions of level `i`: check the position site, draw the position elements and
apply the position rule. An exact level draws nothing and opens every position. A Johnson level
with no queries fails as `Shape{Leaves}` with expected 1 and actual 0, after the position site
and before any draw. The helper assumes a domain width of at most 32: for a wider level Rust
returns `LengthOverflow{Leaves}` before the query-count check, and both complete walks reject
such a level earlier through `checkLevels`.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::positions`,
`crates/binary-jolt-verifier/src/whir/challenge.rs::draw_positions` -/
def positionsStep (level : Level) (i : Nat) (nonce : Option UInt32) : FS Error (Array Nat) := do
  checkSite level.positionBits nonce ⟨.positions, i, 0⟩
  if let .johnson 0 _ := level.kind then failWith (.shape .leaves 1 0)
  let words ← drawElements level.wordDraws
  pure (level.positions words)

/-- Authenticates the leaves of level `i` against `root` and returns the folded value at each
opened position. After authentication, the leaf must contain one field element per lane and
any overflow must fit the code dimension and Rust's 64-coefficient buffer. Lean measures the
leaf width in bytes. Rust divides its width in 64-bit words by two to count field elements.
As in `verifyMultiproof`, the domain and lane counts must fit a 64-bit host. In particular,
the fold has fewer than 64 challenges on the supported schedules.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::authenticate`,
`crates/binary-jolt-verifier/src/whir/fold.rs::LeafFold::folded_leaf_view`,
`crates/binary-jolt-verifier/src/whir/fold.rs::check_fold_width`,
`crates/binary-jolt-verifier/src/whir/projection.rs::OverflowScratch::evaluate` -/
def authenticate (suite : HashSuite) (root : Digest) (i : Nat) (level : Level)
    (positions : Array Nat) (leaves : Leaves) (digests : Array Digest) (lane : Array Challenge)
    (overflow : Array F128) : Except Error (Array F128) := do
  verifyMultiproof suite root level.d level.leafBytes positions leaves digests i
  checkLength .laneValues (2 ^ lane.size) (leaves.width / 16)
  if !overflow.isEmpty then
    let limit := min 64 (2 ^ min level.c 31)
    if 32 ≤ level.c ∨ limit < overflow.size then
      throw (.shape .overflow limit overflow.size)
  pure <| positions.mapIdx fun leaf position =>
    foldLeaf lane leaves leaf (ofRaw position) +
      overflowAt level.c overflow (coordinates (ofRaw position) (level.c + 1))

/-- Checks the final code dimensions, coefficient count and position bounds before comparing
the folded values with the code in position order.
`crates/binary-jolt-verifier/src/whir/code.rs::final_code`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::complete` -/
def checkFinal (level : Level) (positions : Array Nat) (values folded : Array F128) :
    Except Error Unit := do
  checkDimensions level.c level.d
  checkLength .finalValues (2 ^ level.c) values.size
  if let some position := positions.find? (fun x => decide (2 ^ level.d ≤ x)) then
    throw (.finalCodeMismatch position)
  let code := finalCode level.c level.d values positions
  match ((positions.zip folded).zip code).find? (fun ((_, value), expected) => value != expected)
  with
  | some ((position, _), _) => throw (.finalCodeMismatch position)
  | none => pure ()

/-- The state of the opening walk.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` -/
structure Walk where
  /-- The running claim $\sigma$. -/
  sigma : F128
  /-- The challenges $a$ drawn so far, which form the final point. -/
  q : Array F128
  /-- The batches entered so far, with their challenges. -/
  batches : Array Batch
  /-- The root of the current level. -/
  root : Digest
  /-- The batch the next level enters, with its challenges still 0. -/
  pending : Option Batch
  /-- The challenges of the current level's fold rounds. -/
  lane : Array Challenge
  /-- The final values, once the last level has sent them. -/
  finalValues : Array F128
  /-- The running claim entering each level's fold rounds. -/
  batched : Array F128
  /-- The opened positions of each level. -/
  positions : Array (Array Nat)
  /-- The folded values of each level. -/
  folded : Array (Array F128)

/-- The walk's start from the bridge claim `sigma` and the challenge `gamma`. With commit samples
it enters their batch at offset 0, with $\lambda = 0$ and $\gamma = \gamma_0$.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::new` -/
def Walk.start (state : State) (sigma gamma : F128) : Walk :=
  let base : Walk :=
    { sigma, q := #[], batches := #[], root := state.root, pending := none, lane := #[]
      finalValues := #[], batched := #[], positions := #[], folded := #[] }
  if state.samples.isEmpty then base
  else
    let batch : Batch :=
      { lam := 0, gam := gamma, offset := 0, positions := #[], values := #[]
        samples := state.samples }
    { base with sigma := sigma + batch.claim, batches := #[batch] }

/-- The source of the proof messages of an opening, in a monad `m` that runs transcript
programs. Each read happens at the point where Rust reads the message.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Evidence` -/
structure Source (m : Type → Type) where
  /-- Runs a transcript program. -/
  run : {α : Type} → FS Error α → m α
  /-- The bridge nonce.
  `crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::bridge_nonce` -/
  bridgeNonce : m (Option UInt32)
  /-- The batch nonce of level `i`.
  `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::enter` -/
  batchNonce : (i : Nat) → m (Option UInt32)
  /-- Fold round `j` of level `i`, of the level's form, with its nonce of difficulty `bits`.
  `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::record` -/
  round : (i j : Nat) → (affine : Bool) → (bits : Nat) → m (Round × Option UInt32)
  /-- The message of level `i`.
  `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete` -/
  message : (i : Nat) → (level : Level) → m LevelMessage
  /-- The position nonce of level `i`.
  `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete` -/
  positionNonce : (i : Nat) → (level : Level) → m (Option UInt32)
  /-- The leaves and siblings of level `i` at `positions`.
  `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints` -/
  hints : (i : Nat) → (level : Level) → (positions : Array Nat) → m (Leaves × Array Digest)
  /-- Closing round `j`, scalar, with its nonce of difficulty `bits`.
  `crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
  closing : (j : Nat) → (bits : Nat) → m (Round × Option UInt32)

section Walk

variable {m : Type → Type} [Monad m] (source : Source m)

/-- Enters level `i` when a batch is pending: read the batch nonce, check the batch site, draw
$\lambda$ and, at a Johnson level, $\gamma$. The batch's claim joins the running claim. Level 0
has no pending batch.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::enter`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::enter` -/
def enterLevel (schedule : Schedule) (i : Nat) (level : Level) (walk : Walk) : m Walk := do
  match walk.pending with
  | none => pure walk
  | some pending =>
    let nonce ← source.batchNonce i
    source.run do
      checkSite (schedule.batchBits i) nonce ⟨.batch, i, 0⟩
      let lam ← challenge
      let gam ← if level.isJohnson then challenge else pure 0
      let batch := { pending with lam, gam }
      pure { walk with sigma := walk.sigma + batch.claim, batches := walk.batches.push batch
                       pending := none }

/-- Runs the fold rounds of level `i`, recording the claim that enters them. Each round is read
with its nonce, then processed by `roundStep`.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::fold_read` -/
def foldLevel (i : Nat) (level : Level) (walk : Walk) : m Walk :=
  let entered : Walk := { walk with batched := walk.batched.push walk.sigma, lane := #[] }
  level.foldBits.toList.zipIdx.foldlM (init := entered) fun walk (bits, j) => do
      let (round, nonce) ← source.round i j level.isJohnson bits
      let (sigma, challenges) ← source.run (roundStep walk.sigma round nonce bits ⟨.fold, i, j⟩)
      pure { walk with sigma, q := walk.q.push challenges.a, lane := walk.lane.push challenges }

/-- Completes level `i` after its fold rounds. It reads and absorbs the message, reads the
position nonce, draws the positions, reads the leaves and siblings, authenticates them and folds
them. A level before the last defers its batch to the next level and moves to the next root. The
last level checks the final code.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::complete`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::complete`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::defer` -/
def completeLevel (suite : HashSuite) (i : Nat) (level : Level) (walk : Walk) : m Walk := do
  let message ← source.message i level
  let samples ← source.run (messageStep message)
  let nonce ← source.positionNonce i level
  let positions ← source.run (positionsStep level i nonce)
  let (leaves, digests) ← source.hints i level positions
  let folded ← source.run <| liftCheck <|
    authenticate suite walk.root i level positions leaves digests walk.lane message.overflow
  let walk := { walk with positions := walk.positions.push positions
                          folded := walk.folded.push folded }
  match message with
  | .next root _ _ =>
    pure { walk with
      root
      pending := some { lam := 0, gam := 0, offset := walk.q.size, positions, values := folded
                        samples } }
  | .final values _ => do
    source.run (liftCheck (checkFinal level positions values folded))
    pure { walk with finalValues := values }

/-- Runs the closing rounds. Each is read as a scalar round with its nonce, at the closing site
whose level is the number of levels.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
def closingRounds (schedule : Schedule) (walk : Walk) : m Walk :=
  schedule.closingBits.toList.zipIdx.foldlM (init := walk) fun walk (bits, j) => do
    let (round, nonce) ← source.closing j bits
    let (sigma, challenges) ← source.run
      (roundStep walk.sigma round nonce bits ⟨.closing, schedule.levels.size, j⟩)
    pure { walk with sigma, q := walk.q.push challenges.a }

end Walk

/-- The closing identity. The final weight $\omega$ is the bridge weight at the table point
$(\rho_7, \text{row point})$ plus every batch's weight at the final point $q$. The expected value
is the final message's multilinear extension at the last `res` coordinates of $q$, times
$\omega$. Returns the final claim and the expected value when they agree. Rust rejects a final
point shorter than $\mu - \mathrm{res}$ as `ClosingIdentityMismatch`. For an oversized
evaluation, Rust reports the suffix length as expected and the first index outside its
hypercube as actual. With more than 64 coordinates and a nonempty vector, Rust reports
index zero. The helper assumes each batch's code dimension matches the final point, which the
complete walks establish: it omits Rust's per-batch weight dimension checks, which return
`ClosingIdentityMismatch` before the final values are evaluated.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`,
`crates/binary-jolt-verifier/src/whir/claim_batch.rs::ClaimBatch`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::weight`,
`crates/binary-jolt-verifier/src/whir/verify.rs::evaluate`,
`crates/binary-jolt-verifier/src/whir/verify.rs::point_error` -/
def closingIdentity (schedule : Schedule) (request : BitsOpening) (alpha : F128) (walk : Walk) :
    Except Error (F128 × F128) := do
  let start := schedule.mu - schedule.res
  if walk.q.size < start then throw .closingIdentityMismatch
  let tablePoint := #[request.columnPoint[7]!] ++ request.rowPoint
  let omega := bridgeWeight tablePoint walk.q alpha +
    (walk.batches.toList.map fun batch => batch.eval walk.q).sum
  let suffix := walk.q.extract start walk.q.size
  if !walk.finalValues.isEmpty then
    if 64 < suffix.size then throw (.shape .finalValues suffix.size 0)
    if suffix.size < 64 ∧ 2 ^ suffix.size < walk.finalValues.size then
      throw (.shape .finalValues suffix.size (2 ^ suffix.size))
  let expected := evalFinal walk.finalValues suffix * omega
  unless walk.sigma = expected do throw .closingIdentityMismatch
  pure (walk.sigma, expected)

/-- The opening walk over `source`, from the partials `slices`. It reads the bridge nonce,
checks the bridge site, draws $\alpha$ and, with commit samples, $\gamma_0$. It then visits every
level, runs the closing rounds and checks the closing identity. It returns the recorded values.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Entry::draw`,
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
def walk {m : Type → Type} [Monad m] (source : Source m) (state : State)
    (request : BitsOpening) (slices : Vector F128 128) : m Opened := do
  let schedule := state.schedule
  let bridgeNonce ← source.bridgeNonce
  let (alpha, start) ← source.run do
    checkSite schedule.bridgeBits bridgeNonce ⟨.bridge, 0, 0⟩
    let alpha ← challenge
    let gamma ← if state.samples.isEmpty then pure 0 else challenge
    pure (alpha, Walk.start state (tau slices alpha) gamma)
  let walked ← schedule.levels.toList.zipIdx.foldlM (init := start) fun walk (level, i) => do
    let walk ← enterLevel source schedule i level walk
    let walk ← foldLevel source i level walk
    completeLevel source state.suite i level walk
  let walked ← closingRounds source schedule walked
  let closing ← source.run (liftCheck (closingIdentity schedule request alpha walked))
  pure { levelZero := start.sigma, batched := walked.batched, positions := walked.positions
         folded := walked.folded, closing }

/-- The source of a decoded opening that `checkTyped` has checked. Each read is a lookup.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Evidence` -/
def typedSource (typed : TypedOpening) : Source (FS Error) :=
  let proof := typed.proof
  { run := fun program => program
    bridgeNonce := pure proof.bridgeNonce
    batchNonce := fun i => pure proof.levels[i]!.batchNonce
    round := fun i j _ _ =>
      pure (proof.levels[i]!.rounds.getD j (.scalar 0 0), proof.levels[i]!.roundNonces.getD j none)
    message := fun i _ => pure proof.levels[i]!.message
    positionNonce := fun i _ => pure proof.levels[i]!.positionNonce
    hints := fun i _ _ => pure (proof.levels[i]!.leaves, proof.levels[i]!.digests)
    closing := fun j _ =>
      pure (proof.closingRounds.getD j (.scalar 0 0), proof.closingNonces.getD j none) }

/-- The typed opening program. It runs `checkTyped`, then `checkRequest`, then the walk over the
decoded proof.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::verify_opening`,
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` -/
def opening (state : State) (request : BitsOpening) (typed : TypedOpening) :
    FS Error Opened := do
  let slices ← liftCheck do
    checkTyped state typed
    checkRequest state request
  walk (typedSource typed) state request slices

/-- A failure of the production walk: a WHIR check or a stream read.
`crates/binary-jolt-verifier/src/whir/error.rs::WhirError` -/
inductive WalkError where
  /-- A WHIR check fails. -/
  | check (error : Error)
  /-- A stream read fails, or the positions fail the hint check. -/
  | read (error : StreamError)
  deriving DecidableEq, Repr

/-- The production walk's monad: transcript programs that also advance a stream cursor.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream` -/
abbrev Streaming := StateT Stream.Cursor (FS WalkError)

/-- Runs a stream read inside the production walk. A failed read stops the walk.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream` -/
def liftRead {α : Type} (read : OpeningRead α) : Streaming α := fun cursor =>
  match read cursor with
  | .ok result => .pure result
  | .error error => .fail (.read error)

/-- Reads the leaves and siblings of level `i` at `positions`. The positions first pass the hint
check, which gives the sibling count. Then come one row per position and the siblings.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::hints` -/
def readHints (i : Nat) (level : Level) (positions : Array Nat) :
    OpeningRead (Leaves × Array Digest) := do
  let some siblings := hintSiblings level positions | throw (.hints i)
  let rows ← Ordered.wire (Stream.rows positions.size level.leafBytes)
  let digests ← Ordered.wire (Stream.siblings siblings)
  pure ({ width := level.leafBytes, count := positions.size, bytes := rows.val
          size_eq := rows.property }, digests)

/-- The source that reads each message from the execution stream under `schedule`.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages` -/
def streamSource (schedule : Schedule) : Source Streaming where
  run program := StateT.lift (program.mapError .check)
  bridgeNonce := liftRead (Ordered.wire (Stream.nonce schedule.bridgeBits))
  batchNonce i := liftRead (Ordered.wire (Stream.nonce (schedule.batchBits i)))
  round _ _ affine bits := liftRead (Ordered.round affine bits)
  message i level := liftRead (Ordered.message schedule i level)
  positionNonce _ level := liftRead (Ordered.wire (Stream.nonce level.positionBits))
  hints i level positions := liftRead (readHints i level positions)
  closing _ bits := liftRead (Ordered.round false bits)

/-- The production opening walk. It runs `checkStreamed`, then `checkRequest`, then the walk
over the stream. It reads no byte past the closing rounds, and the caller checks the end of the
stream.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::verify_opening_stream` -/
def openingStream (state : State) (request : BitsOpening) : Streaming Opened := do
  let slices ← (streamSource state.schedule).run <| liftCheck do
    checkStreamed state
    checkRequest state request
  walk (streamSource state.schedule) state request slices

end BinaryJoltQed.Verifier.Whir
