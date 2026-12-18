import BinaryJoltQed.Tests.Verifier.RouteWeights
import BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter
import BinaryJoltQed.Verifier.Stages.Router.Slots

/-!
# The `router/slots` stage against Rust's transcript

The test runs the stage on messages from all 16 proofs of fixture family 4
(`fixtures/runs/<program>.json`), including
the panicking counting loop with three RAM chunks and one bytecode chunk.
For each run the test:

* runs the Spartan outer stage as `Tests/Verifier/Stages/SpartanOuter.lean` does, from the state
  after the commitment absorb, and keeps its output and the state after it;
* decodes the stage with `Slots.decode` from the start of the `router.slots` section, which must
  follow `spartan.outer`; the body must end where the section ends, and the bytes of the 17 round
  nonces must be their canonical encodings at difficulty `bitsFor 2`;
* runs `Slots.run` on the duplex with `Events.runVerifiedLog` from the `spartan.outer` values and point:
  the run must accept, its 76 events must be Rust's from the first lane draw on, and it must end
  with the absorb of the section's last 16 bytes before Rust's next challenge draw;
* replays the rest of Rust's events from the state after the stage, which must reach Rust's final
  state;
* flips the first byte of the Variant fold, which lies in the last 80 bytes of the section. Rust
  absorbs the folds only after the terminal check
  (`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` calls
  `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_inputs`, which compares
  `coefficient * term` with the reduced claim before `append_output_values`), so the rounds still
  accept and Rust fails the terminal equation with `StageClaimOutputMismatch { stage: 3 }`. The
  Lean run must reject it with `outputMismatch 3` after Rust's
  events up to the five fold absorbs;
* flips the first byte of round 0. Each round's coefficients are absorbed before its proof of
  work is checked. Rust's round reader
  (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`) checks the nonce
  after each round's coefficients and rejects the proof with `round k: proof of work rejected`
  at the first round $k$ whose check fails. The difficulty is one bit (`bitsFor 2`), so a check accepts exactly when the low bit of the
  squeezed word is zero (`crates/jolt-transcript/src/pow.rs::SpongePow::accepts`): deterministic
  for a given run, and probability 1/2 per round only if its low bit is modelled as fair. The
  Lean run must reject it with `grindRejected`: its events must be Rust's three draws, the absorb
  of round 0 must differ, and the last event must be the failing proof of work.
  The failing round depends on the run, and the test accepts a failure in any round.

The fixture records only the `spartan.outer` tamper, so the test takes both failure points from
Rust's code; it does not compare them with a recorded Rust rejection.

Every recorded nonce is small, so `handBuilt` decodes hand-built nonces up to the bound, the
bound itself in round 0 must be rejected as out of range, and a body one byte short must be
rejected as truncated.
`weightsAgree` checks `Weights.weight` against Rust's route weights of
`fixtures/route_weights.json`: the 11 layouts, five routers each.
-/

namespace BinaryJoltQed.Tests.Verifier.Stages.RouterSlots

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Grinding BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Stages.Router
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)
open BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter (canonicalRounds endsSection isChallenge inputs)

/-- The stage's message, read from `proof` as the run's sections place it: two section lookups,
one `Slots.decode`, and one pass over the nonce slots for `canonicalRounds`. -/
def message (proof : ByteArray) (run : Json) : Except String Slots.Msg := do
  let (_, spartanEnd) ← sectionRange run "spartan.outer"
  let (start, stop) ← sectionRange run "router.slots"
  unless start = spartanEnd do throw "router.slots does not follow spartan.outer"
  let (m, bodyEnd) ← (Slots.decode proof start).mapError fun e => s!"decode: {repr e}"
  let some g := (bitsFor 2).toOption.join | throw "the rounds have no nonces"
  unless canonicalRounds proof start 2 g (m.nonces.nonces.map (·.toNat)) do
    throw "the round nonces are not their canonical bytes"
  unless bodyEnd = stop do throw "the body does not end the router.slots section"
  pure m

/-- Check one run of program `record`: one header decode, the Spartan outer run, three runs of
the stage (honest and two tampers), and one replay of the run's remaining events. -/
def checkRun (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, headerEnd) ← runHeader run proof
  let logT := h.logT.toNat
  let adm ← admitted (← statement record) h
  let events ← readEvents run
  let some commitment := events[0]? | throw "no events"
  let start ← commitment.replay (← preambleOf adm)
  let (i, m) ← inputs adm proof run headerEnd
  let (res, log) := (runVerifiedLog (SpartanOuter.run adm i m) start).val
  let ((_, o), before) ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: Spartan outer stage rejects: {repr e}"
  let first := 1 + log.size
  let si : Slots.In adm.logT := ⟨o.values, o.outerPoint⟩
  let sm ← message proof run
  let (res, slog) := (runVerifiedLog (Slots.run adm si sm) before).val
  let (_, d') ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: the stage rejects: {repr e}"
  unless slog[0]?.any isChallenge do
    throw s!"log_T {logT}: the stage does not open with a lane draw"
  unless slog.size = 76 do throw s!"log_T {logT}: the stage has {slog.size} events, not 76"
  unless slog == events.extract first (first + slog.size) do
    throw s!"log_T {logT}: the stage's events differ from Rust's"
  unless endsSection proof events slog first (← sectionRange run "router.slots").2 isChallenge do
    throw s!"log_T {logT}: the stage does not end at the router.cycles draws"
  let mut d := d'
  for e in events.extract (first + slog.size) events.size do
    d ← e.replay d
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  let (bodyStart, bodyStop) ← sectionRange run "router.slots"
  -- A fold byte: the terminal equation fails, before the fold absorbs.
  let fold := proof.set! (bodyStop - 80) (proof[bodyStop - 80]! ^^^ 1)
  let (res, flog) := (runVerifiedLog (Slots.run adm si (← message fold run)) before).val
  unless res matches .error (.stage (.outputMismatch 3)) do
    throw s!"log_T {logT}: the tampered fold is not rejected by the terminal check"
  unless flog == slog.extract 0 (slog.size - 5) do
    throw s!"log_T {logT}: the tampered fold is rejected after other events than Rust's"
  -- A round byte: the proof of work of some round fails, round 0 or a later one by run.
  let round := proof.set! bodyStart (proof[bodyStart]! ^^^ 1)
  let (res, rlog) := (runVerifiedLog (Slots.run adm si (← message round run)) before).val
  unless res matches .error (.transcript .grindRejected) do
    throw s!"log_T {logT}: the tampered round is not rejected by a proof of work"
  unless rlog.extract 0 3 == slog.extract 0 3 ∧ rlog[3]? != slog[3]? ∧
      rlog.back? == some (.squeeze 8) do
    throw s!"log_T {logT}: the tampered round is rejected after other events than expected"

/-- Check the 16 runs with `Runs.checkStages`, which calls `checkRun` once per proof. -/
def check : Except String Unit :=
  checkStages "router/slots" (fun _ => checkRun)

/-- `Slots.decode` on hand-built bytes: 17 rounds, each 32 zero coefficient bytes and the
little-endian word of its nonce from `nonces`, then 80 zero fold bytes less `short`. Returns the
nonces and the end offset. One `Slots.decode` of at most 760 bytes. -/
def handBuilt (nonces : List UInt64) (short : Nat := 0) :
    Except Decode.DecodeError (List UInt64 × Nat) :=
  let rounds := nonces.flatMap fun n => List.replicate 32 0 ++ (le64 n).toList
  (Slots.decode ⟨(rounds ++ List.replicate (80 - short) 0).toArray⟩ 0).map
    fun (m, bodyEnd) => (m.nonces.nonces, bodyEnd)

/-- The nonces 128 and 255, then fifteen zeros; 255 is the largest nonce below the bound
$2^{1+7}$ of the rounds' difficulty 1 (`bitsFor 2`). -/
def wideNonces : List UInt64 := [128, 255] ++ List.replicate 15 0

-- keep: (d) interleaved round nonces decode to their values, with the end after 760 bytes;
-- 256, the bound, is rejected in the first and the last round
#guard (handBuilt wideNonces).toOption == some (wideNonces, 17 * 40 + 80) &&
  (handBuilt (256 :: wideNonces.drop 1) matches .error .proofShape) &&
  (handBuilt (wideNonces.take 16 ++ [256]) matches .error .proofShape)

-- keep: (e) a body one byte short of 760 bytes is rejected as truncated
#guard handBuilt wideNonces 1 matches .error .truncated

/-- The five routers in the order of the fixture's weights: a constant. -/
def routers : List Router := [.variant, .shift, .memory, .compare, .branch]

/-- `Weights.weight` at each record's point equals Rust's five route weights: per record, one
`Weights.tables` and five `Weights.weight`. -/
def weightsAgree : Except String Unit := do
  for rec in ← RouteWeights.records do
    let T := Weights.tables rec.x.toArray rec.rho1.toArray rec.laneA rec.laneB Slots.thetaPow
    for (r, k) in routers.zip (List.range 5) do
      unless Weights.weight T rec.x.toArray rec.widths rec.lowestAddress.toNat r ==
          rec.weights.toArray.getD k 0 do
        throw s!"{rec.name}: the route weight of router {k} differs from Rust's"

-- keep: (c) the route-weight evaluator equals Rust's route weights at 11 layouts
#eval fixtureCheck weightsAgree

-- keep: (d) the stage's transcript events are Rust's, and the two tampers fail where Rust's code
-- fails
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Stages.RouterSlots
