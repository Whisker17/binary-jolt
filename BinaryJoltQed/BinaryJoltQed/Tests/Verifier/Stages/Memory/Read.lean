import BinaryJoltQed.Tests.Verifier.Stages.RouterCycles
import BinaryJoltQed.Verifier.Stages.Memory.Read

/-!
# The `memory/read` stage against Rust's transcript

The test runs the stage on messages from all 16 proofs of fixture family 4
(`fixtures/runs/<program>.json`), including
the panicking counting loop with three RAM chunks and one bytecode chunk.
The stage takes a typed message of the decoded proof. The readers of this file build that message
and the stage's input from the run's proof bytes; they stand in for the conversion from Rust's wire
to the decoded proof, which is outside the stages. `outputNonce` reads the `Output` nonce at
`bitsFor a`, which fills the `memory.read.phase` section after `router.cycles`, as Rust's nonce
plan places it (`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::native`). `message`
reads the stage with `readSection`, that is `readStage (a + t) 3 7` from the start of the
`memory.read` section: each round is its coefficients followed by its nonce at `roundPowBits 3`
(`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`), then come the values
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`). Every
nonce's bytes must be its canonical encoding (`crates/binary-jolt-keccak/src/nonce.rs::read`), and
the body must end where the section ends. `stageIn` takes the four read claims, $p$ and $r_3$ from
the `router/cycles` output, and the vector schedule of the Spartan outer output with the `Output`
nonce added.

For each run the test:

* runs Spartan outer, `router/slots` and `router/cycles` in sequence from the state after the
  commitment absorb, as `Tests/Verifier/Stages/RouterCycles.lean` does; the $23 + 4t$
  `router/cycles` events must be Rust's, and Rust's next event must absorb the `Output` nonce;
* runs `Memory.Read.run` on the duplex with `Events.runVerifiedLog`: the run must accept, its
  $17 + 4(a + t)$ events must be Rust's from the `Output` nonce absorb on, its last event must
  absorb the section's last 16 bytes, and Rust's next event must be a draw, the first of
  `memory.value`;
* replays the rest of Rust's events from the state after the stage, which must reach Rust's final
  state;
* checks that the vector schedule the stage hands on has moved past the `Output` site and that
  `VectorVerifier.finish` accepts it, since `RegisterRead` is the last native phase;
* checks that the stage's input part of `ValIo` (`Out.ramInitialInput`) is nonzero in every run, and
  that the output words evaluate to a nonzero value at $(a_{\rm ram}, p)$ exactly in the three
  `byte_copy` runs, the only program with public outputs. So the terminal checks exercise both parts
  of `ValIo`;
* flips the first byte of the first value, `rs1_ra`, 112 bytes before the end of the section. Rust
  absorbs the values only after the terminal check
  (`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` calls
  `check_outputs`, which runs
  `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`, and then
  `append_output_values`), so the rounds still
  accept and Rust fails the terminal equation with `TerminalMismatch { batch: "memory.read" }`
  (`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError::TerminalMismatch`). The
  Lean run must reject it with `outputMismatch 4` after Rust's
  events up to the seven value absorbs;
* flips the first byte of round 0. Rust's round reader
  (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`)
  absorbs each round's coefficients, then checks the nonce that follows them and rejects the
  proof at the first round whose check fails. The difficulty is two bits (`roundPowBits 3`), so a check accepts
  exactly when the low two bits of the squeezed word are zero
  (`crates/jolt-transcript/src/pow.rs::SpongePow::accepts`): deterministic for a given run. The
  Lean run must reject it with `grindRejected`: its 10 events before round 0 must be Rust's, the
  absorb of round 0 must differ, the last event must be the failing proof of work, and the failing
  round must match `failingRound`, which replays the tampered coefficient bytes and recorded round
  nonces from the state before round 0;
* replaces the `Output` nonce with the least larger nonce whose hash fails at that site. The site's proof of work (`protect` in Lean,
  `crates/binary-jolt-verifier/src/grinding/vector.rs::VectorVerifier::grind` in Rust) absorbs the
  nonce word and squeezes eight bytes
  (`crates/jolt-transcript/src/transcript.rs::check_submitted_public_grind`). The Lean run must
  reject it with `grindRejected` at once. Its log must be the new nonce word and the squeeze.

The fixture records only the `spartan.outer` tamper, so the test takes the failure points from
Rust's code; it does not compare them with a recorded Rust rejection.
-/
namespace BinaryJoltQed.Tests.Verifier.Stages.Memory.Read

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Grinding BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Stages.Router
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)
open BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter
  (canonical canonicalRounds endsSection isChallenge inputs)

/-- The `Output` nonce at difficulty `bitsFor a`, with the offsets before and after it. It must
fill the `memory.read.phase` section, which must follow `router.cycles`. Two section lookups and
one nonce read. -/
def outputNonce (adm : Admitted) (proof : ByteArray) (run : Json) :
    Except String (Nat × Nat × Nat) := do
  let (_, cyclesEnd) ← sectionRange run "router.cycles"
  let (off, stop) ← sectionRange run "memory.read.phase"
  unless off = cyclesEnd do throw "the Output nonce does not follow router.cycles"
  let some g := (bitsFor adm.logKRam).toOption.join | throw "Output has no nonce"
  let (n, nonceEnd) ← (Decode.readNonce proof g off).mapError fun e => s!"Output nonce: {repr e}"
  unless nonceEnd = stop ∧ canonical proof off nonceEnd g [n] do
    throw "the Output nonce is not the canonical bytes of its section"
  pure (n, off, nonceEnd)

/-- The index in `events` of the `Output` nonce absorb, ten events before the absorb of the first
`memory.read` round's coefficients: the nonce absorb and its squeeze, then eight draws. A round
nonce or a zero claim of an earlier stage can repeat the bytes of the nonce or of the last
`router.cycles` absorb, so the index is anchored on the round and not found by value. The event
before it must absorb the last 16 bytes of `router.cycles`. One `outputNonce` and one scan. -/
def outputIndex (adm : Admitted) (proof : ByteArray) (run : Json) (events : Array Event) :
    Except String Nat := do
  let (_, off, stop) ← outputNonce adm proof run
  let some round := events.findIdx? (· == .absorb (proof.extract stop (stop + 48)).toList)
    | throw "no absorb of the first memory.read round"
  let k := round - 10
  unless 10 < round ∧ events[k - 1]? == some (.absorb (proof.extract (off - 16) off).toList) ∧
      events[k]? == some (.absorb (proof.extract off stop).toList) do
    throw "Rust's event after router.cycles is not the Output nonce absorb"
  pure k

/-- The batch of section `name`, which must follow section `prev`: `count` rounds of `degree`
coefficients, each followed by its nonce, then `values` values (`readStage`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`). Each nonce must be its
canonical bytes (`canonicalRounds`) and the batch must fill the section. Two section lookups, one
`readStage` and one pass over the nonce slots. -/
def readSection (proof : ByteArray) (run : Json) (name prev : String) (count degree values : Nat) :
    Except String
      (Vector (CompressedRound degree) count × NonceSchedule count degree × Vector F128 values) := do
  let (_, prevEnd) ← sectionRange run prev
  let (start, stop) ← sectionRange run name
  unless start = prevEnd do throw s!"{name} does not follow {prev}"
  let (rounds, ns, vs, bodyEnd) ← (readStage count degree values proof start).mapError
    fun e => s!"{name}: {repr e}"
  if let some g := (roundPowBits degree).bind Decode.GrindBits.new? then
    unless canonicalRounds proof start degree g (ns.nonces.map (·.toNat)) do
      throw s!"the {name} round nonces are not their canonical bytes"
  unless bodyEnd = stop do throw s!"the body does not end the {name} section"
  pure (rounds, ns, vs)

/-- The stage's message, read from `proof` as the run's sections place it; a stand-in for the
conversion. One `readSection` of $a + t$ rounds and seven values. -/
def message (adm : Admitted) (proof : ByteArray) (run : Json) :
    Except String (Memory.Read.Msg adm.logKRam adm.logT) := do
  let (rounds, ns, values) ←
    readSection proof run "memory.read" "memory.read.phase" (adm.logKRam + adm.logT) 3 7
  pure ⟨rounds, ns, Memory.Read.Values.ofVector values⟩

/-- The stage's input: the four read claims among the `router/cycles` output values, $p$ the first
six coordinates of its point $x$, its point $r_3$, and the vector schedule after Spartan outer with
the `Output` nonce. One `outputNonce`. -/
def stageIn (adm : Admitted) (proof : ByteArray) (run : Json) (co : Cycles.Out adm.logT)
    (vectors : VectorVerifier) : Except String (Memory.Read.In adm.logT) := do
  let (n, _, _) ← outputNonce adm proof run
  pure ⟨co.values.rs1, co.values.rs2, co.values.rdPre, co.values.ramRead,
    Vector.ofFn fun j : Fin 6 => co.x[j.val], co.r₃,
    { vectors with nonces := vectors.nonces ++ [n.toUInt64] }⟩

/-- The first failing proof of work, if any. Replay only the round transcript, using the
coefficient bytes directly from the proof, where each round's nonce follows its coefficients. -/
def failingRound {n degree : Nat} (schedule : NonceSchedule n degree) (proof : ByteArray)
    (start : Nat) (before : Duplex) : Except String (Option Nat) := do
  let width := degree * 16
  let mut d := before
  for (nonce, i) in schedule.nonces.zipIdx do
    let off := start + i * (width + Decode.nonceBytes)
    let (ok, afterPow) := powCheck schedule.bits nonce (d.absorb (proof.extract off (off + width)))
    if !ok then return some i
    let (_, next) ← (drawDuplex 1 afterPow).mapError fun e => s!"round {i}: {repr e}"
    d := next
  return none

/-- The first larger nonce below the bound that fails the hash check at `d`, with its bytes. -/
def rejectingNonce (g : Decode.GrindBits) (honest : Nat) (d : Duplex) :
    Option (Nat × List UInt8) := Id.run do
  for nonce in [honest + 1:g.bound] do
    if let some bytes := Decode.writeNonce g nonce then
      if !(powCheck g.bits nonce.toUInt64 d).1 then return some (nonce, bytes)
  return none

/-- Check one run of program `record`: one hex decode of the proof and one parse of every recorded
event, each linear in its text; one header decode; one `statement`, which builds the program with
`TrustedProgram.ofRows`, linear in the record's rows and image entries; one `admitted`, whose
`admitChecks` is $O(1)$ steps; one `preambleOf` and the replay of the commitment event; the message
reads (`inputs`, `RouterSlots.message`, `RouterCycles.message`) and runs of Spartan outer,
`router/slots` and `router/cycles`, at the costs their modules state, and the `router/cycles` input,
with $t$ coordinates of the outer point; two `stageIn` calls, for the honest proof and the replaced
nonce; four `message` reads and four runs of the stage (honest and three tampers), each
$O(2^{\lceil a/2\rceil} + W + t)$ field operations and $O(a + t)$ permutations for $W$ public words
(`Memory.Read.run`); one `sectionRange` lookup, one `outputNonce` and three copies of the proof for
the tampers; comparisons of the `router/cycles` events and the stage's events with slices of the
recorded log, and of the three tampers' events with slices of the stage's events, followed by
`grindEvents` for the replacement nonce selected by `rejectingNonce`; one replay of the run's
remaining events and one comparison of the final state; one comparison of the vector schedule
handed on; and one `wordsEval` of the output
words outside the stage runs, $O(2^{\lceil a/2\rceil} + W)$. So it is linear in the program record,
the proof and the event log, plus the stages' work. -/
def checkRun (name : String) (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, headerEnd) ← runHeader run proof
  let logT := h.logT.toNat
  let adm ← admitted (← statement record) h
  let events ← readEvents run
  let some commitment := events[0]? | throw "no events"
  let start ← commitment.replay (← preambleOf adm)
  let (i, m) ← inputs adm proof run headerEnd
  let (res, log) := (runVerifiedLog (SpartanOuter.run adm i m) start).val
  let ((_, o), afterLane) ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: Spartan outer stage rejects: {repr e}"
  let (res, slog) := (runVerifiedLog (Slots.run adm ⟨o.values, o.outerPoint⟩
    (← RouterSlots.message proof run)) afterLane).val
  let ((_, so), afterSlots) ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: router/slots rejects: {repr e}"
  let cycles := 1 + log.size + slog.size
  let ci : Cycles.In adm.logT :=
    ⟨so.folds, so.x, Vector.ofFn fun j => o.outerPoint[6 + j.val]'(by omega)⟩
  let cm ← RouterCycles.message adm proof run
  let (res, clog) := (runVerifiedLog (Cycles.run adm ci cm) afterSlots).val
  let ((_, co), before) ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: router/cycles rejects: {repr e}"
  unless clog.size = 23 + 4 * adm.logT do
    throw s!"log_T {logT}: router/cycles has {clog.size} events, not {23 + 4 * adm.logT}"
  let first := cycles + clog.size
  unless clog == events.extract cycles first do
    throw s!"log_T {logT}: the router/cycles events differ from Rust's"
  let (phase, _) ← sectionRange run "memory.read.phase"
  unless events[first]? == some (.absorb (proof.extract phase (phase + 8)).toList) do
    throw s!"log_T {logT}: Rust's event after router/cycles is not the Output nonce absorb"
  let mi ← stageIn adm proof run co o.vectors
  let honestMsg ← message adm proof run
  let (res, mlog) := (runVerifiedLog (Memory.Read.run adm mi honestMsg) before).val
  let ((_, mo), d') ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: the stage rejects: {repr e}"
  let n := adm.logKRam + adm.logT
  unless mlog.size = 17 + 4 * n do
    throw s!"log_T {logT}: the stage has {mlog.size} events, not {17 + 4 * n}"
  unless mlog == events.extract first (first + mlog.size) do
    throw s!"log_T {logT}: the stage's events differ from Rust's"
  unless endsSection proof events mlog first (← sectionRange run "memory.read").2 isChallenge do
    throw s!"log_T {logT}: Rust's next event is not a draw"
  let mut d := d'
  for e in events.extract (first + mlog.size) events.size do
    d ← e.replay d
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  -- The schedule handed on is past Output and its RegisterRead tail.
  unless mo.vectors == { mi.vectors with next := mi.vectors.next + 2, nonces := [] } ∧
      mo.vectors.finish matches .ok () do
    throw s!"log_T {logT}: the stage hands on another vector schedule"
  -- Both parts of `ValIo`: the input part is nonzero, the output part exactly for `byte_copy`.
  unless mo.ramInitialInput != 0 do throw s!"log_T {logT}: the input part of ValIo is zero"
  unless (wordsEval adm.outputWords mo.aRam.toArray mo.p.toArray != 0) == (name == "byte_copy") do
    throw s!"log_T {logT}: the output part of ValIo is not as measured"
  let (bodyStart, bodyStop) ← sectionRange run "memory.read"
  -- A value byte: the terminal equation fails, before the value absorbs.
  let value := proof.set! (bodyStop - 112) (proof[bodyStop - 112]! ^^^ 1)
  let (res, vlog) := (runVerifiedLog (Memory.Read.run adm mi (← message adm value run)) before).val
  unless res matches .error (.stage (.outputMismatch 4)) do
    throw s!"log_T {logT}: the tampered value is not rejected by the terminal check"
  unless vlog == mlog.extract 0 (mlog.size - 7) do
    throw s!"log_T {logT}: the tampered value is rejected after other events than Rust's"
  -- A round byte: the proof of work fails at the round predicted by transcript replay.
  let round := proof.set! bodyStart (proof[bodyStart]! ^^^ 1)
  let mut beforeRounds := before
  for e in mlog.extract 0 10 do
    beforeRounds ← e.replay beforeRounds
  let some firstBadRound ← failingRound honestMsg.nonces round bodyStart beforeRounds
    | throw s!"log_T {logT}: the tampered coefficients pass every proof-of-work check"
  let (res, rlog) := (runVerifiedLog (Memory.Read.run adm mi (← message adm round run)) before).val
  unless res matches .error (.transcript .grindRejected) do
    throw s!"log_T {logT}: the tampered round is not rejected by a proof of work"
  unless rlog.extract 0 10 == mlog.extract 0 10 ∧ rlog[10]? != mlog[10]? ∧
      rlog.size = 13 + 4 * firstBadRound ∧ rlog.back? == some (.squeeze 8) do
    throw s!"log_T {logT}: the tampered round is rejected after other events than measured"
  let (nonce, off, stop) ← outputNonce adm proof run
  let some g := (bitsFor adm.logKRam).toOption.join | throw "Output has no nonce"
  let some (badNonce, bytes) := rejectingNonce g nonce before
    | throw s!"log_T {logT}: no larger rejecting Output nonce"
  let changed := proof.extract 0 off ++ ⟨bytes.toArray⟩ ++ proof.extract stop proof.size
  let bi ← stageIn adm changed run co o.vectors
  let (res, blog) := (runVerifiedLog (Memory.Read.run adm bi (← message adm changed run)) before).val
  unless res matches .error (.transcript .grindRejected) do
    throw s!"log_T {logT}: the replacement Output nonce is not rejected by its proof of work"
  unless blog == grindEvents (some badNonce.toUInt64) do
    throw s!"log_T {logT}: the replacement Output nonce is rejected after other events than expected"

/-- Check the 16 runs with `Runs.checkStages`, which calls `checkRun` once per proof. -/
def check : Except String Unit :=
  checkStages "memory/read" checkRun

-- keep: (d) the stage's transcript events are Rust's from the Output nonce to the memory.value draw,
-- both parts of ValIo are exercised, and the three tampers fail where Rust's code fails
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Stages.Memory.Read
