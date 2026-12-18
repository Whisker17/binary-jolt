import BinaryJoltQed.Tests.Verifier.Stages.RouterSlots
import BinaryJoltQed.Verifier.Stages.Router.Cycles

/-!
# The `router/cycles` stage against Rust's transcript

The test runs the stage on messages from all 16 proofs of fixture family 4
(`fixtures/runs/<program>.json`), including
the panicking counting loop with three RAM chunks and one bytecode chunk.
The stage takes a typed message of the decoded proof. The readers of this file build that message
from the run's proof bytes; they stand in for the conversion from Rust's wire to the decoded proof,
which is outside the stages. `message` reads the stage with `readStage logT 5 18` from the start
of the `router.cycles` section, which must follow `router.slots`: $t$ rounds, each its five
coefficients followed by its nonce, then the 18 values
(`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch`,
`crates/binary-jolt-verifier/src/proof/router_cycle/stream.rs::CycleInputs::read_native`).
The nonces have the grinding difficulty `bitsFor 5`
(`crates/binary-jolt-verifier/src/grinding.rs::PhaseTable::native`), three bits, which bounds each
one below $2^{3+7}$. Each nonce is one little-endian `u64`
(`crates/binary-jolt-keccak/src/nonce.rs::read`), and its bytes must be its canonical encoding.
The body must end where the section ends.

For each run the test:

* runs Spartan outer and `router/slots` as `Tests/Verifier/Stages/RouterSlots.lean` does, from
  the state after the commitment absorb, and keeps their outputs and the state after them;
* runs `Cycles.run` on the duplex with `Events.runVerifiedLog`, on the `router/slots` folds and point $x$
  and the cycle point $r_1$ of the Spartan outer output: the run must accept, its $23 + 4t$ events
  must be Rust's from the first $\beta$ draw on, its last event must absorb the section's last 16
  bytes, and Rust's next event must absorb the `Output` nonce of the `memory.read.phase` section;
* replays the rest of Rust's events from the state after the stage, which must reach Rust's final
  state;
* flips the first byte of the first value, `rs1_value`, 288 bytes before the end of the section.
  Rust absorbs the values only after the terminal check
  (`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` runs the rounds
  through `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream`, then
  `crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` and
  `crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`),
  so the rounds still accept and Rust fails the terminal equation with
  `TerminalMismatch { batch: "router.cycles" }`
  (`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError::TerminalMismatch`). The
  Lean run must reject it with `outputMismatch 3` after Rust's
  events up to the 18 value absorbs;
* flips the first byte of round 0. Rust's round reader
  (`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_window`)
  absorbs each round's coefficients, then checks the nonce that follows them and rejects the
  proof with
  `round k: proof of work rejected` at the first round $k$ whose check fails. The difficulty is
  three bits (`roundPowBits 5`), so a check accepts exactly when the low three bits of the squeezed
  word are zero (`crates/jolt-transcript/src/pow.rs::SpongePow::accepts`): deterministic for a given
  run. The Lean run must reject it with `grindRejected`: its events must be Rust's five draws, the
  absorb of round 0 must differ, and the last event must be the failing proof of work.
  The failing round depends on the run, and the test accepts a failure in any round. Every
  tampered run fails a proof-of-work check.

The fixture records only the `spartan.outer` tamper, so the test takes both failure points from
Rust's code; it does not compare them with a recorded Rust rejection.
-/

namespace BinaryJoltQed.Tests.Verifier.Stages.RouterCycles

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Grinding BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Sumcheck
open BinaryJoltQed.Verifier.Stages BinaryJoltQed.Verifier.Stages.Router
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)
open BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter (canonicalRounds endsSection inputs)

/-- The stage's message, read from `proof` as the run's sections place it; a stand-in for the
conversion. Two `sectionRange` lookups, one `readStage` of $t$ rounds and 18 values, and one pass
over the nonce slots for `canonicalRounds`. -/
def message (adm : Admitted) (proof : ByteArray) (run : Json) :
    Except String (Cycles.Msg adm.logT) := do
  let (_, slotsEnd) ← sectionRange run "router.slots"
  let (start, stop) ← sectionRange run "router.cycles"
  unless start = slotsEnd do throw "router.cycles does not follow router.slots"
  let some g := (bitsFor 5).toOption.join | throw "the rounds have no nonces"
  let (rounds, ns, values, bodyEnd) ← (readStage adm.logT 5 18 proof start).mapError
    fun e => s!"body: {repr e}"
  unless canonicalRounds proof start 5 g (ns.nonces.map (·.toNat)) do
    throw "the round nonces are not their canonical bytes"
  unless bodyEnd = stop do throw "the body does not end the router.cycles section"
  pure ⟨rounds, ns, Cycles.Values.ofVector values⟩

/-- Check one run of program `record`: one hex decode of the proof and one parse of every
recorded event, each linear in its text; one header decode; one `statement` built from `record`
and one admission, whose cost depends only on the program record, which is fixed for each fixture
file; one `preambleOf` and the replay of the commitment event; the Spartan outer input and
message read (`inputs`) and run; the `router/slots` message read and run; the stage input, with
$t$ coordinates of the outer point; three `message` reads and three runs of the stage (honest and
two tampers); comparisons of the stage's events with slices of the recorded log; one replay of
the run's remaining events and one comparison of the final state; one `sectionRange` lookup and
two copies of the proof for the tampers. So, for a fixed program record, it is linear in the proof
and the event log, plus the stages' work. -/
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
  let ((_, o), afterLane) ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: Spartan outer stage rejects: {repr e}"
  let (res, slog) := (runVerifiedLog (Slots.run adm ⟨o.values, o.outerPoint⟩
    (← RouterSlots.message proof run)) afterLane).val
  let ((_, so), before) ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: router/slots rejects: {repr e}"
  let first := 1 + log.size + slog.size
  let ci : Cycles.In adm.logT :=
    ⟨so.folds, so.x, Vector.ofFn fun j => o.outerPoint[6 + j.val]'(by omega)⟩
  let cm ← message adm proof run
  let (res, clog) := (runVerifiedLog (Cycles.run adm ci cm) before).val
  let (_, d') ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: the stage rejects: {repr e}"
  unless clog.size = 23 + 4 * adm.logT do
    throw s!"log_T {logT}: the stage has {clog.size} events, not {23 + 4 * adm.logT}"
  unless clog == events.extract first (first + clog.size) do
    throw s!"log_T {logT}: the stage's events differ from Rust's"
  let (phase, _) ← sectionRange run "memory.read.phase"
  unless endsSection proof events clog first (← sectionRange run "router.cycles").2
      (· == .absorb (proof.extract phase (phase + 8)).toList) do
    throw s!"log_T {logT}: Rust's next event is not the Output nonce absorb"
  let mut d := d'
  for e in events.extract (first + clog.size) events.size do
    d ← e.replay d
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  let (bodyStart, bodyStop) ← sectionRange run "router.cycles"
  -- A value byte: the terminal equation fails, before the value absorbs.
  let value := proof.set! (bodyStop - 288) (proof[bodyStop - 288]! ^^^ 1)
  let (res, vlog) := (runVerifiedLog (Cycles.run adm ci (← message adm value run)) before).val
  unless res matches .error (.stage (.outputMismatch 3)) do
    throw s!"log_T {logT}: the tampered value is not rejected by the terminal check"
  unless vlog == clog.extract 0 (clog.size - 18) do
    throw s!"log_T {logT}: the tampered value is rejected after other events than Rust's"
  -- A round byte: the proof of work of some round fails.
  let round := proof.set! bodyStart (proof[bodyStart]! ^^^ 1)
  let (res, rlog) := (runVerifiedLog (Cycles.run adm ci (← message adm round run)) before).val
  unless res matches .error (.transcript .grindRejected) do
    throw s!"log_T {logT}: the tampered round is not rejected by a proof of work"
  unless rlog.extract 0 5 == clog.extract 0 5 ∧ rlog[5]? != clog[5]? ∧
      rlog.back? == some (.squeeze 8) do
    throw s!"log_T {logT}: the tampered round is rejected after other events than expected"

/-- Check the 16 runs with `Runs.checkStages`, which calls `checkRun` once per proof. -/
def check : Except String Unit :=
  checkStages "router/cycles" (fun _ => checkRun)

-- keep: (d) the stage's transcript events are Rust's up to the Output nonce, and the two tampers
-- fail where Rust's code fails
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Stages.RouterCycles
