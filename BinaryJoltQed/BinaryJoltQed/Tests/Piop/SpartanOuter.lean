import BinaryJoltQed.Piop.SpartanOuter.Refinement
import BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter

/-!
# Spartan's outer Sum-check protocol against the executable verifier

On all 16 fixtures, compare the protocol's checks, ordered point and three factor values with
the executable stage. Replay must preserve the next challenge and advance the vector schedule.
Flipping a bit of the third factor value (`cz`) in the panicking counting loop must fail
only the final check.

The protocol reads prover messages from the transcript. An all-false witness table suffices
to check the verifier's behavior. This test does not establish the truth of the openings.

## Main definitions

* `checkRun` compares one fixture's executable replay with the interactive verifier.

## Main results

* The fixture check compares all 16 runs and checks that changing the third factor
  value in the panicking counting loop fails only the terminal equation.
-/

namespace BinaryJoltQed.Tests.Piop.SpartanOuter

open Lean BinaryJoltQed.Piop BinaryJoltQed.Piop.SpartanOuter BinaryJoltQed.Verifier
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)
open BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter (inputs)

/-- Check one fixture run. Run the stage in duplex mode to get its draws, evaluate the protocol on
the same message and draws, and compare the checks, the point and the three factor values with
the stage output. Replay on the same draws followed by a sentinel challenge, which must remain.
For `counting_loop_panics`, also flip the lowest bit of the first byte of `cz`: the replay must
reject at the final check, and the protocol must fail only its last check. -/
private def checkRun (name : String) (record run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (header, headerEnd) ← runHeader run proof
  let logT := header.logT.toNat
  let config ← admitted (← statement record) header
  let some commitment := (← readEvents run)[0]? | throw "no commitment event"
  let start ← commitment.replay (← preambleOf config)
  let (stageInput, message) ← inputs config proof run headerEnd
  let stage := Stages.SpartanOuter.run config stageInput message
  let ((draws, stageOutput), _, challenges) ←
    (stage.runDuplex start).mapError fun failure => s!"duplex: {repr failure}"
  let outerProtocol := spartanOuter config (initialStatement config)
  let bits : BitTable config := fun _ _ => false
  let (checks, (point, firstValue, secondValue, thirdValue), _) :=
    outerProtocol.eval bits (spartanOuterTranscript message draws)
  let rounds := List.replicate (6 + config.logT) true
  unless checks.map (·.holds) = rounds ++ [true] do
    throw s!"log_T {logT}: expected one passing check per round and one terminal check"
  unless point.val = stageOutput.outerPoint.toList ∧
      firstValue = stageOutput.values.az ∧ secondValue = stageOutput.values.bz ∧
      thirdValue = stageOutput.values.cz do
    throw s!"log_T {logT}: the protocol's point or factor values differ from the stage's"
  let replayChallenges := challenges.toList ++ [1]
  let ((_, replayed), rest) ←
    (stage.runReplay replayChallenges).mapError fun failure => s!"replay: {repr failure}"
  unless rest = [1] ∧ replayed.vectors = stageOutput.vectors ∧
      stageOutput.vectors = { stageInput.vectors with next := 1, nonces := [] } do
    throw s!"log_T {logT}: wrong challenge suffix or vector schedule after F2"
  if name == "counting_loop_panics" then
    let (_, stop) ← sectionRange run "spartan.outer"
    let offset := stop - 16
    let some originalByte := proof[offset]? | throw "missing cz"
    let (modifiedInput, modifiedMessage) ←
      inputs config (proof.set! offset (originalByte ^^^ 1)) run headerEnd
    let replay :=
      (Stages.SpartanOuter.run config modifiedInput modifiedMessage).runReplay replayChallenges
    unless replay matches .error (.stage (.outputMismatch 1)) do
      throw "replay did not reject the modified cz at the terminal equation"
    let (failed, _) := outerProtocol.eval bits (spartanOuterTranscript modifiedMessage draws)
    unless failed.map (·.holds) = rounds ++ [false] do
      throw "the modified cz must fail only the final protocol check"

-- keep: (e) the protocol agrees on ordered outputs and rejects the modified terminal value
#eval fixtureCheck (checkStages "Spartan outer protocol" checkRun)

end BinaryJoltQed.Tests.Piop.SpartanOuter
