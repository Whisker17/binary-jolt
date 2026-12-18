import BinaryJoltQed.Tests.Verifier.Stages.Memory.Read
import BinaryJoltQed.Verifier.Stages.Memory.Value
import BinaryJoltQed.Tests.Exec.Fetched
import BinaryJoltQed.Exec.Defs.States

/-!
# The `memory/value` stage against Rust's transcript

The test runs the stage on messages from all 16 proofs of fixture family 4
(`fixtures/runs/<program>.json`), including
the panicking counting loop with three RAM chunks and one bytecode chunk.
The test starts from Rust's recorded state before the stage, and readers of this file stand in for
the conversion from wire bytes and for `memory/read`'s output. It does not yet run `router/cycles`
and `memory/read` in Lean before the stage, although both have Lean programs
(`Tests/Verifier/Stages/Memory/Read.lean` runs them). For each run the test:

* reads the stage's input with `input`: $p$ is the first six round challenges of `router.slots`,
  $a_{\rm ram}$ and $r_4$ the first $a$ and last $t$ round challenges of `memory.read`, each read
  from the draw that follows its round's absorb in Rust's log; `registers_val`, `ram_val` and
  `ram_final` are the values at positions 3, 5 and 6 of the last 112 bytes of the `memory.read`
  section (`ReadCheckingValues`,
  `crates/binary-jolt-verifier/src/proof/values.rs::ReadCheckingValues`, in the order
  `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream` reads them),
  which must be Rust's next seven absorbs; the input evaluation is `wordsEval adm.inputWords` at
  $(a_{\rm ram}, p)$, the value `memory/read` hands on; the protection weight is $\gamma$, the
  fifth challenge draw after Rust's absorb of the `Output` nonce and the event at offset six from
  that absorb (the grinding squeeze follows the absorb, then `memory/read` draws $\tau$, three
  register-read challenges and $\gamma$), times `Exec.protectionMask` of the admitted protected
  words at $a_{\rm ram}$, as `memory/read` computes it;
* checks Rust's `ram_val` claim against the executable opening: `Exec.openRamVal` at
  $(a_{\rm ram}, p, r_4)$, on the run's trace table (`Tests/Exec/Fetched.lean`) with the admitted
  $M_0$, the admitted protected words and that $\gamma$, must
  be `ram_val`, the RAM history plus $\gamma\,C\,\mathrm{Store}\cdot\mathrm{Inc}$
  (`crates/binary-jolt-kernels/src/ram/protection.rs::Protection::new`). With $\gamma = 0$ the
  opening must differ from `ram_val` exactly in the three `byte_copy` runs. The other thirteen
  runs execute no stores and their protection terms are zero;
* reads the message with `message`: `Read.readSection` reads $t$ rounds, each its coefficients
  followed by its canonical nonce at `roundPowBits 4`, and four values, which must fill the
  `memory.value` section after `memory.read`;
* replays Rust's events up to the stage from the preamble, runs `Value.run` with
  `Events.runVerifiedLog`, and requires the run to accept with Rust's $4t + 8$ events, the last of
  them the absorb of the section's last 16 bytes; then replays the rest of Rust's events, which
  must reach Rust's final state. The stage absorbs no input claim. The input and image
  evaluations enter $\mathrm{in}_M$ only through their sum $\iota$, so the accepting run checks
  that combined contribution through the rounds and the terminal equation, not each evaluation
  alone;
* XORs 1 into the first byte of `rd_wa`, the first value, 64 bytes before the section's end. Rust
  absorbs the values only after the terminal check
  (`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_stream` runs the rounds
  through `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce_stream`, then `check_outputs`
  runs `check_terminal` before `append_output_values` absorbs the values), and
  `rd_wa` is a factor of both registers terms, so Rust fails the terminal equation with
  `TerminalMismatch { batch: "memory.value" }`
  (`crates/binary-jolt-verifier/src/error.rs::BinaryJoltVerifierError::TerminalMismatch`). The
  Lean run must reject it with `outputMismatch 5`, with Rust's events up to the four value absorbs;
* XORs 1 into the first byte of round 0. The run must reject it with `grindRejected`, with Rust's
  four draws before round 0, a different round-0 absorb, and the failing proof of work last. The
  failing round depends on the run, and the test accepts a failure in any round.

The fixture records only the `spartan.outer` tamper, so the test takes both failure points from
Rust's code; it does not compare them with a recorded Rust rejection.
-/

namespace BinaryJoltQed.Tests.Verifier.Stages.Memory.Value

open Lean BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Verifier.Stages.Memory
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)
open BinaryJoltQed.Tests.Verifier.Stages.Memory.Read (readSection)
open BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter (endsSection isChallenge)
open BinaryJoltQed.Exec (Inputs openRamVal)
open BinaryJoltQed.Tests.Exec.Fetched (loadRun noPoints)

/-- A vector of length `n` from a list of that length: one list-to-array conversion, $O(n)$. -/
def vec (n : Nat) (l : List F128) : Except String (Vector F128 n) :=
  if h : l.toArray.size = n then pure ⟨l.toArray, h⟩
  else throw s!"expected {n} values, got {l.length}"

/-- The `F128` of a recorded draw value: one 128-bit conversion, constant cost. -/
def field (v : Nat) : F128 := BF128Ghash.ofBitVec (BitVec.ofNat 128 v)

/-- The round challenges of `count` rounds whose `width`-byte coefficients start at `start` in
`proof`, each round followed by its 8-byte nonce: for each round, the first one-value draw after
the absorb of its coefficients, searching
`events` forward from `from_`. Returns the challenges and the index after the last draw. Each
round extracts its `width` bytes, builds two index ranges over the events after the current
position, $O(E)$ each for $E$ events, and compares each candidate event with the `width` bytes,
$O(\mathit{width})$ each, so $O(\mathit{count} \cdot (E + 1) \cdot (\mathit{width} + 1))$ in all,
which also covers a zero width and an empty event array. The test calls it only with the fixed
widths 32 and 48, where this is $O(\mathit{count} \cdot (E + 1))$. -/
def roundChallenges (events : Array Event) (proof : ByteArray) (start width count from_ : Nat) :
    Except String (List F128 × Nat) := do
  let mut at_ := from_
  let mut xs := #[]
  for k in List.range count do
    let at_k := start + (width + Decode.nonceBytes) * k
    let bytes := (proof.extract at_k (at_k + width)).toList
    let some i := (List.range (events.size - at_)).find?
        (fun j => events[at_ + j]? == some (Event.absorb bytes))
      | throw s!"round {k}: no absorb of its bytes"
    let draw j := match events[at_ + i + j]? with
      | some (Event.challenge [v]) => some v
      | _ => none
    let some j := (List.range (events.size - (at_ + i))).find? (fun j => (draw j).isSome)
      | throw s!"round {k}: no draw"
    let some v := draw j | throw s!"round {k}: no draw"
    xs := xs.push (field v)
    at_ := at_ + i + j + 1
  pure (xs.toList, at_)

/-- The stage's input and the index of its first event in `events`: two `roundChallenges` walks,
seven absorb comparisons, one `Memory.Read.outputIndex`, three vector
conversions of $O(a + t)$ entries, one `wordsEval` of the input words and one `protectionMask`. -/
def input (adm : Admitted) (proof : ByteArray) (run : Json) (events : Array Event) :
    Except String (Value.In adm.logKRam adm.logT × F128 × Nat) := do
  let (slots, _) ← sectionRange run "router.slots"
  let (xs, after) ← roundChallenges events proof slots 32 6 0
  let (read, readEnd) ← sectionRange run "memory.read"
  let a := adm.logKRam
  let (rs, after) ← roundChallenges events proof read 48 (a + adm.logT) after
  let values := readEnd - 112
  for k in List.range 7 do
    unless events[after + k]? == some (.absorb (proof.extract (values + 16 * k)
        (values + 16 * (k + 1))).toList) do
      throw s!"memory.read value {k} is not Rust's next absorb"
  let aRam ← vec a (rs.take a)
  let p ← vec 6 xs
  let r₄ ← vec adm.logT (rs.drop a)
  let ramInitialInput := wordsEval adm.inputWords aRam.toArray p.toArray
  let k ← Memory.Read.outputIndex adm proof run events
  let some (Event.challenge [γp]) := events[k + 6]? | throw "no γ draw after the Output nonce"
  let pw := field γp * Exec.protectionMask aRam.toArray adm.protectedWords
  pure (⟨ofLE128 proof (values + 48), ofLE128 proof (values + 80), ofLE128 proof (values + 96),
    ramInitialInput, pw, aRam, p, r₄⟩, field γp, after + 7)

/-- The stage's message from `proof`: one `readSection` of $t$ rounds and four values and one
`Values.ofVector`. -/
def message (adm : Admitted) (proof : ByteArray) (run : Json) :
    Except String (Value.Msg adm.logT) := do
  let (rounds, ns, values) ← readSection proof run "memory.value" "memory.read" adm.logT 4 4
  pure ⟨rounds, ns, Value.Values.ofVector values⟩

/-- Check one run of program `record`. The initial proof decode and `loadRun` each decode the
hex proof and header and build and check the statement. `loadRun` also extracts the $32T$ trace
bytes and reads the packed rows. One `readEvents` (including decimal conversion of squeeze
counts), one `input`, one preamble, one copy and replay of each transcript prefix and suffix
(including absorbed and squeezed bytes), and one final state comparison. Building the dense
initial RAM costs $O(2^a(1+I))$ steps for $I$ sparse image entries because each word lookup can
scan the image. Each `openRamVal` costs $O(2^a+T+(1+U)S_R+P(a+1))$ field operations plus row
fetching and chunk placement, where $U$ counts store cycles, $S_R$ sums $2^k$ over RAM chunks of
width $k$, and $P$ counts protected-word intervals. Three `message` reads, one section lookup,
two copies of the proof for
tampers, and three stage runs and comparisons against at most $4t + 8$ events each. -/
def checkRun (name : String) (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, _) ← runHeader run proof
  let logT := h.logT.toNat
  let adm ← admitted (← statement record) h
  let events ← readEvents run
  let (i, γp, first) ← input adm proof run events
  -- `ram_val` is the RAM history plus the protection term at $(a_{\rm ram}, p, r_4)$.
  let r ← loadRun "" record run
  let inp : Inputs F128 := { r.inp with
    pub := { r.inp.pub with
      initialRam := Array.ofFn fun k : Fin (2 ^ adm.logKRam) => UInt64.ofBitVec (adm.initialRam k) }
    protectedWords := adm.protectedWords, points := { noPoints with γProtect := γp } }
  let u := i.aRam.toArray ++ i.p.toArray ++ i.r₄.toArray
  unless openRamVal inp u == some i.ramVal do
    throw s!"log_T {logT}: the ramVal opening is not Rust's ram_val claim"
  unless (openRamVal { inp with points := noPoints } u != some i.ramVal) == (name == "byte_copy") do
    throw s!"log_T {logT}: the protection term of the ramVal opening is not as measured"
  let mut before ← preambleOf adm
  for e in events.extract 0 first do
    before ← e.replay before
  let m ← message adm proof run
  let (res, log) := (runVerifiedLog (Value.run adm i m) before).val
  let (_, d') ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: the stage rejects: {repr e}"
  unless log.size = 4 * logT + 8 do
    throw s!"log_T {logT}: the stage has {log.size} events, not {4 * logT + 8}"
  unless log == events.extract first (first + log.size) do
    throw s!"log_T {logT}: the stage's events differ from Rust's"
  unless endsSection proof events log first (← sectionRange run "memory.value").2 isChallenge do
    throw s!"log_T {logT}: the stage does not end before the memory.bytecode draws"
  let mut d := d'
  for e in events.extract (first + log.size) events.size do
    d ← e.replay d
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  let (bodyStart, bodyStop) ← sectionRange run "memory.value"
  -- `rd_wa`: the terminal equation fails, before the value absorbs.
  let value := proof.set! (bodyStop - 64) (proof[bodyStop - 64]! ^^^ 1)
  let (res, vlog) := (runVerifiedLog (Value.run adm i (← message adm value run)) before).val
  unless res matches .error (.stage (.outputMismatch 5)) do
    throw s!"log_T {logT}: the tampered rd_wa is not rejected by the terminal check"
  unless vlog == log.extract 0 (log.size - 4) do
    throw s!"log_T {logT}: the tampered rd_wa is rejected after other events than Rust's"
  -- Round 0: a proof of work fails.
  let round := proof.set! bodyStart (proof[bodyStart]! ^^^ 1)
  let (res, rlog) := (runVerifiedLog (Value.run adm i (← message adm round run)) before).val
  unless res matches .error (.transcript .grindRejected) do
    throw s!"log_T {logT}: the tampered round is not rejected by a proof of work"
  unless rlog.extract 0 4 == log.extract 0 4 ∧ rlog[4]? != log[4]? ∧
      rlog.back? == some (.squeeze 8) do
    throw s!"log_T {logT}: the tampered round is rejected after other events than expected"

/-- Check the 16 runs with `Runs.checkStages`, which calls `checkRun` once per proof. -/
def check : Except String Unit :=
  checkStages "memory/value" checkRun

-- keep: (d) the stage's transcript events are Rust's, the ramVal opening is Rust's claim with its
-- protection term, and the two tampers fail where Rust's code fails
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Stages.Memory.Value
