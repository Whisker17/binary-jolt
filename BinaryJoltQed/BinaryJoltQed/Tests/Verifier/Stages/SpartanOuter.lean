import BinaryJoltQed.Tests.Verifier.Events
import BinaryJoltQed.Tests.Verifier.Runs
import BinaryJoltQed.Verifier.Stages.SpartanOuter

/-!
# The Spartan outer stage against Rust's transcript

The test runs the stage on messages from all 16 proofs of fixture family 4
(`fixtures/runs/<program>.json`), including
the panicking counting loop with three RAM chunks and one bytecode chunk. The generator records
the events from Rust's prover transcript
(`crates/binary-jolt-prover/src/prover.rs::prove_with_transcript`). For each run the test:

* admits the statement against the decoded header, starts from the preamble state and replays the
  first recorded event, the absorb of the commitment;
* reads the `F2` tau nonce, which fills the nonce segment (`front_end_nonces`) after the header
  (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::nonce`),
  and decodes the stage with `SpartanOuter.decode` from the start of the `spartan.outer` section,
  which must follow that nonce. Each round is its coefficients followed by its nonce
  (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`). The body must end where the
  section ends, and the bytes at each nonce slot must be the canonical encoding of the nonce read
  (`canonicalRounds`);
* runs `SpartanOuter.run` on the duplex with `Events.runVerifiedLog`: the run must accept, its event
  log must be Rust's events from the `F2` nonce absorb on, it must end with the absorb of the
  section's last 16 bytes, and the next recorded event must be a challenge draw, the first lane
  draw of `router.slots`. The vector schedule must have passed its first site;
* replays the rest of Rust's events from the state after the stage, which must reach Rust's final
  state;
* runs the stage on the same tampered proof Rust checked. For the 15 standard runs the tamper
  flips the first byte of `spartan.outer`, and Lean must reject with `grindRejected` in Rust's reported
  round $k$ after $k + 2$ proofs of work, including the `F2` check. For the panicking fixture the
  tamper flips the first byte of `cz`. Rust absorbs `cz` after checking the terminal equation
  (`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream`).
  Lean must match Rust's `TerminalMismatch { batch: "spartan.outer" }` and reproduce the honest
  transcript through all round challenges, up to the three output absorbs.

Every recorded nonce is small, so `handBuilt` decodes hand-built round nonces up to the bound and
checks the end offset.
-/

namespace BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Grinding
open BinaryJoltQed.Verifier.Stages
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events
open BinaryJoltQed.Tests.Verifier.Runs (checkStages sectionRange)

/-- The bytes of `proof` from `off` to `stop` are exactly the canonical encodings of `nonces` at
difficulty `g`, one after another, each a little-endian `u64`: Rust's `nonce::write`
(`crates/binary-jolt-keccak/src/nonce.rs::write`)
as `Decode.writeNonce` models it and
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round` reads it. So a reader that returned the wrong end offset fails, since the byte
count is fixed by the number of nonces. `stop` must lie within `proof`, since `ByteArray.extract` clamps
an end past it.
-/
def canonical (proof : ByteArray) (off stop : Nat) (g : Decode.GrindBits) (nonces : List Nat) :
    Bool :=
  match nonces.mapM (Decode.writeNonce g) with
  | some ws => off ≤ stop && stop ≤ proof.size && (proof.extract off stop).toList == ws.flatten
  | none => false

/-- The nonce slots of a batch from `start` whose rounds have `d` coefficients hold the canonical
encodings of `nonces`, one per round: round `r` puts its nonce after its coefficients, at
`start + (16 d + 8) r + 16 d` (`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::round`). -/
def canonicalRounds (proof : ByteArray) (start d : Nat) (g : Decode.GrindBits) (nonces : List Nat) :
    Bool :=
  nonces.zipIdx.all fun (n, r) =>
    let at_ := start + (16 * d + Decode.nonceBytes) * r + 16 * d
    canonical proof at_ (at_ + Decode.nonceBytes) g [n]

/-- A stage log placed at `first` in Rust's events ends with the absorb of the 16 bytes before
`stop`, the end of its section, and Rust's next event satisfies `next`. -/
def endsSection (proof : ByteArray) (events log : Array Event) (first stop : Nat)
    (next : Event → Bool) : Bool :=
  log.back? == some (.absorb (proof.extract (stop - 16) stop).toList) &&
    (events[first + log.size]?.any next)

/-- The event is a challenge draw. -/
def isChallenge : Event → Bool
  | .challenge _ => true
  | _ => false

/-- The stage's input and message, read from `proof` as the run's sections place them. The F2
nonce must fill the nonce segment, and each round nonce must be its canonical bytes
(`canonicalRounds`). -/
def inputs (adm : Admitted) (proof : ByteArray) (run : Json) (headerEnd : Nat) :
    Except String (SpartanOuter.In × SpartanOuter.Msg adm.logT) := do
  let (segment, segmentEnd) ← sectionRange run "front_end_nonces"
  unless segment = headerEnd do throw "the nonce segment does not follow the header"
  let some g := (bitsFor (6 + adm.logT)).toOption.join | throw "F2 has no nonce"
  let (f2, off) ← (Decode.readNonce proof g segment).mapError fun e => s!"F2 nonce: {repr e}"
  unless off = segmentEnd ∧ canonical proof segment off g [f2] do
    throw "the F2 nonce is not the canonical bytes of the nonce segment"
  let (start, stop) ← sectionRange run "spartan.outer"
  unless start = off do throw "spartan.outer does not follow the F2 nonce"
  let (m, bodyEnd) ← (SpartanOuter.decode adm.logT proof start).mapError
    fun e => s!"decode: {repr e}"
  let some g3 := (bitsFor 3).toOption.join | throw "the rounds have no nonces"
  unless m.nonces.nonces.length = 6 + adm.logT ∧
      canonicalRounds proof start 3 g3 (m.nonces.nonces.map (·.toNat)) do
    throw "the round nonces are not their canonical bytes"
  unless bodyEnd = stop do throw "the body does not end the spartan.outer section"
  pure (⟨{ nonces := [f2.toUInt64], plan := Grinding.nativePlan adm.logT adm.logKRam }⟩, m)

/-- Rust's round index in a rejection `round k: proof of work rejected`. -/
def rejectedRound (rust : String) : Except String Nat := do
  let [_, tail] := rust.splitOn "round " | throw s!"unexpected rejection {rust}"
  let some k := ((tail.splitOn ":").headD "").toNat? | throw s!"unexpected rejection {rust}"
  unless (tail.splitOn ": ").getD 1 "" |>.startsWith "proof of work rejected" do
    throw s!"unexpected rejection {rust}"
  pure k

/-- Check one run, with one header decode and admission, two stage runs, one copy of the proof,
and one replay of the events after the stage. The terminal-tamper check compares a prefix of at
most the whole stage log. The cost is linear in the proof and event log plus the admission and
stage costs. -/
def checkRun (name : String) (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, headerEnd) ← runHeader run proof
  let logT := h.logT.toNat
  let adm ← admitted (← statement record) h
  let panics := name == "counting_loop_panics"
  unless adm.statement.panic == panics do throw "the statement's panic bit differs from the case"
  let events ← readEvents run
  let some commitment := events[0]? | throw "no events"
  let start ← commitment.replay (← preambleOf adm)
  let (i, m) ← inputs adm proof run headerEnd
  let (res, log) := (runVerifiedLog (SpartanOuter.run adm i m) start).val
  let ((_, o), d') ← match res with
    | .ok x => pure x
    | .error e => throw s!"log_T {logT}: the stage rejects: {repr e}"
  let (segment, _) ← sectionRange run "front_end_nonces"
  unless log[0]? == some (.absorb (proof.extract segment (segment + 8)).toList) do
    throw s!"log_T {logT}: the stage does not open with the F2 nonce absorb"
  unless log == events.extract 1 (1 + log.size) do
    throw s!"log_T {logT}: the stage's events differ from Rust's"
  unless endsSection proof events log 1 (← sectionRange run "spartan.outer").2 isChallenge do
    throw s!"log_T {logT}: the stage does not end at the router.slots draws"
  unless o.vectors.next = 1 do throw s!"log_T {logT}: the F2 site was not passed"
  let mut d := d'
  for e in events.extract (1 + log.size) events.size do
    d ← e.replay d
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  -- The tampered proof.
  let tampered ← get run "tampered"
  let (bodyStart, bodyEnd) ← sectionRange run "spartan.outer"
  let expectedOffset := if panics then bodyEnd - 16 else bodyStart
  let offset ← nat tampered "offset"
  let mask ← byte tampered "xor"
  unless (← str tampered "section") = "spartan.outer" ∧ offset = expectedOffset ∧
      offset < proof.size ∧ mask = 1 do
    throw s!"log_T {logT}: the Spartan tamper has the wrong section, offset or mask"
  let flipped := proof.set! offset (proof[offset]! ^^^ mask)
  let rust ← str tampered "rust"
  let (i', m') ← inputs adm flipped run headerEnd
  let (res', log') := (runVerifiedLog (SpartanOuter.run adm i' m') start).val
  if panics then
    let expected := "verify: Batch { batch: \"spartan.outer\", source: \
      TerminalMismatch { batch: \"spartan.outer\" } }"
    unless rust = expected ∧ (res' matches .error (.stage (.outputMismatch 1))) do
      throw s!"log_T {logT}: Lean and Rust must both reject the terminal equation"
    unless log' == log.extract 0 (log.size - 3) do
      throw s!"log_T {logT}: the terminal tamper changes events before the output absorbs"
  else
    let k ← rejectedRound rust
    unless res' matches .error (.transcript .grindRejected) do
      throw s!"log_T {logT}: the tampered proof is not rejected by a proof of work"
    unless log'.count (.squeeze 8) = k + 2 do
      throw s!"log_T {logT}: the tampered proof is rejected in another round than Rust's {k}"

/-- Check the 16 runs with `Runs.checkStages`, which calls `checkRun` once per proof. -/
def check : Except String Unit :=
  checkStages "Spartan outer stage" checkRun

/-- `SpartanOuter.decode` at $t = 0$ on hand-built bytes: six rounds, each 48 zero coefficient
bytes and the little-endian word of its nonce from `nonces`, then 48 zero value bytes and the
bytes `tail`. Returns the nonces and the end offset. -/
def handBuilt (nonces : List UInt64) (tail : List UInt8 := []) :
    Except Decode.DecodeError (List UInt64 × Nat) :=
  let rounds := nonces.flatMap fun n => List.replicate 48 0 ++ (le64 n).toList
  (SpartanOuter.decode 0 ⟨(rounds ++ List.replicate 48 0 ++ tail).toArray⟩ 0).map
    fun (m, bodyEnd) => (m.nonces.nonces, bodyEnd)

/-- The nonces 256, 511, 128, 0, 1 and 127; 511 is the largest nonce below the bound $2^{2+7}$
of the rounds' difficulty 2 (`bitsFor 3`). -/
def wideNonces : List UInt64 := [256, 511, 128, 0, 1, 127]

-- keep: (d) interleaved round nonces decode to their values, with the end after the 384 bytes
-- and the tail left unread; 512, the bound, is rejected, and a missing value byte is truncation
#guard (handBuilt wideNonces [9]).toOption == some ([256, 511, 128, 0, 1, 127], 6 * 56 + 48) &&
  (handBuilt (512 :: wideNonces.drop 1) matches .error .proofShape) &&
  (handBuilt (wideNonces.take 5 ++ [2 ^ 63]) matches .error .proofShape) &&
  (SpartanOuter.decode 0 ⟨Array.replicate (6 * 56 + 47) 0⟩ 0 matches .error .truncated)

-- keep: (e) `canonical` rejects an end offset past the proof, which `ByteArray.extract` clamps
#guard match (bitsFor 3).toOption.join with
  | some g => canonical ⟨Array.replicate 8 0⟩ 0 8 g [0] && !canonical ⟨Array.replicate 8 0⟩ 0 9 g [0]
  | none => false

-- keep: (d) the stage matches Rust's transcript and rejects each tamper at Rust's check
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Stages.SpartanOuter
