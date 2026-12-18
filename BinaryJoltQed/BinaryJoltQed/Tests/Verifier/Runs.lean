import VCVio.Algorithms.Keccak
import BinaryJoltQed.Tests.Verifier.Events

/-!
# Whole runs and trace digests

Fixture families 4 and 5 (`fixtures/runs/<program>.json`): the five small test programs
`PROGRAMS` of `crates/binary-jolt-prover/src/test_programs.rs::PROGRAMS`, proved as public programs
under `TransparentBits` at trace exponents 6, 8 and 10, with Rust's transcript recorded by
`RecordedTranscript` (`crates/binary-jolt-verifier/src/transcript/session.rs::RecordedTranscript`).
Rust's verifier accepts each proof before the generator writes it. For each of the 15 standard runs the
test decodes the header with `Decode.fixtureHeader`, admits the statement against the decoded header,
replays every transcript event on the Lean duplex through `Event.parse` and `Event.replay`
(`Tests/Verifier/Events.lean`) with each challenge and the final state checked, and checks the
SHA3-256 trace table digest against the header's commitment. Of the tampered proof it checks
only the header. The fixtures hold epoch-1 proofs, and `Decode.fixtureHeader` reads their
epoch-1 header.
In detail, for each run the test:

* decodes the proof header with `Decode.fixtureHeader` and checks that the commitment ends where the
  `bits_commitment` section ends;
* admits the program's statement (`fixtures/initialized.json`) against the decoded header and
  starts from the preamble state;
* replays every transcript event on the Lean duplex with `Event.parse` and `Event.replay`
  (`Tests/Verifier/Events.lean`): an absorb with `Duplex.absorb`, a raw squeeze with
  `Duplex.squeeze`, and a challenge draw with `drawDuplex`, whose elements must equal Rust's; the
  state after the last event must equal Rust's;
* family 5: checks that SHA3-256 of `le64 log_T` and the trace table, which is the tail of the
  opening section, is the header's commitment (`TransparentBits::digest`,
  `crates/binary-jolt-prover/src/commitment/transparent.rs::digest`), and that the commitment is
  the first absorbed message.

Each of the 15 standard runs records a tamper that flips the first byte of `spartan.outer`, with Rust's
rejection. This test decodes no part of the body, so it checks only that the flipped byte starts
its body section past the header and that the header still decodes to the same value.
`Tests/Verifier/Stages/SpartanOuter.lean` decodes `spartan.outer` and checks the rejection.

The seven stage tests also use `checkStages` to run the panicking counting loop at trace exponent
6. That fixture stores its own program record alongside the proof and Rust's terminal-equation
rejection.
-/

namespace BinaryJoltQed.Tests.Verifier.Runs

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Tests.Verifier.Fixtures BinaryJoltQed.Tests.Verifier.Events

/-- `fixtures/initialized.json`. -/
def initialized : String := include_str "../../../fixtures/initialized.json"

/-- The standard run files, one per program of `crates/binary-jolt-prover/src/test_programs.rs::PROGRAMS`. -/
def files : List String := [
  include_str "../../../fixtures/runs/counting_loop.json",
  include_str "../../../fixtures/runs/byte_copy.json",
  include_str "../../../fixtures/runs/calls_returns.json",
  include_str "../../../fixtures/runs/shift_xor.json",
  include_str "../../../fixtures/runs/branch_ladder.json"]

/-- The range of the proof section `name`. -/
def sectionRange (run : Json) (name : String) : Except String (Nat × Nat) := do
  for s in ← arr run "sections" do
    let s ← s.getArr?
    if h : s.size = 3 then
      if (← s[0].getStr?) = name then return (← s[1].getNat?, ← s[2].getNat?)
  throw s!"no section {name}"

/-- Check one run in time linear in its proof bytes, encoded events and squeezed bytes,
plus the decimal conversions in `Event.parse` and the cost of building and admitting the
statement. -/
def checkRun (record : Json) (run : Json) : Except String Unit := do
  let proof ← ofHex (← str run "proof")
  let (h, headerEnd) ← runHeader run proof
  let logT := h.logT.toNat
  unless (← sectionRange run "bits_commitment").2 = headerEnd do
    throw s!"log_T {logT}: the commitment does not end the bits_commitment section"
  let recorded ← header record run
  unless h.logT = recorded.logT ∧ h.logKRam = recorded.logKRam ∧ h.finalPc = recorded.finalPc do
    throw s!"log_T {logT}: the header differs from the program record"
  let mut d ← preambleOf (← admitted (← statement record) h)
  let events ← readEvents run
  for (event, i) in events.zipIdx do
    d ← (event.replay d).mapError (s!"log_T {logT}, event {i}: " ++ ·)
  checkState s!"log_T {logT}: the final state" d (← get run "final_state")
  -- Family 5: the trace table digest.
  let table ← get run "trace_table"
  let start ← nat table "start"
  let stop ← nat table "end"
  unless stop = (← sectionRange run "opening").2 ∧ stop - start = 32 * 2 ^ logT do
    throw s!"log_T {logT}: the trace table is not the opening's tail of 2^log_T rows"
  let digest :=
    VCVio.Algorithms.Keccak.sha3Digest256 (le64 logT.toUInt64 ++ proof.extract start stop)
  unless digest = (← ofHex (← str table "digest")) ∧ digest = h.commitment do
    throw s!"log_T {logT}: the trace table digest differs from the commitment"
  unless events[0]? == some (.absorb digest.toList) do
    throw s!"log_T {logT}: the commitment is not the first absorb"
  -- The tampered proof.
  let tampered ← get run "tampered"
  let offset ← nat tampered "offset"
  unless offset = (← sectionRange run (← str tampered "section")).1 ∧ headerEnd ≤ offset ∧
      offset < proof.size do
    throw s!"log_T {logT}: the tampered byte is not the start of its body section"
  let flipped := proof.set! offset (proof[offset]! ^^^ (← byte tampered "xor"))
  let (h', end') ← runHeader run flipped
  unless h'.logT = h.logT ∧ h'.logKRam = h.logKRam ∧ h'.finalPc = h.finalPc ∧ h'.commitment = h.commitment ∧
      end' = headerEnd ∧ (← str tampered "rust") ≠ "" do
    throw s!"log_T {logT}: the tampered header differs"

/-- Parse one run file, look up its program record, and check every run. The parser is linear in
the file's text. The loop calls `checkRun` once and appends one case to an array per run. -/
private def checkFileWith (recordOf : Json → String → Except String Json)
    (checkRun : String → Json → Json → Except String Unit) (text : String) :
    Except String (List (String × Nat)) := do
  let runs ← body text
  let name ← str runs "program"
  let record ← recordOf runs name
  let mut checked := #[]
  for run in ← arr runs "runs" do
    (checkRun name record run).mapError (s!"{name} " ++ ·)
    checked := checked.push (name, ← nat run "log_T")
  pure checked.toList

/-- Check every run of one file. One `checkFileWith` and one `programNamed` lookup, which scans
the program records. -/
def checkFile (programs : Json) (text : String) : Except String (List (String × Nat)) :=
  checkFileWith (fun _ => programNamed programs) (fun _ => checkRun) text

/-- The 16 runs of the stage tests. Parse the initialized programs once, run `checkFileWith`
for each of the five original files and the panicking fixture, and compare the cases in order. -/
def checkStages (what : String) (checkRun : String → Json → Json → Except String Unit) :
    Except String Unit := do
  let programs ← body initialized
  let mut checked := []
  for text in files do
    checked := checked ++ (← checkFileWith (fun _ => programNamed programs) checkRun text)
  let panicCases ← checkFileWith (fun file _ => get file "record") checkRun
    (include_str "../../../fixtures/runs/counting_loop_panics.json")
  let expected := cases ++ [("counting_loop_panics", 6)]
  unless checked ++ panicCases = expected do
    throw s!"checked the {what} {checked ++ panicCases}, expected {expected}"

/-- Every program at every exponent: the 15 standard runs of `cases`. -/
def check : Except String Unit := do
  let programs ← body initialized
  let mut checked := []
  for text in files do
    checked := checked ++ (← checkFile programs text)
  checkCases "runs" checked

-- keep: (d) the transcript of Rust's proofs replayed byte for byte, with the trace digests
#eval fixtureCheck check

end BinaryJoltQed.Tests.Verifier.Runs
