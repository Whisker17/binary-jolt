import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# The duplex and the challenge draws

The module embeds `fixtures/duplex_scripts.json` and `fixtures/draws.json`. It checks `Duplex`
against Rust's `LaneKeccak` on the three scripts of `fixtures/duplex_scripts.json`: from the
recorded session, every absorb and squeeze reaches Rust's lanes and cursors, as
`LaneKeccak::inspect` projects the state
(`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::inspect`), and every squeeze returns Rust's
bytes (`LaneKeccak::squeeze`, `lane.rs::LaneKeccak::squeeze`). Then the draws of
`fixtures/draws.json` on the generator's fixed transcripts: `drawF` against
`FieldTranscript::challenge_vector`
(`crates/jolt-transcript/src/transcript.rs::ProverState::challenge_vector`), `challengePowers 0`
against `challenge_powers(0)`, which still draws one element
(`crates/jolt-transcript/src/transcript.rs::challenge_powers`), and the draw cap of $2^{24}$ bytes
(`MAX_CHALLENGE_BYTES` and `message_bytes`,
`crates/jolt-transcript/src/challenge.rs::MAX_CHALLENGE_BYTES`,
`crates/jolt-transcript/src/challenge.rs::message_bytes`, over `challenge_bytes`, the count times 16
bytes for `F128` rounded up to a word of `WORD_BYTES = 8`, `challenge.rs::binary_codec`,
`crates/jolt-transcript/src/codec.rs::WORD_BYTES` and
`crates/jolt-algebra/src/binary/f128.rs::NUM_BYTES`). Each check requires exactly the generator's
cases (`BinaryJoltQed/scripts/fixtures/generator/src/main.rs::duplex_scripts` and
`main.rs::draws`). The cap records on both sides of the cap are checked against `drawFits`, the
length check both interpreters run. The refused draw also runs under `runDuplex`, which rejects
it before the sponge and leaves Rust's state. The accepted draw of $2^{20}$ elements is not
replayed, since a squeeze of $2^{24}$ bytes takes over two minutes in the interpreter, and the
fixture records no state after it.
-/

namespace BinaryJoltQed.Tests.Verifier.Duplex

open Lean BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Tests.Verifier.Fixtures

/-- `fixtures/duplex_scripts.json`. -/
def duplexScripts : String := include_str "../../../fixtures/duplex_scripts.json"

/-- `fixtures/draws.json`. -/
def draws : String := include_str "../../../fixtures/draws.json"

/-- The lengths of the two alternating scripts, which cross the 128-byte rate (`LENGTHS` of
`duplex_scripts`). -/
def scriptLengths : List Nat := [0, 8, 120, 128, 136, 256, 384]

/-- Each script's name and its operations with their lengths, in the generator's order: absorb
then squeeze at each length, squeeze then absorb at each length, and two squeezes around empty
absorbs, which leave the squeeze cursor where it was
(`crates/binary-jolt-transcript/src/lane.rs::LaneKeccak::absorb`). -/
def scriptShapes : List (String × List (String × Nat)) :=
  [("absorb_first", scriptLengths.flatMap fun n => [("absorb", n), ("squeeze", n)]),
   ("squeeze_first", scriptLengths.flatMap fun n => [("squeeze", n), ("absorb", n)]),
   ("squeeze_resume",
     [("squeeze", 40), ("absorb", 0), ("squeeze", 40), ("absorb", 0), ("squeeze", 100)])]

/-- One step of a script on `d`: Rust's squeezed bytes, if any, and Rust's state after it.
Returns the new state, the operation and its length. Cost: one absorb or squeeze of the step's
n bytes, O(1 + n / 128) permutations, plus O(n) to decode and compare. -/
def checkStep (what : String) (d : Duplex) (step : Json) :
    Except String (Duplex × String × Nat) := do
  let op ← str step "op"
  match op with
  | "absorb" =>
    let bytes ← ofHex (← str step "bytes")
    let d := d.absorb bytes
    checkState what d (← get step "state")
    pure (d, op, bytes.size)
  | "squeeze" =>
    let n ← nat step "length"
    let (out, d) := d.squeeze n
    unless out.data == (← ofHex (← str step "output")).data do
      throw s!"{what}: the squeezed bytes differ"
    checkState what d (← get step "state")
    pure (d, op, n)
  | _ => throw s!"{what}: unknown operation {op}"

/-- Every script from `Duplex.init` of the recorded session; the scripts and their operations
must be exactly `scriptShapes`. Cost: one parse of the file, `checkStep` on each step, and
O(S) bookkeeping for S steps in all (`Array.push`). -/
def checkScripts : Except String Unit := do
  let b ← body duplexScripts
  let session ← ofHex (← str b "session")
  let mut shapes : Array (String × List (String × Nat)) := #[]
  for script in ← arr b "scripts" do
    let name ← str script "name"
    let mut d := Duplex.init session
    checkState s!"{name}: the initial state" d (← get script "initial")
    let mut ops : Array (String × Nat) := #[]
    for step in ← arr script "steps" do
      let (d', op, n) ← checkStep s!"{name}: step {ops.size}" d step
      d := d'
      ops := ops.push (op, n)
    shapes := shapes.push (name, ops.toList)
  unless shapes.toList = scriptShapes do
    throw s!"checked the scripts {shapes}, not {scriptShapes}"

/-- The fixed transcripts' seeds (`SEEDS`). -/
def seeds : List UInt64 := [0, 0x0123_4567_89ab_cdef]

/-- The cases of `draws`: each seed at lengths 0, 1, 2, 7 and 16. -/
def drawCases : List (UInt64 × Nat) := seeds.flatMap fun seed => [0, 1, 2, 7, 16].map (seed, ·)

/-- One record of `draws`: from Rust's state before, `drawF` returns Rust's elements, records
them as the run's draws, and reaches Rust's state after. Returns the seed and length. Cost: one
draw of n elements, O(1 + n / 8) permutations, plus O(n) to decode and compare. -/
def checkDraw (record : Json) : Except String (UInt64 × Nat) := do
  let seed ← word record "seed"
  let n ← nat record "length"
  let what := s!"a draw of {n} at seed {seed}"
  let d := fixedTranscript seed
  checkState s!"{what}, before" d (← get record "before")
  let values ← (← arr record "values").mapM fun v => do field (← v.getStr?)
  match (drawF (ε := Unit) n).runDuplex d with
  | .ok (v, d', cs) =>
    unless v.toArray == values && cs == values do throw s!"{what}: the elements differ"
    checkState s!"{what}, after" d' (← get record "after")
  | .error _ => throw s!"{what}: Lean rejects the draw"
  pure (seed, n)

/-- One record of `powers`: `challengePowers 0` returns nothing, draws one element and reaches
Rust's state after `challenge_powers(0)`. Returns the seed. Cost: one 16-byte squeeze. -/
def checkPowers (record : Json) : Except String UInt64 := do
  let seed ← word record "seed"
  let what := s!"challenge_powers(0) at seed {seed}"
  unless (← nat record "length") = 0 do throw s!"{what}: the length is not 0"
  let d := fixedTranscript seed
  checkState s!"{what}, before" d (← get record "before")
  match (challengePowers (ε := Unit) 0).runDuplex d with
  | .ok (ps, d', cs) =>
    unless ps.isEmpty && cs.size == 1 do throw s!"{what}: the powers or the draws differ"
    checkState s!"{what}, after" d' (← get record "after")
  | .error _ => throw s!"{what}: Lean rejects the draw"
  pure seed

/-- One record of `cap` at seed 0: `drawFits`, the length check of both interpreters, agrees
with Rust's verdict. A refused draw also fails under `runDuplex` with `challengeTooLong`, and
Rust's state after it equals its state before. The accepted draw is not replayed. Returns the
length and Rust's verdict. Cost: O(1) for the accepted record; the refused draw stops before the
sponge. -/
def checkCap (record : Json) : Except String (Nat × Bool) := do
  let n ← nat record "length"
  let accepted ← verdict record
  let what := s!"a draw of {n} at the cap"
  unless (← word record "seed") = 0 do throw s!"{what}: the seed is not 0"
  let d := fixedTranscript 0
  checkState s!"{what}, before" d (← get record "before")
  unless decide (drawFits n) == accepted do throw s!"{what}: drawFits disagrees with Rust"
  unless accepted do
    unless (drawF (ε := Unit) n).runDuplex d matches .error (.transcript .challengeTooLong) do
      throw s!"{what}: Lean does not reject the draw as too long"
    checkState s!"{what}, after" d (← get record "after")
  pure (n, accepted)

/-- Every record of `draws`, `powers` and `cap`, which must be exactly the generator's cases.
Cost: one parse of the file and the checks above. -/
def checkDraws : Except String Unit := do
  let b ← body draws
  let checked ← (← arr b "draws").toList.mapM checkDraw
  unless checked = drawCases do throw s!"checked the draws {checked}, not {drawCases}"
  let powers ← (← arr b "powers").toList.mapM checkPowers
  unless powers = seeds do throw s!"checked challenge_powers(0) at {powers}, not {seeds}"
  let cap ← (← arr b "cap").toList.mapM checkCap
  let capCases := [(2 ^ 20, true), (2 ^ 20 + 1, false)]
  unless cap = capCases do throw s!"checked the cap at {cap}, not {capCases}"

-- keep: (c) the duplex checked against Rust's `LaneKeccak` states and squeezed bytes
#eval fixtureCheck checkScripts

-- keep: (c) challenge draws, `challenge_powers(0)` and the draw cap checked against Rust
#eval fixtureCheck checkDraws

end BinaryJoltQed.Tests.Verifier.Duplex
