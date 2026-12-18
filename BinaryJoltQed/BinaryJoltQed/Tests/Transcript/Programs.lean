import BinaryJoltQed.Tests.Transcript.Bytes
import BinaryJoltQed.Verifier.Transcript.Program

/-!
# Transcript-program tests

`#guard` tests that rerun the scheduled rounds and the `device_pow` rows of
`Tests/Transcript/Vectors.lean` as `FS` programs under both interpreters, with their challenges
decoded as `F128` draws and their proof-of-work verdicts, and that check the rejections and draw
edge cases of `check_submitted_public_grind` and `FieldTranscript::challenge_vector`
(`crates/jolt-transcript/src/transcript.rs::check_submitted_public_grind`,
`upstream/crates/jolt-transcript/src/transcript.rs::FieldTranscript::challenge_vector`,
`crates/jolt-transcript/src/transcript.rs::draw`).
-/

namespace BinaryJoltQed.Tests.Transcript

open BinaryJoltQed.Verifier.Transcript

/-- The program of one scheduled round: absorb the round message, check the proof of work and
draw the round challenge. -/
def roundProgram (fields : Array F128) (bits : Nat) (nonce : Option UInt64) : FS Unit F128 := do
  absorbMsg (.fields fields)
  checkGrind bits nonce
  challenge

/-- The row's round program on the duplex from its `before` state reaches its `final` state,
draws exactly its challenge, and replays on that challenge with the same result. The fields and
the expected challenge come from `fieldOfHex`, not from the transcript's decoder. -/
def ScheduledRound.programMatches (r : ScheduledRound) : Bool :=
  let fields := (r.fields.map fieldOfHex).toArray
  let c := fieldOfHex r.challenge
  let p := roundProgram fields r.bits r.nonce
  match p.runDuplex r.start with
  | .ok (a, d, cs) =>
    a == c && cs == #[c] && r.final.matches d &&
      match p.runReplay [c] with
      | .ok (a', rest) => a' == c && rest.isEmpty
      | .error _ => false
  | .error _ => false

#guard scheduledRounds.all ScheduledRound.programMatches

/-- The program of a `device_pow` row: check the proof of work, then draw one element. -/
def DevicePow.program (r : DevicePow) : FS Unit (Vector F128 1) := do
  checkGrind r.bits (some r.nonce)
  drawF 1

/-- The proof of work of a `device_pow` row accepts at its difficulty, the following draw is its
`next` value (from `fieldOfHex`) and the state is its `final` state; replay on that value returns
the same vector and leaves nothing over. -/
def DevicePow.programMatches (r : DevicePow) : Bool :=
  let c := fieldOfHex r.next
  match r.program.runDuplex r.start with
  | .ok (v, d, cs) =>
    v[0] == c && cs == #[c] && r.final.matches d &&
      match r.program.runReplay [c] with
      | .ok (v', rest) => v' == v && rest.isEmpty
      | .error _ => false
  | .error _ => false

#guard devicePow.all DevicePow.programMatches

-- the check word must be exactly eight bytes (`crates/jolt-transcript/src/pow.rs::CHECK_BYTES`,
-- `crates/jolt-transcript/src/pow.rs::accepts`)
#guard powAccepts 1 (le64 0)
#guard !powAccepts 1 (le64 0 ++ ⟨#[0]⟩)
#guard !powAccepts 0 ⟨#[0, 0, 0, 0, 0, 0, 0]⟩

/-- The grind check fails on the duplex with the given transcript error. -/
def grindFails (bits : Nat) (nonce : Option UInt64) (d : Duplex) (e : TranscriptError) : Bool :=
  match grindDuplex bits nonce d with
  | .error e' => e' == e
  | .ok _ => false

/-- The row at difficulty 8 with nonce 256. The generator checks that every smaller nonce fails
(`device_vectors` in `generate_session_vectors.py`). -/
def bits8Row : DevicePow := (devicePow.find? (·.nonce == 256)).get!

#guard bits8Row.bits == 8
#guard (List.range 256).all fun n => grindFails 8 (some n.toUInt64) bits8Row.start .grindRejected

/-! ## Proof-of-work shapes -/

-- difficulty 0 takes no nonce and leaves the state unchanged
#guard match grindDuplex 0 none bits8Row.start with
  | .ok d => d == bits8Row.start
  | .error _ => false
#guard grindFails 0 (some 0) bits8Row.start .grindShape
-- a positive difficulty needs a nonce
#guard grindFails 8 none bits8Row.start .grindShape
-- difficulties above 57 are rejected
#guard grindFails 58 (some 0) bits8Row.start .grindShape
-- the nonce is at most 2^(bits+7) - 1
#guard grindFails 8 (some 32768) bits8Row.start .grindShape
#guard grindShape 8 (some 32767)
#guard grindShape 57 (some (0 - 1))
-- replay checks the same shape
#guard match (checkGrind (ε := Unit) 0 (some 0)).runReplay [] with
  | .error (.transcript .grindShape) => true
  | _ => false

/-! ## Draws -/

-- a zero-length draw squeezes nothing and records nothing
#guard match (drawF (ε := Unit) 0).runDuplex bits8Row.start with
  | .ok (_, d, cs) => d == bits8Row.start && cs.isEmpty
  | .error _ => false
-- `challenge_powers 0` still draws one element, the same as one 16-byte squeeze
#guard match (challengePowers (ε := Unit) 0).runDuplex bits8Row.start with
  | .ok (ps, d, cs) => ps.isEmpty && cs.size == 1 && d == (bits8Row.start.squeeze 16).2
  | .error _ => false
-- powers are 1, γ, γ²
#guard match (challengePowers (ε := Unit) 3).runDuplex bits8Row.start with
  | .ok (ps, _, cs) => ps == #[(1 : F128), cs[0]!, cs[0]! * cs[0]!]
  | .error _ => false
-- a draw above 2^24 bytes fails before squeezing
#guard match (drawF (ε := Unit) (2 ^ 20 + 1)).runDuplex bits8Row.start with
  | .error (.transcript .challengeTooLong) => true
  | _ => false
-- replay of a draw fails when the list runs out
#guard match (drawF (ε := Unit) 2).runReplay [1] with
  | .error (.transcript .replayExhausted) => true
  | _ => false

end BinaryJoltQed.Tests.Transcript
