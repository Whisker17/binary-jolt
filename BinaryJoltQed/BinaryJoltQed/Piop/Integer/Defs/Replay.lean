import BinaryJoltQed.Verifier.Decode
import BinaryJoltQed.Piop.Integer.Defs.Protocol

/-!
# Byte replay of the modular prefix of the integer argument

The executable verifier of `Verifier/Transcript/Program.lean` (`FS`, `FS.runReplay`) draws only
elements of $\mathbb{F}_{2^{128}}$. The modular prefix of the integer argument squeezes bytes instead:
16 bytes for each raw draw of the prime sampler and 40 bytes for each wide draw modulo $q$, both
read as little-endian integers. This file defines the replay of that prefix on a stream of squeezed
bytes, in the order Rust squeezes them, together with the transcript of the `protocol` script that
the replay's messages and draws determine. The statements relating the two are in
`Piop/Integer/Statements.lean`. The exponent replay continues in `Defs/StageReplay.lean`.

The stream holds only the challenge squeezes. Absorbed bytes and the projection grind's check do
not enter it, as `FS.runReplay` ignores absorbs and checks grinding only for shape.

## Main definitions

* `littleEndian`, `encodeLittleEndian`: bytes as a little-endian integer, and back.
* `ReplayFailure`, `Replay`: the replay monad, a state of unread bytes that may fail.
* `squeezeRawDraw`, `squeezeWideDraw`, `squeezeWideVector`: the three kinds of squeeze.
* `FrontMessages`, `FrontDraws`: the prover's words and the verifier's wide draws.
* `replayPrime`, `replayModularFront`, `replayBitzFront`: the replay.
* `encodeRawDraws`, `encodeWideDraws`: the bytes of a list of draws.
* `jointTranscript`, `repeatTranscript`, `modularFrontTranscript`, `primeTranscript`,
  `bitzFrontTranscript`: the transcript of the `protocol` script from messages and draws.

## Main statements

This file states no theorems.

-/

namespace BinaryJoltQed.Piop.Integer

open scoped BigOperators
open Interactive Interaction PFunctor

variable (system : IntegerSystem)

/-- The little-endian integer of a list of bytes. -/
def littleEndian (bytes : List (Fin 256)) : ℕ :=
  bytes.foldr (fun byte value => byte.val + 256 * value) 0

/-- The `width` little-endian bytes of `value` modulo $256^{\mathit{width}}$. -/
def encodeLittleEndian (width value : ℕ) : List (Fin 256) :=
  List.ofFn fun index : Fin width => Fin.ofNat 256 (value / 256 ^ index.val)

/-- Replay distinguishes an exhausted challenge stream, a sampler abort, a wire failure
and an algebraic failure.
`crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce`,
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
inductive ReplayFailure
  | wire (cause : Verifier.Decode.DecodeError)
  | exhausted
  | sampler (abort : SamplerAbort)
  | check (name : String)

/-- **The replay monad**: the unread squeezed bytes as state, with failure. -/
abbrev Replay := StateT (List (Fin 256)) (Except ReplayFailure)

/-- Squeeze `count` bytes, failing when fewer remain. -/
def squeezeBytes (count : ℕ) : Replay (List (Fin 256)) := do
  let stream ← get
  if count ≤ stream.length then
    set (stream.drop count)
    pure (stream.take count)
  else
    throw .exhausted

/-- Squeeze one raw draw of the prime sampler: 16 bytes, little-endian.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::Draws` (`squeeze`) -/
def squeezeRawDraw : Replay (Fin (2 ^ 128)) := do
  let bytes ← squeezeBytes 16
  pure (Fin.ofNat (2 ^ 128) (littleEndian bytes))

/-- Squeeze one wide draw modulo $q$: 40 bytes, little-endian.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` (`challenge_vector`) -/
def squeezeWideDraw : Replay WideDraw := do
  let bytes ← squeezeBytes 40
  pure (Fin.ofNat (2 ^ 320) (littleEndian bytes))

/-- Squeeze `count` wide draws in order. A vector of no draws squeezes nothing. -/
def squeezeWideVector : (count : ℕ) → Replay (Fin count → WideDraw)
  | 0 => pure Fin.elim0
  | count + 1 => do
    let first ← squeezeWideDraw
    let rest ← squeezeWideVector count
    pure (Fin.cons first rest)

/-- Reject malformed wire data separately from failed equations.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
def checkReplay (name : ReplayFailure) (condition : Prop) [Decidable condition] : Replay Unit :=
  if condition then pure () else throw name

/-- **The prover's words of the front modulo $q$**: the two words of each record round, the
$3E$ claim words, the two words of each bit round and the value word.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
structure FrontMessages where
  /-- The words $q_1$, $q_2$ of each record round. -/
  recordRounds : Fin system.logRecords → Word × Word
  /-- The claim words. -/
  claims : Fin system.equationCount → FormSide → Word
  /-- The words $c_0$, $c_2$ of each bit round. -/
  bitRounds : Fin system.logBits → Word × Word
  /-- The value word. -/
  value : Word

/-- **The verifier's wide draws of the front modulo $q$**, in squeeze order: the joint draw, the
record round challenges, the claim weights and the bit round challenges. -/
structure FrontDraws where
  /-- The joint draw. -/
  joint : Fin system.jointDrawCount → WideDraw
  /-- The record round challenges. -/
  recordRounds : Fin system.logRecords → WideDraw
  /-- The claim weights. -/
  weights : Fin (3 * system.equationCount) → WideDraw
  /-- The bit round challenges. -/
  bitRounds : Fin system.logBits → WideDraw

/-- The wide draws in squeeze order. -/
def FrontDraws.toList {system : IntegerSystem} (draws : FrontDraws system) : List WideDraw :=
  List.ofFn draws.joint ++ List.ofFn draws.recordRounds ++ List.ofFn draws.weights ++
    List.ofFn draws.bitRounds

/-- The bytes of raw draws, 16 little-endian bytes each. -/
def encodeRawDraws (draws : List (Fin (2 ^ 128))) : List (Fin 256) :=
  draws.flatMap fun draw => encodeLittleEndian 16 draw.val

/-- The bytes of wide draws, 40 little-endian bytes each. -/
def encodeWideDraws (draws : List WideDraw) : List (Fin 256) :=
  draws.flatMap fun draw => encodeLittleEndian 40 draw.val

/-- A candidate tape for counting the requested 16-byte draws. Its values beyond the stream are
irrelevant because replay checks the entire requested prefix before using either result. -/
def rawDrawsOfStream (stream : List (Fin 256)) : RawDraws :=
  fun index => Fin.ofNat (2 ^ 128) (littleEndian ((stream.drop (16 * index.val)).take 16))

/-- **The replay of the prime choice**: a fixed prime squeezes nothing. A sampled prime runs the
sampler on the raw draws of the stream, then squeezes exactly the draws it read, failing when the
stream has fewer. It returns the prime and the raw draws it squeezed.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned` -/
def replayPrime : PrimeSource → Replay (ℕ × List (Fin (2 ^ 128)))
  | .fixed prime .. => pure (prime, [])
  | .sampled interval work => do
    let stream ← get
    let (result, state) := runSampler interval work (rawDrawsOfStream stream)
    let consumed ← (List.range state.drawsUsed).mapM fun _ => squeezeRawDraw
    match result with
    | .error abort => throw (.sampler abort)
    | .ok prime => pure (prime, consumed)

/-- The claim after the record rounds: from zero, round $j$ maps $c$ to
$c - \tau_j (q_1 + q_2) + q_1 r_j + q_2 r_j^2$.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def outerClaimReplay {prime : ℕ} (recordPoint : Fin system.logRecords → ZMod prime)
    (linear quadratic challenge : Fin system.logRecords → ZMod prime) : ZMod prime :=
  (List.finRange system.logRecords).foldl (fun claim round =>
    claim - recordPoint round * (linear round + quadratic round) + linear round * challenge round +
      quadratic round * challenge round ^ 2) 0

/-- The claim after the bit rounds: from `start`, round $j$ maps $c$ to
$c_0 + (c - 2 c_0 - c_2) r_j + c_2 r_j^2$.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def innerClaimReplay {prime : ℕ} (start : ZMod prime)
    (constant quadratic challenge : Fin system.logBits → ZMod prime) : ZMod prime :=
  (List.finRange system.logBits).foldl (fun claim round =>
    constant round + (claim - 2 * constant round - quadratic round) * challenge round +
      quadratic round * challenge round ^ 2) start

/-- A round reads its two residues and checks its nonce before the next squeeze.
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::residue_round`,
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def replayRoundDraws (prime : ℕ) (name : ReplayFailure) :
    (count : ℕ) → (Fin count → Word × Word) → (Fin count → Bool) → Replay (Fin count → WideDraw)
  | 0, _, _ => pure Fin.elim0
  | count + 1, words, valid => do
    checkReplay name ((decodeWord prime (words 0).1).isSome ∧
      (decodeWord prime (words 0).2).isSome ∧ valid 0 = true)
    let first ← squeezeWideDraw
    let rest ← replayRoundDraws prime name count (fun i => words i.succ) (fun i => valid i.succ)
    pure (Fin.cons first rest)

/-- The verifier draws the joint vector and checks the record rounds and terminal.
After the residual check it draws the claim weights, checks the bit rounds and
verifies the value at the bit point.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
def replayModularWith (prime : ℕ) (messages : FrontMessages system)
    (initial : Replay (Fin system.jointDrawCount → WideDraw))
    (records : Replay (Fin system.logRecords → WideDraw))
    (batch : Replay (Fin (3 * system.equationCount) → WideDraw))
    (bits : Replay (Fin system.logBits → WideDraw)) :
    Replay (FrontDraws system × BitQuery system) := do
  let joint ← initial
  let recordDraws ← records
  checkReplay (.wire .proofShape) (∀ equation side,
    (decodeWord prime (messages.claims equation side)).isSome)
  let start := initialRecordState system prime joint
  let recordPoint := fun round => decodeWide prime (recordDraws round)
  let claimValue := fun equation side => decodeWordOrZero prime (messages.claims equation side)
  checkReplay (.check "outer check")
    (outerClaimReplay system start.recordPoint
        (fun round => decodeWordOrZero prime (messages.recordRounds round).1)
        (fun round => decodeWordOrZero prime (messages.recordRounds round).2) recordPoint =
      ∑ equation, start.equationWeight equation *
        (claimValue equation .left * claimValue equation .right - claimValue equation .output))
  let weights ← batch
  let bitDraws ← bits
  checkReplay (.wire .proofShape) ((decodeWord prime messages.value).isSome)
  let claimWeight := fun claim => decodeWide prime (weights claim)
  let bitPoint := fun round => decodeWide prime (bitDraws round)
  let value := decodeWordOrZero prime messages.value
  checkReplay (.check "inner check")
    (innerClaimReplay system (batchedQueryClaim system recordPoint claimWeight claimValue)
        (fun round => decodeWordOrZero prime (messages.bitRounds round).1)
        (fun round => decodeWordOrZero prime (messages.bitRounds round).2) bitPoint =
      multilinearAt bitPoint (system.queryWeight prime recordPoint claimWeight) * value)
  pure (⟨joint, recordDraws, weights, bitDraws⟩, ⟨prime, bitPoint, value⟩)

/-- The interactive projection keeps the wire and residual checks. The executable
interpreter also checks each nonce at its draw.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
def replayModularFront (prime : ℕ) (messages : FrontMessages system) :
    Replay (FrontDraws system × BitQuery system) :=
  replayModularWith system prime messages (squeezeWideVector system.jointDrawCount)
    (replayRoundDraws prime (.wire .proofShape) system.logRecords messages.recordRounds (fun _ => true))
    (squeezeWideVector (3 * system.equationCount))
    (replayRoundDraws prime (.wire .proofShape) system.logBits messages.bitRounds (fun _ => true))

/-- What a replay of the modular prefix returns: the raw draws of the prime, the wide draws and the
bit query. -/
structure FrontReplay where
  /-- The raw draws squeezed for the prime, none for a fixed prime. -/
  primeDraws : List (Fin (2 ^ 128))
  /-- The wide draws of the front modulo $q$. -/
  draws : FrontDraws system
  /-- The bit query. -/
  output : BitQuery system

/-- **The replay of the modular prefix**: `replayPrime`, then `replayModularFront` modulo the prime.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def replayBitzFront (source : PrimeSource) (messages : FrontMessages system) :
    Replay (FrontReplay system) := do
  let (prime, primeDraws) ← replayPrime source
  let (draws, output) ← replayModularFront system prime messages
  pure ⟨primeDraws, draws, output⟩

/-! ### Transcripts of the `protocol` scripts -/

/-- The transcript of a joint draw: empty when it has no coordinates. -/
def jointTranscript : (count : ℕ) → (Fin count → WideDraw) →
    OracleTranscript (jointDrawProtocolSpecOf count)
  | 0, _ => ⟨⟩
  | _ + 1, joint => ⟨joint, ⟨⟩⟩

/-- The transcript of $n$ rounds followed by a tail, from the round transcripts and the tail's. -/
def repeatTranscript (rounds : ℕ → OracleProtocolSpec) : (count : ℕ) →
    {tail : OracleProtocolSpec} → ((round : Fin count) → OracleTranscript (rounds round)) →
    OracleTranscript tail → OracleTranscript (Choreo.repeatProtocolSpec rounds count tail)
  | 0, _, _, tailTranscript => tailTranscript
  | count + 1, tail, roundTranscripts, tailTranscript =>
    repeatTranscript rounds count (fun round => roundTranscripts round.castSucc)
      (Generic.Transcript.append (rounds count) (fun _ => tail) (roundTranscripts (Fin.last count))
        tailTranscript)

/-- **The transcript of `modularFront` from the messages and the draws.** -/
def modularFrontTranscript (messages : FrontMessages system) (draws : FrontDraws system) :
    OracleTranscript (modularFrontProtocolSpec system) :=
  Generic.Transcript.append (jointDrawProtocolSpec system)
    (fun _ => Choreo.repeatProtocolSpec (fun _ => outerRoundProtocolSpec) system.logRecords
      (queryProtocolSpec system))
    (jointTranscript system.jointDrawCount draws.joint) <|
  repeatTranscript (fun _ => outerRoundProtocolSpec) system.logRecords
    (fun round => ⟨(messages.recordRounds round).1, (messages.recordRounds round).2,
      draws.recordRounds round, ⟨⟩⟩) <|
  Generic.Transcript.append (claimValuesProtocolSpec system)
    (fun _ => FreeM.append (claimWeightsProtocolSpec system) fun _ =>
      Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) system.logBits
        bitValueProtocolSpec)
    ⟨messages.claims, ⟨⟩⟩ <|
  Generic.Transcript.append (claimWeightsProtocolSpec system)
    (fun _ => Choreo.repeatProtocolSpec (fun _ => innerRoundProtocolSpec) system.logBits
      bitValueProtocolSpec)
    ⟨draws.weights, ⟨⟩⟩ <|
  repeatTranscript (fun _ => innerRoundProtocolSpec) system.logBits
    (fun round => ⟨(messages.bitRounds round).1, (messages.bitRounds round).2,
      draws.bitRounds round, ⟨⟩⟩)
    ⟨messages.value, ⟨⟩⟩

/-- The transcript of the prime choice: empty for a fixed prime, and the raw draws for a sampled
one. -/
def primeTranscript : (source : PrimeSource) → RawDraws →
    OracleTranscript (primeProtocolSpec source)
  | .fixed .., _ => ⟨⟩
  | .sampled .., raw => ⟨raw, ⟨⟩⟩

/-- **The transcript of `bitzFront`** from the raw draws, the messages and the wide draws. -/
def bitzFrontTranscript (source : PrimeSource) (raw : RawDraws) (messages : FrontMessages system)
    (draws : FrontDraws system) : OracleTranscript (bitzFrontProtocolSpec source system) :=
  Generic.Transcript.append (primeProtocolSpec source) (fun _ => modularFrontProtocolSpec system)
    (primeTranscript source raw) (modularFrontTranscript system messages draws)

end BinaryJoltQed.Piop.Integer
