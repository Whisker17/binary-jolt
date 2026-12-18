import BinaryJoltQed.Piop.Integer.Defs.HostedReplay
import BinaryJoltQed.Piop.Integer.Defs.Routing
import BinaryJoltQed.Piop.Integer.Defs.Single
import BinaryJoltQed.Spec.Defs.Admission

/-!
# Replay at the executable integer stages

The decoder recovers the arithmetic messages and hosted batches from one
execution stream. The admitted M capacities determine which stages run.
The transcript must support the 16-byte sampler draws and 40-byte residue draws
before continuing with ordinary `FS` instructions. A byte squeeze cannot be
rounded to a whole number of field elements.

## Main definitions

* `IntegerProof` fixes the public record and the extra input to the decoder.
* `IntegerAction` records the ordered byte and field transcript.
* `IntegerStage.byteActions` stops at the modular terminal.
* `runAuxiliary` draws the out-of-domain points before the exponent argument.
* `Implements` compares an executable stage with its interpretation one move at a time.
* `FrontExecution` specifies the external byte and message interfaces.

## Main results

The refinement statements are in `Piop/Integer/ExecutionStatements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Records Verifier Verifier.Transcript Verifier.Stages.Arithmetic

/-- The admitted record entries determine the layout and its live population.
The verifier reads the M front whenever a class reserves space.
`crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::CheckedInputs::of_record_header`,
`crates/binary-jolt-verifier/src/bitz/front.rs::plan` -/
structure IntegerProof (stage : IntegerStage) where
  /-- The registered program and configuration.
  `crates/binary-jolt-verifier/src/statement/registration.rs::check_header_records` -/
  registration : Spec.Registration
  /-- The admission checks bind the record entries to the execution.
  `crates/binary-jolt-verifier/src/proof/execution_header/stream.rs::CheckedInputs::of_record_header` -/
  admitted : Spec.Admitted registration stage.plan.logT
  /-- The stage uses the registered configuration.
  `crates/binary-jolt-verifier/src/statement/registration.rs::check_header_records` -/
  configuration : registration.configuration = stage.plan.configuration
  /-- The header supplies the live counts of the configured stage.
  `crates/binary-jolt-arith/src/family/capacity/maps.rs::Reserved::bind` -/
  header : HEq admitted.classCounts stage.plan.header
  /-- The same entries supply the reserved capacities.
  `crates/binary-jolt-verifier/src/bitz/front.rs::plan` -/
  capacities : ∀ op : MOpcode, admitted.header.integerCapacity op.index =
    stage.plan.layout.capacities op
  /-- The presence of the arithmetic segment follows from the reservation.
  `crates/binary-jolt-verifier/src/bitz/front.rs::verify_prepared_stream` -/
  front : ReservedFront (MOpcode.all.map stage.plan.layout.capacities).sum
  /-- All stage decoders read the same execution bytes.
  `crates/binary-jolt-verifier/src/proof/stream.rs::Stream` -/
  encoding : ByteArray

/-- The verifier squeezes bytes, absorbs transmitted residues or commitment messages,
checks grinding nonces and draws fields.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
inductive IntegerAction
  | integers (values : List ℕ)
  | grind (bits : ℕ) (nonce : Option UInt64)
  | bytes (values : List (Fin 256))
  | absorb (message : Msg)
  | draw (values : List F128)

/-- The ordinary field instructions appear after the byte squeezes. A transcript
includes the answers to draws and all absorbs, even though `FS.runReplay` ignores absorbs. -/
inductive FieldTrace {α : Type} :
    FS ReplayFailure α → List IntegerAction → α → Prop where
  | done (result : α) : FieldTrace (.pure result) [] result
  | absorb {message rest actions result} : FieldTrace rest actions result →
      FieldTrace (.absorb message rest) (.absorb message :: actions) result
  | grind {bits nonce rest actions result} : grindShape bits nonce = true →
      FieldTrace rest actions result →
      FieldTrace (.grind bits nonce rest) (.grind bits nonce :: actions) result
  | draw {count next actions result} (values : Vector F128 count) : drawFits count →
      FieldTrace (next values) actions result →
      FieldTrace (.draw count next) (.draw values.toList :: actions) result

/-- The byte answers in order. -/
def byteAnswers (actions : List IntegerAction) : List (Fin 256) :=
  actions.flatMap fun action => match action with
    | .bytes values => values
    | _ => []

/-- The field answers in order, with no contribution from a proof of work. -/
def fieldAnswers (actions : List IntegerAction) : List F128 :=
  actions.flatMap fun action => match action with
    | .draw values => values
    | _ => []

/-- An executable program may reject early or check additional proof-of-work
nonces. Every absorb, draw and return of the interpreted field program must appear
in order. This condition compares instructions for every answer to a draw. It
makes no assumption about acceptance, the protocol or the pending claims. -/
inductive Implements {α : Type} : FS ReplayFailure α → FS ReplayFailure α → Prop where
  | reject (failure : ReplayFailure) (expected : FS ReplayFailure α) :
      Implements (.fail failure) expected
  | done (result : α) : Implements (.pure result) (.pure result)
  | absorb {message actual expected} : Implements actual expected →
      Implements (.absorb message actual) (.absorb message expected)
  | grind {bits nonce actual expected} : Implements actual expected →
      Implements (.grind bits nonce actual) (.grind bits nonce expected)
  | work {bits nonce actual expected} : Implements actual expected →
      Implements (.grind bits nonce actual) expected
  | draw {count} {actual expected : Vector F128 count → FS ReplayFailure α} :
      (∀ answer, Implements (actual answer) (expected answer)) →
      Implements (.draw count actual) (.draw count expected)

/-- The difficulty at a prime-field site with the given loss. -/
def integerDifficulty (prime loss : ℕ) : ℕ :=
  if loss = 0 then 0 else Nat.clog 2 ((2 ^ 128 * loss + prime - 1) / prime)

/-- Each modular round binds its two transmitted coefficients before the grind and draw.
`crates/binary-jolt-verifier/src/bitz/piop/rounds.rs::reduce_stream` -/
def modularActions {count : ℕ} (prime : ℕ) (messages : Fin count → Word × Word)
    (nonces : Fin count → Option UInt64) (draws : Fin count → WideDraw) : List IntegerAction :=
  (List.finRange count).flatMap fun round =>
    [.integers [(messages round).1.val, (messages round).2.val],
     .grind (integerDifficulty prime 2) (nonces round), .bytes (encodeWideDraws [draws round])]

/-- WHIR reads a digest and the evaluations at the sample points it will draw.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream` -/
structure AuxiliarySession where
  /-- The Merkle root. `crates/binary-jolt-verifier/src/whir/verify.rs::draw_samples` -/
  root : Vector UInt8 32
  /-- Evaluations in draw order. `crates/binary-jolt-verifier/src/whir/verify.rs::draw_samples` -/
  samples : Array F128

/-- A Johnson first level takes two samples. The shrink-one rows for rates five
through eight have an exact first level at row exponent six.
`crates/binary-jolt-verifier/src/whir/trace_johnson.rs::JOHNSON_ROWS`,
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::commit_samples`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
def auxiliarySamples (capacity rate : ℕ) : Option ℕ := do
  let rows := max 1 (capacity - 8)
  guard (1 ≤ rate ∧ rate ≤ 8 ∧ rows ≤ 32 ∧ rows + rate ≤ 36)
  let johnson := match rate with
    | 1 => decide (12 ≤ rows)
    | 2 => decide (10 ≤ rows)
    | 3 => decide (8 ≤ rows)
    | 4 => decide (7 ≤ rows)
    | _ => decide (rows ≠ 6 ∧ (rate ≠ 5 ∨ rows ≠ 1))
  return if johnson then 2 else 0

-- The default large schedule draws two points before the exponent challenges.
#guard auxiliarySamples 31 2 == some 2 && auxiliarySamples 17 2 == some 0

/-- The verifier absorbs the root, draws each point separately and absorbs all the values.
`crates/binary-jolt-verifier/src/whir/verify.rs::draw_samples`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::check_commitment` -/
def runAuxiliary : Option AuxiliarySession → FS ReplayFailure (List F128)
  | none => pure []
  | some session => do
    absorbMsg (.digest session.root)
    let points ← drawRoundPoint session.samples.size
    absorbMsg (.fields session.samples)
    pure (List.ofFn points)

variable (stage : IntegerStage)

/-- The arithmetic fields supplied by an extended proof decoder.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
structure DecodedFront where
  /-- The prime-field, exponent and split messages. -/
  messages : ArithmeticMessages stage.plan.system stage.levels stage.sources
  /-- The optional sampled-prime nonce. -/
  prime : Option UInt64
  /-- The outer draw and each record round. -/
  outer : Option UInt64
  /-- The record round nonces in order. -/
  records : Fin stage.plan.system.logRecords → Option UInt64
  /-- The inner draw nonce. -/
  inner : Option UInt64
  /-- The bit round nonces in order. -/
  bits : Fin stage.plan.system.logBits → Option UInt64
  /-- Absent exactly when the schedule has one level. -/
  auxiliary : Option AuxiliarySession

/-- The admitted plan fixes the rate and the exponent chain fixes the capacity.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream` -/
def IntegerProof.sampleCount (input : IntegerProof stage) : Option ℕ :=
  do
    let plan ← input.admitted.bitzPlan
    let levels : List Spec.BitzLevel := (List.range stage.levels.levelCount).map fun i =>
      ⟨stage.levels.logBits i, stage.levels.logRows i⟩
    guard (plan.levels = levels)
    if stage.levels.nonterminalCount = 0 then
      guard plan.auxiliaryRate.isNone
      return 0
    let rate ← plan.auxiliaryRate
    auxiliarySamples (Planner.auxiliaryLog stage.levels) rate

/-- The verifier derives the prime and both initial claims. It absorbs the round
coefficients and terminal claims in stream order.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_stream`,
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::outer_draw_loss` -/
def IntegerStage.byteActions (schedule : PrimeSchedule) (decoded : DecodedFront stage)
    (result : FrontReplay stage.plan.system) : List IntegerAction :=
  let layout := stage.plan.layout
  let prime := result.output.prime
  let messages := decoded.messages.modular
  let draws := result.draws
  let claims := (List.finRange stage.plan.system.equationCount).flatMap fun equation =>
    [FormSide.left, .right, .output].map fun side => (messages.claims equation side).val
  let loss := layout.logSlots + (if 1 < layout.equationCount then 1 else 0)
  (if schedule.UsesFixedPrime then [] else
      [IntegerAction.grind schedule.projectionGrindBits decoded.prime]) ++
    result.primeDraws.map (fun draw => .bytes (encodeRawDraws [draw])) ++
    [.grind (integerDifficulty prime loss) decoded.outer] ++
    (if stage.plan.system.jointDrawCount = 0 then []
      else [.bytes (encodeWideDraws (List.ofFn draws.joint))]) ++
    modularActions prime messages.recordRounds decoded.records draws.recordRounds ++
    [.integers claims, .grind (integerDifficulty prime 1) decoded.inner,
      .bytes (encodeWideDraws (List.ofFn draws.weights))] ++
    modularActions prime messages.bitRounds decoded.bits draws.bitRounds ++
    [.integers [messages.value.val]]

/-- Replay checks the shape of each nonce. It leaves verification of its hash
to the duplex interpreter.
`crates/binary-jolt-verifier/src/proof/stream.rs::checked_nonce` -/
def IntegerAction.valid : IntegerAction → Bool
  | .grind bits nonce => nonceValid bits nonce
  | .bytes values => decide (values.length ≤ maxChallengeBytes)
  | _ => true

-- A bad outer nonce fails before the verifier reads a later noncanonical claim.
#guard !nonceValid 1 (some 18446744073709551615) && nonceValid 1 (some 255) &&
  !nonceValid 1 (some 256)

/-- The fixed prime takes no nonce. The sampled branch checks its nonce before sampling.
`crates/binary-jolt-verifier/src/bitz/prime/mod.rs::replay` -/
def projectionValid (schedule : PrimeSchedule) (nonce : Option UInt64) : Bool :=
  nonceValid (if schedule.UsesFixedPrime then 0 else schedule.projectionGrindBits) nonce

/-- A malformed nonce fails before the verifier squeezes this challenge.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run` -/
def checkedVector (bits : ℕ) (nonce : Option UInt64) (count : ℕ) :
    Replay (Fin count → WideDraw) :=
  if nonceValid bits nonce then squeezeWideVector count else throw (.wire .proofShape)

/-- Check the outer nonce, record rounds, claims, inner nonce and bit rounds in wire order.
`crates/binary-jolt-verifier/src/bitz/piop/verify.rs::run`,
`crates/binary-jolt-verifier/src/proof/stream.rs::Stream::residue_round` -/
def DecodedFront.modularReplay (decoded : DecodedFront stage) (prime : ℕ) :
    Replay (FrontDraws stage.plan.system × BitQuery stage.plan.system) :=
  let system := stage.plan.system
  let layout := stage.plan.layout
  let loss := layout.logSlots + (if 1 < layout.equationCount then 1 else 0)
  let rounds := nonceValid (integerDifficulty prime 2)
  replayModularWith system prime decoded.messages.modular
    (checkedVector (integerDifficulty prime loss) decoded.outer system.jointDrawCount)
    (replayRoundDraws prime (.wire .proofShape) system.logRecords
      decoded.messages.modular.recordRounds (rounds ∘ decoded.records))
    (checkedVector (integerDifficulty prime 1) decoded.inner (3 * system.equationCount))
    (replayRoundDraws prime (.wire .proofShape) system.logBits
      decoded.messages.modular.bitRounds (rounds ∘ decoded.bits))

/-- The verifier checks the modular terminal before reading the optional WHIR commitment.
The sample draws precede the exponent argument on the same transcript.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::commit_stream` -/
def IntegerStage.specialize (schedule : PrimeSchedule) (source : PrimeSource)
    (input : IntegerProof stage) (decoded : DecodedFront stage) (bytes : List (Fin 256)) :
    FS ReplayFailure (List IntegerAction × ArithmeticReplay stage.plan.system stage.levels stage.sources) := do
  let some front := input.front.toOption
    | failWith (.check "arithmetic presence")
  unless projectionValid schedule decoded.prime do failWith (.wire .proofShape)
  if schedule.preSamplingFails then failWith (.sampler .work)
  let (prime, raw, remaining) ← match (replayPrime source).run bytes with
    | .error failure => failWith failure
    | .ok ((prime, raw), remaining) => pure (prime, raw, remaining)
  let modular ← match (DecodedFront.modularReplay stage decoded prime).run remaining with
    | .error failure => failWith failure
    | .ok ((draws, query), unused) => pure ((⟨raw, draws, query⟩ : FrontReplay stage.plan.system), unused)
  let actions := stage.byteActions schedule decoded modular.1
  unless actions.all IntegerAction.valid do failWith (.check "byte phase")
  unless front.commitsAuxiliaryTable = decoded.auxiliary.isSome ∧
      decoded.auxiliary.isSome = decide (0 < stage.levels.nonterminalCount) do
    failWith (.check "auxiliary presence")
  unless IntegerProof.sampleCount stage input = some ((decoded.auxiliary.map fun a => a.samples.size).getD 0) do
    failWith (.wire .proofShape)
  let _ ← runAuxiliary decoded.auxiliary
  let result ← runExponent stage.plan.system stage.levels stage.sources stage.catalogue.binding
    decoded.messages modular.1 modular.2
  pure (actions, result)

/-- The missing executable interface. `run` takes the byte answers of the
extended transcript interpreter. Once it has read the last residue challenge
it leaves the suffix untouched and continues as an ordinary field program.
The decoder and the stage receive the same proof. A failed decode rejects. -/
structure FrontExecution (schedule : PrimeSchedule) (source : PrimeSource) where
  /-- Decode the arithmetic proof, including nonces and the optional commitment. -/
  decode : IntegerProof stage → Option (DecodedFront stage)
  /-- The executable stage after supplying byte squeezes. -/
  run : IntegerProof stage → List (Fin 256) → FS ReplayFailure
    (List IntegerAction × ArithmeticReplay stage.plan.system stage.levels stage.sources)
  /-- The instruction contract for the extended executable stage. -/
  instructions : ∀ input bytes, Implements (run input bytes)
    (match decode input with
     | none => failWith (.check "arithmetic decoding")
     | some decoded => stage.specialize schedule source input decoded bytes)

/-- A later stage needs only field draws. Its decoder projects the corresponding
segment of the same proof, including any hosted messages. The reserved front
determines whether the verifier registers and closes the M coverage claims. -/
structure FieldExecution (Message Result : Type) (interpret : Message → FS ReplayFailure Result) where
  /-- Decode the relevant proof segment at its position in the proof. -/
  decode : IntegerProof stage → Option Message
  /-- Run the verifier on that proof. -/
  run : IntegerProof stage → FS ReplayFailure Result
  /-- Compare the executable instructions, including all the absorbs. -/
  instructions : ∀ input, Implements (run input)
    (match decode input with
     | none => failWith (.check "stage decoding")
     | some decoded => interpret decoded)

/-- Read each complete 16-byte field challenge from the current suffix. A short
last block stays in the byte stream for the next stage. -/
def fieldStream (bytes : List (Fin 256)) : List F128 :=
  (List.range (bytes.length / 16)).map fun index =>
    Bridge.rawField (littleEndian ((bytes.drop (16 * index)).take 16))

/-- The byte and field interpreters share a cursor. The field program starts
at the first byte after the last modular squeeze. The return includes the
unused bytes, including any incomplete field element.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def FrontExecution.runReplay {stage : IntegerStage} {schedule : PrimeSchedule} {source : PrimeSource}
    (execution : FrontExecution stage schedule source) (input : IntegerProof stage)
    (stream : List (Fin 256)) :
    Except (Failure ReplayFailure) ((List IntegerAction ×
      ArithmeticReplay stage.plan.system stage.levels stage.sources) × List (Fin 256)) := do
  unless (execution.decode input).any (fun d => projectionValid schedule d.prime) do
    throw (.stage (.wire .proofShape))
  if schedule.preSamplingFails then throw (.stage (.sampler .work))
  let (_, remaining) ← match (replayPrime source).run stream with
    | .error failure => throw (.stage failure)
    | .ok pair => pure pair
  let system := stage.plan.system
  let wideCount := system.jointDrawCount + system.logRecords + 3 * system.equationCount + system.logBits
  let bytes := remaining.drop (40 * wideCount)
  let fields := fieldStream bytes
  let (output, unused) ← (execution.run input stream).runReplay fields
  pure (output, bytes.drop (16 * (fields.length - unused.length)))

/-- The verifier registers coverage whenever the front reserves M records.
The inner option carries the nonce at positive difficulty.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
def RegistrationDecoded (decode : IntegerProof stage → Option (Option UInt64)) :
    Prop := ∀ input, (decode input).isSome = input.front.toOption.isSome

/-- The verifier closes the reserved records using the reads at the cycle point.
The inner option carries the nonce at positive difficulty.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def ClosingDecoded (decode : IntegerProof stage → Option (Option UInt64)) :
    Prop := ∀ input, (decode input).isSome = input.front.toOption.isSome

end BinaryJoltQed.Piop.Integer
