import BinaryJoltQed.Piop.Integer.Defs.Execution

/-!
# Refinement from the executable proof

An extended verifier must supply the decoder, byte squeezes and instruction
correspondence of `FrontExecution` and `FieldExecution`. These statements
start at its accepting replay. They do not assume that a separate local
replay accepted or that the resulting opening claims are true.

## Main definitions

* `ExecutableFrontRefines` relates the executable front to both protocol shapes.
* `ExecutableFieldRefines` gives the field actions and the exact suffix.
* `ExecutableHostRefines` and `ExecutablePrefixRefines` identify hosted outputs.
* `ExecutableCoverageRefines` and `ExecutableClosingRefines` use the reserved front.

## Main results

The proofs are in `Piop/Integer/Proofs/Execution.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Bridge Verifier Verifier.Transcript Verifier.Stages.Arithmetic

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan
-- selects from the frontier. `selected_prime` recovers the system and sets the entry
-- cursor from the transcript as in crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned.
/-- **An executable front gives the same claims on one ordered stream.**
The schedule must use the stage's integer system so the byte actions and the
configured replay use the same prime source. The decoder supplies all messages
from this proof and the interpreter records the byte actions. The field program draws the scheduled WHIR
sample points before the exponent challenges. Arbitrary attached data pass through
the checks, with no oracle move when the commitment is absent.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def ExecutableFrontRefines : Prop :=
  ∀ (stage : IntegerStage) (schedule : PrimeSchedule), schedule.system = stage.plan.system →
    ∀ (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound)
    (execution : FrontExecution stage schedule (schedule.source hProth hCount))
    (input : IntegerProof stage) (stream unused : List (Fin 256)) (actions : List IntegerAction)
    (result : ArithmeticReplay stage.plan.system stage.levels stage.sources)
    (earlier : stage.Stage) (data : stage.bundle.Data) (padding : RawDraws),
    execution.runReplay input stream = .ok ((actions, result), unused) →
    ∃ (decoded : DecodedFront stage) (fields : List IntegerAction) (points : List F128),
      execution.decode input = some decoded ∧
      input.front.toOption.map (·.commitsAuxiliaryTable) =
        some decoded.auxiliary.isSome ∧
      decoded.auxiliary.isSome = decide (0 < stage.levels.nonterminalCount) ∧
      actions = stage.byteActions schedule decoded result.modular ∧
      FieldTrace (execution.run input stream) fields (actions, result) ∧
      stream = byteAnswers actions ++ result.unusedBytes ∧
      byteAnswers actions = encodeRawDraws result.modular.primeDraws ++
        encodeWideDraws result.modular.draws.toList ∧
      IntegerProof.sampleCount stage input = some points.length ∧
      points.length = (decoded.auxiliary.map fun a => a.samples.size).getD 0 ∧
      fieldAnswers fields = points ++ result.exponent.toList ∧
      fieldStream result.unusedBytes = points ++ result.exponent.toList ++ fieldStream unused ∧
      unused = result.unusedBytes.drop (16 * (points.length + result.exponent.toList.length)) ∧
      stage.claims (stage.splitOf result) = result.output ∧
      let source := schedule.source hProth hCount
      (∀ single : stage.levels.nonterminalCount = 0,
        let evaluation := (stage.singleFront single source earlier).eval data
          (stage.singleTranscript source decoded.messages result padding)
        (∀ check ∈ evaluation.1, check.holds = true) ∧
          evaluation.2 = ((earlier, stage.splitOf result), data)) ∧
      (0 < stage.levels.nonterminalCount → ∀ payload : stage.levels.Payload,
        let evaluation := (stage.bitzFront source earlier).eval data
          (stage.configuredTranscript source decoded.messages result padding payload)
        (∀ check ∈ evaluation.1, check.holds = true) ∧
          evaluation.2 = ((earlier, stage.splitOf result), (data, payload)))

/-- **The field interpreter preserves every instruction and the unused suffix.**
The executable stage can check additional nonces. These consume no replay draws.
The conclusion supplies the premise of the local replay statements. -/
def ExecutableFieldRefines : Prop :=
  ∀ (stage : IntegerStage) (Message Result : Type) (interpret : Message → FS ReplayFailure Result)
    (execution : FieldExecution stage Message Result interpret) (input : IntegerProof stage)
    (stream unused : List F128) (result : Result),
    (execution.run input).runReplay stream = .ok (result, unused) →
    ∃ message actions, execution.decode input = some message ∧
      FieldTrace (execution.run input) actions result ∧ stream = fieldAnswers actions ++ unused ∧
      (interpret message).runReplay stream = .ok (result, unused)

/-- **Every accepted hosted batch recovers its messages and output.**
The decoder selects the outer, router cycle or bytecode segment of the same proof.
The terminal outputs include the 128 auxiliary partials whenever that member is present.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def ExecutableHostRefines : Prop :=
  ∀ (stage : IntegerStage) (input : IntegerProof stage)
    {bundle : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart bundle shape) (members : HostedMembers bundle shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128)
    (execution : FieldExecution stage (HostMessages shape shapes) (HostOutput shape shapes)
      (runHost native members claims))
    (stream unused : List F128) (output : HostOutput shape shapes) (data : bundle.Data),
    (execution.run input).runReplay stream = .ok (output, unused) →
    ∃ messages, execution.decode input = some messages ∧
      stream = List.ofFn output.2.1 ++ List.ofFn output.1 ++ unused ∧
      let evaluation := (hostProtocol native members claims).eval data (hostTranscript messages output)
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

/-- **The decoded slot prefix gives the same exit and residual.**
The shared rounds precede the remaining native rounds.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def ExecutablePrefixRefines : Prop :=
  ∀ (stage : IntegerStage) (input : IntegerProof stage)
    {bundle : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}
    (native : NativePart bundle shape) (members : HostedMembers bundle shapes)
    (claims : Fin (shape.claimCount + shapes.length) → F128)
    (execution : FieldExecution stage (PrefixMessages shape shapes 6) (PrefixOutput shape shapes)
      (runPrefix native shapes 6 claims))
    (stream unused : List F128) (output : PrefixOutput shape shapes) (data : bundle.Data),
    (execution.run input).runReplay stream = .ok (output, unused) →
    ∃ messages, execution.decode input = some messages ∧ output.2.2.2.1 = messages.exitValue ∧
      stream = List.ofFn output.2.1 ++ List.ofFn output.1 ++ unused ∧
      let evaluation := (prefixProtocol native members 6 claims).eval data
        (prefixTranscript 6 messages output)
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

-- CHECK: crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register
-- uses the same registration for the proof replay and the membership draws.
/-- **The executable membership phase registers the appended native claims.**
The membership point precedes all source coefficients.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def ExecutableCoverageRefines : Prop :=
  ∀ (stage : IntegerStage) (input : IntegerProof stage)
    {view : BridgeView stage.extended} {plan : CyclePlan view}
    (claims : MEndpoints) (order : EndpointOrder plan claims)
    (execution : FieldExecution stage (Option UInt64)
      (CoverageOutput view.logRecords view.sourceCount claims.native.length)
      (fun nonce => order.run nonce))
    (stream unused : List F128) (data : stage.extended.Data)
    (output : CoverageOutput view.logRecords view.sourceCount claims.native.length),
    RegistrationDecoded stage execution.decode →
    (execution.run input).runReplay stream = .ok (output, unused) →
    input.front.toOption.isSome = true ∧
    (∃ nonce, execution.decode input = some nonce) ∧
    stream = List.ofFn output.membershipPoint ++ List.ofFn output.coefficients ++ unused ∧
    (coverageProtocol order.registeredView claims.values).eval data
      ⟨output.membershipPoint, output.coefficients, ⟨⟩⟩ = ([], output, data)

/-- **The executable closing phase checks coverage and returns the record draws.**
The verifier derives the contribution from the earlier reads. The reserved
capacity determines whether the verifier closes this M segment.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def ExecutableClosingRefines : Prop :=
  ∀ (stage : IntegerStage) (proof : IntegerProof stage)
    {view : BridgeView stage.extended} (certificate : PointerCertificateView view)
    (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (input : RecordPreparationInput view.sourceCount readCount) (contribution : F128)
    (execution : FieldExecution stage (Option UInt64)
      (RecordPreparation view certificate readCount)
      (fun nonce => runPreparation view certificate input contribution nonce))
    (stream unused : List F128) (data : stage.extended.Data)
    (output : RecordPreparation view certificate readCount),
    ClosingDecoded stage execution.decode →
    (execution.run proof).runReplay stream = .ok (output, unused) →
    proof.front.toOption.isSome = true ∧
    (∃ nonce, execution.decode proof = some nonce) ∧
    stream = List.ofFn output.pointerDraws ++ List.ofFn output.readCoefficients ++ unused ∧
    let evaluation := (prepareRecords view certificate cyclePoint readCount input).eval data
      ⟨contribution, Fin.append output.pointerDraws output.readCoefficients, ⟨⟩⟩
    (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = ((input, output), data)

end BinaryJoltQed.Piop.Integer
