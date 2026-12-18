import BinaryJoltQed.Piop.Integer.Defs.Stage

/-!
# Agreement of the arithmetic replay with the interactive protocol

The replay reads the modular challenges as bytes and the exponent challenges as field elements.
An accepting run determines the consumed prefixes and the pending claims independently of the
tables attached to the transcript.

## Main definitions

* `SamplerReplayExhausted` states when missing bytes take precedence over a sampler abort.
* `ArithmeticFrontReplayRefines` and `AbsentFrontReplayRefines` cover live and empty records.
* `FullLogicalFrontEvalAgreesIdeal` compares the logical fronts after a successful prime draw.

## Main results

The proofs are in `Piop/Integer/Proofs/StageReplay.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction
open BinaryJoltQed.Bytecode BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Arithmetic

/-- **A missing raw draw stops the replay even if the sampler would later abort.** The tape
agrees with every complete draw in the stream. If the sampler asks for another one, the replay
fails for lack of bytes, regardless of how the tape continues.
`crates/binary-jolt-verifier/src/bitz/prime/sampler.rs::Draws::draw_bits` -/
def SamplerReplayExhausted : Prop :=
  ∀ (interval : SamplingInterval) (work : SamplerWork) (stream : List (Fin 256))
    (tape : RawDraws),
    (∀ index : Fin rawDrawCap, 16 * (index.val + 1) ≤ stream.length →
      tape index = rawDrawsOfStream stream index) →
    stream.length < 16 * (runSampler interval work tape).2.drawsUsed →
    (replayPrime (.sampled interval work)).run stream = .error .exhausted

/-- **An accepting arithmetic replay passes every check of the complete front.** The replay
must consume the recorded prefixes of both streams and respect the commitment flag of the
proof record. Its claims are the protocol's claims for every attached bit assignment and
auxiliary table, even a dishonest one. The protocol passes these oracles through unchanged.
The unused bytes and field elements belong to later stages.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def ArithmeticFrontReplayRefines : Prop :=
  ∀ (reserved : ℕ) (front : ReservedFront reserved)
    (system : IntegerSystem) (levels : ExponentSchedule system.logBits)
    (sources : LogicalSources system.logBits) (source : PrimeSource)
    (messages : ArithmeticMessages system levels sources) (bytes : List (Fin 256))
    (challenges unused : List F128) (result : ArithmeticReplay system levels sources)
    (padding : RawDraws) (bits : system.Bits) (tables : levels.AuxiliaryTables),
    (runArithmeticFront system levels sources source front messages bytes).runReplay challenges =
      .ok (result, unused) →
    front.toOption.map (·.commitsAuxiliaryTable) = some (decide (0 < levels.nonterminalCount)) ∧
    bytes = encodeRawDraws result.modular.primeDraws ++
      encodeWideDraws result.modular.draws.toList ++ result.unusedBytes ∧
    challenges = result.exponent.toList ++ unused ∧
    (∀ sent, messages.splits = some sent → result.splits = sent) ∧
    let evaluation := (fullLogicalFront system levels sources source ()).eval bits
      (arithmeticTranscript system levels sources source messages result padding tables)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2.1 = result.output ∧ evaluation.2.2 = (bits, tables)

/-- **With zero M capacity the replay and protocol are identities.**
The verifier consumes no challenges and retains the earlier statement and its oracles.
`crates/binary-jolt-verifier/src/bitz/front.rs::empty_front` -/
def AbsentFrontReplayRefines : Prop :=
  ∀ (reserved : ℕ) (front : ReservedFront reserved) (challenges : List F128)
    (Stage : Type) (bundle : OracleBundle) (stage : Stage) (tables : bundle.Data),
    reserved = 0 →
    (runAbsentFront front).runReplay challenges = .ok ((), challenges) ∧
      (emptyFront Stage bundle stage).eval tables ⟨⟩ = ([], stage, tables)

-- CHECK: crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream uses the sampled
-- prime for the integer query. This comparison uses logical bits before source binding.
/-- **Both logical fronts make the same decision and return the same claims once the
sampler returns an allowed prime.** A composite or an abort has no counterpart in the ideal
protocol. The two runs use the same modular messages and draws and the same exponent
transcript, including the auxiliary oracle. -/
def FullLogicalFrontEvalAgreesIdeal : Prop :=
  ∀ (system : IntegerSystem) (levels : ExponentSchedule system.logBits)
    (sources : LogicalSources system.logBits) (interval : SamplingInterval) (work : SamplerWork)
    (draws : RawDraws) (prime : AllowedPrime interval),
    drawPrime interval work draws = .ok prime.val →
    ∀ (bits : system.Bits) (modular : OracleTranscript (modularFrontProtocolSpec system))
      (exponent : OracleTranscript (logicalFrontProtocolSpec levels sources)),
      let source := PrimeSource.sampled interval work
      let sampled := (fullLogicalFront system levels sources source ()).eval bits
        (Generic.Transcript.append (bitzFrontProtocolSpec source system)
          (fun _ => logicalFrontProtocolSpec levels sources)
          (Generic.Transcript.append (primeProtocolSpec source)
            (fun _ => modularFrontProtocolSpec system) ⟨draws, ⟨⟩⟩ modular) exponent)
      let ideal := (idealFullLogicalFront system levels sources interval ()).eval bits
        (Generic.Transcript.append (idealBitzFrontProtocolSpec interval system)
          (fun _ => logicalFrontProtocolSpec levels sources)
          (Generic.Transcript.append (idealPrimeProtocolSpec interval)
            (fun _ => modularFrontProtocolSpec system) ⟨prime, ⟨⟩⟩ modular) exponent)
      sampled.2 = ideal.2 ∧
        ((∀ check ∈ sampled.1, check.holds = true) ↔ ∀ check ∈ ideal.1, check.holds = true)

end BinaryJoltQed.Piop.Integer
