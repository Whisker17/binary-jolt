import BinaryJoltQed.Piop.Integer.Defs.Single

/-!
# Erasing the empty commitment from a one-level front

The first exponent message is the terminal partials. The protocol keeps the
original input bundle and returns its data unchanged.

## Main definitions

* `SingleChecksErase` and `SingleLanguageExact` identify the two presentations.
* `SingleReplayRefines` gives the unchanged-data conclusion for replay.
* `ExponentPrefixAgrees` identifies the checks shared with the standalone exponent argument.

## Main results

The proofs are in `Piop/Integer/Proofs/Single.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Verifier.Transcript Verifier.Stages.Arithmetic

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind
-- computes a single value from the adjusted target. Only sent values must coincide.
/-- **Only the last check can depend on the source binding.** On the same transcript
both protocols check the same modulus, target, layer products and leaf equation.
The standalone result is the logical binding of the same sent values. If a
single piece takes the target, the configured value includes the padding correction.
`crates/binary-jolt-verifier/src/bitz/exponent/mod.rs::open_leaves` -/
def ExponentPrefixAgrees : Prop :=
  ∀ (system : IntegerSystem) (levels : ExponentSchedule system.logBits)
    (sources : LogicalSources system.logBits) (binding : LeafBinding sources)
    (query : BitQuery system) (data : (logicalOracles system levels).Data)
    (transcript : OracleTranscript (logicalArgumentProtocolSpec levels sources)),
    let standalone := (logicalArgument system levels sources query).eval data transcript
    let configured := (IntegerStage.bindRecordLeaves system levels binding query).eval data transcript
    let logical := (IntegerStage.bindRecordLeaves system levels (logicalBinding sources) query).eval
      data transcript
    let split := configured.2.1
    configured.1.dropLast = standalone.1.dropLast ∧ logical.1 = standalone.1 ∧
    configured.2.2 = logical.2.2 ∧ configured.2.2 = standalone.2.2 ∧ split.query = query ∧
    logical.2.1.query = query ∧ split.leaf = logical.2.1.leaf ∧
    split.coefficients = logical.2.1.coefficients ∧
    split.values = (if sources.pieceCount + levels.nonterminalCount = 1 then
        (fun piece => binding.target levels query.point split.leaf split.coefficients
          (logical.2.1.values.1 piece),
         fun level => binding.target levels query.point split.leaf split.coefficients
          (logical.2.1.values.2 level))
      else logical.2.1.values) ∧
    (logicalBinding sources).claims levels query.point split.leaf split.coefficients
      logical.2.1.values = standalone.2.1

/-- **Removing the empty oracle changes neither checks nor claims.** The shorter
protocol consumes only the exponent transcript and returns exactly the earlier data.
Both the planned and ideal prefixes end at this input.
`crates/binary-jolt-verifier/src/bitz/auxiliary/mod.rs::AuxSource::new` -/
def SingleChecksErase : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0)
    (input : stage.Stage × BitQuery stage.plan.system) (data : stage.bundle.Data)
    (payload : stage.levels.Payload)
    (transcript : OracleTranscript (logicalArgumentProtocolSpec stage.levels stage.sources)),
    let full := (stage.finishFront input).eval data ⟨payload, transcript⟩
    let erased := (stage.singleChecks single input).eval data transcript
    full.1 = erased.1 ∧ full.2 = (erased.2.1, (data, payload)) ∧ erased.2.2 = data

/-- **The one-level output language needs only the original data.** There is no
nonterminal table and therefore no pending auxiliary claim. -/
def SingleLanguageExact : Prop :=
  ∀ (stage : IntegerStage), stage.levels.nonterminalCount = 0 →
    ∀ (output : stage.Stage × stage.Split) (data : stage.bundle.Data) (payload : stage.levels.Payload),
      (output, (data, payload)) ∈ stage.outputLanguage ↔ (output, data) ∈ stage.singleLanguage

/-- **Accepted one-level replay returns the original data.** No auxiliary oracle is
supplied to the verifier or included in the interactive transcript.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def SingleReplayRefines : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0)
    (source : PrimeSource) (front : ReservedFront (Records.MOpcode.all.map stage.plan.layout.capacities).sum)
    (messages : ArithmeticMessages stage.plan.system stage.levels stage.sources)
    (bytes : List (Fin 256)) (challenges unused : List F128)
    (result : ArithmeticReplay stage.plan.system stage.levels stage.sources)
    (earlier : stage.Stage) (data : stage.bundle.Data) (padding : RawDraws),
    (runBoundFront stage.plan.system stage.levels stage.sources stage.catalogue.binding source
      front messages bytes).runReplay challenges = .ok (result, unused) →
    front.toOption.map (·.commitsAuxiliaryTable) = some false ∧
    let evaluation := (stage.singleFront single source earlier).eval data
      (stage.singleTranscript source messages result padding)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
    evaluation.2 = ((earlier, stage.splitOf result), data) ∧
    stage.claims (stage.splitOf result) = result.output

/-- **The sampled one-level front is complete when the modulus fits.**
Only a sampler abort costs completeness. -/
def SingleFrontComplete : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) (source : PrimeSource),
    stage.levels.AdmitsSource source →
    (Choreo.oracleReduction (stage.singleFront single source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (stage.singleProtocolSpec (bitzFrontProtocolSpec source stage.plan.system))⟩)
      {input | input.1 ∈ stage.inputLanguage} {output | output.1 ∈ stage.singleLanguage}
      (primeAbortProbability source)

/-- **Round-by-round soundness of the sampled one-level front** charges the prefix
and the exponent checks. The fixed prime must exceed every residual. -/
def SingleFrontRoundByRoundSound : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ stage.plan.system.logBound ≤ prime) →
    (Choreo.oracleVerifier (stage.singleFront single source)).rbrSoundness
      stage.inputLanguage stage.singleLanguage
      (stage.singleError (bitzFrontProtocolSpec source stage.plan.system)
        (bitzFrontRoundError source stage.plan.system))

/-- **Knowledge soundness of the sampled one-level front** uses the same errors
and the unchanged bundle as the witness. -/
def SingleFrontKnowledgeSound : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ stage.plan.system.logBound ≤ prime) →
    (Choreo.oracleVerifier (stage.singleFront single source)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ stage.singleLanguage)
      (stage.singleError (bitzFrontProtocolSpec source stage.plan.system)
        (bitzFrontRoundError source stage.plan.system))

/-- **The ideal one-level front is complete when the modulus fits.**
Ideal sampling has no abort event. -/
def IdealSingleFrontComplete : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) (interval : SamplingInterval),
    stage.levels.AdmitsInterval interval →
    (Choreo.oracleReduction (stage.idealSingleFront single interval)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (stage.singleProtocolSpec (idealBitzFrontProtocolSpec interval stage.plan.system))⟩)
      {input | input.1 ∈ stage.inputLanguage} {output | output.1 ∈ stage.singleLanguage}
      0

/-- **Round-by-round soundness of the ideal one-level front** charges the prefix
and the exponent checks. -/
def IdealSingleFrontRoundByRoundSound : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) (interval : SamplingInterval),
    (Choreo.oracleVerifier (stage.idealSingleFront single interval)).rbrSoundness
      stage.inputLanguage stage.singleLanguage
      (stage.singleError (idealBitzFrontProtocolSpec interval stage.plan.system)
        (idealBitzFrontRoundError interval stage.plan.system))

/-- **Knowledge soundness of the ideal one-level front** uses the same errors
and the unchanged bundle as the witness. -/
def IdealSingleFrontKnowledgeSound : Prop :=
  ∀ (stage : IntegerStage) (single : stage.levels.nonterminalCount = 0) (interval : SamplingInterval),
    (Choreo.oracleVerifier (stage.idealSingleFront single interval)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ stage.singleLanguage)
      (stage.singleError (idealBitzFrontProtocolSpec interval stage.plan.system)
        (idealBitzFrontRoundError interval stage.plan.system))

end BinaryJoltQed.Piop.Integer
