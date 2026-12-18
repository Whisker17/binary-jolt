import BinaryJoltQed.Piop.Integer.Defs.Stage

/-!
# Security of the configured front and its intermediate claims

The pending query must use the same modulus and dimensions as the exponent levels.
Completeness specifies the bits of the partial sums. Soundness leaves the auxiliary
oracle unrestricted until the exponent checks.

## Main definitions

* `PrefixComplete`, `PartialsComplete` and `ExponentChecksComplete` share two intermediate relations.
* `PrimitiveSourceValue` and `SourceSplitReconstructs` identify the live pieces and padding.
* `PlannedReplayRefines` compares the configured verifier with the decoded arithmetic proof.
* The ideal front uses the same levels, endpoints and per-challenge costs as the planned one.

## Main results

The proofs are in `Piop/Integer/Proofs/Stage.lean`. The planned front's security
statements are in `Piop/Integer/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Interaction OracleComp Verifier.Transcript Verifier.Stages.Arithmetic

/-- **The modular prefix supplies an admissible query.** The source must fit every
level, including when a composite passes the sampler. Only a sampler abort costs
completeness. -/
def PrefixComplete : Prop :=
  ∀ (stage : IntegerStage) (source : PrimeSource), stage.levels.AdmitsSource source →
    (Choreo.oracleReduction (stage.modularPrefix source)).completeness
      (.ofStateless ⟨Choreo.uniformDraw (bitzFrontProtocolSpec source stage.plan.system)⟩)
      {input | input.1 ∈ stage.inputLanguage} {output | output.1 ∈ stage.queryLanguage}
      (primeAbortProbability source)

/-- **The modular prefix is round-by-round sound into the admissible query language.**
A fixed prime must exceed the largest possible residual. -/
def PrefixRoundByRoundSound : Prop :=
  ∀ (stage : IntegerStage) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ stage.plan.system.logBound ≤ prime) →
    (Choreo.oracleVerifier (stage.modularPrefix source)).rbrSoundness
      stage.inputLanguage stage.queryLanguage
      (bitzFrontRoundError source stage.plan.system)

/-- **Knowledge soundness of the prefix** uses the same fixed-prime condition and ledger. -/
def PrefixKnowledgeSound : Prop :=
  ∀ (stage : IntegerStage) (source : PrimeSource),
    (∀ prime hPrime hLarge hFits, source = .fixed prime hPrime hLarge hFits →
      2 ^ stage.plan.system.logBound ≤ prime) →
    (Choreo.oracleVerifier (stage.modularPrefix source)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ stage.queryLanguage)
      (bitzFrontRoundError source stage.plan.system)

/-- **The honest auxiliary message contains the partials of the pending query.**
The earlier oracles and identities are still available to the exponent argument. -/
def PartialsComplete : Prop :=
  ∀ stage : IntegerStage, Choreo.PerfectlyComplete stage.sendPartials
    {input | input.1 ∈ stage.queryLanguage} {output | output.1 ∈ stage.honestLanguage}

/-- **The auxiliary message alone cannot repair a false query.** There is no challenge
and the output language places no condition on a dishonest prover's auxiliary bits. -/
def PartialsRoundByRoundSound : Prop :=
  ∀ stage : IntegerStage, (Choreo.oracleVerifier stage.sendPartials).rbrSoundness
    stage.queryLanguage stage.sentLanguage
    (fun _ => 0)

/-- **Knowledge soundness of the auxiliary send** uses the same unrestricted table and
an empty witness because the verifier carries the oracle data. -/
def PartialsKnowledgeSound : Prop :=
  ∀ stage : IntegerStage, (Choreo.oracleVerifier stage.sendPartials).rbrKnowledgeSoundness
    (fun input (_ : Unit) => input ∈ stage.queryLanguage)
    (fun _ _ output (_ : Unit) => output ∈ stage.sentLanguage)
    (fun _ => 0)

/-- **The exponent checks are perfectly complete on the honest partial sums.**
The output includes the decoder pieces and every pending endpoint. -/
def ExponentChecksComplete : Prop :=
  ∀ stage : IntegerStage, Choreo.PerfectlyComplete stage.openPartials
    {input | input.1 ∈ stage.honestLanguage} {output | output.1 ∈ stage.outputLanguage}

/-- **The exponent checks are round-by-round sound on arbitrary partial tables.**
The verifier rejects zero or oversized moduli before accepting any endpoints. -/
def ExponentChecksRoundByRoundSound : Prop :=
  ∀ stage : IntegerStage,
    (Choreo.oracleVerifier stage.openPartials).rbrSoundness
      stage.sentLanguage stage.outputLanguage
      stage.openingError

/-- **Knowledge soundness of the exponent checks** uses the same arbitrary auxiliary
data as the output of the auxiliary send. -/
def ExponentChecksKnowledgeSound : Prop :=
  ∀ stage : IntegerStage,
    (Choreo.oracleVerifier stage.openPartials).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.sentLanguage)
      (fun _ _ output (_ : Unit) => output ∈ stage.outputLanguage)
      stage.openingError

/-- **The ideal front is perfectly complete** when the selected interval fits the
planned levels. Its output carries the earlier identities and all pending claims. -/
def IdealStagePerfectlyComplete : Prop :=
  ∀ (stage : IntegerStage) (interval : SamplingInterval), stage.levels.AdmitsInterval interval →
    Choreo.PerfectlyComplete (stage.idealBitzFront interval)
      {input | input.1 ∈ stage.inputLanguage} {output | output.1 ∈ stage.outputLanguage}

/-- **The ideal front is round-by-round sound** with the prime, modular and exponent
errors charged to their respective draws. -/
def IdealStageRoundByRoundSound : Prop :=
  ∀ (stage : IntegerStage) (interval : SamplingInterval),
    (Choreo.oracleVerifier (stage.idealBitzFront interval)).rbrSoundness
      stage.inputLanguage stage.outputLanguage
      (configuredError stage.levels stage.sources (idealBitzFrontProtocolSpec interval stage.plan.system)
        (idealBitzFrontRoundError interval stage.plan.system))

/-- **Knowledge soundness of the ideal front** uses the same ledger. No separate
witness is needed because the configured bundle contains the witness. -/
def IdealStageKnowledgeSound : Prop :=
  ∀ (stage : IntegerStage) (interval : SamplingInterval),
    (Choreo.oracleVerifier (stage.idealBitzFront interval)).rbrKnowledgeSoundness
      (fun input (_ : Unit) => input ∈ stage.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ stage.outputLanguage)
      (configuredError stage.levels stage.sources (idealBitzFrontProtocolSpec interval stage.plan.system)
        (idealBitzFrontRoundError interval stage.plan.system))

-- CHECK: crates/binary-jolt-verifier/src/bitz/plan/schedule.rs::ScheduleRequest::plan
-- selects from the frontier. `selected_prime` recovers the system and sets the entry
-- cursor from the transcript as in crates/binary-jolt-verifier/src/bitz/prime/mod.rs::verify_planned.
/-- **The configured replay agrees with the planned front.** The public counts fix
the proof record. Using the same integer system gives the replay and the interactive
verifier the same prime source. Acceptance excludes an early work failure and gives
the same claims for any attached tables.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
def PlannedReplayRefines : Prop :=
  ∀ (stage : IntegerStage) (schedule : PrimeSchedule), schedule.system = stage.plan.system →
    ∀ (hProth : ProthPrimesPrime) (hCount : PublishedPrimeCountBound)
    (front : ReservedFront (Records.MOpcode.all.map stage.plan.layout.capacities).sum)
    (messages : ArithmeticMessages stage.plan.system stage.levels stage.sources)
    (bytes : List (Fin 256)) (challenges unused : List F128)
    (result : ArithmeticReplay stage.plan.system stage.levels stage.sources)
    (earlier : stage.Stage) (data : stage.bundle.Data) (padding : RawDraws)
    (payload : stage.levels.Payload),
    let selected := {schedule with system := stage.plan.system}
    (selected.runFront stage.levels stage.catalogue.binding hProth hCount front messages bytes).runReplay
      challenges = .ok (result, unused) →
    selected.preSamplingFails = false ∧
    bytes = encodeRawDraws result.modular.primeDraws ++ encodeWideDraws result.modular.draws.toList ++
      result.unusedBytes ∧ challenges = result.exponent.toList ++ unused ∧
    let source := schedule.source hProth hCount
    let evaluation := (stage.bitzFront source earlier).eval data
      (stage.configuredTranscript source messages result padding payload)
    (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((earlier, stage.splitOf result), (data, payload)) ∧
      stage.claims (stage.splitOf result) = result.output

/-- **Each bound source has its primitive value.** The sign of the dividend and
the complemented advice use the same sign weight in DIV. In REM, the sign of each
tagged word contributes to its own piece.
`crates/binary-jolt-verifier/src/bitz/leaves/source.rs::LeafSource::reads` -/
def PrimitiveSourceValue : Prop :=
  ∀ (stage : IntegerStage) (records : Records.MOpcode → ℕ → Records.MRecord)
    (weight : Fin (2 ^ stage.plan.system.logBits) → F128) (piece : Fin stage.sources.pieceCount),
    let entry := stage.catalogue.entry piece
    (∑ bit, stage.catalogue.binding.weight weight piece bit *
      bitValue (stage.plan.bitsOf records bit)) =
    sourceSum stage.plan weight entry fun _ index bit =>
      bitValue (entry.2.read (records entry.1 index) entry.1.width bit)

/-- **The live pieces and public padding reconstruct the logical claim.** The equality
holds for arbitrary weights, so it applies after any leaf and parity challenges.
`crates/binary-jolt-verifier/src/bitz/leaves/compile.rs::original` -/
def SourceSplitReconstructs : Prop :=
  ∀ (stage : IntegerStage) (records : Records.MOpcode → ℕ → Records.MRecord)
    (weight : Fin (2 ^ stage.plan.system.logBits) → F128),
    let bits := stage.plan.bitsOf records
    (∑ bit, weight bit * bitValue (bits bit)) =
      stage.catalogue.binding.constant weight +
        ∑ piece, ∑ bit, stage.catalogue.binding.weight weight piece bit * bitValue (bits bit)

/-- **The configured fronts agree on an allowed sampled prime.** After the prime choice
they share both Sum-checks, the auxiliary oracle and every primitive source claim. The
condition excludes aborts and composites, which the ideal sampler cannot produce. -/
def ConfiguredFrontAgreesIdeal : Prop :=
  ∀ (stage : IntegerStage) (interval : SamplingInterval) (work : SamplerWork)
    (draws : RawDraws) (prime : AllowedPrime interval), drawPrime interval work draws = .ok prime.val →
    ∀ (earlier : stage.Stage) (data : stage.bundle.Data)
      (modular : OracleTranscript (modularFrontProtocolSpec stage.plan.system))
      (exponent : OracleTranscript (configuredPayloadProtocolSpec stage.levels stage.sources)),
      let source := PrimeSource.sampled interval work
      let sampled := (stage.bitzFront source earlier).eval data
        (Generic.Transcript.append (bitzFrontProtocolSpec source stage.plan.system)
          (fun _ => configuredPayloadProtocolSpec stage.levels stage.sources)
          (Generic.Transcript.append (primeProtocolSpec source)
            (fun _ => modularFrontProtocolSpec stage.plan.system) ⟨draws, ⟨⟩⟩ modular) exponent)
      let ideal := (stage.idealBitzFront interval earlier).eval data
        (Generic.Transcript.append (idealBitzFrontProtocolSpec interval stage.plan.system)
          (fun _ => configuredPayloadProtocolSpec stage.levels stage.sources)
          (Generic.Transcript.append (idealPrimeProtocolSpec interval)
            (fun _ => modularFrontProtocolSpec stage.plan.system) ⟨prime, ⟨⟩⟩ modular) exponent)
      sampled.2 = ideal.2 ∧
        ((∀ check ∈ sampled.1, check.holds = true) ↔ ∀ check ∈ ideal.1, check.holds = true)

end BinaryJoltQed.Piop.Integer
