import BinaryJoltQed.Piop.Integer.Bridge.Defs.Replay

/-!
# Agreement of the bridge verifier and its interactive protocols

Each statement starts from an accepting replay on an arbitrary list of field challenges.
It identifies the consumed part of the list, checks the transcript built from the proof
and those draws, and requires the same output with the oracle data unchanged.

## Main definitions

The programs and transcript maps are in `Defs.Replay`.

## Main results

* `CoverageReplayRefines` and `EmptyCoverageReplayRefines` cover registration.
* `PrefixReplayRefines` and `SlotsReplayRefines` cover the two slot paths.
* `CycleReplayRefines` and `LinkedCycleReplayRefines` cover both cycle schedules.
* `PreparationReplayRefines` and `EmptyPreparationReplayRefines` cover advice coverage.
* `BytecodeReplayRefines` and `EmptyBytecodeReplayRefines` cover the bytecode batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Interaction Hosted Verifier.Transcript
open BinaryJoltQed.Piop.Router
open BinaryJoltQed.Verifier (Admitted)

/-- Registration draws the membership point before the gather coefficients and outputs the
same gather values as the protocol. The input contains just the endpoint values because
the verifier computes both membership values locally.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def CoverageReplayRefines : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O)
    (nonce : Option UInt64)
    (draws unused : List F128)
    (output : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (data : O.Data),
    let values := view.registration.endpointValues
    (replayCoverage view values nonce).runReplay draws = .ok (output, unused) →
    let evaluation := (coverageProtocol view values).eval data
      (coverageTranscript output)
    draws = List.ofFn output.membershipPoint ++ List.ofFn output.coefficients ++ unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

/-- Empty registration checks the endpoint count and consumes no draws.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register` -/
def EmptyCoverageReplayRefines : Prop :=
  ∀ {O : OracleBundle} {endpointCount : ℕ} (values : Fin endpointCount → F128)
    (draws unused : List F128) (data : O.Data),
    (replayEmptyCoverage endpointCount).runReplay draws = .ok ((), unused) →
    let evaluation := (emptyCoverageProtocol (O := O) endpointCount values).eval data ⟨⟩
    draws = unused ∧ (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((), data)

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- Replay reads the native trace when there are no gathers.
/-- Without gathers the ordinary slot verifier returns the same folds and slot point as
the configured batch. No exit or gather challenge intervenes.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def SlotsReplayRefines : Prop :=
  ∀ (admitted : Admitted) (routing : Slots.NativeRouting ⟨admitted.logT⟩ (bitsOracle admitted))
    (input : Verifier.Stages.Router.Slots.In admitted.logT)
    (message : Verifier.Stages.Router.Slots.Msg) (draws unused : List F128)
    (sampled : Verifier.Stages.Router.Slots.Draws) (output : Verifier.Stages.Router.Slots.Out)
    (bits : BitTable admitted),
    (replaySlots routing input message).runReplay draws = .ok ((sampled, output), unused) →
    let evaluation := (emptySlots admitted routing (Slots.protocolInput admitted input)).eval
      bits (Slots.routerSlotsTranscript message sampled)
    draws = [sampled.laneA, sampled.laneB, sampled.β] ++ sampled.rounds.toList ++ unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = (Slots.protocolOutput admitted input sampled output, bits)

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- The prefix uses the same trace length and native oracle as the slot batch.
/-- The prefix replay gives the same native exit, common word-bit point and pending
residual as the interactive prefix over the full commitment. The two lane coefficients
determine the native claim before the prefix protocol starts.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def PrefixReplayRefines : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O)
    (routing : Slots.NativeRouting ⟨view.logT⟩ (bitsOracle view.admitted))
    (coverage : CoverageOutput view.logRecords view.sourceCount view.registration.endpointCount)
    (input : Slots.Input ⟨view.logT⟩)
    (message : PrefixMessages (gatherShapes view.sourceCount))
    (draws unused : List F128) (replay : PrefixReplay (gatherShapes view.sourceCount))
    (data : O.Data),
    let gathered : Slots.GatheredInput ⟨view.logT⟩ (gatherShapes view.sourceCount).length :=
      ⟨input, coverage.gatherValues ∘ Fin.cast (by simp [gatherShapes])⟩
    (replayPrefix routing gathered message).runReplay draws = .ok (replay, unused) →
    let evaluation := (registeredSlots view routing coverage input).eval data
      (registeredTranscript message replay)
    draws = List.ofFn replay.lanes ++ List.ofFn replay.weights ++ List.ofFn replay.head ++
      List.ofFn replay.tail ++ unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = (⟨input, replay.lanes, replay.nativeOutput message⟩, data)

/-- The configured cycle batch agrees with replay at its native cycle point, whether the
member list includes the gather or omits it. The input already includes any link draws.
The index `lead` selects the component from which the protocol reads the common point.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def CycleReplayRefines : Prop :=
  ∀ {O : OracleBundle} {Statement : Type} (admitted : Admitted)
    (batch : Cycles.MemberBatch admitted O Statement) (lead : Fin batch.count)
    (openingValues : batch.Opening → List F128) (statement : Statement)
    (message : CycleMessages admitted.logT batch.Opening) (draws unused : List F128)
    (weights : Fin batch.count → F128) (point : Vector F128 admitted.logT)
    (output : batch.Out) (data : O.Data),
    (replayCycles batch openingValues statement message).runReplay draws =
      .ok ((weights, point, output), unused) →
    let evaluation := (Cycles.configuredCore admitted batch lead statement).eval data
      (cycleTranscript message weights point)
    draws = List.ofFn weights ++ point.toList ++ unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

/-- The configured gather and straddle links use the same native opening in replay
and in the interactive core. The link phase has already supplied the statement. The
serializer expands the native counts before the port, gather and straddle outputs.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::verify_drawn` -/
def GatherReplayRefines : Prop :=
  ∀ {O : OracleBundle} (host : CycleHost O) (portValues : host.ports.Opening → List F128)
    (linked : Cycles.LinkedStatement host.Statement host.phase)
    (message : CycleMessages host.view.logT host.batch.Opening) (draws unused : List F128)
    (weights : Fin host.batch.count → F128) (point : Vector F128 host.view.logT)
    (output : host.batch.Out) (data : O.Data),
    (host.replay portValues linked message).runReplay draws =
      .ok ((weights, point, output), unused) →
    let evaluation := (Cycles.configuredCore host.view.admitted host.batch.toMemberBatch
      (host.batch.firstRouter host.view.admitted none) linked).eval data
        (cycleTranscript message weights point)
    draws = List.ofFn weights ++ point.toList ++ unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

/-- The admitted capacities fix each link vector and the joint phase loss. The prover
supplies the straddle targets before the batching draw, with or without a hosted gather.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::draw_links`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def LinkedCycleReplayRefines : Prop :=
  ∀ (admitted : Admitted) (oracles : Cycles.ConfiguredOracles admitted) {Statement : Type}
    {registration : Spec.Registration} (checked : Spec.Admitted registration admitted.logT),
    let geometry := Reduce.Ports.PortGeometry.ofAdmitted checked
    let phase := configuredLinkPhase geometry
    (Reduce.Ports.occupiedFamilies geometry).isEmpty = false →
    ∀ (native : Cycles.NativeConfiguration admitted oracles Statement (some phase))
      (hosted : Option native.batch.Hosted),
      let batch := native.batch.withHosted admitted hosted
      ∀ (openingValues : batch.Opening → List F128) (statement : Statement)
        (nonce : Option UInt64) (claims : phase.Targets)
        (message : CycleMessages admitted.logT batch.Opening) (draws unused : List F128)
        (links : Fin phase.draws → F128) (weights : Fin batch.count → F128)
        (point : Vector F128 admitted.logT) (output : batch.Out) (data : oracles.bundle.Data),
        (replayLinkedCycles phase (LinkDimensions.ofGeometry geometry)
          (LinkDimensions.ofGeometry_total geometry) batch openingValues statement
          (configuredLinkLoss geometry) nonce claims message).runReplay draws =
            .ok ((links, weights, point, output), unused) →
        let evaluation := (Cycles.configuredProtocol admitted (some phase) native hosted
          statement).eval data (linkedCycleTranscript phase links claims message weights point)
        draws = List.ofFn links ++ List.ofFn weights ++ point.toList ++ unused ∧
          (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

/-- The record verifier consumes exactly the pointer vector and the read coefficients,
including no extra draw when the read plan is empty. It passes on the supplied contribution.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def PreparationReplayRefines : Prop :=
  ∀ {O : OracleBundle} (view : BridgeView O) (certificate : PointerCertificateView view)
    (cyclePoint : Fin view.logT → F128) {readCount : ℕ}
    (input : RecordPreparationInput view.sourceCount readCount)
    (contribution : F128) (nonce : Option UInt64) (draws unused : List F128)
    (output : RecordPreparation view certificate readCount) (data : O.Data),
    (replayPreparation view certificate input contribution nonce).runReplay draws =
      .ok (output, unused) →
    let evaluation := (prepareRecords view certificate cyclePoint readCount input).eval data
      (preparationTranscript output)
    draws = List.ofFn output.pointerDraws ++ List.ofFn output.readCoefficients ++ unused ∧
      output.contribution = contribution ∧ (∀ check ∈ evaluation.1, check.holds = true) ∧
      evaluation.2 = ((input, output), data)

/-- With an empty placement or without an integer argument the advice check consumes no
draws. Both cases return without a record claim.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def EmptyPreparationReplayRefines : Prop :=
  ∀ {O : OracleBundle} (input : RecordPreparationInput 0 0)
    (draws unused : List F128) (data : O.Data),
    (replayEmptyPreparation input).runReplay draws = .ok ((), unused) →
    let evaluation := (emptyRecordPreparation (O := O) input).eval data ⟨⟩
    draws = unused ∧ (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = ((), data)

/-- The configured bytecode verifier consumes the native coefficients, the parameters
of occupied port families, the batching weights and the round challenges in that order.
The record may be absent or have an empty window. The replay returns the same address,
record and port openings as the interactive batch.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def BytecodeReplayRefines : Prop :=
  ∀ {O : OracleBundle} (schedule : BytecodeSchedule O),
    let batch := schedule.batch
    ∀ (input : batch.Input) (nonce : Option UInt64)
      (message : HostMessages batch.shape batch.shapes) (draws unused : List F128)
      (output : batch.Output) (data : O.Data),
      (replayBytecode batch input nonce message).runReplay draws = .ok (output, unused) →
      let evaluation := (batch.run input).eval data (recordTranscript batch message output)
      let result := output.2.2.2
      draws = List.ofFn output.2.1 ++ List.ofFn output.2.2.1.2 ++
          List.ofFn result.2.1 ++ List.ofFn result.1 ++ unused ∧
        output.2.2.1.1 = input.ports ∧
        (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, data)

/-- Without any hosted member the configured bytecode protocol consumes the native
coefficients, the single batching weight and the address rounds. There are no record reads.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::Inputs::finish_stream` -/
def EmptyBytecodeReplayRefines : Prop :=
  ∀ (admitted : Admitted) (native : Memory.Bytecode.NativeConfiguration admitted)
    (occupancy : Memory.Bytecode.Occupancy)
    (input : Memory.Bytecode.ConfiguredInput admitted native occupancy)
    (message : Verifier.Stages.Memory.Bytecode.Msg admitted.logKBytecode)
    (draws unused : List F128) (weight : F128)
    (output : Memory.Bytecode.ConfiguredOutput admitted native occupancy) (bits : BitTable admitted),
    (replayEmptyBytecode native occupancy input message).runReplay draws =
      .ok ((weight, output), unused) →
    let evaluation := (Memory.Bytecode.configuredProtocol admitted native occupancy input).eval
      bits (emptyBytecodeTranscript message weight output)
    draws = List.ofFn output.coefficients ++ [weight] ++ List.ofFn output.aBc ++ unused ∧
      (∀ check ∈ evaluation.1, check.holds = true) ∧ evaluation.2 = (output, bits)

end BinaryJoltQed.Piop.Integer.Bridge
