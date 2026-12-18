import BinaryJoltQed.Piop.Integer.Bridge.Defs.Selection

/-!
# Security and composition of the configured bridge

The router carries the record residuals to the cycle point. Preparation then replaces
the gather openings by the claims of the bytecode and cycle reductions. All other
claims keep their original languages.

## Main definitions

The statements use `CycleHost` and `BytecodeHost` from `Defs.Configured`.

## Main results

* `ConfiguredCycleAdapter` and `CyclePreparationIff` give the contracts of the cycle batch.
* `EmptyBridgeSelection`, `PositiveBridgeSelection` and `LiveRecordSelection` distinguish
  no reservation from one reserved rank.
* `BytecodeHostComplete`, `BytecodeHostRoundByRoundSound` and `BytecodeHostKnowledgeSound`
  apply ArkLib's security definitions to the joint bytecode batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open scoped ENNReal
open Interactive Interaction OracleComp Verifier Verifier.Transcript Piop.Hosted Piop.Router.Cycles

/-- The gather reads the typed native cells from the canonical expansion. This covers
an unoccupied straddle table, either occupied family alone and both together. Each
occupied family contributes a count and only a load contributes an increment.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::expand` -/
def CycleOpeningOrder : Prop :=
  ∀ (load store : Bool) (values : CycleValues true load store),
    values.expanded.length = 19 + load.toNat + store.toNat + load.toNat ∧
    GatherSources.ofExpanded load store values.expanded = values.sources

/-- The configured router with the gather has exactly the old input obligations and the
pending residual. The native and port batches must already have correct terminals and
honest openings. The native batch must also preserve the common points and link data.
Agreement of the native word openings with the link columns then suffices for the
straddle terminals, even when both families are present.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::cycle_batch` -/
def ConfiguredCycleAdapter : Prop :=
  ∀ {O : OracleBundle} (host : CycleHost O),
    host.OpeningsAgree → host.native.OutputContract →
    host.native.batch.TerminalAgrees → host.native.batch.HonestOpenings →
    host.ports.TerminalAgrees → host.ports.HonestOpenings →
    host.configured.OutputContract ∧ host.batch.TerminalAgrees ∧ host.batch.HonestOpenings ∧
      ∀ (statement : host.Statement) (data : O.Data),
        (statement, data) ∈ configuredInputLanguage host.phase host.configured none ↔
        (statement, data) ∈ configuredInputLanguage host.phase host.withoutGather none ∧
        (host.pending statement, data) ∈ pendingLanguage host.view host.weights

/-- The projected preparation claims and the unchanged router claims are true exactly
when the configured openings and the two carried residuals are true. The native and port
outputs authenticate the advice values, and the live support of the weights excludes the
unused slots from every pushed weight. The update keeps the earlier statement as well.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def CyclePreparationIff : Prop :=
  ∀ {O : OracleBundle} (host : CycleHost O) (certificate : PointerCertificateView host.view)
    (statement : host.Statement) (output : host.batch.Out) (data : O.Data),
    host.OpeningsAgree →
    let updated := host.updateOutput statement output
    updated.1 = statement ∧
      (((output, data) ∈ configuredOutputLanguage host.configured none ∧
          host.residualsAt certificate output.1 data) ↔
        ((updated.2.1, data) ∈ configuredOutputLanguage host.withoutGather none ∧
          (updated.2.2, data) ∈ recordPreparationInputLanguage host.view certificate
            host.weights (host.bitPoint output.1) (host.cyclePoint output.1) host.reads))

/-- Without a reservation, the verifier rejects stray endpoints and consumes no registration
challenges. It checks advice coverage with zero contribution and runs the native batches.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
def EmptyBridgeSelection : Prop :=
  ∀ {O : OracleBundle} (census : BridgeCensus O) (empty : EmptyBatches O)
    (endpointCount : ℕ) (nonce : Option UInt64) (draws : List F128)
    (output : empty.native.batch.Out) (data : O.Data),
    (Records.MOpcode.all.map census.capacities).sum = 0 →
    let selected := census.select empty endpointCount nonce
    let projected := empty.projectInput output
    selected.registration = selectedBatch (emptyCoverageProtocol (O := O) endpointCount) ∧
      (selected.replay.runReplay draws = .ok ([], draws) ↔ endpointCount = 0) ∧
      selected.gathers = [] ∧
      selected.slots = selectedBatch (Router.Slots.«protocol» empty.memory.admitted empty.routing) ∧
      (∀ result, pendingAfterSlots (admitted := empty.memory.admitted)
        selected.gathers result = none) ∧
      selected.cycles = selectedBatch (configuredProtocol empty.memory.admitted empty.phase
        empty.native none) ∧
      selected.bytecode = .portsOnly empty.memory ∧
      selected.bytecode.batch.shapes = empty.memory.ports ∧
      selected.preparation = selectedBatch (emptyRecordPreparation (O := O)
        (sourceCount := 0) (readCount := 0)) ∧
      (((emptyRecordPreparation (O := O) projected).eval data ⟨⟩).1.all
        Choreo.VerifierCheck.holds = true ↔ 0 = (empty.values output).adviceValue) ∧
      (replayEmptyPreparation projected).runReplay draws = .ok ((), draws)

-- CHECK: crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::log_records
-- rounds the reserved ranks. RecordPlacement::with_live_counts keeps this allocation.
/-- A nonempty reservation selects the gathers and the record member even at zero live count. With a valid phase
nonce, replay gives the prefix exactly the registered gathers. The record window has
zero rounds exactly when the placement reserves one rank. A single live record can
still have a nonempty window when the placement reserves more ranks.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records` -/
def PositiveBridgeSelection : Prop :=
  ∀ {O : OracleBundle} (census : BridgeCensus O) (empty : EmptyBatches O)
    (endpointCount : ℕ) (nonce : Option UInt64)
    (positive : 0 < (Records.MOpcode.all.map census.capacities).sum),
    let selected := census.select empty endpointCount nonce
    let live := census.live positive
    let host := live.cycles
    let view := host.view
    view.live = (Records.MOpcode.all.map census.counts).sum ∧
      selected.registration = selectedBatch (coverageProtocol view) ∧
      (∀ unused : List F128,
        let draws := List.ofFn host.membershipPoint ++ List.ofFn host.coefficients ++ unused
        (checkPhase view.logRecords nonce).runReplay draws = .ok ((), draws) →
        selected.replay.runReplay draws = .ok (List.ofFn host.coverage.gatherValues, unused)) ∧
      selected.gathers = gatherShapes view.sourceCount ∧ 2 ≤ selected.gathers.length ∧
      selected.slots = selectedBatch (registeredSlots view live.routing host.coverage) ∧
      selected.cycles = selectedBatch host.run ∧
      selected.preparation = selectedBatch (prepareRecords view live.certificate
        (host.cyclePoint live.output) host.readCount) ∧
      selected.bytecode = .live live.memory ∧
      view.logRecords = Nat.clog 2 view.registration.placement.ranks ∧
      (view.logRecords = 0 ↔ view.registration.placement.ranks = 1) ∧
      selected.bytecode.batch.shapes = recordShape view live.certificate :: live.memory.ports

/-- A nonempty reservation always selects the record member before the port members.
Even for a single slot, the first member is the prepared record check, and its idle
factor includes every host round.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::before_bigint_records`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def LiveRecordSelection : Prop :=
  ∀ {O : OracleBundle} (host : BytecodeHost O) (input : host.batch.Input)
    (parameters : Reduce.Ports.ParameterOutput host.schedule.geometry),
    recordWindows (some host) host.ports = host.shapes ∧
    (host.batch.members input parameters) ⟨0, Nat.zero_lt_succ _⟩ =
      recordMember host.view host.certificate host.weights
        (prefixHead wordBits input.native.base.points.x) input.native.base.points.r₃ host.draws ∧
    (host.view.logRecords = 0 →
      ∀ point : Fin (hostRounds host.batch.shape host.shapes) → F128,
        idleScale (hostRounds host.batch.shape host.shapes -
          (recordShape host.view host.certificate).windowLength) point =
          ∏ round, (1 - point round))

/-- At the drawn parameters, the host checks exactly the native claim, the optional
record claim and the port obligations of `parameterOutputLanguage`. Keeping the earlier
claims in the parameter output ties the sampled identities to the same input.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def BytecodeParametersIff : Prop :=
  ∀ {O : OracleBundle} (schedule : BytecodeSchedule O),
    let batch := schedule.batch
    ∀ (input : batch.Input) (coefficients : Fin batch.coefficientCount → F128)
      (draws : Reduce.Ports.ParameterDraws batch.schedule.geometry) (data : O.Data),
      let parameters := (input.ports, draws)
      let native := batch.native input coefficients
      (batch.claims input coefficients parameters, data) ∈
          hostInputLanguage native (batch.members input parameters) ↔
        Memory.Bytecode.configuredInputClaim batch.admitted batch.bytecode batch.occupancy
            input.native coefficients = cubeSum (native.summand ⟨0, Nat.zero_lt_one⟩ data) ∧
        batch.recordHolds input.native input.record data ∧
        (parameters, data) ∈ batch.schedule.outputLanguage

/-- The configured bytecode batch is perfectly complete with or without reserved M ranks.
The native address opening, bytecode mirrors, pointer reads and port openings hold
at the respective tails of the same host point.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def BytecodeHostComplete : Prop :=
  ∀ {O : OracleBundle} (schedule : BytecodeSchedule O),
    let batch := schedule.batch
    ∀ oracle : StatefulOracle unifSpec (challengeSpec oracleRoles batch.protocolSpec),
      (Choreo.oracleReduction batch.run).completeness oracle
        {claim | claim.1 ∈ batch.inputLanguage} {claim | claim.1 ∈ batch.outputLanguage} 0

/-- The configured coefficient draw costs $1/q$. The occupied port families then
contribute their parameter loss once, followed by the batching and round errors.
The same schedule applies when the integer member is absent or has no rounds. -/
def BytecodeHostRoundByRoundSound : Prop :=
  ∀ {O : OracleBundle} (schedule : BytecodeSchedule O),
    let batch := schedule.batch
    (Choreo.oracleVerifier batch.run).rbrSoundness (protocol := batch.protocolSpec)
      batch.inputLanguage batch.outputLanguage batch.roundError

/-- The same joint host is round-by-round knowledge sound with the same errors.
The oracles carry the witness through the batch, leaving the auxiliary witness empty. -/
def BytecodeHostKnowledgeSound : Prop :=
  ∀ {O : OracleBundle} (schedule : BytecodeSchedule O),
    let batch := schedule.batch
    (Choreo.oracleVerifier batch.run).rbrKnowledgeSoundness (protocol := batch.protocolSpec)
      (fun input (_ : Unit) => input ∈ batch.inputLanguage)
      (fun _ _ output (_ : Unit) => output ∈ batch.outputLanguage)
      batch.roundError

end BinaryJoltQed.Piop.Integer.Bridge
