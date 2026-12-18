import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Openings
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Replay
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Hosted.Openings

/-!
# Selecting the bridge from the reservation

The verifier registers membership and gathers whenever M has reserved ranks, including
when every live count is zero. A reservation of one rank gives a constant record check.

## Main definitions

* `EmptyBatches` gives the native batches and the other families' members.
* `LiveBatches` gives the batches with the integer claims at their shared points.
* `BridgeCensus.select` chooses the entire sequence from the admitted capacities.

## Main results

`EmptyBridgeSelection` and `PositiveBridgeSelection` describe both branches.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Integer.Bridge

open Interactive Verifier Verifier.Transcript Hosted Router Records

variable {O : OracleBundle}

/-- A batch together with its message types. The two branches have different inputs,
outputs and transcripts, even though they run at the same place in the verifier. -/
structure SelectedBatch where
  /-- The public input of this batch. -/
  Input : Type
  /-- The public output of this batch. -/
  Output : Type
  /-- The oracles passed through the batch. -/
  oracles : OracleBundle
  /-- The messages and challenges in order. -/
  spec : OracleProtocolSpec
  /-- The interactive protocol with these types. -/
  run : Choreo.OracleScript Input oracles Output oracles spec Unit Unit

/-- Retain the exact protocol when comparing the batches selected by the census. -/
def selectedBatch {Input Output : Type} {spec : OracleProtocolSpec}
    (run : Choreo.OracleScript Input O Output O spec Unit Unit) : SelectedBatch :=
  ⟨Input, Output, O, spec, run⟩

-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- Without a reservation the router uses the native trace directly.
/-- The configured batches before attaching integer claims. The native cycle batch
already includes any straddle links. Only those two families can occupy ports in the
admitted configurations, and neither supplies an advice count.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
structure EmptyBatches (O : OracleBundle) where
  /-- The bytecode batch with the original port schedule. -/
  memory : PortsOnlyHost O
  /-- The ordinary slot routing for this configuration. -/
  routing : Slots.NativeRouting ⟨memory.admitted.logT⟩ (bitsOracle memory.admitted)
  /-- The public record after the ordinary slot batch. -/
  Statement : Type
  /-- The link phase of the other families, if occupied. -/
  phase : Option Cycles.LinkPhase
  /-- The joint cycle batch without an integer member. -/
  native : Cycles.NativeConfiguration memory.admitted ⟨O, memory.trace⟩ Statement phase
  /-- The native values opened by this batch. There is no advice family. -/
  values : native.batch.Out → CycleValues false (memory.schedule.geometry.occupied .load)
    (memory.schedule.geometry.occupied .store)

/-- Project the actual router output for the advice check. An absent advice cell reads
as zero. Straddle counts belong to the Variant router and do not count as advice.
`crates/binary-jolt-verifier/src/stages/router/cycles/verify.rs::check_advice_coverage` -/
def EmptyBatches.projectInput (batches : EmptyBatches O) (output : batches.native.batch.Out) :
    RecordPreparationInput 0 0 where
  pushed := Fin.elim0
  reads := Fin.elim0
  advice := (batches.values output).adviceValue
  otherCounts := 0

-- CHECK: crates/binary-jolt-verifier/src/bitz/leaves.rs::CompiledLeaves::bind
-- gives `IntegerStage.claims` and `registration_of_composition` the same split.
-- CHECK: `crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`
-- The prefixed router reads the native trace from the bridge commitment.
/-- The stages with a reserved pointer table. The fields describe a run at the parameters
of each stage. The slot and cycle batches use the same registration, and the record
member must refer to the same placement and committed cells.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage` -/
structure LiveBatches (O : OracleBundle) where
  /-- The cycle batch with its pending sum and the output of registration. -/
  cycles : CycleHost O
  -- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
  -- uses the bundle of the same arithmetic run. `committed_view` constructs this context.
  /-- The front that retained these original sheets and auxiliary tables. -/
  context : FrontOn cycles.view
  /-- The output of the exponent argument, including its original leaf weight. -/
  split : context.front.stage.Split
  -- CHECK: crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream
  -- passes the host's point and reports to registration. `registered_host` supplies the
  -- registration and `hosted_endpoints` identifies every weight and value in order.
  /-- The outer batch checked the sparse members of this split. -/
  hosted : HostedSparse context.front.stage split
  /-- Registration receives every normalized native and sparse endpoint, in order. -/
  registered : context.Registered split hosted.openings
  /-- The slot routing that precedes this cycle batch. -/
  routing : Slots.NativeRouting ⟨cycles.view.logT⟩ (bitsOracle cycles.view.admitted)
  /-- The certificate interpreted at the point of the cycle batch. -/
  certificate : PointerCertificateView cycles.view
  /-- The native cycle output with the pushed weights and reads. -/
  output : cycles.Output
  /-- The bytecode batch with the record member first. -/
  memory : BytecodeHost O
  /-- Both batches read the same committed records. -/
  sameView : memory.view = cycles.view
  /-- Both batches use the same pointer layout. -/
  sameCertificate : HEq memory.certificate certificate
  /-- Both batches use the gather weights computed at registration. -/
  sameWeights : HEq memory.weights cycles.weights

/-- The five choices made together by the verifier. The replay returns the list of
gather values so that the selector also specifies whether a prefix is needed. -/
structure SelectedBatches (O : OracleBundle) where
  /-- Registration, including the endpoint check without a pointer table. -/
  registration : SelectedBatch
  /-- Replay of registration on the supplied proof. -/
  replay : FS String (List F128)
  /-- The gather windows of the slot batch. -/
  gathers : List MemberShape
  /-- The ordinary slot batch or the batch with the six-round prefix. -/
  slots : SelectedBatch
  /-- The native cycle batch with its other members and any pending integer sum. -/
  cycles : SelectedBatch
  /-- The zero-contribution check or the live record reduction. -/
  preparation : SelectedBatch
  /-- The bytecode schedule, including the port members in either case. -/
  bytecode : BytecodeSchedule O

/-- Public capacities fix the placement before the verifier binds the live counts.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records` -/
structure BridgeCensus (O : OracleBundle) where
  /-- The reservation per opcode. -/
  capacities : MOpcode → ℕ
  /-- The live count per opcode. -/
  counts : MOpcode → ℕ
  /-- Every live prefix fits the corresponding reservation. -/
  fits : ∀ opcode, counts opcode ≤ capacities opcode
  /-- A nonempty reservation supplies the pointer and the hosted batches. -/
  live : 0 < (MOpcode.all.map capacities).sum → LiveBatches O
  /-- The selected front uses the declared capacities. -/
  capacities_eq : ∀ positive, (live positive).context.front.plan.layout.capacities = capacities
  /-- The bridge tiles cover exactly the live records. -/
  counts_eq : ∀ positive, (live positive).cycles.view.registration.placement.counts = counts

/-- An empty reservation permits no native endpoints. A positive reservation requires
the prefix even when membership supplies the only two sources.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles`,
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
def BridgeCensus.select (census : BridgeCensus O) (empty : EmptyBatches O)
    (endpointCount : ℕ) (nonce : Option UInt64) : SelectedBatches O :=
  if positive : 0 < (MOpcode.all.map census.capacities).sum then
    let live := census.live positive
    let host := live.cycles
    let view := host.view
    { registration := selectedBatch (coverageProtocol view)
      replay := do
        let output ← replayCoverage view view.registration.endpointValues nonce
        pure (List.ofFn output.gatherValues)
      gathers := gatherShapes view.sourceCount
      slots := selectedBatch (registeredSlots view live.routing host.coverage)
      cycles := selectedBatch host.run
      preparation := selectedBatch (prepareRecords view live.certificate
        (host.cyclePoint live.output) host.readCount)
      bytecode := .live live.memory }
  else
    { registration := selectedBatch (emptyCoverageProtocol (O := O) endpointCount)
      replay := do
        replayEmptyCoverage endpointCount
        pure []
      gathers := []
      slots := selectedBatch (emptySlots empty.memory.admitted empty.routing)
      cycles := selectedBatch (Cycles.configuredProtocol empty.memory.admitted empty.phase
        empty.native none)
      preparation := selectedBatch (emptyRecordPreparation (O := O) (sourceCount := 0)
        (readCount := 0))
      bytecode := .portsOnly empty.memory }

end BinaryJoltQed.Piop.Integer.Bridge
