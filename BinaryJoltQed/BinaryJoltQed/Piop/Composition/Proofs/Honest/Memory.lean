import BinaryJoltQed.Piop.Composition.Proofs.Interfaces
import BinaryJoltQed.Piop.Memory.Read.Proofs.Assembly
import BinaryJoltQed.Piop.Memory.Value.Proofs.Record
import BinaryJoltQed.Piop.Reduce.Cycles.Proofs.Composition

/-!
# Honest read and value reports

The read batch returns the six slot coordinates unchanged. The value batch keeps
the read report and appends its openings on the same oracle data.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Verifier.Transcript Memory Reduce.Ports
open Reduce.Cycles (TableView perfect_of_complete)

variable {bundle : OracleBundle} {admitted : Verifier.Admitted}
  {geometry : PortGeometry} {view : TableView admitted bundle}

section ReadPoint

open Read

variable (config : ReadConfig) (bits : bundle.Data → ReadBits config)
  (data : bundle.Data)

/-- The native report copies its word-bit point from the input after the three draws. -/
private theorem native_read_point (input : ReadInput config)
    (transcript : OracleTranscript (memoryReadProtocolSpec config.logKRam config.logT)) :
    ((nativeProtocol config bundle bits input).eval data transcript).2.1.p = input.p := by
  obtain ⟨draw, protection, coefficients, tail⟩ := transcript
  obtain ⟨rounds, ⟨a, b, c, d, e, f, g, ⟨⟩⟩, rfl⟩ : ∃ rounds report,
      tail = Generic.Transcript.append
        (cubicCodec.sumcheckProtocolSpec (config.logKRam + config.logT))
        (fun _ => valuesProtocolSpec) rounds report :=
    ⟨_, _, (Generic.Transcript.append_split _ _ tail).symm⟩
  unfold nativeProtocol
  erw [Choreo.eval, Choreo.eval, Choreo.eval, Choreo.eval_bind]
  rfl

-- The port transcript has three dependent binds around the comparison, cubic and endpoint blocks.
set_option maxHeartbeats 600000 in
/-- Comparisons and port endpoints leave the input word-bit point unchanged. -/
private theorem port_read_point (plan : PortPlan) (hooks : PortHooks config bundle plan)
    (input : ReadInput config × (Fin (memoryReads plan) → F128))
    (transcript : OracleTranscript (configuredProtocolSpec plan config.logKRam config.logT)) :
    ((portProtocol config bundle bits plan hooks input).eval data transcript).2.1.1.p =
      input.1.p := by
  obtain ⟨draw, afterDraw⟩ := transcript
  obtain ⟨comparisons, ⟨protection, coefficients, tail⟩, rfl⟩ : ∃ comparisons rest,
      afterDraw = Generic.Transcript.append (comparisonsProtocolSpec (portComparisons plan))
        (fun _ => afterComparisonsProtocolSpec plan config.logKRam config.logT)
        comparisons rest :=
    ⟨_, _, (Generic.Transcript.append_split _ _ afterDraw).symm⟩
  obtain ⟨rounds, ⟨a, b, c, d, e, f, g, afterValues⟩, rfl⟩ : ∃ rounds report,
      tail = Generic.Transcript.append
        (cubicCodec.sumcheckProtocolSpec (config.logKRam + config.logT))
        (fun _ => readValuesProtocolSpec plan) rounds report :=
    ⟨_, _, (Generic.Transcript.append_split _ _ tail).symm⟩
  obtain ⟨endpoints, ⟨⟩, rfl⟩ : ∃ endpoints rest,
      afterValues = Generic.Transcript.append (messagesProtocolSpec (endpointCount plan))
        (fun _ => OracleProtocolSpec.done) endpoints rest :=
    ⟨_, _, (Generic.Transcript.append_split _ _ afterValues).symm⟩
  unfold portProtocol
  erw [Choreo.eval, Choreo.eval_bind]
  dsimp only
  erw [Choreo.eval, Choreo.eval, Choreo.eval_bind]
  dsimp only
  erw [Choreo.eval, Choreo.eval, Choreo.eval, Choreo.eval, Choreo.eval, Choreo.eval,
    Choreo.eval, Choreo.eval_bind]
  rfl

/-- Both forms of the read batch use the first six coordinates of the router point. -/
private theorem projected_read_point (plan : PortPlan) (hooks : PortHooks config bundle plan)
    (reads : ReadSources config)
    (transcript : OracleTranscript (configuredProtocolSpec plan config.logKRam config.logT)) :
    let input := projectConfiguredInput plan id (fun _ _ => 0) reads
    let output := ((configuredProtocol config bundle bits plan hooks input).eval data transcript).2.1
    (ConfiguredOutput.native plan output).p = reads.toInput.p := by
  cases plan with
  | nil => exact native_read_point (bundle := bundle) config bits data reads.toInput transcript
  | cons first rest =>
    exact port_read_point (bundle := bundle) config bits data (first :: rest) hooks
      (reads.toInput, 0) transcript

end ReadPoint

/-- The four native reads use the router's cycle point and no virtual read targets. -/
def RouterClaims.readInput (router : RouterClaims admitted geometry)
    (native : Bytecode.NativeConfiguration admitted) :
    Read.ConfiguredInput (readConfig native) (memoryPlan geometry) :=
  let reads : Read.ReadSources (readConfig native) :=
    ⟨router.slot, router.cycle, router.values.rs1, router.values.rs2,
      router.values.rdPre, router.values.ramRead⟩
  Read.projectConfiguredInput (memoryPlan geometry) id (fun _ _ => 0) reads

variable (native : Bytecode.NativeConfiguration admitted) (placement : PortPlacement geometry view)
  (trace : bundle.Data → BitTable admitted) (router : RouterClaims admitted geometry)
  (data : bundle.Data)

/-- The honest read produces the native and port openings at the original word-bit point. -/
theorem memory_read_honest
    (valid : (router.readInput native, data) ∈ Read.configuredInputLanguage (readConfig native)
      bundle trace (memoryPlan geometry) (readHooks native placement)) :
    ∀ o ∈ support ((Read.configuredProtocol (readConfig native) bundle trace
      (memoryPlan geometry) (readHooks native placement) (router.readInput native)).jointRunAux
        () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
      (Read.ConfiguredOutput.native (memoryPlan geometry) o.2.1.1.1).p =
        (fun index => router.slot (Fin.castLE (by decide) index)) ∧
      (o.2.1.1.1, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle trace
        (memoryPlan geometry) (readHooks native placement) := by
  intro o ho
  have cert := Read.configured_certificate (readConfig native) bundle trace data (fun _ => True)
    (memoryPlan geometry) (readHooks native placement) (router.readInput native)
    ⟨fun _ _ _ => trivial, fun _ h => (h trivial).elim⟩
  obtain ⟨accepted, same, reported, _⟩ := cert.honest ⟨valid, trivial⟩ o ho
  refine ⟨accepted, same, ?_, reported⟩
  rw [Choreo.jointRunAux_claim_eq_evalClaim
    (Read.configuredProtocol (readConfig native) bundle trace (memoryPlan geometry)
      (readHooks native placement) (router.readInput native)) () data true o ho]
  simp only [Choreo.evalClaim]
  exact projected_read_point (readConfig native) (bundle := bundle) trace data
    (memoryPlan geometry) (readHooks native placement)
    ⟨router.slot, router.cycle, router.values.rs1, router.values.rs2, router.values.rdPre,
      router.values.ramRead⟩ o.1

/-- The value batch keeps the read report and appends true openings of the same RAM history. -/
theorem memory_value_honest
    (read : Read.ConfiguredOutput (readConfig native) (memoryPlan geometry))
    (sameTrace : (valueTables native placement).trace data = fieldTable (trace data))
    (point : (Read.ConfiguredOutput.native (memoryPlan geometry) read).p =
      fun index => router.slot (Fin.castLE (by decide) index))
    (reads : (read, data) ∈ Read.configuredOutputLanguage (readConfig native) bundle trace
      (memoryPlan geometry) (readHooks native placement)) :
    let report := Read.ConfiguredOutput.native (memoryPlan geometry) read
    ∀ o ∈ support ((Value.recordProtocol (valueTables native placement)
      (valueView native placement router) report).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧ o.2.1.1.1.1 = report ∧
      (Value.pendingOutput (valueView native placement router) (report, o.2.1.1.1.2), data) ∈
        Value.outputLanguage (valueTables native placement) := by
  intro report o ho
  have valid := value_of_read native trace placement router data read sameTrace point reads
  have perfect := perfect_of_complete (Value.record_complete (valueTables native placement) _
    (valueView native placement router) (fun r d => r = report ∧ d = data))
  obtain ⟨accepted, values, sameRead, sameData⟩ :=
    perfect (report, data) () ⟨valid, rfl, rfl⟩ o ho
  refine ⟨accepted, sameData, sameRead, ?_⟩
  rw [← sameRead, ← sameData]
  exact values

end BinaryJoltQed.Piop.Composition
