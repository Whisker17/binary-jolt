import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Host

/-!
# Honest reports from the joint bytecode batch

Both schedules return their input alongside the address opening and hosted reports.
The port draw and the joint Sum-check preserve the committed data.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Interaction OracleComp Hosted Verifier.Transcript Integer.Bridge
open Integer.Bridge.HostProofs Memory.Bytecode Reduce.Ports
open private afterParams afterParams_complete pack phase_preserves host_data
  from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Host

variable {O : OracleBundle}

/-- Packaging the hosted openings preserves the original tables and the upstream claims. -/
private theorem host_retains (batch : BytecodeBatch O) (input : batch.Input)
    (coefficients : Fin batch.coefficientCount → F128)
    (params : ParameterOutput batch.schedule.geometry) (data : O.Data) :
    ∀ w o, o ∈ support ((afterParams batch input coefficients params).jointRunAux w data true) →
      o.2.1.1.2 = data ∧ o.2.1.1.1.1 = input := by
  intro w o ho
  let n := batch.native input coefficients
  let members := batch.members input params
  let claims := batch.claims input coefficients params
  obtain ⟨host, run, result, reported, same⟩ := Choreo.support_jointRunAux_bindPath
    (p₂ := fun _ => OracleProtocolSpec.done) (hostProtocol n members claims)
    (fun _ => pack batch input coefficients params) w data true o ho
  have kept : host.2.1.1.2 = data :=
    (congrArg Prod.snd (Choreo.jointRunAux_claim_eq_evalClaim
      (hostProtocol n members claims) w data true host run)).trans
      (host_data n members claims data host.1)
  simp only [pack, Choreo.withInputOracles, Choreo.jointRunAux_finish,
    mem_support_pure_iff] at reported
  subst result
  rw [same]
  exact ⟨kept, rfl⟩

/-- Either bytecode schedule reports the native address and every member at its own tail point. -/
theorem bytecode_batch_honest (schedule : BytecodeSchedule O) (input : schedule.batch.Input)
    (data : O.Data) (valid : (input, data) ∈ schedule.batch.inputLanguage) :
    ∀ o ∈ support ((schedule.batch.run input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧ o.2.1.1.1.1 = input ∧
        (o.2.1.1.1, data) ∈ schedule.batch.outputLanguage := by
  intro o ho
  let batch := schedule.batch
  have halt : configuredHaltCheck schedule.batch.admitted schedule.batch.bytecode = true :=
    valid.1.1
  simp only [BytecodeBatch.run, Choreo.jointRunAux_check, Choreo.jointRunAux_challenge,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_bind_iff, mem_support_pure_iff,
    halt, decide_true, Bool.and_true] at ho
  obtain ⟨coefficients, _, rest, supported, rfl⟩ := ho
  obtain ⟨phase, draw, result, run, same⟩ := Choreo.support_jointRunAux_bindPath
    (m := .oracle) (p₂ := fun _ => PFunctor.FreeM.append (hostProtocolSpec batch.shape batch.shapes)
      fun _ => OracleProtocolSpec.done)
    (portPhase (O := O) batch.schedule.geometry batch.schedule.occupied input.ports)
    (fun _ => afterParams batch input coefficients) () data true rest supported
  obtain ⟨ports, tables, checked⟩ := (phase_preserves _ _ _ data).2 () phase draw
  have params : phase.2.1.1.1 = (input.ports, phase.2.1.1.1.2) := Prod.ext ports rfl
  rw [tables, checked, params] at run
  obtain ⟨accepted, reports⟩ :=
    afterParams_complete schedule input data valid coefficients _ _ result run
  obtain ⟨kept, saved⟩ := host_retains batch input coefficients _ data _ result run
  change rest.2.2 = some rest.2.1.1 ∧ rest.2.1.1.2 = data ∧ rest.2.1.1.1.1 = input ∧
    (rest.2.1.1.1, data) ∈ batch.outputLanguage
  rw [same]
  refine ⟨accepted, kept, saved, ?_⟩
  rw [← kept]
  exact reports

end BinaryJoltQed.Piop.Composition
