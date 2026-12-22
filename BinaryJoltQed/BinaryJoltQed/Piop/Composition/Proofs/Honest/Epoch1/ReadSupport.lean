import BinaryJoltQed.Piop.Composition.Proofs.Honest.Batches
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EpochReadChecked
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PendingMembers

/-!
# Honest support of the epoch-1 read batch

The slot fields supply a target exactly when required. This lets the configured
certificate cover the honest run with the extra check between protection and
batching. The machine still has to establish the configured input on these sheets.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.ReadSupport

open Interactive Interaction PFunctor FreeM Sumcheck Matrix OracleComp
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Memory.Read Memory.Read.Epoch1
open Router.Cycles (ConfiguredOracles)
open Integer.Bridge (JoinHost)
open Reduce.Cycles (TableView)

section Transfer

variable {I J O : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}

/-- Keep the same transcript, prover result and verifier answer, even after a failed prefix. -/
private def Transfers (s t : Choreo .oracle (.base I) O Unit Unit X p) : Prop :=
  ∀ d ok o, o ∈ support (s.jointRunAux () d ok) → o ∈ support (t.jointRunAux () d ok)

private theorem draw {C : Type} {s t : C → Choreo .oracle (.base I) O Unit Unit X p}
    (next : ∀ x, Transfers (s x) (t x)) :
    Transfers (.challenge C s) (.challenge C t) := by
  intro d ok o ho
  simp only [Choreo.jointRunAux_challenge, mem_support_bind_iff,
    Choreo.support_simulateQ_liftChalChallenge, mem_support_pure_iff] at ho ⊢
  obtain ⟨x, hx, child, hc, rfl⟩ := ho
  exact ⟨x, hx, child, next x d ok child hc, rfl⟩

private theorem send {C : Type} {s t : C → Choreo .oracle (.base I) O Unit Unit X p}
    {msg : Unit → I.Data → ProbComp ((_ : C) × Unit)}
    (next : ∀ x, Transfers (s x) (t x)) :
    Transfers (.send C msg s) (.send C msg t) := by
  intro d ok o ho
  simp only [Choreo.jointRunAux_send, mem_support_bind_iff, Choreo.support_liftUnif,
    Choreo.support_simulateQ_liftChalMessage, mem_support_pure_iff] at ho ⊢
  obtain ⟨⟨x, w⟩, hx, child, hc, rfl⟩ := ho
  exact ⟨⟨x, w⟩, hx, child, next x d ok child hc, rfl⟩

private theorem shared {s : Choreo .oracle (.base I) J Unit Unit X p}
    {u v : X → Choreo .oracle (.base J) O Unit Unit Y q}
    (next : ∀ x, Transfers (u x) (v x)) :
    Transfers (s.bind u) (s.bind v) := by
  intro d ok o ho
  obtain ⟨a, ha, b, hb, he⟩ :=
    (Choreo.mem_support_jointRunAux_bindPath_iff s (fun _ => u) () d ok o).mp ho
  apply (Choreo.mem_support_jointRunAux_bindPath_iff s (fun _ => v) () d ok o).mpr
  exact ⟨a, ha, b, next a.2.1.1.1 a.2.1.1.2 a.2.2.isSome b hb, he⟩

private theorem presence {name : String} {b : Bool}
    {s t : Choreo .oracle (.base I) O Unit Unit X p}
    (yes : b = true) (next : Transfers s t) :
    Transfers (Choreo.check name (decide (b = true)) s) t := by
  intro d ok o ho
  have test : decide (b = true) = true := decide_eq_true yes
  rw [Choreo.jointRunAux_check, test, Bool.and_true] at ho
  exact next d ok o ho

private theorem relabel {left right : String} {test : Bool}
    {s : Choreo .oracle (.base I) O Unit Unit X p} :
    Transfers (Choreo.check left test s) (Choreo.check right test s) := by
  intro d ok o ho
  rw [Choreo.jointRunAux_check] at ho ⊢
  exact ho

end Transfer

variable (c : ReadConfig) (O : OracleBundle) (bits : O.Data → ReadBits c)

set_option maxHeartbeats 800000 in
private theorem port_support (f : PortFamily) (fs : PortPlan)
    (hooks : PortHooks c O (f :: fs)) (r : ReadInput c) (target : Option F128)
    (present : targetPresent (f :: fs) target = true) :
    Transfers (checkedPortProtocol c O bits f fs hooks (r, target))
      (portProtocol c O bits (f :: fs) hooks (r, fun _ => target.getD 0)) := by
  let plan := f :: fs
  refine draw fun τ => ?_
  refine shared (I := O) (J := O) (X := ComparisonOutcome (portComparisons plan))
    (p := comparisonsProtocolSpec (portComparisons plan))
    (q := afterComparisonsProtocolSpec plan c.logKRam c.logT) fun out => ?_
  refine draw fun z => ?_
  refine presence present ?_
  refine draw fun β => ?_
  refine shared (I := O) (J := MemberTables O) (X := F128 × (Fin 3 → F128) × RoundPoints c)
    (p := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
    (q := readValuesProtocolSpec plan) ?_
  rintro ⟨s, weights, fixed⟩
  refine send fun a => send fun b => send fun e => send fun g => send fun h =>
    send fun i => send fun j => ?_
  refine shared (I := MemberTables O) (J := O) (X := Fin (endpointCount plan) → F128)
    (p := messagesProtocolSpec (endpointCount plan)) (q := OracleProtocolSpec.done) ?_
  -- Both terminal checks are inside finish. Only their Boolean verdict enters the joint run.
  intro values d ok o ho
  exact ho

variable (rp : ReadPlan) (hooks : PortHooks c O rp.toPortPlan)
  (r : ReadInput c) (target : Option F128)

set_option maxHeartbeats 800000 in
/-- Project a supported epoch-1 outcome through the true presence check. Both
scripts use the same honest sends, including all endpoints in the occupied case. -/
theorem supported_configured (present : targetPresent rp.toPortPlan target = true) :
    ∀ d ok o, o ∈ support ((readProtocol c O bits rp hooks (r, target)).jointRunAux () d ok) →
      o ∈ support ((configuredProtocol c O bits rp.toPortPlan hooks
        (EpochReadChecked.configuredClaims c r target rp.toPortPlan)).jointRunAux () d ok) := by
  suffices Transfers (readProtocol c O bits rp hooks (r, target))
      (configuredProtocol c O bits rp.toPortPlan hooks
        (EpochReadChecked.configuredClaims c r target rp.toPortPlan)) from this
  cases rp with
  | nil =>
    refine draw fun τγ => ?_
    refine draw fun γp => ?_
    refine presence present ?_
    refine draw fun β => ?_
    refine shared (I := O) (J := MemberTables O) (X := F128 × (Fin 3 → F128) × RoundPoints c)
      (p := cubicCodec.sumcheckProtocolSpec (c.logKRam + c.logT))
      (q := valuesProtocolSpec) ?_
    rintro ⟨s, weights, fixed⟩
    refine send fun a => send fun b => send fun e => send fun g => send fun h =>
      send fun i => send fun j => ?_
    intro d ok o ho
    exact ho
  | cons f fs =>
    exact port_support c O bits f.toPort (ReadPlan.toPortPlan fs) hooks r target present

/-- The empty plan has no memory coordinate on which the default value could matter. -/
theorem configured_iff (plan : PortPlan) (h : PortHooks c O plan) (d : O.Data) :
    (EpochReadChecked.configuredClaims c r target plan, d) ∈
      configuredInputLanguage c O bits plan h ↔
    ConfiguredInputHolds c bits h r (fun _ => target.getD 0) d := by
  cases plan with
  | cons => rfl
  | nil =>
    have eq : ConfiguredInput.memory (config := c) []
        (EpochReadChecked.configuredClaims c r target []) = (fun _ => target.getD 0) := by
      funext i
      exact Fin.elim0 i
    exact iff_of_eq (congrArg (fun m => ConfiguredInputHolds c bits h r m d) eq)

/-- Acceptance and the actual read report at the configured input, with no
assumption on the outcome of the sumcheck or on its terminal messages. -/
theorem read_honest (d : O.Data) (present : targetPresent rp.toPortPlan target = true)
    (valid : ConfiguredInputHolds c bits hooks r (fun _ => target.getD 0) d) :
    ∀ o ∈ support ((readProtocol c O bits rp hooks (r, target)).jointRunAux () d true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = d ∧
      (ConfiguredOutput.native rp.toPortPlan o.2.1.1.1).p = r.p ∧
      (o.2.1.1.1, d) ∈ configuredOutputLanguage c O bits rp.toPortPlan hooks := by
  intro o ho
  have supported := supported_configured c O bits rp hooks r target present d true o ho
  have cert := configured_certificate c O bits d (fun _ => True) rp.toPortPlan hooks
    (EpochReadChecked.configuredClaims c r target rp.toPortPlan)
    ⟨fun _ _ _ => trivial, fun _ h => (h trivial).elim⟩
  obtain ⟨accepted, same, reported, _⟩ := cert.honest
    ⟨(configured_iff c O bits r target rp.toPortPlan hooks d).mpr valid, trivial⟩ o supported
  refine ⟨accepted, same, ?_, reported⟩
  rw [Choreo.jointRunAux_claim_eq_evalClaim (readProtocol c O bits rp hooks (r, target))
    () d true o ho]
  simp only [Choreo.evalClaim]
  exact readProtocol_point c O bits rp hooks (r, target) d o.1

variable {a : Admitted} {oracles : ConfiguredOracles a} {host : JoinHost a oracles}
  {view : TableView a oracles.bundle} {p : Placement view}
  (source : CycleSource host p) (cycle : CycleResult host source.links p)
  (data : oracles.bundle.Data)

/-- The actual cycle fixes both the input point and the records used in the port hooks.
The shape of its field vector alone discharges the presence test. -/
theorem cycle_read_honest :
    let g := portGeometry p.frame
    let plan := readPlan g
    let config := readConfig source.native
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let h := readHooks (geometry := g) source.native src
    let reads := cycle.reads source.native
    let memoryTarget := slotTarget g cycle.fields
    ConfiguredInputHolds config source.trace h reads.toInput (fun _ => memoryTarget.getD 0) data →
    ∀ o ∈ support ((readProtocol config oracles.bundle source.trace plan h
        (reads.toInput, memoryTarget)).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧
      (ConfiguredOutput.native plan.toPortPlan o.2.1.1.1).p = reads.toInput.p ∧
      (o.2.1.1.1, data) ∈ configuredOutputLanguage config oracles.bundle source.trace
        plan.toPortPlan h := by
  intro g plan config src h reads memoryTarget valid
  exact read_honest config oracles.bundle source.trace plan h reads.toInput memoryTarget data
    (slotTarget_present g cycle.fields) valid

/-- Discharge the read step of the real memory sequence. The next step starts
with the native projection of the supported report and retains the entire
report when constructing the claims for port reduction. -/
theorem complete_withMemory
    (rest : MemoryClaims (geometry := portGeometry p.frame) source.native view
      ((Crossings.fromRouter cycle.after).sources source.records) →
        Reduce.Ports.Epoch1.Input (.ofPlaced p.frame) → Batches oracles.bundle) :
    let g := portGeometry p.frame
    let plan := (readPlan g).toPortPlan
    let config := readConfig source.native
    let src := (Crossings.fromRouter cycle.after).sources source.records
    let h := readHooks (geometry := g) source.native src
    let reads := cycle.reads source.native
    let memoryTarget := slotTarget g cycle.fields
    ConfiguredInputHolds config source.trace h reads.toInput (fun _ => memoryTarget.getD 0) data →
    (∀ out : ConfiguredOutput config plan,
      (ConfiguredOutput.native plan out).p = reads.toInput.p →
      (out, data) ∈ configuredOutputLanguage config oracles.bundle source.trace plan h →
      (Batches.applyBatch
        (Memory.Value.recordProtocol _ (valueView (geometry := g) source.native view src reads))
        (ConfiguredOutput.native plan out) (PhaseMap.hosted .memoryValue 2) fun values =>
          let claims : MemoryClaims (geometry := g) source.native view src :=
            ⟨reads, memoryTarget, slotTarget_present g cycle.fields, out, values.2⟩
          rest claims (cycle.ports source.records claims)).CompleteAt data) →
    (source.withMemory cycle rest).CompleteAt data := by
  intro g plan config src h reads memoryTarget valid next
  unfold CycleSource.withMemory CycleResult.withMemory memory Batches.applyBatch
  refine Batches.complete_step fun first hf => ?_
  obtain ⟨accepted, kept, point, report⟩ := cycle_read_honest source cycle data valid first hf
  refine ⟨accepted, ?_⟩
  rw [kept]
  exact next first.2.1.1.1 point report

end BinaryJoltQed.Piop.Composition.Epoch1.ReadSupport
