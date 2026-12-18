import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Memory
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Memory

/-!
# The read protocol in the configured schedule

Both forms of the read protocol preserve the oracle and the slot coordinates. At each
read report the value batch can authenticate the seven openings, the comparison reports
and an arbitrary property carried by the cubic rounds.
-/

noncomputable section
namespace BinaryJoltQed.Piop.Composition.Configured

open Interactive Interaction Memory Read Reduce.Ports Verifier.Transcript
open Memory.Bytecode.HostComposition
open private projected_read_point from BinaryJoltQed.Piop.Composition.Proofs.Honest.Memory
open private sound_of_certificates from BinaryJoltQed.Piop.Memory.Read.Proofs.Security
open private Witness from BinaryJoltQed.Piop.Memory.Read.Proofs.Correction
open private overlap from BinaryJoltQed.Piop.Memory.Read.Proofs.Projection
variable {bundle : OracleBundle} {s : Spec.Shape}

section
variable (config : ReadConfig) (bits : bundle.Data → ReadBits config) (data : bundle.Data)

set_option maxHeartbeats 600000 in
/-- The protection coefficient is copied from the draw. -/
private theorem port_protection (plan : PortPlan) (hooks : PortHooks config bundle plan)
    (input : ReadInput config × (Fin (memoryReads plan) → F128))
    (transcript : OracleTranscript (configuredProtocolSpec plan config.logKRam config.logT)) :
    let y := ((portProtocol config bundle bits plan hooks input).eval data transcript).2.1
    y.1.γp = protectionCoefficient plan y.2.draws.2 := by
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

end

private theorem correction_nil (c : ReadConfig) (h : PortHooks c bundle []) (bits : ReadBits c)
    (d : bundle.Data) (p : Fin 6 → F128) : correction c h bits d p = 0 := by
  simp only [correction, correctionAt, List.any_nil, Bool.false_eq_true, ↓reduceIte]
  split
  next ex =>
    obtain ⟨z, _, hz⟩ := ex
    exfalso
    apply hz
    let : IsEmpty (Fin (accessorCount [])) := inferInstanceAs (IsEmpty (Fin 0))
    simp [overlap]
  · rfl

def Corrected (c : ReadConfig) (b : bundle.Data → ReadBits c) {plan : PortPlan}
    (h : PortHooks c bundle plan) (d : bundle.Data) (r : ReadInput c) :=
  r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (b d) d) -
    correction c h (b d) d r.p * twoPartValue r.p r.r₃ (protectedResidual c (b d))

set_option maxHeartbeats 800000 in
theorem read_step (B : OracleBundle) (c : ReadConfig) (b : B.Data → ReadBits c)
    (plan : PortPlan) (h : PortHooks c B plan) (d : B.Data) (r : ReadSources c)
    (ha : c.logKRam = s.logKRam.toNat) (ht : c.logT = s.logT)
    (hp : plan = memoryPlan (headerPorts s))
    (M : List F128 → Prop) (carry : CarriesThroughRounds M)
    (rest : ConfiguredOutput c plan → Batches B)
    (tail : ∀ y, let a := ConfiguredOutput.native plan y
      let z := MemoryClaims.portReport (config := c) plan y
      a.p = r.toInput.p → a.γp = protectionCoefficient plan z.draws.2 →
      (rest y).Proves s d (ProjectedOutput c b h a z d ∧ M (List.ofFn (Fin.append a.aRam a.r₄)))) :
    (Batches.applyBatch (configuredProtocol c B b plan h)
      (projectConfiguredInput plan id (fun _ _ => 0) r)
      (PhaseMap.hosted .memoryRead
        (if (portComparisons plan).isEmpty then 3 else 4 + (portComparisons plan).length))
      rest).Proves s d
        (ProjectedInput c B b h d r.toInput 0 M ∧ Corrected c b h d r.toInput) := by
  have cmp : plan ≠ [] → portComparisons plan ≠ [] := by
    rw [hp]
    unfold memoryPlan
    cases occupiedFamilies (headerPorts s) <;> simp [portComparisons]
  have charge := fun i => (congrFun (read_charge s _ _ _ ha ht hp) i).le
  let input := projectConfiguredInput plan id (fun _ _ => 0) r
  have after (tr : OracleTranscript (configuredProtocolSpec plan c.logKRam c.logT)) :
      let y := ((configuredProtocol c B b plan h input).eval d tr).2
      let a := ConfiguredOutput.native plan y.1
      let z := MemoryClaims.portReport (config := c) plan y.1
      (rest y.1).Proves s y.2 (ProjectedOutput c b h a z y.2 ∧
        M (List.ofFn (Fin.append a.aRam a.r₄))) := by
    intro y a z
    have same : y.2 = d := (configured_certificate c B b d M plan h input carry).stable tr
    rw [same]
    apply tail _ (projected_read_point (bundle := B) c b d plan h r tr)
    cases plan with
    | nil => rfl
    | cons f fs => exact port_protection c b d (f :: fs) h (r.toInput, 0) tr
  unfold input at after
  clear input
  cases plan with
  | nil =>
    have sound : (Choreo.oracleVerifier (configuredProtocol c B b [] h)).rbrSoundnessUsing
        {x | x ∈ configuredInputLanguage c B b [] h ∧ M []}
        {y | y ∈ configuredOutputLanguage c B b [] h ∧
          M (List.ofFn (Fin.append (ConfiguredOutput.native [] y.1).aRam
            (ConfiguredOutput.native [] y.1).r₄))}
        ⟨Choreo.uniformDraw (configuredProtocolSpec [] c.logKRam c.logT)⟩
        (configuredRoundError [] c.logKRam c.logT) :=
      sound_of_certificates fun x d => configured_certificate c B b d M [] h x carry
    refine (Batches.proves_apply (x := r.toInput) (rest := rest) sound charge
      (fun tr => (after tr).mono fun k => ⟨k.1.values, k.2⟩)).mono ?_
    rintro ⟨ok, m⟩
    change ConfiguredInputHolds c b h r.toInput 0 d at ok
    refine ⟨⟨?_, m, fun _ => ⟨ok.ramRead, ok.portReads⟩⟩, ?_⟩
    · funext i
      fin_cases i
      · exact ok.rs1
      · exact ok.rs2
      · exact ok.rdPre
    · rw [Corrected, correction_nil, zero_mul, sub_zero]
      exact ok.ramRead
  | cons f fs =>
    have ne := cmp (by simp)
    have first := Batches.proves_apply (d := d) (x := (r.toInput, 0)) (rest := rest)
      (port_projection_sound c B b _ h ne (fun _ => M) (fun _ => carry)) charge after
    by_cases wr : (f :: fs).any PortFamily.writes = true
    · refine first.mono fun ok => ⟨ok, ?_⟩
      rw [Corrected, correction_writer _ _ _ _ _ wr, zero_mul, sub_zero]
      exact (ok.2.2 (.inl wr)).1
    exact first.and (Batches.proves_apply (x := (r.toInput, 0)) (rest := rest)
      (port_corrected_sound c B b _ h ne wr (fun _ => M) (fun _ => carry)) charge after)

end BinaryJoltQed.Piop.Composition.Configured
