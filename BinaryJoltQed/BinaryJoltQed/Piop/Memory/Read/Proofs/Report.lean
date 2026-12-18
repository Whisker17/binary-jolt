import BinaryJoltQed.Piop.Memory.Read.Proofs.MemberClaims
import BinaryJoltQed.Piop.Memory.Read.Proofs.Certificate

/-!
# The opening reports of the memory read batch

The verifier checks one terminal equation. The output language requires all reported
values to be honest, so the check adds no soundness error.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open scoped Interactive.Choreo.ProtocolNotation ENNReal
open Interactive Interaction PFunctor FreeM
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The seven values and the port endpoints contain no challenges. -/
@[reducible] instance readValuesUniformChallenges (plan : PortPlan) :
    Choreo.HasUniformChallenges (readValuesProtocolSpec plan) :=
  @Choreo.HasUniformChallenges.message F128 _ fun _ =>
    @Choreo.HasUniformChallenges.message F128 _ fun _ =>
      @Choreo.HasUniformChallenges.message F128 _ fun _ =>
        @Choreo.HasUniformChallenges.message F128 _ fun _ =>
          @Choreo.HasUniformChallenges.message F128 _ fun _ =>
            @Choreo.HasUniformChallenges.message F128 _ fun _ =>
              @Choreo.HasUniformChallenges.message F128 _ fun _ =>
                @Choreo.HasUniformChallenges.append _ _
                  (messagesUniformChallenges (endpointCount plan)) fun _ =>
                    Choreo.HasUniformChallenges.done

/-- The native protocol after the last Sum-check round. -/
def nativeReport (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) (claims : ReadInput config)
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (γp : F128) (β : Fin 3 → F128) :
    Choreo.OracleScript (F128 × (Fin 3 → F128) × RoundPoints config) (MemberTables oracle)
      (ReadOutput config) oracle valuesProtocolSpec Unit Unit :=
  protocol
    input result, oracles tables
    prover sends rs1Ra : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).rs1Ra
    prover sends rs2Ra : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).rs2Ra
    prover sends rdWa : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).rdWa
    prover sends registersVal : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).registersVal
    prover sends ramRa : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).ramRa
    prover sends ramVal : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).ramVal
    prover sends ramFinal : F128 := (trueValues config (bitsOf (tables 0)) claims.p γp
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).ramFinal
    verifier checks "memory read" : result.1 = terminalClaim config claims.p claims.r₃ τ γ β
      (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))
      ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩
    output (⟨claims.p, pointAddress (result.2.2 0), pointCycle (result.2.2 0), γp,
        ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩⟩ : ReadOutput config),
      oracles (OracleMap.component _ 0).comp tables


/-- The port protocol after the last Sum-check round. -/
def portReport (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (claims : ReadInput config)
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan)
    (β : Fin 3 → F128) :
    Choreo.OracleScript (F128 × (Fin 3 → F128) × RoundPoints config) (MemberTables oracle)
      (ReadOutput config × PortOutput config plan) oracle (readValuesProtocolSpec plan) Unit Unit :=
  protocol
    input result, oracles tables
    prover sends rs1Ra : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.p
      (protectionCoefficient plan draws.2) (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).rs1Ra
    prover sends rs2Ra : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.p
      (protectionCoefficient plan draws.2) (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).rs2Ra
    prover sends rdWa : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.p
      (protectionCoefficient plan draws.2) (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).rdWa
    prover sends registersVal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.p
      (protectionCoefficient plan draws.2) (pointAddress (result.2.2 0))
      (pointCycle (result.2.2 0))).registersVal
    prover sends ramRa : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.p
      (protectionCoefficient plan draws.2) (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).ramRa
    prover sends ramVal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.p
      (protectionCoefficient plan draws.2) (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))).ramVal
    prover sends ramFinal : F128 :=
      (portTrueValues config hooks (bitsOf (tables 0)) (tables 0) claims.p
      (protectionCoefficient plan draws.2) (pointAddress (result.2.2 0))
      (pointCycle (result.2.2 0))).ramFinal
    run endpoints, oracles final : oracle ← fun _ =>
      sendValues oracle (endpointCount plan) (fun current =>
        portEndpoints config hooks current claims.p draws
          (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))) ()
      using (OracleMap.component _ 0).comp tables
    verifier checks "memory read" : result.1 =
      terminalClaim config claims.p claims.r₃ τ γ β (pointAddress (result.2.2 0))
          (pointCycle (result.2.2 0)) ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩ +
        β 1 * portRamClaim config claims.r₃ draws (pointAddress (result.2.2 0))
          (pointCycle (result.2.2 0)) ramVal endpoints
    output ((⟨claims.p, pointAddress (result.2.2 0), pointCycle (result.2.2 0),
        protectionCoefficient plan draws.2,
        ⟨rs1Ra, rs2Ra, rdWa, registersVal, ramRa, ramVal, ramFinal⟩⟩,
        ⟨draws, endpoints⟩) : ReadOutput config × PortOutput config plan),
      oracles final

/-- Concatenating the address and cycle parts recovers the full challenge list. -/
theorem report_point (config : ReadConfig)
    (fixed : FixedChallenges (config.logKRam + config.logT) 0) :
    List.ofFn (Fin.append (pointAddress (config := config) fixed)
        (pointCycle (config := config) fixed)) = fixed.val := by
  have split : Fin.append (pointAddress (config := config) fixed)
      (pointCycle (config := config) fixed) =
      fun i : Fin (config.logKRam + config.logT) => fixed.val.getD i.val 0 :=
    Fin.append_castAdd_natAdd (f := fun i => fixed.val.getD i.val 0)
  rw [split]
  refine List.ext_getElem ?_ fun i _ hi => ?_
  · rw [List.length_ofFn]
    exact fixed.property.symm
  · rw [List.getElem_ofFn, List.getD_eq_getElem _ _ hi]

/-- Zero errors on both scripts give zero error on their composition. -/
private theorem bind_zero {I J O : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]
    {d : I.Data} {e : O.Data} {m : J.Data} {P : Prop} {Q : X → Prop} {R : Y → Prop}
    {s : Choreo .oracle (.base I) J Unit Unit Y p}
    {k : Y → Choreo .oracle (.base J) O Unit Unit X q}
    (h : Certificate s d m P R (fun _ => 0))
    (hk : ∀ y, Certificate (k y) m e (R y) Q (fun _ => 0)) :
    Certificate (s.bind k) d e P Q (fun _ => 0) := by
  have errors :
      combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q)
        (fun _ => 0) (fun _ _ => 0) = (fun _ => 0) :=
    funext fun c => le_antisymm (combineDraw_le oracleRoles _ _ _ _
      (fun _ => le_rfl) (fun _ _ => le_rfl) c) bot_le
  rw [← errors]
  exact h.bind hk

/-- Each endpoint message must be true for the reported vector to equal its honest value. -/
private theorem sendValues_certificate (oracle : OracleBundle) (data : oracle.Data) (count : ℕ)
    (values : oracle.Data → Fin count → F128) (P : Prop) :
    letI := messagesUniformChallenges count
    Certificate (sendValues oracle count values ()) data data P
      (fun reported => P ∧ reported = values data) (fun _ => 0) := by
  induction count generalizing P with
  | zero =>
    refine Certificate.finish rfl ?_
    erw [Choreo.VerifierComp.eval_pure]
    simp [Subsingleton.elim (Fin.elim0 : Fin 0 → F128) (values data)]
  | succ count ih =>
    let _ := messagesUniformChallenges count
    refine Certificate.send (values data 0) rfl ?_
    intro first
    refine bind_zero (ih (fun d i => values d i.succ) (P ∧ first = values data 0)) ?_
    intro tail
    refine Certificate.finish rfl ?_
    erw [Choreo.VerifierComp.eval_pure]
    simp only [List.not_mem_nil, false_implies, implies_true, true_and, and_assoc]
    simp only [funext_iff, Fin.forall_iff_succ, Fin.cons_zero, Fin.cons_succ]

/-- The seven successive message equalities are equality of the output record. -/
private theorem report_eq (P : Prop) (v : ReadValues) (a b c d e f g : F128) :
    (((((((P ∧ a = v.rs1Ra) ∧ b = v.rs2Ra) ∧ c = v.rdWa) ∧ d = v.registersVal) ∧
      e = v.ramRa) ∧ f = v.ramVal) ∧ g = v.ramFinal) ↔
    P ∧ (⟨a, b, c, d, e, f, g⟩ : ReadValues) = v := by
  cases v
  simp only [Stages.Memory.Read.Values.mk.injEq, and_assoc]

/-- The sole terminal check holds precisely when the claimed and computed values agree. -/
private theorem check_iff (s t : F128) :
    (∀ c ∈ [(⟨"memory read", decide (s = t)⟩ : Choreo.VerifierCheck)], c.holds = true) ↔ s = t :=
  ⟨fun h => of_decide_eq_true (h _ List.mem_cons_self),
    fun h c hc => by
      obtain rfl := List.mem_singleton.mp hc
      exact decide_eq_true h⟩

/-- With no ports, a true terminal claim gives exactly the check and seven honest openings. -/
theorem nativeReport_certificate (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) (hooks : PortHooks config oracle [])
    (claims : ReadInput config) (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (γp : F128)
    (β : Fin 3 → F128) (result : F128 × (Fin 3 → F128) × RoundPoints config)
    (data : oracle.Data) (M : List F128 → Prop) :
    let draws : PortDraws config.logKRam [] := ((), γp)
    Certificate (nativeReport config oracle bitsOf claims τ γ γp β result) (fun _ => data) data
      (((result.1, (β, fun _ => result.2.2 0)), fun _ => data) ∈
          (readBatch config oracle bitsOf hooks claims.p claims.r₃ τ γ draws).language ![0, 1] 0 ∧
        (PortReadsDisjoint config hooks (bitsOf data) data ∧
          ComparisonsHonest hooks data claims.p _ draws.1) ∧ M (result.2.2 0).val)
      (fun y => (y, data) ∈ configuredOutputLanguage config oracle bitsOf [] hooks ∧
        M (List.ofFn (Fin.append y.aRam y.r₄))) (fun _ => 0) := by
  let v := trueValues config (bitsOf data) claims.p γp
    (pointAddress (result.2.2 0)) (pointCycle (result.2.2 0))
  refine Certificate.send v.rs1Ra rfl fun a =>
    Certificate.send v.rs2Ra rfl fun b =>
    Certificate.send v.rdWa rfl fun c =>
    Certificate.send v.registersVal rfl fun d =>
    Certificate.send v.ramRa rfl fun e =>
    Certificate.send v.ramVal rfl fun f =>
    Certificate.send v.ramFinal rfl fun g =>
    Certificate.finish rfl ?_
  have terminal := readBatch_terminal_iff config oracle bitsOf hooks data claims.p claims.r₃ τ γ
    ((), γp) β result.1 (result.2.2 0)
  dsimp only at terminal
  rw [report_eq, terminal]
  let actual : ReadValues := ⟨a, b, c, d, e, f, g⟩
  let aRam := pointAddress (config := config) (result.2.2 0)
  let r₄ := pointCycle (config := config) (result.2.2 0)
  let total := terminalClaim config claims.p claims.r₃ τ γ β aRam r₄
  rw [portRamClaim_empty, mul_zero, add_zero, portTrueValues_empty]
  change (total v = result.1 ∧
      (PortReadsDisjoint config hooks (bitsOf data) data ∧ True) ∧ M (result.2.2 0).val) ∧
      actual = v ↔
    (∀ check ∈ [(⟨"memory read", decide (result.1 = total actual)⟩ : Choreo.VerifierCheck)],
      check.holds = true) ∧
    actual = portTrueValues config hooks (bitsOf data) data claims.p γp aRam r₄ ∧
      M (List.ofFn (Fin.append aRam r₄))
  rw [check_iff, portTrueValues_empty, report_point]
  constructor
  · rintro ⟨⟨hs, _, hm⟩, hv⟩
    exact ⟨((congrArg total hv).trans hs).symm, hv, hm⟩
  · rintro ⟨hs, hv, hm⟩
    have disjoint : PortReadsDisjoint config hooks (bitsOf data) data := by
      intro _ accessor
      exact accessor.elim0
    exact ⟨⟨(congrArg total hv).symm.trans hs.symm, ⟨disjoint, trivial⟩, hm⟩, hv⟩

/-- The configured report preserves the comparison targets, disjointness and the round point. -/
theorem portReport_certificate (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan} (hooks : PortHooks config oracle plan)
    (claims : ReadInput config) (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (draws : PortDraws config.logKRam plan) (β : Fin 3 → F128)
    (result : F128 × (Fin 3 → F128) × RoundPoints config) (data : oracle.Data)
    (M : List F128 → Prop) :
    Certificate (portReport config oracle bitsOf hooks claims τ γ draws β result) (fun _ => data) data
      (((result.1, (β, fun _ => result.2.2 0)), fun _ => data) ∈
          (readBatch config oracle bitsOf hooks claims.p claims.r₃ τ γ draws).language ![0, 1] 0 ∧
        (PortReadsDisjoint config hooks (bitsOf data) data ∧
          ComparisonsHonest hooks data claims.p _ draws.1) ∧ M (result.2.2 0).val)
      (fun y => PortOutputHolds config bitsOf hooks y.1 y.2 data ∧
        M (List.ofFn (Fin.append y.1.aRam y.1.r₄))) (fun _ => 0) := by
  let _ := messagesUniformChallenges (endpointCount plan)
  let _ : Choreo.HasUniformChallenges
      (FreeM.append (messagesProtocolSpec (endpointCount plan)) fun _ => OracleProtocolSpec.done) :=
    @Choreo.HasUniformChallenges.append _ _ (messagesUniformChallenges (endpointCount plan))
      fun _ => Choreo.HasUniformChallenges.done
  let aRam := pointAddress (config := config) (result.2.2 0)
  let r₄ := pointCycle (config := config) (result.2.2 0)
  let γp := protectionCoefficient plan draws.2
  let v := portTrueValues config hooks (bitsOf data) data claims.p γp aRam r₄
  let ports := fun d => portEndpoints config hooks d claims.p draws aRam r₄
  refine Certificate.send v.rs1Ra rfl fun a =>
    Certificate.send v.rs2Ra rfl fun b =>
    Certificate.send v.rdWa rfl fun c =>
    Certificate.send v.registersVal rfl fun d =>
    Certificate.send v.ramRa rfl fun e =>
    Certificate.send v.ramVal rfl fun f =>
    Certificate.send v.ramFinal rfl fun g => ?_
  refine bind_zero (Certificate.mapped _
    (sendValues_certificate oracle data (endpointCount plan) ports _)) ?_
  intro endpoints
  refine Certificate.finish rfl ?_
  have terminal := readBatch_terminal_iff config oracle bitsOf hooks data claims.p claims.r₃ τ γ
    draws β result.1 (result.2.2 0)
  dsimp only at terminal
  rw [report_eq, terminal]
  let actual : ReadValues := ⟨a, b, c, d, e, f, g⟩
  let total := fun (w : ReadValues) es =>
    terminalClaim config claims.p claims.r₃ τ γ β aRam r₄ w +
      β 1 * portRamClaim config claims.r₃ draws aRam r₄ w.ramVal es
  change ((total v (ports data) = result.1 ∧
      (PortReadsDisjoint config hooks (bitsOf data) data ∧
        ComparisonsHonest hooks data claims.p _ draws.1) ∧ M (result.2.2 0).val) ∧
      actual = v) ∧ endpoints = ports data ↔
    (∀ check ∈ [(⟨"memory read", decide (result.1 = total actual endpoints)⟩ : Choreo.VerifierCheck)],
      check.holds = true) ∧
    PortOutputHolds config bitsOf hooks ⟨claims.p, aRam, r₄, γp, actual⟩ ⟨draws, endpoints⟩ data ∧
      M (List.ofFn (Fin.append aRam r₄))
  rw [check_iff, report_point]
  constructor
  · rintro ⟨⟨⟨hs, ⟨ha, ht⟩, hm⟩, hv⟩, he⟩
    exact ⟨((congrArg₂ total hv he).trans hs).symm, ⟨ha, hv, rfl, ht, he⟩, hm⟩
  · rintro ⟨hs, out, hm⟩
    have hv : actual = v := out.values
    have he : endpoints = ports data := out.endpoints
    exact ⟨⟨⟨(congrArg₂ total hv he).symm.trans hs.symm,
      ⟨out.activeReads, out.targets⟩, hm⟩, hv⟩, he⟩

end BinaryJoltQed.Piop.Memory.Read
