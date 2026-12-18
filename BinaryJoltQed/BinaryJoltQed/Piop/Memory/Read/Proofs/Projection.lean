import BinaryJoltQed.Piop.Memory.Read.Proofs.Security

/-!
# Soundness of the port reads before proving disjointness

The RAM cube includes the contribution from accessors that overlap a native
write. With a writer, fixing the folds leaves an affine test in the protection
coefficient. Its constant term authenticates the reads. Without a writer,
the same projection always authenticates the registers and carried conditions,
and authenticates RAM when the accessors are disjoint from native writes.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Sumcheck Matrix Protocol Verifier.Transcript
open Protocol.EvalContext (mleAt)
open PFunctor FreeM OracleComp
open scoped ENNReal NNReal
open private sum_cells native_ram_sum writer_sum combined_protection from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Cube
open private productSum_eval initial_factor from
  BinaryJoltQed.Piop.Memory.Read.Proofs.MemberClaims

attribute [local instance] fieldComparison lawfulFieldComparison

section Cube

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
  (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
  (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan)

private def overlap : F128 :=
  ∑ k, ∑ j, (∑ i, hooks.readTable draws i data k j) *
    mleAt p (fun bit => Tables.protectedMask config.protectedWords k *
      Tables.store config.widths (readFieldTable bits) config.pub j *
      Tables.incTable (readFieldTable bits) bit j)

private theorem accessor_overlap (g : F128) (k : Fin (2 ^ config.logKRam))
    (j : Fin (2 ^ config.logT)) :
    ∑ accessor, hooks.readTable draws accessor data k j *
        mleAt p (fun i => portProtectedRamVal config hooks bits data g k i j) =
      (∑ accessor, hooks.readTable draws accessor data k j) *
        mleAt p (fun bit => portRamVal config hooks bits data k bit j) +
      g * ((∑ accessor, hooks.readTable draws accessor data k j) *
        mleAt p (fun bit => Tables.protectedMask config.protectedWords k *
          Tables.store config.widths (readFieldTable bits) config.pub j *
          Tables.incTable (readFieldTable bits) bit j)) := by
  rw [← Finset.sum_mul]
  simp only [mleAt, portProtectedRamVal, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
  exact congrArg₂ (· + ·) rfl (Finset.sum_congr rfl fun _ _ => by ring)

private theorem ram_cube_overlap :
    ∑ point : BooleanPoint config, memberValue (fun f => f point)
        (readFactors config hooks bits data p r₃ τ γ draws 1) =
      twoPartValue p r₃ (portRamRead config hooks bits data) +
        (∑ k, ∑ cycle, (∑ accessor, hooks.readTable draws accessor data k cycle) *
          mleAt p (fun bit => portRamVal config hooks bits data k bit cycle)) +
        protectionCoefficient plan draws.2 * mleAt (writerAddress plan draws.2)
          (combinedProtectionResidual config hooks bits data p r₃) +
        protectionCoefficient plan draws.2 * overlap config hooks bits data p draws := by
  let γp := protectionCoefficient plan draws.2
  let q := writerAddress plan draws.2
  let protectedState := fun k j =>
    mleAt p (fun i => portProtectedRamVal config hooks bits data γp k i j)
  let native := fun k j => Protocol.eq r₃ (Protocol.bits j) *
    Tables.ramRa config.widths (readFieldTable bits) k j * protectedState k j
  let reads := fun k j =>
    ∑ accessor, hooks.readTable draws accessor data k j * protectedState k j
  let writes := fun k j => ∑ writer,
    γp * Protocol.eq r₃ (Protocol.bits j) * Protocol.eq q (Protocol.bits k) *
      Tables.protectedMask config.protectedWords k *
      mleAt p (fun i => hooks.writeTable writer data k i j)
  have cells := sum_cells config (fun k j => native k j + (reads k j + writes k j))
  refine Eq.trans ?_ (cells.trans ?_)
  · refine Finset.sum_congr rfl fun point _ => ?_
    rw [memberValue, Fin.sum_univ_succ]
    simp only [readFactors, Fin.cons_succ]
    erw [Fin.sum_univ_add (a := accessorCount plan) (b := writerCount plan)]
    simp [portMemberFactors, portRamReadFactors, portRamTerms,
      native, reads, writes, protectedState, γp, q]
  · simp only [Finset.sum_add_distrib, native, reads, writes, protectedState,
      accessor_overlap config hooks bits data p draws, overlap, native_ram_sum, writer_sum,
      combined_protection, γp, q]
    simp only [← Finset.mul_sum]
    ring

end Cube

section Claims

variable (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    {plan : PortPlan} (hooks : PortHooks config oracle plan) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
    (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan) (β : Fin 3 → F128) (s : F128)

private def actualSums : Fin 3 → F128 :=
  let sums := readSums config hooks (bitsOf data) data p r₃ τ γ draws
  ![sums 0, sums 1 + protectionCoefficient plan draws.2 *
    overlap config hooks (bitsOf data) data p draws, sums 2]

private theorem actual_initial_iff :
    ((s, (β, fun _ => initialStatement config)), fun _ => data) ∈
        (readBatch config oracle bitsOf hooks p r₃ τ γ draws).language ![0, 1]
          (config.logKRam + config.logT) ↔
      β ⬝ᵥ actualSums config oracle bitsOf hooks data p r₃ τ γ draws = s := by
  refine (Summand.mem_sumOf_language _ _ _ _ _ _).trans ?_
  apply iff_of_eq
  refine congrArg (· = s) (Finset.sum_congr rfl fun member _ => congrArg (β member * ·) ?_)
  let factors := readFactors config hooks (bitsOf data) data p r₃ τ γ draws member
  refine Eq.trans (Finset.sum_congr rfl fun point _ =>
    productSum_eval (initialStatement config) _ (fun f => f point) (initial_factor config point)
      (endpointCount plan) factors) ?_
  unfold factors
  fin_cases member
  · exact registers_cube_sum config hooks (bitsOf data) data p r₃ τ γ draws
  · exact ram_cube_overlap config hooks (bitsOf data) data p r₃ τ γ draws
  · exact outputs_cube_sum config hooks (bitsOf data) data p r₃ τ γ draws

end Claims

/-- First exclude folds on which the constant term vanishes. For each
remaining fold vector, at most one protection coefficient passes. -/
private theorem affine_pair_bound {n m : ℕ} (a : F128) (v : Fin m → F128)
    (slope : (Fin n → F128) → (Fin m → F128) → F128)
    (bad : ¬ (a = 0 ∧ v = 0)) :
    Pr{let d ← $ᵗ ((Fin n → F128) × F128 × (Fin m → F128))}[
      a + d.2.2 ⬝ᵥ v + d.2.1 * slope d.1 d.2.2 = 0] ≤
      (2 : ℝ≥0∞) / Fintype.card F128 := by
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_fst
  intro q
  let c := fun w => a + w ⬝ᵥ v
  have fold : Pr{let w ← $ᵗ (Fin m → F128)}[c w = 0] ≤ (Fintype.card F128 : ℝ≥0∞)⁻¹ := by
    apply prob_affine_zero c
    · intro x y t
      simp only [c, add_dotProduct, smul_dotProduct, smul_eq_mul, zero_dotProduct]
      ring
    · intro all
      have zero : a = 0 := by simpa [c] using all 0
      exact bad ⟨zero, funext fun i => by
        simpa [c, zero, single_dotProduct] using all (Pi.single i 1)⟩
  rw [← one_add_one_eq_two, ENNReal.add_div, one_div]
  refine (prEvent_le_prEvent_add_prEvent_and_not _ _ (fun d => c d.2 = 0)).trans (add_le_add ?_ ?_)
  · exact SampleableType.prEvent_uniformSample_prod_le_of_forall_fst _ (fun _ => fold)
  apply SampleableType.prEvent_uniformSample_prod_le_of_forall_snd
  intro w
  by_cases zero : c w = 0
  · exact (prEvent_eq_zero_of_forall_not _ _ fun _ h => h.2 zero).trans_le bot_le
  refine (prEvent_mono _ _ (fun g => c w + g * slope q w = 0) fun _ h => h.1).trans ?_
  apply prob_affine_zero (fun g => c w + g * slope q w)
  · intro x y t
    rw [smul_eq_mul]
    ring
  · exact fun h => zero (by simpa using h 0)

section Protection

variable (c : ReadConfig) (O : OracleBundle) (b : O.Data → ReadBits c)
  {plan : PortPlan} (h : PortHooks c O plan) (d : O.Data)
  (r : ReadInput c) (m : Fin (memoryReads plan) → F128)
  (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
  (out : ComparisonOutcome (portComparisons plan))

private def readsRequired : Prop := plan.any PortFamily.writes = true ∨
  PortReadsDisjoint c h (b d) d

private def readsChecked : Prop :=
  readsRequired c O b h d →
    r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (b d) d) ∧
    ∀ z, foldGap c h (b d) d r.p m out z = 0

private def sumsMatch (z : ProtectionDraw c.logKRam plan) : Prop :=
  actualSums c O b h d r.p r.r₃ τ γ (out, z) =
    portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m

private theorem writer_bound {f : PortFamily} {fs : PortPlan}
    (hooks : PortHooks c O (f :: fs)) (memory : Fin (memoryReads (f :: fs)) → F128)
    (outcome : ComparisonOutcome (portComparisons (f :: fs)))
    (writes : (f :: fs).any PortFamily.writes = true)
    (bad : ¬ readsChecked c O b hooks d r memory outcome) :
    letI := protectionDrawSampleable c.logKRam (f :: fs)
    Pr{let z ← $ᵗ (ProtectionDraw c.logKRam (f :: fs))}[
      sumsMatch c O b hooks d r memory τ γ outcome z] ≤ protectionError c.logKRam (f :: fs) := by
  let a := twoPartValue r.p r.r₃ (portRamRead c hooks (b d) d) - r.ramReadValue
  obtain ⟨v, hv⟩ := foldGap_linear c hooks (b d) d r.p memory outcome
  have ne : ¬ (a = 0 ∧ v = 0) := by
    rintro ⟨ha, hz⟩
    apply bad
    refine fun _ => ⟨(sub_eq_zero.mp ha).symm, ?_⟩
    rintro ⟨q, g, w⟩
    rw [hv, hz, dotProduct_zero]
  let slope := fun (q : Fin (writerBits (f :: fs) c.logKRam) → F128)
      (w : Fin (foldCount (f :: fs)) → F128) =>
    mleAt (writerAddress (addressBits := c.logKRam) (f :: fs) (q, 0, w))
      (combinedProtectionResidual c hooks (b d) d r.p r.r₃) +
    overlap c hooks (b d) d r.p (outcome, q, 0, w)
  refine le_trans ?_ ((affine_pair_bound a v slope ne).trans ?_)
  · apply prEvent_mono
    rintro ⟨q, g, w⟩ ok
    have eq := congrFun ok 1
    change readSums c hooks (b d) d r.p r.r₃ τ γ (outcome, q, g, w) 1 +
      g * overlap c hooks (b d) d r.p (outcome, q, g, w) =
      r.ramReadValue + portTarget (f :: fs) (outcome, q, g, w) memory at eq
    change a + w ⬝ᵥ v + g * slope q w = 0
    rw [← hv q g w]
    simp [readSums, protectionCoefficient] at eq
    unfold a foldGap slope
    change _ + _ + g * (mleAt (writerAddress (addressBits := c.logKRam) (f :: fs) (q, g, w))
      (combinedProtectionResidual c hooks (b d) d r.p r.r₃) +
      overlap c hooks (b d) d r.p (outcome, q, g, w)) = 0
    linear_combination eq
  · rw [protectionError, extraProtectionLoss, ite_eq_left writes]
    apply ENNReal.div_le_div_right
    have : 5 ≤ c.logKRam := c.ramBound
    exact_mod_cast (show 2 ≤ c.logKRam + (if foldCount (f :: fs) = 0 then 0 else 1) + 1 by omega)

private theorem protection_projection (bad : ¬ readsChecked c O b h d r m out) :
    letI := protectionDrawSampleable c.logKRam plan
    Pr{let z ← $ᵗ (ProtectionDraw c.logKRam plan)}[
      sumsMatch c O b h d r m τ γ out z] ≤ protectionError c.logKRam plan := by
  by_cases writes : plan.any PortFamily.writes = true
  · cases plan with
    | nil => contradiction
    | cons f fs => exact writer_bound c O b d r τ γ h m out writes bad
  have active : PortReadsDisjoint c h (b d) d := by
    by_contra nh
    exact bad fun hp => (nh (hp.resolve_left writes)).elim
  have invalid : ¬ ramPremise c h (b d) d r m out :=
    fun hr => bad fun _ => ⟨hr.1, hr.2.1⟩
  refine le_trans ?_ (ramTest_bound c h (b d) d r m out invalid)
  apply prEvent_mono
  intro z hz
  have same := (ram_cube_overlap c h (b d) d r.p r.r₃ τ γ (out, z)).symm.trans
    (ram_cube_sum c h (b d) d r.p r.r₃ τ γ (out, z) active)
  exact same.symm.trans (congrFun hz 1)

end Protection

open private bind_zero sendValues_certificate report_eq check_iff from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Report

/-- The values and endpoints that later batches must authenticate. -/
structure ProjectedOutput (config : ReadConfig) {oracle : OracleBundle}
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (statement : ReadOutput config)
    (port : PortOutput config plan) (data : oracle.Data) : Prop where
  values : statement.values = portTrueValues config hooks (bitsOf data) data statement.p
    statement.γp statement.aRam statement.r₄
  protection : statement.γp = protectionCoefficient plan port.draws.2
  targets : ComparisonsHonest hooks data statement.p _ port.draws.1
  endpoints : port.endpoints =
    portEndpoints config hooks data statement.p port.draws statement.aRam statement.r₄

private theorem projected_report (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan} (hooks : PortHooks config oracle plan)
    (claims : ReadInput config) (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (draws : PortDraws config.logKRam plan) (β : Fin 3 → F128)
    (result : F128 × (Fin 3 → F128) × RoundPoints config) (data : oracle.Data)
    (M : List F128 → Prop) :
    Certificate (portReport config oracle bitsOf hooks claims τ γ draws β result) (fun _ => data) data
      (((result.1, (β, fun _ => result.2.2 0)), fun _ => data) ∈
          (readBatch config oracle bitsOf hooks claims.p claims.r₃ τ γ draws).language ![0, 1] 0 ∧
        ComparisonsHonest hooks data claims.p _ draws.1 ∧ M (result.2.2 0).val)
      (fun y => ProjectedOutput config bitsOf hooks y.1 y.2 data ∧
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
      ComparisonsHonest hooks data claims.p _ draws.1 ∧ M (result.2.2 0).val) ∧
      actual = v) ∧ endpoints = ports data ↔
    (∀ check ∈ [(⟨"memory read", decide (result.1 = total actual endpoints)⟩ : Choreo.VerifierCheck)],
      check.holds = true) ∧
    ProjectedOutput config bitsOf hooks ⟨claims.p, aRam, r₄, γp, actual⟩ ⟨draws, endpoints⟩ data ∧
      M (List.ofFn (Fin.append aRam r₄))
  rw [check_iff, report_point]
  constructor
  · rintro ⟨⟨⟨hs, ht, hm⟩, hv⟩, he⟩
    exact ⟨((congrArg₂ total hv he).trans hs).symm, ⟨hv, rfl, ht, he⟩, hm⟩
  · rintro ⟨hs, out, hm⟩
    have hv : actual = v := out.values
    have he : endpoints = ports data := out.endpoints
    exact ⟨⟨⟨(congrArg₂ total hv he).symm.trans hs.symm,
      out.targets, hm⟩, hv⟩, he⟩

open private Certificate.graft Certificate.guardTree from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Certificate
open private keep_bound folded_split from BinaryJoltQed.Piop.Memory.Read.Proofs.Batching
open private port_certificate from BinaryJoltQed.Piop.Memory.Read.Proofs.Assembly

private def Projects {I : OracleBundle} {X : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p]
    (s : Choreo .oracle (.base I) I Unit Unit X p) (d : I.Data)
    (P : Prop) (Q : X → Prop) (ε : ChallengeNode oracleRoles p → ℝ≥0∞) : Prop :=
  Nonempty (RBRSoundnessTree oracleRoles p P
    (fun tr => (∀ c ∈ (s.eval d tr).1, c.holds = true) ∧ Q (s.eval d tr).2.1)
    ⟨Choreo.uniformDraw p⟩ ε)

private theorem project_bind {I : OracleBundle} {X Y : Type} {p q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] [Choreo.HasUniformChallenges q]
    {d : I.Data} {P : Prop} {Q : X → Prop} {R : Y → Prop}
    {ε : ChallengeNode oracleRoles p → ℝ≥0∞} {δ : ChallengeNode oracleRoles q → ℝ≥0∞}
    {s : Choreo .oracle (.base I) I Unit Unit Y p}
    {k : Y → Choreo .oracle (.base I) I Unit Unit X q}
    (h : Certificate s d d P R ε) (hk : ∀ y, Projects (k y) d (R y) Q δ) :
    Projects (s.bind k) d P Q
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => q) ε fun _ => δ) := by
  unfold Projects
  rw [Choreo.uniformDraw_append]
  refine ⟨Certificate.graft h.sound.some _ fun tr => ?_⟩
  refine RBRSoundnessTree.weaken id ?_ (Certificate.guardTree _ (hk (s.eval d tr).2.1).some)
  intro rest
  rw [Choreo.eval_bind]
  dsimp only
  rw [h.stable]
  exact fun ⟨checks, out⟩ =>
    ⟨fun c hc => checks c (List.mem_append_left _ hc),
      fun c hc => checks c (List.mem_append_right _ hc), out⟩

section Assembly

variable (c : ReadConfig) (O : OracleBundle) (b : O.Data → ReadBits c)
  {plan : PortPlan} (h : PortHooks c O plan) (d : O.Data)
  (r : ReadInput c) (m : Fin (memoryReads plan) → F128)
  (M : List F128 → Prop)

/-- The native reads and the comparison equations before drawing the bit folds. -/
def ProjectedInput : Prop :=
  registerClaims r = registerValues c (b d) r ∧ M [] ∧
    ((plan.any PortFamily.writes = true ∨ PortReadsDisjoint c h (b d) d) →
      r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (b d) d) ∧
      FoldedReadsHold c h (b d) d r.p m)

private def afterComparisons (γ : Fin 3 → F128) (out : ComparisonOutcome (portComparisons plan)) :
    Prop :=
  readsChecked c O b h d r m out ∧
    γ ⬝ᵥ registerValues c (b d) r = γ ⬝ᵥ registerClaims r ∧
    ComparisonsHonest h d r.p _ out ∧ M []

private theorem project_comparisons (cmp : portComparisons plan ≠ [])
    (τ : OutputDraw c.logKRam (portComparisons plan)) :
    letI := comparisonsUniformChallenges (portComparisons plan)
    Certificate (comparisonsProtocol O h.target r.p (portComparisons plan) ())
      d d (ProjectedInput c O b h d r m M)
      (fun out => afterComparisons c O b h d r m M (registerCoefficients _ τ out) out)
      (comparisonsError (portComparisons plan)) := by
  let _ := comparisonsUniformChallenges (portComparisons plan)
  let D := {z : ProtectionDraw c.logKRam plan // readsRequired c O b h d}
  let kept := M [] ∧ (readsRequired c O b h d →
    r.ramReadValue = twoPartValue r.p r.r₃ (portRamRead c h (b d) d))
  refine (comparison_certificate h d r.p _ τ kept
    (registerValues c (b d) r) (registerClaims r)
    (fun z : D => fun out => foldGap c h (b d) d r.p m out z.val)
    (fun z => foldGap_form c h (b d) d r.p m z.val)).congr ?_ ?_
  · have reg (s : List ComparisonShape) (x : OutputDraw c.logKRam s) (hs : s ≠ []) :
        registerTest s x (registerValues c (b d) r) (registerClaims r) ↔
          registerValues c (b d) r = registerClaims r := by
      cases s with
      | nil => contradiction
      | cons => rfl
    rw [reg _ τ cmp, ProjectedInput, folded_split]
    exact ⟨fun ⟨eq, side, reads⟩ => ⟨⟨side, fun g => (reads g).1⟩,
        fun out valid z => (reads z.property).2 out valid z.val, eq.symm⟩,
      fun ⟨⟨side, ram⟩, tests, eq⟩ =>
        ⟨eq.symm, side, fun g => ⟨ram g, fun out valid z => tests out valid ⟨z, g⟩⟩⟩⟩
  · intro out
    exact ⟨fun ⟨⟨side, ram⟩, valid, tests, eq⟩ =>
        ⟨fun g => ⟨ram g, fun z => tests ⟨z, g⟩⟩, eq, valid, side⟩,
      fun ⟨reads, eq, valid, side⟩ =>
        ⟨⟨side, fun g => (reads g).1⟩, valid, fun z => (reads z.property).2 z.val, eq⟩⟩

private theorem project_batch (τ : Fin c.logKRam → F128) (γ : Fin 3 → F128)
    (out : ComparisonOutcome (portComparisons plan))
    {X : Type} {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    {k : ProtectionDraw c.logKRam plan → (Fin 3 → F128) →
      Choreo .oracle (.base O) O Unit Unit X q}
    {Q : X → Prop}
    {err : ChallengeNode oracleRoles (OracleProtocolSpec.challenge
      (ProtectionDraw c.logKRam plan) (OracleProtocolSpec.challenge (Fin 3 → F128) q)) →
      ℝ≥0∞}
    (cost : err ⟨.inl ⟨⟩, rfl⟩ = protectionError c.logKRam plan)
    (batchCost : ∀ z, errChild oracleRoles err z ⟨.inl ⟨⟩, rfl⟩ = (Fintype.card F128 : ℝ≥0∞)⁻¹)
    (next : ∀ z β, Certificate (k z β) d d
      (((β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue
            (out, z) m, (β, fun _ => initialStatement c)), fun _ => d) ∈
        (readBatch c O b h r.p r.r₃ τ γ (out, z)).language ![0, 1]
          (c.logKRam + c.logT) ∧
        ComparisonsHonest h d r.p _ out ∧ M []) Q
      (errChild oracleRoles (errChild oracleRoles err z) β)) :
    letI := protectionDrawSampleable c.logKRam plan
    Projects (.challenge _ fun z => .challenge _ (k z)) d
      (afterComparisons c O b h d r m M γ out) Q err := by
  let _ := protectionDrawSampleable c.logKRam plan
  let pending := ComparisonsHonest h d r.p _ out ∧ M []
  refine ⟨.oracleChallenge (fun z => sumsMatch c O b h d r m τ γ out z ∧ pending) ?_ ?_⟩
  · rw [cost]
    intro bad
    by_cases reads : readsChecked c O b h d r m out
    · refine (prEvent_eq_zero_of_forall_not _ _ ?_).trans_le bot_le
      rintro z ⟨matchSums, hp⟩
      apply bad
      refine ⟨reads, ?_, hp⟩
      rw [dotProduct, dotProduct, Fin.sum_univ_three, Fin.sum_univ_three]
      exact congrFun matchSums 0
    · exact (prEvent_mono _ _ _ fun _ hp => hp.1).trans
        (protection_projection c O b h d r m τ γ out reads)
  intro z
  let u := actualSums c O b h d r.p r.r₃ τ γ (out, z)
  let v := portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m
  refine .oracleChallenge (fun β : Fin 3 → F128 => β ⬝ᵥ u = β ⬝ᵥ v ∧ pending) ?_ ?_
  · rw [batchCost]
    exact keep_bound (prob_dot_eq u v)
  intro β
  refine RBRSoundnessTree.weaken ?_ (fun _ => id) (next z β).sound.some
  exact fun bad hp => bad ⟨(actual_initial_iff c O b h d r.p r.r₃ τ γ (out, z) β _).mp hp.1, hp.2⟩

private theorem project_port (cmp : portComparisons plan ≠ []) (carry : CarriesThroughRounds M) :
    Projects (portProtocol c O b plan h (r, m)) d
      (ProjectedInput c O b h d r m M)
      (fun y => ProjectedOutput c b h y.1 y.2 d ∧ M (List.ofFn (Fin.append y.1.aRam y.1.r₄)))
      (configuredRoundError plan c.logKRam c.logT) := by
  let _ := outputDrawSampleable c.logKRam (portComparisons plan)
  let _ := protectionDrawSampleable c.logKRam plan
  let _ := comparisonsUniformChallenges (portComparisons plan)
  refine ⟨.oracleChallenge (fun _ => ProjectedInput c O b h d r m M)
    (fun bad => (prEvent_eq_zero_of_forall_not _ _ (fun _ => bad)).trans_le bot_le) ?_⟩
  intro τ
  suffices Projects ((comparisonsProtocol O h.target r.p (portComparisons plan) ()).bind
      (fun out => .challenge (ProtectionDraw c.logKRam plan) fun z =>
        .challenge (Fin 3 → F128) fun β =>
          let x := outputPoint (portComparisons plan) τ
          let γ := registerCoefficients (portComparisons plan) τ out
          let S := readBatch c O b h r.p r.r₃ x γ (out, z)
          let s := β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue (out, z) m
          ((S.sumcheckWith ![0, 1] cubicCodec (c.logKRam + c.logT) Unit
            (s, β, fun _ => initialStatement c)).mapBundle
              (c' := .base O) (OracleMap.tuple fun _ => OracleMap.id O)).bind
                (portReport c O b h r x γ (out, z) β))) d
      (ProjectedInput c O b h d r m M)
      (fun y => ProjectedOutput c b h y.1 y.2 d ∧ M (List.ofFn (Fin.append y.1.aRam y.1.r₄)))
      (errChild oracleRoles (configuredRoundError plan c.logKRam c.logT) τ) from this.some
  refine project_bind (project_comparisons c O b h d r m M cmp τ) ?_
  intro out
  let x := outputPoint (portComparisons plan) τ
  let γ := registerCoefficients (portComparisons plan) τ out
  refine project_batch c O b h d r m M x γ out rfl (fun _ => rfl) ?_
  intro z β
  let draws := (out, z)
  let s := β ⬝ᵥ portTargets γ r.rs1Value r.rs2Value r.rdPreValue r.ramReadValue draws m
  exact Certificate.bind (Certificate.mapped _
    (readRounds_certificate c O b h d r.p r.r₃ x γ draws β s
      (ComparisonsHonest h d r.p _ out) M carry))
    (fun y => projected_report c O b h r x γ draws β y d M)

end Assembly

/-- The read batch authenticates registers and carries cubic restrictions on
arbitrary tables. The RAM conclusions need either a writer or disjoint reads. -/
theorem port_projection_sound (c : ReadConfig) (O : OracleBundle) (b : O.Data → ReadBits c)
    (plan : PortPlan) (h : PortHooks c O plan) (cmp : portComparisons plan ≠ [])
    (M : O.Data → List F128 → Prop) (carry : ∀ d, CarriesThroughRounds (M d)) :
    (Choreo.oracleVerifier (portProtocol c O b plan h)).rbrSoundnessUsing
      {x | ProjectedInput c O b h x.2 x.1.1 x.1.2 (M x.2)}
      {y | ProjectedOutput c b h y.1.1 y.1.2 y.2 ∧
        M y.2 (List.ofFn (Fin.append y.1.1.aRam y.1.1.r₄))}
      ⟨Choreo.uniformDraw (configuredProtocolSpec plan c.logKRam c.logT)⟩
      (configuredRoundError plan c.logKRam c.logT) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨⟨r, m⟩, d⟩ bad => ?_
  refine RBRSoundnessTree.weaken (fun _ => bad) ?_
    (project_port c O b h d r m (M d) cmp (carry d)).some
  intro tr
  rw [Choreo.oracleVerifier_validAcceptance_iff,
    (port_certificate c O b d r (M d) plan h m (carry d)).stable]
  exact id

end BinaryJoltQed.Piop.Memory.Read
